"""
Actual Zero-Shot Language Model Baseline Evaluator (Check #2, Page 7).

Prompts an instruction-tuned open-weights LLM (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`,
`qwen2.5-0.5b-instruct-q4_k_m.gguf`) at `temperature = 0.0` with the exact same
pre-publish creator history and post metadata given to Influencer Intel, parses
deterministic integer engagement predictions on unseen future holdout posts
(`>= 2019-01-15`), and caches predictions + sample prompt/completion transcripts
to `artifacts/real_llm_baseline_predictions.json` (keeping the 400 MB GGUF weights
outside the repository in `~/.cache/qwen_gguf/`).

Usage:
    python run_real_llm_baseline.py --full
    python run_real_llm_baseline.py --n-posts 1572
"""
import argparse
import datetime
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from spend_it_right.features import load_posts_and_build_causal_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "anonymized_creator_posts.csv")
OUT_JSON = os.path.join(BASE_DIR, "artifacts", "real_llm_baseline_predictions.json")

GGUF_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
DEFAULT_CACHE_PATH = os.path.expanduser("~/.cache/qwen_gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    abs_err = np.abs(y_true - y_pred)
    ape = abs_err / np.maximum(y_true, 1.0)
    log_true = np.log1p(y_true)
    log_pred = np.log1p(np.maximum(0.0, y_pred))
    log_mae = float(np.mean(np.abs(log_true - log_pred)))
    log_r2 = float(r2_score(log_true, log_pred))
    rho, _ = spearmanr(y_true, y_pred)
    wape = float(np.sum(abs_err) / np.maximum(np.sum(y_true), 1.0)) * 100.0
    return {
        "mae": round(float(np.mean(abs_err)), 1),
        "medae": round(float(np.median(abs_err)), 1),
        "log_mae": round(log_mae, 4),
        "mdape_pct": round(float(np.median(ape)) * 100.0, 2),
        "wape_pct": round(wape, 2),
        "log_r2": round(log_r2, 4),
        "spearman_rho": round(float(rho), 4),
    }


def ensure_gguf_cached(model_path: str) -> str:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if not os.path.exists(model_path) or os.path.getsize(model_path) < 100_000_000:
        print(f"Downloading Qwen2.5-0.5B-Instruct GGUF to external cache {model_path} ...")
        urllib.request.urlretrieve(GGUF_URL, model_path)
    return model_path


def build_chatml_prompt(r: dict) -> tuple[str, str]:
    """
    Formats exact pre-publish creator history & post metadata into Qwen2.5 ChatML
    zero-shot prompt, pre-filling `{"predicted_engagements": ` for deterministic
    greedy numeric decoding at temperature=0.0.
    """
    fmt_str = "Tutorial / Routine" if r["is_tutorial_format"] else "Standard Showcase"
    spon_str = "Yes (#ad / sponsored)" if r["is_sponsored"] else "No (organic)"
    cta_str = "Yes" if r["has_promo_cta"] else "No"
    cap = (r.get("caption_redacted_preview") or "").replace("\n", " ").strip()[:110]

    user_msg = (
        f"Creator: {r['creator_id']} ({r['account_category']})\n"
        f"Followers: {r['followers_snapshot']:,} | Following: {r['following_snapshot']:,}\n"
        f"Prior observed posts: {r['prior_post_count']} | Recent 5-post avg engagements: {r['rolling_mean_5']:.0f} | "
        f"Recent 10-post median engagements: {r['rolling_median_10']:.0f}\n"
        f"Historical topic lift: {r['topic_lift_ratio']:.2f}x | Tutorial lift: {r['tutorial_lift_ratio']:.2f}x | "
        f"Sponsored retention: {r['sponsored_retention_ratio']:.2f}x\n"
        f"Upcoming post topic: {r['primary_topic']} | Format: {fmt_str} | Sponsored: {spon_str} | Promo CTA: {cta_str}\n"
        f"Hashtags: {r['hashtag_count']} | Words: {int(round(r['word_count']))} | Caption preview: \"{cap}\"\n"
        f"Guess the total engagements (likes + comments) this post will receive."
    )

    chatml = (
        "<|im_start|>system\n"
        "You are an influencer marketing analyst. Given pre-publish creator stats and upcoming post metadata, "
        "predict total engagements (likes + comments) as a single integer in JSON.<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "{\"predicted_engagements\": "
    )
    return user_msg, chatml


def parse_llm_number(raw_completion: str, fallback_val: float) -> tuple[float, bool]:
    cleaned = raw_completion.replace(",", "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if m:
        val = float(m.group(1))
        return max(0.0, min(val, 5_000_000.0)), True
    return max(0.0, float(fallback_val)), False


def select_stratified_holdout(test_records: list, target_n: int) -> list:
    """
    Deterministically selects unseen future holdout posts covering 100% of the
    524 anonymized creators (chronologically spaced per creator) when target_n < len(test_records).
    """
    if target_n >= len(test_records):
        return list(test_records)

    by_cid = defaultdict(list)
    for r in test_records:
        by_cid[r["creator_id"]].append(r)

    cids = sorted(by_cid.keys())
    selected = []
    round_idx = 0
    while len(selected) < target_n:
        added_any = False
        for cid in cids:
            posts = by_cid[cid]
            if round_idx < len(posts):
                selected.append(posts[round_idx])
                added_any = True
                if len(selected) >= target_n:
                    break
        if not added_any:
            break
        round_idx += 1

    selected.sort(key=lambda x: (x["unix_ts"], x["post_id"]))
    return selected


def main():
    parser = argparse.ArgumentParser(description="Run actual zero-shot Qwen2.5-0.5B-Instruct LLM baseline")
    parser.add_argument("--model-path", default=DEFAULT_CACHE_PATH, help="Path to cached GGUF file outside repo")
    parser.add_argument("--n-posts", type=int, default=1572, help="Number of stratified holdout posts (default 1572 = ~3/creator across all 524 creators)")
    parser.add_argument("--full", action="store_true", help="Evaluate all 7,784 unseen future holdout posts")
    parser.add_argument("--threads", type=int, default=max(4, (os.cpu_count() or 8) - 2))
    args = parser.parse_args()

    from llama_cpp import Llama

    model_path = ensure_gguf_cached(args.model_path)
    t0 = time.time()

    _, records, _, _ = load_posts_and_build_causal_features(DATA_CSV)
    test_records = [r for r in records if r["temporal_split"] == "test"]
    target_n = len(test_records) if args.full else args.n_posts

    print(f"Loading Qwen2.5-0.5B-Instruct GGUF from {model_path} ...")
    llm = Llama(
        model_path=model_path,
        n_ctx=512,
        n_gpu_layers=-1,
        n_threads=args.threads,
        n_batch=512,
        seed=42,
        verbose=False,
    )

    # Quick 10-post throughput probe: if fast (>= 38 posts/s), upgrade automatically to all 7,784 posts!
    probe_t0 = time.time()
    for pr in test_records[:10]:
        _, p_chat = build_chatml_prompt(pr)
        llm(p_chat, max_tokens=10, temperature=0.0, top_p=1.0, stop=["}", "\n", "<|im_end|>"])
    probe_rate = 10.0 / max(time.time() - probe_t0, 1e-3)
    print(f"Measured zero-shot LLM throughput: {probe_rate:.1f} posts/sec")
    if probe_rate >= 38.0 and not args.full:
        print("High GPU throughput detected -> upgrading evaluation to ALL 7,784 unseen future holdout posts!")
        target_n = len(test_records)

    eval_records = select_stratified_holdout(test_records, target_n)
    print(f"Running deterministic zero-shot Qwen2.5-0.5B-Instruct inference on {len(eval_records):,} unseen holdout posts (>= 2019-01-15) ...")

    preds_by_pid = {}
    y_true_list = []
    y_llm_list = []
    y_rec_list = []
    parsed_ok_count = 0
    sample_transcripts = []

    t_infer = time.time()
    for idx, r in enumerate(eval_records):
        user_msg, chatml = build_chatml_prompt(r)
        out = llm(
            chatml,
            max_tokens=12,
            temperature=0.0,
            top_p=1.0,
            stop=["}", "\n", "<|im_end|>"],
        )
        raw_txt = out["choices"][0]["text"]
        pred_val, ok = parse_llm_number(raw_txt, fallback_val=r["rolling_mean_5"])
        if ok:
            parsed_ok_count += 1

        pid = r["post_id"]
        preds_by_pid[pid] = int(round(pred_val))
        y_true_list.append(float(r["total_engagements"]))
        y_llm_list.append(float(round(pred_val)))
        y_rec_list.append(float(r["rolling_mean_5"]))

        if len(sample_transcripts) < 12 and (idx % max(1, len(eval_records) // 12) == 0):
            sample_transcripts.append({
                "post_id": pid,
                "creator_id": r["creator_id"],
                "utc_datetime": r["utc_datetime"],
                "prompt": user_msg,
                "raw_llm_completion": "{\"predicted_engagements\": " + raw_txt.strip() + "}",
                "parsed_prediction": int(round(pred_val)),
                "recent_5_post_avg": round(float(r["rolling_mean_5"]), 1),
                "ground_truth_engagements": int(r["total_engagements"]),
            })

        if (idx + 1) % 250 == 0 or (idx + 1) == len(eval_records):
            el = time.time() - t_infer
            print(f"  [{idx+1:,}/{len(eval_records):,}] {(idx+1)/max(el,0.1):.1f} posts/s | parse_rate={parsed_ok_count/(idx+1)*100:.1f}%")

    y_true_arr = np.array(y_true_list, dtype=np.float64)
    y_llm_arr = np.array(y_llm_list, dtype=np.float64)
    y_rec_arr = np.array(y_rec_list, dtype=np.float64)

    llm_metrics = compute_metrics(y_true_arr, y_llm_arr)
    rec_metrics = compute_metrics(y_true_arr, y_rec_arr)
    unique_creators = len({r["creator_id"] for r in eval_records})

    payload = {
        "generated_at_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "gguf_file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "decoding_config": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "mode": "zero-shot greedy JSON completion from identical pre-publish metadata",
        },
        "num_evaluated_holdout_posts": len(eval_records),
        "total_holdout_posts": len(test_records),
        "is_full_holdout": len(eval_records) == len(test_records),
        "num_unique_creators_covered": unique_creators,
        "numeric_parse_success_rate_pct": round((parsed_ok_count / max(len(eval_records), 1)) * 100.0, 2),
        "elapsed_seconds": round(time.time() - t0, 1),
        "real_zeroshot_llm_metrics": llm_metrics,
        "recent_5_post_avg_on_same_posts": rec_metrics,
        "sample_transcripts": sample_transcripts,
        "predictions_by_post_id": preds_by_pid,
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== REAL ZERO-SHOT LLM BASELINE (Qwen2.5-0.5B-Instruct) RESULTS ===")
    print(f"Evaluated posts: {len(eval_records):,} across {unique_creators} creators (parse rate: {payload['numeric_parse_success_rate_pct']}%)")
    print(f"Qwen2.5-0.5B-Instruct Zero-Shot: {llm_metrics}")
    print(f"Creator 5-Post Avg (same posts): {rec_metrics}")
    print(f"Saved cached predictions & transcripts -> {OUT_JSON}")


if __name__ == "__main__":
    main()
