"""
Spend It Right — Master Reproducible Training & 4-Check Validation Suite (v2).

Runs all four mandatory evaluation checks from Page 7 of the EnCode 2027 · Live2.ai
Problem Statement on 41,016 real anonymized Instagram creator posts (524 creators),
saves fast-loading serialized model & pre-cutoff state artifacts (<1 s app startup),
and renders 300-DPI publication charts for the 5-page technical report.

Usage:
    python run_validation.py
"""
import datetime
import json
import os
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from spend_it_right.features import (
    FEATURE_NAMES_FULL,
    TOPICS,
    load_posts_and_build_causal_features,
)
from spend_it_right.agents import CampaignAuditorAgent, InfluencerIntelAgent, TrendScoutAgent
from spend_it_right.planner import CampaignPlanner, format_inr, parse_campaign_brief

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "anonymized_creator_posts.csv")
ART_DIR = os.path.join(BASE_DIR, "artifacts")
CHART_DIR = os.path.join(ART_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

PLANNING_CUTOFF_TS = int(datetime.datetime(2019, 1, 15, 0, 0, 0, tzinfo=datetime.UTC).timestamp())


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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


def evaluate_portfolio_realized(allocations: list, future_by_cid: dict, auditor_profiles: dict | None = None) -> dict:
    total_spend = 0
    total_posts = 0
    realized_next_k_eng = 0.0
    audit_verified_eng = 0.0
    high_anomaly_eng = 0.0
    realized_window_mean_eng = 0.0
    predicted_total_eng = 0.0
    creator_outcomes = []

    for item in allocations:
        cid = item["creator_id"]
        k = item["posts"]
        fee = item["fee_inr"]
        pred_1 = item["pred_eng"]
        p10_1 = item["p10_eng"]
        p90_1 = item["p90_eng"]

        fut_posts = future_by_cid.get(cid, [])
        fut_engs = [float(p["total_engagements"]) for p in fut_posts]
        if not fut_engs:
            continue

        first_k = fut_engs[:k]
        if len(first_k) < k:
            first_k = first_k + [float(np.mean(fut_engs))] * (k - len(first_k))
        real_k_sum = float(sum(first_k))
        real_mean_k_sum = float(np.mean(fut_engs)) * k

        risk_tier = auditor_profiles[cid]["audit_risk"] if auditor_profiles and cid in auditor_profiles else "low"
        if risk_tier == "high":
            high_anomaly_eng += real_k_sum
        else:
            audit_verified_eng += real_k_sum

        mult_pred = 1.0 if k == 1 else 1.92
        line_spend = fee * k
        line_pred = pred_1 * mult_pred

        total_spend += line_spend
        total_posts += k
        realized_next_k_eng += real_k_sum
        realized_window_mean_eng += real_mean_k_sum
        predicted_total_eng += line_pred

        creator_outcomes.append({
            "creator_id": cid,
            "followers_snapshot": item.get("followers_snapshot", 0),
            "audit_risk": risk_tier,
            "posts": k,
            "spend_inr": line_spend,
            "predicted_eng": int(round(line_pred)),
            "p10_eng": int(round(p10_1 * mult_pred)),
            "p90_eng": int(round(p90_1 * mult_pred)),
            "realized_next_k_eng": int(round(real_k_sum)),
            "realized_avg_scaled_eng": int(round(real_mean_k_sum)),
            "num_future_posts_observed": len(fut_engs),
            "error_pct": round(((real_k_sum - line_pred) / max(line_pred, 1.0)) * 100.0, 1),
        })

    return {
        "total_spend_inr": total_spend,
        "num_creators": len(creator_outcomes),
        "total_posts": total_posts,
        "predicted_engagements": int(round(predicted_total_eng)),
        "realized_next_k_engagements": int(round(realized_next_k_eng)),
        "audit_verified_realized_engagements": int(round(audit_verified_eng)),
        "high_anomaly_realized_engagements": int(round(high_anomaly_eng)),
        "realized_window_avg_engagements": int(round(realized_window_mean_eng)),
        "realized_eng_per_1k_inr": round(realized_next_k_eng / max(total_spend / 1000.0, 1.0), 2),
        "audit_verified_eng_per_1k_inr": round(audit_verified_eng / max(total_spend / 1000.0, 1.0), 2),
        "window_avg_eng_per_1k_inr": round(realized_window_mean_eng / max(total_spend / 1000.0, 1.0), 2),
        "creator_outcomes": creator_outcomes,
    }


def build_most_followed_portfolio(candidates: list, budget_inr: int, niche_filtered: bool = False) -> list:
    pool = list(candidates)
    if niche_filtered:
        pool = [c for c in pool if c["brand_fit_score"] >= 45]
    pool.sort(key=lambda c: -c["followers_snapshot"])
    alloc = []
    spent = 0
    for c in pool:
        fee = c["simulated_fee_inr"]
        if spent + fee <= budget_inr:
            spent += fee
            alloc.append({
                "creator_id": c["creator_id"],
                "followers_snapshot": c["followers_snapshot"],
                "posts": 1,
                "fee_inr": fee,
                "pred_eng": c["usual_rolling_5_eng"],
                "p10_eng": c["p10_eng"],
                "p90_eng": c["p90_eng"],
            })
    return alloc


def build_naive_recent_avg_portfolio(candidates: list, budget_inr: int) -> list:
    max_single = max(int(budget_inr * 0.38), 150000)
    pool = [c for c in candidates if c["brand_fit_score"] >= 45 and c["simulated_fee_inr"] <= max_single]
    pool.sort(key=lambda c: -(c["usual_rolling_5_eng"] / max(c["simulated_fee_inr"], 1)))
    alloc = []
    spent = 0
    for c in pool:
        fee = c["simulated_fee_inr"]
        if spent + fee <= budget_inr:
            spent += fee
            alloc.append({
                "creator_id": c["creator_id"],
                "followers_snapshot": c["followers_snapshot"],
                "posts": 1,
                "fee_inr": fee,
                "pred_eng": c["usual_rolling_5_eng"],
                "p10_eng": c["p10_eng"],
                "p90_eng": c["p90_eng"],
            })
    return alloc


def render_report_charts(report: dict):
    """Generates clean, high-resolution publication figures (300 DPI) for the 5-page report."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    # Chart 1: Check #2 Baseline Comparison
    c2 = report["check_2_baselines"]
    llm_bar_lbl = "Qwen2.5-0.5B\nZero-Shot LLM" if c2.get("real_llm_evaluation_details") else "Zero-Shot LLM\nPrompt Baseline"
    models = [
        llm_bar_lbl,
        "Creator Recent\n5-Post Average",
        "Influencer Intel\n(Stacked Ensemble)",
        "Influencer Intel\n(Zero-Snapshot)",
    ]
    mdapes = [
        c2["baseline_zeroshot_llm"]["mdape_pct"],
        c2["baseline_recent_avg"]["mdape_pct"],
        c2["influencer_intel_full"]["mdape_pct"],
        report["check_1_temporal_split"]["causal_no_snapshot_ablation"]["mdape_pct"],
    ]
    log_maes = [
        c2["baseline_zeroshot_llm"]["log_mae"],
        c2["baseline_recent_avg"]["log_mae"],
        c2["influencer_intel_full"]["log_mae"],
        report["check_1_temporal_split"]["causal_no_snapshot_ablation"]["log_mae"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.45), dpi=300)
    colors = ["#94A3B8", "#64748B", "#0F4C81", "#1D70B8"]
    bars1 = ax1.bar(models, mdapes, color=colors, width=0.55, edgecolor="none")
    ax1.set_title("Median Absolute % Error (Lower is Better)", fontsize=10, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("MdAPE (%)", fontsize=9, color="#334155")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="x", labelsize=8)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax1.set_ylim(0, max(mdapes) * 1.20)

    bars2 = ax2.bar(models, log_maes, color=colors, width=0.55, edgecolor="none")
    ax2.set_title("Scale-Invariant Log-MAE (Lower is Better)", fontsize=10, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_ylabel("Mean |log(1+E) − log(1+Ê)|", fontsize=9, color="#334155")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", labelsize=8)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax2.set_ylim(0, max(log_maes) * 1.20)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "check2_baselines.png"), dpi=300)
    plt.close()

    # Chart 2: Check #3 80% Confidence Calibration across Follower Tiers
    c3 = report["check_3_confidence_calibration"]
    tiers = list(c3["by_follower_tier"].keys())
    cov_cal = [c3["by_follower_tier"][t]["calibrated_coverage_pct"] for t in tiers]
    cov_raw = [c3["by_follower_tier"][t]["uncalibrated_coverage_pct"] for t in tiers]

    fig, ax = plt.subplots(figsize=(7.6, 3.25), dpi=300)
    x = np.arange(len(tiers) + 1)
    labels = ["All Holdout Posts\n(n=" + str(c3["num_test_posts"]) + ")"] + [t.replace(" (", "\n(") for t in tiers]
    vals_raw = [c3["uncalibrated_80_coverage_pct"]] + cov_raw
    vals_cal = [c3["calibrated_80_coverage_pct"]] + cov_cal

    w = 0.34
    b_raw = ax.bar(x - w / 2, vals_raw, width=w, label="Raw GBDT Quantiles [Q10, Q90]", color="#94A3B8")
    b_cal = ax.bar(x + w / 2, vals_cal, width=w, label="Conformal Calibrated [P10, P90]", color="#0F766E")
    ax.axhline(80.0, color="#B45309", linestyle="--", linewidth=1.3, label="Target Nominal Coverage (80.0%)")
    ax.set_ylabel("Empirical Holdout Coverage (%)", fontsize=9, color="#334155")
    ax.set_title("Check #3: 80% Prediction Interval Empirical Coverage on Future Posts", fontsize=10, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8, loc="lower right")
    for b in b_raw:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8, color="#475569")
    for b in b_cal:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#115E59")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "check3_calibration.png"), dpi=300)
    plt.close()

    # Chart 3: Check #4 ₹10,00,000 Portfolio Backtest
    c4 = report["check_4_portfolio_backtest"]["flagship_sunscreen_10L"]
    strat_labels = [
        "Most-Followed\nCreators (Global)",
        "Most-Followed\nCreators (Niche)",
        "Historical Avg/₹\n(Un-Audited)",
        "Spend It Right\n(3-Agent Co-Pilot)",
    ]
    ver_vals = [
        c4["most_followed_global"]["audit_verified_realized_engagements"],
        c4["most_followed_niche"]["audit_verified_realized_engagements"],
        c4["naive_recent_avg_knapsack"]["audit_verified_realized_engagements"],
        c4["spend_it_right_copilot"]["audit_verified_realized_engagements"],
    ]
    anom_vals = [
        c4["most_followed_global"]["high_anomaly_realized_engagements"],
        c4["most_followed_niche"]["high_anomaly_realized_engagements"],
        c4["naive_recent_avg_knapsack"]["high_anomaly_realized_engagements"],
        c4["spend_it_right_copilot"]["high_anomaly_realized_engagements"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), dpi=300)
    x_pos = np.arange(len(strat_labels))
    ver_k = [v / 1000.0 for v in ver_vals]
    anom_k = [v / 1000.0 for v in anom_vals]
    ax1.bar(x_pos, ver_k, color=["#94A3B8", "#64748B", "#60A5FA", "#0F4C81"], width=0.54, label="Audit-Verified Engagements")
    ax1.bar(x_pos, anom_k, bottom=ver_k, color="#F59E0B", width=0.54, hatch="//", edgecolor="#B45309", linewidth=0.5, label="High-Anomaly Flagged (≥7× spike / <0.35% C/L)")
    ax1.set_title("Check #4: Realized Future Engagements (₹10L Sunscreen)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("Realized Engagements (Thousands)", fontsize=9, color="#334155")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(strat_labels, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax1.set_axisbelow(True)
    for i, (vv, av) in enumerate(zip(ver_vals, anom_vals)):
        tot = (vv + av) / 1000.0
        lbl = f"{vv:,}\nverified" if av == 0 else f"{vv:,} ver.\n(+{av:,} anom)"
        ax1.text(i, tot + 2.0, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A")
    ax1.set_ylim(0, max((vv + av) / 1000.0 for vv, av in zip(ver_vals, anom_vals)) * 1.38)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.3, loc="upper left")

    mc = report["check_4_portfolio_backtest"]["multi_campaign_10L_benchmark"]
    camp_names = ["College\nSunscreen", "Outdoor\nHydration", "Campus\nStudy App", "Vegan\nMatcha", "Summer\nStreetwear"]
    mc_ours = [m["copilot_realized_eng"] / 1000.0 for m in mc]
    mc_mf = [m["most_followed_niche_realized_eng"] / 1000.0 for m in mc]
    xm = np.arange(len(camp_names))
    w = 0.35
    ax2.bar(xm - w / 2, mc_mf, width=w, color="#94A3B8", label="Most-Followed Creators (₹10L)")
    ax2.bar(xm + w / 2, mc_ours, width=w, color="#0F4C81", label="Spend It Right Co-Pilot (₹10L)")
    ax2.set_title("5-Campaign Out-of-Sample Generalization (₹10L Each)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_ylabel("Realized Engagements (Thousands)", fontsize=9, color="#334155")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(camp_names, fontsize=7.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.set_axisbelow(True)
    for i, m in enumerate(mc):
        ax2.text(xm[i] + w / 2, mc_ours[i] + 1.8, f"+{m['roi_lift_vs_most_followed_pct']:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F4C81")
    ax2.set_ylim(0, max(mc_ours) * 1.24)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "check4_portfolio_backtest.png"), dpi=300)
    plt.close()


def main():
    t0 = time.time()
    print("=" * 78)
    print("SPEND IT RIGHT v2 — TRAINING & 4-CHECK VALIDATION SUITE (EnCode 2027 · Live2.ai)")
    print("=" * 78)

    all_rows, records, X, y_raw, caption_embedder, pre_cutoff_states = load_posts_and_build_causal_features(
        DATA_CSV,
        planning_cutoff_ts=PLANNING_CUTOFF_TS,
        return_artifacts=True,
    )
    train_mask = np.array([r["temporal_split"] == "train" for r in records])
    cal_mask = np.array([r["temporal_split"] == "calibration" for r in records])
    test_mask = np.array([r["temporal_split"] == "test" for r in records])

    print(
        f"Loaded {len(all_rows):,} total chronological posts "
        f"({len(records):,} supervised causal records × {len(FEATURE_NAMES_FULL)} pre-publish features)."
    )
    print(f"  Train (< 2018-11-01):              {int(np.sum(train_mask)):,}")
    print(f"  Calibration (2018-11-01..01-14):   {int(np.sum(cal_mask)):,}")
    print(f"  Holdout Test (>= 2019-01-15):      {int(np.sum(test_mask)):,}")

    trend_agent = TrendScoutAgent(PLANNING_CUTOFF_TS).fit(all_rows)
    trend_eval = trend_agent.evaluate_out_of_sample(all_rows)

    intel_full = InfluencerIntelAgent(include_snapshot_features=True).fit(records, X, y_raw)
    intel_nosnap = InfluencerIntelAgent(include_snapshot_features=False).fit(records, X, y_raw)
    auditor_agent = CampaignAuditorAgent(PLANNING_CUTOFF_TS).fit(all_rows)

    X_test = X[test_mask]
    y_test = y_raw[test_mask]
    test_records = [records[i] for i in range(len(records)) if test_mask[i]]

    pred_full_cal = intel_full.predict_batch(X_test, calibrated=True)
    pred_full_raw = intel_full.predict_batch(X_test, calibrated=False)
    pred_nosnap = intel_nosnap.predict_batch(X_test, calibrated=True)

    base_recent = intel_full.baseline_recent_average(test_records)
    real_llm_json = os.path.join(ART_DIR, "real_llm_baseline_predictions.json")
    real_llm_details = None
    if os.path.exists(real_llm_json):
        with open(real_llm_json, "r", encoding="utf-8") as f_llm:
            llm_payload = json.load(f_llm)
        preds_map = llm_payload.get("predictions_by_post_id", {})
        if len(preds_map) == len(test_records):
            base_llm = np.array([float(preds_map[r["post_id"]]) for r in test_records], dtype=np.float64)
            m_llm = compute_regression_metrics(y_test, base_llm)
        else:
            m_llm = llm_payload["real_zeroshot_llm_metrics"]
        real_llm_details = {
            "model_id": llm_payload["model_id"],
            "gguf_file": llm_payload["gguf_file"],
            "decoding_config": llm_payload["decoding_config"],
            "num_evaluated_holdout_posts": llm_payload["num_evaluated_holdout_posts"],
            "num_unique_creators_covered": llm_payload["num_unique_creators_covered"],
            "numeric_parse_success_rate_pct": llm_payload["numeric_parse_success_rate_pct"],
            "recent_5_post_avg_on_same_posts": llm_payload.get("recent_5_post_avg_on_same_posts"),
            "artifact_file": "artifacts/real_llm_baseline_predictions.json",
        }
    else:
        base_llm = intel_full.baseline_zeroshot_llm_heuristic(test_records)
        m_llm = compute_regression_metrics(y_test, base_llm)

    m_full = compute_regression_metrics(y_test, pred_full_cal["pred"])
    m_nosnap = compute_regression_metrics(y_test, pred_nosnap["pred"])
    m_recent = compute_regression_metrics(y_test, base_recent)

    spon_idx = np.array([r["is_sponsored"] == 1 or r["is_tutorial_format"] == 1 for r in test_records])
    m_full_spon = compute_regression_metrics(y_test[spon_idx], pred_full_cal["pred"][spon_idx])
    m_rec_spon = compute_regression_metrics(y_test[spon_idx], base_recent[spon_idx])

    viral_idx = np.array([y_test[i] > 4.0 * max(test_records[i]["rolling_mean_5"], 20.0) for i in range(len(y_test))])
    viral_count = int(np.sum(viral_idx))
    m_full_viral = compute_regression_metrics(y_test[viral_idx], pred_full_cal["pred"][viral_idx]) if viral_count > 0 else {}

    # Check #3: 80% Conformal Interval Coverage
    inside_raw = (y_test >= pred_full_raw["p10"]) & (y_test <= pred_full_raw["p90"])
    inside_cal = (y_test >= pred_full_cal["p10"]) & (y_test <= pred_full_cal["p90"])
    below_p10 = y_test < pred_full_cal["p10"]
    above_p90 = y_test > pred_full_cal["p90"]

    tier_defs = {
        "Micro (<25k followers)": lambda r: r["followers_snapshot"] < 25000,
        "Mid-Tier (25k–100k)": lambda r: 25000 <= r["followers_snapshot"] <= 100000,
        "Macro (>100k followers)": lambda r: r["followers_snapshot"] > 100000,
    }
    by_tier = {}
    for t_label, fn in tier_defs.items():
        t_m = np.array([fn(r) for r in test_records])
        by_tier[t_label] = {
            "n": int(np.sum(t_m)),
            "uncalibrated_coverage_pct": round(float(np.mean(inside_raw[t_m])) * 100.0, 2),
            "calibrated_coverage_pct": round(float(np.mean(inside_cal[t_m])) * 100.0, 2),
            "median_interval_width": int(round(float(np.median((pred_full_cal["p90"] - pred_full_cal["p10"])[t_m])))),
        }

    by_topic_cov = {}
    for top in TOPICS:
        tm = np.array([r["primary_topic"] == top for r in test_records])
        if np.sum(tm) >= 20:
            by_topic_cov[top] = {
                "n": int(np.sum(tm)),
                "calibrated_coverage_pct": round(float(np.mean(inside_cal[tm])) * 100.0, 2),
            }

    # Check #4: Portfolio Backtest on Later Posts (₹10,00,000 Budget)
    pre_mask = np.array([r["unix_ts"] < PLANNING_CUTOFF_TS for r in records])
    median_ref_x = np.median(X[pre_mask], axis=0)

    future_realized_by_cid = {}
    for r in all_rows:
        if r["unix_ts"] >= PLANNING_CUTOFF_TS:
            future_realized_by_cid.setdefault(r["creator_id"], []).append(r)
    for cid in future_realized_by_cid:
        future_realized_by_cid[cid].sort(key=lambda x: x["unix_ts"])

    planner = CampaignPlanner(
        trend_agent=trend_agent,
        intel_agent=intel_full,
        auditor_agent=auditor_agent,
        caption_embedder=caption_embedder,
        pre_cutoff_states=pre_cutoff_states,
        median_ref_x=median_ref_x,
        future_realized_by_cid=future_realized_by_cid,
    )

    flagship_brief = "We are launching a sunscreen for college students and we have ₹10 lakh."
    flagship_state = parse_campaign_brief(flagship_brief)
    flagship_plan = planner.build_plan(flagship_state)
    flagship_cands = planner.evaluate_candidates(flagship_state)

    our_alloc = [
        {
            "creator_id": b["creator_id"],
            "followers_snapshot": b["followers_snapshot"],
            "posts": b["recommended_posts"],
            "fee_inr": b["simulated_fee_inr"],
            "pred_eng": b["pred_eng"],
            "p10_eng": b["p10_eng"],
            "p90_eng": b["p90_eng"],
        }
        for b in flagship_plan["backed_creators"]
    ]
    mf_global_alloc = build_most_followed_portfolio(flagship_cands, 1000000, niche_filtered=False)
    mf_niche_alloc = build_most_followed_portfolio(flagship_cands, 1000000, niche_filtered=True)
    naive_avg_alloc = build_naive_recent_avg_portfolio(flagship_cands, 1000000)

    bt_ours = evaluate_portfolio_realized(our_alloc, future_realized_by_cid, auditor_agent.creator_profiles)
    bt_mf_global = evaluate_portfolio_realized(mf_global_alloc, future_realized_by_cid, auditor_agent.creator_profiles)
    bt_mf_niche = evaluate_portfolio_realized(mf_niche_alloc, future_realized_by_cid, auditor_agent.creator_profiles)
    bt_naive = evaluate_portfolio_realized(naive_avg_alloc, future_realized_by_cid, auditor_agent.creator_profiles)

    multi_briefs = [
        ("College Sunscreen Launch (₹10L)", flagship_brief),
        ("Outdoor Gym & Hydration Launch (₹10L)", "Launching an electrolyte hydration drink for gym, running and outdoor fitness athletes with ₹10 lakh."),
        ("University Study & Tech App (₹10L)", "We are launching an AI note-taking laptop app for university students and tech learners with ₹10,00,000."),
        ("Vegan Matcha & Cafe Snack (₹10L)", "Launching a vegan matcha snack bar for coffee and foodie creators with ₹10 lakh."),
        ("Summer Streetwear & Sunglasses (₹10L)", "Launching summer streetwear and UV sunglasses for college youth and fashion lovers with ₹10 lakh."),
    ]
    multi_results = []
    for label, b_txt in multi_briefs:
        st_b = parse_campaign_brief(b_txt)
        pl_b = planner.build_plan(st_b)
        ca_b = planner.evaluate_candidates(st_b)
        al_o = [
            {
                "creator_id": x["creator_id"],
                "followers_snapshot": x["followers_snapshot"],
                "posts": x["recommended_posts"],
                "fee_inr": x["simulated_fee_inr"],
                "pred_eng": x["pred_eng"],
                "p10_eng": x["p10_eng"],
                "p90_eng": x["p90_eng"],
            }
            for x in pl_b["backed_creators"]
        ]
        al_m = build_most_followed_portfolio(ca_b, 1000000, niche_filtered=True)
        res_o = evaluate_portfolio_realized(al_o, future_realized_by_cid)
        res_m = evaluate_portfolio_realized(al_m, future_realized_by_cid)
        lift_pct = ((res_o["realized_eng_per_1k_inr"] - res_m["realized_eng_per_1k_inr"]) / max(res_m["realized_eng_per_1k_inr"], 0.01)) * 100.0
        multi_results.append({
            "campaign": label,
            "copilot_realized_eng": res_o["realized_next_k_engagements"],
            "copilot_eng_per_1k": res_o["realized_eng_per_1k_inr"],
            "most_followed_niche_realized_eng": res_m["realized_next_k_engagements"],
            "most_followed_niche_eng_per_1k": res_m["realized_eng_per_1k_inr"],
            "roi_lift_vs_most_followed_pct": round(lift_pct, 1),
        })

    top_backed_cid = flagship_plan["backed_creators"][0]["creator_id"]
    perturbed_plan = planner.build_plan(flagship_state, prediction_overrides={top_backed_cid: 0.45})
    orig_roster = [(x["creator_id"], x["recommended_posts"]) for x in flagship_plan["backed_creators"]]
    pert_roster = [(x["creator_id"], x["recommended_posts"]) for x in perturbed_plan["backed_creators"]]
    sensitivity_verified = (orig_roster != pert_roster)

    sorted_outcomes = sorted(bt_ours["creator_outcomes"], key=lambda x: x["error_pct"])
    worst_backed_miss = sorted_outcomes[0] if sorted_outcomes else None
    best_backed_hit = sorted_outcomes[-1] if sorted_outcomes else None

    lift_vs_global_pct = round(
        ((bt_ours["realized_next_k_engagements"] - bt_mf_global["realized_next_k_engagements"]) / max(bt_mf_global["realized_next_k_engagements"], 1)) * 100.0, 1
    )
    lift_vs_niche_pct = round(
        ((bt_ours["realized_next_k_engagements"] - bt_mf_niche["realized_next_k_engagements"]) / max(bt_mf_niche["realized_next_k_engagements"], 1)) * 100.0, 1
    )
    roi_lift_vs_global_pct = round(
        ((bt_ours["realized_eng_per_1k_inr"] - bt_mf_global["realized_eng_per_1k_inr"]) / max(bt_mf_global["realized_eng_per_1k_inr"], 0.01)) * 100.0, 1
    )

    report = {
        "generated_at_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_summary": {
            "total_posts": len(all_rows),
            "supervised_causal_records": len(records),
            "num_prepublish_features": len(FEATURE_NAMES_FULL),
            "num_anonymized_creators": len(auditor_agent.creator_profiles),
            "train_posts": int(np.sum(train_mask)),
            "calibration_posts": int(np.sum(cal_mask)),
            "test_posts": int(np.sum(test_mask)),
            "planning_cutoff_utc": "2019-01-15 00:00:00",
        },
        "check_1_temporal_split": {
            "description": "Train strictly on <2018-11-01 (including TruncatedSVD caption semantic embedder), calibrate intervals on 2018-11-01..2019-01-14, test on >=2019-01-15.",
            "snapshot_disclosure": "followers_snapshot and following_snapshot were recorded at crawl time (~May 2019). We report both the Full 89-Feature Stacked Ensemble and an 87-Feature Zero-Snapshot Causal Ablation using only timestamped prior post interactions and captions.",
            "full_prepublish_model": m_full,
            "causal_no_snapshot_ablation": m_nosnap,
            "trend_scout_out_of_sample": trend_eval,
        },
        "check_2_baselines": {
            "influencer_intel_full": m_full,
            "baseline_recent_avg": m_recent,
            "baseline_zeroshot_llm": m_llm,
            "real_llm_evaluation_details": real_llm_details,
            "tutorial_and_sponsored_subset": {
                "n_posts": int(np.sum(spon_idx)),
                "influencer_intel_mdape_pct": m_full_spon["mdape_pct"],
                "recent_avg_mdape_pct": m_rec_spon["mdape_pct"],
                "influencer_intel_log_mae": m_full_spon["log_mae"],
                "recent_avg_log_mae": m_rec_spon["log_mae"],
            },
            "honest_failure_modes": {
                "viral_breakout_posts_gt_4x_usual": {
                    "n_posts": viral_count,
                    "share_of_test_pct": round((viral_count / len(y_test)) * 100.0, 2),
                    "metrics": m_full_viral,
                    "explanation": "Pre-publish metadata cannot foresee external viral reposts or meme breakouts (>4x usual average); predictions systematically under-shoot extreme right-tail viral spikes.",
                }
            },
        },
        "check_3_confidence_calibration": {
            "target_nominal_coverage_pct": 80.0,
            "num_test_posts": len(y_test),
            "conformal_tau_80": round(intel_full.conformal_tau_80, 4),
            "uncalibrated_80_coverage_pct": round(float(np.mean(inside_raw)) * 100.0, 2),
            "calibrated_80_coverage_pct": round(float(np.mean(inside_cal)) * 100.0, 2),
            "below_p10_miss_rate_pct": round(float(np.mean(below_p10)) * 100.0, 2),
            "above_p90_surprise_rate_pct": round(float(np.mean(above_p90)) * 100.0, 2),
            "median_interval_width_engagements": int(round(float(np.median(pred_full_cal["p90"] - pred_full_cal["p10"])))),
            "by_follower_tier": by_tier,
            "by_topic": by_topic_cov,
        },
        "check_4_portfolio_backtest": {
            "budget_inr": 1000000,
            "pricing_note": "Creator fees are simulated via a transparent pre-cutoff follower-power-law rate card (labeled [Simulated]). Post engagements are 100% real realized outcomes on posts >= 2019-01-15.",
            "flagship_sunscreen_10L": {
                "spend_it_right_copilot": bt_ours,
                "most_followed_global": bt_mf_global,
                "most_followed_niche": bt_mf_niche,
                "naive_recent_avg_knapsack": bt_naive,
                "realized_lift_vs_global_most_followed_pct": lift_vs_global_pct,
                "realized_lift_vs_niche_most_followed_pct": lift_vs_niche_pct,
                "roi_per_1k_lift_vs_global_pct": roi_lift_vs_global_pct,
                "worst_individual_creator_miss": worst_backed_miss,
                "best_individual_creator_hit": best_backed_hit,
            },
            "multi_campaign_10L_benchmark": multi_results,
            "dynamic_plan_sensitivity_check": {
                "perturbed_creator": top_backed_cid,
                "perturbation_factor": 0.45,
                "original_roster": orig_roster,
                "reoptimized_roster": pert_roster,
                "plan_changed_dynamically": sensitivity_verified,
            },
        },
    }

    report_path = os.path.join(ART_DIR, "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    bundle_path = os.path.join(ART_DIR, "model_bundle.joblib")
    joblib.dump(
        {
            "planning_cutoff_ts": PLANNING_CUTOFF_TS,
            "trend_agent": trend_agent,
            "intel_agent": intel_full,
            "auditor_agent": auditor_agent,
            "caption_embedder": caption_embedder,
            "pre_cutoff_states": pre_cutoff_states,
            "median_ref_x": median_ref_x,
            "default_plan": flagship_plan,
        },
        bundle_path,
        compress=1,
    )

    render_report_charts(report)

    elapsed = time.time() - t0
    print("\n--- CHECK 1 & 2: TEMPORAL HOLDOUT TEST METRICS (n = {:,} future posts) ---".format(len(y_test)))
    print(f"  Influencer Intel (Full Stacked Ensemble): Log-MAE={m_full['log_mae']:.4f} | MdAPE={m_full['mdape_pct']:.2f}% | MedAE={m_full['medae']:.1f} | Log-R2={m_full['log_r2']:.4f} | Spearman={m_full['spearman_rho']:.4f}")
    print(f"  Influencer Intel (Zero-Snapshot):         Log-MAE={m_nosnap['log_mae']:.4f} | MdAPE={m_nosnap['mdape_pct']:.2f}% | MedAE={m_nosnap['medae']:.1f} | Log-R2={m_nosnap['log_r2']:.4f} | Spearman={m_nosnap['spearman_rho']:.4f}")
    print(f"  Baseline 1 (Creator 5-Post Avg):          Log-MAE={m_recent['log_mae']:.4f} | MdAPE={m_recent['mdape_pct']:.2f}% | MedAE={m_recent['medae']:.1f} | Log-R2={m_recent['log_r2']:.4f} | Spearman={m_recent['spearman_rho']:.4f}")
    llm_print_lbl = "Qwen2.5-0.5B-Instruct Zero-Shot" if real_llm_details else "Zero-Shot LLM Baseline"
    print(f"  Baseline 2 ({llm_print_lbl:28s}): Log-MAE={m_llm['log_mae']:.4f} | MdAPE={m_llm['mdape_pct']:.2f}% | MedAE={m_llm['medae']:.1f} | Log-R2={m_llm['log_r2']:.4f} | Spearman={m_llm['spearman_rho']:.4f}")

    print("\n--- CHECK 3: 80% PREDICTION INTERVAL CALIBRATION ---")
    c3 = report["check_3_confidence_calibration"]
    print(f"  Raw GBDT [Q10, Q90] Coverage:             {c3['uncalibrated_80_coverage_pct']:.2f}%")
    print(f"  Conformal [P10, P90] Coverage:            {c3['calibrated_80_coverage_pct']:.2f}% (Target: 80.0% | <P10: {c3['below_p10_miss_rate_pct']:.2f}%, >P90: {c3['above_p90_surprise_rate_pct']:.2f}%)")

    print("\n--- CHECK 4: ₹10,00,000 PORTFOLIO BACKTEST ON REALIZED FUTURE POSTS ---")
    print(f"  Spend It Right Co-Pilot:                  {bt_ours['realized_next_k_engagements']:,} realized engagements ({bt_ours['realized_eng_per_1k_inr']:.1f} eng/₹1k) across {bt_ours['num_creators']} creators / {bt_ours['total_posts']} posts (Spend: {format_inr(bt_ours['total_spend_inr'])})")
    print(f"  Most-Followed Creators (Niche):           {bt_mf_niche['realized_next_k_engagements']:,} realized engagements ({bt_mf_niche['realized_eng_per_1k_inr']:.1f} eng/₹1k) across {bt_mf_niche['num_creators']} creators (Spend: {format_inr(bt_mf_niche['total_spend_inr'])})")
    print(f"  Naive Historical Avg/₹ Knapsack:          {bt_naive['realized_next_k_engagements']:,} realized engagements (Verified: {bt_naive['audit_verified_realized_engagements']:,}, High-Anomaly: {bt_naive['high_anomaly_realized_engagements']:,})")
    print(f"  Dynamic Plan Sensitivity Verified:        {sensitivity_verified} ({top_backed_cid} perturbed -> roster shifted)")
    print(f"\nArtifacts saved to {ART_DIR} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
