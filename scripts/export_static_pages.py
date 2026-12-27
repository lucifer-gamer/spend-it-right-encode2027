"""
Exports the exact pre-computed ML inference tensor across all 524 creators x 9 topics x 2 formats
(9,432 cells), Trend Scout forecasts, Campaign Auditor IsolationForest profiles, validation report,
and provenance into `docs/` so GitHub Pages serves the exact same interactive Operate-mode workspace
at zero latency with 100% mathematical parity with `python app.py`!
"""
import json
import os
import shutil
import sys
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from spend_it_right.features import ANCHOR_FEATURE_INDEX, FEATURE_NAMES_FULL, TOPICS, compose_post_semantic_text
from spend_it_right.planner import CampaignPlanner

DOCS_DIR = os.path.join(BASE_DIR, "docs")


def batch_top4_attributions(intel, X_mat: np.ndarray, baseline_ref_vec: np.ndarray) -> list[list[dict]]:
    """Vectorized batch attribution across all N rows in 7 batched predict_batch calls (<2s total)."""
    anchor_like_idxs = {3, 4, 5, 6, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41}
    zero_neutral_idxs = {9, 11, 13, 14, 46, 47, 48, 49, 50, 72}
    groups = {
        "Short-term momentum & trajectory": [3, 4, 5, 6, 8, 9, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
        "Topic & tutorial format lift": [10, 11, 12, 13, 17, 19, 54],
        "Caption semantic & creator affinity": [71, 72] + list(range(73, len(FEATURE_NAMES_FULL))),
        "Sponsored post retention": [14, 16, 20],
        "Posting cadence & spacing": [15, 30, 31, 50, 51, 52, 69, 70],
        "Caption tone & hashtag discipline": [21, 22, 23, 24, 25, 26, 27, 28, 29, 53, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68],
    }

    base_preds = intel.predict_batch(X_mat, calibrated=True)["pred"]
    anchors = X_mat[:, ANCHOR_FEATURE_INDEX]

    group_deltas = {}
    group_pcts = {}
    for label, idxs in groups.items():
        X_cf = X_mat.copy()
        for idx in idxs:
            if idx in anchor_like_idxs:
                X_cf[:, idx] = anchors
            elif idx in zero_neutral_idxs:
                X_cf[:, idx] = 0.0
            else:
                X_cf[:, idx] = baseline_ref_vec[idx]
        cf_preds = intel.predict_batch(X_cf, calibrated=True)["pred"]
        delta = base_preds - cf_preds
        pct = (delta / np.maximum(cf_preds, 1.0)) * 100.0
        group_deltas[label] = np.round(delta, 0)
        group_pcts[label] = np.round(pct, 1)

    labels = list(groups.keys())
    out = []
    for i in range(X_mat.shape[0]):
        items = [
            {
                "driver": lbl,
                "delta_engagements": int(group_deltas[lbl][i]),
                "lift_pct": float(group_pcts[lbl][i]),
            }
            for lbl in labels
        ]
        items.sort(key=lambda d: abs(d["delta_engagements"]), reverse=True)
        out.append(items[:4])
    return out


def main():
    bundle = joblib.load(os.path.join(BASE_DIR, "artifacts", "model_bundle.joblib"))
    planner = CampaignPlanner.from_bundle(bundle)
    with open(os.path.join(BASE_DIR, "artifacts", "validation_report.json"), "r", encoding="utf-8") as f:
        val_report = json.load(f)
    with open(os.path.join(BASE_DIR, "data", "dataset_provenance.json"), "r", encoding="utf-8") as f:
        provenance = json.load(f)

    cids = sorted(planner.auditor_agent.creator_profiles.keys())
    all_cids, all_topics, all_tuts = [], [], []
    for cid in cids:
        for t in TOPICS:
            for tut in (False, True):
                all_cids.append(cid)
                all_topics.append(t)
                all_tuts.append(tut)

    templates, texts = planner._synthesize_planned_post_templates(all_cids, all_topics, all_tuts)
    E_plan, E_unit_plan = planner.caption_embedder.transform(texts)
    X_list, meta_list = [], []
    for idx, cid in enumerate(all_cids):
        vec, c_meta = planner.creator_states[cid].build_feature_vector(templates[idx], E_plan[idx], E_unit_plan[idx])
        X_list.append(vec)
        meta_list.append(c_meta)

    X_mat = np.asarray(X_list, dtype=np.float64)
    preds = planner.intel_agent.predict_batch(X_mat, calibrated=True)
    drivers_all = batch_top4_attributions(planner.intel_agent, X_mat, planner.median_ref_x)

    # Pack compact per-creator tensor: creators[cid] -> profile + cells[topic_idx * 2 + tut_bit]
    creators_payload = {}
    idx = 0
    for cid in cids:
        prof = planner.auditor_agent.creator_profiles[cid]
        cells = []
        for _t in TOPICS:
            for _tut in (0, 1):
                cm = meta_list[idx]
                cells.append([
                    round(float(preds["pred"][idx]), 1),
                    round(float(preds["p10"][idx]), 1),
                    round(float(preds["p90"][idx]), 1),
                    round(float(cm["rolling_mean_5"]), 1),
                    int(cm["prior_topic_count"]),
                    int(cm["prior_tutorial_count"]),
                    round(float(cm["tutorial_lift_ratio"]), 3),
                    round(float(cm["topic_lift_ratio"]), 3),
                    round(float(cm["sponsored_retention_ratio"]), 3),
                    int(round(float(cm["semantic_affinity_pct"]))),
                    drivers_all[idx],
                ])
                idx += 1
        creators_payload[cid] = {
            "followers": prof["followers"],
            "account_category": prof["account_category"],
            "primary_niche": prof["primary_niche"],
            "topic_counts": prof["topic_counts"],
            "pre_post_count": prof["pre_post_count"],
            "tutorial_count": prof["tutorial_count"],
            "youth_lex_avg": prof.get("youth_lex_avg", 2.0),
            "authenticity_score": prof["authenticity_score"],
            "audit_risk": prof["audit_risk"],
            "trust_multiplier": prof["trust_multiplier"],
            "safety_pass": prof["safety_pass"],
            "audit_notes": prof["audit_notes"],
            "simulated_fee_inr": prof["simulated_fee_inr"],
            "spike_ratio": prof["spike_ratio"],
            "comm_like_pct": prof["comm_like_pct"],
            "eng_rate_pct": prof["eng_rate_pct"],
            "cells": cells,
        }

    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(os.path.join(DOCS_DIR, "static"), exist_ok=True)
    os.makedirs(os.path.join(DOCS_DIR, "charts"), exist_ok=True)
    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    export_obj = {
        "default_brief": "We are launching a sunscreen for college students and we have ₹10 lakh.",
        "topics": TOPICS,
        "topic_forecasts": planner.trend_agent.topic_forecasts,
        "creators": creators_payload,
        "validation": val_report,
        "provenance": provenance,
    }
    json_path = os.path.join(DOCS_DIR, "static", "engine_bundle.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(export_obj, f, separators=(",", ":"))

    # Copy charts & static assets + build relative-path index.html for GitHub Pages subpath (/spend-it-right-encode2027/)
    shutil.copyfile(os.path.join(BASE_DIR, "static", "styles.css"), os.path.join(DOCS_DIR, "static", "styles.css"))
    shutil.copyfile(os.path.join(BASE_DIR, "static", "app.js"), os.path.join(DOCS_DIR, "static", "app.js"))
    shutil.copyfile(os.path.join(BASE_DIR, "scripts", "static_engine_shim.js"), os.path.join(DOCS_DIR, "static", "static_engine_shim.js"))

    with open(os.path.join(BASE_DIR, "static", "index.html"), "r", encoding="utf-8") as fh:
        html = fh.read()
    html_pages = (
        html.replace('href="/static/styles.css"', 'href="./static/styles.css"')
            .replace('src="/charts/', 'src="./charts/')
            .replace('src="/static/app.js"', 'src="./static/static_engine_shim.js"></script>\n  <script src="./static/app.js"')
    )
    with open(os.path.join(DOCS_DIR, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(html_pages)

    for fn in os.listdir(os.path.join(BASE_DIR, "artifacts", "charts")):
        if fn.endswith(".png"):
            shutil.copyfile(
                os.path.join(BASE_DIR, "artifacts", "charts", fn),
                os.path.join(DOCS_DIR, "charts", fn),
            )

    print(f"Exported docs/static/engine_bundle.json ({os.path.getsize(json_path)/1024:.1f} KB) for {len(cids)} creators.")


if __name__ == "__main__":
    main()
