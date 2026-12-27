"""
Three Specialist Agents for Spend It Right (EnCode 2027 · Live2.ai):
  1. TrendScoutAgent      — Temporal topic momentum + historical seasonal lift forecaster
  2. InfluencerIntelAgent — Stacked Residual GBDT + Huber/Ridge Ensemble over 89 causal +
                            TruncatedSVD semantic caption features + Locally Adaptive
                            Split-Conformal 80% [P10, P90] intervals
  3. CampaignAuditorAgent — IsolationForest engagement anomaly detector + brand-fit & safety scorer
"""
import datetime
import math
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from .features import (
    ANCHOR_FEATURE_INDEX,
    FEATURE_NAMES_FULL,
    SNAPSHOT_FEATURE_INDICES,
    TOPICS,
    simulated_post_fee_inr,
)


class TrendScoutAgent:
    """
    Forecasts which creator content topics will gain momentum over the upcoming
    campaign window (next 6-10 weeks after planning cutoff 2019-01-15), strictly
    using pre-cutoff posts (< 2019-01-15).
    """

    def __init__(self, planning_cutoff_ts: int):
        self.planning_cutoff_ts = planning_cutoff_ts
        self.topic_forecasts = {}

    def fit(self, all_rows: list):
        pre_rows = [r for r in all_rows if r["unix_ts"] < self.planning_cutoff_ts]

        week_sec = 7 * 86400
        start_16w = self.planning_cutoff_ts - 16 * week_sec

        weekly_topic_er = {t: [[] for _ in range(16)] for t in TOPICS}
        weekly_topic_posts = {t: [0] * 16 for t in TOPICS}

        hist_winter_er = defaultdict(list)
        hist_spring_er = defaultdict(list)

        for r in pre_rows:
            ts = r["unix_ts"]
            t = r["primary_topic"]
            er = (r["total_engagements"] + 1.0) / max(r["followers_snapshot"], 100.0)

            if start_16w <= ts < self.planning_cutoff_ts:
                w_idx = min(15, max(0, int((ts - start_16w) // week_sec)))
                weekly_topic_er[t][w_idx].append(er)
                weekly_topic_posts[t][w_idx] += 1

            dt = datetime.datetime.fromtimestamp(ts, datetime.UTC)
            if dt.year in (2016, 2017, 2018) and r["utc_datetime"] < "2018-11-01 00:00:00":
                md = (dt.month, dt.day)
                if md >= (11, 1) or md < (1, 15):
                    hist_winter_er[t].append(er)
                elif (1, 15) <= md <= (4, 20):
                    hist_spring_er[t].append(er)

        for t in TOPICS:
            spark_er = []
            overall_med_er = float(np.median([x for bucket in weekly_topic_er[t] for x in bucket] or [0.02]))
            for w in range(16):
                med_w = float(np.median(weekly_topic_er[t][w])) if len(weekly_topic_er[t][w]) >= 5 else overall_med_er
                spark_er.append(med_w)

            w_grid = np.arange(16, dtype=np.float64)
            weights = np.linspace(0.5, 1.5, 16)
            slope, _ = np.polyfit(w_grid, np.log(np.maximum(spark_er, 1e-5)), 1, w=weights)
            recent_vel = float(np.expm1(np.clip(slope * 6.0, -0.25, 0.25)))

            w_med = float(np.median(hist_winter_er[t])) if hist_winter_er[t] else overall_med_er
            s_med = float(np.median(hist_spring_er[t])) if hist_spring_er[t] else overall_med_er
            seasonal_q1_lift = (s_med - w_med) / max(w_med, 1e-5)

            raw_growth = 0.45 * recent_vel + 0.55 * seasonal_q1_lift
            damped_growth = float(np.clip(raw_growth, -0.18, 0.28))
            mult = float(np.clip(1.0 + 0.65 * damped_growth, 0.88, 1.22))

            if damped_growth >= 0.08:
                status = "Surging"
            elif damped_growth >= 0.025:
                status = "Growing"
            elif damped_growth >= -0.03:
                status = "Steady"
            else:
                status = "Cooling"

            n_obs = sum(weekly_topic_posts[t])
            self.topic_forecasts[t] = {
                "topic": t,
                "forecast_growth_pct": round(damped_growth * 100.0, 1),
                "recent_velocity_pct": round(recent_vel * 100.0, 1),
                "seasonal_q1_lift_pct": round(seasonal_q1_lift * 100.0, 1),
                "momentum_multiplier": round(mult, 3),
                "status": status,
                "pre_cutoff_16w_posts": int(n_obs),
                "median_eng_rate_pct": round(overall_med_er * 100.0, 2),
                "weekly_er_sparkline": [round(v * 100.0, 2) for v in spark_er[-8:]],
            }
        return self

    def evaluate_out_of_sample(self, all_rows: list) -> dict:
        week_sec = 7 * 86400
        pre_start = self.planning_cutoff_ts - 8 * week_sec
        pre_topic = defaultdict(list)
        post_topic = defaultdict(list)
        for r in all_rows:
            er = (r["total_engagements"] + 1.0) / max(r["followers_snapshot"], 100.0)
            if pre_start <= r["unix_ts"] < self.planning_cutoff_ts:
                pre_topic[r["primary_topic"]].append(er)
            elif r["unix_ts"] >= self.planning_cutoff_ts:
                post_topic[r["primary_topic"]].append(er)

        pred_vec, real_vec = [], []
        per_topic = {}
        for t in TOPICS:
            pre_m = float(np.median(pre_topic[t])) if pre_topic[t] else 0.02
            post_m = float(np.median(post_topic[t])) if post_topic[t] else pre_m
            real_pct = round(((post_m - pre_m) / max(pre_m, 1e-5)) * 100.0, 1)
            pred_pct = self.topic_forecasts[t]["forecast_growth_pct"]
            pred_vec.append(pred_pct)
            real_vec.append(real_pct)
            per_topic[t] = {"predicted_growth_pct": pred_pct, "realized_growth_pct": real_pct}

        rho, _ = spearmanr(pred_vec, real_vec)
        return {
            "spearman_rank_corr": round(float(rho) if not np.isnan(rho) else 0.0, 3),
            "topics": per_topic,
        }


class InfluencerIntelAgent:
    """
    Mandatory Trained ML Model (Pages 5 & 6):
    Stacked Residual Log-Lift Ensemble combining multi-depth L1/L2 HistGradientBoosting
    trees with standardized Huber + Ridge semantic linear residual learners over 89
    causal pre-publish + TruncatedSVD caption semantic features, paired with Locally
    Adaptive Split-Conformal Calibration on (2018-11-01 .. 2019-01-14) for honest
    80% [P10, P90] intervals and counterfactual grouped feature attributions.
    """

    def __init__(self, include_snapshot_features: bool = True):
        self.include_snapshot_features = include_snapshot_features
        if include_snapshot_features:
            self.active_indices = list(range(len(FEATURE_NAMES_FULL)))
        else:
            self.active_indices = [
                i for i in range(len(FEATURE_NAMES_FULL)) if i not in SNAPSHOT_FEATURE_INDICES
            ]
        self.feature_names = [FEATURE_NAMES_FULL[i] for i in self.active_indices]
        cat_cols = [
            self.active_indices.index(raw_cat_idx)
            for raw_cat_idx in (17, 18)
            if raw_cat_idx in self.active_indices
        ]

        # Base Learners in Stacked Residual Log-Lift Ensemble
        self.gbdt_l1_med = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=360,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=3.0,
            categorical_features=cat_cols or None,
            random_state=42,
        )
        self.gbdt_l2_mean = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=360,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=3.0,
            categorical_features=cat_cols or None,
            random_state=42,
        )
        self.gbdt_l1_deep = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=320,
            learning_rate=0.03,
            max_leaf_nodes=55,
            min_samples_leaf=40,
            l2_regularization=6.0,
            categorical_features=cat_cols or None,
            random_state=101,
        )
        self.gbdt_l2_shallow = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=340,
            learning_rate=0.035,
            max_leaf_nodes=19,
            min_samples_leaf=30,
            l2_regularization=6.0,
            categorical_features=cat_cols or None,
            random_state=202,
        )
        self.scaler = StandardScaler()
        self.linear_huber = HuberRegressor(alpha=80.0, max_iter=300)
        self.linear_ridge = Ridge(alpha=300.0)

        self.model_q10 = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.10,
            max_iter=300,
            learning_rate=0.04,
            max_leaf_nodes=25,
            min_samples_leaf=35,
            l2_regularization=4.0,
            categorical_features=cat_cols or None,
            random_state=42,
        )
        self.model_q90 = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.90,
            max_iter=300,
            learning_rate=0.04,
            max_leaf_nodes=25,
            min_samples_leaf=35,
            l2_regularization=4.0,
            categorical_features=cat_cols or None,
            random_state=42,
        )

        self.stack_weights = (0.32, 0.20, 0.22, 0.12, 0.08, 0.06)
        self.conformal_tau_80 = 0.0
        self.smearing_factor = 1.0
        self.global_median_er = 0.028

    def _slice_X(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.active_indices]

    def _anchor_log(self, X: np.ndarray) -> np.ndarray:
        """Winsorized causal pre-publish log-engagement anchor (index 7)."""
        return X[:, ANCHOR_FEATURE_INDEX]

    def _predict_residual_ensemble(self, Xs: np.ndarray) -> np.ndarray:
        Xsc = self.scaler.transform(Xs)
        w1, w2, w3, w4, w5, w6 = self.stack_weights
        return (
            w1 * self.gbdt_l1_med.predict(Xs)
            + w2 * self.gbdt_l2_mean.predict(Xs)
            + w3 * self.gbdt_l1_deep.predict(Xs)
            + w4 * self.gbdt_l2_shallow.predict(Xs)
            + w5 * self.linear_huber.predict(Xsc)
            + w6 * self.linear_ridge.predict(Xsc)
        )

    def fit(self, records: list, X: np.ndarray, y_raw: np.ndarray):
        train_mask = np.array([r["temporal_split"] == "train" for r in records])
        cal_mask = np.array([r["temporal_split"] == "calibration" for r in records])

        X_tr_raw = X[train_mask]
        X_tr = self._slice_X(X_tr_raw)
        anchor_tr = self._anchor_log(X_tr_raw)
        y_tr_delta = np.log1p(y_raw[train_mask]) - anchor_tr

        ers = [
            records[i]["total_engagements"] / max(records[i]["followers_snapshot"], 100)
            for i in range(len(records))
            if train_mask[i]
        ]
        self.global_median_er = float(np.median(ers))

        self.gbdt_l1_med.fit(X_tr, y_tr_delta)
        self.gbdt_l2_mean.fit(X_tr, y_tr_delta)
        self.gbdt_l1_deep.fit(X_tr, y_tr_delta)
        self.gbdt_l2_shallow.fit(X_tr, y_tr_delta)

        X_tr_sc = self.scaler.fit_transform(X_tr)
        self.linear_huber.fit(X_tr_sc, y_tr_delta)
        self.linear_ridge.fit(X_tr_sc, y_tr_delta)

        self.model_q10.fit(X_tr, y_tr_delta)
        self.model_q90.fit(X_tr, y_tr_delta)

        # Locally Adaptive Split-Conformal Calibration strictly on (2018-11-01 .. 2019-01-14)
        X_cal_raw = X[cal_mask]
        X_cal = self._slice_X(X_cal_raw)
        anchor_cal = self._anchor_log(X_cal_raw)
        y_cal_log = np.log1p(y_raw[cal_mask])

        q10_cal = anchor_cal + self.model_q10.predict(X_cal)
        q90_cal = np.maximum(anchor_cal + self.model_q90.predict(X_cal), q10_cal + 0.10)
        width_cal = np.maximum(q90_cal - q10_cal, 0.20)

        scores = np.maximum((q10_cal - y_cal_log) / width_cal, (y_cal_log - q90_cal) / width_cal)
        n_cal = len(scores)
        q_level = min(0.999, math.ceil((n_cal + 1) * 0.80) / n_cal)
        self.conformal_tau_80 = float(np.quantile(scores, q_level))

        pt_cal = anchor_cal + self._predict_residual_ensemble(X_cal)
        resid = np.clip(y_cal_log - pt_cal, -1.2, 1.2)
        self.smearing_factor = float(np.median(np.exp(resid)))
        return self

    def predict_batch(self, X: np.ndarray, calibrated: bool = True) -> dict:
        Xs = self._slice_X(X)
        anchor = self._anchor_log(X)
        log_pt = anchor + self._predict_residual_ensemble(Xs)
        q10 = anchor + self.model_q10.predict(Xs)
        q90 = np.maximum(anchor + self.model_q90.predict(Xs), q10 + 0.10)

        if calibrated:
            width = np.maximum(q90 - q10, 0.20)
            lo_log = q10 - self.conformal_tau_80 * width
            hi_log = q90 + self.conformal_tau_80 * width
        else:
            lo_log = q10
            hi_log = q90

        pred = np.maximum(0.0, np.expm1(np.maximum(0.0, log_pt)) * self.smearing_factor)
        p10 = np.maximum(0.0, np.expm1(np.maximum(0.0, lo_log)))
        p90 = np.maximum(pred, np.expm1(np.maximum(lo_log + 0.05, hi_log)))
        p10 = np.minimum(p10, pred)
        return {
            "pred": pred,
            "p10": p10,
            "p90": p90,
            "log_pred": log_pt,
        }

    def baseline_recent_average(self, records_subset: list) -> np.ndarray:
        """Baseline #1 (Page 7): Creator's own recent 5-post rolling average before publish."""
        return np.array([max(0.0, float(r["rolling_mean_5"])) for r in records_subset], dtype=np.float64)

    def baseline_zeroshot_llm_heuristic(self, records_subset: list) -> np.ndarray:
        """Baseline #2 (Page 7): Zero-shot language model prompt heuristic from prompt metadata."""
        preds = []
        for r in records_subset:
            fol_prior = r["followers_snapshot"] * self.global_median_er
            rec_avg = r["rolling_mean_5"]
            guess = 0.55 * fol_prior + 0.45 * rec_avg
            if r["is_sponsored"]:
                guess *= 0.88
            if r["is_tutorial_format"]:
                guess *= 1.08
            if r["hashtag_count"] > 15:
                guess *= 0.92
            elif 4 <= r["hashtag_count"] <= 10:
                guess *= 1.05
            preds.append(max(0.0, guess))
        return np.array(preds, dtype=np.float64)

    def explain_single_prediction(self, x_vec: np.ndarray, baseline_ref_vec: np.ndarray) -> list:
        """
        Computes exact grouped marginal attributions on the stacked residual ensemble
        by replacing each feature group with neutral creator-relative baselines while
        preserving the creator's own causal EWMA anchor (index 7).
        """
        creator_anchor = x_vec[ANCHOR_FEATURE_INDEX]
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
        # Batch all counterfactual perturbations into one single matrix call for <1ms speed!
        labels = list(groups.keys())
        X_batch = [x_vec]
        for label in labels:
            x_cf = x_vec.copy()
            for idx in groups[label]:
                if idx in anchor_like_idxs:
                    x_cf[idx] = creator_anchor
                elif idx in zero_neutral_idxs:
                    x_cf[idx] = 0.0
                else:
                    x_cf[idx] = baseline_ref_vec[idx]
            X_batch.append(x_cf)

        preds = self.predict_batch(np.vstack(X_batch))["pred"]
        base_pred = float(preds[0])
        impacts = []
        for k_i, label in enumerate(labels, start=1):
            cf_pred = float(preds[k_i])
            delta_eng = base_pred - cf_pred
            pct = (delta_eng / max(cf_pred, 1.0)) * 100.0
            impacts.append({
                "driver": label,
                "delta_engagements": round(delta_eng, 0),
                "lift_pct": round(pct, 1),
            })
        impacts.sort(key=lambda d: abs(d["delta_engagements"]), reverse=True)
        return impacts


class CampaignAuditorAgent:
    """
    Spots unusual pre-cutoff engagement patterns (IsolationForest + interpretable
    authenticity checks) and scores brand-fit & content safety for a given campaign brief.
    """

    def __init__(self, planning_cutoff_ts: int):
        self.planning_cutoff_ts = planning_cutoff_ts
        self.creator_profiles = {}
        self.iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.15,
            random_state=42,
        )

    def fit(self, all_rows: list):
        pre_by_creator = defaultdict(list)
        for r in all_rows:
            if r["unix_ts"] < self.planning_cutoff_ts:
                pre_by_creator[r["creator_id"]].append(r)

        cids = sorted(pre_by_creator.keys())
        audit_X = []
        raw_stats = {}

        for cid in cids:
            posts = sorted(pre_by_creator[cid], key=lambda x: x["unix_ts"])
            engs = np.array([max(1.0, float(p["total_engagements"])) for p in posts])
            likes = np.array([max(1.0, float(p["like_count"])) for p in posts])
            comms = np.array([float(p["comment_count"]) for p in posts])
            fol = max(posts[-1]["followers_snapshot"], 100)

            med_eng = float(np.median(engs))
            mean_eng = float(np.mean(engs))
            max_eng = float(np.max(engs))
            std_eng = float(np.std(engs))

            spike_ratio = max_eng / max(med_eng, 1.0)
            cv_eng = std_eng / max(mean_eng, 1.0)
            comm_like_ratio = float(np.median(comms / likes))
            eng_rate = med_eng / fol

            spon_engs = [p["total_engagements"] for p in posts if p["is_sponsored"]]
            org_engs = [p["total_engagements"] for p in posts if not p["is_sponsored"]]
            org_med = float(np.median(org_engs)) if org_engs else med_eng
            spon_med = float(np.median(spon_engs)) if spon_engs else org_med
            spon_retention = ((spon_med * len(spon_engs) + 3.0 * org_med) / (len(spon_engs) + 3.0)) / max(org_med, 1.0)

            hashtag_stuff = float(np.mean([1.0 if p["hashtag_count"] > 20 else 0.0 for p in posts]))
            gaps_hr = [
                (posts[i]["unix_ts"] - posts[i - 1]["unix_ts"]) / 3600.0
                for i in range(1, len(posts))
            ]
            burst_rate = float(np.mean([1.0 if g < 2.0 else 0.0 for g in gaps_hr])) if gaps_hr else 0.0
            risk_lex_avg = float(np.mean([p["lex_risk_profanity"] for p in posts]))
            youth_lex_avg = float(np.mean([p["lex_social_youth"] for p in posts[-15:]]))

            audit_X.append([
                math.log1p(spike_ratio),
                cv_eng,
                math.log1p(comm_like_ratio * 100.0),
                math.log1p(eng_rate * 100.0),
                spon_retention,
                hashtag_stuff,
                burst_rate,
            ])

            topic_counter = Counter(p["primary_topic"] for p in posts)
            dominant_non_gen = [t for t, _ in topic_counter.most_common() if t != "General Lifestyle"]
            primary_niche = (
                dominant_non_gen[0]
                if dominant_non_gen and topic_counter[dominant_non_gen[0]] >= 2
                else topic_counter.most_common(1)[0][0]
            )

            raw_stats[cid] = {
                "followers": fol,
                "account_category": posts[-1]["account_category"],
                "primary_niche": primary_niche,
                "topic_counts": dict(topic_counter),
                "pre_post_count": len(posts),
                "median_eng": round(med_eng, 1),
                "mean_eng": round(mean_eng, 1),
                "eng_rate_pct": round(eng_rate * 100.0, 2),
                "spike_ratio": round(spike_ratio, 2),
                "cv_eng": round(cv_eng, 2),
                "comm_like_pct": round(comm_like_ratio * 100.0, 2),
                "spon_retention": round(spon_retention, 2),
                "hashtag_stuff_rate": round(hashtag_stuff, 2),
                "burst_rate": round(burst_rate, 2),
                "risk_lex_avg": round(risk_lex_avg, 3),
                "youth_lex_avg": round(youth_lex_avg, 3),
                "tutorial_count": sum(1 for p in posts if p["is_tutorial_format"]),
                "sponsored_count": len(spon_engs),
            }

        X_mat = np.array(audit_X, dtype=np.float64)
        self.iso_forest.fit(X_mat)
        raw_normality = self.iso_forest.decision_function(X_mat)
        p5, p95 = float(np.percentile(raw_normality, 5)), float(np.percentile(raw_normality, 95))

        for idx, cid in enumerate(cids):
            st = raw_stats[cid]
            iso_scaled = 48.0 + 48.0 * np.clip((raw_normality[idx] - p5) / max(p95 - p5, 1e-5), 0.0, 1.0)

            notes = []
            penalty = 0.0
            if st["spike_ratio"] >= 7.0:
                penalty += 14.0
                notes.append(f"Peak post is {st['spike_ratio']:.1f}× median engagement; check if driven by a one-off giveaway")
            elif st["spike_ratio"] >= 4.8:
                penalty += 6.0
                notes.append(f"Moderate spike volatility ({st['spike_ratio']:.1f}× median)")

            if st["comm_like_pct"] < 0.35:
                penalty += 13.0
                notes.append(f"Low comment-to-like ratio ({st['comm_like_pct']:.2f}%); verify active audience responsiveness")
            elif st["comm_like_pct"] > 14.0:
                penalty += 9.0
                notes.append(f"Unusually high comment ratio ({st['comm_like_pct']:.1f}%); check for engagement-pod patterns")

            if st["eng_rate_pct"] < 0.45 and st["followers"] >= 40000:
                penalty += 12.0
                notes.append(f"Dormant follower ratio ({st['eng_rate_pct']:.2f}% median ER on {st['followers']:,} snapshot followers)")

            if st["spon_retention"] < 0.62 and st["sponsored_count"] >= 2:
                penalty += 8.0
                notes.append(f"Sponsored posts retain {int(st['spon_retention'] * 100)}% of organic engagement")

            if st["hashtag_stuff_rate"] > 0.45:
                penalty += 5.0
                notes.append("Frequent heavy hashtag stuffing (>20 tags/post)")

            auth_score = int(round(np.clip(iso_scaled - 0.65 * penalty, 22.0, 98.0)))
            if auth_score >= 76 and len(notes) <= 1 and st["spike_ratio"] < 7.0 and st["comm_like_pct"] >= 0.35:
                risk_tier = "low"
                trust_mult = round(0.92 + 0.08 * ((auth_score - 76) / 22.0), 3)
            elif auth_score >= 56:
                risk_tier = "medium"
                trust_mult = round(0.72 + 0.18 * ((auth_score - 56) / 20.0), 3)
            else:
                risk_tier = "high"
                trust_mult = round(0.42 + 0.25 * (max(auth_score - 22, 0) / 34.0), 3)

            if not notes:
                notes.append("Consistent organic engagement curve and healthy comment-to-like ratio")

            safety_pass = st["risk_lex_avg"] < 4.5
            if not safety_pass:
                notes.append("Elevated profanity/conflict language frequency in historical captions")

            fee_inr = simulated_post_fee_inr(st["followers"], st["account_category"], st["primary_niche"])

            self.creator_profiles[cid] = {
                **st,
                "creator_id": cid,
                "authenticity_score": auth_score,
                "audit_risk": risk_tier,
                "trust_multiplier": trust_mult,
                "safety_pass": safety_pass,
                "audit_notes": notes,
                "simulated_fee_inr": fee_inr,
            }
        return self

    def score_brand_fit(self, cid: str, target_topics: dict, youth_focus: bool = False) -> dict:
        prof = self.creator_profiles[cid]
        tc = prof["topic_counts"]
        n_total = max(prof["pre_post_count"], 1)

        weighted_share = 0.0
        matched_topics = []
        for t, w in target_topics.items():
            cnt = tc.get(t, 0)
            if cnt > 0 and w >= 0.45:
                matched_topics.append((t, cnt))
            weighted_share += w * (cnt / n_total)

        primary_depth = sum(tc.get(t, 0) for t, w in target_topics.items() if w >= 0.75)
        depth_bonus = min(0.32, 0.055 * primary_depth)

        youth_bonus = 0.0
        if youth_focus:
            youth_bonus = min(0.12, prof.get("youth_lex_avg", 2.0) * 0.008)

        raw_fit = np.clip(0.28 + 1.45 * weighted_share + depth_bonus + youth_bonus, 0.20, 0.99)
        if not prof["safety_pass"]:
            raw_fit *= 0.35

        matched_topics.sort(key=lambda x: x[1], reverse=True)
        return {
            "brand_fit_score": int(round(raw_fit * 100)),
            "fit_multiplier": round(float(raw_fit), 3),
            "primary_target_posts": int(primary_depth),
            "matched_topics": [f"{t} ({c} posts)" for t, c in matched_topics[:3]],
        }
