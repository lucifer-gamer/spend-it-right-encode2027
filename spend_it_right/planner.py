"""
Unified Campaign Brief Parser, Decision-Flipping Clarifying Hinge Detector,
3-Agent Disagreement Resolver, Exact Bounded Knapsack Portfolio Optimizer,
and Fact-Locked Conversational Pushback Engine.
"""
import copy
import math
import re
import numpy as np

from .features import TOPICS, compose_post_semantic_text


BRIEF_TOPIC_LEXICON = {
    "Skincare & Sun Care": [
        "sunscreen", "spf", "skincare", "skin", "uv", "sunblock", "moisturizer",
        "serum", "acne", "cleanser", "glow", "derma", "hydration", "tan", "sun protection"
    ],
    "Beauty & Makeup Tutorials": [
        "makeup", "cosmetic", "lipstick", "foundation", "beauty", "grwm", "concealer",
        "tutorial", "skincare", "sunscreen", "primer", "tint", "routine"
    ],
    "Campus & Youth Lifestyle": [
        "college", "student", "students", "campus", "university", "hostel", "dorm",
        "gen z", "youth", "teen", "exam", "semester", "fresher", "back to school", "young"
    ],
    "Fitness & Outdoor Sports": [
        "fitness", "gym", "workout", "sport", "running", "outdoor", "athlete",
        "protein", "sweat", "yoga", "marathon", "hiking", "cycling", "active"
    ],
    "Travel & Beach Sun": [
        "travel", "beach", "summer", "vacation", "holiday", "outdoor", "sun",
        "sunscreen", "spf", "trip", "resort", "island", "pool"
    ],
    "Fashion & Streetwear": [
        "fashion", "streetwear", "apparel", "clothing", "sneaker", "outfit",
        "ootd", "denim", "dress", "accessories", "style", "watch", "sunglasses"
    ],
    "Food & Cafe Culture": [
        "food", "snack", "drink", "beverage", "coffee", "matcha", "cafe",
        "vegan", "healthy food", "chocolate", "nutrition", "meal", "protein bar"
    ],
    "Tech, Gaming & Study Gear": [
        "tech", "app", "laptop", "phone", "gadget", "gaming", "headphone",
        "productivity", "study app", "coding", "software", "earbuds", "ai tool"
    ],
}


def format_inr(amount: int) -> str:
    """Formats integer rupees in standard Indian numbering system (e.g., ₹10,00,000)."""
    amt = int(round(amount))
    sign = "-" if amt < 0 else ""
    s = str(abs(amt))
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    parts.reverse()
    return f"{sign}₹{','.join(parts)},{last3}"


def parse_inr_budget(text: str, default_inr: int = 1000000) -> tuple[int, bool]:
    """Extracts Indian Rupee budget expressions like '₹10 lakh', '6,00,000', '8.5L', '500k'."""
    t = text.lower().replace(",", "")
    m_lakh = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b", t)
    if m_lakh:
        val = int(round(float(m_lakh.group(1)) * 100000))
        return max(50000, val), True

    m_cr = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b", t)
    if m_cr:
        val = int(round(float(m_cr.group(1)) * 10000000))
        return max(50000, val), True

    m_k = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:k|thousand)\b", t)
    if m_k:
        val = int(round(float(m_k.group(1)) * 1000))
        return max(50000, val), True

    m_num = re.search(r"(?:₹|rs\.?|inr)\s*(\d{5,9})\b", t)
    if m_num:
        return max(50000, int(m_num.group(1))), True

    m_plain = re.search(r"\b(\d{6,8})\b", t)
    if m_plain:
        return max(50000, int(m_plain.group(1))), True

    return default_inr, False


def parse_campaign_brief(brief_text: str) -> dict:
    """
    Infers structured campaign intent, topic weights, audience signals, format preference,
    budget, and risk guardrails directly from 1-2 plain-language sentences (zero forms/filters).
    """
    text_low = brief_text.lower()
    budget_inr, budget_explicit = parse_inr_budget(brief_text, default_inr=1000000)

    topic_weights = {}
    for topic, kws in BRIEF_TOPIC_LEXICON.items():
        hits = sum(1 for kw in kws if kw in text_low)
        if hits >= 2:
            topic_weights[topic] = 1.0
        elif hits == 1:
            topic_weights[topic] = 0.80
        else:
            topic_weights[topic] = 0.15

    if any(w in text_low for w in ("sunscreen", "spf", "sunblock", "uv")):
        topic_weights["Skincare & Sun Care"] = 1.0
        topic_weights["Travel & Beach Sun"] = max(topic_weights.get("Travel & Beach Sun", 0.15), 0.82)
        topic_weights["Beauty & Makeup Tutorials"] = max(topic_weights.get("Beauty & Makeup Tutorials", 0.15), 0.80)
        topic_weights["Fitness & Outdoor Sports"] = max(topic_weights.get("Fitness & Outdoor Sports", 0.15), 0.72)

    youth_focus = any(w in text_low for w in ("college", "student", "campus", "university", "gen z", "youth", "teen", "hostel"))
    if youth_focus:
        topic_weights["Campus & Youth Lifestyle"] = 1.0
        topic_weights["Fashion & Streetwear"] = max(topic_weights.get("Fashion & Streetwear", 0.15), 0.45)

    niche_explicit = max(topic_weights.values()) >= 0.5
    if not niche_explicit:
        for t in ("General Lifestyle", "Beauty & Makeup Tutorials", "Fashion & Streetwear", "Campus & Youth Lifestyle"):
            topic_weights[t] = 0.75

    prefer_tutorials = any(
        w in text_low for w in ("sunscreen", "spf", "skincare", "makeup", "tech", "app", "routine", "tutorial", "workout", "recipe")
    )

    audit_explicit = any(w in text_low for w in ("strict audit", "zero risk", "low risk only", "high trust only", "allow medium", "medium risk"))
    max_audit_risk = "low" if any(w in text_low for w in ("strict audit", "zero risk", "low risk only", "high trust only")) else "medium"

    risk_explicit = any(w in text_low for w in ("safe", "conservative", "low uncertainty", "guaranteed", "floor", "aggressive", "upside", "viral", "maximum reach"))
    risk_lambda = 0.30
    if any(w in text_low for w in ("safe", "conservative", "low uncertainty", "guaranteed", "floor")):
        risk_lambda = 0.55
    elif any(w in text_low for w in ("aggressive", "upside", "viral", "maximum reach")):
        risk_lambda = 0.12

    primary_topics = [t for t, w in sorted(topic_weights.items(), key=lambda x: -x[1]) if w >= 0.70]

    inferred_avoid = [
        "High anomaly accounts (spike ratio ≥ 7× median or <0.35% comment-to-like ratio)",
        "Off-safety captions with elevated profanity/conflict language",
        "Single-creator concentration (>2 posts or >38% budget on any one creator)",
    ]
    if youth_focus:
        inferred_avoid.insert(1, "Macro accounts with dormant audiences (<0.45% engagement rate)")

    clarifying_question = None
    if not niche_explicit:
        clarifying_question = (
            f"Balanced consumer-lifestyle mix assumed at {format_inr(budget_inr)}. "
            "Specify product category or audience if you want sharper niche weighting."
        )
    elif not budget_explicit:
        clarifying_question = (
            f"Planned around a standard {format_inr(budget_inr)} launch cap since no budget was stated."
        )

    return {
        "raw_brief": brief_text.strip(),
        "budget_inr": budget_inr,
        "budget_explicit": budget_explicit,
        "niche_explicit": niche_explicit,
        "audit_explicit": audit_explicit,
        "risk_explicit": risk_explicit,
        "topic_weights": topic_weights,
        "primary_topics": primary_topics,
        "youth_focus": youth_focus,
        "prefer_tutorials": prefer_tutorials,
        "max_audit_risk": max_audit_risk,
        "risk_lambda": risk_lambda,
        "locked_creators": {},
        "excluded_creators": [],
        "inferred_avoid": inferred_avoid,
        "clarifying_question": clarifying_question,
    }


class CampaignPlanner:
    """
    Combines Trend Scout, Influencer Intel (Stacked Residual Ensemble + Conformal 80% intervals),
    and Campaign Auditor behind one unified planning, token-editing & pushback experience.
    Supports instant (<0.4s) startup from pre-serialized `planner_snapshot` in model_bundle.joblib.
    """

    def __init__(
        self,
        trend_agent,
        intel_agent,
        auditor_agent,
        caption_embedder,
        pre_cutoff_states: dict,
        median_ref_x: np.ndarray,
        future_realized_by_cid: dict | None = None,
    ):
        self.trend_agent = trend_agent
        self.intel_agent = intel_agent
        self.auditor_agent = auditor_agent
        self.caption_embedder = caption_embedder
        self.planning_cutoff_ts = trend_agent.planning_cutoff_ts
        self.creator_states = pre_cutoff_states
        self.median_ref_x = median_ref_x
        self.future_realized_by_cid = future_realized_by_cid or {}

    @classmethod
    def from_bundle(cls, bundle: dict):
        return cls(
            trend_agent=bundle["trend_agent"],
            intel_agent=bundle["intel_agent"],
            auditor_agent=bundle["auditor_agent"],
            caption_embedder=bundle["caption_embedder"],
            pre_cutoff_states=bundle["pre_cutoff_states"],
            median_ref_x=bundle["median_ref_x"],
            future_realized_by_cid={},
        )

    def _synthesize_planned_post_templates(self, cids: list[str], chosen_topics: list[str], chosen_tuts: list[bool]):
        """Builds realistic pre-publish next-post templates from each creator's pre-cutoff history."""
        templates = []
        texts = []
        for cid, best_t, use_tut in zip(cids, chosen_topics, chosen_tuts):
            st = self.creator_states[cid]
            rec = st.recent_posts
            last_p = rec[-1]

            gaps = [
                (rec[i]["unix_ts"] - rec[i - 1]["unix_ts"]) / 86400.0
                for i in range(1, len(rec))
            ]
            typ_gap = float(np.median(gaps)) if gaps else 3.5
            planned_ts = int(max(self.planning_cutoff_ts, last_p["unix_ts"] + max(0.5, typ_gap) * 86400.0))
            # Align to peak 17:00 UTC mid-week slot while preserving cadence spacing
            planned_ts = (planned_ts // 86400) * 86400 + 17 * 3600

            sample_caps = " ".join((p.get("caption_redacted_preview") or "")[:45] for p in rec[-3:])
            tmpl = {
                "unix_ts": planned_ts,
                "followers_snapshot": last_p["followers_snapshot"],
                "following_snapshot": last_p["following_snapshot"],
                "account_category": last_p["account_category"],
                "primary_topic": best_t,
                "secondary_topic": "",
                "is_sponsored": 1,
                "is_tutorial_format": 1 if use_tut else 0,
                "has_promo_cta": 1,
                "hashtag_count": int(round(float(np.median([p["hashtag_count"] for p in rec])))),
                "mention_count": max(1, int(round(float(np.median([p["mention_count"] for p in rec]))))),
                "word_count": float(np.median([p["word_count"] for p in rec])),
                "valence": float(np.median([p["valence"] for p in rec])),
                "arousal": float(np.median([p["arousal"] for p in rec])),
                "complexity_score": float(np.median([p["complexity_score"] for p in rec])),
                "concreteness_score": float(np.median([p["concreteness_score"] for p in rec])),
                "authentic_tone": float(np.median([p["authentic_tone"] for p in rec])),
                "clout_tone": float(np.median([p["clout_tone"] for p in rec])),
                "positive_tone": float(np.median([p["positive_tone"] for p in rec])),
                "emoji_rate": float(np.median([p["emoji_rate"] for p in rec])),
                "question_rate": float(np.median([p["question_rate"] for p in rec])),
                "exclam_rate": float(np.median([p["exclam_rate"] for p in rec])),
                "lex_health_wellness": float(np.median([p["lex_health_wellness"] for p in rec])),
                "lex_leisure_travel": float(np.median([p["lex_leisure_travel"] for p in rec])),
                "lex_food": float(np.median([p["lex_food"] for p in rec])),
                "lex_tech": float(np.median([p["lex_tech"] for p in rec])),
                "lex_allure_beauty": float(np.median([p["lex_allure_beauty"] for p in rec])),
                "lex_social_youth": float(np.median([p["lex_social_youth"] for p in rec])),
                "lex_risk_profanity": float(np.median([p["lex_risk_profanity"] for p in rec])),
                "caption_redacted_preview": sample_caps[:120],
            }
            templates.append(tmpl)
            texts.append(
                compose_post_semantic_text(
                    best_t, "", 1, 1 if use_tut else 0, 1, sample_caps[:120]
                )
            )
        return templates, texts

    def evaluate_candidates(self, state: dict, prediction_overrides: dict | None = None) -> list:
        topic_weights = state["topic_weights"]
        prefer_tutorials = state["prefer_tutorials"]
        risk_lambda = state["risk_lambda"]
        prediction_overrides = prediction_overrides or {}

        cids = sorted(self.auditor_agent.creator_profiles.keys())
        chosen_topics = []
        chosen_tuts = []
        fit_list = []

        for cid in cids:
            prof = self.auditor_agent.creator_profiles[cid]
            fit = self.auditor_agent.score_brand_fit(cid, topic_weights, youth_focus=state["youth_focus"])
            fit_list.append(fit)

            tc = prof["topic_counts"]
            best_t = max(
                TOPICS,
                key=lambda t: topic_weights.get(t, 0.15) * (1.0 + 0.25 * min(tc.get(t, 0), 8)) * self.trend_agent.topic_forecasts[t]["momentum_multiplier"]
            )
            use_tut = bool(
                prefer_tutorials
                and (
                    prof["tutorial_count"] >= 1
                    or best_t in ("Skincare & Sun Care", "Beauty & Makeup Tutorials", "Tech, Gaming & Study Gear")
                )
            )
            chosen_topics.append(best_t)
            chosen_tuts.append(use_tut)

        templates, texts = self._synthesize_planned_post_templates(cids, chosen_topics, chosen_tuts)
        E_plan, E_unit_plan = self.caption_embedder.transform(texts)

        X_plan = []
        meta_list = []
        for idx, cid in enumerate(cids):
            vec, c_meta = self.creator_states[cid].build_feature_vector(
                templates[idx], E_plan[idx], E_unit_plan[idx]
            )
            X_plan.append(vec)
            meta_list.append(c_meta)

        X_mat = np.asarray(X_plan, dtype=np.float64)
        preds_dict = self.intel_agent.predict_batch(X_mat, calibrated=True)

        candidates = []
        for idx, cid in enumerate(cids):
            prof = self.auditor_agent.creator_profiles[cid]
            fit = fit_list[idx]
            c_meta = meta_list[idx]
            best_t = chosen_topics[idx]
            use_tut = chosen_tuts[idx]
            t_info = self.trend_agent.topic_forecasts[best_t]

            scale = float(prediction_overrides.get(cid, 1.0))
            pred_eng = float(preds_dict["pred"][idx]) * scale
            p10_eng = float(preds_dict["p10"][idx]) * scale
            p90_eng = float(preds_dict["p90"][idx]) * scale

            usual_eng = max(1.0, c_meta["rolling_mean_5"])
            vs_usual_pct = ((pred_eng - usual_eng) / usual_eng) * 100.0
            downside = max(0.0, pred_eng - p10_eng)
            rel_width = (p90_eng - p10_eng) / max(pred_eng, 1.0)

            conservative_eng = max(0.25 * pred_eng, pred_eng - risk_lambda * downside)

            trend_mult = t_info["momentum_multiplier"]
            trust_mult = prof["trust_multiplier"]
            fit_mult = fit["fit_multiplier"]
            utility_per_post = conservative_eng * trend_mult * trust_mult * fit_mult

            fee_inr = prof["simulated_fee_inr"]
            utility_per_1k_inr = utility_per_post / max(fee_inr / 1000.0, 1.0)
            pred_eng_per_1k_inr = pred_eng / max(fee_inr / 1000.0, 1.0)

            disagreement_type = None
            disagreement_summary = None
            if t_info["forecast_growth_pct"] >= 4.0 and pred_eng_per_1k_inr >= 18.0 and prof["audit_risk"] == "high":
                disagreement_type = "TREND_INTEL_VS_AUDITOR_VETO"
                disagreement_summary = (
                    f"Trend Scout favors {best_t} ({t_info['forecast_growth_pct']:+.1f}%) and Influencer Intel "
                    f"predicts {int(round(pred_eng)):,} engagements/post, but Campaign Auditor flagged high anomaly risk "
                    f"({prof['audit_notes'][0].lower()}). Settled: excluded from automatic spend until verified."
                )
            elif t_info["forecast_growth_pct"] >= 4.0 and prof["audit_risk"] == "medium":
                disagreement_type = "TREND_VS_AUDITOR_CAPPED"
                disagreement_summary = (
                    f"Trend Scout backs {best_t} ({t_info['forecast_growth_pct']:+.1f}%), while Campaign Auditor notes "
                    f"medium watch ({prof['audit_notes'][0].lower()}). Settled: trust-discounted ({int(trust_mult*100)}%) and capped at max 1 test post."
                )
            elif vs_usual_pct >= 10.0 and (c_meta["prior_topic_count"] <= 4 or rel_width >= 1.15):
                disagreement_type = "INTEL_UPSIDE_WIDE_RANGE"
                disagreement_summary = (
                    f"Influencer Intel projects {vs_usual_pct:+.0f}% above usual posts, but 80% range is wider "
                    f"({int(round(p10_eng)):,}–{int(round(p90_eng)):,}) with only {c_meta['prior_topic_count']} prior {best_t} posts."
                )

            candidates.append({
                "creator_id": cid,
                "followers_snapshot": prof["followers"],
                "account_category": prof["account_category"],
                "primary_niche": prof["primary_niche"],
                "planned_topic": best_t,
                "planned_format": "Tutorial / Routine" if use_tut else "Showcase Post",
                "simulated_fee_inr": fee_inr,
                "pred_eng": round(pred_eng, 1),
                "p10_eng": round(p10_eng, 1),
                "p90_eng": round(p90_eng, 1),
                "usual_rolling_5_eng": round(usual_eng, 1),
                "vs_usual_pct": round(vs_usual_pct, 1),
                "rel_uncertainty_width": round(rel_width, 2),
                "trend_status": t_info["status"],
                "trend_growth_pct": t_info["forecast_growth_pct"],
                "trend_recent_vel_pct": t_info["recent_velocity_pct"],
                "trend_seasonal_pct": t_info["seasonal_q1_lift_pct"],
                "trend_multiplier": trend_mult,
                "authenticity_score": prof["authenticity_score"],
                "audit_risk": prof["audit_risk"],
                "trust_multiplier": trust_mult,
                "safety_pass": prof["safety_pass"],
                "audit_notes": prof["audit_notes"],
                "brand_fit_score": fit["brand_fit_score"],
                "fit_multiplier": fit_mult,
                "matched_topics": fit["matched_topics"],
                "prior_topic_count": c_meta["prior_topic_count"],
                "prior_tutorial_count": c_meta["prior_tutorial_count"],
                "tutorial_lift_ratio": c_meta["tutorial_lift_ratio"],
                "topic_lift_ratio": c_meta["topic_lift_ratio"],
                "sponsored_retention_ratio": c_meta["sponsored_retention_ratio"],
                "semantic_affinity_pct": c_meta["semantic_affinity_pct"],
                "spike_ratio": prof["spike_ratio"],
                "comm_like_pct": prof["comm_like_pct"],
                "eng_rate_pct": prof["eng_rate_pct"],
                "utility_per_post": round(utility_per_post, 2),
                "utility_per_1k_inr": round(utility_per_1k_inr, 3),
                "pred_eng_per_1k_inr": round(pred_eng_per_1k_inr, 2),
                "disagreement_type": disagreement_type,
                "disagreement_summary": disagreement_summary,
                "_x_vec": X_mat[idx],
            })

        return candidates

    def _solve_knapsack_pairs(self, candidates: list, state: dict) -> list[tuple[dict, int]]:
        cand_by_id = {c["creator_id"]: c for c in candidates}
        budget_inr = state["budget_inr"]
        unit = 5000
        B = budget_inr // unit

        allowed_risks = {"low"} if state["max_audit_risk"] == "low" else {"low", "medium"}
        excluded = set(state.get("excluded_creators", []))
        locked = dict(state.get("locked_creators", {}))

        locked_allocs = []
        rem_B = B
        for cid, k_forced in locked.items():
            if cid in cand_by_id and cid not in excluded:
                c = cand_by_id[cid]
                cost_u = (c["simulated_fee_inr"] // unit) * k_forced
                if cost_u <= rem_B:
                    rem_B -= cost_u
                    locked_allocs.append((c, k_forced))

        max_creator_spend = max(int(budget_inr * 0.38), 150000)
        pool = []
        for c in candidates:
            cid = c["creator_id"]
            if cid in locked or cid in excluded:
                continue
            if not c["safety_pass"]:
                continue
            if c["audit_risk"] not in allowed_risks:
                continue
            if c["brand_fit_score"] < 45:
                continue
            if c["simulated_fee_inr"] > max_creator_spend:
                continue
            pool.append(c)

        n = len(pool)
        dp = np.zeros((n + 1, rem_B + 1), dtype=np.float64)
        choice = np.zeros((n + 1, rem_B + 1), dtype=np.int8)

        for i in range(1, n + 1):
            c = pool[i - 1]
            w1 = c["simulated_fee_inr"] // unit
            u1 = c["utility_per_post"]
            can_two = (
                c["audit_risk"] == "low"
                and c["rel_uncertainty_width"] < 1.25
                and (2 * c["simulated_fee_inr"] <= max_creator_spend)
            )
            w2 = 2 * w1
            u2 = u1 * 1.90

            dp[i] = dp[i - 1]
            for b in range(rem_B + 1):
                best_val = dp[i - 1, b]
                best_k = 0
                if b >= w1:
                    v1 = dp[i - 1, b - w1] + u1
                    if v1 > best_val:
                        best_val = v1
                        best_k = 1
                if can_two and b >= w2:
                    v2 = dp[i - 1, b - w2] + u2
                    if v2 > best_val:
                        best_val = v2
                        best_k = 2
                dp[i, b] = best_val
                choice[i, b] = best_k

        b_curr = int(np.argmax(dp[n]))
        picked_pairs = list(locked_allocs)
        for i in range(n, 0, -1):
            k = int(choice[i, b_curr])
            if k > 0:
                c = pool[i - 1]
                picked_pairs.append((c, k))
                b_curr -= k * (c["simulated_fee_inr"] // unit)

        picked_pairs.sort(key=lambda pair: -(pair[0]["utility_per_post"] * pair[1]))
        return picked_pairs

    def _compute_decision_hinge(self, candidates: list, state: dict, picked_pairs: list) -> dict | None:
        """
        Surfaces a single concise clarifying question ONLY when flipping an unstated
        assumption actually changes the optimal creator set!
        """
        cur_roster = [(c["creator_id"], k) for c, k in picked_pairs]
        cur_cids = {c["creator_id"] for c, _ in picked_pairs}
        cur_pred = int(round(sum(c["pred_eng"] * (1.0 if k == 1 else 1.92) for c, k in picked_pairs)))

        # 1. Unstated budget -> check if ₹5,00,000 test budget flips roster
        if not state.get("budget_explicit", True):
            alt_state = copy.deepcopy(state)
            alt_state["budget_inr"] = 500000
            alt_pairs = self._solve_knapsack_pairs(candidates, alt_state)
            alt_cids = {c["creator_id"] for c, _ in alt_pairs}
            if alt_cids != cur_cids:
                return {
                    "axis": "budget",
                    "question": f"Budget was unstated (assumed {format_inr(state['budget_inr'])}). Sizing down to ₹5,00,000 changes the optimal roster from {len(cur_cids)} to {len(alt_cids)} creators.",
                    "option_keep_label": f"Keep {format_inr(state['budget_inr'])} launch cap",
                    "option_flip_label": "Resize to ₹5,00,000 lean test",
                    "option_flip_pushback": "Cut the budget to ₹5,00,000",
                }

        # 2. Unstated audit risk posture -> check if enforcing strict low-risk actually swaps out a medium-watch creator!
        med_in_plan = [c["creator_id"] for c, _ in picked_pairs if c["audit_risk"] == "medium"]
        if not state.get("audit_explicit", False) and state["max_audit_risk"] == "medium" and med_in_plan:
            alt_state = copy.deepcopy(state)
            alt_state["max_audit_risk"] = "low"
            alt_pairs = self._solve_knapsack_pairs(candidates, alt_state)
            alt_roster = [(c["creator_id"], k) for c, k in alt_pairs]
            if alt_roster != cur_roster:
                alt_pred = int(round(sum(c["pred_eng"] * (1.0 if k == 1 else 1.92) for c, k in alt_pairs)))
                added_cids = [c["creator_id"] for c, _ in alt_pairs if c["creator_id"] not in cur_cids]
                delta_e = alt_pred - cur_pred
                swap_to = ", ".join(added_cids[:2]) if added_cids else "low-risk backups"
                return {
                    "axis": "audit_guardrail",
                    "question": (
                        f"Decision hinge: allow 1-post test on medium-watch {', '.join(med_in_plan)}, "
                        f"or enforce strict low-risk audit (swaps in {swap_to}, {delta_e:+,} expected engagements)?"
                    ),
                    "option_keep_label": f"Keep 1-post capped {', '.join(med_in_plan)}",
                    "option_flip_label": f"Enforce strict low-risk ({delta_e:+,} eng)",
                    "option_flip_pushback": "Drop anyone with medium audit risk",
                }

        return None

    def _build_agent_debate(self, c: dict, k_posts: int, budget_inr: int) -> dict:
        max_single = max(int(budget_inr * 0.38), 150000)
        if c["audit_risk"] == "medium":
            settlement = (
                f"Disagreement settled via 1-Post Cap & {c['trust_multiplier']:.2f}× Trust Discount: "
                f"Trend Scout ({c['trend_growth_pct']:+.1f}%) and Influencer Intel ({c['pred_eng_per_1k_inr']:.1f} eng/₹1k) "
                f"justified entry, while Campaign Auditor blocked a 2nd post."
            )
        elif k_posts == 2:
            settlement = (
                f"Unanimous 2-Post Conviction: low audit risk ({c['authenticity_score']}/100), tight 80% interval width "
                f"({c['rel_uncertainty_width']:.2f}×), and strong marginal ROI ({c['pred_eng_per_1k_inr']:.1f} eng/₹1k) within ≤38% cap."
            )
        elif 2 * c["simulated_fee_inr"] > max_single:
            settlement = (
                f"Capped at 1 Post by Concentration Guardrail: 2 posts ({format_inr(2 * c['simulated_fee_inr'])}) "
                f"would breach the {format_inr(max_single)} single-creator ceiling."
            )
        elif c["rel_uncertainty_width"] >= 1.25:
            settlement = (
                f"Capped at 1 Post by Interval Width Guardrail: 80% band width ({c['rel_uncertainty_width']:.2f}× forecast) "
                f"penalized downside risk λ(Ê − P10) and restricted exposure to 1 post."
            )
        else:
            settlement = (
                f"1-Post Optimal Knapsack Basis: selected for {c['utility_per_1k_inr']:.1f} risk-adjusted utility/₹1k; "
                f"remaining budget achieved higher diversified return on peer creators."
            )

        return {
            "trend_scout": {
                "verdict": f"{c['trend_status']} ({c['trend_growth_pct']:+.1f}%)",
                "detail": f"{c['planned_topic']}: {c['trend_recent_vel_pct']:+.1f}% 16-wk velocity, {c['trend_seasonal_pct']:+.1f}% Q1 seasonality → {c['trend_multiplier']:.3f}× multiplier.",
            },
            "influencer_intel": {
                "verdict": f"{int(round(c['pred_eng'])):,}/post ({c['vs_usual_pct']:+.1f}% vs usual)",
                "detail": f"80% conformal band {int(round(c['p10_eng'])):,}–{int(round(c['p90_eng'])):,} vs {int(round(c['usual_rolling_5_eng'])):,} 5-post avg · {c['semantic_affinity_pct']}% caption-creator semantic fit.",
            },
            "campaign_auditor": {
                "verdict": f"{c['authenticity_score']}/100 ({c['audit_risk'].capitalize()} risk)",
                "detail": f"{c['spike_ratio']}× peak/median · {c['comm_like_pct']}% comment/like · {int(round(c['sponsored_retention_ratio']*100))}% ad retention · {c['brand_fit_score']}/100 brand fit.",
            },
            "settlement": settlement,
        }

    def build_plan(self, state: dict, prediction_overrides: dict | None = None) -> dict:
        candidates = self.evaluate_candidates(state, prediction_overrides=prediction_overrides)
        picked_pairs = self._solve_knapsack_pairs(candidates, state)
        picked_ids = {c["creator_id"] for c, _ in picked_pairs}
        budget_inr = state["budget_inr"]
        locked = dict(state.get("locked_creators", {}))

        decision_hinge = self._compute_decision_hinge(candidates, state, picked_pairs)

        backed_creators = []
        total_spend = 0
        total_posts = 0
        tot_pred = 0.0
        tot_var_lo = 0.0
        tot_var_hi = 0.0

        for c, k_posts in picked_pairs:
            drivers = self.intel_agent.explain_single_prediction(c["_x_vec"], self.median_ref_x)
            mult_posts = 1.0 if k_posts == 1 else 1.92
            line_spend = c["simulated_fee_inr"] * k_posts
            line_pred = c["pred_eng"] * mult_posts
            line_p10 = c["p10_eng"] * mult_posts
            line_p90 = c["p90_eng"] * mult_posts
            line_usual = c["usual_rolling_5_eng"] * mult_posts

            total_spend += line_spend
            total_posts += k_posts
            tot_pred += line_pred
            tot_var_lo += (line_pred - line_p10) ** 2
            tot_var_hi += (line_p90 - line_pred) ** 2

            reason = self._compose_creator_reason(c, k_posts, drivers)
            debate = self._build_agent_debate(c, k_posts, budget_inr)
            item = {k: v for k, v in c.items() if k != "_x_vec"}
            item.update({
                "recommended_posts": k_posts,
                "line_spend_inr": line_spend,
                "line_spend_fmt": format_inr(line_spend),
                "fee_fmt": format_inr(c["simulated_fee_inr"]),
                "line_pred_eng": int(round(line_pred)),
                "line_p10_eng": int(round(line_p10)),
                "line_p90_eng": int(round(line_p90)),
                "line_usual_eng": int(round(line_usual)),
                "top_drivers": drivers[:4],
                "agent_debate": debate,
                "plain_reason": reason,
                "is_locked": c["creator_id"] in locked,
            })
            backed_creators.append(item)

        indep_lo = math.sqrt(tot_var_lo)
        linear_lo = sum(x["line_pred_eng"] - x["line_p10_eng"] for x in backed_creators)
        port_p10 = max(0, int(round(tot_pred - (0.72 * indep_lo + 0.28 * linear_lo))))

        indep_hi = math.sqrt(tot_var_hi)
        linear_hi = sum(x["line_p90_eng"] - x["line_pred_eng"] for x in backed_creators)
        port_p90 = int(round(tot_pred + (0.72 * indep_hi + 0.28 * linear_hi)))
        tot_pred_int = int(round(tot_pred))

        notable_passes = self._select_notable_passes(candidates, picked_ids, budget_inr)

        macro_sorted = sorted(candidates, key=lambda x: -x["followers_snapshot"])
        macro_spend, macro_usual_sum, macro_picks = 0, 0.0, []
        for mc in macro_sorted:
            if macro_spend + mc["simulated_fee_inr"] <= budget_inr:
                macro_spend += mc["simulated_fee_inr"]
                macro_usual_sum += mc["pred_eng"]
                macro_picks.append(mc["creator_id"])

        tradeoffs = self._build_tradeoffs_and_risks(
            state, backed_creators, notable_passes, macro_picks, macro_usual_sum, tot_pred_int
        )

        relevant_trends = [
            self.trend_agent.topic_forecasts[t]
            for t, _ in sorted(state["topic_weights"].items(), key=lambda kv: -kv[1])[:5]
        ]

        return {
            "state": copy.deepcopy(state),
            "decision_hinge": decision_hinge,
            "summary": {
                "budget_inr": budget_inr,
                "budget_fmt": format_inr(budget_inr),
                "total_spend_inr": total_spend,
                "total_spend_fmt": format_inr(total_spend),
                "unallocated_inr": budget_inr - total_spend,
                "unallocated_fmt": format_inr(budget_inr - total_spend),
                "num_creators": len(backed_creators),
                "total_posts": total_posts,
                "expected_engagements": tot_pred_int,
                "p10_engagements": port_p10,
                "p90_engagements": port_p90,
                "engagements_per_1k_inr": round(tot_pred_int / max(total_spend / 1000.0, 1.0), 1),
                "avg_authenticity_score": int(round(np.mean([x["authenticity_score"] for x in backed_creators]))) if backed_creators else 0,
                "avg_brand_fit_score": int(round(np.mean([x["brand_fit_score"] for x in backed_creators]))) if backed_creators else 0,
                "planning_date_label": "15 Jan 2019 (Historical Cutoff Treated as Today)",
            },
            "trend_outlook": relevant_trends,
            "backed_creators": backed_creators,
            "notable_passes": notable_passes,
            "tradeoffs_and_falsifiers": tradeoffs,
            "all_candidates_index": {
                c["creator_id"]: {k: v for k, v in c.items() if k != "_x_vec"}
                for c in candidates
            },
        }

    def _compose_creator_reason(self, c: dict, k_posts: int, drivers: list) -> str:
        post_word = "two posts" if k_posts == 2 else "one post"
        parts = [f"Back {c['creator_id']} for {post_word} ({format_inr(c['simulated_fee_inr'] * k_posts)} simulated)."]

        if c["planned_format"].startswith("Tutorial") and c["tutorial_lift_ratio"] >= 1.06:
            lift_p = int(round((c["tutorial_lift_ratio"] - 1.0) * 100))
            parts.append(
                f"Tutorials/routines outperform usual posts by +{lift_p}% and {c['planned_topic']} is {c['trend_status'].lower()} ({c['trend_growth_pct']:+.1f}%)."
            )
        elif c["vs_usual_pct"] >= 5.0:
            parts.append(
                f"Forecast ({int(round(c['pred_eng'])):,}/post) beats 5-post average by {c['vs_usual_pct']:+.0f}% as {c['planned_topic']} is {c['trend_status'].lower()} ({c['trend_growth_pct']:+.1f}%)."
            )
        else:
            parts.append(
                f"Delivers {c['pred_eng_per_1k_inr']:.1f} expected engagements per ₹1,000 in {c['planned_topic']} ({c['trend_growth_pct']:+.1f}% trend) with {c['authenticity_score']}/100 audit trust."
            )

        if c["prior_topic_count"] <= 5:
            parts.append(
                f"80% band is wider ({int(round(c['p10_eng'])):,}–{int(round(c['p90_eng'])):,}) with {c['prior_topic_count']} prior {c['planned_topic']} posts."
            )
        elif c["audit_risk"] == "medium":
            parts.append(
                f"Capped at 1 post due to medium audit watch ({c['audit_notes'][0].lower()})."
            )
        else:
            top_d = drivers[0]
            parts.append(
                f"Lead ML driver: {top_d['driver'].lower()} ({top_d['lift_pct']:+.0f}% marginal lift)."
            )
        return " ".join(parts)

    def _select_notable_passes(self, candidates: list, picked_ids: set, budget_inr: int) -> list:
        unpicked = [c for c in candidates if c["creator_id"] not in picked_ids]
        passes = []
        used = set()

        disagreements = [
            c for c in unpicked
            if c["disagreement_type"] == "TREND_INTEL_VS_AUDITOR_VETO" and c["simulated_fee_inr"] <= budget_inr
        ]
        disagreements.sort(key=lambda x: -x["pred_eng_per_1k_inr"])
        if disagreements:
            d = disagreements[0]
            used.add(d["creator_id"])
            passes.append({
                **{k: v for k, v in d.items() if k != "_x_vec"},
                "fee_fmt": format_inr(d["simulated_fee_inr"]),
                "pass_badge": "Agent Disagreement · Auditor Veto",
                "pass_reason": d["disagreement_summary"],
            })

        macros = [
            c for c in unpicked
            if c["creator_id"] not in used and c["simulated_fee_inr"] <= budget_inr
        ]
        macros.sort(key=lambda x: -x["followers_snapshot"])
        if macros:
            m = macros[0]
            used.add(m["creator_id"])
            passes.append({
                **{k: v for k, v in m.items() if k != "_x_vec"},
                "fee_fmt": format_inr(m["simulated_fee_inr"]),
                "pass_badge": "High-Follower Trap · Low ROI/₹",
                "pass_reason": (
                    f"Carries {m['followers_snapshot']:,} snapshot followers ({format_inr(m['simulated_fee_inr'])}/post simulated), "
                    f"but Influencer Intel projects only {m['pred_eng_per_1k_inr']:.1f} engagements per ₹1,000 ({m['eng_rate_pct']:.2f}% median ER)."
                ),
            })

        runners = [
            c for c in unpicked
            if c["creator_id"] not in used and c["audit_risk"] in ("low", "medium") and c["safety_pass"]
        ]
        runners.sort(key=lambda x: -x["utility_per_1k_inr"])
        max_single = max(int(budget_inr * 0.38), 150000)
        for r in runners[:2]:
            used.add(r["creator_id"])
            why_left = (
                f"exceeded the 38% single-creator concentration guardrail ({format_inr(max_single)} max per creator)"
                if r["simulated_fee_inr"] > max_single
                else "ranked just below the knapsack marginal-utility cutoff"
            )
            passes.append({
                **{k: v for k, v in r.items() if k != "_x_vec"},
                "fee_fmt": format_inr(r["simulated_fee_inr"]),
                "pass_badge": "Concentration Cap" if r["simulated_fee_inr"] > max_single else "Budget Cutoff Runner-Up",
                "pass_reason": (
                    f"Strong engagement velocity ({r['pred_eng_per_1k_inr']:.1f} eng/₹1k, {r['authenticity_score']}/100 trust), "
                    f"left out because {format_inr(r['simulated_fee_inr'])}/post {why_left}."
                ),
            })

        return passes[:4]

    def _build_tradeoffs_and_risks(
        self, state: dict, backed: list, passes: list, macro_picks: list, macro_pred: float, our_pred: int
    ) -> dict:
        total_followers_backed = sum(x["followers_snapshot"] for x in backed)
        what_given_up = [
            f"Skipped top-follower accounts ({', '.join(macro_picks[:3]) or 'macro tier'}) to gain {int(round(our_pred - macro_pred)):+,} more predicted verified engagements at the same {format_inr(state['budget_inr'])} cap.",
        ]
        vetoed = [p for p in passes if "Auditor Veto" in p["pass_badge"]]
        if vetoed:
            v = vetoed[0]
            note0 = v["audit_notes"][0].lower() if v.get("audit_notes") else "engagement anomaly"
            what_given_up.append(
                f"Passed on {v['creator_id']}'s raw {int(round(v['pred_eng'])):,}-engagement upside in {v['planned_topic']} because Campaign Auditor flagged {note0}."
            )
        if state["max_audit_risk"] == "low":
            what_given_up.append(
                "Strict low-risk audit guardrail excluded all medium-watch creators, trading higher raw reach for cleaner engagement stability."
            )
        else:
            med_backed = [x["creator_id"] for x in backed if x["audit_risk"] == "medium"]
            if med_backed:
                what_given_up.append(
                    f"Included {', '.join(med_backed)} under a strict 1-post cap to capture rising topic velocity without over-exposing budget."
                )

        sparse_backed = [x for x in backed if x["prior_topic_count"] <= 5]
        what_could_prove_wrong = [
            f"Topic momentum reversal: Trend Scout forecasts positive momentum in {state['primary_topics'][0] if state['primary_topics'] else 'target topics'}; an unexpected algorithm shift cooling that niche would pull results toward the portfolio P10 floor.",
            "Sponsored fatigue: Influencer Intel assumes historical sponsored-to-organic retention holds; overly scripted ad copy could underperform organic-style tutorials by 15–25%.",
        ]
        if sparse_backed:
            sb = sparse_backed[0]
            what_could_prove_wrong.insert(
                1,
                f"Thin topic sample on {sb['creator_id']}: only {sb['prior_topic_count']} historical {sb['planned_topic']} posts exist before cutoff, widening their 80% interval to {sb['line_p10_eng']:,}–{sb['line_p90_eng']:,} engagements."
            )

        return {
            "total_backed_snapshot_followers": total_followers_backed,
            "what_was_given_up": what_given_up,
            "what_could_prove_wrong": what_could_prove_wrong,
        }

    def apply_token_mutation(self, current_plan: dict, patch: dict) -> dict:
        """Applies direct inline token edits (budget, audit guardrail, format, topic weights, risk posture)."""
        new_state = copy.deepcopy(current_plan["state"])
        notes = []

        if "budget_inr" in patch:
            b_val = max(50000, int(round(float(patch["budget_inr"]) / 5000.0) * 5000))
            old_b = new_state["budget_inr"]
            new_state["budget_inr"] = b_val
            new_state["budget_explicit"] = True
            notes.append(f"resized budget from {format_inr(old_b)} to {format_inr(b_val)}")

        if "max_audit_risk" in patch and patch["max_audit_risk"] in ("low", "medium"):
            new_state["max_audit_risk"] = patch["max_audit_risk"]
            new_state["audit_explicit"] = True
            notes.append(
                "enforced strict low-risk audit only"
                if patch["max_audit_risk"] == "low"
                else "allowed 1-post medium-watch creators"
            )

        if "prefer_tutorials" in patch:
            new_state["prefer_tutorials"] = bool(patch["prefer_tutorials"])
            notes.append("prioritized tutorial/routine format" if new_state["prefer_tutorials"] else "switched to broad showcase format")

        if "risk_lambda" in patch:
            new_state["risk_lambda"] = float(patch["risk_lambda"])
            new_state["risk_explicit"] = True
            notes.append(f"set downside risk aversion λ = {new_state['risk_lambda']:.2f}")

        if "toggle_topic" in patch:
            t_name = patch["toggle_topic"]
            if t_name in TOPICS:
                cur_w = new_state["topic_weights"].get(t_name, 0.15)
                new_w = 0.15 if cur_w >= 0.70 else 1.0
                new_state["topic_weights"][t_name] = new_w
                new_state["primary_topics"] = [
                    t for t, w in sorted(new_state["topic_weights"].items(), key=lambda x: -x[1]) if w >= 0.70
                ]
                notes.append(f"{'boosted' if new_w >= 0.70 else 'de-emphasized'} {t_name}")

        updated_plan = self.build_plan(new_state)
        diff = self._compute_plan_diff(current_plan, updated_plan, trigger_label="; ".join(notes) or "Updated constraint tokens")
        new_s = updated_plan["summary"]
        reply = (
            f"Updated constraint token ({'; '.join(notes)}). Re-solved allocation: {new_s['total_spend_fmt']} across "
            f"{new_s['num_creators']} creators ({new_s['total_posts']} posts), expecting {new_s['expected_engagements']:,} "
            f"verified engagements ({diff['delta_expected_eng']:+,}; 80% range {new_s['p10_engagements']:,}–{new_s['p90_engagements']:,})."
        )
        return {
            "plan": updated_plan,
            "plan_changed": True,
            "action_type": "token_mutated",
            "assistant_reply": reply,
            "diff": diff,
        }

    def apply_pushback(self, current_plan: dict, message: str) -> dict:
        msg = message.strip()
        msg_low = msg.lower()
        new_state = copy.deepcopy(current_plan["state"])
        idx_map = current_plan["all_candidates_index"]

        m_cid = re.search(r"\b(creator_[a-z]\d{2})\b", msg_low)
        mentioned_cid = None
        if m_cid:
            raw_token = m_cid.group(1).upper()
            mentioned_cid = "Creator_" + raw_token.split("_")[1]
            if mentioned_cid not in idx_map:
                mentioned_cid = None

        is_why_question = any(
            p in msg_low for p in ("why not", "what about", "why did", "why skip", "explain creator", "tell me about", "how about")
        ) and not any(p in msg_low for p in ("add ", "include ", "force ", "back ", "swap in"))

        if is_why_question and mentioned_cid:
            c = idx_map[mentioned_cid]
            backed_ids = {b["creator_id"]: b for b in current_plan["backed_creators"]}
            if mentioned_cid in backed_ids:
                b = backed_ids[mentioned_cid]
                reply = (
                    f"{mentioned_cid} is currently backed for {b['recommended_posts']} post(s) at {b['line_spend_fmt']} (simulated). "
                    f"Influencer Intel projects {b['line_pred_eng']:,} engagements (80% range: {b['line_p10_eng']:,}–{b['line_p90_eng']:,}), "
                    f"Trend Scout rates {b['planned_topic']} at {b['trend_growth_pct']:+.1f}%, and Campaign Auditor scores trust at {b['authenticity_score']}/100."
                )
            else:
                marginal = current_plan["backed_creators"][-1] if current_plan["backed_creators"] else None
                reasons = []
                if not c["safety_pass"]:
                    reasons.append("failed the brand-safety caption check")
                if c["audit_risk"] == "high":
                    reasons.append(f"Campaign Auditor flagged high anomaly risk ({c['audit_notes'][0].lower()}, trust {c['authenticity_score']}/100)")
                elif c["audit_risk"] == "medium" and new_state["max_audit_risk"] == "low":
                    reasons.append(f"filtered out by your strict low-risk audit guardrail (trust {c['authenticity_score']}/100, medium watch)")
                if marginal and c["utility_per_1k_inr"] < marginal["utility_per_1k_inr"]:
                    reasons.append(
                        f"delivers {c['pred_eng_per_1k_inr']:.1f} expected engagements/₹1k ({c['utility_per_1k_inr']:.1f} risk-adjusted utility/₹1k) "
                        f"versus {marginal['creator_id']}'s {marginal['pred_eng_per_1k_inr']:.1f} engagements/₹1k at {format_inr(c['simulated_fee_inr'])}/post (simulated)"
                    )
                if c["simulated_fee_inr"] > current_plan["summary"]["unallocated_inr"] and not reasons:
                    reasons.append(
                        f"their {format_inr(c['simulated_fee_inr'])} simulated fee exceeds your remaining unallocated {current_plan['summary']['unallocated_fmt']}"
                    )
                reason_str = "; and ".join(reasons) if reasons else "ranked slightly below the knapsack efficiency cutoff"
                reply = (
                    f"Passed on {mentioned_cid} ({c['followers_snapshot']:,} snapshot followers, {format_inr(c['simulated_fee_inr'])}/post simulated) because {reason_str}. "
                    f"Influencer Intel projects {int(round(c['pred_eng'])):,} engagements (80% range: {int(round(c['p10_eng'])):,}–{int(round(c['p90_eng'])):,}) in {c['planned_topic']} ({c['trend_growth_pct']:+.1f}% trend). "
                    f"Reply 'Include {mentioned_cid} for 1 post' to override and rebalance."
                )
            return {
                "plan": current_plan,
                "plan_changed": False,
                "action_type": "counterfactual_explanation",
                "assistant_reply": reply,
                "diff": {
                    "added": [],
                    "trimmed": [],
                    "dropped": [],
                    "delta_spend_inr": 0,
                    "delta_spend_fmt": "₹0",
                    "delta_expected_eng": 0,
                    "delta_p10_eng": 0,
                    "trigger_label": f"Counterfactual audit on {mentioned_cid} (roster unchanged)",
                    "counterfactual_note": reply,
                },
            }

        mutations = []
        new_budget, has_new_budget = parse_inr_budget(msg, default_inr=new_state["budget_inr"])
        if has_new_budget and any(w in msg_low for w in ("budget", "cut", "reduce", "increase", "raise", "spend", "cap", "lakh", "₹", "rs", "inr", "000")):
            old_b = new_state["budget_inr"]
            new_state["budget_inr"] = new_budget
            new_state["budget_explicit"] = True
            mutations.append(f"updated budget from {format_inr(old_b)} to {format_inr(new_budget)}")

        if any(p in msg_low for p in ("drop anyone with medium", "no medium", "low risk only", "strict audit", "high trust only", "only low risk", "drop medium")):
            new_state["max_audit_risk"] = "low"
            new_state["audit_explicit"] = True
            mutations.append("tightened Campaign Auditor guardrail to low-risk creators only")
        elif any(p in msg_low for p in ("allow medium", "relax audit", "include medium")):
            new_state["max_audit_risk"] = "medium"
            new_state["audit_explicit"] = True
            mutations.append("relaxed Campaign Auditor guardrail to allow 1-post medium-watch creators")

        if mentioned_cid and any(p in msg_low for p in ("include ", "add ", "back ", "force ", "swap in")):
            k_req = 2 if "2 post" in msg_low or "two post" in msg_low else 1
            new_state["locked_creators"][mentioned_cid] = k_req
            if mentioned_cid in new_state["excluded_creators"]:
                new_state["excluded_creators"].remove(mentioned_cid)
            mutations.append(f"locked {mentioned_cid} into the roster for {k_req} post(s)")
        elif mentioned_cid and any(p in msg_low for p in ("remove ", "drop ", "exclude ", "without ")):
            new_state["locked_creators"].pop(mentioned_cid, None)
            if mentioned_cid not in new_state["excluded_creators"]:
                new_state["excluded_creators"].append(mentioned_cid)
            mutations.append(f"excluded {mentioned_cid} from allocation")

        if any(p in msg_low for p in ("safer", "conservative", "narrower range", "higher floor", "less uncertainty")):
            new_state["risk_lambda"] = 0.58
            new_state["risk_explicit"] = True
            mutations.append("increased downside-uncertainty aversion (λ = 0.58)")
        elif any(p in msg_low for p in ("aggressive", "more upside", "maximize reach", "higher ceiling")):
            new_state["risk_lambda"] = 0.10
            new_state["risk_explicit"] = True
            mutations.append("shifted toward upside reach (λ = 0.10)")

        for topic, kws in BRIEF_TOPIC_LEXICON.items():
            if any(f"more {kw}" in msg_low or f"focus on {kw}" in msg_low or f"shift to {kw}" in msg_low for kw in kws):
                new_state["topic_weights"][topic] = 1.0
                if topic not in new_state["primary_topics"]:
                    new_state["primary_topics"].insert(0, topic)
                mutations.append(f"boosted topic priority on {topic}")

        if not mutations:
            reparsed = parse_campaign_brief(msg)
            new_state = reparsed
            mutations.append(f"re-planned from updated brief at {format_inr(new_state['budget_inr'])}")

        updated_plan = self.build_plan(new_state)
        diff = self._compute_plan_diff(current_plan, updated_plan, trigger_label=", ".join(mutations))

        old_s = current_plan["summary"]
        new_s = updated_plan["summary"]
        delta_eng = new_s["expected_engagements"] - old_s["expected_engagements"]
        delta_spend = new_s["total_spend_inr"] - old_s["total_spend_inr"]

        change_clauses = []
        if diff["added"]:
            change_clauses.append(f"added {', '.join(diff['added'])}")
        if diff["trimmed"]:
            change_clauses.append(f"adjusted {', '.join(diff['trimmed'])}")
        if diff["dropped"]:
            change_clauses.append(f"dropped {', '.join(diff['dropped'])}")
        roster_delta_str = "; ".join(change_clauses) if change_clauses else "kept the same optimal creator set"

        reply = (
            f"Applied: {', '.join(mutations)}. Re-optimized plan allocates {new_s['total_spend_fmt']} across "
            f"{new_s['num_creators']} creators ({new_s['total_posts']} posts, {format_inr(delta_spend)} spend delta) and {roster_delta_str}. "
            f"Expected outcome: {new_s['expected_engagements']:,} verified engagements ({delta_eng:+,}), "
            f"calibrated 80% range {new_s['p10_engagements']:,}–{new_s['p90_engagements']:,} "
            f"({new_s['engagements_per_1k_inr']} eng/₹1k)."
        )

        return {
            "plan": updated_plan,
            "plan_changed": True,
            "action_type": "plan_reoptimized",
            "assistant_reply": reply,
            "diff": diff,
        }

    @staticmethod
    def _compute_plan_diff(old_plan: dict, new_plan: dict, trigger_label: str = "Plan updated") -> dict:
        old_map = {x["creator_id"]: x for x in old_plan["backed_creators"]}
        new_map = {x["creator_id"]: x for x in new_plan["backed_creators"]}

        added = [
            f"{cid} ({new_map[cid]['recommended_posts']}p · {new_map[cid]['line_spend_fmt']})"
            for cid in new_map if cid not in old_map
        ]
        dropped = [
            f"{cid} (−{old_map[cid]['line_spend_fmt']})"
            for cid in old_map if cid not in new_map
        ]
        trimmed = [
            f"{cid} ({old_map[cid]['recommended_posts']} → {new_map[cid]['recommended_posts']} posts)"
            for cid in new_map if cid in old_map and old_map[cid]["recommended_posts"] != new_map[cid]["recommended_posts"]
        ]
        d_spend = new_plan["summary"]["total_spend_inr"] - old_plan["summary"]["total_spend_inr"]
        return {
            "added": added,
            "added_ids": [cid for cid in new_map if cid not in old_map],
            "trimmed": trimmed,
            "post_adjusted": trimmed,
            "dropped": dropped,
            "dropped_ids": [cid for cid in old_map if cid not in new_map],
            "delta_spend_inr": d_spend,
            "delta_spend_fmt": ("+" + format_inr(d_spend)) if d_spend > 0 else format_inr(d_spend),
            "delta_expected_eng": new_plan["summary"]["expected_engagements"] - old_plan["summary"]["expected_engagements"],
            "delta_p10_eng": new_plan["summary"]["p10_engagements"] - old_plan["summary"]["p10_engagements"],
            "trigger_label": trigger_label,
        }
