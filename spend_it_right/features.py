"""
Causal Pre-Publish Feature Engineering, TruncatedSVD Caption Semantic Embeddings,
& Simulated Creator Rate-Card Pricing.

Strictly enforces temporal causality (Check #1, Page 7):
  1. For any post published at timestamp t_i, all creator history & semantic-affinity
     features are computed exclusively from posts published strictly prior to t_i (t_j < t_i).
  2. The caption TF-IDF + TruncatedSVD semantic & commercial-intent embedder is fitted
     strictly on the pre-Nov-2018 training split (`temporal_split == 'train'`).
"""
import copy
import csv
import datetime
import math
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

TOPICS = [
    "Skincare & Sun Care",
    "Beauty & Makeup Tutorials",
    "Campus & Youth Lifestyle",
    "Fitness & Outdoor Sports",
    "Travel & Beach Sun",
    "Fashion & Streetwear",
    "Food & Cafe Culture",
    "Tech, Gaming & Study Gear",
    "General Lifestyle",
]
TOPIC_TO_IDX = {t: i for i, t in enumerate(TOPICS)}

CATEGORIES = [
    "Creators & Celebrities",
    "Publishers",
    "Personal Goods & General Merchandise Stores",
    "General Interest",
    "Lifestyle Services",
    "Other",
]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}

N_SVD_COMPONENTS = 16

FEATURE_NAMES_FULL = [
    "log_followers_snapshot",       # 0 (crawl-time snapshot; ablated in Check #1b)
    "log_follower_following_ratio", # 1 (crawl-time snapshot; ablated in Check #1b)
    "log_prior_posts_observed",     # 2
    "log_roll_mean_3",              # 3
    "log_roll_mean_5",              # 4
    "log_roll_mean_10",             # 5
    "log_roll_median_10",           # 6
    "log_ewma_anchor",              # 7 (robust winsorized causal EWMA anchor)
    "roll_std_log_10",              # 8
    "recent_momentum_3v10_log",     # 9
    "prior_topic_count",            # 10
    "topic_residual_log_lift",      # 11
    "prior_tutorial_count",         # 12
    "tutorial_residual_log_lift",   # 13
    "sponsored_residual_log_lift",  # 14
    "log_days_since_prev_post",     # 15
    "is_sponsored",                 # 16
    "primary_topic_idx",            # 17 (categorical)
    "account_cat_idx",              # 18 (categorical)
    "is_tutorial_format",           # 19
    "has_promo_cta",                # 20
    "hashtag_count",                # 21
    "mention_count",                # 22
    "log_word_count",               # 23
    "valence",                      # 24
    "arousal",                      # 25
    "authentic_tone",               # 26
    "clout_tone",                   # 27
    "emoji_rate",                   # 28
    "question_rate",                # 29
    "hour_utc",                     # 30
    "day_of_week",                  # 31
    "log_ewma_base",                # 32
    "log_ewma_fast",                # 33
    "log_ewma_slow",                # 34
    "last_1_log_eng",               # 35
    "last_2_log_mean",              # 36
    "log_roll_median_5",            # 37
    "log_roll_mean_20",             # 38
    "log_roll_median_20",           # 39
    "raw_log_roll_mean_5",          # 40
    "raw_log_roll_median_5",        # 41
    "roll_iqr_log_10",              # 42
    "roll_std_log_5",               # 43
    "emp_lower_spread_p15",         # 44
    "emp_upper_spread_p85",         # 45
    "last_1_spike_over_med10",      # 46
    "ewma_trend_fast_vs_slow",      # 47
    "skew_mean_vs_med_10",          # 48
    "recent_10_post_log_slope",     # 49
    "relative_cadence_log_ratio",   # 50
    "posts_in_last_24h",            # 51
    "posts_in_last_7d",             # 52
    "hist_comment_like_ratio",      # 53
    "has_secondary_topic",          # 54
    "caption_char_len",             # 55
    "caption_uppercase_ratio",      # 56
    "hashtag_to_word_ratio",        # 57
    "complexity_score",             # 58
    "concreteness_score",           # 59
    "positive_tone",                # 60
    "exclam_rate",                  # 61
    "lex_health_wellness",          # 62
    "lex_leisure_travel",           # 63
    "lex_food",                     # 64
    "lex_tech",                     # 65
    "lex_allure_beauty",            # 66
    "lex_social_youth",             # 67
    "lex_risk_profanity",           # 68
    "hour_sin",                     # 69
    "hour_cos",                     # 70
    "creator_caption_sem_affinity", # 71
    "creator_lift_sem_affinity",    # 72
] + [f"caption_svd_{k:02d}" for k in range(N_SVD_COMPONENTS)]  # 73..88

SNAPSHOT_FEATURE_INDICES = [0, 1]
ANCHOR_FEATURE_INDEX = 7


def _fast_median(vals: list) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if (n % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])


def _fast_quantile_sorted(s: list, q: float) -> float:
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _fast_std(vals: list, mean_val: float) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    return math.sqrt(sum((x - mean_val) ** 2 for x in vals) / n)


def simulated_post_fee_inr(followers: int, account_category: str, primary_niche: str) -> int:
    """
    Transparent Simulated Creator Pricing Formula in INR (Page 6 & Page 7 Compliance).
    Labeled explicitly as [Simulated Fee] everywhere in UI, API, and Report.
    Uses ONLY pre-campaign follower tier and category (zero dependence on future outcomes).
    """
    niche_mult = {
        "Skincare & Sun Care": 1.10,
        "Beauty & Makeup Tutorials": 1.08,
        "Tech, Gaming & Study Gear": 1.12,
        "Fashion & Streetwear": 1.05,
        "Fitness & Outdoor Sports": 1.03,
        "Campus & Youth Lifestyle": 0.94,
        "Travel & Beach Sun": 1.05,
        "Food & Cafe Culture": 0.96,
        "General Lifestyle": 1.00,
    }.get(primary_niche, 1.00)

    raw_inr = (15000.0 + 3.65 * (max(followers, 1000) ** 0.90)) * niche_mult
    clamped = max(raw_inr, 20000.0)
    return int(round(clamped / 5000.0) * 5000)


def compose_post_semantic_text(
    primary_topic: str,
    secondary_topic: str,
    is_sponsored: int,
    is_tutorial: int,
    has_promo_cta: int,
    caption_preview: str,
) -> str:
    sp = "sponsored_ad" if is_sponsored else "organic_post"
    tu = "tutorial_routine" if is_tutorial else ""
    ct = "promo_cta" if has_promo_cta else ""
    return f"{primary_topic} {secondary_topic} {sp} {tu} {ct} {caption_preview or ''}"


class CausalCaptionEmbedder:
    """
    Fast word (1-2 gram) + char-wb (3-4 gram hashed TF-IDF) + TruncatedSVD
    semantic & commercial-intent caption embedder fitted strictly on training posts
    (< 2018-11-01).
    """

    def __init__(self, n_components: int = N_SVD_COMPONENTS):
        self.n_components = n_components
        self.vectorizer = FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    max_features=2600,
                    ngram_range=(1, 2),
                    min_df=5,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                Pipeline([
                    (
                        "hash",
                        HashingVectorizer(
                            analyzer="char_wb",
                            ngram_range=(3, 4),
                            n_features=2048,
                            alternate_sign=False,
                            norm=None,
                        ),
                    ),
                    ("tfidf", TfidfTransformer(sublinear_tf=True)),
                ]),
            ),
        ])
        self.svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=42)

    def fit(self, train_texts: list[str]):
        X_tr = self.vectorizer.fit_transform(train_texts)
        self.svd.fit(X_tr)
        return self

    def transform(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X_t = self.vectorizer.transform(texts)
        E = self.svd.transform(X_t).astype(np.float64)
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        E_unit = E / np.maximum(norms, 1e-8)
        return E, E_unit


class CreatorCausalState:
    """
    Tracks strictly causal pre-publish engagement, topic/format residual lift,
    cadence, and semantic caption centroid state for a single anonymized creator.
    """

    def __init__(self):
        self.engs: list[float] = []
        self.lengs: list[float] = []
        self.timestamps: list[int] = []
        self.cl_ratios: list[float] = []
        self.recent_posts: list[dict] = []

        self.ewma_fast: float = 0.0
        self.ewma_med: float = 0.0
        self.ewma_base: float = 0.0
        self.ewma_slow: float = 0.0

        self.topic_res: dict[str, list[float]] = {}
        self.tut_res: list[float] = []
        self.nontut_res: list[float] = []
        self.spon_res: list[float] = []
        self.org_res: list[float] = []

        self.emb_ewma: np.ndarray | None = None
        self.emb_lift_sum: np.ndarray | None = None
        self.emb_weight_sum: float = 0.0

    def build_feature_vector(
        self,
        post: dict,
        e_vec: np.ndarray,
        e_unit: np.ndarray,
    ) -> tuple[list[float], dict]:
        prior_e = self.engs
        prior_le = self.lengs
        prior_t = self.timestamps
        n_prior = len(prior_e)

        fol = max(int(post["followers_snapshot"]), 1)
        foll_ing = max(int(post["following_snapshot"]), 1)
        log_fol = math.log1p(fol)
        log_ff_ratio = math.log((fol + 1.0) / (foll_ing + 1.0))

        e3 = prior_e[-3:]
        e5 = prior_e[-5:]
        e10 = prior_e[-10:]
        rm3 = sum(e3) / len(e3)
        rm5 = sum(e5) / len(e5)
        rm10 = sum(e10) / len(e10)
        rmed5 = _fast_median(e5)
        rmed10 = _fast_median(e10)

        le3 = prior_le[-3:]
        le5 = prior_le[-5:]
        le10 = prior_le[-10:]
        le15 = prior_le[-15:]
        le20 = prior_le[-20:]

        last1_le = prior_le[-1]
        last2_le = 0.5 * (prior_le[-1] + prior_le[-2])
        lmean3 = sum(le3) / len(le3)
        lmean5 = sum(le5) / len(le5)
        lmed5 = _fast_median(le5)
        lmean10 = sum(le10) / len(le10)
        s_le10 = sorted(le10)
        lmed10 = _fast_quantile_sorted(s_le10, 0.50)
        liqr10 = _fast_quantile_sorted(s_le10, 0.75) - _fast_quantile_sorted(s_le10, 0.25)
        s_le15 = sorted(le15)
        lp15_15 = _fast_quantile_sorted(s_le15, 0.15)
        lp85_15 = _fast_quantile_sorted(s_le15, 0.85)
        lmean20 = sum(le20) / len(le20)
        lmed20 = _fast_median(le20)
        std_le10 = _fast_std(le10, lmean10)
        std_le5 = _fast_std(le5, lmean5)

        ew_fast = self.ewma_fast
        ew_med = self.ewma_med
        ew_base = self.ewma_base
        ew_slow = self.ewma_slow

        spike_last1 = last1_le - lmed10
        trend_fast_slow = ew_fast - ew_slow
        mean_vs_med_10 = lmean10 - lmed10
        mom_3v10_log = lmean3 - lmean10

        k_sl = len(le10)
        if k_sl >= 4:
            xm = 0.5 * (k_sl - 1)
            num = sum((j - xm) * (le10[j] - lmean10) for j in range(k_sl))
            den = sum((j - xm) ** 2 for j in range(k_sl))
            slope_10 = num / max(den, 1e-6)
        else:
            slope_10 = 0.0

        cur_ts = int(post["unix_ts"])
        days_gap = max(0.0, (cur_ts - prior_t[-1]) / 86400.0)
        recent_gaps = [
            max(0.01, (prior_t[j] - prior_t[j - 1]) / 86400.0)
            for j in range(max(1, n_prior - 10), n_prior)
        ]
        med_gap = _fast_median(recent_gaps) if recent_gaps else 3.0
        rel_cadence = math.log1p(days_gap) - math.log1p(med_gap)

        posts_last_24h = sum(1 for ts_p in prior_t[-10:] if 0 <= (cur_ts - ts_p) <= 86400)
        posts_last_7d = sum(1 for ts_p in prior_t[-25:] if 0 <= (cur_ts - ts_p) <= 7 * 86400)

        med_cl_hist = _fast_median(self.cl_ratios[-10:]) if self.cl_ratios else 0.015

        t_name = post["primary_topic"]
        t_res = self.topic_res.get(t_name, [])
        n_t = len(t_res)
        topic_log_lift = sum(t_res) / (n_t + 3.0)

        n_tut = len(self.tut_res)
        tut_log_lift = (sum(self.tut_res) / (n_tut + 3.0)) - (
            sum(self.nontut_res) / (len(self.nontut_res) + 3.0)
        )
        spon_log_lift = (sum(self.spon_res) / (len(self.spon_res) + 3.0)) - (
            sum(self.org_res) / (len(self.org_res) + 3.0)
        )

        topic_lift_ratio = float(math.exp(min(max(topic_log_lift, -0.75), 0.75)))
        tut_lift_ratio = float(math.exp(min(max(tut_log_lift, -0.75), 0.75)))
        spon_ret_ratio = float(math.exp(min(max(spon_log_lift, -0.75), 0.75)))

        if self.emb_ewma is not None:
            c_norm_val = math.sqrt(float(np.dot(self.emb_ewma, self.emb_ewma)))
            sem_affinity_creator = float(np.dot(e_unit, self.emb_ewma)) / max(c_norm_val, 1e-8)
        else:
            sem_affinity_creator = 0.5

        if self.emb_lift_sum is not None and self.emb_weight_sum > 1e-6:
            sem_lift_affinity = float(np.dot(e_unit, self.emb_lift_sum)) / self.emb_weight_sum
        else:
            sem_lift_affinity = 0.0

        dt_obj = datetime.datetime.fromtimestamp(cur_ts, datetime.UTC)
        t_idx = TOPIC_TO_IDX.get(t_name, TOPIC_TO_IDX["General Lifestyle"])
        has_sec_topic = 1.0 if post.get("secondary_topic") else 0.0
        c_idx = CAT_TO_IDX.get(post["account_category"], CAT_TO_IDX["Other"])

        cap_preview = post.get("caption_redacted_preview") or ""
        cap_chars = float(len(cap_preview))
        upper_cnt = sum(1 for ch in cap_preview if ch.isupper())
        upper_ratio = upper_cnt / max(cap_chars, 1.0)
        wc = float(post["word_count"])
        tag_per_word = float(post["hashtag_count"]) / max(wc, 1.0)
        hour_rad = 2.0 * math.pi * dt_obj.hour / 24.0

        feat_vec = [
            log_fol,
            log_ff_ratio,
            math.log1p(n_prior),
            lmean3,
            lmean5,
            lmean10,
            lmed10,
            ew_med,
            std_le10,
            mom_3v10_log,
            float(n_t),
            topic_log_lift,
            float(n_tut),
            tut_log_lift,
            spon_log_lift,
            math.log1p(days_gap),
            float(post["is_sponsored"]),
            float(t_idx),
            float(c_idx),
            float(post["is_tutorial_format"]),
            float(post["has_promo_cta"]),
            float(post["hashtag_count"]),
            float(post["mention_count"]),
            math.log1p(max(0.0, wc)),
            float(post["valence"]),
            float(post["arousal"]),
            float(post["authentic_tone"]),
            float(post["clout_tone"]),
            float(post["emoji_rate"]),
            float(post["question_rate"]),
            float(dt_obj.hour),
            float(dt_obj.weekday()),
            ew_base,
            ew_fast,
            ew_slow,
            last1_le,
            last2_le,
            lmed5,
            lmean20,
            lmed20,
            math.log1p(max(0.0, rm5)),
            math.log1p(max(0.0, rmed5)),
            liqr10,
            std_le5,
            lp15_15 - ew_med,
            lp85_15 - ew_med,
            spike_last1,
            trend_fast_slow,
            mean_vs_med_10,
            slope_10,
            rel_cadence,
            float(posts_last_24h),
            float(posts_last_7d),
            math.log1p(med_cl_hist * 100.0),
            has_sec_topic,
            cap_chars,
            upper_ratio,
            tag_per_word,
            float(post["complexity_score"]),
            float(post["concreteness_score"]),
            float(post["positive_tone"]),
            float(post["exclam_rate"]),
            float(post["lex_health_wellness"]),
            float(post["lex_leisure_travel"]),
            float(post["lex_food"]),
            float(post["lex_tech"]),
            float(post["lex_allure_beauty"]),
            float(post["lex_social_youth"]),
            float(post["lex_risk_profanity"]),
            math.sin(hour_rad),
            math.cos(hour_rad),
            sem_affinity_creator,
            sem_lift_affinity,
            *e_vec.tolist(),
        ]

        meta = {
            "rolling_mean_5": round(rm5, 1),
            "rolling_median_10": round(rmed10, 1),
            "prior_post_count": n_prior,
            "prior_topic_count": n_t,
            "prior_tutorial_count": n_tut,
            "topic_lift_ratio": round(topic_lift_ratio, 2),
            "tutorial_lift_ratio": round(tut_lift_ratio, 2),
            "sponsored_retention_ratio": round(spon_ret_ratio, 2),
            "semantic_affinity_pct": int(round(np.clip((sem_affinity_creator + 0.1) * 95.0, 25.0, 99.0))),
        }
        return feat_vec, meta

    def update(self, post: dict, e_unit: np.ndarray):
        eng = float(post["total_engagements"])
        leng = math.log1p(eng)
        cl_r = float(post["comment_count"]) / max(float(post["like_count"]), 1.0)

        if not self.engs:
            cur_base = leng
            self.ewma_fast = leng
            self.ewma_med = leng
            self.ewma_base = leng
            self.ewma_slow = leng
            self.emb_ewma = e_unit.copy()
            self.emb_lift_sum = np.zeros_like(e_unit)
        else:
            cur_base = self.ewma_base
            clamped_leng = min(max(leng, self.ewma_med - 0.85), self.ewma_med + 0.85)
            self.ewma_med = 0.30 * clamped_leng + 0.70 * self.ewma_med
            self.ewma_fast = 0.45 * leng + 0.55 * self.ewma_fast
            self.ewma_base = 0.35 * leng + 0.65 * self.ewma_base
            self.ewma_slow = 0.12 * leng + 0.88 * self.ewma_slow

            res_lift = min(max(leng - cur_base, -1.2), 1.2)
            self.emb_ewma = 0.25 * e_unit + 0.75 * self.emb_ewma
            self.emb_lift_sum = 0.92 * self.emb_lift_sum + res_lift * e_unit
            self.emb_weight_sum = 0.92 * self.emb_weight_sum + 1.0

        res_b = min(max(leng - cur_base, -1.5), 1.5)
        t_name = post["primary_topic"]
        self.topic_res.setdefault(t_name, []).append(res_b)
        if post["is_tutorial_format"]:
            self.tut_res.append(res_b)
        else:
            self.nontut_res.append(res_b)
        if post["is_sponsored"]:
            self.spon_res.append(res_b)
        else:
            self.org_res.append(res_b)

        self.engs.append(eng)
        self.lengs.append(leng)
        self.timestamps.append(int(post["unix_ts"]))
        self.cl_ratios.append(cl_r)
        # Keep lightweight recent 10 post style records for live planning template synthesis
        slim_post = {
            k: post[k]
            for k in (
                "unix_ts", "followers_snapshot", "following_snapshot", "account_category",
                "hashtag_count", "mention_count", "word_count", "valence", "arousal",
                "complexity_score", "concreteness_score", "authentic_tone", "clout_tone",
                "positive_tone", "emoji_rate", "question_rate", "exclam_rate",
                "lex_health_wellness", "lex_leisure_travel", "lex_food", "lex_tech",
                "lex_allure_beauty", "lex_social_youth", "lex_risk_profanity",
                "caption_redacted_preview",
            )
        }
        self.recent_posts.append(slim_post)
        if len(self.recent_posts) > 12:
            self.recent_posts.pop(0)


def load_posts_and_build_causal_features(
    csv_path: str,
    planning_cutoff_ts: int | None = None,
    return_artifacts: bool = False,
):
    """
    Loads anonymized_creator_posts.csv, sorts strictly chronologically, fits the
    caption semantic TruncatedSVD embedder strictly on the pre-Nov-2018 training split,
    and constructs causal pre-publish feature vectors X, targets y_raw, and metadata.
    """
    rows = []
    float_cols = (
        "word_count", "valence", "arousal", "complexity_score",
        "concreteness_score", "authentic_tone", "clout_tone",
        "positive_tone", "emoji_rate", "question_rate", "exclam_rate",
        "lex_health_wellness", "lex_leisure_travel", "lex_food",
        "lex_tech", "lex_allure_beauty", "lex_social_youth", "lex_risk_profanity",
    )
    int_cols = (
        "unix_ts", "followers_snapshot", "following_snapshot", "total_posts_snapshot",
        "is_sponsored", "is_tutorial_format", "has_promo_cta", "hashtag_count",
        "mention_count", "like_count", "comment_count", "total_engagements",
    )
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            for ic in int_cols:
                r[ic] = int(r[ic])
            for fc in float_cols:
                r[fc] = float(r[fc])
            rows.append(r)

    rows.sort(key=lambda x: (x["unix_ts"], x["post_id"]))

    all_texts = [
        compose_post_semantic_text(
            r["primary_topic"],
            r.get("secondary_topic", ""),
            r["is_sponsored"],
            r["is_tutorial_format"],
            r["has_promo_cta"],
            r.get("caption_redacted_preview", ""),
        )
        for r in rows
    ]
    train_texts = [all_texts[i] for i, r in enumerate(rows) if r["temporal_split"] == "train"]
    caption_embedder = CausalCaptionEmbedder(n_components=N_SVD_COMPONENTS).fit(train_texts)
    E_all, E_unit_all = caption_embedder.transform(all_texts)

    states: dict[str, CreatorCausalState] = {}
    pre_cutoff_states: dict[str, CreatorCausalState] = {}
    cutoff_captured = False

    records = []
    X_list = []
    y_raw_list = []

    for idx, r in enumerate(rows):
        if (
            planning_cutoff_ts is not None
            and not cutoff_captured
            and r["unix_ts"] >= planning_cutoff_ts
        ):
            pre_cutoff_states = {cid: copy.deepcopy(st) for cid, st in states.items()}
            cutoff_captured = True

        cid = r["creator_id"]
        st = states.get(cid)
        if st is None:
            st = CreatorCausalState()
            states[cid] = st

        e_vec = E_all[idx]
        e_unit = E_unit_all[idx]

        if len(st.engs) >= 3:
            feat_vec, meta = st.build_feature_vector(r, e_vec, e_unit)
            r_enriched = dict(r)
            r_enriched.update(meta)
            records.append(r_enriched)
            X_list.append(feat_vec)
            y_raw_list.append(float(r["total_engagements"]))

        # Strictly AFTER building pre-publish vector, advance creator's causal state
        st.update(r, e_unit)

    if planning_cutoff_ts is not None and not cutoff_captured:
        pre_cutoff_states = {cid: copy.deepcopy(st) for cid, st in states.items()}

    X = np.array(X_list, dtype=np.float64)
    y_raw = np.array(y_raw_list, dtype=np.float64)

    if return_artifacts:
        return rows, records, X, y_raw, caption_embedder, pre_cutoff_states
    return rows, records, X, y_raw
