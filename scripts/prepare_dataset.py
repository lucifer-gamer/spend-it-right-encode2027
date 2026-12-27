"""
Reproducible Upstream Data Fetch & Strict Privacy Anonymizer.

Streams 12 evenly spaced 8 MB slices across the public MIT-licensed Instagram
creator dataset (`ishanayal16/influencer_data` on HuggingFace), decodes exact
UTC publication timestamps from 64-bit Instagram Snowflake Media IDs, filters to
longitudinal accounts (>=15 pre-cutoff posts and >=3 post-cutoff posts), and
irreversibly anonymizes all creator handles (`Creator_A01` .. `Creator_F29`) and
caption @mentions before writing `data/anonymized_creator_posts.csv`.

Note: `data/anonymized_creator_posts.csv` is already included in the repository
so `python run_validation.py` and `python app.py` work out-of-the-box offline.
"""
import csv
import datetime
import hashlib
import json
import os
import re
import urllib.request
from collections import Counter

UPSTREAM_URL = "https://huggingface.co/datasets/ishanayal16/influencer_data/resolve/main/merged_file%20fd.csv"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data")

CUT_TRAIN_END = "2018-11-01 00:00:00"
CUT_PLAN_TODAY = "2019-01-15 00:00:00"

TOPIC_RULES = {
    "Skincare & Sun Care": [
        r"\bsunscreen\b", r"\bspf\b", r"\bskincare\b", r"\bskin care\b",
        r"\bmoisturiz", r"\bserum\b", r"\bglow\b", r"\buv\b", r"\bsunburn\b",
        r"\bcleanser\b", r"\bfacial\b", r"\bacne\b", r"\bhydrat", r"\bdewy\b", r"\bderma"
    ],
    "Beauty & Makeup Tutorials": [
        r"\bmakeup\b", r"\btutorial\b", r"\broutine\b", r"\blipstick\b",
        r"\bfoundation\b", r"\bpalette\b", r"\bcosmetic", r"\blashes\b",
        r"\bbrows\b", r"\bconcealer\b", r"\bgrwm\b", r"\bbeauty\b"
    ],
    "Campus & Youth Lifestyle": [
        r"\bcollege\b", r"\bstudent\b", r"\bcampus\b", r"\buni\b",
        r"\buniversity\b", r"\bclass\b", r"\bstudy\b", r"\bdorm\b",
        r"\bsemester\b", r"\bexam", r"\bschool\b", r"\bgraduat",
        r"\bteen", r"\byouth\b", r"\bweekend\b", r"\bbestie"
    ],
    "Fitness & Outdoor Sports": [
        r"\bfitness\b", r"\bworkout\b", r"\bgym\b", r"\brunning\b",
        r"\brun\b", r"\byoga\b", r"\bhike\b", r"\bhiking\b", r"\boutdoor",
        r"\btraining\b", r"\bcardio\b", r"\bathlet", r"\bsweat\b", r"\bsport"
    ],
    "Travel & Beach Sun": [
        r"\bbeach\b", r"\bsummer\b", r"\btravel\b", r"\bvacation\b",
        r"\btrip\b", r"\bisland\b", r"\bocean\b", r"\bpool\b",
        r"\bsunshine\b", r"\bsunny\b", r"\bresort\b", r"\bcoast\b", r"\bexplore\b"
    ],
    "Fashion & Streetwear": [
        r"\boutfit\b", r"\boottd\b", r"\bootd\b", r"\bfashion\b",
        r"\bstyle\b", r"\bstreetwear\b", r"\bdress\b", r"\bdenim\b",
        r"\bsneaker", r"\bwardrobe\b", r"\blookbook\b"
    ],
    "Food & Cafe Culture": [
        r"\bcoffee\b", r"\bcafe\b", r"\bbrunch\b", r"\brecipe\b",
        r"\bfoodie\b", r"\bvegan\b", r"\bmatcha\b", r"\bsmoothie\b",
        r"\bdessert\b", r"\brestaurant\b", r"\bsnack"
    ],
    "Tech, Gaming & Study Gear": [
        r"\blaptop\b", r"\bphone\b", r"\btech\b", r"\bgaming\b",
        r"\bsetup\b", r"\bdesk\b", r"\bapp\b", r"\bgadget",
        r"\bcamera\b", r"\bcode\b", r"\bpodcast\b"
    ],
}
COMPILED_TOPICS = {t: re.compile("|".join(pats), re.I) for t, pats in TOPIC_RULES.items()}
TUTORIAL_RX = re.compile(r"\btutorial\b|\broutine\b|\bhow to\b|\bstep[s]?\b|\btips\b|\breview\b|\bgrwm\b|\bguide\b", re.I)
PROMO_RX = re.compile(r"\bdiscount\b|\bcode\b|\blink in bio\b|\bgiveaway\b|\bpartner\b|\bad\b|\bsponsored\b|\bpromo\b", re.I)
MENTION_RX = re.compile(r"@[A-Za-z0-9._]+")
URL_RX = re.compile(r"https?://\S+|www\.\S+")


def parse_ig_snowflake_ts(val: str):
    s = str(val).split("_")[0].split(".")[0].strip()
    if s.isdigit() and len(s) >= 16:
        ms = (int(s) >> 23) + 1314220021721
        if 1300000000000 <= ms <= 1650000000000:
            return ms / 1000.0
    return None


def scrub_caption(caption: str, raw_handle: str) -> str:
    if not caption:
        return ""
    text = URL_RX.sub("[link]", caption)
    text = MENTION_RX.sub("@partner", text)
    if raw_handle:
        text = re.compile(re.escape(raw_handle), re.I).sub("[creator]", text)
        stem = re.sub(r"[^A-Za-z0-9]", "", raw_handle)
        if len(stem) >= 4:
            text = re.compile(re.escape(stem), re.I).sub("[creator]", text)
    return re.sub(r"\s+", " ", text).strip()[:120]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    req_h = urllib.request.Request(UPSTREAM_URL, headers={"Range": "bytes=0-4095"})
    with urllib.request.urlopen(req_h, timeout=30) as resp:
        cr = resp.headers.get("Content-Range", "")
        total_size = int(cr.split("/")[-1]) if "/" in cr else 2402408669
        header_line = resp.read().decode("utf-8", errors="replace").splitlines()[0]
    header = next(csv.reader([header_line]))
    col_idx = {c: i for i, c in enumerate(header)}

    slice_size = 8 * 1024 * 1024
    n_slices = 12
    step = (total_size - slice_size) // (n_slices - 1)

    parsed = []
    pre_counts = Counter()
    post_counts = Counter()

    for s_i in range(n_slices):
        start = 0 if s_i == 0 else s_i * step
        end = min(total_size - 1, start + slice_size - 1)
        req = urllib.request.Request(UPSTREAM_URL, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            lines = resp.read().decode("utf-8", errors="replace").splitlines()[1:-1]
        for row in csv.reader(lines):
            if len(row) < len(header):
                continue
            ts = parse_ig_snowflake_ts(row[col_idx["Json_Name"]])
            if ts is None:
                continue
            try:
                fol = float(row[col_idx["Followers"]])
                lk = float(row[col_idx["like_count"]])
                cm = float(row[col_idx["comment_count"]])
                if fol <= 0 or lk < 0 or cm < 0:
                    continue
            except Exception:
                continue
            h = row[col_idx["Name_x"]].strip()
            if not h:
                continue
            dt_str = datetime.datetime.fromtimestamp(ts, datetime.UTC).strftime("%Y-%m-%d %H:%M:%S")
            if dt_str < CUT_PLAN_TODAY:
                pre_counts[h] += 1
            else:
                post_counts[h] += 1
            parsed.append((row, ts, dt_str))
        print(f"Fetched slice {s_i + 1}/{n_slices}")

    eligible = sorted(
        [c for c in pre_counts if pre_counts[c] >= 15 and post_counts[c] >= 3],
        key=lambda h: hashlib.sha256(("SpendItRight_EnCode2027_" + h).encode("utf-8")).hexdigest(),
    )
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    anon_map = {h: f"Creator_{letters[i // 99]}{(i % 99) + 1:02d}" for i, h in enumerate(eligible)}

    seen = set()
    kept = []
    for row, ts_f, dt_str in parsed:
        h = row[col_idx["Name_x"]].strip()
        if h not in anon_map:
            continue
        cid = anon_map[h]
        ts = int(round(ts_f))
        likes = max(0, int(float(row[col_idx["like_count"]])))
        comms = max(0, int(float(row[col_idx["comment_count"]])))
        if (cid, ts, likes, comms) in seen:
            continue
        seen.add((cid, ts, likes, comms))

        cap = row[col_idx["caption"]] or ""
        hits = [t for t, rx in COMPILED_TOPICS.items() if rx.search(cap)]
        split = "train" if dt_str < CUT_TRAIN_END else ("calibration" if dt_str < CUT_PLAN_TODAY else "test")

        def fv(name):
            try:
                return round(float(row[col_idx[name]]), 4)
            except Exception:
                return 0.0

        post_hash = hashlib.sha256(f"{cid}_{ts}_{likes}".encode()).hexdigest()[:10]
        kept.append({
            "post_id": f"P_{post_hash}",
            "creator_id": cid,
            "unix_ts": ts,
            "utc_datetime": dt_str,
            "temporal_split": split,
            "account_category": row[col_idx["Category"]] or "Creators & Celebrities",
            "followers_snapshot": int(float(row[col_idx["Followers"]])),
            "following_snapshot": int(fv("Following")),
            "total_posts_snapshot": int(fv("Posts")),
            "is_sponsored": 1 if str(row[col_idx["Sponsored"]]).strip() in ("1", "1.0", "True", "true") else 0,
            "primary_topic": hits[0] if hits else "General Lifestyle",
            "secondary_topic": hits[1] if len(hits) > 1 else "",
            "is_tutorial_format": 1 if TUTORIAL_RX.search(cap) else 0,
            "has_promo_cta": 1 if PROMO_RX.search(cap) else 0,
            "hashtag_count": int(fv("hashtag_count")),
            "mention_count": int(fv("mention_count")),
            "word_count": round(fv("WC"), 2),
            "valence": fv("Valence"),
            "arousal": fv("Arousal"),
            "complexity_score": fv("complexity_score"),
            "concreteness_score": fv("Concreteness_Score"),
            "authentic_tone": fv("Authentic"),
            "clout_tone": fv("Clout"),
            "positive_tone": fv("Tone"),
            "emoji_rate": fv("Emoji"),
            "question_rate": fv("QMark"),
            "exclam_rate": fv("Exclam"),
            "lex_health_wellness": round(fv("health") + fv("wellness"), 3),
            "lex_leisure_travel": round(fv("leisure") + fv("home"), 3),
            "lex_food": round(fv("food"), 3),
            "lex_tech": round(fv("tech"), 3),
            "lex_allure_beauty": round(fv("allure"), 3),
            "lex_social_youth": round(fv("socrefs") + fv("friend"), 3),
            "lex_risk_profanity": round(fv("swear") + fv("conflict") + fv("risk"), 3),
            "like_count": likes,
            "comment_count": comms,
            "total_engagements": likes + comms,
            "caption_redacted_preview": scrub_caption(cap, h),
        })

    kept.sort(key=lambda r: (r["unix_ts"], r["creator_id"]))
    out_csv = os.path.join(OUT_DIR, "anonymized_creator_posts.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fout:
        w = csv.DictWriter(fout, fieldnames=list(kept[0].keys()))
        w.writeheader()
        w.writerows(kept)
    print(f"Wrote {len(kept)} anonymized posts across {len(eligible)} creators to {out_csv}")


if __name__ == "__main__":
    main()
