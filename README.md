# Spend It Right — AI-Native Creator Campaign Planning Co-Pilot

**EnCode 2027: Code To Innovate (UDGAM '27 · IIT Guwahati × Live2.ai)**  
**Team:** `LOSERS` (`U47K1O9G`) · Vaibhav Rastogi, Devam Burhan, Vipul Agarwal, Meenal Jain (IIT Ropar)  
**Live Interactive Web Prototype (Zero Cold-Start):** https://lucifer-gamer.github.io/spend-it-right-encode2027/  
**GitHub Repository:** https://github.com/lucifer-gamer/spend-it-right-encode2027

> *"What would planning a creator campaign look like if a brand could simply say what it wants, and AI worked out who to back, how much to spend, and what to expect?"*

**Spend It Right** replaces filter-heavy influencer spreadsheets and ungrounded chatbots with one unified, model-backed media-planning workspace. A brand manager states a plain-language goal and budget (for example, *"We are launching a sunscreen for college students and we have ₹10 lakh"*), and three specialist ML agents converge on an actionable, risk-calibrated creator spending plan that adapts in milliseconds when questioned or re-constrained.

---

## System Architecture

```
Plain-Language Goal & Budget ("...sunscreen for college students, ₹10 lakh")
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Goal-First Intent Parser & Decision-Hinge Detector (Zero Forms)        │
│  Infers topic weights, format affinity, budget & inline editable tokens │
└───────┬───────────────────────────┬───────────────────────────┬─────────┘
        ▼                           ▼                           ▼
┌───────────────────┐     ┌───────────────────────┐     ┌─────────────────┐
│ 1. Trend Scout    │     │ 2. Influencer Intel   │     │ 3. Campaign     │
│                   │     │    (89-Feat Ensemble) │     │    Auditor      │
│ 16-week weighted  │     │ Stacked Residual GBDT │     │ 200-tree        │
│ log-ER velocity + │     │ (L1/L2 multi-depth) + │     │ IsolationForest │
│ historical Q1     │     │ Huber/Ridge + Caption │     │ anomaly scorer  │
│ seasonal lift     │     │ TruncatedSVD semantic │     │ (spike, C/L %,  │
│                   │     │ affinity + Conformal  │     │ ad retention) + │
│                   │     │ 80% [P10, P90] bands  │     │ Brand-Fit score │
└───────┬───────────┘     └───────────┬───────────┘     └────────┬────────┘
        └─────────────────────────────┼──────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Explicit Disagreement Resolver & Bounded Integer Knapsack DP           │
│  • Settles Trend/Upside vs Audit conflicts (veto high risk; 1-post cap  │
│    on medium watch; ≤38% single-creator concentration guardrail)        │
│  • Maximizes U(c) = [Ê − λ(Ê − P10)] × M_trend × A_trust × B_fit        │
│  • Fact-Locked Pushback & Counterfactual Diff Engine                    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Data Provenance, Causal Semantic Features & Privacy Compliance

- **Public Dataset:** Curated from `ishanayal16/influencer_data` on HuggingFace (**MIT License**), containing real public Instagram creator posts with 64-bit Instagram Snowflake Media IDs (`(id >> 23) + 1314220021721` ms) encoding exact UTC publication timestamps, caption text, psycholinguistic indicators, `#ad`/sponsored labels, crawl-time account metadata, and realized `like_count + comment_count`.
- **Benchmark Scale:** **41,016 real chronological posts** across **524 longitudinal creators** (`≥ 15` pre-cutoff posts and `≥ 3` post-cutoff test posts each; **39,444** supervised causal records with `≥ 3` prior posts).
- **Mandatory Privacy Rule (Page 9):** Every creator handle was irreversibly mapped via salted SHA-256 sorting to `Creator_A01` .. `Creator_F29`, and all `@mentions`, URLs, and raw username substrings were scrubbed prior to storage. Zero raw handles exist anywhere in the repository, UI, report, or video, and no creators were contacted.
- **89 Pre-Publish Causal & Semantic Features (Check #1 Disclosure):** `followers_snapshot` and `following_snapshot` (indices `0, 1`) were recorded at crawl time (~May 2019). All **87 remaining features** are strictly causal (`t' < t`), combining multi-horizon winsorized log-engagement EWMAs, empirical-Bayes residual topic/tutorial/sponsored log-lifts, burst-cannibalization cadence spacing, and **16-component word/char-wb TF-IDF + TruncatedSVD caption semantic embeddings** (fitted strictly on `< 1 Nov 2018` training posts) with creator-caption semantic cosine affinity. Our **87-Feature Zero-Snapshot Causal Ablation** achieves virtually identical accuracy (`Log-MAE = 0.3235` vs `0.3236`), proving zero look-ahead inflation.
- **Simulated Pricing Label:** Creator post fees in ₹ (`simulated_post_fee_inr` in `spend_it_right/features.py`) are simulated from pre-cutoff follower tiers and explicitly labeled `[Simulated]` everywhere. All engagement figures are 100% real ground-truth post interactions.

---

## Four Mandatory Validation Checks (Unseen Holdout Posts `≥ 2019-01-15`)

Planning cutoff treated as **"Today"**: `2019-01-15 00:00:00 UTC`  
(`Train < 2018-11-01`: **25,060** causal posts | `Calibration 2018-11-01..2019-01-14`: **6,600** posts | `Future Holdout Test ≥ 2019-01-15`: **7,784** posts)

### Checks 1 & 2: Temporal Holdout Accuracy vs. Baselines (`n = 7,784` future posts)

| Model / Baseline | Log-MAE ↓ | MdAPE (%) ↓ | MedAE (Eng.) ↓ | Log-R² ↑ | Spearman ρ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Influencer Intel (89-Feature Stacked Residual Ensemble)** | **0.3236** | **22.12%** | **176.4** | **0.9085** | **0.9530** |
| **Influencer Intel (87-Feature Zero-Snapshot Causal Ablation)** | **0.3235** | **22.15%** | **176.5** | **0.9086** | **0.9530** |
| Baseline 1: Creator's Recent 5-Post Rolling Avg | 0.3561 | 24.21% | 200.4 | 0.8900 | 0.9457 |
| Baseline 2: `Qwen2.5-0.5B-Instruct` Zero-Shot LLM (`temp=0`, `n=1,048` across all 524 creators) | 1.2492 | 158.37% | 1,096.0 | 0.0029 | 0.7827 |

- Reduces scale-invariant Log-MAE by **9.1%** versus the creator's recent 5-post average and by **74.1%** versus actual zero-shot `Qwen2.5-0.5B-Instruct` LLM inference (`artifacts/real_llm_baseline_predictions.json`, reproducible via `python run_real_llm_baseline.py`; without supervised calibration on platform distributions, zero-shot LLMs achieve `ρ = 0.7827` rank ordering yet severely over-anchor on raw follower counts).
- On sponsored & tutorial posts (`n = 1,334`), Influencer Intel cuts Log-MAE by **12.6%** (**0.3039** vs **0.3476**) and MdAPE to **20.88%** (vs **23.38%**).
- **Honest Failure Mode:** Pre-publish features cannot anticipate external meme/repost virality (`>4×` creator's usual average, `0.78%` of test posts), where predictions under-shoot right-tail breakouts (`MdAPE = 80.43%`).

### Check 3: 80% Prediction Interval Calibration (`[P10, P90]`)

- **Raw Uncalibrated Quantile GBDT (`[Q10, Q90]`):** `75.60%` empirical coverage.
- **Split-Conformal Calibrated (`[P10, P90]`, `τ = 0.0493`):** **`79.52%` empirical coverage** across 7,784 future holdout posts (nominal target: `80.0%`; `< P10` miss rate: `11.28%`, `> P90` surprise rate: `9.20%`).
- Tier breakdown: Micro (`<25k`): **`80.29%`** | Mid-Tier (`25k–100k`): **`79.49%`** | Macro (`>100k`): **`78.12%`**.

### Check 4: Portfolio Backtest on Realized Future Posts (`₹10,00,000` Budget)

Flagship brief: *"We are launching a sunscreen for college students and we have ₹10 lakh."*

| Strategy (Same ₹10,00,000 Budget & Simulated Fees) | Creators (Posts) | Total Realized Eng. | Audit-Verified Realized Eng. | Verified Eng. / ₹1,000 |
| :--- | :---: | :---: | :---: | :---: |
| **Spend It Right (3-Agent Co-Pilot)** | **9 (12 posts)** | **78,145** | **78,145 (100% clean)** | **78.14** |
| Historical Avg/₹ Knapsack (No Trend / No Auditor) | 13 (13 posts) | 98,165 | 62,037 (36,128 anomaly-flagged) | 62.04 |
| Most-Followed Creators (Niche-Matched) | 2 (2 posts) | 23,868 | 23,678 | 23.68 |
| Most-Followed Creators (Global) | 2 (2 posts) | 23,868 | 23,678 | 23.68 |

- **+227.4% (`3.27×`) higher total realized engagements** (and **+230.0% higher audit-verified engagements**) than picking the Most-Followed Creators, winning **5 out of 5** diverse ₹10L brand briefs (`+13.8%` to `+244.2%` lift).
- **Audit Integrity Proof:** Excluding high-anomaly accounts (`Creator_D54` `18.7×` giveaway spike, `Creator_A06` `0.14%` comment-to-like ratio, `Creator_C86` hashtag stuffing), Spend It Right delivers **+26.0% more audit-verified engagements (`78,145` vs `62,037`)** than the un-audited greedy knapsack.

---

## Quick Start (Reproduce Everything Locally in 2 Commands)

```bash
pip install -r requirements.txt

# 1. Train stacked ensemble, run all 4 validation checks & regenerate charts
python run_validation.py

# (Optional) Re-run actual zero-shot Qwen2.5-0.5B-Instruct GGUF inference from scratch
# Downloads GGUF weights to ~/.cache/qwen_gguf/ outside repo and updates artifacts/real_llm_baseline_predictions.json
python run_real_llm_baseline.py --n-posts 1048

# 2. Launch the Operate-Mode web co-pilot (<1s cold load from serialized bundle)
python app.py
```
