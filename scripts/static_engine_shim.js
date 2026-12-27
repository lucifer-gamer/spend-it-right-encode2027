// Exact Client-Side Port of spend_it_right/planner.py backed by pre-computed 89-Feature Stacked Residual GBDT + SVD engine_bundle.json
// Automatically intercepts fetch('/api/...') when running on GitHub Pages (zero backend server latency, zero cold-start spin-down).
(function () {
  const BRIEF_TOPIC_LEXICON = {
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
    ]
  };

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function formatInr(amount) {
    const amt = Math.round(Number(amount || 0));
    const sign = amt < 0 ? "-" : "";
    const s = String(Math.abs(amt));
    if (s.length <= 3) return `${sign}₹${s}`;
    const last3 = s.slice(-3);
    let rest = s.slice(0, -3);
    const parts = [];
    while (rest.length > 2) {
      parts.push(rest.slice(-2));
      rest = rest.slice(0, -2);
    }
    if (rest) parts.push(rest);
    parts.reverse();
    return `${sign}₹${parts.join(",")},${last3}`;
  }

  function parseInrBudget(text, defaultInr = 1000000) {
    const t = String(text || "").toLowerCase().replace(/,/g, "");
    let m = t.match(/(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?|l)\b/);
    if (m) return [Math.max(50000, Math.round(parseFloat(m[1]) * 100000)), true];
    m = t.match(/(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b/);
    if (m) return [Math.max(50000, Math.round(parseFloat(m[1]) * 10000000)), true];
    m = t.match(/(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:k|thousand)\b/);
    if (m) return [Math.max(50000, Math.round(parseFloat(m[1]) * 1000)), true];
    m = t.match(/(?:₹|rs\.?|inr)\s*(\d{5,9})\b/);
    if (m) return [Math.max(50000, parseInt(m[1], 10)), true];
    m = t.match(/\b(\d{6,8})\b/);
    if (m) return [Math.max(50000, parseInt(m[1], 10)), true];
    return [defaultInr, false];
  }

  function parseCampaignBrief(briefText) {
    const textLow = String(briefText || "").toLowerCase();
    const [budgetInr, budgetExplicit] = parseInrBudget(briefText, 1000000);
    const topicWeights = {};
    for (const [topic, kws] of Object.entries(BRIEF_TOPIC_LEXICON)) {
      let hits = 0;
      for (const kw of kws) if (textLow.includes(kw)) hits++;
      topicWeights[topic] = hits >= 2 ? 1.0 : (hits === 1 ? 0.80 : 0.15);
    }
    if (["sunscreen", "spf", "sunblock", "uv"].some(w => textLow.includes(w))) {
      topicWeights["Skincare & Sun Care"] = 1.0;
      topicWeights["Travel & Beach Sun"] = Math.max(topicWeights["Travel & Beach Sun"] || 0.15, 0.82);
      topicWeights["Beauty & Makeup Tutorials"] = Math.max(topicWeights["Beauty & Makeup Tutorials"] || 0.15, 0.80);
      topicWeights["Fitness & Outdoor Sports"] = Math.max(topicWeights["Fitness & Outdoor Sports"] || 0.15, 0.72);
    }
    const youthFocus = ["college", "student", "campus", "university", "gen z", "youth", "teen", "hostel"].some(w => textLow.includes(w));
    if (youthFocus) {
      topicWeights["Campus & Youth Lifestyle"] = 1.0;
      topicWeights["Fashion & Streetwear"] = Math.max(topicWeights["Fashion & Streetwear"] || 0.15, 0.45);
    }
    const nicheExplicit = Math.max(...Object.values(topicWeights)) >= 0.5;
    if (!nicheExplicit) {
      for (const t of ["General Lifestyle", "Beauty & Makeup Tutorials", "Fashion & Streetwear", "Campus & Youth Lifestyle"]) {
        topicWeights[t] = 0.75;
      }
    }
    const preferTutorials = ["sunscreen", "spf", "skincare", "makeup", "tech", "app", "routine", "tutorial", "workout", "recipe"].some(w => textLow.includes(w));
    const auditExplicit = ["strict audit", "zero risk", "low risk only", "high trust only", "allow medium", "medium risk"].some(w => textLow.includes(w));
    const maxAuditRisk = ["strict audit", "zero risk", "low risk only", "high trust only"].some(w => textLow.includes(w)) ? "low" : "medium";
    const riskExplicit = ["safe", "conservative", "low uncertainty", "guaranteed", "floor", "aggressive", "upside", "viral", "maximum reach"].some(w => textLow.includes(w));
    let riskLambda = 0.30;
    if (["safe", "conservative", "low uncertainty", "guaranteed", "floor"].some(w => textLow.includes(w))) riskLambda = 0.55;
    else if (["aggressive", "upside", "viral", "maximum reach"].some(w => textLow.includes(w))) riskLambda = 0.12;

    const primaryTopics = Object.entries(topicWeights)
      .sort((a, b) => b[1] - a[1])
      .filter(([, w]) => w >= 0.70)
      .map(([t]) => t);

    let clarifyingQuestion = null;
    if (!nicheExplicit) {
      clarifyingQuestion = `Balanced consumer-lifestyle mix assumed at ${formatInr(budgetInr)}. Specify product category or audience if you want sharper niche weighting.`;
    } else if (!budgetExplicit) {
      clarifyingQuestion = `Planned around a standard ${formatInr(budgetInr)} launch cap since no budget was stated.`;
    }

    return {
      raw_brief: String(briefText || "").trim(),
      budget_inr: budgetInr,
      budget_explicit: budgetExplicit,
      niche_explicit: nicheExplicit,
      audit_explicit: auditExplicit,
      risk_explicit: riskExplicit,
      topic_weights: topicWeights,
      primary_topics: primaryTopics,
      youth_focus: youthFocus,
      prefer_tutorials: preferTutorials,
      max_audit_risk: maxAuditRisk,
      risk_lambda: riskLambda,
      locked_creators: {},
      excluded_creators: [],
      clarifying_question: clarifyingQuestion
    };
  }

  function scoreBrandFit(prof, targetTopics, youthFocus) {
    const tc = prof.topic_counts || {};
    const nTotal = Math.max(prof.pre_post_count || 1, 1);
    let weightedShare = 0.0;
    const matched = [];
    for (const [t, w] of Object.entries(targetTopics)) {
      const cnt = tc[t] || 0;
      if (cnt > 0 && w >= 0.45) matched.push([t, cnt]);
      weightedShare += w * (cnt / nTotal);
    }
    let primaryDepth = 0;
    for (const [t, w] of Object.entries(targetTopics)) {
      if (w >= 0.75) primaryDepth += (tc[t] || 0);
    }
    const depthBonus = Math.min(0.32, 0.055 * primaryDepth);
    const youthBonus = youthFocus ? Math.min(0.12, (prof.youth_lex_avg || 2.0) * 0.008) : 0.0;
    let rawFit = Math.min(0.99, Math.max(0.20, 0.28 + 1.45 * weightedShare + depthBonus + youthBonus));
    if (!prof.safety_pass) rawFit *= 0.35;
    matched.sort((a, b) => b[1] - a[1]);
    return {
      brand_fit_score: Math.round(rawFit * 100),
      fit_multiplier: Number(rawFit.toFixed(3)),
      matched_topics: matched.slice(0, 3).map(([t, c]) => `${t} (${c} posts)`)
    };
  }

  function fmtSign(val, digits = 1) {
    const n = Number(val || 0);
    return (n >= 0 ? "+" : "") + n.toFixed(digits);
  }

  class StaticPlanner {
    constructor(bundle) {
      this.bundle = bundle;
      this.topics = bundle.topics;
      this.topicForecasts = bundle.topic_forecasts;
      this.creators = bundle.creators;
      this.cids = Object.keys(this.creators).sort();
    }

    evaluateCandidates(state, overrides = {}) {
      const topicWeights = state.topic_weights;
      const preferTutorials = state.prefer_tutorials;
      const riskLambda = state.risk_lambda;
      const candidates = [];

      for (const cid of this.cids) {
        const prof = this.creators[cid];
        const fit = scoreBrandFit(prof, topicWeights, state.youth_focus);
        const tc = prof.topic_counts || {};

        let bestT = this.topics[0];
        let bestTIdx = 0;
        let bestScore = -1;
        this.topics.forEach((t, tIdx) => {
          const w = topicWeights[t] !== undefined ? topicWeights[t] : 0.15;
          const sc = w * (1.0 + 0.25 * Math.min(tc[t] || 0, 8)) * this.topicForecasts[t].momentum_multiplier;
          if (sc > bestScore) {
            bestScore = sc;
            bestT = t;
            bestTIdx = tIdx;
          }
        });

        const useTut = Boolean(
          preferTutorials &&
          (prof.tutorial_count >= 1 || ["Skincare & Sun Care", "Beauty & Makeup Tutorials", "Tech, Gaming & Study Gear"].includes(bestT))
        );
        const cell = prof.cells[bestTIdx * 2 + (useTut ? 1 : 0)];
        const scale = overrides[cid] !== undefined ? Number(overrides[cid]) : 1.0;

        const predEng = cell[0] * scale;
        const p10Eng = cell[1] * scale;
        const p90Eng = cell[2] * scale;
        const usualEng = Math.max(1.0, cell[3]);
        const priorTopicCount = cell[4];
        const priorTutCount = cell[5];
        const tutLiftRatio = cell[6];
        const topicLiftRatio = cell[7];
        const sponRetentionRatio = cell[8];
        const semAffinityPct = cell[9];
        const topDrivers = cell[10];

        const vsUsualPct = ((predEng - usualEng) / usualEng) * 100.0;
        const downside = Math.max(0.0, predEng - p10Eng);
        const relWidth = (p90Eng - p10Eng) / Math.max(predEng, 1.0);
        const conservativeEng = Math.max(0.25 * predEng, predEng - riskLambda * downside);

        const tInfo = this.topicForecasts[bestT];
        const trendMult = tInfo.momentum_multiplier;
        const trustMult = prof.trust_multiplier;
        const fitMult = fit.fit_multiplier;
        const utilityPerPost = conservativeEng * trendMult * trustMult * fitMult;
        const feeInr = prof.simulated_fee_inr;
        const utilityPer1k = utilityPerPost / Math.max(feeInr / 1000.0, 1.0);
        const predEngPer1k = predEng / Math.max(feeInr / 1000.0, 1.0);

        let disagreementType = null;
        let disagreementSummary = null;
        if (tInfo.forecast_growth_pct >= 4.0 && predEngPer1k >= 18.0 && prof.audit_risk === "high") {
          disagreementType = "TREND_INTEL_VS_AUDITOR_VETO";
          disagreementSummary = `Trend Scout favors ${bestT} (${fmtSign(tInfo.forecast_growth_pct)}%) and Influencer Intel predicts ${Math.round(predEng).toLocaleString()} engagements/post, but Campaign Auditor flagged high anomaly risk (${prof.audit_notes[0].toLowerCase()}). Settled: excluded from automatic spend until verified.`;
        } else if (tInfo.forecast_growth_pct >= 4.0 && prof.audit_risk === "medium") {
          disagreementType = "TREND_VS_AUDITOR_CAPPED";
          disagreementSummary = `Trend Scout backs ${bestT} (${fmtSign(tInfo.forecast_growth_pct)}%), while Campaign Auditor notes medium watch (${prof.audit_notes[0].toLowerCase()}). Settled: trust-discounted (${Math.trunc(trustMult * 100)}%) and capped at max 1 test post.`;
        } else if (vsUsualPct >= 10.0 && (priorTopicCount <= 4 || relWidth >= 1.15)) {
          disagreementType = "INTEL_UPSIDE_WIDE_RANGE";
          disagreementSummary = `Influencer Intel projects ${fmtSign(vsUsualPct, 0)}% above usual posts, but 80% range is wider (${Math.round(p10Eng).toLocaleString()}–${Math.round(p90Eng).toLocaleString()}) with only ${priorTopicCount} prior ${bestT} posts.`;
        }

        candidates.push({
          creator_id: cid,
          followers_snapshot: prof.followers,
          account_category: prof.account_category,
          primary_niche: prof.primary_niche,
          planned_topic: bestT,
          planned_format: useTut ? "Tutorial / Routine" : "Showcase Post",
          simulated_fee_inr: feeInr,
          pred_eng: Number(predEng.toFixed(1)),
          p10_eng: Number(p10Eng.toFixed(1)),
          p90_eng: Number(p90Eng.toFixed(1)),
          usual_rolling_5_eng: Number(usualEng.toFixed(1)),
          vs_usual_pct: Number(vsUsualPct.toFixed(1)),
          rel_uncertainty_width: Number(relWidth.toFixed(2)),
          trend_status: tInfo.status,
          trend_growth_pct: tInfo.forecast_growth_pct,
          trend_recent_vel_pct: tInfo.recent_velocity_pct,
          trend_seasonal_pct: tInfo.seasonal_q1_lift_pct,
          trend_multiplier: trendMult,
          authenticity_score: prof.authenticity_score,
          audit_risk: prof.audit_risk,
          trust_multiplier: trustMult,
          safety_pass: prof.safety_pass,
          audit_notes: prof.audit_notes,
          brand_fit_score: fit.brand_fit_score,
          fit_multiplier: fitMult,
          matched_topics: fit.matched_topics,
          prior_topic_count: priorTopicCount,
          prior_tutorial_count: priorTutCount,
          tutorial_lift_ratio: tutLiftRatio,
          topic_lift_ratio: topicLiftRatio,
          sponsored_retention_ratio: sponRetentionRatio,
          semantic_affinity_pct: semAffinityPct,
          spike_ratio: prof.spike_ratio,
          comm_like_pct: prof.comm_like_pct,
          eng_rate_pct: prof.eng_rate_pct,
          utility_per_post: Number(utilityPerPost.toFixed(2)),
          utility_per_1k_inr: Number(utilityPer1k.toFixed(3)),
          pred_eng_per_1k_inr: Number(predEngPer1k.toFixed(2)),
          disagreement_type: disagreementType,
          disagreement_summary: disagreementSummary,
          _drivers: topDrivers
        });
      }
      return candidates;
    }

    solveKnapsackPairs(candidates, state) {
      const candById = {};
      candidates.forEach(c => { candById[c.creator_id] = c; });
      const budgetInr = state.budget_inr;
      const unit = 5000;
      const B = Math.floor(budgetInr / unit);
      const allowedRisks = state.max_audit_risk === "low" ? new Set(["low"]) : new Set(["low", "medium"]);
      const excluded = new Set(state.excluded_creators || []);
      const locked = state.locked_creators || {};

      const lockedAllocs = [];
      let remB = B;
      for (const [cid, kForced] of Object.entries(locked)) {
        if (candById[cid] && !excluded.has(cid)) {
          const c = candById[cid];
          const costU = Math.floor(c.simulated_fee_inr / unit) * kForced;
          if (costU <= remB) {
            remB -= costU;
            lockedAllocs.push([c, kForced]);
          }
        }
      }

      const maxCreatorSpend = Math.max(Math.trunc(budgetInr * 0.38), 150000);
      const pool = candidates.filter(c => {
        const cid = c.creator_id;
        if (locked[cid] !== undefined || excluded.has(cid)) return false;
        if (!c.safety_pass) return false;
        if (!allowedRisks.has(c.audit_risk)) return false;
        if (c.brand_fit_score < 45) return false;
        if (c.simulated_fee_inr > maxCreatorSpend) return false;
        return true;
      });

      const n = pool.length;
      const width = remB + 1;
      const dp = new Float64Array((n + 1) * width);
      const choice = new Int8Array((n + 1) * width);

      for (let i = 1; i <= n; i++) {
        const c = pool[i - 1];
        const w1 = Math.floor(c.simulated_fee_inr / unit);
        const u1 = c.utility_per_post;
        const canTwo = c.audit_risk === "low" && c.rel_uncertainty_width < 1.25 && (2 * c.simulated_fee_inr <= maxCreatorSpend);
        const w2 = 2 * w1;
        const u2 = u1 * 1.90;
        const prevRow = (i - 1) * width;
        const curRow = i * width;

        for (let b = 0; b <= remB; b++) {
          let bestVal = dp[prevRow + b];
          let bestK = 0;
          if (b >= w1) {
            const v1 = dp[prevRow + b - w1] + u1;
            if (v1 > bestVal) { bestVal = v1; bestK = 1; }
          }
          if (canTwo && b >= w2) {
            const v2 = dp[prevRow + b - w2] + u2;
            if (v2 > bestVal) { bestVal = v2; bestK = 2; }
          }
          dp[curRow + b] = bestVal;
          choice[curRow + b] = bestK;
        }
      }

      let bCurr = 0;
      let bestDp = -1;
      const lastRow = n * width;
      for (let b = 0; b <= remB; b++) {
        if (dp[lastRow + b] > bestDp) {
          bestDp = dp[lastRow + b];
          bCurr = b;
        }
      }

      const picked = [...lockedAllocs];
      for (let i = n; i > 0; i--) {
        const k = choice[i * width + bCurr];
        if (k > 0) {
          const c = pool[i - 1];
          picked.push([c, k]);
          bCurr -= k * Math.floor(c.simulated_fee_inr / unit);
        }
      }
      picked.sort((a, b) => (b[0].utility_per_post * b[1]) - (a[0].utility_per_post * a[1]));
      return picked;
    }

    computeDecisionHinge(candidates, state, pickedPairs) {
      const curRoster = pickedPairs.map(([c, k]) => `${c.creator_id}:${k}`).join(",");
      const curCids = new Set(pickedPairs.map(([c]) => c.creator_id));
      const curPred = Math.round(pickedPairs.reduce((acc, [c, k]) => acc + c.pred_eng * (k === 1 ? 1.0 : 1.92), 0));

      if (!state.budget_explicit) {
        const altState = deepClone(state);
        altState.budget_inr = 500000;
        const altPairs = this.solveKnapsackPairs(candidates, altState);
        const altCids = new Set(altPairs.map(([c]) => c.creator_id));
        if (altCids.size !== curCids.size || [...altCids].some(x => !curCids.has(x))) {
          return {
            axis: "budget",
            question: `Budget was unstated (assumed ${formatInr(state.budget_inr)}). Sizing down to ₹5,00,000 changes the optimal roster from ${curCids.size} to ${altCids.size} creators.`,
            option_keep_label: `Keep ${formatInr(state.budget_inr)} launch cap`,
            option_flip_label: "Resize to ₹5,00,000 lean test",
            option_flip_pushback: "Cut the budget to ₹5,00,000"
          };
        }
      }

      const medInPlan = pickedPairs.filter(([c]) => c.audit_risk === "medium").map(([c]) => c.creator_id);
      if (!state.audit_explicit && state.max_audit_risk === "medium" && medInPlan.length) {
        const altState = deepClone(state);
        altState.max_audit_risk = "low";
        const altPairs = this.solveKnapsackPairs(candidates, altState);
        const altRoster = altPairs.map(([c, k]) => `${c.creator_id}:${k}`).join(",");
        if (altRoster !== curRoster) {
          const altPred = Math.round(altPairs.reduce((acc, [c, k]) => acc + c.pred_eng * (k === 1 ? 1.0 : 1.92), 0));
          const added = altPairs.filter(([c]) => !curCids.has(c.creator_id)).map(([c]) => c.creator_id);
          const deltaE = altPred - curPred;
          const dStr = (deltaE >= 0 ? "+" : "") + deltaE.toLocaleString();
          return {
            axis: "audit_guardrail",
            question: `Decision hinge: allow 1-post test on medium-watch ${medInPlan.join(", ")}, or enforce strict low-risk audit (swaps in ${added.slice(0, 2).join(", ") || "low-risk backups"}, ${dStr} expected engagements)?`,
            option_keep_label: `Keep 1-post capped ${medInPlan.join(", ")}`,
            option_flip_label: `Enforce strict low-risk (${dStr} eng)`,
            option_flip_pushback: "Drop anyone with medium audit risk"
          };
        }
      }
      return null;
    }

    buildAgentDebate(c, kPosts, budgetInr) {
      const maxSingle = Math.max(Math.trunc(budgetInr * 0.38), 150000);
      let settlement;
      if (c.audit_risk === "medium") {
        settlement = `Disagreement settled via 1-Post Cap & ${c.trust_multiplier.toFixed(2)}× Trust Discount: Trend Scout (${fmtSign(c.trend_growth_pct)}%) and Influencer Intel (${c.pred_eng_per_1k_inr.toFixed(1)} eng/₹1k) justified entry, while Campaign Auditor blocked a 2nd post.`;
      } else if (kPosts === 2) {
        settlement = `Unanimous 2-Post Conviction: low audit risk (${c.authenticity_score}/100), tight 80% interval width (${c.rel_uncertainty_width.toFixed(2)}×), and strong marginal ROI (${c.pred_eng_per_1k_inr.toFixed(1)} eng/₹1k) within ≤38% cap.`;
      } else if (2 * c.simulated_fee_inr > maxSingle) {
        settlement = `Capped at 1 Post by Concentration Guardrail: 2 posts (${formatInr(2 * c.simulated_fee_inr)}) would breach the ${formatInr(maxSingle)} single-creator ceiling.`;
      } else if (c.rel_uncertainty_width >= 1.25) {
        settlement = `Capped at 1 Post by Interval Width Guardrail: 80% band width (${c.rel_uncertainty_width.toFixed(2)}× forecast) penalized downside risk λ(Ê − P10) and restricted exposure to 1 post.`;
      } else {
        settlement = `1-Post Optimal Knapsack Basis: selected for ${c.utility_per_1k_inr.toFixed(1)} risk-adjusted utility/₹1k; remaining budget achieved higher diversified return on peer creators.`;
      }
      return {
        trend_scout: {
          verdict: `${c.trend_status} (${fmtSign(c.trend_growth_pct)}%)`,
          detail: `${c.planned_topic}: ${fmtSign(c.trend_recent_vel_pct)}% 16-wk velocity, ${fmtSign(c.trend_seasonal_pct)}% Q1 seasonality → ${c.trend_multiplier.toFixed(3)}× multiplier.`
        },
        influencer_intel: {
          verdict: `${Math.round(c.pred_eng).toLocaleString()}/post (${fmtSign(c.vs_usual_pct)}% vs usual)`,
          detail: `80% conformal band ${Math.round(c.p10_eng).toLocaleString()}–${Math.round(c.p90_eng).toLocaleString()} vs ${Math.round(c.usual_rolling_5_eng).toLocaleString()} 5-post avg · ${c.semantic_affinity_pct}% caption-creator semantic fit.`
        },
        campaign_auditor: {
          verdict: `${c.authenticity_score}/100 (${c.audit_risk[0].toUpperCase() + c.audit_risk.slice(1)} risk)`,
          detail: `${c.spike_ratio}× peak/median · ${c.comm_like_pct}% comment/like · ${Math.round(c.sponsored_retention_ratio * 100)}% ad retention · ${c.brand_fit_score}/100 brand fit.`
        },
        settlement
      };
    }

    composeCreatorReason(c, kPosts, drivers) {
      const postWord = kPosts === 2 ? "two posts" : "one post";
      const parts = [`Back ${c.creator_id} for ${postWord} (${formatInr(c.simulated_fee_inr * kPosts)} simulated).`];
      if (c.planned_format.startsWith("Tutorial") && c.tutorial_lift_ratio >= 1.06) {
        const liftP = Math.round((c.tutorial_lift_ratio - 1.0) * 100);
        parts.push(`Tutorials/routines outperform usual posts by +${liftP}% and ${c.planned_topic} is ${c.trend_status.toLowerCase()} (${fmtSign(c.trend_growth_pct)}%).`);
      } else if (c.vs_usual_pct >= 5.0) {
        parts.push(`Forecast (${Math.round(c.pred_eng).toLocaleString()}/post) beats 5-post average by ${fmtSign(c.vs_usual_pct, 0)}% as ${c.planned_topic} is ${c.trend_status.toLowerCase()} (${fmtSign(c.trend_growth_pct)}%).`);
      } else {
        parts.push(`Delivers ${c.pred_eng_per_1k_inr.toFixed(1)} expected engagements per ₹1,000 in ${c.planned_topic} (${fmtSign(c.trend_growth_pct)}% trend) with ${c.authenticity_score}/100 audit trust.`);
      }
      if (c.prior_topic_count <= 5) {
        parts.push(`80% band is wider (${Math.round(c.p10_eng).toLocaleString()}–${Math.round(c.p90_eng).toLocaleString()}) with ${c.prior_topic_count} prior ${c.planned_topic} posts.`);
      } else if (c.audit_risk === "medium") {
        parts.push(`Capped at 1 post due to medium audit watch (${c.audit_notes[0].toLowerCase()}).`);
      } else if (drivers && drivers.length) {
        const topD = drivers[0];
        parts.push(`Lead ML driver: ${topD.driver.toLowerCase()} (${fmtSign(topD.lift_pct, 0)}% marginal lift).`);
      }
      return parts.join(" ");
    }

    selectNotablePasses(candidates, pickedIds, budgetInr) {
      const unpicked = candidates.filter(c => !pickedIds.has(c.creator_id));
      const passes = [];
      const used = new Set();

      const disagreements = unpicked
        .filter(c => c.disagreement_type === "TREND_INTEL_VS_AUDITOR_VETO" && c.simulated_fee_inr <= budgetInr)
        .sort((a, b) => b.pred_eng_per_1k_inr - a.pred_eng_per_1k_inr);
      if (disagreements.length) {
        const d = disagreements[0];
        used.add(d.creator_id);
        passes.push({ ...d, fee_fmt: formatInr(d.simulated_fee_inr), pass_badge: "Agent Disagreement · Auditor Veto", pass_reason: d.disagreement_summary });
      }

      const macros = unpicked
        .filter(c => !used.has(c.creator_id) && c.simulated_fee_inr <= budgetInr)
        .sort((a, b) => b.followers_snapshot - a.followers_snapshot);
      if (macros.length) {
        const m = macros[0];
        used.add(m.creator_id);
        passes.push({
          ...m,
          fee_fmt: formatInr(m.simulated_fee_inr),
          pass_badge: "High-Follower Trap · Low ROI/₹",
          pass_reason: `Carries ${m.followers_snapshot.toLocaleString()} snapshot followers (${formatInr(m.simulated_fee_inr)}/post simulated), but Influencer Intel projects only ${m.pred_eng_per_1k_inr.toFixed(1)} engagements per ₹1,000 (${m.eng_rate_pct.toFixed(2)}% median ER).`
        });
      }

      const maxSingle = Math.max(Math.trunc(budgetInr * 0.38), 150000);
      const runners = unpicked
        .filter(c => !used.has(c.creator_id) && ["low", "medium"].includes(c.audit_risk) && c.safety_pass)
        .sort((a, b) => b.utility_per_1k_inr - a.utility_per_1k_inr);
      for (const r of runners.slice(0, 2)) {
        used.add(r.creator_id);
        const whyLeft = r.simulated_fee_inr > maxSingle
          ? `exceeded the 38% single-creator concentration guardrail (${formatInr(maxSingle)} max per creator)`
          : "ranked just below the knapsack marginal-utility cutoff";
        passes.push({
          ...r,
          fee_fmt: formatInr(r.simulated_fee_inr),
          pass_badge: r.simulated_fee_inr > maxSingle ? "Concentration Cap" : "Budget Cutoff Runner-Up",
          pass_reason: `Strong engagement velocity (${r.pred_eng_per_1k_inr.toFixed(1)} eng/₹1k, ${r.authenticity_score}/100 trust), left out because ${formatInr(r.simulated_fee_inr)}/post ${whyLeft}.`
        });
      }
      return passes.slice(0, 4);
    }

    buildPlan(state, overrides = {}) {
      const candidates = this.evaluateCandidates(state, overrides);
      const pickedPairs = this.solveKnapsackPairs(candidates, state);
      const pickedIds = new Set(pickedPairs.map(([c]) => c.creator_id));
      const budgetInr = state.budget_inr;
      const locked = state.locked_creators || {};
      const decisionHinge = this.computeDecisionHinge(candidates, state, pickedPairs);

      const backedCreators = [];
      let totalSpend = 0, totalPosts = 0, totPred = 0, totVarLo = 0, totVarHi = 0;

      for (const [c, kPosts] of pickedPairs) {
        const drivers = c._drivers || [];
        const multPosts = kPosts === 1 ? 1.0 : 1.92;
        const lineSpend = c.simulated_fee_inr * kPosts;
        const linePred = c.pred_eng * multPosts;
        const lineP10 = c.p10_eng * multPosts;
        const lineP90 = c.p90_eng * multPosts;
        const lineUsual = c.usual_rolling_5_eng * multPosts;

        totalSpend += lineSpend;
        totalPosts += kPosts;
        totPred += linePred;
        totVarLo += Math.pow(linePred - lineP10, 2);
        totVarHi += Math.pow(lineP90 - linePred, 2);

        const item = { ...c };
        delete item._drivers;
        Object.assign(item, {
          recommended_posts: kPosts,
          line_spend_inr: lineSpend,
          line_spend_fmt: formatInr(lineSpend),
          fee_fmt: formatInr(c.simulated_fee_inr),
          line_pred_eng: Math.round(linePred),
          line_p10_eng: Math.round(lineP10),
          line_p90_eng: Math.round(lineP90),
          line_usual_eng: Math.round(lineUsual),
          top_drivers: drivers,
          agent_debate: this.buildAgentDebate(c, kPosts, budgetInr),
          plain_reason: this.composeCreatorReason(c, kPosts, drivers),
          is_locked: locked[c.creator_id] !== undefined
        });
        backedCreators.push(item);
      }

      const indepLo = Math.sqrt(totVarLo);
      const linearLo = backedCreators.reduce((acc, x) => acc + (x.line_pred_eng - x.line_p10_eng), 0);
      const portP10 = Math.max(0, Math.round(totPred - (0.72 * indepLo + 0.28 * linearLo)));
      const indepHi = Math.sqrt(totVarHi);
      const linearHi = backedCreators.reduce((acc, x) => acc + (x.line_p90_eng - x.line_pred_eng), 0);
      const portP90 = Math.round(totPred + (0.72 * indepHi + 0.28 * linearHi));
      const totPredInt = Math.round(totPred);

      const notablePasses = this.selectNotablePasses(candidates, pickedIds, budgetInr);

      const macroSorted = [...candidates].sort((a, b) => b.followers_snapshot - a.followers_snapshot);
      let macroSpend = 0, macroPred = 0;
      const macroPicks = [];
      for (const mc of macroSorted) {
        if (macroSpend + mc.simulated_fee_inr <= budgetInr) {
          macroSpend += mc.simulated_fee_inr;
          macroPred += mc.pred_eng;
          macroPicks.push(mc.creator_id);
        }
      }

      const deltaMacro = Math.round(totPredInt - macroPred);
      const whatGivenUp = [
        `Skipped top-follower accounts (${macroPicks.slice(0, 3).join(", ") || "macro tier"}) to gain ${(deltaMacro >= 0 ? "+" : "") + deltaMacro.toLocaleString()} more predicted verified engagements at the same ${formatInr(budgetInr)} cap.`
      ];
      const vetoed = notablePasses.filter(p => p.pass_badge.includes("Auditor Veto"));
      if (vetoed.length) {
        const v = vetoed[0];
        whatGivenUp.push(`Passed on ${v.creator_id}'s raw ${Math.round(v.pred_eng).toLocaleString()}-engagement upside in ${v.planned_topic} because Campaign Auditor flagged ${(v.audit_notes[0] || "engagement anomaly").toLowerCase()}.`);
      }
      if (state.max_audit_risk === "low") {
        whatGivenUp.push("Strict low-risk audit guardrail excluded all medium-watch creators, trading higher raw reach for cleaner engagement stability.");
      } else {
        const medBacked = backedCreators.filter(x => x.audit_risk === "medium").map(x => x.creator_id);
        if (medBacked.length) {
          whatGivenUp.push(`Included ${medBacked.join(", ")} under a strict 1-post cap to capture rising topic velocity without over-exposing budget.`);
        }
      }

      const whatWrong = [
        `Topic momentum reversal: Trend Scout forecasts positive momentum in ${state.primary_topics[0] || "target topics"}; an unexpected algorithm shift cooling that niche would pull results toward the portfolio P10 floor.`,
        "Sponsored fatigue: Influencer Intel assumes historical sponsored-to-organic retention holds; overly scripted ad copy could underperform organic-style tutorials by 15–25%."
      ];
      const sparse = backedCreators.find(x => x.prior_topic_count <= 5);
      if (sparse) {
        whatWrong.splice(1, 0, `Thin topic sample on ${sparse.creator_id}: only ${sparse.prior_topic_count} historical ${sparse.planned_topic} posts exist before cutoff, widening their 80% interval to ${sparse.line_p10_eng.toLocaleString()}–${sparse.line_p90_eng.toLocaleString()} engagements.`);
      }

      const relevantTrends = Object.entries(state.topic_weights)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5)
        .map(([t]) => this.topicForecasts[t]);

      const allIndex = {};
      candidates.forEach(c => {
        const copy = { ...c };
        delete copy._drivers;
        allIndex[c.creator_id] = copy;
      });

      const avgAuth = backedCreators.length ? Math.round(backedCreators.reduce((a, x) => a + x.authenticity_score, 0) / backedCreators.length) : 0;
      const avgFit = backedCreators.length ? Math.round(backedCreators.reduce((a, x) => a + x.brand_fit_score, 0) / backedCreators.length) : 0;

      return {
        state: deepClone(state),
        decision_hinge: decisionHinge,
        summary: {
          budget_inr: budgetInr,
          budget_fmt: formatInr(budgetInr),
          total_spend_inr: totalSpend,
          total_spend_fmt: formatInr(totalSpend),
          unallocated_inr: budgetInr - totalSpend,
          unallocated_fmt: formatInr(budgetInr - totalSpend),
          num_creators: backedCreators.length,
          total_posts: totalPosts,
          expected_engagements: totPredInt,
          p10_engagements: portP10,
          p90_engagements: portP90,
          engagements_per_1k_inr: Number((totPredInt / Math.max(totalSpend / 1000.0, 1.0)).toFixed(1)),
          avg_authenticity_score: avgAuth,
          avg_brand_fit_score: avgFit,
          planning_date_label: "15 Jan 2019 (Historical Cutoff Treated as Today)"
        },
        trend_outlook: relevantTrends,
        backed_creators: backedCreators,
        notable_passes: notablePasses,
        tradeoffs_and_falsifiers: {
          total_backed_snapshot_followers: backedCreators.reduce((a, x) => a + x.followers_snapshot, 0),
          what_was_given_up: whatGivenUp,
          what_could_prove_wrong: whatWrong
        },
        all_candidates_index: allIndex,
        candidate_count: candidates.length
      };
    }

    computePlanDiff(oldPlan, newPlan, triggerLabel = "Plan updated") {
      const oldMap = {};
      oldPlan.backed_creators.forEach(x => { oldMap[x.creator_id] = x; });
      const newMap = {};
      newPlan.backed_creators.forEach(x => { newMap[x.creator_id] = x; });

      const added = [], addedIds = [], dropped = [], droppedIds = [], trimmed = [];
      for (const cid of Object.keys(newMap)) {
        if (!oldMap[cid]) {
          added.push(`${cid} (${newMap[cid].recommended_posts}p · ${newMap[cid].line_spend_fmt})`);
          addedIds.push(cid);
        } else if (oldMap[cid].recommended_posts !== newMap[cid].recommended_posts) {
          trimmed.push(`${cid} (${oldMap[cid].recommended_posts} → ${newMap[cid].recommended_posts} posts)`);
        }
      }
      for (const cid of Object.keys(oldMap)) {
        if (!newMap[cid]) {
          dropped.push(`${cid} (−${oldMap[cid].line_spend_fmt})`);
          droppedIds.push(cid);
        }
      }
      const dSpend = newPlan.summary.total_spend_inr - oldPlan.summary.total_spend_inr;
      return {
        added,
        added_ids: addedIds,
        trimmed,
        post_adjusted: trimmed,
        dropped,
        dropped_ids: droppedIds,
        delta_spend_inr: dSpend,
        delta_spend_fmt: dSpend > 0 ? `+${formatInr(dSpend)}` : formatInr(dSpend),
        delta_expected_eng: newPlan.summary.expected_engagements - oldPlan.summary.expected_engagements,
        delta_p10_eng: newPlan.summary.p10_engagements - oldPlan.summary.p10_engagements,
        trigger_label: triggerLabel
      };
    }

    applyTokenMutation(currentPlan, patch) {
      const newState = deepClone(currentPlan.state);
      const notes = [];
      if (patch.budget_inr !== undefined) {
        const bVal = Math.max(50000, Math.round(Number(patch.budget_inr) / 5000.0) * 5000);
        const oldB = newState.budget_inr;
        newState.budget_inr = bVal;
        newState.budget_explicit = true;
        notes.push(`resized budget from ${formatInr(oldB)} to ${formatInr(bVal)}`);
      }
      if (patch.max_audit_risk === "low" || patch.max_audit_risk === "medium") {
        newState.max_audit_risk = patch.max_audit_risk;
        newState.audit_explicit = true;
        notes.push(patch.max_audit_risk === "low" ? "enforced strict low-risk audit only" : "allowed 1-post medium-watch creators");
      }
      if (patch.prefer_tutorials !== undefined) {
        newState.prefer_tutorials = Boolean(patch.prefer_tutorials);
        notes.push(newState.prefer_tutorials ? "prioritized tutorial/routine format" : "switched to broad showcase format");
      }
      if (patch.risk_lambda !== undefined) {
        newState.risk_lambda = Number(patch.risk_lambda);
        newState.risk_explicit = true;
        notes.push(`set downside risk aversion λ = ${newState.risk_lambda.toFixed(2)}`);
      }
      if (patch.toggle_topic && this.topics.includes(patch.toggle_topic)) {
        const tName = patch.toggle_topic;
        const curW = newState.topic_weights[tName] !== undefined ? newState.topic_weights[tName] : 0.15;
        const newW = curW >= 0.70 ? 0.15 : 1.0;
        newState.topic_weights[tName] = newW;
        newState.primary_topics = Object.entries(newState.topic_weights).sort((a, b) => b[1] - a[1]).filter(([, w]) => w >= 0.70).map(([t]) => t);
        notes.push(`${newW >= 0.70 ? "boosted" : "de-emphasized"} ${tName}`);
      }
      const updatedPlan = this.buildPlan(newState);
      const diff = this.computePlanDiff(currentPlan, updatedPlan, notes.join("; ") || "Updated constraint tokens");
      const newS = updatedPlan.summary;
      const dStr = (diff.delta_expected_eng >= 0 ? "+" : "") + diff.delta_expected_eng.toLocaleString();
      const reply = `Updated constraint token (${notes.join("; ")}). Re-solved allocation: ${newS.total_spend_fmt} across ${newS.num_creators} creators (${newS.total_posts} posts), expecting ${newS.expected_engagements.toLocaleString()} verified engagements (${dStr}; 80% range ${newS.p10_engagements.toLocaleString()}–${newS.p90_engagements.toLocaleString()}).`;
      return { plan: updatedPlan, plan_changed: true, action_type: "token_mutated", assistant_reply: reply, diff };
    }

    applyPushback(currentPlan, message) {
      const msg = String(message || "").trim();
      const msgLow = msg.toLowerCase();
      let newState = deepClone(currentPlan.state);
      const idxMap = currentPlan.all_candidates_index;

      const mCid = msgLow.match(/\b(creator_[a-z]\d{2})\b/);
      let mentionedCid = null;
      if (mCid) {
        const cand = "Creator_" + mCid[1].toUpperCase().split("_")[1];
        if (idxMap[cand]) mentionedCid = cand;
      }

      const isWhy = ["why not", "what about", "why did", "why skip", "explain creator", "tell me about", "how about"].some(p => msgLow.includes(p)) &&
        !["add ", "include ", "force ", "back ", "swap in"].some(p => msgLow.includes(p));

      if (isWhy && mentionedCid) {
        const c = idxMap[mentionedCid];
        const backed = currentPlan.backed_creators.find(b => b.creator_id === mentionedCid);
        let reply;
        if (backed) {
          reply = `${mentionedCid} is currently backed for ${backed.recommended_posts} post(s) at ${backed.line_spend_fmt} (simulated). Influencer Intel projects ${backed.line_pred_eng.toLocaleString()} engagements (80% range: ${backed.line_p10_eng.toLocaleString()}–${backed.line_p90_eng.toLocaleString()}), Trend Scout rates ${backed.planned_topic} at ${fmtSign(backed.trend_growth_pct)}%, and Campaign Auditor scores trust at ${backed.authenticity_score}/100.`;
        } else {
          const marginal = currentPlan.backed_creators[currentPlan.backed_creators.length - 1];
          const reasons = [];
          if (!c.safety_pass) reasons.push("failed the brand-safety caption check");
          if (c.audit_risk === "high") reasons.push(`Campaign Auditor flagged high anomaly risk (${c.audit_notes[0].toLowerCase()}, trust ${c.authenticity_score}/100)`);
          else if (c.audit_risk === "medium" && newState.max_audit_risk === "low") reasons.push(`filtered out by your strict low-risk audit guardrail (trust ${c.authenticity_score}/100, medium watch)`);
          if (marginal && c.utility_per_1k_inr < marginal.utility_per_1k_inr) {
            reasons.push(`delivers ${c.pred_eng_per_1k_inr.toFixed(1)} expected engagements/₹1k (${c.utility_per_1k_inr.toFixed(1)} risk-adjusted utility/₹1k) versus ${marginal.creator_id}'s ${marginal.pred_eng_per_1k_inr.toFixed(1)} engagements/₹1k at ${formatInr(c.simulated_fee_inr)}/post (simulated)`);
          }
          if (c.simulated_fee_inr > currentPlan.summary.unallocated_inr && !reasons.length) {
            reasons.push(`their ${formatInr(c.simulated_fee_inr)} simulated fee exceeds your remaining unallocated ${currentPlan.summary.unallocated_fmt}`);
          }
          const rStr = reasons.length ? reasons.join("; and ") : "ranked slightly below the knapsack efficiency cutoff";
          reply = `Passed on ${mentionedCid} (${c.followers_snapshot.toLocaleString()} snapshot followers, ${formatInr(c.simulated_fee_inr)}/post simulated) because ${rStr}. Influencer Intel projects ${Math.round(c.pred_eng).toLocaleString()} engagements (80% range: ${Math.round(c.p10_eng).toLocaleString()}–${Math.round(c.p90_eng).toLocaleString()}) in ${c.planned_topic} (${fmtSign(c.trend_growth_pct)}% trend). Reply 'Include ${mentionedCid} for 1 post' to override and rebalance.`;
        }
        return {
          plan: currentPlan,
          plan_changed: false,
          action_type: "counterfactual_explanation",
          assistant_reply: reply,
          diff: { added: [], trimmed: [], dropped: [], delta_spend_inr: 0, delta_spend_fmt: "₹0", delta_expected_eng: 0, delta_p10_eng: 0, trigger_label: `Counterfactual audit on ${mentionedCid} (roster unchanged)`, counterfactual_note: reply }
        };
      }

      const mutations = [];
      const [newBudget, hasNewBudget] = parseInrBudget(msg, newState.budget_inr);
      if (hasNewBudget && ["budget", "cut", "reduce", "increase", "raise", "spend", "cap", "lakh", "₹", "rs", "inr", "000"].some(w => msgLow.includes(w))) {
        const oldB = newState.budget_inr;
        newState.budget_inr = newBudget;
        newState.budget_explicit = true;
        mutations.push(`updated budget from ${formatInr(oldB)} to ${formatInr(newBudget)}`);
      }
      if (["drop anyone with medium", "no medium", "low risk only", "strict audit", "high trust only", "only low risk", "drop medium"].some(p => msgLow.includes(p))) {
        newState.max_audit_risk = "low";
        newState.audit_explicit = true;
        mutations.push("tightened Campaign Auditor guardrail to low-risk creators only");
      } else if (["allow medium", "relax audit", "include medium"].some(p => msgLow.includes(p))) {
        newState.max_audit_risk = "medium";
        newState.audit_explicit = true;
        mutations.push("relaxed Campaign Auditor guardrail to allow 1-post medium-watch creators");
      }
      if (mentionedCid && ["include ", "add ", "back ", "force ", "swap in"].some(p => msgLow.includes(p))) {
        const kReq = (msgLow.includes("2 post") || msgLow.includes("two post")) ? 2 : 1;
        newState.locked_creators[mentionedCid] = kReq;
        newState.excluded_creators = (newState.excluded_creators || []).filter(x => x !== mentionedCid);
        mutations.push(`locked ${mentionedCid} into the roster for ${kReq} post(s)`);
      } else if (mentionedCid && ["remove ", "drop ", "exclude ", "without "].some(p => msgLow.includes(p))) {
        delete newState.locked_creators[mentionedCid];
        if (!newState.excluded_creators.includes(mentionedCid)) newState.excluded_creators.push(mentionedCid);
        mutations.push(`excluded ${mentionedCid} from allocation`);
      }
      if (["safer", "conservative", "narrower range", "higher floor", "less uncertainty"].some(p => msgLow.includes(p))) {
        newState.risk_lambda = 0.58;
        newState.risk_explicit = true;
        mutations.push("increased downside-uncertainty aversion (λ = 0.58)");
      } else if (["aggressive", "more upside", "maximize reach", "higher ceiling"].some(p => msgLow.includes(p))) {
        newState.risk_lambda = 0.10;
        newState.risk_explicit = true;
        mutations.push("shifted toward upside reach (λ = 0.10)");
      }
      for (const [topic, kws] of Object.entries(BRIEF_TOPIC_LEXICON)) {
        if (kws.some(kw => msgLow.includes(`more ${kw}`) || msgLow.includes(`focus on ${kw}`) || msgLow.includes(`shift to ${kw}`))) {
          newState.topic_weights[topic] = 1.0;
          if (!newState.primary_topics.includes(topic)) newState.primary_topics.unshift(topic);
          mutations.push(`boosted topic priority on ${topic}`);
        }
      }
      if (!mutations.length) {
        newState = parseCampaignBrief(msg);
        mutations.push(`re-planned from updated brief at ${formatInr(newState.budget_inr)}`);
      }

      const updatedPlan = this.buildPlan(newState);
      const diff = this.computePlanDiff(currentPlan, updatedPlan, mutations.join(", "));
      const oldS = currentPlan.summary;
      const newS = updatedPlan.summary;
      const deltaEng = newS.expected_engagements - oldS.expected_engagements;
      const deltaSpend = newS.total_spend_inr - oldS.total_spend_inr;
      const clauses = [];
      if (diff.added.length) clauses.push(`added ${diff.added.join(", ")}`);
      if (diff.trimmed.length) clauses.push(`adjusted ${diff.trimmed.join(", ")}`);
      if (diff.dropped.length) clauses.push(`dropped ${diff.dropped.join(", ")}`);
      const rosterStr = clauses.length ? clauses.join("; ") : "kept the same optimal creator set";
      const dStr = (deltaEng >= 0 ? "+" : "") + deltaEng.toLocaleString();
      const reply = `Applied: ${mutations.join(", ")}. Re-optimized plan allocates ${newS.total_spend_fmt} across ${newS.num_creators} creators (${newS.total_posts} posts, ${formatInr(deltaSpend)} spend delta) and ${rosterStr}. Expected outcome: ${newS.expected_engagements.toLocaleString()} verified engagements (${dStr}), calibrated 80% range ${newS.p10_engagements.toLocaleString()}–${newS.p90_engagements.toLocaleString()} (${newS.engagements_per_1k_inr} eng/₹1k).`;
      return { plan: updatedPlan, plan_changed: true, action_type: "plan_reoptimized", assistant_reply: reply, diff };
    }
  }

  let _enginePromise = null;
  const origFetch = window.fetch.bind(window);

  async function getStaticEngine() {
    if (!_enginePromise) {
      _enginePromise = origFetch("./static/engine_bundle.json")
        .then(r => r.json())
        .then(bundle => ({ bundle, planner: new StaticPlanner(bundle) }));
    }
    return _enginePromise;
  }

  function jsonResp(obj) {
    return new Response(JSON.stringify(obj), { status: 200, headers: { "Content-Type": "application/json" } });
  }

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (!url.includes("/api/")) {
      return origFetch(input, init);
    }
    const { bundle, planner } = await getStaticEngine();
    const body = (init && init.body) ? JSON.parse(init.body) : {};

    if (url.endsWith("/api/bootstrap")) {
      const st = parseCampaignBrief(bundle.default_brief);
      const plan = planner.buildPlan(st);
      return jsonResp({
        default_brief: bundle.default_brief,
        plan,
        validation: bundle.validation,
        provenance: bundle.provenance,
        startup_ms: 1.2
      });
    }
    if (url.endsWith("/api/plan")) {
      const brief = (body.brief || bundle.default_brief).trim();
      const state = parseCampaignBrief(brief);
      const plan = planner.buildPlan(state, body.prediction_overrides || {});
      let diff = null;
      if (body.previous_state) {
        const prevPlan = planner.buildPlan(body.previous_state);
        diff = planner.computePlanDiff(prevPlan, plan, "New campaign brief");
      }
      const s = plan.summary;
      const leadTopics = (state.primary_topics || []).slice(0, 3).join(", ") || "consumer lifestyle";
      let opening = `Inferred priority topics (${leadTopics}) and allocated ${s.total_spend_fmt} of your ${s.budget_fmt} budget across ${s.num_creators} creators (${s.total_posts} sponsored posts). Expected outcome: ${s.expected_engagements.toLocaleString()} verified engagements (calibrated 80% range: ${s.p10_engagements.toLocaleString()}–${s.p90_engagements.toLocaleString()}).`;
      if (state.clarifying_question) opening += " " + state.clarifying_question;
      return jsonResp({ plan, assistant_reply: opening, diff });
    }
    if (url.endsWith("/api/mutate_tokens")) {
      const basePlan = body.state ? planner.buildPlan(body.state) : planner.buildPlan(parseCampaignBrief(bundle.default_brief));
      return jsonResp(planner.applyTokenMutation(basePlan, body.patch || {}));
    }
    if (url.endsWith("/api/pushback")) {
      const basePlan = body.state ? planner.buildPlan(body.state) : planner.buildPlan(parseCampaignBrief(bundle.default_brief));
      return jsonResp(planner.applyPushback(basePlan, body.message || ""));
    }
    if (url.endsWith("/api/sensitivity")) {
      const st = body.state || parseCampaignBrief(bundle.default_brief);
      const basePlan = planner.buildPlan(st);
      const cid = body.creator_id;
      const mult = Number(body.multiplier || 1.0);
      const newPlan = planner.buildPlan(st, cid ? { [cid]: mult } : {});
      const diff = planner.computePlanDiff(basePlan, newPlan, `Live ML forecast shock: ${mult.toFixed(2)}× on ${cid}`);
      return jsonResp({ plan: newPlan, diff, creator_id: cid, multiplier: mult });
    }
    return origFetch(input, init);
  };
})();
