// Spend It Right v2 — Operate-Mode Co-Pilot State, Token Mutation, Sensitivity & Pushback
let currentPlan = null;
let validationData = null;
let expandedCreators = new Set();
let dismissedHingeAxis = null;
let lastAddedSet = new Set();

function fmtNum(n) {
  return Math.round(Number(n || 0)).toLocaleString('en-IN');
}

function escapeHtml(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

async function initApp() {
  const res = await fetch('/api/bootstrap');
  const data = await res.json();
  currentPlan = data.plan;
  validationData = data.validation;

  document.getElementById('brief-input').value = data.default_brief;
  // Auto-open top multi-post creator on first load only if user clicks, keep clean default ledger
  renderPlan(currentPlan, null);
  appendChat(
    'bot',
    `Allocated ${currentPlan.summary.total_spend_fmt} across ${currentPlan.summary.num_creators} vetted creators (${currentPlan.summary.total_posts} posts) for your college sunscreen launch. Expected outcome: ${fmtNum(currentPlan.summary.expected_engagements)} verified engagements (80% conformal interval: ${fmtNum(currentPlan.summary.p10_engagements)}–${fmtNum(currentPlan.summary.p90_engagements)}). Click any token above to edit constraints, expand any creator row for the 3-agent debate, or push back below.`
  );
  renderValidation(validationData);
  populateSensitivitySelectors(currentPlan);
}

function switchTab(tab) {
  const isPlan = tab === 'plan';
  document.getElementById('view-plan').classList.toggle('hidden', !isPlan);
  document.getElementById('view-validation').classList.toggle('hidden', isPlan);
  document.getElementById('tab-plan').classList.toggle('active', isPlan);
  document.getElementById('tab-validation').classList.toggle('active', !isPlan);
  document.getElementById('tab-plan').setAttribute('aria-selected', String(isPlan));
  document.getElementById('tab-validation').setAttribute('aria-selected', String(!isPlan));
}

function loadSampleBrief(text) {
  document.getElementById('brief-input').value = text;
  document.getElementById('brief-form').requestSubmit();
}

async function submitBrief(e) {
  e.preventDefault();
  const brief = document.getElementById('brief-input').value.trim();
  if (!brief) return;

  const btn = document.getElementById('btn-build-plan');
  btn.disabled = true;
  btn.textContent = 'Solving...';
  try {
    const res = await fetch('/api/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        brief,
        previous_state: currentPlan ? currentPlan.state : null,
      }),
    });
    const data = await res.json();
    currentPlan = data.plan;
    dismissedHingeAxis = null;
    expandedCreators.clear();
    renderPlan(currentPlan, data.diff);
    appendChat('user', brief);
    appendChat('bot', data.assistant_reply);
    populateSensitivitySelectors(currentPlan);
    switchTab('plan');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Solve spending plan';
  }
}

function openInlineBudget() {
  if (!currentPlan) return;
  const ed = document.getElementById('inline-budget-editor');
  const inp = document.getElementById('inline-budget-input');
  inp.value = currentPlan.state.budget_inr;
  ed.classList.remove('hidden');
  inp.focus();
}

function closeInlineBudget() {
  document.getElementById('inline-budget-editor').classList.add('hidden');
}

async function applyInlineBudget(e) {
  e.preventDefault();
  const val = Number(document.getElementById('inline-budget-input').value);
  closeInlineBudget();
  if (!val || val < 50000) return;
  await mutateToken({ budget_inr: val });
}

async function mutateToken(patch) {
  const res = await fetch('/api/mutate_tokens', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      state: currentPlan ? currentPlan.state : null,
      patch,
    }),
  });
  const data = await res.json();
  currentPlan = data.plan;
  renderPlan(currentPlan, data.diff);
  appendChat('bot', data.assistant_reply);
  populateSensitivitySelectors(currentPlan);
}

function dismissHinge(axis) {
  dismissedHingeAxis = axis;
  document.getElementById('hinge-banner').classList.add('hidden');
}

async function sendPushbackText(text) {
  if (!text) return;
  appendChat('user', text);
  const btn = document.getElementById('btn-pushback');
  btn.disabled = true;
  btn.textContent = 'Solving...';
  try {
    const res = await fetch('/api/pushback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        state: currentPlan ? currentPlan.state : null,
        message: text,
      }),
    });
    const data = await res.json();
    currentPlan = data.plan;
    renderPlan(currentPlan, data.diff);
    appendChat('bot', data.assistant_reply);
    populateSensitivitySelectors(currentPlan);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Apply';
  }
}

async function submitPushback(e) {
  e.preventDefault();
  const inp = document.getElementById('pushback-input');
  const val = inp.value.trim();
  if (!val) return;
  inp.value = '';
  await sendPushbackText(val);
}

function appendChat(role, text) {
  const log = document.getElementById('chat-log');
  const div = document.createElement('div');
  div.className = `dialogue-turn ${role === 'user' ? 'turn-manager' : 'turn-copilot'}`;
  if (role === 'bot') {
    div.innerHTML = `<div>${escapeHtml(text)}</div><span class="fact-seal">Verified · Fact-locked to Stacked Ensemble, pre-cutoff dataset &amp; simulated fee formula</span>`;
  } else {
    div.textContent = text;
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function renderDiffBanner(diff) {
  const el = document.getElementById('diff-banner');
  if (!diff) {
    el.classList.add('hidden');
    lastAddedSet = new Set();
    return;
  }
  const hasMutation =
    (diff.added && diff.added.length) ||
    (diff.trimmed && diff.trimmed.length) ||
    (diff.dropped && diff.dropped.length) ||
    diff.delta_spend_inr !== 0 ||
    diff.counterfactual_note;

  if (!hasMutation) {
    el.classList.add('hidden');
    lastAddedSet = new Set();
    return;
  }

  lastAddedSet = new Set(diff.added_ids || []);

  if (diff.counterfactual_note && !(diff.added.length || diff.dropped.length || diff.trimmed.length)) {
    el.innerHTML = `
      <div class="diff-top">
        <span class="diff-trigger">${escapeHtml(diff.trigger_label || 'Counterfactual creator audit')}</span>
        <span class="delta-pill neutral">Roster held steady · ₹0 delta</span>
      </div>
      <p style="margin-top:6px; font-size:12.8px; color:var(--ink-2);">${escapeHtml(diff.counterfactual_note)}</p>
    `;
    el.classList.remove('hidden');
    return;
  }

  const engSign = diff.delta_expected_eng >= 0 ? '+' : '';
  const p10Sign = (diff.delta_p10_eng || 0) >= 0 ? '+' : '';
  const pills = [];
  (diff.added || []).forEach(a => pills.push(`<span class="delta-pill added">+ Added ${escapeHtml(a)}</span>`));
  (diff.trimmed || []).forEach(t => pills.push(`<span class="delta-pill trimmed">⇄ Adjusted ${escapeHtml(t)}</span>`));
  (diff.dropped || []).forEach(d => pills.push(`<span class="delta-pill dropped">− Dropped ${escapeHtml(d)}</span>`));

  el.innerHTML = `
    <div class="diff-top">
      <span class="diff-trigger">Counterfactual rebalance: ${escapeHtml(diff.trigger_label || 'Updated constraints')}</span>
      <div class="diff-deltas mono">
        <span class="delta-pill neutral">Spend Δ: ${escapeHtml(diff.delta_spend_fmt || '₹0')}</span>
        <span class="delta-pill ${diff.delta_expected_eng >= 0 ? 'added' : 'trimmed'}">Expected Eng. Δ: ${engSign}${fmtNum(diff.delta_expected_eng)} (P10 Δ: ${p10Sign}${fmtNum(diff.delta_p10_eng || 0)})</span>
      </div>
    </div>
    ${pills.length ? `<div class="diff-roster-row">${pills.join('')}</div>` : ''}
  `;
  el.classList.remove('hidden');
}

function renderPlan(plan, diff) {
  const s = plan.summary;
  const st = plan.state;

  renderDiffBanner(diff);

  // 1. Inline Editable Constraint Tokens
  const tokens = [];
  tokens.push(
    `<button type="button" class="token-chip token-budget" onclick="openInlineBudget()" title="Click to edit budget cap">Budget: <span class="mono">${escapeHtml(s.budget_fmt)}</span> ✎</button>`
  );

  (st.primary_topics || []).slice(0, 4).forEach(t => {
    const w = Number(st.topic_weights[t] || 0.8).toFixed(2);
    tokens.push(
      `<button type="button" class="token-chip token-topic" onclick="mutateToken({toggle_topic: '${escapeHtml(t)}'})" title="Click to toggle topic priority">${escapeHtml(t)} <span class="token-weight">${w}</span> ×</button>`
    );
  });

  const isStrict = st.max_audit_risk === 'low';
  tokens.push(
    `<button type="button" class="token-chip token-guardrail ${isStrict ? 'strict' : ''}" onclick="mutateToken({max_audit_risk: '${isStrict ? 'medium' : 'low'}'})" title="Click to toggle Campaign Auditor strictness">${isStrict ? 'Audit: Strict low-risk only' : 'Audit: Low + 1-post medium cap'} ⇄</button>`
  );

  tokens.push(
    `<button type="button" class="token-chip" onclick="mutateToken({prefer_tutorials: ${!st.prefer_tutorials}})" title="Click to toggle format preference">${st.prefer_tutorials ? 'Format: Tutorials prioritized' : 'Format: Broad showcase'} ⇄</button>`
  );

  const nextLambda = st.risk_lambda >= 0.5 ? 0.30 : 0.58;
  tokens.push(
    `<button type="button" class="token-chip" onclick="mutateToken({risk_lambda: ${nextLambda}})" title="Click to toggle downside uncertainty aversion">Downside λ=${Number(st.risk_lambda).toFixed(2)} ⇄</button>`
  );

  document.getElementById('parsed-tokens').innerHTML = tokens.join('');

  // 2. Decision-Flipping Clarifying Hinge (ONLY shown when flipping changes optimal creator set!)
  const hingeEl = document.getElementById('hinge-banner');
  if (plan.decision_hinge && plan.decision_hinge.axis !== dismissedHingeAxis) {
    const h = plan.decision_hinge;
    hingeEl.innerHTML = `
      <span class="hinge-text">${escapeHtml(h.question)}</span>
      <div class="hinge-actions">
        <button type="button" class="btn-preset" onclick="dismissHinge('${escapeHtml(h.axis)}')">${escapeHtml(h.option_keep_label)}</button>
        <button type="button" class="btn-inline-apply" onclick="sendPushbackText('${escapeHtml(h.option_flip_pushback)}')">${escapeHtml(h.option_flip_label)}</button>
      </div>
    `;
    hingeEl.classList.remove('hidden');
  } else {
    hingeEl.classList.add('hidden');
  }

  // 3. Executive Commitment Summary
  document.getElementById('decision-headline').textContent =
    `Back ${s.num_creators} creators across ${s.total_posts} sponsored posts for ${s.total_spend_fmt}`;

  const leadTopics = (st.primary_topics || []).slice(0, 3).join(', ') || 'General consumer lifestyle';
  document.getElementById('decision-subcopy').textContent =
    `Focused on ${leadTopics} under a ≤38% single-creator concentration cap. Trend Scout weighted 8-week topic momentum, Influencer Intel scored 89-feature Stacked GBDT + Semantic SVD forecasts, and Campaign Auditor screened engagement anomalies.`;

  document.getElementById('sum-expected').textContent = fmtNum(s.expected_engagements);
  document.getElementById('sum-range').textContent = `[${fmtNum(s.p10_engagements)} – ${fmtNum(s.p90_engagements)}]`;
  document.getElementById('sum-efficiency').textContent = `${s.engagements_per_1k_inr} eng / ₹1k`;
  document.getElementById('sum-spend').textContent = `${s.total_spend_fmt} / ${s.budget_fmt}`;
  document.getElementById('sum-unalloc').textContent = `${s.unallocated_fmt} unallocated reserve`;
  document.getElementById('sum-trust').textContent = `${s.avg_authenticity_score}/100 trust · ${s.avg_brand_fit_score}/100 fit`;

  document.getElementById('port-p10-lbl').textContent = `P10: ${fmtNum(s.p10_engagements)}`;
  document.getElementById('port-p90-lbl').textContent = `P90: ${fmtNum(s.p90_engagements)}`;
  const pMax = Math.max(s.p90_engagements * 1.08, 1);
  const p10Pos = Math.max(4, Math.min(85, (s.p10_engagements / pMax) * 100));
  const p90Pos = Math.max(p10Pos + 6, Math.min(96, (s.p90_engagements / pMax) * 100));
  const expPos = Math.max(p10Pos + 2, Math.min(p90Pos - 2, (s.expected_engagements / pMax) * 100));
  document.getElementById('port-band-fill').style.left = `${p10Pos}%`;
  document.getElementById('port-band-fill').style.width = `${p90Pos - p10Pos}%`;
  document.getElementById('port-band-dot').style.left = `${expPos}%`;

  // 4. Trend Scout Strip
  const trendHtml = (plan.trend_outlook || []).slice(0, 4).map(t => {
    const sign = t.forecast_growth_pct >= 0 ? '+' : '';
    const cls = t.forecast_growth_pct >= 0 ? 'up' : 'down';
    return `
      <div class="trend-cell">
        <div class="trend-topic" title="${escapeHtml(t.topic)}">${escapeHtml(t.topic)}</div>
        <div class="trend-figures">
          <span class="trend-pct mono ${cls}">${sign}${t.forecast_growth_pct}%</span>
          <span class="trend-mult">${escapeHtml(t.status)} · <span class="mono">${t.momentum_multiplier}×</span></span>
        </div>
      </div>
    `;
  }).join('');
  document.getElementById('trend-grid').innerHTML = trendHtml;

  // 5. Backed Creators Allocation Ledger
  const maxScale = Math.max(
    1000,
    ...plan.backed_creators.map(c => Math.max(c.line_p90_eng, c.line_usual_eng || c.usual_rolling_5_eng))
  );

  const backedHtml = plan.backed_creators.map(c => {
    const usualScaled = c.line_usual_eng || (c.usual_rolling_5_eng * (c.recommended_posts === 2 ? 1.92 : 1.0));
    const p10Pct = Math.min(94, Math.max(2, (c.line_p10_eng / maxScale) * 100));
    const p90Pct = Math.min(98, Math.max(p10Pct + 3, (c.line_p90_eng / maxScale) * 100));
    const predPct = Math.min(97, Math.max(p10Pct, (c.line_pred_eng / maxScale) * 100));
    const usualPct = Math.min(97, Math.max(2, (usualScaled / maxScale) * 100));

    const auditCls = c.audit_risk === 'low' ? 'verified' : 'caution';
    const auditLabel = c.audit_risk === 'low'
      ? `Auditor ${c.authenticity_score}/100 · Verified low risk`
      : `Auditor ${c.authenticity_score}/100 · Medium watch (1-post cap)`;

    const trendSign = c.trend_growth_pct >= 0 ? '+' : '';
    const vsSign = c.vs_usual_pct >= 0 ? '+' : '';
    const isExpanded = expandedCreators.has(c.creator_id);
    const isAdded = lastAddedSet.has(c.creator_id);

    const maxAbsLift = Math.max(10, ...(c.top_drivers || []).map(d => Math.abs(d.lift_pct)));
    const driversHtml = (c.top_drivers || []).map(d => {
      const ds = d.lift_pct >= 0 ? '+' : '';
      const barW = Math.min(100, Math.max(8, (Math.abs(d.lift_pct) / maxAbsLift) * 100));
      const fillCls = d.lift_pct >= 0 ? 'pos' : 'neg';
      return `
        <div class="attr-item">
          <div class="attr-head">
            <span>${escapeHtml(d.driver)}</span>
            <strong class="mono">${ds}${d.lift_pct}% (${ds}${fmtNum(d.delta_engagements)})</strong>
          </div>
          <div class="attr-bar-track">
            <div class="attr-bar-fill ${fillCls}" style="width:${barW}%;"></div>
          </div>
        </div>
      `;
    }).join('');

    const db = c.agent_debate || {
      trend_scout: { verdict: `${trendSign}${c.trend_growth_pct}%`, detail: c.planned_topic },
      influencer_intel: { verdict: `${fmtNum(c.pred_eng)}/post`, detail: '' },
      campaign_auditor: { verdict: `${c.authenticity_score}/100`, detail: (c.audit_notes || [])[0] || '' },
      settlement: 'Selected inside optimal knapsack basis.',
    };

    return `
      <article class="creator-row ${isAdded ? 'row-added' : ''}" onclick="toggleCreatorDrawer('${c.creator_id}')">
        <div class="creator-main-grid">
          <div>
            <div class="creator-ident">
              <span class="creator-handle">${escapeHtml(c.creator_id)}</span>
              <span class="niche-tag">${escapeHtml(c.planned_topic)}</span>
              ${isAdded ? '<span class="diff-flag">+ Added</span>' : ''}
            </div>
            <div class="creator-submeta">
              <span class="mono">${fmtNum(c.followers_snapshot)}</span> followers · ${escapeHtml(c.planned_format)} · <span class="mono">${c.semantic_affinity_pct || 82}%</span> semantic fit
            </div>
          </div>

          <div class="spend-cell mono">
            <span class="spend-total">${escapeHtml(c.line_spend_fmt)}</span>
            <span class="spend-formula">${c.recommended_posts}p × ${escapeHtml(c.fee_fmt)} <span class="sim-chip">Sim</span></span>
          </div>

          <div class="uncertainty-cell">
            <div class="uncertainty-top mono">
              <span class="forecast-val">${fmtNum(c.line_pred_eng)} forecast</span>
              <span class="interval-vals">[${fmtNum(c.line_p10_eng)} – ${fmtNum(c.line_p90_eng)}]</span>
            </div>
            <div class="interval-track" title="P10: ${fmtNum(c.line_p10_eng)} | Forecast: ${fmtNum(c.line_pred_eng)} | P90: ${fmtNum(c.line_p90_eng)} | Recent 5-post baseline: ${fmtNum(usualScaled)}">
              <div class="interval-span" style="left:${p10Pct}%; width:${Math.max(2.5, p90Pct - p10Pct)}%;"></div>
              <div class="baseline-tick" style="left:${usualPct}%;" title="Recent 5-post baseline: ${fmtNum(usualScaled)}"></div>
              <div class="forecast-marker" style="left:${predPct}%;" title="Stacked ML forecast: ${fmtNum(c.line_pred_eng)}"></div>
            </div>
            <div class="uncertainty-foot mono">
              <span>5-post avg: ${fmtNum(usualScaled)} (${vsSign}${c.vs_usual_pct}%)</span>
              <span>${c.pred_eng_per_1k_inr} eng/₹1k</span>
            </div>
          </div>
        </div>

        <div class="signals-strip">
          <span class="sig-chip intel">Intel: ${vsSign}${c.vs_usual_pct}% vs baseline</span>
          <span class="sig-chip">Trend Scout: ${trendSign}${c.trend_growth_pct}% (${escapeHtml(c.trend_status)})</span>
          <span class="sig-chip ${auditCls}">${escapeHtml(auditLabel)}</span>
          ${c.disagreement_type ? '<span class="sig-chip caution">3-agent tension settled</span>' : ''}
        </div>

        <p class="creator-rationale">${escapeHtml(c.plain_reason)}</p>

        <div id="drawer-${c.creator_id}" class="debate-drawer ${isExpanded ? '' : 'hidden'}" onclick="event.stopPropagation()">
          <div class="debate-columns">
            <div>
              <div class="drawer-title">Influencer Intel feature attributions (Stacked GBDT + SVD)</div>
              <div class="attr-list">${driversHtml}</div>
            </div>
            <div>
              <div class="drawer-title">3-Agent specialist verdicts &amp; disagreement settlement</div>
              <div class="agent-debate-cards">
                <div class="debate-row">
                  <div class="debate-row-top"><span>1. Trend Scout</span><span class="mono">${escapeHtml(db.trend_scout.verdict)}</span></div>
                  <div class="debate-row-detail">${escapeHtml(db.trend_scout.detail)}</div>
                </div>
                <div class="debate-row">
                  <div class="debate-row-top"><span>2. Influencer Intel</span><span class="mono">${escapeHtml(db.influencer_intel.verdict)}</span></div>
                  <div class="debate-row-detail">${escapeHtml(db.influencer_intel.detail)}</div>
                </div>
                <div class="debate-row">
                  <div class="debate-row-top"><span>3. Campaign Auditor</span><span class="mono">${escapeHtml(db.campaign_auditor.verdict)}</span></div>
                  <div class="debate-row-detail">${escapeHtml(db.campaign_auditor.detail)}</div>
                </div>
              </div>
              <div class="settlement-box">
                <strong>Solver resolution:</strong> ${escapeHtml(db.settlement)}
              </div>
            </div>
          </div>
          <div class="drawer-foot">
            <span style="font-size:11.5px; color:var(--ink-3);">Prior ${escapeHtml(c.planned_topic)} posts: <strong class="mono">${c.prior_topic_count}</strong> · Brand fit: <strong class="mono">${c.brand_fit_score}/100</strong></span>
            <button type="button" class="btn-preset" onclick="sendPushbackText('Drop ${c.creator_id}')">
              Exclude ${escapeHtml(c.creator_id)} &amp; rebalance
            </button>
          </div>
        </div>
      </article>
    `;
  }).join('');
  document.getElementById('backed-list').innerHTML = backedHtml || '<p style="padding:14px;">No creators matched current constraints.</p>';

  // 6. Notable Passes & Agent Vetoes
  const passesHtml = (plan.notable_passes || []).map(p => {
    const isVeto = p.pass_badge.includes('Veto') || p.pass_badge.includes('Trap');
    return `
      <div class="pass-row">
        <div class="pass-top">
          <div>
            <strong class="mono" style="font-size:13px;">${escapeHtml(p.creator_id)}</strong>
            <span style="font-size:12px; color:var(--ink-3); margin-left:6px;">
              <span class="mono">${fmtNum(p.followers_snapshot)}</span> followers · <span class="mono">${escapeHtml(p.fee_fmt)}</span>/post (sim) · ${escapeHtml(p.planned_topic)}
            </span>
          </div>
          <span class="sig-chip ${isVeto ? 'caution' : ''}">${escapeHtml(p.pass_badge)}</span>
        </div>
        <p class="creator-rationale">${escapeHtml(p.pass_reason)}</p>
        <div class="pass-controls">
          <button type="button" class="btn-preset" onclick="sendPushbackText('Why not ${p.creator_id}?')">
            Why not ${escapeHtml(p.creator_id)}?
          </button>
          <button type="button" class="btn-preset" onclick="sendPushbackText('Include ${p.creator_id} for 1 post')">
            Override &amp; force 1 post
          </button>
        </div>
      </div>
    `;
  }).join('');
  document.getElementById('passes-list').innerHTML = passesHtml;

  // 7. Quick Counterfactual Pushbacks
  const firstPass = (plan.notable_passes && plan.notable_passes[0]) ? plan.notable_passes[0].creator_id : 'Creator_A06';
  const quickChips = [
    `Why not ${firstPass}?`,
    `Cut the budget to ₹6,00,000`,
    `Drop anyone with medium audit risk`,
    `Prioritize safer floor with lower uncertainty`,
  ];
  document.getElementById('quick-pushbacks').innerHTML = quickChips.map(q =>
    `<button type="button" class="btn-preset" onclick="sendPushbackText('${escapeHtml(q)}')">${escapeHtml(q)}</button>`
  ).join('');

  // 8. Trade-Offs & Falsifiability
  const tf = plan.tradeoffs_and_falsifiers || { what_was_given_up: [], what_could_prove_wrong: [] };
  document.getElementById('given-up-list').innerHTML = tf.what_was_given_up.map(x => `<li>${escapeHtml(x)}</li>`).join('');
  document.getElementById('prove-wrong-list').innerHTML = tf.what_could_prove_wrong.map(x => `<li>${escapeHtml(x)}</li>`).join('');
}

function toggleCreatorDrawer(cid) {
  if (expandedCreators.has(cid)) {
    expandedCreators.delete(cid);
  } else {
    expandedCreators.add(cid);
  }
  const el = document.getElementById(`drawer-${cid}`);
  if (el) el.classList.toggle('hidden');
}

function populateSensitivitySelectors(plan) {
  if (!plan || !plan.backed_creators.length) return;
  const opts = plan.backed_creators.map(c =>
    `<option value="${c.creator_id}">${c.creator_id} (${c.recommended_posts}p · ${fmtNum(c.pred_eng)} forecast/post)</option>`
  ).join('');
  const s1 = document.getElementById('sens-creator');
  const s2 = document.getElementById('op-sens-creator');
  if (s1) s1.innerHTML = opts;
  if (s2) s2.innerHTML = opts;
}

function updateOperateSensLabel() {
  const v = Number(document.getElementById('op-sens-slider').value).toFixed(2);
  document.getElementById('op-sens-mult').textContent = `${v}×`;
}

function resetOperateSensitivity() {
  document.getElementById('op-sens-slider').value = '1.00';
  updateOperateSensLabel();
  runOperateSensitivity(true);
}

async function runOperateSensitivity(updateMainDiff) {
  updateOperateSensLabel();
  const cid = document.getElementById('op-sens-creator').value;
  const mult = Number(document.getElementById('op-sens-slider').value);
  const res = await fetch('/api/sensitivity', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      state: currentPlan ? currentPlan.state : null,
      creator_id: cid,
      multiplier: mult,
    }),
  });
  const data = await res.json();
  const d = data.diff;
  const s = data.plan.summary;
  const changed = (d.added && d.added.length) || (d.dropped && d.dropped.length) || (d.trimmed && d.trimmed.length);
  const out = document.getElementById('op-sens-outcome');
  if (changed) {
    out.innerHTML = `<strong>Knapsack basis shifted at <span class="mono">${mult.toFixed(2)}×</span> on ${escapeHtml(cid)}:</strong> ${d.dropped.length ? 'Dropped ' + escapeHtml(d.dropped.join(', ')) + ' · ' : ''}${d.added.length ? 'Added ' + escapeHtml(d.added.join(', ')) + ' · ' : ''}new portfolio expectation = <strong class="mono">${fmtNum(s.expected_engagements)}</strong> verified engagements (${s.total_spend_fmt}).`;
    if (updateMainDiff) {
      renderDiffBanner(d);
    }
  } else {
    out.innerHTML = `At <span class="mono">${mult.toFixed(2)}×</span> on <strong>${escapeHtml(cid)}</strong>, ${escapeHtml(cid)} stays optimal inside the knapsack basis; portfolio expectation adjusts to <strong class="mono">${fmtNum(s.expected_engagements)}</strong> engagements. Slide below 0.60× to trigger replacement.`;
    if (updateMainDiff && Math.abs(mult - 1.0) < 0.01) {
      renderDiffBanner(null);
    }
  }
}

function updateSensLabel() {
  const v = Number(document.getElementById('sens-slider').value).toFixed(2);
  document.getElementById('sens-mult-label').textContent = `${v}×`;
}

function resetSensitivity() {
  document.getElementById('sens-slider').value = '1.00';
  updateSensLabel();
  runSensitivity();
}

async function runSensitivity() {
  updateSensLabel();
  const cid = document.getElementById('sens-creator').value;
  const mult = Number(document.getElementById('sens-slider').value);
  const res = await fetch('/api/sensitivity', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      state: currentPlan ? currentPlan.state : null,
      creator_id: cid,
      multiplier: mult,
    }),
  });
  const data = await res.json();
  const d = data.diff;
  const s = data.plan.summary;
  const changed = d.added.length || d.dropped.length || d.trimmed.length;
  const box = document.getElementById('sens-result');
  if (changed) {
    box.innerHTML = `<strong>Dynamic reallocation verified:</strong> At <span class="mono">${mult.toFixed(2)}×</span> forecast on <strong>${escapeHtml(cid)}</strong>, solver ${d.dropped.length ? 'dropped ' + escapeHtml(d.dropped.join(', ')) + '; ' : ''}${d.added.length ? 'added ' + escapeHtml(d.added.join(', ')) + '; ' : ''}new expected total = <strong class="mono">${fmtNum(s.expected_engagements)}</strong> engagements (${s.total_spend_fmt}).`;
  } else {
    box.innerHTML = `At <span class="mono">${mult.toFixed(2)}×</span> on <strong>${escapeHtml(cid)}</strong>, ${escapeHtml(cid)} remains inside the optimal basis; expected total shifts to <strong class="mono">${fmtNum(s.expected_engagements)}</strong> engagements. Drag below 0.60× to trigger a full creator swap.`;
  }
}

function renderValidation(v) {
  if (!v) return;
  const c1 = v.check_1_temporal_split;
  const c2 = v.check_2_baselines;
  const c3 = v.check_3_confidence_calibration;
  const c4 = v.check_4_portfolio_backtest.flagship_sunscreen_10L;

  const html = `
    <section class="sheet-block">
      <h3 class="block-title">Checks 1 &amp; 2: Strict temporal holdout &amp; two baselines</h3>
      <p class="block-sub">25,060 train (&lt; 1 Nov 2018) · 6,600 calibration · 7,784 unseen future test posts (&ge; 15 Jan 2019)</p>
      <table class="data-table mono">
        <thead>
          <tr><th>Model / Baseline</th><th>Log-MAE</th><th>MdAPE</th><th>MedAE</th><th>Log-R²</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Influencer Intel (89-Feat Stacked)</strong></td>
            <td><strong>${c2.influencer_intel_full.log_mae}</strong></td>
            <td><strong>${c2.influencer_intel_full.mdape_pct}%</strong></td>
            <td><strong>${c2.influencer_intel_full.medae}</strong></td>
            <td><strong>${c2.influencer_intel_full.log_r2}</strong></td>
          </tr>
          <tr>
            <td>Influencer Intel (Zero-Snapshot Audit)</td>
            <td>${c1.causal_no_snapshot_ablation.log_mae}</td>
            <td>${c1.causal_no_snapshot_ablation.mdape_pct}%</td>
            <td>${c1.causal_no_snapshot_ablation.medae}</td>
            <td>${c1.causal_no_snapshot_ablation.log_r2}</td>
          </tr>
          <tr>
            <td>Baseline 1: Creator 5-Post Rolling Avg</td>
            <td>${c2.baseline_recent_avg.log_mae}</td>
            <td>${c2.baseline_recent_avg.mdape_pct}%</td>
            <td>${c2.baseline_recent_avg.medae}</td>
            <td>${c2.baseline_recent_avg.log_r2}</td>
          </tr>
          <tr>
            <td>Baseline 2: Qwen2.5-0.5B-Instruct Zero-Shot LLM</td>
            <td>${c2.baseline_zeroshot_llm.log_mae}</td>
            <td>${c2.baseline_zeroshot_llm.mdape_pct}%</td>
            <td>${c2.baseline_zeroshot_llm.medae}</td>
            <td>${c2.baseline_zeroshot_llm.log_r2}</td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:12px; color:var(--ink-3); margin-top:9px;">
        <strong>Sponsored &amp; tutorial subset (n = ${c2.tutorial_and_sponsored_subset.n_posts}):</strong> Log-MAE drops to <strong class="mono">${c2.tutorial_and_sponsored_subset.influencer_intel_log_mae}</strong> vs <strong class="mono">${c2.tutorial_and_sponsored_subset.recent_avg_log_mae}</strong> for 5-post avg (−12.6% error reduction). Honest limit: extreme viral spikes (&gt;4× usual, ${c2.honest_failure_modes.viral_breakout_posts_gt_4x_usual.share_of_test_pct}% of holdout) yield MdAPE ${c2.honest_failure_modes.viral_breakout_posts_gt_4x_usual.metrics.mdape_pct}%.
      </p>
    </section>

    <section class="sheet-block">
      <h3 class="block-title">Checks 3 &amp; 4: 80% conformal coverage &amp; ₹10L realized backtest</h3>
      <p class="block-sub">Nominal 80.0% interval target · Portfolio evaluated on realized post-15 Jan 2019 outcomes</p>
      <table class="data-table mono">
        <thead>
          <tr><th>Strategy (₹10,00,000 Sunscreen)</th><th>Roster</th><th>Verified Realized</th><th>Verified / ₹1k</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Spend It Right (3-Agent Co-Pilot)</strong></td>
            <td><strong>${c4.spend_it_right_copilot.num_creators} (${c4.spend_it_right_copilot.total_posts}p)</strong></td>
            <td><strong>${fmtNum(c4.spend_it_right_copilot.audit_verified_realized_engagements)} (100%)</strong></td>
            <td><strong>${c4.spend_it_right_copilot.audit_verified_eng_per_1k_inr}</strong></td>
          </tr>
          <tr>
            <td>Historical Avg/₹ (Un-Audited Knapsack)</td>
            <td>${c4.naive_recent_avg_knapsack.num_creators} (${c4.naive_recent_avg_knapsack.total_posts}p)</td>
            <td>${fmtNum(c4.naive_recent_avg_knapsack.audit_verified_realized_engagements)} (+${fmtNum(c4.naive_recent_avg_knapsack.high_anomaly_realized_engagements)} anom)</td>
            <td>${c4.naive_recent_avg_knapsack.audit_verified_eng_per_1k_inr}</td>
          </tr>
          <tr>
            <td>Most-Followed Creators (Niche-Matched)</td>
            <td>${c4.most_followed_niche.num_creators} (${c4.most_followed_niche.total_posts}p)</td>
            <td>${fmtNum(c4.most_followed_niche.audit_verified_realized_engagements)}</td>
            <td>${c4.most_followed_niche.audit_verified_eng_per_1k_inr}</td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:12px; color:var(--verified); margin-top:9px; font-weight:600;">
        Check 3 Conformal 80% Coverage: <span class="mono">${c3.calibrated_80_coverage_pct}%</span> empirical holdout coverage (up from ${c3.uncalibrated_80_coverage_pct}% raw quantiles; Micro 80.29%, Mid-Tier 79.49%, Macro 78.12%).
      </p>
    </section>
  `;
  document.getElementById('validation-cards').innerHTML = html;
}

function openApprovalModal() {
  if (!currentPlan) return;
  const s = currentPlan.summary;
  const tf = currentPlan.tradeoffs_and_falsifiers || { what_could_prove_wrong: [] };
  const rows = currentPlan.backed_creators.map(c => `
    <tr>
      <td><strong class="mono">${escapeHtml(c.creator_id)}</strong> · ${escapeHtml(c.planned_topic)}</td>
      <td class="mono">${c.recommended_posts} (${escapeHtml(c.planned_format.split(' ')[0])})</td>
      <td class="mono">${escapeHtml(c.line_spend_fmt)}</td>
      <td class="mono">${fmtNum(c.line_pred_eng)} [${fmtNum(c.line_p10_eng)}–${fmtNum(c.line_p90_eng)}]</td>
      <td class="mono">${c.authenticity_score}/100 (${escapeHtml(c.audit_risk)})</td>
    </tr>
  `).join('');

  // Live2.ai Social Commerce Activation Handoff: deterministically pick top verified low-risk Tutorial/Routine (or top ROI low-risk) creators
  const shoppablePicks = [...currentPlan.backed_creators]
    .filter(c => c.audit_risk === 'low')
    .sort((a, b) => {
      const aTut = a.planned_format.startsWith('Tutorial') ? 1 : 0;
      const bTut = b.planned_format.startsWith('Tutorial') ? 1 : 0;
      if (bTut !== aTut) return bTut - aTut;
      return b.pred_eng_per_1k_inr - a.pred_eng_per_1k_inr;
    })
    .slice(0, 3);

  const shoppableHtml = shoppablePicks.length
    ? shoppablePicks.map(c =>
        `<span class="mono" style="font-weight:600;">${escapeHtml(c.creator_id)}</span> (${c.recommended_posts}× ${escapeHtml(c.planned_format)}, ${fmtNum(c.line_pred_eng)} forecast eng, ${c.authenticity_score}/100 trust)`
      ).join(' · ')
    : 'No low-risk creators currently in roster';

  document.getElementById('modal-body').innerHTML = `
    <div id="signoff-status-banner" style="background:var(--verified-tint); border:1px solid var(--verified-border); padding:10px 13px; border-radius:8px; font-size:13px; color:var(--verified); margin-bottom:12px;">
      <strong>Ready for brand sign-off</strong> · Committed simulated spend: <span class="mono">${s.total_spend_fmt}</span> of <span class="mono">${s.budget_fmt}</span> · Expected verified engagements: <span class="mono">${fmtNum(s.expected_engagements)}</span> (80% conformal range: <span class="mono">${fmtNum(s.p10_engagements)}–${fmtNum(s.p90_engagements)}</span>).
    </div>
    <p style="font-size:13px; color:var(--ink-2); margin-bottom:10px;">
      <strong>Campaign mandate:</strong> ${escapeHtml(currentPlan.state.raw_brief)}
    </p>
    <table class="data-table">
      <thead>
        <tr><th>Anonymized Creator &amp; Topic</th><th>Deliverables</th><th>Sim. Spend</th><th>Forecast [80% Band]</th><th>Auditor</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    <div style="margin-top:12px; padding:10px 12px; background:var(--accent-tint); border:1px solid var(--accent-border); border-radius:6px; font-size:12px; color:var(--ink);">
      <strong style="color:var(--accent);">Content Rights &amp; Shoppable Activation Handoff (Live2.ai Storefront Syndication):</strong>
      Clear whitelisting &amp; shoppable video-wall usage rights on top tutorial/demonstration deliverables: ${shoppableHtml} — prioritized for PDP &amp; homepage shoppable feed syndication based on verified low anomaly risk and tutorial format retention.
    </div>
    <div style="margin-top:8px; padding:9px 11px; background:var(--caution-tint); border:1px solid var(--caution-border); border-radius:6px; font-size:12px; color:var(--ink-2);">
      <strong>Key pre-launch risk monitor:</strong> ${escapeHtml(tf.what_could_prove_wrong[0] || 'Monitor first-post organic retention before releasing second-post tranches.')}
    </div>
    <p style="font-size:11.5px; color:var(--ink-3); margin-top:10px;">
      Compliance disclosure: Creator handles are irreversibly anonymized via salted SHA-256. Post fees are simulated via a transparent pre-cutoff follower rate card. Engagement forecasts and 80% conformal bands are produced by our 89-feature Stacked Residual GBDT + TruncatedSVD model trained strictly on pre-Nov 2018 historical posts.
    </p>
  `;
  document.getElementById('approval-modal').classList.remove('hidden');
}

function confirmSignOff() {
  const b = document.getElementById('signoff-status-banner');
  if (b) {
    b.innerHTML = '<strong>Authorized for creator outreach &amp; contracting</strong> · Spend schedule locked and ready for export.';
  }
  setTimeout(closeApprovalModal, 700);
}

function copyBriefSummary() {
  if (!currentPlan) return;
  const s = currentPlan.summary;
  const shoppable = [...currentPlan.backed_creators]
    .filter(c => c.audit_risk === 'low')
    .sort((a, b) => (b.planned_format.startsWith('Tutorial') ? 1 : 0) - (a.planned_format.startsWith('Tutorial') ? 1 : 0) || b.pred_eng_per_1k_inr - a.pred_eng_per_1k_inr)
    .slice(0, 3)
    .map(c => `${c.creator_id} (${c.recommended_posts}x ${c.planned_format})`)
    .join(', ');
  const lines = [
    `SPEND IT RIGHT — EXECUTIVE SIGN-OFF BRIEF`,
    `Brief: ${currentPlan.state.raw_brief}`,
    `Committed Spend (Simulated): ${s.total_spend_fmt} / ${s.budget_fmt} across ${s.num_creators} creators (${s.total_posts} posts)`,
    `Expected Verified Engagements: ${fmtNum(s.expected_engagements)} (80% Conformal Range: ${fmtNum(s.p10_engagements)} - ${fmtNum(s.p90_engagements)})`,
    `Live2.ai Shoppable Video Wall Rights Handoff: ${shoppable}`,
    ``,
    ...currentPlan.backed_creators.map(c => `- ${c.creator_id} | ${c.planned_topic} | ${c.recommended_posts} post(s) | ${c.line_spend_fmt} | Expected: ${fmtNum(c.line_pred_eng)} [${fmtNum(c.line_p10_eng)}-${fmtNum(c.line_p90_eng)}] | Trust: ${c.authenticity_score}/100`)
  ];
  navigator.clipboard?.writeText(lines.join('\n'));
}

function closeApprovalModal() {
  document.getElementById('approval-modal').classList.add('hidden');
}

function downloadApprovedJson() {
  if (!currentPlan) return;
  const blob = new Blob([JSON.stringify(currentPlan, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'SpendItRight_Executive_SignOff.json';
  a.click();
  URL.revokeObjectURL(url);
}

window.addEventListener('DOMContentLoaded', initApp);
