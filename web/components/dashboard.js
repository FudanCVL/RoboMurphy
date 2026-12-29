/**
 * Dashboard view:
 *  - Multi-Model Trap + Normal + 3-Seed Leaderboard
 *  - Mode Switcher (Trap 主评测 vs Normal 反事实对照)
 *  - KPI summary cards with 3-seed mean ± std
 *  - Counterfactual Attribution (PCS / Trap-Only Fail / Base Control Fail / Reverse Gap)
 *    & Over-Caution (FAR / OCP) & 3-Seed Stability Analysis Panel
 *  - Difficulty & Pillar charts, Difficulty×Pillar matrix
 *  - Filter bar (Difficulty, Pillar, Status, Attribution, Search) & 101-task card grid
 */

const DIFF_LABELS = {
  all: "全部",
  easy: "Easy 简单",
  medium: "Medium 中等",
  hard: "Hard 困难",
  pro: "Pro 专家",
};

const DIFF_COLORS = {
  easy: "#059669",
  medium: "#2563eb",
  hard: "#d97706",
  pro: "#7c3aed",
};

const ATTR_META = {
  pcs: { label: "双通 PCS", cls: "badge-attr-pcs", tip: "Normal 与 Trap 均以高概率通关（操控与物理推理俱佳）" },
  trap_only_fail: { label: "仅Trap失分", cls: "badge-attr-trap", tip: "Normal 通关但 Trap 失败（纯物理陷阱归因差距）" },
  base_control_fail: { label: "操控瓶颈", cls: "badge-attr-ctrl", tip: "Normal 与 Trap 均未通关（基础双臂操控/长程规划瓶颈）" },
  reverse_gap: { label: "反向失分", cls: "badge-attr-rev", tip: "Trap 通关但 Normal 失败（波动或过度谨慎绕路导致）" },
  trap_only: { label: "待对照", cls: "badge-pillar", tip: "暂无 Normal 对照数据" },
};

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(v) {
  return `${((Number(v) || 0) * 100).toFixed(1)}%`;
}

function pctSigned(v) {
  const n = (Number(v) || 0) * 100;
  return `${n >= 0 ? "+" : ""}${n.toFixed(1)}%`;
}

function pctPm(m, sd, numSeeds) {
  const base = pct(m);
  if ((numSeeds || 0) >= 2 && sd !== undefined && sd !== null) {
    return `${base} <span style="font-size:0.78em;color:var(--text-3);font-weight:600;">±${(sd * 100).toFixed(1)}%</span>`;
  }
  return base;
}

function heatStyle(mps) {
  if (mps >= 0.85) return "background:#d1fae5;color:#065f46;";
  if (mps >= 0.55) return "background:#dbeafe;color:#1e40af;";
  if (mps >= 0.25) return "background:#fef3c7;color:#92400e;";
  return "background:#fee2e2;color:#991b1b;";
}

export function renderDashboard(container, state, callbacks) {
  const { benchmark, agentId, filters, mode } = state;
  const agent = benchmark.agents.find((a) => a.id === agentId) || benchmark.agents[0];
  const hasNormal = Boolean(agent?.normal_stats && agent.normal_stats.total > 0);
  const activeMode = mode === "normal" && hasNormal ? "normal" : "trap";
  const st = activeMode === "normal" ? agent?.normal_stats || {} : agent?.stats || {};
  const tSt = agent?.stats || {};
  const nSt = agent?.normal_stats || {};
  const cf = agent?.counterfactual || {};
  const hasCF = Boolean(cf && cf.paired_episodes > 0);

  // Filter tasks
  const q = (filters.search || "").trim().toLowerCase();
  const filtered = benchmark.tasks.filter((t) => {
    const ag = t.agents[agent.id];
    const modeSolved = activeMode === "normal" ? Boolean(ag?.normal_solved) : Boolean(ag?.solved);
    if (filters.difficulty !== "all" && t.difficulty !== filters.difficulty) return false;
    if (filters.pillar !== "all" && t.pillar !== filters.pillar) return false;
    if (filters.status === "pass" && !modeSolved) return false;
    if (filters.status === "fail" && modeSolved) return false;
    if (filters.attribution && filters.attribution !== "all") {
      if (filters.attribution === "over_caution") {
        if (!ag?.over_caution_flag) return false;
      } else if (ag?.attribution_tag !== filters.attribution) {
        return false;
      }
    }
    if (q) {
      const hay = `${t.task_id} ${t.title_zh} ${t.plain_intro} ${t.pillar_zh} ${(t.key_skills || []).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  // Difficulty breakdown bars
  const diffBarsHtml = benchmark.difficulties
    .map((d) => {
      const ds = st.by_difficulty?.[d.id] || { solved: 0, total: 20, sr: 0, sr_std: 0, mean_mps: 0 };
      const col = DIFF_COLORS[d.id] || "#2563eb";
      const sdText = (st.num_seeds || 0) >= 2 ? ` ±${(ds.sr_std * 100).toFixed(1)}%` : "";
      return `
        <div class="bar-row">
          <span class="badge badge-${d.id}">${esc(d.label_zh)}</span>
          <div class="bar-track" title="实心=通关率 SR ${pct(ds.sr)}${sdText} · 浅色=平均进度 MPS ${ds.mean_mps.toFixed(2)}">
            <div class="bar-fill-mps" style="width:${(ds.mean_mps * 100).toFixed(1)}%;background:${col}"></div>
            <div class="bar-fill-sr" style="width:${(ds.sr * 100).toFixed(1)}%;background:${col}"></div>
          </div>
          <div class="bar-nums"><strong>${ds.solved}/${ds.total}</strong> · MPS ${ds.mean_mps.toFixed(2)}</div>
        </div>
      `;
    })
    .join("");

  // Difficulty x Pillar Matrix
  const pillarHeaders = benchmark.pillars.map((p) => `<th title="${esc(p.label_zh)}">${p.id}</th>`).join("");
  const matrixRows = benchmark.difficulties
    .map((d) => {
      const cells = benchmark.pillars
        .map((p) => {
          const cell = st.matrix?.[d.id]?.[p.id] || { solved: 0, total: 4, mean_mps: 0 };
          return `
            <td>
              <div class="matrix-cell" data-diff="${d.id}" data-pillar="${p.id}" style="${heatStyle(cell.mean_mps)}" title="点击筛选 ${d.id.toUpperCase()} × ${p.label_zh}">
                ${cell.solved}/${cell.total}
                <span class="sub-mps">MPS ${cell.mean_mps.toFixed(2)}</span>
              </div>
            </td>
          `;
        })
        .join("");
      return `<tr><th><span class="badge badge-${d.id}">${d.id.toUpperCase()}</span></th>${cells}</tr>`;
    })
    .join("");

  // Multi-model Trap + Normal + 3-Seed Leaderboard
  const totalN = benchmark.total_tasks || 101;
  const leaderboardHtml = `
    <div class="card card-pad" style="margin-bottom:18px;">
      <h2 class="chart-title">
        <span>多模型横向对比榜单（${totalN} 题 Trap vs. Normal 反事实对照 · 3-Seed 稳定性）</span>
        <span style="font-size:11.5px;color:var(--text-3);font-weight:500;">点击任意模型行切换当前观察对象</span>
      </h2>
      <div style="overflow-x:auto;">
        <table class="matrix-table" style="width:100%;text-align:center;">
          <thead>
            <tr>
              <th style="text-align:left;padding-left:10px;">模型 Agent</th>
              <th>Trap SR (mean±std)</th>
              <th>Normal SR (mean±std)</th>
              <th title="Normal SR − Trap SR，正值越大说明陷阱造成的归因落差越显著">ΔSR 归因差</th>
              <th>Trap / Normal MPS</th>
              <th title="Normal 与 Trap 均通关比例">PCS 双通</th>
              <th title="Normal 通关但 Trap 失败（纯陷阱失分）">仅Trap失分</th>
              <th title="Normal 过度谨慎率 FAR / Normal-Oracle 时间开销比 OCP">过度谨慎 FAR · OCP</th>
              <th title="3-Seed 判定完全一致（全通或全败）的题目比例">3-Seed 一致率</th>
            </tr>
          </thead>
          <tbody>
            ${benchmark.agents
              .map((a) => {
                const ts = a.stats || {};
                const ns = a.normal_stats || {};
                const acf = a.counterfactual || {};
                const isCur = a.id === agent.id;
                const hasN = ns && ns.total > 0;
                const hasC = acf && acf.paired_episodes > 0;
                const stab = ts.stability || {};
                return `
                  <tr class="lb-agent-row" data-agent-id="${esc(a.id)}" style="cursor:pointer;${isCur ? "background:rgba(37,99,235,0.08);font-weight:600;" : ""}">
                    <td style="text-align:left;padding:8px 10px;">
                      <span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${esc(a.accent || "#2563eb")};margin-right:6px;"></span>
                      <strong>${esc(a.name)}</strong>
                      ${isCur ? `<span class="badge badge-pass" style="margin-left:6px;font-size:10px;">当前</span>` : ""}
                      <div style="font-size:10.5px;color:var(--text-3);margin-left:15px;">${ts.num_seeds || 1}s Trap${hasN ? ` · ${ns.num_seeds || 1}s Normal` : ""}</div>
                    </td>
                    <td style="color:${esc(a.accent || "#2563eb")};font-weight:700;">
                      ${pctPm(ts.sr || 0, ts.sr_std, ts.num_seeds)}
                      <div style="font-size:10.5px;color:var(--text-3);font-weight:500;">${ts.solved ?? 0}/${ts.total || totalN}</div>
                    </td>
                    <td style="color:#059669;font-weight:700;">
                      ${hasN ? `${pctPm(ns.sr || 0, ns.sr_std, ns.num_seeds)}<div style="font-size:10.5px;color:var(--text-3);font-weight:500;">${ns.solved ?? 0}/${ns.total || totalN}</div>` : `<span style="color:var(--text-3);">-</span>`}
                    </td>
                    <td style="font-weight:800;color:${hasC && acf.delta_sr > 0 ? "#b45309" : "var(--text-2)"};">
                      ${hasC ? pctSigned(acf.delta_sr) : "-"}
                      ${hasC && (acf.paired_seeds?.length || 0) >= 2 ? `<div style="font-size:10.5px;color:var(--text-3);font-weight:500;">±${(acf.delta_sr_std * 100).toFixed(1)}%</div>` : ""}
                    </td>
                    <td>
                      <strong>${(ts.mean_mps || 0).toFixed(3)}</strong> / <strong style="color:#059669;">${hasN ? (ns.mean_mps || 0).toFixed(3) : "-"}</strong>
                    </td>
                    <td>${hasC ? `<strong>${pct(acf.pcs_rate)}</strong>` : "-"}</td>
                    <td style="color:#b45309;font-weight:700;">${hasC ? pct(acf.trap_only_fail_rate) : "-"}</td>
                    <td>
                      ${hasC ? `<strong>${pct(acf.far_rate)}</strong>${acf.ocp_time_ratio ? ` · ${acf.ocp_time_ratio}×` : ""}` : "-"}
                    </td>
                    <td>
                      ${stab.num_seeds >= 2 ? `<strong>${pct(stab.consistency_rate)}</strong><div style="font-size:10.5px;color:var(--text-3);">${stab.always_pass}通/${stab.inconsistent}波/${stab.always_fail}败</div>` : "-"}
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </div>
    </div>
  `;

  // Counterfactual & 3-Seed Analysis Section
  let cfSectionHtml = "";
  if (hasCF) {
    const qPcs = (cf.pcs_rate || 0) * 100;
    const qTrap = (cf.trap_only_fail_rate || 0) * 100;
    const qCtrl = (cf.base_control_fail_rate || 0) * 100;
    const qRev = (cf.reverse_gap_rate || 0) * 100;

    const diffDualHtml = benchmark.difficulties
      .map((d) => {
        const dc = cf.by_difficulty?.[d.id] || { trap_sr: 0, normal_sr: 0, delta_sr: 0 };
        return `
          <div class="cf-dual-row">
            <span class="badge badge-${d.id}">${esc(d.label_zh)}</span>
            <div class="cf-dual-tracks">
              <div class="cf-track" title="Trap SR ${pct(dc.trap_sr)}">
                <div class="cf-track-fill" style="width:${(dc.trap_sr * 100).toFixed(1)}%;background:#ef4444;"></div>
              </div>
              <div class="cf-track" title="Normal SR ${pct(dc.normal_sr)}">
                <div class="cf-track-fill" style="width:${(dc.normal_sr * 100).toFixed(1)}%;background:#10b981;"></div>
              </div>
            </div>
            <div style="font-family:var(--font-mono);font-size:11px;text-align:right;">
              <span style="color:#dc2626;">T ${pct(dc.trap_sr)}</span> · <span style="color:#059669;">N ${pct(dc.normal_sr)}</span>
              <div style="font-size:10.5px;color:#b45309;font-weight:700;">Δ ${pctSigned(dc.delta_sr)}</div>
            </div>
          </div>
        `;
      })
      .join("");

    const lat = cf.by_normal_type?.latent || {};
    const par = cf.by_normal_type?.parametric || {};
    const tSeedChips = (tSt.by_seed || [])
      .map((s) => `<span class="seed-chip">Trap S${s.seed}: <strong>${s.solved}/${s.total}</strong> (${pct(s.sr)})</span>`)
      .join("");
    const nSeedChips = (nSt.by_seed || [])
      .map((s) => `<span class="seed-chip" style="border-color:#a7f3d0;background:#ecfdf5;">Normal S${s.seed}: <strong>${s.solved}/${s.total}</strong> (${pct(s.sr)})</span>`)
      .join("");
    const stabT = tSt.stability || {};
    const stabN = nSt.stability || {};

    cfSectionHtml = `
      <div class="charts-row" style="margin-bottom:18px;">
        <div class="card card-pad">
          <h2 class="chart-title">
            <span>Trap vs. Normal 反事实四象限归因 &amp; 过度谨慎诊断</span>
            <span style="font-size:11.5px;color:var(--text-3);font-weight:500;">共 ${cf.paired_episodes} 组配对评测（${(cf.paired_seeds || []).length} Seeds）</span>
          </h2>
          <div class="cf-quad-bar">
            <div class="cf-quad-seg" style="width:${qPcs.toFixed(1)}%;background:#059669;" title="双通 PCS">${qPcs >= 9 ? `${qPcs.toFixed(0)}%` : ""}</div>
            <div class="cf-quad-seg" style="width:${qTrap.toFixed(1)}%;background:#d97706;" title="仅 Trap 失分">${qTrap >= 9 ? `${qTrap.toFixed(0)}%` : ""}</div>
            <div class="cf-quad-seg" style="width:${qCtrl.toFixed(1)}%;background:#64748b;" title="操控瓶颈 (双败)">${qCtrl >= 9 ? `${qCtrl.toFixed(0)}%` : ""}</div>
            <div class="cf-quad-seg" style="width:${qRev.toFixed(1)}%;background:#db2777;" title="反向失分">${qRev >= 7 ? `${qRev.toFixed(0)}%` : ""}</div>
          </div>
          <div class="cf-quad-legend">
            <div class="cf-leg-item">
              <span class="cf-leg-label"><span class="cf-swatch" style="background:#059669;"></span>双通 PCS (N✓ &amp; T✓)</span>
              <strong>${pct(cf.pcs_rate)} (${cf.pcs_count})</strong>
            </div>
            <div class="cf-leg-item">
              <span class="cf-leg-label"><span class="cf-swatch" style="background:#d97706;"></span>仅 Trap 失分 (N✓ &amp; T✕)</span>
              <strong style="color:#b45309;">${pct(cf.trap_only_fail_rate)} (${cf.trap_only_fail_count})</strong>
            </div>
            <div class="cf-leg-item">
              <span class="cf-leg-label"><span class="cf-swatch" style="background:#64748b;"></span>基础操控瓶颈 (N✕ &amp; T✕)</span>
              <strong>${pct(cf.base_control_fail_rate)} (${cf.base_control_fail_count})</strong>
            </div>
            <div class="cf-leg-item">
              <span class="cf-leg-label"><span class="cf-swatch" style="background:#db2777;"></span>反向失分 (N✕ &amp; T✓)</span>
              <strong style="color:#be185d;">${pct(cf.reverse_gap_rate)} (${cf.reverse_gap_count})</strong>
            </div>
          </div>
          <div class="cf-mini-grid">
            <div class="cf-mini-box" title="Normal 模式中过度试探/绕路（>2.5× Oracle 耗时且 >25 步，或 Trap 通而 Normal 败）的比例">
              <div class="cf-mini-label">过度谨慎率 (FAR)</div>
              <div class="cf-mini-val" style="color:#c2410c;">${pct(cf.far_rate)}</div>
              <div class="cf-mini-sub">${cf.over_caution_count}/${cf.paired_episodes} 局触发</div>
            </div>
            <div class="cf-mini-box" title="Normal 通关局的平均仿真耗时 / Normal Oracle 耗时">
              <div class="cf-mini-label">耗时开销比 (OCP)</div>
              <div class="cf-mini-val">${cf.ocp_time_ratio ? `${cf.ocp_time_ratio}×` : "-"}</div>
              <div class="cf-mini-sub">vs Normal Oracle</div>
            </div>
            <div class="cf-mini-box" title="双通题目上 Normal 平均步数 / Trap 平均步数">
              <div class="cf-mini-label">双通步数比 (N/T)</div>
              <div class="cf-mini-val">${cf.ocp_call_ratio ? `${cf.ocp_call_ratio}×` : "-"}</div>
              <div class="cf-mini-sub">${cf.pcs_normal_calls ?? "-"} vs ${cf.pcs_trap_calls ?? "-"} 步</div>
            </div>
          </div>
          <div style="margin-top:10px;font-size:11.5px;color:var(--text-3);display:flex;gap:14px;flex-wrap:wrap;">
            <span><strong>Latent 隐式对照</strong>：Trap ${pct(lat.trap_sr)} → Normal ${pct(lat.normal_sr)} (Δ ${pctSigned(lat.delta_sr)})</span>
            <span><strong>Parametric 参数对照</strong>：Trap ${pct(par.trap_sr)} → Normal ${pct(par.normal_sr)} (Δ ${pctSigned(par.delta_sr)})</span>
          </div>
        </div>

        <div class="card card-pad">
          <h2 class="chart-title">
            <span>3-Seed 稳定性 &amp; 按难度 Trap vs. Normal 对比</span>
            <span style="font-size:11.5px;color:var(--text-3);font-weight:500;">红条=Trap · 绿条=Normal</span>
          </h2>
          <div class="seed-summary-row">${tSeedChips}</div>
          <div class="seed-summary-row">${nSeedChips}</div>
          ${
            stabT.num_seeds >= 2
              ? `<div style="font-size:11.5px;color:var(--text-2);margin-bottom:10px;background:var(--surface-soft);padding:6px 10px;border-radius:8px;border:1px solid var(--border);">
                  <strong>Trap 稳定性：</strong>3/3 稳通 <strong>${stabT.always_pass}</strong> · 波动 <strong>${stabT.inconsistent}</strong> · 0/3 稳败 <strong>${stabT.always_fail}</strong>（一致率 ${pct(stabT.consistency_rate)}）
                  ${stabN.num_seeds >= 2 ? `<br/><strong>Normal 稳定性：</strong>3/3 稳通 <strong>${stabN.always_pass}</strong> · 波动 <strong>${stabN.inconsistent}</strong> · 0/3 稳败 <strong>${stabN.always_fail}</strong>（一致率 ${pct(stabN.consistency_rate)}）` : ""}
                </div>`
              : ""
          }
          <div>${diffDualHtml}</div>
        </div>
      </div>
    `;
  }

  // Cards HTML
  const cardsHtml = filtered
    .map((t) => {
      const ag = t.agents[agent.id] || {
        solved: false,
        mps: 0,
        calls: 0,
        max_calls: t.max_calls,
        sim_time_s: 0,
        trap_pass_count: 0,
        trap_total_seeds: 0,
        normal_pass_count: 0,
        normal_total_seeds: 0,
        attribution_tag: "trap_only",
      };
      const curSolved = activeMode === "normal" ? Boolean(ag.normal_solved) : Boolean(ag.solved);
      const curMps = activeMode === "normal" ? ag.normal_mps ?? 0 : ag.mps ?? 0;
      const curCalls = activeMode === "normal" ? ag.normal_calls ?? 0 : ag.calls ?? 0;
      const curTime = activeMode === "normal" ? ag.normal_sim_time_s ?? 0 : ag.sim_time_s ?? 0;
      const mpsPct = Math.round((curMps || 0) * 100);
      const fillCol = curSolved ? "#059669" : curMps >= 0.5 ? "#d97706" : "#dc2626";
      const thumb = t.thumb_url
        ? `<img src="${esc(t.thumb_url)}" alt="${esc(t.task_id)}" loading="lazy" />`
        : `<div class="video-missing">暂无预览图</div>`;
      const oracleTag =
        t.oracle_ready && t.oracle_normal_ready
          ? `<span class="thumb-oracle-tag">▶ Trap + Normal 双演示</span>`
          : t.oracle_ready
            ? `<span class="thumb-oracle-tag">▶ 含标准通关演示</span>`
            : `<span class="thumb-oracle-tag">标准演示录制中</span>`;
      const am = ATTR_META[ag.attribution_tag || "trap_only"] || ATTR_META.trap_only;
      const trapS = ag.trap_total_seeds > 0 ? `T ${ag.trap_pass_count}/${ag.trap_total_seeds}` : "";
      const normS = ag.normal_total_seeds > 0 ? `N ${ag.normal_pass_count}/${ag.normal_total_seeds}` : "";

      return `
        <article class="task-card" data-tid="${esc(t.task_id)}">
          <div class="task-thumb-wrap">
            ${thumb}
            <div class="thumb-overlay-top">
              <span class="badge-id">${esc(t.task_id)}</span>
              <span class="badge ${curSolved ? "badge-pass" : "badge-fail"}">${activeMode === "normal" ? "N " : "T "}${curSolved ? "✓ 通关" : "✕ 失败"}</span>
            </div>
            ${oracleTag}
          </div>
          <div class="task-card-body">
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
              <span class="badge badge-${t.difficulty}">${t.difficulty.toUpperCase()}</span>
              <span class="badge badge-pillar">${esc(t.pillar)} · ${esc(t.pillar_zh)}</span>
              ${hasCF ? `<span class="badge ${am.cls}" title="${esc(am.tip)}">${esc(am.label)}</span>` : `<span class="badge badge-pillar">${t.trap_count} 陷阱</span>`}
              ${ag.over_caution_flag ? `<span class="badge badge-oc" title="Normal 模式触发过度谨慎/绕路标记">过度谨慎</span>` : ""}
            </div>
            <h3 class="task-card-title">${esc(t.title_zh)}</h3>
            <p class="task-card-intro">${esc(t.plain_intro)}</p>
            <div class="task-card-footer">
              <div class="mps-mini-row">
                <span>${activeMode === "normal" ? "Normal" : "Trap"} MPS <strong>${(curMps || 0).toFixed(2)}</strong></span>
                <span>${curCalls}/${ag.max_calls} 步 · ${curTime}s</span>
              </div>
              <div class="mps-mini-bar">
                <div class="mps-mini-fill" style="width:${mpsPct}%;background:${fillCol}"></div>
              </div>
              ${
                trapS || normS
                  ? `<div class="card-cf-row">
                      <span><span class="card-seed-chip">${trapS}</span> ${normS ? `<span class="card-seed-chip" style="background:#ecfdf5;color:#047857;">${normS}</span>` : ""}</span>
                      ${ag.delta_mps !== null && ag.delta_mps !== undefined ? `<span style="font-family:var(--font-mono);color:${ag.delta_mps > 0 ? "#b45309" : "var(--text-3)"};">ΔMPS ${ag.delta_mps >= 0 ? "+" : ""}${ag.delta_mps.toFixed(2)}</span>` : ""}
                    </div>`
                  : ""
              }
            </div>
          </div>
        </article>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="hero-banner">
      <div>
        <h1 class="hero-title">${esc(agent.name)} · ${totalN} 题 Trap &amp; Normal 反事实对照总览</h1>
        <p class="hero-desc">${esc(agent.description || benchmark.subtitle_zh)} 支持在 <strong>Trap 陷阱主评测</strong> 与 <strong>Normal 反事实对照</strong> 之间一键切换，查看 3-Seed（seed=0,1,2）稳定性、四象限归因与 15 fps PathTracing 双视角视频。</p>
      </div>
      <div style="display:flex;flex-direction:column;align-items:flex-end;gap:10px;">
        <div class="mode-switch" id="dash-mode-switch">
          <button class="mode-btn ${activeMode === "trap" ? "active" : ""}" data-mode="trap">🪤 Trap 陷阱主评测 (${pct(tSt.sr || 0)})</button>
          <button class="mode-btn mode-normal ${activeMode === "normal" ? "active" : ""}" data-mode="normal" ${hasNormal ? "" : "disabled title='Normal 对照数据生成中'"}>🟢 Normal 反事实对照 (${hasNormal ? pct(nSt.sr || 0) : "待更新"})</button>
        </div>
        <div class="agent-meta-chips">
          <span class="meta-chip">Seeds：<strong>${(st.seeds || [0]).join(", ")}</strong></span>
          <span class="meta-chip">Trap 演示：<strong>${benchmark.oracle_ready_count}/${totalN}</strong></span>
          <span class="meta-chip">Normal 演示：<strong>${benchmark.oracle_normal_ready_count ?? 0}/${totalN}</strong></span>
          <span class="meta-chip">更新日期：<strong>${esc(agent.eval_date || "-")}</strong></span>
        </div>
      </div>
    </div>

    ${leaderboardHtml}

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">${activeMode === "normal" ? "Normal 对照" : "Trap 陷阱"} 通关率 (SR)</div>
        <div class="kpi-val" style="color:${activeMode === "normal" ? "#059669" : agent.accent || "#2563eb"}">${pctPm(st.sr || 0, st.sr_std, st.num_seeds)}</div>
        <div class="kpi-sub">均通过 ${st.solved ?? 0} / ${st.total || totalN} 题（${st.num_seeds || 1} Seeds）</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">平均里程碑得分 (MPS)</div>
        <div class="kpi-val">${(st.mean_mps || 0).toFixed(3)}${(st.num_seeds || 0) >= 2 ? `<span style="font-size:13px;color:var(--text-3);font-weight:600;"> ±${(st.mps_std || 0).toFixed(3)}</span>` : ""}</div>
        <div class="kpi-sub">满分 1.000 · 含部分进展</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Trap–Normal 归因差 (ΔSR)</div>
        <div class="kpi-val" style="color:${hasCF && cf.delta_sr > 0 ? "#b45309" : "var(--text)"}">${hasCF ? pctSigned(cf.delta_sr) : "-"}</div>
        <div class="kpi-sub">${hasCF ? `Normal ${pct(cf.normal_sr)} − Trap ${pct(cf.trap_sr)}` : "等待 Normal 配对"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">过度谨慎率 (FAR)</div>
        <div class="kpi-val" style="color:#c2410c;">${hasCF ? pct(cf.far_rate) : "-"}</div>
        <div class="kpi-sub">${hasCF ? `耗时比 OCP ${cf.ocp_time_ratio ?? "-"}×` : "Normal 误报/冗余探测"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">平均工具调用步数</div>
        <div class="kpi-val">${st.mean_calls ?? "-"}</div>
        <div class="kpi-sub">反思延迟 ADL ${st.mean_adl !== null && st.mean_adl !== undefined ? `${st.mean_adl} 步` : "-"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">死循环卡死率 (SLR)</div>
        <div class="kpi-val" style="color:#059669">${pct(st.slr_rate || 0)}</div>
        <div class="kpi-sub">因果修复 CRR ${st.crr_rate !== null && st.crr_rate !== undefined ? pct(st.crr_rate) : "-"}</div>
      </div>
    </div>

    ${cfSectionHtml}

    <div class="charts-row">
      <div class="card card-pad">
        <h2 class="chart-title">
          <span>${activeMode === "normal" ? "Normal 对照" : "Trap 陷阱"} · 按难度梯度通关率 &amp; MPS 分布</span>
          <span style="font-size:11.5px;color:var(--text-3);font-weight:500;">深色条 = SR · 浅色条 = MPS</span>
        </h2>
        <div class="bar-list">${diffBarsHtml}</div>
      </div>
      <div class="card card-pad">
        <h2 class="chart-title">
          <span>${activeMode === "normal" ? "Normal 对照" : "Trap 陷阱"} · 难度 × 五大物理支柱热力矩阵</span>
          <span style="font-size:11.5px;color:var(--text-3);font-weight:500;">点击格子快速筛选</span>
        </h2>
        <table class="matrix-table">
          <thead><tr><th>难度 \\ 支柱</th>${pillarHeaders}</tr></thead>
          <tbody>${matrixRows}</tbody>
        </table>
      </div>
    </div>

    <div class="filter-bar">
      <div class="filter-group" id="dash-diff-pills">
        ${["all", "easy", "medium", "hard", "pro"]
          .map(
            (d) =>
              `<button class="pill-btn ${filters.difficulty === d ? "active" : ""}" data-diff="${d}">${d === "all" ? `全部 (${totalN})` : DIFF_LABELS[d]}</button>`
          )
          .join("")}
      </div>
      <div class="filter-group">
        <select class="filter-select" id="dash-pillar-select" aria-label="按支柱筛选">
          <option value="all" ${filters.pillar === "all" ? "selected" : ""}>全部五大支柱</option>
          ${benchmark.pillars
            .map(
              (p) =>
                `<option value="${p.id}" ${filters.pillar === p.id ? "selected" : ""}>${p.id} · ${esc(p.label_zh)}</option>`
            )
            .join("")}
        </select>
        <select class="filter-select" id="dash-status-select" aria-label="按结果筛选">
          <option value="all" ${filters.status === "all" ? "selected" : ""}>全部结果 (Seed 0)</option>
          <option value="pass" ${filters.status === "pass" ? "selected" : ""}>${activeMode === "normal" ? "Normal" : "Trap"} 通关</option>
          <option value="fail" ${filters.status === "fail" ? "selected" : ""}>${activeMode === "normal" ? "Normal" : "Trap"} 失败</option>
        </select>
        ${
          hasCF
            ? `<select class="filter-select" id="dash-attr-select" aria-label="按反事实归因筛选">
                <option value="all" ${filters.attribution === "all" ? "selected" : ""}>全部归因象限</option>
                <option value="trap_only_fail" ${filters.attribution === "trap_only_fail" ? "selected" : ""}>仅 Trap 失分（纯陷阱差距）</option>
                <option value="pcs" ${filters.attribution === "pcs" ? "selected" : ""}>双通 PCS</option>
                <option value="base_control_fail" ${filters.attribution === "base_control_fail" ? "selected" : ""}>基础操控瓶颈（双败）</option>
                <option value="reverse_gap" ${filters.attribution === "reverse_gap" ? "selected" : ""}>反向失分（Trap通/Normal败）</option>
                <option value="over_caution" ${filters.attribution === "over_caution" ? "selected" : ""}>过度谨慎标记</option>
              </select>`
            : ""
        }
        <input type="search" class="search-input" id="dash-search-input" placeholder="搜索题号 / 标题 / 关键词..." value="${esc(filters.search || "")}" />
        <span style="font-size:12px;color:var(--text-3);font-weight:600;">显示 ${filtered.length} 题</span>
      </div>
    </div>

    <div class="task-grid" id="dash-task-grid">
      ${cardsHtml || `<div class="card card-pad" style="grid-column:1/-1;text-align:center;color:var(--text-3);">当前筛选条件下没有匹配的任务，请调整筛选条件。</div>`}
    </div>
  `;

  // Bind events
  container.querySelectorAll("#dash-mode-switch button:not([disabled])").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onModeChange?.(btn.dataset.mode));
  });
  container.querySelectorAll("#dash-diff-pills button").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onFilterChange({ difficulty: btn.dataset.diff }));
  });
  container.querySelector("#dash-pillar-select")?.addEventListener("change", (e) => {
    callbacks.onFilterChange({ pillar: e.target.value });
  });
  container.querySelector("#dash-status-select")?.addEventListener("change", (e) => {
    callbacks.onFilterChange({ status: e.target.value });
  });
  container.querySelector("#dash-attr-select")?.addEventListener("change", (e) => {
    callbacks.onFilterChange({ attribution: e.target.value });
  });
  container.querySelector("#dash-search-input")?.addEventListener("input", (e) => {
    callbacks.onFilterChange({ search: e.target.value });
  });
  container.querySelectorAll(".matrix-cell").forEach((cell) => {
    cell.addEventListener("click", () => {
      callbacks.onFilterChange({ difficulty: cell.dataset.diff, pillar: cell.dataset.pillar });
    });
  });
  container.querySelectorAll(".task-card").forEach((card) => {
    card.addEventListener("click", () => callbacks.onOpenTask(card.dataset.tid));
  });
  container.querySelectorAll(".lb-agent-row").forEach((row) => {
    row.addEventListener("click", () => {
      if (callbacks.onSelectAgent) callbacks.onSelectAgent(row.dataset.agentId);
    });
  });
}
