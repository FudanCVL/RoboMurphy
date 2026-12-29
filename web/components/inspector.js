/**
 * Task Inspector View:
 *  - Left quick-jump sidebar (filterable by difficulty, shows Trap & Normal pass indicators)
 *  - Mode Toggle (Trap 陷阱 vs Normal 反事实对照) + Seed Switcher (Seed 0 / 1 / 2)
 *  - Counterfactual Attribution Strip (Trap x/3 vs Normal y/3, ΔMPS, Over-Caution)
 *  - Plain-language Chinese task description ("说人话"), traps, ideal step-by-step flow
 *  - Prominent Diagnosis Box (Failure Reason / Success Highlight)
 *  - Dual 15fps PathTracing video showcase (Agent + Mode-matched Oracle)
 *  - Real-time Synchronized Chinese Agent Thought Timeline + Raw Call Log
 */

const ATTR_LABELS = {
  pcs: { label: "双通 PCS", cls: "badge-attr-pcs" },
  trap_only_fail: { label: "仅 Trap 失分（纯陷阱归因）", cls: "badge-attr-trap" },
  base_control_fail: { label: "基础操控瓶颈（双败）", cls: "badge-attr-ctrl" },
  reverse_gap: { label: "反向失分（波动/过度谨慎）", cls: "badge-attr-rev" },
  trap_only: { label: "仅 Trap 数据", cls: "badge-pillar" },
};

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = (s % 60).toFixed(1).padStart(4, "0");
  return m > 0 ? `${m}:${r}` : `${s.toFixed(1)}s`;
}

export function renderInspector(container, state, taskDetail, callbacks) {
  const { benchmark, agentId, sidebarDiff, videoLayout, playbackRate, mode, seed } = state;
  const agent = benchmark.agents.find((a) => a.id === agentId) || benchmark.agents[0];
  const agEntry = taskDetail.agents?.[agent.id];

  const trapSeeds = agEntry?.trap_seeds || (agEntry ? [agEntry] : []);
  const normSeeds = agEntry?.normal_seeds || (agEntry?.normal ? [agEntry.normal] : []);
  const hasNormalEp = normSeeds.length > 0 || Boolean(taskDetail.oracle_normal?.ready);
  const activeMode = mode === "normal" && hasNormalEp ? "normal" : "trap";
  const activeSeeds = activeMode === "normal" ? normSeeds : trapSeeds;
  const ep =
    activeSeeds.find((x) => Number(x.seed) === Number(seed)) ||
    activeSeeds.find((x) => Number(x.seed) === 0) ||
    activeSeeds[0] ||
    null;
  const activeSeedNum = ep ? Number(ep.seed) : Number(seed) || 0;
  const s3 = agEntry?.summary_3s || {};

  // Sidebar tasks filtered by sidebarDiff
  const sideTasks = benchmark.tasks.filter((t) => sidebarDiff === "all" || t.difficulty === sidebarDiff);
  const allIds = benchmark.tasks.map((t) => t.task_id);
  const curIdx = allIds.indexOf(taskDetail.task_id);
  const prevId = curIdx > 0 ? allIds[curIdx - 1] : null;
  const nextId = curIdx >= 0 && curIdx < allIds.length - 1 ? allIds[curIdx + 1] : null;

  const sidebarHtml = sideTasks
    .map((t) => {
      const ag = t.agents[agent.id];
      const solvedCur = activeMode === "normal" ? ag?.normal_solved : ag?.solved;
      const mpsCur = activeMode === "normal" ? ag?.normal_mps : ag?.mps;
      const active = t.task_id === taskDetail.task_id ? "active" : "";
      return `
        <div class="sidebar-item ${active}" data-tid="${esc(t.task_id)}">
          <div class="sidebar-item-left">
            <span class="status-dot ${solvedCur ? "pass" : "fail"}" title="${activeMode === "normal" ? "Normal" : "Trap"}: ${solvedCur ? "通关" : "失败"}"></span>
            <code style="padding:1px 5px;font-size:11px;">${esc(t.task_id)}</code>
            <span class="sidebar-item-name" title="${esc(t.title_zh)}">${esc(t.title_zh)}</span>
          </div>
          <span style="font-family:var(--font-mono);font-size:11px;color:var(--text-3);">${(mpsCur ?? 0).toFixed(2)}</span>
        </div>
      `;
    })
    .join("");

  // Seed switcher pills (Seed 0 / 1 / 2)
  const seedButtonsHtml = [0, 1, 2]
    .map((sNum) => {
      const rec = activeSeeds.find((x) => Number(x.seed) === sNum);
      const isAct = rec && Number(rec.seed) === activeSeedNum;
      if (!rec) {
        return `<button class="seed-pill disabled" disabled title="Seed ${sNum} 暂无数据">S${sNum}</button>`;
      }
      return `<button class="seed-pill ${isAct ? "active" : ""}" data-seed="${sNum}" title="Seed ${sNum}: ${rec.solved ? "通关" : "失败"} · MPS ${rec.mps.toFixed(2)} · ${rec.calls}步">
        <span class="seed-dot ${rec.solved ? "pass" : "fail"}"></span>S${sNum}
      </button>`;
    })
    .join("");

  // Counterfactual strip
  const attrMeta = ATTR_LABELS[s3.attribution_tag || "trap_only"] || ATTR_LABELS.trap_only;
  const cfStripHtml =
    s3.trap_total_seeds > 0 || s3.normal_total_seeds > 0
      ? `
      <div class="cf-strip">
        <div class="cf-strip-group">
          <strong>反事实 3-Seed 对照：</strong>
          <span class="badge ${s3.trap_pass_count > 0 ? "badge-pass" : "badge-fail"}">Trap ${s3.trap_pass_count ?? 0}/${s3.trap_total_seeds ?? 0} · 均MPS ${(s3.trap_mps_mean ?? 0).toFixed(2)}</span>
          <span style="color:var(--text-3);">vs</span>
          <span class="badge ${s3.normal_pass_count > 0 ? "badge-pass" : "badge-fail"}">Normal ${s3.normal_pass_count ?? 0}/${s3.normal_total_seeds ?? 0} · 均MPS ${(s3.normal_mps_mean ?? 0).toFixed(2)}</span>
          ${
            s3.delta_mps !== null && s3.delta_mps !== undefined
              ? `<span style="font-family:var(--font-mono);font-weight:700;color:${s3.delta_mps > 0 ? "#b45309" : "var(--text-2)"};">ΔMPS ${s3.delta_mps >= 0 ? "+" : ""}${s3.delta_mps.toFixed(2)}</span>`
              : ""
          }
        </div>
        <div class="cf-strip-group">
          <span class="badge badge-pillar">对照类型：${taskDetail.normal_type === "parametric" ? "Parametric 参数可解" : "Latent 隐式无陷阱"}</span>
          <span class="badge ${attrMeta.cls}">${esc(attrMeta.label)}</span>
          ${s3.over_caution_flag ? `<span class="badge badge-oc">⚠️ Normal 过度谨慎</span>` : ""}
        </div>
      </div>
    `
      : "";

  // Diagnosis box (Failure reason OR Success highlight)
  const modeLabelZh = activeMode === "normal" ? "Normal 对照" : "Trap 陷阱";
  let diagnosisHtml = "";
  if (ep) {
    if (!ep.solved) {
      diagnosisHtml = `
        <div class="diagnosis-box fail">
          <div class="diagnosis-icon">⚠️</div>
          <div>
            <div class="diagnosis-title">失败原因诊断（${esc(agent.name)} · ${modeLabelZh} · Seed ${activeSeedNum} · MPS ${ep.mps.toFixed(2)} · 止步于第 ${ep.calls}/${ep.max_calls} 步）</div>
            <p class="diagnosis-text">${esc(ep.failure_reason_zh || (activeSeedNum > 0 ? "中文逐段分析默认生成于 Seed 0；可结合下方视频与原始工具调用日志定位本 Seed 的具体卡点。" : "未在步数预算内完成全部物理里程碑，请结合下方实时思考时间线与视频定位卡点。"))}</p>
            ${ep.agent_final_msg ? `<div class="agent-quote"><strong>Agent 自述收尾：</strong>${esc(ep.agent_final_msg)}</div>` : ""}
          </div>
        </div>
      `;
    } else {
      diagnosisHtml = `
        <div class="diagnosis-box pass">
          <div class="diagnosis-icon">✅</div>
          <div>
            <div class="diagnosis-title">通关亮点总结（${esc(agent.name)} · ${modeLabelZh} · Seed ${activeSeedNum} · 满分 MPS 1.00 · 用时 ${ep.calls}/${ep.max_calls} 步）</div>
            <p class="diagnosis-text">${esc(ep.success_highlight_zh || ep.summary_zh || (activeSeedNum > 0 ? "本 Seed 已成功完成全部物理里程碑并通关（详细中文分段分析见 Seed 0）。" : "已成功达成任务目标。"))}</p>
            ${ep.agent_final_msg ? `<div class="agent-quote"><strong>Agent 自述收尾：</strong>${esc(ep.agent_final_msg)}</div>` : ""}
          </div>
        </div>
      `;
    }
  }

  // Speed buttons helper
  const speedBtns = (target) =>
    [0.5, 1, 2, 5]
      .map(
        (spd) =>
          `<button class="speed-btn ${playbackRate === spd ? "active" : ""}" data-speed-target="${target}" data-rate="${spd}">${spd}×</button>`
      )
      .join("");

  const cacheVer = encodeURIComponent(
    String(state.benchmark?.generated_at || "1.0.0").replace(/[^a-zA-Z0-9._-]/g, "")
  );
  const withVer = (u) => {
    if (!u) return "";
    if (/[?&]v=/.test(u)) return u;
    return `${u}${u.includes("?") ? "&" : "?"}v=${cacheVer}`;
  };

  const oracle = (activeMode === "normal" ? taskDetail.oracle_normal : taskDetail.oracle) || {};
  const oracleVideoHtml = `
    <div class="video-card" id="oracle-video-card">
      <div class="video-card-head">
        <div class="video-card-title">
          <span>🤖 ${activeMode === "normal" ? "Normal 对照标准演示" : "Trap 陷阱标准通关演示"}（14-DoF 自动化控制）</span>
          ${oracle.ready ? `<span class="badge badge-pass">✓ ${oracle.sim_time_s}s · ${oracle.fps}fps</span>` : `<span class="badge badge-pillar">准备中</span>`}
        </div>
        <div class="speed-group">
          <span style="font-size:11px;color:var(--text-3);margin-right:2px;">倍速</span>
          ${speedBtns("oracle")}
        </div>
      </div>
      <div class="video-stage">
        ${
          oracle.ready && oracle.video_url
            ? `<video id="oracle-video" controls preload="auto" playsinline src="${esc(withVer(oracle.video_url))}"></video>`
            : `<div class="video-missing">该模式的自动化 14-DoF 演示视频尚未生成。</div>`
        }
      </div>
    </div>
  `;

  const msJumpChips = (ep?.milestone_events || [])
    .map(
      (ev) =>
        `<button class="ms-jump-chip" data-seek="${ev.t}" title="跳转到第 ${ev.call} 步（${fmtSec(ev.t)}）">⚡ ${esc(ev.milestone)} @ ${fmtSec(ev.t)}</button>`
    )
    .join("");

  const agentVideoHtml = `
    <div class="video-card" id="agent-video-card">
      <div class="video-card-head">
        <div class="video-card-title">
          <span>🎬 ${esc(agent.name)} · ${modeLabelZh} · Seed ${activeSeedNum}</span>
          ${ep ? `<span class="badge ${ep.solved ? "badge-pass" : "badge-fail"}">${ep.solved ? "✓ 通关" : "✕ 失败"} · ${ep.sim_time_s}s · ${ep.fps}fps</span>` : ""}
        </div>
        <div class="speed-group">
          <span style="font-size:11px;color:var(--text-3);margin-right:2px;">倍速</span>
          ${speedBtns("agent")}
        </div>
      </div>
      <div class="video-stage">
        ${
          ep?.video_url
            ? `<video id="agent-video" controls preload="auto" playsinline src="${esc(withVer(ep.video_url))}"></video>`
            : `<div class="video-missing">未找到该模式/Seed 的测评视频。</div>`
        }
      </div>
      ${
        msJumpChips
          ? `<div class="milestone-strip"><span class="milestone-strip-label">关键节点直达：</span>${msJumpChips}</div>`
          : ""
      }
    </div>
  `;

  const segments = ep?.segments || [];
  const thoughtItemsHtml = segments
    .map(
      (seg, idx) => `
      <div class="thought-item ${idx === 0 ? "active" : ""}" data-seg-idx="${idx}" data-t-start="${seg.t_start}" data-t-end="${seg.t_end}">
        <div class="thought-item-top">
          <span class="thought-time">⏱ ${fmtSec(seg.t_start)} – ${fmtSec(seg.t_end)}</span>
          <span class="thought-calls">第 ${seg.c_start}–${seg.c_end} 步 · MPS ${seg.mps_after !== null && seg.mps_after !== undefined ? Number(seg.mps_after).toFixed(2) : "-"}</span>
        </div>
        <h4 class="thought-title">${esc(seg.title_zh)}</h4>
        <p class="thought-desc">${esc(seg.thought_zh)}</p>
        <div class="thought-badges">
          ${(seg.unlocked || []).map((m) => `<span class="ms-pill">✓ 解锁 ${esc(m)}</span>`).join("")}
          ${seg.tools_summary ? `<span class="tool-pill">${esc(seg.tools_summary)}</span>` : ""}
        </div>
      </div>
    `
    )
    .join("");

  const m = ep?.metrics || {};
  const milestoneChecksHtml = Object.entries(ep?.milestones || {})
    .map(
      ([k, val]) =>
        `<span class="ms-check ${val ? "done" : "miss"}">${val ? "✓" : "○"} ${esc(k)}</span>`
    )
    .join("");

  const diagText = ep?.diagnostics ? JSON.stringify(ep.diagnostics) : "{}";

  const rawRowsHtml = (ep?.raw_calls || [])
    .map(
      (c) => `
      <tr data-seek="${c.t}">
        <td>#${c.call}</td>
        <td>${fmtSec(c.t)}</td>
        <td><strong>${esc(c.tool)}</strong></td>
        <td>${c.mps !== null && c.mps !== undefined ? Number(c.mps).toFixed(2) : "-"}</td>
        <td>${(c.unlocked || []).map((u) => `<span class="ms-pill">${esc(u)}</span>`).join(" ")}</td>
        <td style="max-width:420px;overflow:hidden;text-overflow:ellipsis;" title="${esc(c.args)}">${esc(c.args)}</td>
      </tr>
    `
    )
    .join("");

  container.innerHTML = `
    <div class="inspector-topbar">
      <div class="inspector-nav-left">
        <button class="ghost-btn" id="btn-back-dashboard">← 返回 ${benchmark.total_tasks || allIds.length} 题总览</button>
        <div class="inspector-task-jump">
          <button class="ghost-btn" id="btn-prev-task" ${prevId ? "" : "disabled"}>‹ 上一题 ${prevId || ""}</button>
          <button class="ghost-btn" id="btn-next-task" ${nextId ? "" : "disabled"}>下一题 ${nextId || ""} ›</button>
        </div>
        <div class="mode-switch" id="insp-mode-switch">
          <button class="mode-btn ${activeMode === "trap" ? "active" : ""}" data-mode="trap">🪤 Trap 陷阱</button>
          <button class="mode-btn mode-normal ${activeMode === "normal" ? "active" : ""}" data-mode="normal" ${hasNormalEp ? "" : "disabled"}>🟢 Normal 对照</button>
        </div>
        <div class="seed-pills" id="insp-seed-pills" title="切换 3-Seed 独立重复实验">
          <span style="font-size:11px;color:var(--text-3);font-weight:700;padding:0 4px;">Seed</span>
          ${seedButtonsHtml}
        </div>
      </div>
      <div class="layout-toggle" id="video-layout-toggle">
        <button data-layout="stacked" class="${videoLayout === "stacked" ? "active" : ""}">上下排布</button>
        <button data-layout="side-by-side" class="${videoLayout === "side-by-side" ? "active" : ""}">并排对比</button>
      </div>
    </div>

    <div class="inspector-shell">
      <aside class="card task-sidebar">
        <div class="sidebar-head">
          <div style="font-size:12px;font-weight:700;color:var(--text-2);">快速切题（${sideTasks.length}）</div>
          <div class="sidebar-diff-pills" id="sidebar-diff-pills">
            ${["all", "easy", "medium", "hard", "pro"]
              .map(
                (d) =>
                  `<button class="mini-pill ${sidebarDiff === d ? "active" : ""}" data-diff="${d}">${d === "all" ? "全" : d[0].toUpperCase()}</button>`
              )
              .join("")}
          </div>
        </div>
        <div class="sidebar-list" id="sidebar-task-list">${sidebarHtml}</div>
      </aside>

      <div class="inspector-main">
        <section class="card card-pad">
          <div class="task-header-row">
            <div>
              <h1 class="task-main-title">
                <span class="badge-id">${esc(taskDetail.task_id)}</span>
                <span>${esc(taskDetail.title_zh)}</span>
                <span class="badge badge-${taskDetail.difficulty}">${esc(taskDetail.difficulty_zh)}</span>
                <span class="badge badge-pillar">${esc(taskDetail.pillar)} · ${esc(taskDetail.pillar_zh)}</span>
                <span class="badge badge-pillar">${activeMode === "normal" ? "Normal 无陷阱对照" : `${taskDetail.trap_count} 重陷阱`}</span>
              </h1>
            </div>
            ${ep ? `<span class="badge ${ep.solved ? "badge-pass" : "badge-fail"}" style="font-size:13px;padding:4px 12px;">${modeLabelZh} S${activeSeedNum} · ${ep.solved ? "✓ 通关 · MPS 1.00" : `✕ 未通关 · MPS ${ep.mps.toFixed(2)}`}</span>` : ""}
          </div>

          ${cfStripHtml}

          <div class="plain-intro-box" style="margin-top:12px;">
            <div class="plain-intro-tag">说人话 · 这个任务在干啥？</div>
            <div>${esc(taskDetail.plain_intro)}</div>
          </div>

          <div class="explainer-grid">
            <div class="sub-panel">
              <h4>🪤 Trap 模式暗藏的物理陷阱（${(taskDetail.traps || []).length}）${activeMode === "normal" ? ` <span class="badge badge-pass" style="font-size:10px;">Normal 已移除/直通</span>` : ""}</h4>
              <ul class="trap-list">
                ${(taskDetail.traps || []).map((tr) => `<li>${esc(tr)}</li>`).join("")}
              </ul>
            </div>
            <div class="sub-panel">
              <h4>🧭 正确通关标准流程（对应标准演示视频）</h4>
              <ol class="flow-list">
                ${(taskDetail.ideal_flow || []).map((st) => `<li>${esc(st)}</li>`).join("")}
              </ol>
            </div>
          </div>
          <div class="orig-instr"><strong>给 Agent 的原始任务指令：</strong>「${esc(taskDetail.instruction)}」 · 官方预算：<code>${taskDetail.max_calls}</code> 次工具调用</div>
        </section>

        ${diagnosisHtml}

        <section class="video-and-thought-grid">
          <div class="dual-video-stack ${videoLayout === "side-by-side" ? "side-by-side" : ""}">
            ${agentVideoHtml}
            ${oracleVideoHtml}
          </div>

          <aside class="thought-panel">
            <div class="thought-head">
              <h3>🧠 Agent 实时中文思考（${modeLabelZh} S${activeSeedNum}）</h3>
              <span class="thought-clock" id="thought-sync-clock">0.0s</span>
            </div>
            <div class="thought-list" id="thought-timeline-list">
              ${thoughtItemsHtml || `<div style="padding:20px;color:var(--text-3);text-align:center;">${activeSeedNum > 0 ? "中文逐段思考时间线仅生成于 Seed 0；点击上方 S0 查看详细中文分析，或展开下方原始工具调用日志。" : "暂无思考时间线数据。"}</div>`}
            </div>
          </aside>
        </section>

        ${
          ep
            ? `
        <section class="card card-pad">
          <h3 style="margin:0 0 12px;font-size:14.5px;font-weight:800;">📊 测评指标得分详情（${esc(agent.name)} · ${modeLabelZh} · Seed ${activeSeedNum}）</h3>
          <div class="metrics-grid">
            <div class="metric-box">
              <div class="m-label">通关判定 (SR)</div>
              <div class="m-val" style="color:${ep.solved ? "var(--pass)" : "var(--fail)"}">${ep.solved ? "1.0 (PASS)" : "0.0 (FAIL)"}</div>
            </div>
            <div class="metric-box">
              <div class="m-label">进度得分 (MPS)</div>
              <div class="m-val">${ep.mps.toFixed(2)}</div>
            </div>
            <div class="metric-box">
              <div class="m-label">调用步数 / 预算</div>
              <div class="m-val">${ep.calls} / ${ep.max_calls}</div>
            </div>
            <div class="metric-box">
              <div class="m-label">反思延迟 (ADL)</div>
              <div class="m-val">${m.ADL_steps !== null && m.ADL_steps !== undefined ? `${m.ADL_steps} 步` : "-"}</div>
            </div>
            <div class="metric-box">
              <div class="m-label">死循环标记 (SLR)</div>
              <div class="m-val">${m.SLR_flag ? "触发" : "0.0"}</div>
            </div>
            <div class="metric-box">
              <div class="m-label">因果修复 (CRR)</div>
              <div class="m-val">${m.CRR_eligible ? (m.CRR_success ? "✓ 修复" : "✕ 未修") : "未触发"}</div>
            </div>
          </div>
          <div style="margin-bottom:10px;">
            <div style="font-size:12px;font-weight:700;color:var(--text-3);margin-bottom:6px;">里程碑达成情况：</div>
            <div class="milestone-checks">${milestoneChecksHtml}</div>
          </div>
          <div style="font-size:12px;color:var(--text-3);">
            <strong>终态物理诊断：</strong><code>${esc(diagText)}</code>
          </div>
        </section>

        <details class="raw-drawer">
          <summary>🔍 展开原始工具调用日志（${modeLabelZh} S${activeSeedNum} · 共 ${ep.raw_calls?.length || 0} 步 · 点击任意行跳转视频）</summary>
          <div class="raw-table-wrap">
            <table class="raw-table">
              <thead><tr><th>步数</th><th>时间</th><th>工具</th><th>MPS</th><th>解锁节点</th><th>参数摘要</th></tr></thead>
              <tbody>${rawRowsHtml}</tbody>
            </table>
          </div>
        </details>
        `
            : ""
        }
      </div>
    </div>
  `;

  // Wire Interactions
  container.querySelector("#btn-back-dashboard")?.addEventListener("click", () => callbacks.onBackDashboard());
  if (prevId) container.querySelector("#btn-prev-task")?.addEventListener("click", () => callbacks.onOpenTask(prevId));
  if (nextId) container.querySelector("#btn-next-task")?.addEventListener("click", () => callbacks.onOpenTask(nextId));

  container.querySelectorAll("#insp-mode-switch button:not([disabled])").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onModeChange?.(btn.dataset.mode));
  });
  container.querySelectorAll("#insp-seed-pills button:not([disabled])").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onSeedChange?.(Number(btn.dataset.seed)));
  });

  container.querySelectorAll("#sidebar-diff-pills button").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onSidebarDiffChange(btn.dataset.diff));
  });
  container.querySelectorAll("#sidebar-task-list .sidebar-item").forEach((el) => {
    el.addEventListener("click", () => callbacks.onOpenTask(el.dataset.tid));
  });
  container.querySelectorAll("#video-layout-toggle button").forEach((btn) => {
    btn.addEventListener("click", () => callbacks.onLayoutChange(btn.dataset.layout));
  });

  const agentVideo = container.querySelector("#agent-video");
  const oracleVideo = container.querySelector("#oracle-video");
  const syncClock = container.querySelector("#thought-sync-clock");
  const thoughtItems = Array.from(container.querySelectorAll("#thought-timeline-list .thought-item"));

  const applyRate = (target, rate) => {
    const v = target === "oracle" ? oracleVideo : agentVideo;
    if (v) v.playbackRate = rate;
    container.querySelectorAll(`.speed-btn[data-speed-target="${target}"]`).forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.rate) === rate);
    });
    callbacks.onRateChange(rate);
  };

  if (agentVideo) agentVideo.playbackRate = playbackRate;
  if (oracleVideo) oracleVideo.playbackRate = playbackRate;

  container.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyRate(btn.dataset.speedTarget, Number(btn.dataset.rate)));
  });

  let lastActiveIdx = 0;
  const highlightForTime = (t) => {
    if (syncClock) syncClock.textContent = fmtSec(t);
    if (!thoughtItems.length) return;
    let matchIdx = thoughtItems.length - 1;
    for (let i = 0; i < thoughtItems.length; i++) {
      const ts = Number(thoughtItems[i].dataset.tStart);
      const te = Number(thoughtItems[i].dataset.tEnd);
      if (t >= ts && t <= te + 0.05) {
        matchIdx = i;
        break;
      }
      if (t < ts) {
        matchIdx = Math.max(0, i - 1);
        break;
      }
    }
    if (matchIdx !== lastActiveIdx) {
      lastActiveIdx = matchIdx;
      thoughtItems.forEach((el, i) => el.classList.toggle("active", i === matchIdx));
      const activeEl = thoughtItems[matchIdx];
      const list = container.querySelector("#thought-timeline-list");
      if (activeEl && list) {
        const top = activeEl.offsetTop - list.offsetTop - list.clientHeight * 0.25;
        list.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
      }
    }
  };

  if (agentVideo) {
    agentVideo.addEventListener("timeupdate", () => highlightForTime(agentVideo.currentTime));
    agentVideo.addEventListener("seeked", () => highlightForTime(agentVideo.currentTime));
  }

  thoughtItems.forEach((el) => {
    el.addEventListener("click", () => {
      const t = Number(el.dataset.tStart) || 0;
      if (agentVideo) {
        agentVideo.currentTime = t;
        agentVideo.play().catch(() => {});
        highlightForTime(t);
      }
    });
  });

  container.querySelectorAll("[data-seek]").forEach((el) => {
    el.addEventListener("click", () => {
      const t = Number(el.dataset.seek) || 0;
      if (agentVideo) {
        agentVideo.currentTime = t;
        agentVideo.play().catch(() => {});
        highlightForTime(t);
      }
    });
  });

  container.querySelector("#sidebar-task-list .sidebar-item.active")?.scrollIntoView({ block: "nearest" });
}
