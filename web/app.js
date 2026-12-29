/**
 * RoboMurphy Web App Root Controller (Zero-build native ES Modules)
 * Manages hash routing (#dashboard / #task/E01), global agent selection,
 * Trap/Normal counterfactual mode, 3-seed selection, filters, caching, and shortcuts.
 */

import { renderDashboard } from "./components/dashboard.js";
import { renderInspector } from "./components/inspector.js";

const state = {
  benchmark: null,
  view: "dashboard", // 'dashboard' | 'inspector'
  agentId: "gpt-6.2-sol",
  mode: "trap", // 'trap' | 'normal'
  seed: 0, // 0 | 1 | 2
  taskId: "E01",
  sidebarDiff: "all",
  videoLayout: "stacked", // 'stacked' | 'side-by-side'
  playbackRate: 1,
  filters: {
    difficulty: "all",
    pillar: "all",
    status: "all",
    attribution: "all",
    search: "",
  },
  taskCache: new Map(),
};

const elDashboard = document.getElementById("view-dashboard");
const elInspector = document.getElementById("view-inspector");
const elAgentSelect = document.getElementById("global-agent-select");
const elNavDash = document.getElementById("nav-dashboard");
const elNavInsp = document.getElementById("nav-inspector");
const elHelpModal = document.getElementById("help-modal");

async function loadTaskDetail(tid) {
  if (state.taskCache.has(tid)) return state.taskCache.get(tid);
  const resp = await fetch(`data/tasks/${tid}.json`, { cache: "no-cache" });
  if (!resp.ok) throw new Error(`Failed to load task ${tid}`);
  const data = await resp.json();
  state.taskCache.set(tid, data);
  return data;
}

function updateNavActive() {
  elNavDash.classList.toggle("active", state.view === "dashboard");
  elNavInsp.classList.toggle("active", state.view === "inspector");
  elDashboard.classList.toggle("active", state.view === "dashboard");
  elInspector.classList.toggle("active", state.view === "inspector");
}

const prefetchedUrls = new Set();
let prefetchAbort = null;
let prefetchTimer = null;

function cancelPrefetch() {
  if (prefetchTimer) {
    clearTimeout(prefetchTimer);
    prefetchTimer = null;
  }
  if (prefetchAbort) {
    prefetchAbort.abort();
    prefetchAbort = null;
  }
}

function getCacheVer() {
  return encodeURIComponent(
    String(state.benchmark?.generated_at || "1.0.0").replace(/[^a-zA-Z0-9._-]/g, "")
  );
}

function withCacheVer(url) {
  if (!url) return "";
  if (/[?&]v=/.test(url)) return url;
  const v = getCacheVer();
  return `${url}${url.includes("?") ? "&" : "?"}v=${v}`;
}

async function prefetchTaskVideos(taskIds, signal) {
  for (const tid of taskIds) {
    if (signal.aborted) return;
    let detail;
    try {
      detail = await loadTaskDetail(tid);
    } catch {
      continue;
    }
    const urls = [];
    const oracleObj = state.mode === "normal" ? detail?.oracle_normal : detail?.oracle;
    if (oracleObj?.ready && oracleObj.video_url) {
      urls.push(withCacheVer(oracleObj.video_url));
    }
    const ag = detail?.agents?.[state.agentId];
    const seedList = state.mode === "normal" ? ag?.normal_seeds : ag?.trap_seeds;
    const ep = (seedList || []).find((x) => x.seed === state.seed) || (state.mode === "normal" ? ag?.normal : ag);
    if (ep?.video_url) {
      urls.push(withCacheVer(ep.video_url));
    }
    for (const u of urls) {
      if (signal.aborted) return;
      if (prefetchedUrls.has(u)) continue;
      try {
        const resp = await fetch(u, { signal, cache: "force-cache", priority: "low" });
        if (resp.ok && resp.body) {
          const reader = resp.body.getReader();
          while (!signal.aborted) {
            const { done } = await reader.read();
            if (done) break;
          }
          if (!signal.aborted) prefetchedUrls.add(u);
        }
      } catch {
        if (signal.aborted) return;
      }
    }
  }
}

function scheduleAdjacentPrefetch() {
  cancelPrefetch();
  if (!state.benchmark?.tasks?.length) return;

  const allTasks = state.benchmark.tasks;
  let targets = [];
  if (state.view === "inspector") {
    const pool =
      state.sidebarDiff === "all"
        ? allTasks
        : allTasks.filter((t) => t.difficulty === state.sidebarDiff);
    const ids = pool.map((t) => t.task_id);
    const idx = ids.indexOf(state.taskId);
    if (idx >= 0) {
      if (idx + 1 < ids.length) targets.push(ids[idx + 1]);
      if (idx + 2 < ids.length) targets.push(ids[idx + 2]);
    }
  } else {
    const f = state.filters;
    const pool = allTasks.filter((t) => {
      if (f.difficulty !== "all" && t.difficulty !== f.difficulty) return false;
      if (f.pillar !== "all" && t.pillar !== f.pillar) return false;
      return true;
    });
    targets = pool.slice(0, 2).map((t) => t.task_id);
  }
  if (!targets.length) return;

  const start = () => {
    if (prefetchAbort) return;
    prefetchAbort = new AbortController();
    prefetchTaskVideos(targets, prefetchAbort.signal);
  };

  if (state.view === "inspector") {
    const av = document.getElementById("agent-video");
    if (av && av.readyState < 4) {
      av.addEventListener("canplaythrough", start, { once: true });
      prefetchTimer = setTimeout(start, 4000);
    } else {
      prefetchTimer = setTimeout(start, 800);
    }
  } else {
    prefetchTimer = setTimeout(start, 1500);
  }
}

async function render() {
  if (!state.benchmark) return;
  cancelPrefetch();
  updateNavActive();

  if (state.view === "dashboard") {
    renderDashboard(elDashboard, state, {
      onFilterChange(patch) {
        Object.assign(state.filters, patch);
        render();
      },
      onModeChange(mode) {
        if (mode !== "trap" && mode !== "normal") return;
        state.mode = mode;
        render();
      },
      onOpenTask(tid) {
        state.taskId = tid;
        state.view = "inspector";
        window.location.hash = `#task/${tid}`;
        render();
        window.scrollTo({ top: 0, behavior: "smooth" });
      },
      onSelectAgent(aid) {
        if (!aid || aid === state.agentId) return;
        state.agentId = aid;
        if (elAgentSelect) elAgentSelect.value = aid;
        render();
      },
    });
    scheduleAdjacentPrefetch();
  } else {
    elInspector.innerHTML = `<div class="card card-pad" style="text-align:center;color:var(--text-3);">正在加载任务 ${state.taskId}...</div>`;
    try {
      const detail = await loadTaskDetail(state.taskId);
      renderInspector(elInspector, state, detail, {
        onBackDashboard() {
          state.view = "dashboard";
          window.location.hash = "#dashboard";
          render();
        },
        onOpenTask(tid) {
          state.taskId = tid;
          window.location.hash = `#task/${tid}`;
          render();
        },
        onModeChange(mode) {
          if (mode !== "trap" && mode !== "normal") return;
          state.mode = mode;
          render();
        },
        onSeedChange(seed) {
          state.seed = Number(seed) || 0;
          render();
        },
        onSidebarDiffChange(diff) {
          state.sidebarDiff = diff;
          render();
        },
        onLayoutChange(layout) {
          state.videoLayout = layout;
          render();
        },
        onRateChange(rate) {
          state.playbackRate = rate;
        },
      });
      scheduleAdjacentPrefetch();
    } catch (err) {
      elInspector.innerHTML = `<div class="card card-pad" style="color:var(--fail);">加载任务失败：${err.message}</div>`;
    }
  }
}

function applyHash() {
  const h = window.location.hash || "";
  const m = h.match(/^#task\/([EMHP]\d\d)$/i);
  if (m) {
    state.taskId = m[1].toUpperCase();
    state.view = "inspector";
  } else if (h === "#inspector") {
    state.view = "inspector";
  } else {
    state.view = "dashboard";
  }
}

async function init() {
  const resp = await fetch("data/benchmark.json", { cache: "no-cache" });
  state.benchmark = await resp.json();

  // Populate global agent selector with Trap & Normal SR
  elAgentSelect.innerHTML = state.benchmark.agents
    .map((a) => {
      const tSr = ((a.stats?.sr || 0) * 100).toFixed(1);
      const hasNorm = a.normal_stats && a.normal_stats.total > 0;
      const nSr = hasNorm ? ` / Normal ${((a.normal_stats.sr || 0) * 100).toFixed(1)}%` : "";
      return `<option value="${a.id}">${a.name} (Trap ${tSr}%${nSr})</option>`;
    })
    .join("");
  if (state.benchmark.agents.length) {
    state.agentId = state.benchmark.agents[0].id;
    elAgentSelect.value = state.agentId;
  }

  elAgentSelect.addEventListener("change", (e) => {
    state.agentId = e.target.value;
    render();
  });

  elNavDash.addEventListener("click", () => {
    state.view = "dashboard";
    window.location.hash = "#dashboard";
    render();
  });
  elNavInsp.addEventListener("click", () => {
    state.view = "inspector";
    window.location.hash = `#task/${state.taskId}`;
    render();
  });
  document.getElementById("brand-home").addEventListener("click", () => {
    state.view = "dashboard";
    window.location.hash = "#dashboard";
    render();
  });

  // Help modal
  document.getElementById("btn-add-agent-help").addEventListener("click", () => {
    elHelpModal.classList.remove("hidden");
  });
  document.getElementById("close-help-modal").addEventListener("click", () => {
    elHelpModal.classList.add("hidden");
  });
  elHelpModal.addEventListener("click", (e) => {
    if (e.target === elHelpModal) elHelpModal.classList.add("hidden");
  });

  // Keyboard shortcuts inside Inspector
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (state.view !== "inspector") return;

    const allIds = state.benchmark.tasks.map((t) => t.task_id);
    const idx = allIds.indexOf(state.taskId);
    if (e.key === "ArrowLeft" && idx > 0) {
      e.preventDefault();
      state.taskId = allIds[idx - 1];
      window.location.hash = `#task/${state.taskId}`;
      render();
    } else if (e.key === "ArrowRight" && idx >= 0 && idx < allIds.length - 1) {
      e.preventDefault();
      state.taskId = allIds[idx + 1];
      window.location.hash = `#task/${state.taskId}`;
      render();
    } else if (e.key === " ") {
      const av = document.getElementById("agent-video");
      if (av) {
        e.preventDefault();
        if (av.paused) av.play().catch(() => {});
        else av.pause();
      }
    } else if (["1", "2", "5"].includes(e.key)) {
      const rate = Number(e.key);
      state.playbackRate = rate;
      const av = document.getElementById("agent-video");
      const ov = document.getElementById("oracle-video");
      if (av) av.playbackRate = rate;
      if (ov) ov.playbackRate = rate;
      document.querySelectorAll(".speed-btn").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.rate) === rate);
      });
    }
  });

  window.addEventListener("hashchange", () => {
    applyHash();
    render();
  });

  applyHash();
  render();
}

init().catch((err) => {
  elDashboard.innerHTML = `<div class="card card-pad" style="color:var(--fail);">初始化失败：${err.message}</div>`;
});
