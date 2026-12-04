/* 应用入口：路由、侧栏、全局状态。 */

import { api } from "./api.js";
import { appState, applyTheme, setBreadcrumb } from "./state.js";
import { icon, toast } from "./utils.js";
import { renderTrainList, renderRunDetail } from "./views/train.js";
import { renderSample } from "./views/sample.js";
import { renderConfigs } from "./views/configs.js";
import { renderData } from "./views/data.js";
import { renderCheckpoints } from "./views/checkpoints.js";
import { renderSystem } from "./views/system.js";

const SECTION_LABELS = {
  train: "训练",
  sample: "采样",
  configs: "配置",
  data: "数据",
  checkpoints: "检查点",
  system: "系统",
};

let currentCleanup = null;
let systemErrorShown = false;
let globalTimer = null;

function parseHash() {
  const raw = (window.location.hash || "#/train").slice(1);
  const [pathPart, queryString = ""] = raw.split("?");
  const segments = pathPart.split("/").filter(Boolean);
  const query = Object.fromEntries(new URLSearchParams(queryString));
  return { segments, query };
}

function renderNotFound(view) {
  view.innerHTML = `<div class="page-head"><div><h1>页面不存在</h1><p class="subtitle">这个地址没有对应的控制台页面。</p></div></div>
    <div class="card"><div class="card-body"><a class="btn primary" href="#/train">回到训练页</a></div></div>`;
  return null;
}

function route() {
  const view = document.getElementById("view");
  const { segments, query } = parseHash();
  if (currentCleanup) {
    try {
      currentCleanup();
    } catch {
      // 页面切换时的清理不应影响新页面
    }
    currentCleanup = null;
  }

  const section = segments[0] || "train";
  setBreadcrumb(SECTION_LABELS[section] || "训练");
  document.querySelectorAll("[data-nav]").forEach((node) => {
    node.classList.toggle("active", node.dataset.nav === section);
  });
  appState.route = { sections: segments, query };

  let cleanup = null;
  try {
    if (!segments.length || section === "train") {
      if (segments.length === 1 || !segments.length) cleanup = renderTrainList(view);
      else if (segments.length === 2) cleanup = renderRunDetail(view, decodeURIComponent(segments[1]));
      else cleanup = renderNotFound(view);
    } else if (section === "sample") {
      cleanup = renderSample(view, query);
      setBreadcrumb("采样");
    } else if (section === "configs") {
      cleanup = renderConfigs(view, segments[1] ? decodeURIComponent(segments[1]) : null);
      setBreadcrumb("配置");
    } else if (section === "data") {
      cleanup = renderData(view);
      setBreadcrumb("数据");
    } else if (section === "checkpoints") {
      cleanup = renderCheckpoints(view);
      setBreadcrumb("检查点");
    } else if (section === "system") {
      cleanup = renderSystem(view);
      setBreadcrumb("系统");
    } else {
      cleanup = renderNotFound(view);
    }
  } catch (error) {
    view.innerHTML = `<div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">页面渲染失败</div><div class="error-message"></div></div></div>`;
    view.querySelector(".error-message").textContent = error?.message || String(error);
  }
  currentCleanup = typeof cleanup === "function" ? cleanup : null;
  window.scrollTo({ top: 0, behavior: "instant" });
}

function updateThemeIcon() {
  const button = document.getElementById("theme-toggle");
  if (!button) return;
  button.innerHTML = icon(appState.theme === "dark" ? "sun" : "moon", 19);
  button.title = appState.theme === "dark" ? "切换到浅色主题" : "切换到深色主题";
}

async function loadSystem() {
  try {
    const system = await api.get("/api/system");
    appState.system = system;
    const torch = system.torch || {};
    const badge = document.getElementById("device-badge");
    if (badge) {
      let label = "CPU";
      let cls = "cpu";
      if (torch.mps) {
        label = "MPS 就绪";
        cls = "mps";
      } else if (torch.cuda) {
        label = `CUDA · ${torch.cuda_devices?.length || 1}`;
        cls = "cuda";
      } else if (torch.error) {
        label = "torch 不可用";
        cls = "error";
      }
      badge.className = `device-badge ${cls}`;
      badge.innerHTML = `<span class="device-dot"></span><span>${label}</span>`;
      badge.title = torch.error || `torch ${torch.version || "?"}`;
    }
    const version = document.getElementById("server-version");
    if (version) version.textContent = `v${system.version || "—"}`;
  } catch (error) {
    const badge = document.getElementById("device-badge");
    if (badge) {
      badge.className = "device-badge error";
      badge.innerHTML = `<span class="device-dot"></span><span>后端未连接</span>`;
    }
    if (!systemErrorShown) {
      systemErrorShown = true;
      toast(error.message || "无法连接后端", "error", "连接失败");
    }
  }
}

async function refreshActiveRun() {
  try {
    const data = await api.get("/api/runs?kind=train");
    const active = (data.runs || []).find((run) => ["running", "stopping"].includes(run.status));
    appState.activeRun = active || null;
    const badge = document.getElementById("active-run-badge");
    if (!badge) return;
    if (!active) {
      badge.hidden = true;
      badge.innerHTML = "";
      return;
    }
    badge.hidden = false;
    badge.href = `#/train/${encodeURIComponent(active.id)}`;
    badge.innerHTML = `<span class="live-dot"></span><span class="active-run-text">${escapeText(active.name)}</span><span class="active-run-iter">${formatIter(active)}</span>`;
    badge.title = "打开正在运行的训练";
  } catch {
    // 全局状态栏失败不打扰页面
  }
}

function escapeText(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[char]));
}

function formatIter(run) {
  const progress = run.progress || {};
  const iter = progress.iter ?? 0;
  const max = progress.max_iters;
  return max ? `${iter}/${max}` : String(iter);
}

function boot() {
  applyTheme(appState.theme);
  updateThemeIcon();
  document.querySelectorAll("[data-icon]").forEach((node) => {
    node.innerHTML = icon(node.dataset.icon, 19);
  });
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    applyTheme(appState.theme === "dark" ? "light" : "dark");
    updateThemeIcon();
  });
  window.addEventListener("hashchange", route);
  if (!window.location.hash) {
    history.replaceState(null, "", "#/train");
  }
  loadSystem();
  refreshActiveRun();
  globalTimer = setInterval(refreshActiveRun, 10000);
  route();
}

document.addEventListener("DOMContentLoaded", boot);
window.addEventListener("beforeunload", () => {
  if (globalTimer) clearInterval(globalTimer);
});
