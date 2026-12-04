/* 训练列表与运行详情。 */

import { api, openRunStream } from "../api.js";
import { navigate } from "../state.js";
import { LossChart } from "../chart.js";
import { LogView } from "../logview.js";
import {
  confirmDialog,
  emptyState,
  escapeHtml,
  fmtDate,
  fmtDuration,
  fmtFlops,
  fmtLoss,
  fmtNumber,
  fmtPercent,
  fmtTokens,
  icon,
  loadingBlock,
  progressBar,
  statusBadge,
  toast,
} from "../utils.js";
import { openTrainDrawer } from "./train_form.js";

const ACTIVE = new Set(["running", "stopping"]);
const TERMINAL = new Set(["completed", "stopped", "failed", "interrupted"]);

function configLabel(run) {
  if (run.resumed_from) return `续训自 ${run.resumed_from}`;
  return run.config_file || "train.py 默认配置";
}

function displayEvent(run) {
  const text = String(run?.last_event || "—");
  return text.replace(/,\s*mfu\s+[-+]?(?:\d+\.?\d*|\.\d+)%/i, "");
}

function checkpointWarning(run) {
  if (!run || run.kind !== "train" || run.checkpoint_exists || !TERMINAL.has(run.status)) return "";
  const config = run.effective_config || {};
  const maxIters = Number(config.max_iters || run.progress?.max_iters || 0);
  const evalInterval = Number(config.eval_interval || 0);
  if (maxIters > 0 && evalInterval > maxIters) {
    return `本次训练没有保存检查点：max_iters=${maxIters} 小于 eval_interval=${evalInterval}。train.py 只在评估时保存检查点，请调小 eval_interval 或调大 max_iters 后重新训练。`;
  }
  return "本次训练没有保存检查点，可能因为验证损失没有改善，或者训练在首次评估前就结束了。";
}

function maxIter(run) {
  return run.progress?.max_iters ?? run.effective_config?.max_iters ?? null;
}

function etaSeconds(run) {
  const progress = run.progress || {};
  const max = maxIter(run);
  const timeMs = Number(progress.time_ms);
  if (!max || !Number.isFinite(timeMs) || timeMs <= 0) return null;
  const remaining = Math.max(0, Number(max) - Number(progress.iter || 0));
  return (remaining * timeMs) / 1000;
}

function statCard(label, value, sub = "", valueClass = "", title = "") {
  return `<div class="stat-card" ${title ? `title="${escapeHtml(title)}"` : ""}>
    <div class="stat-label">${escapeHtml(label)}</div>
    <div class="stat-value ${valueClass}">${value}</div>
    ${sub ? `<div class="stat-sub">${escapeHtml(sub)}</div>` : ""}
  </div>`;
}

function renderStats(run) {
  if (run.kind === "prepare") {
    return `<div class="stat-grid">
      ${statCard("状态", statusBadge(run.status))}
      ${statCard("数据集", escapeHtml(run.dataset || "—"), "prepared data")}
      ${statCard("已用时间", escapeHtml(fmtDuration(run.progress?.elapsed)), "elapsed")}
    </div>`;
  }
  const p = run.progress || {};
  const max = maxIter(run);
  const eta = etaSeconds(run);
  const throughput = p.tokens_per_sec ? `${fmtTokens(p.tokens_per_sec)} tok/s` : "—";
  const compute = p.tflops ? fmtFlops(p.tflops) : "—";
  const rateSub = p.time_ms
    ? `${fmtNumber(p.tokens_per_iter)} tok/step · ${fmtNumber(p.time_ms, 2)} ms`
    : "等待训练计时";
  return `<div class="stat-grid">
    ${statCard("当前步数", `<span class="mono">${fmtNumber(p.iter)}</span>${max ? `<span class="muted" style="font-size:12px;font-weight:500"> / ${fmtNumber(max)}</span>` : ""}`, `${fmtPercent(max ? (Number(p.iter || 0) / Number(max)) * 100 : 0)} 完成`)}
    ${statCard("训练 loss", escapeHtml(fmtLoss(p.last_loss)), "latest iter", "accent")}
    ${statCard("验证 loss", escapeHtml(fmtLoss(p.eval_val_loss)), "latest eval")}
    ${statCard("最佳 val loss", escapeHtml(fmtLoss(p.best_val_loss)), "本次运行")}
    ${statCard("吞吐量", escapeHtml(throughput), rateSub, "", "实际训练吞吐：tokens 数 / 单步耗时")}
    ${statCard("估算算力", escapeHtml(compute), "按 tokens/s 估算", "accent", "模型 FLOPs × tokens/s，不是硬件峰值利用率")}
    ${statCard("已用时间", escapeHtml(fmtDuration(p.elapsed)), run.started_at ? `开始于 ${fmtDate(run.started_at)}` : "")}
    ${statCard("预计剩余", escapeHtml(eta === null ? "—" : fmtDuration(eta)), run.status === "running" ? "按最近速度估算" : "")}
  </div>`;
}

function progressHtml(run) {
  const p = run.progress || {};
  if (run.kind === "prepare") {
    return `<div class="run-progress">
      <div class="progress-meta"><span>数据准备任务</span><span>${escapeHtml(fmtDuration(p.elapsed))}</span></div>
    </div>`;
  }
  const max = maxIter(run);
  const percent = max ? Math.min(100, (Number(p.iter || 0) / Number(max)) * 100) : 0;
  const checkpoint = run.checkpoint_exists ? "检查点已保存" : "尚未保存检查点";
  return `<div class="run-progress">
    ${progressBar(percent)}
    <div class="progress-meta">
      <span><strong>${fmtNumber(p.iter)}</strong> / ${max ? fmtNumber(max) : "—"} 步</span>
      <span>${percent.toFixed(1)}% · ${escapeHtml(checkpoint)}</span>
    </div>
  </div>`;
}

function runActions(run, { compact = false, showOpen = true } = {}) {
  const actions = [];
  if (ACTIVE.has(run.status)) {
    actions.push(`<button class="btn danger sm" data-action="stop" data-id="${escapeHtml(run.id)}">${icon("stop", 14)} 停止</button>`);
  }
  if (run.kind === "train" && !ACTIVE.has(run.status) && run.checkpoint_exists) {
    actions.push(`<button class="btn ghost sm" data-action="resume" data-id="${escapeHtml(run.id)}">${icon("play", 14)} 续训</button>`);
    actions.push(`<a class="btn ghost sm" href="#/sample?ckpt=${encodeURIComponent(run.out_dir || "")}">${icon("sample", 14)} 采样</a>`);
  }
  if (!compact && showOpen) {
    actions.push(`<a class="btn ghost sm" href="#/train/${encodeURIComponent(run.id)}">${icon("chart", 14)} 打开</a>`);
  }
  return actions.join("");
}

function activeRunCard(run) {
  return `<section class="card run-hero">
    <div class="card-body">
      <div class="run-title-row">
        <div class="run-title-left">
          <div class="eyebrow">${run.kind === "prepare" ? "DATA PREP" : "LIVE TRAINING"}</div>
          <h2>${escapeHtml(run.name)}</h2>
          <div class="run-meta">
            <span class="meta-item">${statusBadge(run.status)}</span>
            <span class="meta-item">${icon("config", 13)} ${escapeHtml(configLabel(run))}</span>
            <span class="meta-item">${icon("folder", 13)} <code>${escapeHtml(run.out_dir || run.dataset || "—")}</code></span>
            <span class="meta-item">${icon("clock", 13)} ${escapeHtml(fmtDate(run.started_at))}</span>
          </div>
        </div>
        <div class="run-actions">
          ${runActions(run)}
        </div>
      </div>
      ${progressHtml(run)}
      <div class="run-stats">${renderStats(run)}</div>
    </div>
  </section>`;
}

function runRow(run) {
  const p = run.progress || {};
  const max = maxIter(run);
  const iterText = max ? `${fmtNumber(p.iter)} / ${fmtNumber(max)}` : fmtNumber(p.iter);
  const percent = max ? Math.min(100, (Number(p.iter || 0) / Number(max)) * 100) : 0;
  return `<tr>
    <td>
      <div class="primary-cell" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <a href="#/train/${encodeURIComponent(run.id)}">${escapeHtml(run.name)}</a>
        ${statusBadge(run.status)}
      </div>
      <div class="sub-cell">${escapeHtml(configLabel(run))} · ${escapeHtml(run.out_dir || run.dataset || "—")} · ${escapeHtml(fmtDate(run.started_at))}</div>
    </td>
    <td>
      <div class="num">${iterText}</div>
      <div class="sub-cell">best val ${escapeHtml(fmtLoss(p.best_val_loss))} · ${percent.toFixed(1)}%</div>
    </td>
    <td><div class="row-actions">${runActions(run, { showOpen: false })}</div></td>
  </tr>`;
}

export function renderTrainList(view) {
  let destroyed = false;
  let runs = [];

  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">TRAINING</div><h1>训练</h1><p class="subtitle">启动 nanoGPT 训练，查看实时 loss、日志和检查点。</p></div>
    <div class="page-actions"><button class="btn primary" data-action="new">${icon("plus", 16)} 新建训练</button></div></div>
    <div class="card"><div class="card-body">${loadingBlock("读取运行记录…")}</div></div>`;

  async function stopRun(run) {
    const confirmed = await confirmDialog({
      title: "停止训练",
      message: `确定要停止「${run.name}」吗？\n\n停止会发送 SIGINT，可能会丢失上次保存检查点之后的进度。`,
      confirmText: "停止训练",
      danger: true,
    });
    if (!confirmed) return;
    try {
      await api.post(`/api/runs/${encodeURIComponent(run.id)}/stop`);
      toast("已请求停止，等待进程退出", "info");
      await load();
    } catch (error) {
      toast(error.message, "error", "停止失败");
    }
  }

  async function load() {
    try {
      const data = await api.get("/api/runs");
      if (destroyed) return;
      runs = data.runs || [];
      render();
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">TRAINING</div><h1>训练</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取运行记录</div><div class="error-message">${escapeHtml(error.message)}</div><button class="btn ghost sm" data-action="retry">重试</button></div></div>`;
    }
  }

  function render() {
    const active = runs.find((run) => run.kind === "train" && ACTIVE.has(run.status));
    const prepareJobs = runs.filter((run) => run.kind === "prepare" && ACTIVE.has(run.status));
    const history = runs.filter((run) => run.kind === "train" && !ACTIVE.has(run.status));
    const allTrain = runs.filter((run) => run.kind === "train");

    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">TRAINING</div><h1>训练</h1><p class="subtitle">启动 nanoGPT 训练，查看实时 loss、日志和检查点。</p></div>
        <div class="page-actions">
          <button class="btn ghost" data-action="refresh">${icon("refresh", 15)} 刷新</button>
          <button class="btn primary" data-action="new">${icon("plus", 16)} 新建训练</button>
        </div>
      </div>
      ${active ? activeRunCard(active) : `<section class="card"><div class="card-body" style="display:flex;gap:14px;align-items:center;justify-content:space-between;flex-wrap:wrap">
        <div><div class="card-title">当前没有训练任务</div><div class="card-subtitle">从配置开始一次训练，或者继续之前的检查点。</div></div>
        <button class="btn primary" data-action="new">${icon("play", 15)} 开始训练</button>
      </div></section>`}
      ${prepareJobs.length ? `<div class="section-title"><h2>数据准备任务</h2></div>
        ${prepareJobs.map((job) => `<section class="card" style="margin-bottom:10px"><div class="card-body" style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">
          <div><div class="card-title">${icon("data", 16)} ${escapeHtml(job.name)} ${statusBadge(job.status)}</div><div class="card-subtitle">${escapeHtml(fmtDuration(job.progress?.elapsed))} · ${escapeHtml(job.last_event || "正在运行")}</div></div>
          <div class="btn-row"><a class="btn ghost sm" href="#/train/${encodeURIComponent(job.id)}">${icon("file", 14)} 查看日志</a><button class="btn danger sm" data-action="stop" data-id="${escapeHtml(job.id)}">${icon("stop", 14)} 停止</button></div>
        </div></section>`).join("")}` : ""}
      <div class="section-title"><h2>历史运行</h2><span class="muted">${allTrain.length} 次训练</span></div>
      <section class="card">
        ${history.length ? `<div class="table-wrap"><table class="data-table">
          <thead><tr><th>运行</th><th>进度</th><th></th></tr></thead>
          <tbody>${history.slice(0, 50).map(runRow).join("")}</tbody>
        </table></div>` : emptyState({
          iconName: "train",
          title: "还没有运行记录",
          description: "启动第一次训练后，实时曲线、日志和检查点会出现在这里。",
          action: `<button class="btn primary" data-action="new">${icon("play", 15)} 新建训练</button>`,
        })}
      </section>
      ${allTrain.length > 50 ? `<p class="muted small" style="margin-top:10px">仅显示最近 50 次运行。</p>` : ""}
    `;
  }

  async function onClick(event) {
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const id = target.dataset.id;
    const run = runs.find((item) => item.id === id);
    if (action === "new") {
      openTrainDrawer({ onStarted: (started) => navigate(`/train/${encodeURIComponent(started.id)}`) });
    } else if (action === "refresh") {
      await load();
    } else if (action === "retry") {
      view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock()}</div></div>`;
      await load();
    } else if (action === "stop" && run) {
      await stopRun(run);
    } else if (action === "resume" && run) {
      openTrainDrawer({ resumeRun: run, onStarted: (started) => navigate(`/train/${encodeURIComponent(started.id)}`) });
    }
  }

  view.addEventListener("click", onClick);
  load();
  const timer = setInterval(load, 5000);

  return () => {
    destroyed = true;
    clearInterval(timer);
    view.removeEventListener("click", onClick);
  };
}

// ---------------------------------------------------------------------------
// 运行详情
// ---------------------------------------------------------------------------
export function renderRunDetail(view, runId) {
  let destroyed = false;
  let run = null;
  let stream = null;
  let chart = null;
  let logView = null;
  let logBuffer = [];
  let pollTimer = null;
  let activeTab = "overview";
  let chartEmpty = null;

  function shell() {
    if (!run) return;
    const isPrepare = run.kind === "prepare";
    view.innerHTML = `
      <div class="page-head">
        <div style="min-width:0">
          <a class="btn ghost sm" href="#/train" style="margin-bottom:10px">${icon("back", 14)} 返回训练</a>
          <div class="eyebrow">${isPrepare ? "DATA PREP" : "RUN DETAIL"}</div>
          <h1 id="run-name">${escapeHtml(run.name)}</h1>
          <div class="run-meta" id="run-meta-line">
            <span id="run-status">${statusBadge(run.status)}</span>
            <span class="meta-item">${icon("config", 13)} ${escapeHtml(configLabel(run))}</span>
            <span class="meta-item">${icon("folder", 13)} <code>${escapeHtml(run.out_dir || run.dataset || "—")}</code></span>
            <span class="meta-item">${icon("clock", 13)} ${escapeHtml(fmtDate(run.started_at))}</span>
          </div>
        </div>
        <div class="page-actions" id="run-actions">${runActions(run, { compact: true })}</div>
      </div>
      <section class="card run-hero">
        <div class="card-body">
          <div id="run-progress">${progressHtml(run)}</div>
          <div class="run-stats" id="run-stats">${renderStats(run)}</div>
        </div>
      </section>
      ${isPrepare ? "" : `<div id="checkpoint-warning" class="warning-box" style="margin-top:14px" ${checkpointWarning(run) ? "" : "hidden"}>${icon("alert", 17)}<div>${escapeHtml(checkpointWarning(run))}</div></div>`}
      <div id="reconnect-banner" class="warning-box" hidden>${icon("alert", 17)}<div><span class="box-title">实时连接断开</span><br>正在尝试重新连接，日志和曲线可能会暂停更新。</div></div>
      ${isPrepare ? "" : `<section class="card chart-card" style="margin-top:18px">
        <div class="chart-toolbar">
          <div>
            <div class="card-title">${icon("chart", 15)} Loss 曲线</div>
            <div class="card-subtitle">训练 loss 与验证集 loss</div>
          </div>
          <div class="chart-tools">
            <div class="chart-legend">
              <span class="legend-item"><span class="legend-dot iter"></span>训练 iter</span>
              <span class="legend-item"><span class="legend-dot train"></span>eval train</span>
              <span class="legend-item"><span class="legend-dot val"></span>eval val</span>
            </div>
            <label class="switch-label"><input type="checkbox" id="log-scale"> 对数坐标</label>
          </div>
        </div>
        <div class="chart-wrap" id="chart-wrap">
          <canvas id="loss-chart"></canvas>
          <div class="chart-empty" id="chart-empty">${run.progress?.iter ? "正在读取指标…" : "训练开始后，loss 曲线会显示在这里"}</div>
        </div>
      </section>
      <div class="tabs" role="tablist">
        <button class="tab active" data-tab="overview" role="tab" aria-selected="true">概览</button>
        <button class="tab" data-tab="logs" role="tab" aria-selected="false">日志</button>
        <button class="tab" data-tab="config" role="tab" aria-selected="false">配置</button>
      </div>
      <div class="tab-panel" id="tab-overview">${overviewHtml()}</div>
      <div class="tab-panel hidden" id="tab-logs">${logsHtml()}</div>
      <div class="tab-panel hidden" id="tab-config">${configHtml()}</div>`}
      ${isPrepare ? `<section class="card" style="margin-top:18px"><div class="card-header"><div class="card-title">${icon("file", 15)} 准备日志</div><div class="card-actions"><a class="btn ghost sm" href="/api/runs/${encodeURIComponent(run.id)}/log" download>${icon("download", 14)} 下载日志</a></div></div>
        <div class="card-body">${logToolbarHtml()}<div id="log-container"></div></div></section>` : ""}
    `;

    if (isPrepare) {
      logView = new LogView(view.querySelector("#log-container"), {
        maxLines: 4000,
        onChange: (count) => updateLogCount(count),
      });
    } else {
      const chartWrap = view.querySelector("#chart-wrap");
      const canvas = view.querySelector("#loss-chart");
      chartEmpty = view.querySelector("#chart-empty");
      chart = new LossChart(chartWrap, canvas, { maxIter: maxIter(run) });
      view.querySelector("#log-scale")?.addEventListener("change", (event) => chart.setLogScale(event.target.checked));
      logView = new LogView(view.querySelector("#log-container"), {
        maxLines: 4000,
        onChange: (count) => updateLogCount(count),
      });
    }
    bindLogTools();
    bindTabs();
    updateMeta(run);
  }

  function logsHtml() {
    return `<div class="log-toolbar">
        <div class="log-tools">
          <label class="search-box">${icon("search", 14)}<input class="input" id="log-search" placeholder="搜索日志…"></label>
          <label class="switch-label"><input type="checkbox" id="log-autoscroll" checked> 自动滚动</label>
          <span class="log-count" id="log-count">0 行</span>
        </div>
        <a class="btn ghost sm" href="/api/runs/${encodeURIComponent(run.id)}/log" download>${icon("download", 14)} 下载日志</a>
      </div>
      <div id="log-container"></div>`;
  }

  function logToolbarHtml() {
    return `<div class="log-toolbar">
      <div class="log-tools">
        <label class="search-box">${icon("search", 14)}<input class="input" id="log-search" placeholder="搜索日志…"></label>
        <label class="switch-label"><input type="checkbox" id="log-autoscroll" checked> 自动滚动</label>
        <span class="log-count" id="log-count">0 行</span>
      </div>
      <a class="btn ghost sm" href="/api/runs/${encodeURIComponent(run.id)}/log" download>${icon("download", 14)} 下载日志</a>
    </div>`;
  }

  function bindLogTools() {
    view.querySelector("#log-search")?.addEventListener("input", (event) => logView?.setFilter(event.target.value));
    view.querySelector("#log-autoscroll")?.addEventListener("change", (event) => logView?.setAutoscroll(event.target.checked));
  }

  function updateLogCount(count) {
    const node = view.querySelector("#log-count");
    if (node) node.textContent = `${fmtNumber(count)} 行`;
  }

  function overviewHtml() {
    const cfg = run.effective_config || {};
    const command = (run.command || []).join(" ");
    return `
      <div class="meta-grid">
        <div class="meta-item-card"><div class="label">数据集</div><div class="value mono">${escapeHtml(cfg.dataset || run.dataset || "—")}</div></div>
        <div class="meta-item-card"><div class="label">设备 / dtype</div><div class="value mono">${escapeHtml(cfg.device || "—")} / ${escapeHtml(cfg.dtype || "—")}</div></div>
        <div class="meta-item-card"><div class="label">max_iters</div><div class="value mono">${fmtNumber(cfg.max_iters)}</div></div>
        <div class="meta-item-card"><div class="label">每步 token</div><div class="value mono">${fmtTokens(run.progress?.tokens_per_iter)}</div></div>
        <div class="meta-item-card"><div class="label">参数量</div><div class="value mono" id="overview-param-count">${run.progress?.param_count ? fmtNumber(run.progress.param_count) : "—"}</div></div>
        <div class="meta-item-card"><div class="label">检查点</div><div class="value mono" id="overview-checkpoint">${run.checkpoint_exists ? "已保存" : "尚未保存"}</div></div>
        <div class="meta-item-card"><div class="label">最近事件</div><div class="value mono" id="overview-last-event">${escapeHtml(displayEvent(run))}</div></div>
      </div>
      <div class="field" style="margin-top:16px">
        <span>启动命令</span>
        <pre class="code-block" id="command-block">${escapeHtml(command || "—")}<button class="code-copy" data-copy-command title="复制命令">${icon("copy", 14)}</button></pre>
      </div>
      <div id="overview-error" class="error-block" style="margin-top:14px" ${run.error ? "" : "hidden"}>
        <div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">运行错误</div><div class="error-message">${escapeHtml(run.error || "")}</div></div>
      </div>
    `;
  }

  function configHtml() {
    const cfg = run.effective_config || {};
    const keys = Object.keys(cfg).sort();
    return `<div class="split-layout" style="grid-template-columns:minmax(0,1fr) 390px">
      <div class="card"><div class="card-header"><div class="card-title">生效配置</div><span class="muted small">${keys.length} 项</span></div>
        <div class="card-body flush"><div class="table-wrap"><table class="kv-table">${keys.map((key) => `<tr><td>${escapeHtml(key)}</td><td>${escapeHtml(JSON.stringify(cfg[key]))}</td></tr>`).join("")}</table></div></div>
      </div>
      <div class="card"><div class="card-header"><div class="card-title">命令与覆盖项</div></div><div class="card-body">
        <div class="field"><span>命令</span><pre class="code-block">${escapeHtml((run.command || []).join(" "))}</pre></div>
        <div class="field" style="margin-top:14px"><span>overrides</span><pre class="code-block">${escapeHtml(JSON.stringify(run.overrides || {}, null, 2))}</pre></div>
      </div></div>
    </div>`;
  }

  function bindTabs() {
    view.querySelectorAll("[data-tab]").forEach((button) => {
      button.addEventListener("click", () => {
        activeTab = button.dataset.tab;
        view.querySelectorAll("[data-tab]").forEach((node) => {
          const active = node === button;
          node.classList.toggle("active", active);
          node.setAttribute("aria-selected", active ? "true" : "false");
        });
        view.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.add("hidden"));
        view.querySelector(`#tab-${activeTab}`)?.classList.remove("hidden");
        if (activeTab === "logs" && logView && logView.lines.length === 0 && logBuffer.length) {
          logView.setLines(logBuffer);
        }
      });
    });
  }

  function updateMeta(meta) {
    if (!meta) return;
    run = meta;
    const nameNode = view.querySelector("#run-name");
    if (nameNode) nameNode.textContent = meta.name;
    const statusNode = view.querySelector("#run-status");
    if (statusNode) statusNode.innerHTML = statusBadge(meta.status);
    const metaLine = view.querySelector("#run-meta-line");
    if (metaLine) {
      metaLine.innerHTML = `
        <span id="run-status">${statusBadge(meta.status)}</span>
        <span class="meta-item">${icon("config", 13)} ${escapeHtml(configLabel(meta))}</span>
        <span class="meta-item">${icon("folder", 13)} <code>${escapeHtml(meta.out_dir || meta.dataset || "—")}</code></span>
        <span class="meta-item">${icon("clock", 13)} ${escapeHtml(fmtDate(meta.started_at))}</span>`;
    }
    const progressNode = view.querySelector("#run-progress");
    if (progressNode) progressNode.innerHTML = progressHtml(meta);
    const statsNode = view.querySelector("#run-stats");
    if (statsNode) statsNode.innerHTML = renderStats(meta);
    const actionsNode = view.querySelector("#run-actions");
    if (actionsNode) actionsNode.innerHTML = runActions(meta, { compact: true });
    const checkpointNode = view.querySelector("#overview-checkpoint");
    if (checkpointNode) checkpointNode.textContent = meta.checkpoint_exists ? "已保存" : "尚未保存";
    const paramNode = view.querySelector("#overview-param-count");
    if (paramNode) paramNode.textContent = meta.progress?.param_count ? fmtNumber(meta.progress.param_count) : "—";
    const lastEventNode = view.querySelector("#overview-last-event");
    if (lastEventNode) lastEventNode.textContent = displayEvent(meta);
    const errorNode = view.querySelector("#overview-error");
    if (errorNode) {
      errorNode.hidden = !meta.error;
      if (meta.error) {
        const message = errorNode.querySelector(".error-message");
        if (message) message.textContent = meta.error;
      }
    }
    const checkpointWarningNode = view.querySelector("#checkpoint-warning");
    if (checkpointWarningNode) {
      const warning = checkpointWarning(meta);
      checkpointWarningNode.hidden = !warning;
      const message = checkpointWarningNode.querySelector("div");
      if (message) message.textContent = warning;
    }
    if (chart && maxIter(meta)) chart.setMaxIter(maxIter(meta));
    if (meta.status !== "running" && meta.status !== "stopping") {
      // 已完成/失败的运行保留详情页，但不自动刷新
    }
  }

  function onSnapshot(payload) {
    if (payload.run) updateMeta(payload.run);
    logBuffer = payload.logs || [];
    if (logView) logView.setLines(logBuffer);
    if (chart) {
      chart.setData(payload.metrics || [], maxIter(payload.run || run));
      if (payload.metrics?.length) {
        if (chartEmpty) chartEmpty.style.display = "none";
      } else if (chartEmpty) {
        chartEmpty.style.display = "";
        chartEmpty.textContent = "训练开始后，loss 曲线会显示在这里";
      }
    }
    const banner = view.querySelector("#reconnect-banner");
    if (banner) banner.hidden = true;
  }

  function onLogs(payload) {
    const lines = payload.lines || [];
    if (!lines.length) return;
    for (const line of lines) {
      logBuffer.push(line);
      if (logBuffer.length > 6000) logBuffer.splice(0, logBuffer.length - 6000);
    }
    if (logView) logView.appendMany(lines);
  }

  function onMetrics(payload) {
    const metrics = payload.metrics || [];
    if (!metrics.length || !chart) return;
    for (const metric of metrics) chart.append(metric);
    if (chartEmpty) chartEmpty.style.display = "none";
  }

  function onState(payload) {
    if (payload.run) updateMeta(payload.run);
    const banner = view.querySelector("#reconnect-banner");
    if (banner) banner.hidden = true;
  }

  function onEnd(payload) {
    if (payload?.run) updateMeta(payload.run);
    const banner = view.querySelector("#reconnect-banner");
    if (banner) banner.hidden = true;
    clearInterval(pollTimer);
    pollTimer = null;
  }

  function connect() {
    stream?.close();
    stream = openRunStream(runId, {
      onSnapshot,
      onLogs,
      onMetrics,
      onState,
      onEnd,
      onError: () => {
        const banner = view.querySelector("#reconnect-banner");
        if (banner && run && ACTIVE.has(run.status)) banner.hidden = false;
      },
    });
  }

  async function refreshState() {
    try {
      const data = await api.get(`/api/runs/${encodeURIComponent(runId)}`);
      if (destroyed) return;
      updateMeta(data.run);
      if (TERMINAL.has(data.run.status) && stream) {
        stream.close();
        stream = null;
        clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch {
      // SSE 会继续尝试重连
    }
  }

  async function init() {
    try {
      const data = await api.get(`/api/runs/${encodeURIComponent(runId)}`);
      if (destroyed) return;
      run = data.run;
      shell();
      connect();
      pollTimer = setInterval(refreshState, 5000);
      const themeHandler = () => chart?.schedule();
      window.addEventListener("nanogpt-theme-change", themeHandler);
      cleanupTheme = themeHandler;
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><a class="btn ghost sm" href="#/train" style="margin-bottom:10px">${icon("back", 14)} 返回训练</a><h1>运行详情</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取运行</div><div class="error-message">${escapeHtml(error.message)}</div></div></div>`;
    }
  }

  let cleanupTheme = null;

  async function onClick(event) {
    const copy = event.target.closest("[data-copy-command]");
    if (copy) {
      try {
        await navigator.clipboard.writeText((run?.command || []).join(" "));
        toast("命令已复制", "success");
      } catch {
        toast("复制失败", "error");
      }
      return;
    }
    const target = event.target.closest("[data-action]");
    if (!target) return;
    if (target.dataset.action === "stop" && run) {
      const confirmed = await confirmDialog({
        title: "停止任务",
        message: `确定要停止「${run.name}」吗？\n\n训练只会在评估间隔保存检查点，停止可能丢失最近一段进度。`,
        confirmText: "停止任务",
        danger: true,
      });
      if (!confirmed) return;
      try {
        const result = await api.post(`/api/runs/${encodeURIComponent(run.id)}/stop`);
        toast("已请求停止", "info");
        updateMeta(result.run);
      } catch (error) {
        toast(error.message, "error", "停止失败");
      }
    } else if (target.dataset.action === "resume" && run) {
      openTrainDrawer({
        resumeRun: run,
        onStarted: (started) => navigate(`/train/${encodeURIComponent(started.id)}`),
      });
    }
  }

  view.addEventListener("click", onClick);
  init();

  return () => {
    destroyed = true;
    stream?.close();
    chart?.destroy();
    logView?.destroy();
    clearInterval(pollTimer);
    if (cleanupTheme) window.removeEventListener("nanogpt-theme-change", cleanupTheme);
    view.removeEventListener("click", onClick);
  };
}
