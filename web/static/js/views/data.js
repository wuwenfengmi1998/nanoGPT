/* 数据集准备页面。 */

import { api } from "../api.js";
import { navigate } from "../state.js";
import {
  confirmDialog,
  escapeHtml,
  fmtBytes,
  fmtDate,
  fmtPercent,
  fmtTokens,
  icon,
  loadingBlock,
  progressBar,
  statusBadge,
  toast,
} from "../utils.js";

const FILE_LABELS = {
  "input.txt": "原始文本",
  "train.bin": "训练 token",
  "val.bin": "验证 token",
  "meta.pkl": "分词元数据",
};

export function renderData(view) {
  let destroyed = false;
  let datasets = [];
  let disk = null;

  async function load() {
    try {
      const data = await api.get("/api/datasets");
      if (destroyed) return;
      datasets = data.datasets || [];
      disk = data.disk || null;
      renderPage();
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">DATASET</div><h1>数据</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取数据集状态</div><div class="error-message">${escapeHtml(error.message)}</div><button class="btn ghost sm" data-action="retry">重试</button></div></div>`;
    }
  }

  function datasetCard(item) {
    const job = item.job;
    const lastJob = item.last_job;
    const blocked = item.blocked && !job;
    const files = item.files.map((file) => `<div class="dataset-file">
      <span><code>${escapeHtml(file.name)}</code> <span class="muted">${escapeHtml(FILE_LABELS[file.name] || "")}</span></span>
      <span class="file-state ${file.exists ? "file-ok" : "file-missing"}">
        ${file.exists ? `${icon("check", 13)} ${fmtBytes(file.size)}` : `${icon("alert", 13)} 缺失`}
      </span>
    </div>`).join("");

    const action = job
      ? `<a class="btn ghost sm" href="#/train/${encodeURIComponent(job.id)}">${icon("file", 14)} 查看准备日志</a>`
      : `<button class="btn ${blocked ? "danger" : "primary"} sm" data-action="prepare" data-name="${escapeHtml(item.name)}" ${!item.script_exists ? "disabled" : ""}>
          ${icon("data", 14)} ${blocked ? "强制继续" : item.ready ? "重新准备" : "准备数据"}
        </button>`;

    return `<section class="card dataset-card">
      <div class="card-body">
        <div class="dataset-top">
          <div>
            <div class="dataset-title">${escapeHtml(item.title)}</div>
            <div class="dataset-desc">${escapeHtml(item.description)}</div>
          </div>
          ${job ? `<span class="pill accent"><span class="spinner" style="width:10px;height:10px;border-width:1.5px"></span> 准备中</span>` : item.ready ? `<span class="pill green">${icon("check", 12)} 已就绪</span>` : `<span class="pill">未准备</span>`}
        </div>
        <div class="dataset-files">${files}</div>
        <div class="dataset-tokens" style="margin-top:10px">
          train ${fmtTokens(item.tokens.train)} · val ${fmtTokens(item.tokens.val)} · ${item.meta_available ? "meta.pkl 可用" : "无 meta.pkl"} · 下载 ${escapeHtml(item.download)}
        </div>
        ${blocked ? `<div class="warning-box" style="margin-top:12px">${icon("alert", 17)}<div><span class="box-title">磁盘空间不足</span><br>${escapeHtml(item.block_reason || "")}</div></div>` : ""}
        ${lastJob && !job ? `<div class="dataset-last-job">上次任务：${statusBadge(lastJob.status)} <a href="#/train/${encodeURIComponent(lastJob.id)}">查看日志</a> · ${escapeHtml(fmtDate(lastJob.ended_at))}</div>` : ""}
        <div class="dataset-footer">
          <span class="dataset-tokens">${item.script_exists ? `${escapeHtml(item.path)}/prepare.py` : "缺少 prepare.py"}</span>
          ${action}
        </div>
      </div>
    </section>`;
  }

  function renderPage() {
    const freePercent = disk ? (disk.free / disk.total) * 100 : 0;
    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">DATASET</div><h1>数据</h1><p class="subtitle">准备 nanoGPT 使用的二进制数据集。准备任务在后台运行，日志会保留在运行记录中。</p></div>
        <div class="page-actions"><button class="btn ghost" data-action="refresh">${icon("refresh", 15)} 刷新</button></div>
      </div>
      <section class="card" style="margin-bottom:18px">
        <div class="card-body">
          <div class="run-title-row">
            <div><div class="card-title">${icon("folder", 16)} 项目磁盘</div><div class="card-subtitle">${escapeHtml(fmtBytes(disk?.free))} 可用 / ${escapeHtml(fmtBytes(disk?.total))} 总量</div></div>
            <span class="pill">${fmtPercent(freePercent)} 可用</span>
          </div>
          <div style="margin-top:12px">${progressBar(freePercent)}</div>
          <div class="progress-meta"><span>data/in 和 data/out 下的生成文件不会提交到 git</span><span>OpenWebText 预计需要约 70GB</span></div>
        </div>
      </section>
      <div class="dataset-grid">
        ${datasets.map(datasetCard).join("")}
      </div>
      <div class="info-box" style="margin-top:16px">${icon("info", 17)}<div>准备脚本会在项目根目录执行。重新准备会覆盖已有的 train.bin / val.bin，但不会删除旧的训练检查点。</div></div>
    `;
  }

  async function prepare(name) {
    const item = datasets.find((dataset) => dataset.name === name);
    if (!item) return;
    if (!item.script_exists) {
      toast("缺少 prepare.py，无法准备该数据集", "error");
      return;
    }
    const force = Boolean(item.blocked);
    const confirmed = await confirmDialog({
      title: force ? "磁盘空间不足，仍要继续？" : `准备 ${item.title}`,
      message: item.blocked
        ? `${item.block_reason}\n\n准备过程可能失败或占满磁盘。确定要强制继续吗？`
        : `将执行 ${item.path}/prepare.py，重新生成 train.bin / val.bin。\n\n${item.download ? `下载量：${item.download}` : ""}`,
      confirmText: force ? "强制继续" : "开始准备",
      danger: force,
    });
    if (!confirmed) return;
    try {
      const result = await api.post(`/api/datasets/${encodeURIComponent(name)}/prepare`, { force });
      toast("数据准备任务已启动", "success");
      navigate(`/train/${encodeURIComponent(result.run.id)}`);
    } catch (error) {
      if (error.code === "disk_space") {
        const retry = await confirmDialog({
          title: "磁盘空间不足",
          message: `${error.message}\n\n仍然强制继续吗？`,
          confirmText: "强制继续",
          danger: true,
        });
        if (retry) {
          try {
            const result = await api.post(`/api/datasets/${encodeURIComponent(name)}/prepare`, { force: true });
            toast("数据准备任务已启动", "success");
            navigate(`/train/${encodeURIComponent(result.run.id)}`);
          } catch (retryError) {
            toast(retryError.message, "error", "启动失败");
          }
        }
      } else {
        toast(error.message, "error", "启动失败");
      }
    }
  }

  async function onClick(event) {
    const target = event.target.closest("[data-action]");
    if (!target) return;
    if (target.dataset.action === "refresh") {
      await load();
    } else if (target.dataset.action === "retry") {
      view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock()}</div></div>`;
      await load();
    } else if (target.dataset.action === "prepare") {
      await prepare(target.dataset.name);
    }
  }

  view.addEventListener("click", onClick);
  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">DATASET</div><h1>数据</h1></div></div><div class="card"><div class="card-body">${loadingBlock("读取数据集状态…")}</div></div>`;
  load();
  const timer = setInterval(load, 6000);

  return () => {
    destroyed = true;
    clearInterval(timer);
    view.removeEventListener("click", onClick);
  };
}
