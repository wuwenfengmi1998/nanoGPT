/* 检查点管理。 */

import { api } from "../api.js";
import { navigate } from "../state.js";
import {
  confirmDialog,
  emptyState,
  escapeHtml,
  fmtBytes,
  fmtDate,
  fmtLoss,
  fmtNumber,
  icon,
  loadingBlock,
  toast,
} from "../utils.js";
import { openTrainDrawer } from "./train_form.js";

export function renderCheckpoints(view) {
  let destroyed = false;
  let checkpoints = [];
  let filter = "";

  async function load() {
    try {
      const data = await api.get("/api/checkpoints");
      if (destroyed) return;
      checkpoints = data.checkpoints || [];
      renderPage();
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">CHECKPOINT</div><h1>检查点</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法扫描检查点</div><div class="error-message">${escapeHtml(error.message)}</div><button class="btn ghost sm" data-action="retry">重试</button></div></div>`;
    }
  }

  function modelShape(meta) {
    const args = meta?.model_args || {};
    if (!args.n_layer) return "—";
    return `${args.n_layer}L / ${args.n_head}H / ${args.n_embd}D`;
  }

  function row(cp) {
    const meta = cp.meta;
    const iter = meta?.iter;
    const disabled = !meta || cp.active;
    return `<tr data-checkpoint-row data-search="${escapeHtml(`${cp.id} ${meta?.dataset || ""} ${meta?.tokenizer || ""}`.toLowerCase())}" class="${cp.active ? "row-active" : ""}">
      <td>
        <div class="primary-cell mono">${escapeHtml(cp.id)}</div>
        <div class="sub-cell">${cp.active ? '<span class="pill accent">训练中</span>' : (cp.meta_error ? `<span class="pill red" title="${escapeHtml(cp.meta_error)}">元数据错误</span>` : `${fmtBytes(cp.size)} · ${escapeHtml(fmtDate(cp.mtime))}`)}</div>
      </td>
      <td>
        <div class="nowrap">${escapeHtml(modelShape(meta))}</div>
        <div class="checkpoint-model">${escapeHtml(meta?.dataset || "—")} · ${meta?.tokenizer === "char" ? "字符级" : "GPT-2 BPE"}</div>
      </td>
      <td class="num">${iter === undefined || iter === null ? "—" : fmtNumber(iter)}</td>
      <td class="num">${escapeHtml(fmtLoss(meta?.best_val_loss))}</td>
      <td><div class="row-actions">
        <button class="btn ghost sm" data-action="sample" data-id="${escapeHtml(cp.id)}" ${disabled ? "disabled" : ""}>${icon("sample", 13)} 采样</button>
        <button class="btn ghost sm" data-action="resume" data-id="${escapeHtml(cp.id)}" ${disabled ? "disabled" : ""}>${icon("play", 13)} 续训</button>
        <button class="btn danger sm" data-action="delete" data-id="${escapeHtml(cp.id)}" ${cp.active ? "disabled" : ""}>${icon("trash", 13)} 删除</button>
      </div></td>
    </tr>`;
  }

  function renderPage() {
    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">CHECKPOINT</div><h1>检查点</h1><p class="subtitle">扫描项目内的 ckpt.pt，可直接采样或从检查点继续训练。</p></div>
        <div class="page-actions">
          <button class="btn ghost" data-action="refresh">${icon("refresh", 15)} 刷新</button>
          <a class="btn primary" href="#/train">${icon("train", 15)} 去训练</a>
        </div>
      </div>
      ${checkpoints.length ? `<div class="filters-row">
        <label class="search-box">${icon("search", 14)}<input class="input" id="checkpoint-search" placeholder="搜索目录 / 数据集 / 分词器…" value="${escapeHtml(filter)}"></label>
        <span class="muted small" id="checkpoint-count">${checkpoints.length} 个检查点</span>
      </div>
      <section class="card">
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>检查点</th><th>模型与数据</th><th>iter</th><th>best val</th><th></th></tr></thead>
          <tbody>${checkpoints.map(row).join("")}</tbody>
        </table></div>
        <div id="checkpoint-filter-empty" class="empty-state" hidden><div class="empty-icon">${icon("checkpoint", 28)}</div><div class="empty-title">没有匹配的检查点</div></div>
      </section>` : `<section class="card">${emptyState({
        iconName: "checkpoint",
        title: "还没有检查点",
        description: "训练过程中会在 out_dir 里保存 ckpt.pt；完成第一次评估并保存后，这里就会出现记录。",
        action: `<a class="btn primary" href="#/train">${icon("train", 15)} 开始训练</a>`,
      })}</section>`}
      <div class="info-box" style="margin-top:16px">${icon("info", 17)}<div>检查点文件体积可能很大（模型 + 优化器）。删除操作只删除 <code>ckpt.pt</code>，不会删除整个目录，也不会修改训练配置。</div></div>
    `;
    view.querySelector("#checkpoint-search")?.addEventListener("input", (event) => {
      filter = event.target.value;
      applyFilter();
    });
    applyFilter();
  }

  function applyFilter() {
    const query = filter.trim().toLowerCase();
    let visible = 0;
    view.querySelectorAll("[data-checkpoint-row]").forEach((node) => {
      const show = !query || node.dataset.search.includes(query);
      node.hidden = !show;
      if (show) visible += 1;
    });
    const empty = view.querySelector("#checkpoint-filter-empty");
    if (empty) empty.hidden = visible !== 0;
    const count = view.querySelector("#checkpoint-count");
    if (count) count.textContent = `${visible} / ${checkpoints.length} 个检查点`;
  }

  function findCheckpoint(id) {
    return checkpoints.find((cp) => cp.id === id);
  }

  async function removeCheckpoint(cp) {
    const confirmed = await confirmDialog({
      title: "删除检查点",
      message: `将永久删除 ${cp.id}/ckpt.pt（${fmtBytes(cp.size)}）。\n\n该操作不可恢复，训练日志和配置仍会保留。`,
      confirmText: "删除检查点",
      requireText: cp.id,
      requireLabel: "输入检查点目录以确认",
      danger: true,
    });
    if (!confirmed) return;
    try {
      const result = await api.post("/api/checkpoints/delete", { id: cp.id, confirm: cp.id });
      toast(`已删除，释放 ${fmtBytes(result.freed_bytes)}`, "success");
      await load();
    } catch (error) {
      toast(error.message, "error", "删除失败");
    }
  }

  async function onClick(event) {
    const target = event.target.closest("[data-action]");
    if (!target) return;
    const action = target.dataset.action;
    const cp = findCheckpoint(target.dataset.id);
    if (action === "refresh") {
      await load();
    } else if (action === "retry") {
      view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock()}</div></div>`;
      await load();
    } else if (action === "sample" && cp) {
      navigate(`/sample?ckpt=${encodeURIComponent(cp.id)}`);
    } else if (action === "resume" && cp) {
      openTrainDrawer({
        checkpoint: cp,
        onStarted: (started) => navigate(`/train/${encodeURIComponent(started.id)}`),
      });
    } else if (action === "delete" && cp) {
      await removeCheckpoint(cp);
    }
  }

  view.addEventListener("click", onClick);
  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">CHECKPOINT</div><h1>检查点</h1></div></div><div class="card"><div class="card-body">${loadingBlock("扫描检查点…")}</div></div>`;
  load();

  return () => {
    destroyed = true;
    view.removeEventListener("click", onClick);
  };
}
