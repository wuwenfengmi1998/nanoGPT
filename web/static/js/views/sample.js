/* 采样 Playground。 */

import { api } from "../api.js";
import {
  copyText,
  emptyState,
  errorBlock,
  escapeHtml,
  fmtBytes,
  fmtDate,
  fmtDuration,
  fmtLoss,
  icon,
  loadingBlock,
  spinner,
  toast,
} from "../utils.js";

let lastJob = null;
let lastForm = null;

function checkpointLabel(cp) {
  const meta = cp.meta || {};
  const parts = [cp.id];
  if (meta.iter !== undefined) parts.push(`iter ${meta.iter}`);
  if (meta.best_val_loss !== null && meta.best_val_loss !== undefined) parts.push(`val ${fmtLoss(meta.best_val_loss)}`);
  if (cp.active) parts.push("训练中");
  return parts.join(" · ");
}

function modelSummary(cp) {
  const meta = cp.meta || {};
  const args = meta.model_args || {};
  const shape = args.n_layer ? `${args.n_layer}L/${args.n_head}H/${args.n_embd}D` : "—";
  return `${shape} · ${meta.dataset || "—"} · ${meta.tokenizer === "char" ? "字符级" : "GPT-2 BPE"}`;
}

export function renderSample(view, query = {}) {
  let destroyed = false;
  let checkpoints = [];
  let runs = [];
  let system = null;
  let selectedId = query.ckpt || null;
  let pollTimer = null;
  let activeJob = null;
  let submitting = false;

  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">PLAYGROUND</div><h1>采样</h1><p class="subtitle">从训练好的检查点生成文本。</p></div></div><div class="card"><div class="card-body">${loadingBlock("读取检查点…")}</div></div>`;

  async function load() {
    try {
      const [cpData, runData, sys] = await Promise.all([
        api.get("/api/checkpoints"),
        api.get("/api/runs?kind=train"),
        api.get("/api/system"),
      ]);
      if (destroyed) return;
      checkpoints = (cpData.checkpoints || []).filter((cp) => cp.meta || !cp.active);
      runs = runData.runs || [];
      system = sys;
      const usable = checkpoints.filter((cp) => cp.meta && !cp.active);
      if (!selectedId) selectedId = usable[0]?.id || checkpoints[0]?.id || null;
      if (selectedId && !checkpoints.some((cp) => cp.id === selectedId)) selectedId = usable[0]?.id || checkpoints[0]?.id || null;
      renderPage();
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">PLAYGROUND</div><h1>采样</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取检查点</div><div class="error-message">${escapeHtml(error.message)}</div><button class="btn ghost sm" id="sample-retry">重试</button></div></div>`;
      view.querySelector("#sample-retry")?.addEventListener("click", () => {
        view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock("读取检查点…")}</div></div>`;
        load();
      });
    }
  }

  function currentCheckpoint() {
    return checkpoints.find((cp) => cp.id === selectedId) || null;
  }

  function activeTraining() {
    return runs.find((run) => ["running", "stopping"].includes(run.status));
  }

  function deviceOptions() {
    const torch = system?.torch || {};
    const options = [{ value: "auto", label: "自动" }];
    if (torch.mps) options.push({ value: "mps", label: "MPS" });
    if (torch.cuda) options.push({ value: "cuda", label: "CUDA" });
    options.push({ value: "cpu", label: "CPU" });
    return options.map((item) => `<option value="${item.value}">${item.label}</option>`).join("");
  }

  function formValues() {
    const form = view.querySelector("#sample-form");
    if (!form) return lastForm || {};
    const values = {
      checkpoint: selectedId,
      prompt: form.querySelector('[name="prompt"]')?.value ?? "",
      num_samples: Number(form.querySelector('[name="num_samples"]')?.value || 1),
      max_new_tokens: Number(form.querySelector('[name="max_new_tokens"]')?.value || 200),
      temperature: Number(form.querySelector('[name="temperature"]')?.value || 0.8),
      top_k: Number(form.querySelector('[name="top_k"]')?.value || 200),
      seed: Number(form.querySelector('[name="seed"]')?.value || 1337),
      device: form.querySelector('[name="device"]')?.value || "auto",
      dtype: form.querySelector('[name="dtype"]')?.value || "auto",
    };
    lastForm = values;
    return values;
  }

  function ckptInfoHtml(cp) {
    if (!cp) return `<div class="muted small">没有选择检查点</div>`;
    const meta = cp.meta || {};
    const args = meta.model_args || {};
    return `<div class="meta-grid">
      <div class="meta-item-card"><div class="label">检查点</div><div class="value mono">${escapeHtml(cp.id)}</div></div>
      <div class="meta-item-card"><div class="label">迭代</div><div class="value mono">${meta.iter ?? "—"}</div></div>
      <div class="meta-item-card"><div class="label">best val</div><div class="value mono">${fmtLoss(meta.best_val_loss)}</div></div>
      <div class="meta-item-card"><div class="label">模型</div><div class="value mono">${escapeHtml(modelSummary(cp))}</div></div>
      <div class="meta-item-card"><div class="label">文件</div><div class="value mono">${fmtBytes(cp.size)} · ${escapeHtml(fmtDate(cp.mtime))}</div></div>
      <div class="meta-item-card"><div class="label">词表大小</div><div class="value mono">${args.vocab_size ?? "—"}</div></div>
    </div>
    ${meta.tokenizer === "char" ? `<div class="info-box" style="margin-top:10px">${icon("info", 16)}<div>这是一个字符级模型，prompt 只能使用训练数据中出现过的字符。</div></div>` : ""}
    ${cp.active ? `<div class="warning-box" style="margin-top:10px">${icon("alert", 17)}<div>该检查点正在被训练任务写入，暂时不能采样。</div></div>` : ""}`;
  }

  function canSampleSelected() {
    const cp = currentCheckpoint();
    return Boolean(cp && cp.meta && !cp.active && activeJob?.status !== "running");
  }

  function setSubmitState() {
    const button = view.querySelector("#sample-submit");
    if (!button) return;
    const running = activeJob?.status === "running";
    button.disabled = !canSampleSelected();
    button.innerHTML = running ? `${spinner(14)}<span>生成中…</span>` : `${icon("sparkles", 16)} 生成`;
  }

  function renderPage() {
    const cp = currentCheckpoint();
    const training = activeTraining();
    const promptValue = lastForm?.prompt ?? "";
    const canSample = cp && cp.meta && !cp.active;
    if (lastJob?.status === "running") activeJob = lastJob;
    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">PLAYGROUND</div><h1>采样</h1><p class="subtitle">从训练好的检查点生成文本。留空 prompt 时使用换行符作为开头。</p></div>
        <div class="page-actions"><a class="btn ghost" href="#/checkpoints">${icon("checkpoint", 15)} 检查点</a></div>
      </div>
      ${training ? `<div class="warning-box" style="margin-bottom:16px">${icon("alert", 17)}<div><span class="box-title">训练正在运行</span><br>采样和训练会共享 GPU / MPS，生成可能会变慢，也可能会失败。建议训练结束后再采样。</div></div>` : ""}
      ${checkpoints.length === 0 ? `<section class="card">${emptyState({
        iconName: "checkpoint",
        title: "还没有可用的检查点",
        description: "先训练一个模型，训练过程中会在 out_dir 里生成 ckpt.pt。",
        action: `<a class="btn primary" href="#/train">${icon("train", 15)} 去训练</a>`,
      })}</section>` : `<div class="sample-layout">
        <section class="card sample-form">
          <div class="card-header"><div><div class="card-title">${icon("sparkles", 16)} 生成参数</div><div class="card-subtitle">每次请求使用独立推理进程</div></div></div>
          <div class="card-body">
            <form id="sample-form">
              <label class="field">
                <span>检查点</span>
                <select class="select" name="checkpoint" id="sample-checkpoint">
                  ${checkpoints.map((item) => {
                    const disabled = !item.meta || item.active ? "disabled" : "";
                    const selected = item.id === selectedId ? "selected" : "";
                    return `<option value="${escapeHtml(item.id)}" ${selected} ${disabled}>${escapeHtml(checkpointLabel(item))}</option>`;
                  }).join("")}
                </select>
                ${!cp?.meta ? `<small style="color:var(--red)">无法读取该检查点的元数据</small>` : ""}
              </label>
              <label class="field">
                <span>Prompt</span>
                <textarea class="textarea mono" name="prompt" rows="5" placeholder="例如：ROMEO:" style="min-height:100px">${escapeHtml(promptValue)}</textarea>
                <small>字符级模型只接受数据集中出现过的字符；留空时使用换行符。</small>
              </label>
              <div class="form-grid" style="margin-top:4px">
                <label class="field"><span>样本数</span><input class="input mono" type="number" name="num_samples" min="1" max="20" value="${lastForm?.num_samples ?? 1}"></label>
                <label class="field"><span>最大新 token</span><input class="input mono" type="number" name="max_new_tokens" min="1" max="4000" value="${lastForm?.max_new_tokens ?? 200}"></label>
                <label class="field"><span>Temperature</span><input class="input mono" type="number" name="temperature" min="0.01" max="5" step="0.01" value="${lastForm?.temperature ?? 0.8}"></label>
                <label class="field"><span>Top-k（0=禁用）</span><input class="input mono" type="number" name="top_k" min="0" max="5000" value="${lastForm?.top_k ?? 200}"></label>
                <label class="field"><span>Seed</span><input class="input mono" type="number" name="seed" value="${lastForm?.seed ?? 1337}"></label>
                <label class="field"><span>设备</span><select class="select" name="device">${deviceOptions()}</select></label>
                <label class="field"><span>dtype</span><select class="select" name="dtype">
                  <option value="auto">自动</option>
                  <option value="float32">float32</option>
                  <option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option>
                </select></label>
              </div>
              <button class="btn primary" type="submit" id="sample-submit" style="width:100%;margin-top:16px" ${canSample ? "" : "disabled"}>
                ${icon("sparkles", 16)} 生成
              </button>
            </form>
          </div>
        </section>
        <section class="card sample-results">
          <div class="card-header"><div><div class="card-title">${icon("sample", 16)} 输出</div><div class="card-subtitle">结果保留在当前页面会话</div></div><div class="card-actions" id="sample-result-actions"></div></div>
          <div class="card-body" id="sample-results-body"></div>
          <div class="card-body" id="ckpt-info-panel" style="border-top:1px solid var(--border)">${ckptInfoHtml(cp)}</div>
        </section>
      </div>`}`;

    if (!checkpoints.length) return;

    const select = view.querySelector("#sample-checkpoint");
    select?.addEventListener("change", () => {
      selectedId = select.value;
      const panel = view.querySelector("#ckpt-info-panel");
      if (panel) panel.innerHTML = ckptInfoHtml(currentCheckpoint());
      setSubmitState();
    });
    if (lastForm) {
      const form = view.querySelector("#sample-form");
      if (form) {
        for (const name of ["num_samples", "max_new_tokens", "temperature", "top_k", "seed", "device", "dtype"]) {
          const node = form.querySelector(`[name="${name}"]`);
          if (node && lastForm[name] !== undefined && lastForm[name] !== null) node.value = lastForm[name];
        }
      }
    }
    view.querySelector("#sample-form")?.addEventListener("submit", (event) => {
      event.preventDefault();
      generate();
    });
    setSubmitState();
    if (activeJob) {
      renderJob(activeJob);
      if (!pollTimer) poll(activeJob.id);
    } else if (lastJob && (!lastJob.request?.checkpoint || lastJob.request.checkpoint === selectedId)) {
      renderJob(lastJob);
    } else {
      renderEmptyResults();
    }
  }

  function renderEmptyResults() {
    const body = view.querySelector("#sample-results-body");
    const actions = view.querySelector("#sample-result-actions");
    if (actions) actions.innerHTML = "";
    if (body) body.innerHTML = emptyState({
      iconName: "sample",
      title: "还没有生成结果",
      description: "选择检查点、填写 prompt，然后点击生成。",
    });
  }

  function setResultActions(job) {
    const actions = view.querySelector("#sample-result-actions");
    if (!actions) return;
    if (!job) {
      actions.innerHTML = "";
      return;
    }
    if (job.status === "running") {
      actions.innerHTML = `<button class="btn danger sm" id="sample-cancel">${icon("stop", 14)} 取消</button>`;
      actions.querySelector("#sample-cancel")?.addEventListener("click", cancelJob);
    } else if (job.samples?.length) {
      actions.innerHTML = `<button class="btn ghost sm" id="sample-copy-all">${icon("copy", 14)} 复制全部</button>`;
      actions.querySelector("#sample-copy-all")?.addEventListener("click", async () => {
        try {
          const text = job.samples.map((sample, index) => `--- 样本 ${index + 1} ---\n${sample.text}`).join("\n\n");
          await copyText(text);
          toast("已复制全部结果", "success");
        } catch {
          toast("复制失败", "error");
        }
      });
    } else {
      actions.innerHTML = "";
    }
  }

  function renderJob(job) {
    if (!job) return;
    activeJob = job.status === "running" ? job : null;
    setSubmitState();
    setResultActions(job);
    const body = view.querySelector("#sample-results-body");
    if (!body) return;
    if (job.status === "running") {
      body.innerHTML = `<div class="sample-running">${spinner(26)}<div>模型加载 / 生成中…</div><div class="muted small">已用 ${fmtDuration(job.elapsed)}</div></div>`;
      return;
    }
    if (job.status === "failed") {
      body.innerHTML = errorBlock(new Error(job.error || "采样失败"));
      return;
    }
    if (job.status === "cancelled") {
      body.innerHTML = `<div class="info-box">${icon("info", 17)}<div>采样已取消。</div></div>`;
      return;
    }
    if (!job.samples?.length) {
      body.innerHTML = `<div class="info-box">${icon("info", 17)}<div>没有生成内容。</div></div>`;
      return;
    }
    const meta = [];
    if (job.device) meta.push(`设备 ${job.device}`);
    if (job.dtype) meta.push(`dtype ${job.dtype}`);
    if (job.tokenizer) meta.push(job.tokenizer === "char" ? "字符级分词器" : "GPT-2 BPE");
    if (job.checkpoint_iter !== undefined && job.checkpoint_iter !== null) meta.push(`iter ${job.checkpoint_iter}`);
    meta.push(`耗时 ${fmtDuration(job.elapsed)}`);
    body.innerHTML = `
      <div class="sample-meta">${meta.map((item) => `<span>${escapeHtml(item)}</span>`).join("")}</div>
      <div style="margin-top:14px">
        ${job.samples.map((sample, index) => `<div class="sample-item">
          <div class="sample-item-head"><span class="sample-item-label">样本 ${index + 1}</span><button class="btn ghost sm" data-copy-sample="${index}">${icon("copy", 13)} 复制</button></div>
          <pre class="sample-output">${escapeHtml(sample.text)}</pre>
        </div>`).join("")}
      </div>
      ${job.request?.prompt ? `<div class="sample-prompt-note">输出包含初始 prompt。</div>` : ""}
    `;
    body.querySelectorAll("[data-copy-sample]").forEach((button) => {
      button.addEventListener("click", async () => {
        const sample = job.samples[Number(button.dataset.copySample)];
        if (!sample) return;
        try {
          await copyText(sample.text);
          toast("已复制", "success");
        } catch {
          toast("复制失败", "error");
        }
      });
    });
  }

  async function poll(jobId) {
    clearTimeout(pollTimer);
    if (destroyed) return;
    try {
      const data = await api.get(`/api/samples/${encodeURIComponent(jobId)}`);
      if (destroyed) return;
      const job = data.job;
      lastJob = job;
      activeJob = job.status === "running" ? job : null;
      renderJob(job);
      if (job.status === "running") {
        pollTimer = setTimeout(() => poll(jobId), 700);
      } else {
        pollTimer = null;
      }
    } catch (error) {
      if (destroyed) return;
      toast(error.message, "error", "读取采样结果失败");
    }
  }

  async function generate() {
    if (submitting) return;
    const cp = currentCheckpoint();
    if (!cp || !cp.meta) {
      toast("请选择一个可用的检查点", "warning");
      return;
    }
    if (cp.active) {
      toast("该检查点正在训练，暂时不能采样", "warning");
      return;
    }
    const values = formValues();
    if (!values.checkpoint) return;
    if (values.max_new_tokens < 1 || values.max_new_tokens > 4000) {
      toast("最大新 token 必须在 1 到 4000 之间", "warning");
      return;
    }
    submitting = true;
    const button = view.querySelector("#sample-submit");
    if (button) {
      button.disabled = true;
      button.innerHTML = `${spinner(14)}<span>生成中…</span>`;
    }
    try {
      const result = await api.post("/api/samples", values);
      lastJob = result.job;
      activeJob = result.job;
      renderJob(result.job);
      setResultActions(result.job);
      poll(result.job.id);
    } catch (error) {
      toast(error.message, "error", "采样失败");
      setSubmitState();
    } finally {
      submitting = false;
    }
  }

  async function cancelJob() {
    if (!lastJob?.id) return;
    try {
      const data = await api.del(`/api/samples/${encodeURIComponent(lastJob.id)}`);
      lastJob = data.job;
      renderJob(lastJob);
      poll(lastJob.id);
    } catch (error) {
      toast(error.message, "error", "取消失败");
    }
  }

  load();

  return () => {
    destroyed = true;
    clearTimeout(pollTimer);
  };
}
