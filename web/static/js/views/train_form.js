/* 新建训练 / 继续训练抽屉。 */

import { api } from "../api.js";
import { appState, navigate } from "../state.js";
import {
  confirmDialog,
  debounce,
  escapeHtml,
  fmtNumber,
  fmtTokens,
  icon,
  openDrawer,
  setButtonLoading,
  spinner,
  toast,
} from "../utils.js";

const FIELD_GROUPS = [
  {
    title: "模型与数据",
    hint: "模型结构参数",
    fields: [
      { key: "dataset", label: "数据集", type: "dataset" },
      { key: "gradient_accumulation_steps", label: "梯度累积步数", type: "int", min: 1, step: 1 },
      { key: "batch_size", label: "Batch size", type: "int", min: 1, step: 1 },
      { key: "block_size", label: "Block size（上下文长度）", type: "int", min: 8, step: 1 },
      { key: "n_layer", label: "层数 n_layer", type: "int", min: 1, step: 1 },
      { key: "n_head", label: "注意力头 n_head", type: "int", min: 1, step: 1 },
      { key: "n_embd", label: "隐藏维度 n_embd", type: "int", min: 1, step: 1 },
      { key: "dropout", label: "Dropout", type: "float", min: 0, step: 0.05 },
      { key: "bias", label: "Linear / LayerNorm 使用 bias", type: "bool" },
    ],
  },
  {
    title: "优化器与学习率",
    hint: "AdamW + 余弦衰减",
    fields: [
      { key: "max_iters", label: "max_iters", type: "int", min: 1, step: 1 },
      { key: "learning_rate", label: "最大学习率", type: "float", min: 0, step: "any" },
      { key: "min_lr", label: "最小学习率 min_lr", type: "float", min: 0, step: "any" },
      { key: "warmup_iters", label: "预热步数", type: "int", min: 0, step: 1 },
      { key: "lr_decay_iters", label: "学习率衰减步数", type: "int", min: 1, step: 1 },
      { key: "decay_lr", label: "余弦衰减学习率", type: "bool" },
      { key: "weight_decay", label: "Weight decay", type: "float", min: 0, step: "any" },
      { key: "beta1", label: "AdamW beta1", type: "float", min: 0, step: 0.01 },
      { key: "beta2", label: "AdamW beta2", type: "float", min: 0, step: 0.001 },
      { key: "grad_clip", label: "梯度裁剪", type: "float", min: 0, step: 0.1 },
    ],
  },
  {
    title: "评估与保存",
    hint: "日志和检查点",
    fields: [
      { key: "eval_interval", label: "评估间隔", type: "int", min: 1, step: 1 },
      { key: "eval_iters", label: "评估批次数 eval_iters", type: "int", min: 1, step: 1 },
      { key: "log_interval", label: "日志间隔", type: "int", min: 1, step: 1 },
      { key: "always_save_checkpoint", label: "每次评估后都保存检查点", type: "bool" },
      { key: "eval_only", label: "只评估一次后退出", type: "bool" },
      { key: "init_from", label: "初始化方式", type: "init" },
    ],
  },
  {
    title: "运行环境",
    hint: "MPS / CPU / CUDA",
    fields: [
      { key: "device", label: "设备", type: "device" },
      { key: "dtype", label: "dtype", type: "dtype" },
      { key: "compile", label: "使用 torch.compile", type: "bool" },
    ],
  },
  {
    title: "WandB",
    hint: "可选日志服务",
    fields: [
      { key: "wandb_log", label: "启用 wandb", type: "bool" },
      { key: "wandb_project", label: "wandb project", type: "text" },
      { key: "wandb_run_name", label: "wandb run name", type: "text" },
    ],
  },
];

const INIT_OPTIONS = ["scratch", "resume", "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"];
const DTYPE_OPTIONS = ["float32", "float16", "bfloat16"];

function configStem(name) {
  return name ? name.replace(/\.py$/, "") : "nanoGPT";
}

function formatCommand(command = []) {
  return command.join(" ");
}

function applyRecommended(values, system, isResume) {
  const torch = system?.torch || {};
  const device = String(values.device || "");
  if (device.startsWith("cuda") && !torch.cuda) {
    values.device = torch.mps ? "mps" : "cpu";
  }
  if (String(values.device).startsWith("mps")) {
    values.compile = false;
  }
  if (String(values.device) === "cpu") {
    values.compile = false;
    if (values.dtype === "float16" || values.dtype === "bfloat16") values.dtype = "float32";
  }
  if (isResume) values.init_from = "resume";
  return values;
}

function suggestOutDir(base) {
  const now = new Date();
  const stamp = [
    String(now.getMonth() + 1).padStart(2, "0"),
    String(now.getDate()).padStart(2, "0"),
    "-",
    String(now.getHours()).padStart(2, "0"),
    String(now.getMinutes()).padStart(2, "0"),
    String(now.getSeconds()).padStart(2, "0"),
  ].join("");
  return `${String(base || "out").replace(/-+$/, "")}-${stamp}`;
}

function fieldControl(field, values, datasets, system, locked) {
  const value = values[field.key];
  const disabled = locked ? "disabled" : "";
  const hint = field.hint ? `<small>${escapeHtml(field.hint)}</small>` : "";

  if (field.type === "bool") {
    return `<label class="field checkbox-field">
      <input type="checkbox" data-key="${escapeHtml(field.key)}" data-field-type="bool" ${value ? "checked" : ""} ${disabled}>
      <span>${escapeHtml(field.label)}</span>
    </label>`;
  }

  if (field.type === "dataset") {
    const known = datasets.map((item) => item.name);
    const options = [...new Set([...known, String(value || "")])].filter(Boolean);
    const optionsHtml = options.map((name) => {
      const item = datasets.find((ds) => ds.name === name);
      const suffix = item ? (item.ready ? " ✓ 已准备" : " · 未准备") : "";
      return `<option value="${escapeHtml(name)}" ${String(value) === name ? "selected" : ""}>${escapeHtml(name + suffix)}</option>`;
    }).join("");
    return `<label class="field">
      <span>${escapeHtml(field.label)}</span>
      <select class="select" data-key="${escapeHtml(field.key)}" data-field-type="text" ${disabled}>${optionsHtml}</select>
    </label>`;
  }

  if (field.type === "device") {
    const torch = system?.torch || {};
    const options = ["cpu"];
    if (torch.mps) options.unshift("mps");
    if (torch.cuda) options.unshift("cuda");
    if (value && !options.includes(String(value))) options.push(String(value));
    const html = options.map((name) => `<option value="${escapeHtml(name)}" ${String(value) === name ? "selected" : ""}>${escapeHtml(name)}</option>`).join("");
    return `<label class="field">
      <span>${escapeHtml(field.label)}</span>
      <select class="select" data-key="${escapeHtml(field.key)}" data-field-type="text" ${disabled}>${html}</select>
      <small>本机推荐：${escapeHtml(torch.recommended_device || "cpu")}</small>
    </label>`;
  }

  if (field.type === "dtype") {
    const options = DTYPE_OPTIONS.includes(String(value)) ? DTYPE_OPTIONS : [...DTYPE_OPTIONS, String(value)];
    return `<label class="field">
      <span>${escapeHtml(field.label)}</span>
      <select class="select" data-key="${escapeHtml(field.key)}" data-field-type="text" ${disabled}>
        ${options.map((name) => `<option value="${escapeHtml(name)}" ${String(value) === name ? "selected" : ""}>${escapeHtml(name)}</option>`).join("")}
      </select>
    </label>`;
  }

  if (field.type === "init") {
    const options = INIT_OPTIONS.includes(String(value)) ? INIT_OPTIONS : [...INIT_OPTIONS, String(value)];
    return `<label class="field">
      <span>${escapeHtml(field.label)}</span>
      <select class="select" data-key="${escapeHtml(field.key)}" data-field-type="text" ${disabled}>
        ${options.map((name) => `<option value="${escapeHtml(name)}" ${String(value) === name ? "selected" : ""}>${escapeHtml(name)}</option>`).join("")}
      </select>
      <small>继续已有训练时使用 resume</small>
    </label>`;
  }

  if (field.type === "int" || field.type === "float") {
    const step = field.step ?? (field.type === "int" ? 1 : "any");
    return `<label class="field">
      <span>${escapeHtml(field.label)}</span>
      <input class="input mono" type="number" data-key="${escapeHtml(field.key)}" data-field-type="${field.type}" value="${escapeHtml(value ?? "")}" step="${step}" ${field.min !== undefined ? `min="${field.min}"` : ""} ${disabled}>
      ${hint}
    </label>`;
  }

  return `<label class="field">
    <span>${escapeHtml(field.label)}</span>
    <input class="input" type="text" data-key="${escapeHtml(field.key)}" data-field-type="text" value="${escapeHtml(value ?? "")}" ${disabled}>
    ${hint}
  </label>`;
}

export async function openTrainDrawer({ resumeRun = null, checkpoint = null, onStarted = null } = {}) {
  const isResume = Boolean(resumeRun || checkpoint);
  const drawer = openDrawer({
    title: isResume ? "继续训练" : "新建训练",
    subtitle: isResume ? "从检查点恢复，模型结构由检查点决定" : "选择配置并按需覆盖超参数",
    content: `<div class="loading-block">${spinner(18)}<span>读取配置和运行环境…</span></div>`,
    footer: `<span class="footer-info" id="train-footer-info"></span><button class="btn ghost" data-cancel>取消</button><button class="btn primary" data-start disabled>${icon("play", 15)} 启动训练</button>`,
    width: 900,
  });

  let configData;
  let datasetData;
  let system;
  try {
    [configData, datasetData, system] = await Promise.all([
      api.get("/api/configs"),
      api.get("/api/datasets"),
      api.get("/api/system"),
    ]);
  } catch (error) {
    drawer.body.innerHTML = `<div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法加载训练配置</div><div class="error-message">${escapeHtml(error.message)}</div></div></div>`;
    drawer.footer.querySelector("[data-start]")?.remove();
    drawer.footer.querySelector("[data-cancel]").textContent = "关闭";
    drawer.footer.querySelector("[data-cancel]").addEventListener("click", drawer.close);
    return;
  }
  appState.system = appState.system || system;

  const defaults = configData.defaults || {};
  const configs = configData.configs || [];
  const datasets = datasetData.datasets || [];
  const preferred = configs.find((item) => item.name === "train_shakespeare_char.py") || configs[0] || null;
  let configFile = isResume ? null : preferred?.name || null;
  let values = { ...defaults };
  let name = "";
  let advancedText = "{}";
  let preview = null;
  let previewRequestId = 0;
  let previewError = null;
  const resumedFrom = resumeRun?.id || checkpoint?.id || null;

  if (resumeRun) {
    values = { ...defaults, ...(resumeRun.effective_config || {}), ...(resumeRun.overrides || {}) };
    values.out_dir = resumeRun.out_dir || values.out_dir;
    values.init_from = "resume";
    name = `继续 · ${resumeRun.name}`;
  } else if (checkpoint) {
    values = { ...defaults, ...(checkpoint.meta?.config || {}) };
    values.out_dir = checkpoint.id;
    values.dataset = checkpoint.meta?.dataset || values.dataset;
    values.init_from = "resume";
    name = `续训 · ${checkpoint.id}`;
    if (!checkpoint.meta) {
      previewError = "无法读取检查点配置，请确认 torch 环境正常。";
    }
  } else {
    if (preferred) values = { ...defaults, ...(preferred.values || {}) };
    values.out_dir = suggestOutDir(values.out_dir);
    name = `${configStem(configFile)} · ${new Date().toLocaleDateString("zh-CN", { month: "2-digit", day: "2-digit" })}`;
  }
  applyRecommended(values, system, isResume);

  const startButton = () => drawer.footer.querySelector("[data-start]");
  const cancelButton = () => drawer.footer.querySelector("[data-cancel]");

  function renderBody() {
    const lockedOutDir = isResume;
    const basics = `
      <div class="form-section">
        <div class="form-section-title"><h3>运行</h3><span class="muted">控制台会记录日志、指标和命令</span></div>
        ${isResume ? `<div class="info-box" style="margin-bottom:14px">${icon("info", 16)}<div><span class="box-title">续训模式</span><br>输出目录、数据集和初始化方式已锁定；模型结构由检查点中的 model_args 决定。可以从检查点继续，也可以提高 max_iters 后继续训练。</div></div>` : ""}
        <div class="form-grid">
          <label class="field">
            <span>运行名称</span>
            <input class="input" id="run-name-input" type="text" value="${escapeHtml(name)}" placeholder="给这次训练起个名字">
            <small>只用于控制台展示</small>
          </label>
          <label class="field">
            <span>配置文件</span>
            ${isResume
              ? `<input class="input" value="继承运行 / 检查点配置" disabled>`
              : `<select class="select" id="config-select">
                  <option value="">（使用 train.py 默认值）</option>
                  ${configs.map((item) => `<option value="${escapeHtml(item.name)}" ${configFile === item.name ? "selected" : ""}>${escapeHtml(item.name)}</option>`).join("")}
                </select>`}
            <small>${isResume ? "续训时所有参数直接注入命令行" : "配置文件先执行，表单值会覆盖它"}</small>
          </label>
          <label class="field">
            <span>输出目录 out_dir</span>
            <input class="input mono" type="text" data-key="out_dir" data-field-type="text" value="${escapeHtml(values.out_dir)}" ${lockedOutDir ? "disabled" : ""}>
            <small>${lockedOutDir ? "续训必须使用检查点所在目录" : "默认带时间戳，避免覆盖已有检查点；可以手动修改"}</small>
          </label>
          ${fieldControl(FIELD_GROUPS[0].fields[0], values, datasets, system, isResume)}
        </div>
      </div>
    `;

    const sections = FIELD_GROUPS.map((group) => {
      const fields = group.fields
        .filter((field) => !(group.title === "模型与数据" && field.key === "dataset"))
        .map((field) => {
          const locked = isResume && ["n_layer", "n_head", "n_embd", "init_from"].includes(field.key);
          return fieldControl(field, values, datasets, system, locked);
        })
        .join("");
      return `<div class="form-section">
        <div class="form-section-title"><h3>${escapeHtml(group.title)}</h3><span class="muted">${escapeHtml(group.hint || "")}</span></div>
        <div class="form-grid">${fields}</div>
      </div>`;
    }).join("");

    drawer.body.innerHTML = `
      ${basics}
      ${sections}
      <div class="form-section">
        <div class="form-section-title"><h3>高级覆盖</h3><span class="muted">JSON 对象，会覆盖上方字段</span></div>
        <label class="field">
          <textarea class="textarea mono" id="advanced-overrides" spellcheck="false" style="min-height:88px">${escapeHtml(advancedText)}</textarea>
          <small>例如 {"wandb_log": true}。键必须是 train.py 中的配置项。</small>
        </label>
      </div>
      <div id="run-preview" class="run-preview"></div>
    `;

    if (!isResume) {
      drawer.body.querySelector("#config-select")?.addEventListener("change", (event) => {
        const selected = event.target.value;
        configFile = selected || null;
        const config = configs.find((item) => item.name === configFile);
        values = { ...defaults, ...(config?.values || {}) };
        values.out_dir = suggestOutDir(values.out_dir);
        applyRecommended(values, system, false);
        preview = null;
        previewError = null;
        if (!name || name.startsWith("nanoGPT ·") || name.includes(" · ")) {
          name = `${configStem(configFile)} · ${new Date().toLocaleDateString("zh-CN", { month: "2-digit", day: "2-digit" })}`;
        }
        renderBody();
        schedulePreview();
      });
    }

    drawer.body.querySelector("#run-name-input")?.addEventListener("input", (event) => {
      name = event.target.value;
    });
    drawer.body.querySelector("#advanced-overrides")?.addEventListener("input", (event) => {
      advancedText = event.target.value;
      schedulePreview();
    });
    drawer.body.querySelectorAll("[data-key]").forEach((control) => {
      control.addEventListener("change", () => {
        if (control.dataset.key === "out_dir" && isResume) return;
        if (control.dataset.key === "device") {
          values.device = control.value;
          if (control.value.startsWith("mps")) {
            const compile = drawer.body.querySelector('[data-key="compile"]');
            if (compile) {
              compile.checked = false;
              values.compile = false;
            }
          }
          if (control.value === "cpu" && ["float16", "bfloat16"].includes(values.dtype)) {
            const dtype = drawer.body.querySelector('[data-key="dtype"]');
            if (dtype) dtype.value = "float32";
            values.dtype = "float32";
          }
        }
        schedulePreview();
      });
    });
    renderPreview();
  }

  function readAdvanced() {
    const text = drawer.body.querySelector("#advanced-overrides")?.value ?? "{}";
    if (!text.trim()) return {};
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (error) {
      throw new Error(`高级覆盖不是合法 JSON：${error.message}`);
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("高级覆盖必须是一个 JSON 对象");
    }
    return parsed;
  }

  function collectOverrides() {
    const overrides = {};
    drawer.body.querySelectorAll("[data-key]").forEach((control) => {
      const key = control.dataset.key;
      const type = control.dataset.fieldType;
      if (type === "bool") {
        overrides[key] = control.checked;
        return;
      }
      const raw = control.value;
      if (raw === "" && type !== "text") return;
      if (type === "int") {
        const number = Number(raw);
        if (!Number.isFinite(number) || !Number.isInteger(number)) {
          throw new Error(`${key} 需要整数`);
        }
        overrides[key] = number;
      } else if (type === "float") {
        const number = Number(raw);
        if (!Number.isFinite(number)) throw new Error(`${key} 需要数字`);
        overrides[key] = number;
      } else {
        overrides[key] = raw;
      }
    });
    const advanced = readAdvanced();
    Object.assign(overrides, advanced);
    if (!overrides.out_dir) throw new Error("out_dir 不能为空");
    return overrides;
  }

  function previewHtml() {
    if (previewError) {
      return `<div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">配置有问题</div><div class="error-message">${escapeHtml(previewError)}</div></div></div>`;
    }
    if (!preview) {
      return `<div class="loading-block">${spinner(16)}<span>正在检查配置…</span></div>`;
    }
    const warnings = preview.warnings || [];
    const warningHtml = warnings.length
      ? `<div class="warning-box">${icon("alert", 17)}<div><div class="box-title">启动前注意</div><ul class="warning-list">${warnings.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul></div></div>`
      : `<div class="success-box">${icon("check", 17)}<div>配置检查通过，可以启动。</div></div>`;
    return `
      ${warningHtml}
      <div class="meta-grid" style="margin-top:12px">
        <div class="meta-item-card"><div class="label">输出目录</div><div class="value mono">${escapeHtml(preview.out_dir || "—")}${preview.out_dir_exists ? ' <span class="pill amber">已存在</span>' : ""}</div></div>
        <div class="meta-item-card"><div class="label">每步 token</div><div class="value mono">${fmtTokens(preview.tokens_per_iter)}</div></div>
        <div class="meta-item-card"><div class="label">计划步数</div><div class="value mono">${fmtNumber(preview.effective_config?.max_iters)}</div></div>
        <div class="meta-item-card"><div class="label">数据集</div><div class="value mono">${escapeHtml(preview.dataset || "—")} ${preview.dataset_ready ? '<span class="pill green">就绪</span>' : '<span class="pill red">未准备</span>'}</div></div>
      </div>
      <div class="field" style="margin-top:13px">
        <span>实际命令</span>
        <pre class="code-block">${escapeHtml(formatCommand(preview.command))}<button class="code-copy" data-copy-command title="复制命令">${icon("copy", 14)}</button></pre>
      </div>
    `;
  }

  function renderPreview() {
    const node = drawer.body.querySelector("#run-preview");
    if (node) {
      node.className = "run-preview";
      node.innerHTML = `<div class="form-section"><div class="form-section-title"><h3>预览</h3><span class="muted">命令和启动前检查</span></div>${previewHtml()}</div>`;
      node.querySelector("[data-copy-command]")?.addEventListener("click", async () => {
        if (!preview?.command) return;
        try {
          await navigator.clipboard.writeText(formatCommand(preview.command));
          toast("命令已复制", "success");
        } catch {
          toast("复制失败", "error");
        }
      });
    }
    const button = startButton();
    if (button) {
      button.disabled = !preview || previewError || !preview.dataset_ready;
    }
    const footerInfo = drawer.footer.querySelector("#train-footer-info");
    if (footerInfo) {
      if (previewError) {
        footerInfo.textContent = "配置有问题，无法启动";
      } else if (!preview) {
        footerInfo.textContent = "正在检查配置…";
      } else if (!preview.dataset_ready) {
        footerInfo.textContent = "数据集尚未准备";
      } else if (preview.out_dir_exists && String(preview.effective_config?.init_from) !== "resume") {
        footerInfo.textContent = "输出目录已存在，会再次确认";
      } else {
        footerInfo.textContent = `输出到 ${preview.out_dir}`;
      }
    }
  }

  const schedulePreview = debounce(async () => {
    const requestId = ++previewRequestId;
    let overrides;
    try {
      overrides = collectOverrides();
    } catch (error) {
      previewError = error.message;
      preview = null;
      renderPreview();
      return;
    }
    previewError = null;
    try {
      const data = await api.post("/api/runs/preview", {
        config_file: configFile,
        overrides,
      });
      if (requestId !== previewRequestId) return;
      preview = data;
      renderPreview();
    } catch (error) {
      if (requestId !== previewRequestId) return;
      preview = null;
      previewError = error.message;
      renderPreview();
    }
  }, 320);

  async function start() {
    const button = startButton();
    let overrides;
    try {
      overrides = collectOverrides();
    } catch (error) {
      previewError = error.message;
      preview = null;
      renderPreview();
      toast(error.message, "error", "配置有问题");
      return;
    }
    if (preview?.dataset_ready === false) {
      toast("数据集尚未准备，请先到“数据”页面准备数据", "warning");
      return;
    }
    let allowExisting = false;
    if (preview?.out_dir_exists && String(overrides.init_from) !== "resume") {
      const confirmed = await confirmDialog({
        title: "输出目录已存在",
        message: `目录 ${preview.out_dir} 已存在。继续启动可能会覆盖其中的 ckpt.pt，确定继续吗？`,
        confirmText: "仍然启动",
        danger: true,
      });
      if (!confirmed) return;
      allowExisting = true;
    }

    setButtonLoading(button, true, "启动中…");
    try {
      const result = await api.post("/api/runs", {
        name: name.trim() || null,
        config_file: configFile,
        overrides,
        allow_existing_out_dir: allowExisting,
        resumed_from: resumedFrom,
      });
      const run = result.run;
      drawer.close();
      toast(`训练已启动：${run.name}`, "success");
      if (onStarted) onStarted(run);
      else navigate(`/train/${encodeURIComponent(run.id)}`);
    } catch (error) {
      if (error.status === 409 && error.code === "out_dir_exists") {
        const confirmed = await confirmDialog({
          title: "输出目录已存在",
          message: `${error.message}\n\n确定要覆盖并继续启动吗？`,
          confirmText: "仍然启动",
          danger: true,
        });
        if (confirmed) {
          try {
            setButtonLoading(button, true, "启动中…");
            const result = await api.post("/api/runs", {
              name: name.trim() || null,
              config_file: configFile,
              overrides,
              allow_existing_out_dir: true,
              resumed_from: resumedFrom,
            });
            drawer.close();
            toast(`训练已启动：${result.run.name}`, "success");
            if (onStarted) onStarted(result.run);
            else navigate(`/train/${encodeURIComponent(result.run.id)}`);
            return;
          } catch (retryError) {
            previewError = retryError.message;
            renderPreview();
            toast(retryError.message, "error", "启动失败");
          }
        }
      } else {
        previewError = error.message;
        renderPreview();
        toast(error.message, "error", "启动失败");
      }
      setButtonLoading(button, false);
    }
  }

  startButton()?.addEventListener("click", start);
  cancelButton()?.addEventListener("click", drawer.close);

  renderBody();
  if (previewError) renderPreview();
  else schedulePreview();
}
