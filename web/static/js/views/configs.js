/* 配置查看与编辑。 */

import { api } from "../api.js";
import {
  confirmDialog,
  debounce,
  escapeHtml,
  icon,
  loadingBlock,
  promptDialog,
  toast,
} from "../utils.js";

const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]*\.py$/;

function normalizeName(name) {
  const trimmed = String(name || "").trim();
  if (!trimmed) return "";
  return trimmed.endsWith(".py") ? trimmed : `${trimmed}.py`;
}

function template(system) {
  const device = system?.torch?.recommended_device || "cpu";
  const dtype = device === "cuda" ? "bfloat16" : device === "mps" ? "float16" : "float32";
  return `# 自定义 nanoGPT 配置
# 在 Web 控制台中编辑，保存后可用于新建训练

out_dir = 'data/out/out-custom'
dataset = 'shakespeare_char'
init_from = 'scratch'
device = '${device}'
dtype = '${dtype}'
compile = False

batch_size = 64
block_size = 256
gradient_accumulation_steps = 1

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4
warmup_iters = 100
beta2 = 0.99

eval_interval = 250
eval_iters = 200
log_interval = 10
always_save_checkpoint = False
`;
}

export function renderConfigs(view, initialName = null) {
  let destroyed = false;
  let configs = [];
  let system = null;
  let selectedName = null;
  let draft = "";
  let lastSaved = "";
  let dirty = false;
  let filtering = "";
  let validation = null;
  let loadError = null;

  const beforeUnload = (event) => {
    if (!dirty) return;
    event.preventDefault();
    event.returnValue = "";
  };
  window.addEventListener("beforeunload", beforeUnload);

  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">CONFIG</div><h1>配置</h1><p class="subtitle">查看和编辑 config/*.py。保存后可直接用于新建训练。</p></div></div>
    <div class="card"><div class="card-body">${loadingBlock("读取配置…")}</div></div>`;

  async function load() {
    try {
      const [data, sys] = await Promise.all([api.get("/api/configs"), api.get("/api/system")]);
      if (destroyed) return;
      configs = data.configs || [];
      system = sys;
      const wanted = initialName ? normalizeName(initialName) : null;
      const found = configs.find((item) => item.name === wanted) || configs[0];
      selectedName = found?.name || null;
      applySelected();
      renderPage();
    } catch (error) {
      if (destroyed) return;
      loadError = error;
      renderPage();
    }
  }

  function selectedConfig() {
    return configs.find((item) => item.name === selectedName) || null;
  }

  function applySelected() {
    const config = selectedConfig();
    draft = config?.raw || "";
    lastSaved = draft;
    dirty = false;
    validation = config ? { ok: !config.error, error: config.error, values: config.values || {} } : null;
  }

  function filteredConfigs() {
    if (!filtering) return configs;
    const query = filtering.toLowerCase();
    return configs.filter((item) => item.name.toLowerCase().includes(query));
  }

  function renderPage() {
    if (loadError) {
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">CONFIG</div><h1>配置</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取配置</div><div class="error-message">${escapeHtml(loadError.message)}</div><button class="btn ghost sm" id="config-retry">重试</button></div></div>`;
      view.querySelector("#config-retry")?.addEventListener("click", () => {
        loadError = null;
        view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock()}</div></div>`;
        load();
      });
      return;
    }
    const config = selectedConfig();
    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">CONFIG</div><h1>配置</h1><p class="subtitle">配置文件本质上就是 Python 脚本。控制台只执行静态解析，启动训练时才真正运行。</p></div>
        <div class="page-actions"><button class="btn primary" data-action="new-config">${icon("plus", 16)} 新建配置</button></div>
      </div>
      <div class="config-layout">
        <section class="card list-panel">
          <div class="list-search"><label class="search-box">${icon("search", 14)}<input class="input" id="config-search" placeholder="搜索配置文件…" value="${escapeHtml(filtering)}"></label></div>
          <div class="list-items" id="config-list">
            ${filteredConfigs().map((item) => `<button class="list-item ${item.name === selectedName ? "active" : ""}" data-config="${escapeHtml(item.name)}">
              <span class="item-main"><span class="item-name">${escapeHtml(item.name)}</span><span class="item-sub">${item.error ? "解析失败" : `${Object.keys(item.values || {}).length} 项可解析`}</span></span>
              ${item.error ? '<span class="item-dot" title="存在语法错误"></span>' : ""}
            </button>`).join("") || `<div class="empty-state" style="padding:28px 12px"><div class="empty-desc">没有匹配的配置。</div></div>`}
          </div>
        </section>
        <section class="card">
          ${config ? editorHtml(config) : `<div class="card-body">${emptyStateHtml()}</div>`}
        </section>
      </div>
    `;
    bindPage();
    if (config) updateEditorMeta();
  }

  function emptyStateHtml() {
    return `<div class="empty-state"><div class="empty-icon">${icon("config", 28)}</div><div class="empty-title">还没有配置文件</div><div class="empty-desc">config/ 目录下暂时没有 .py 配置，可以新建一个。</div><div class="empty-action"><button class="btn primary" data-action="new-config">${icon("plus", 16)} 新建配置</button></div></div>`;
  }

  function editorHtml(config) {
    return `<div class="card-header">
      <div><div class="card-title">${icon("file", 15)} ${escapeHtml(config.name)}</div><div class="card-subtitle">config/${escapeHtml(config.name)}</div></div>
      <div class="card-actions">
        <button class="btn ghost sm" data-action="revert" ${dirty ? "" : "disabled"}>${icon("refresh", 14)} 还原</button>
        <button class="btn ghost sm" data-action="save-as">${icon("copy", 14)} 另存为</button>
        <button class="btn primary sm" data-action="save" ${dirty ? "" : "disabled"}>${icon("check", 14)} 保存</button>
      </div>
    </div>
    <div class="card-body">
      <div class="editor-wrap">
        <div class="editor-toolbar">
          <span class="editor-file">${icon("file", 14)} ${escapeHtml(config.name)}</span>
          <span class="editor-status" id="editor-status"></span>
        </div>
        <textarea class="code-editor" id="config-editor" spellcheck="false" wrap="off">${escapeHtml(draft)}</textarea>
        <div id="editor-error" class="editor-error" ${validation && !validation.ok ? "" : "hidden"}>${escapeHtml(validation?.error || "")}</div>
      </div>
      <div class="form-section" style="margin-top:18px">
        <div class="form-section-title"><h3>静态解析结果</h3><span class="muted" id="parsed-count"></span></div>
        <div class="parsed-values" id="parsed-values">${parsedValuesHtml()}</div>
      </div>
      <div class="info-box" style="margin-top:16px">${icon("info", 17)}<div>保存只会写入 <code>config/</code> 目录。训练启动时才会执行配置；控制台本身不会执行编辑器里的代码。</div></div>
    </div>`;
  }

  function parsedValuesHtml() {
    const values = validation?.values || {};
    const keys = Object.keys(values).sort();
    if (!keys.length) return `<div class="muted small">没有可静态解析的顶层赋值（动态表达式会被跳过）。</div>`;
    return `<div class="table-wrap"><table class="kv-table">${keys.map((key) => `<tr><td>${escapeHtml(key)}</td><td>${escapeHtml(JSON.stringify(values[key]))}</td></tr>`).join("")}</table></div>`;
  }

  function updateEditorMeta() {
    const editor = view.querySelector("#config-editor");
    const status = view.querySelector("#editor-status");
    const parsedCount = view.querySelector("#parsed-count");
    if (editor && status) {
      const lines = editor.value.split("\n").length;
      status.textContent = `${lines} 行 · ${editor.value.length} 字符 · ${dirty ? "未保存" : "已保存"}`;
    }
    if (parsedCount) parsedCount.textContent = `${Object.keys(validation?.values || {}).length} 项`;
    const error = view.querySelector("#editor-error");
    if (error) {
      error.hidden = !(validation && !validation.ok);
      if (validation && !validation.ok) error.textContent = validation.error || "语法错误";
    }
    const saveButton = view.querySelector('[data-action="save"]');
    if (saveButton) saveButton.disabled = !dirty;
    const revertButton = view.querySelector('[data-action="revert"]');
    if (revertButton) revertButton.disabled = !dirty;
  }

  const validateDebounced = debounce(async () => {
    if (!selectedName) return;
    try {
      const result = await api.post("/api/configs/validate", { content: draft });
      if (destroyed) return;
      validation = result;
      const parsed = view.querySelector("#parsed-values");
      if (parsed) parsed.innerHTML = parsedValuesHtml();
      updateEditorMeta();
    } catch (error) {
      toast(error.message, "error", "语法检查失败");
    }
  }, 450);

  function setDraft(raw) {
    draft = raw;
    dirty = draft !== lastSaved;
    updateEditorMeta();
    validateDebounced();
  }

  async function selectConfig(name) {
    if (name === selectedName) return;
    if (dirty) {
      const ok = await confirmDialog({
        title: "放弃未保存的修改？",
        message: "当前配置有未保存的内容，切换后会丢失。",
        confirmText: "放弃修改",
        danger: true,
      });
      if (!ok) return;
    }
    selectedName = name;
    applySelected();
    renderPage();
  }

  async function save() {
    if (!selectedName) return;
    try {
      const result = await api.put(`/api/configs/${encodeURIComponent(selectedName)}`, { content: draft });
      const index = configs.findIndex((item) => item.name === selectedName);
      if (index >= 0) configs[index] = result;
      lastSaved = draft;
      dirty = false;
      validation = { ok: !result.error, error: result.error, values: result.values || {} };
      renderPage();
      toast(`已保存 config/${selectedName}`, "success");
    } catch (error) {
      toast(error.message, "error", "保存失败");
    }
  }

  async function saveAs() {
    const name = normalizeName(await promptDialog({
      title: "另存为配置",
      label: "文件名",
      value: selectedName ? selectedName.replace(/\.py$/, "-copy.py") : "my-config.py",
      hint: "文件名必须以 .py 结尾，只能包含字母、数字、点、下划线和短横线",
      confirmText: "保存",
    }));
    if (!name) return;
    if (!NAME_RE.test(name)) {
      toast("文件名不合法", "error");
      return;
    }
    try {
      const result = await api.post("/api/configs", { name, content: draft });
      configs.push(result);
      configs.sort((a, b) => a.name.localeCompare(b.name));
      selectedName = result.name;
      applySelected();
      renderPage();
      toast(`已创建 config/${result.name}`, "success");
    } catch (error) {
      toast(error.message, "error", "另存为失败");
    }
  }

  async function newConfig() {
    const name = normalizeName(await promptDialog({
      title: "新建配置",
      label: "文件名",
      value: "my-config.py",
      hint: "例如 train_shakespeare_char_copy.py",
      confirmText: "创建",
    }));
    if (!name) return;
    if (!NAME_RE.test(name)) {
      toast("文件名不合法", "error");
      return;
    }
    try {
      const result = await api.post("/api/configs", { name, content: template(system) });
      configs.push(result);
      configs.sort((a, b) => a.name.localeCompare(b.name));
      selectedName = result.name;
      applySelected();
      renderPage();
      toast(`已创建 config/${result.name}`, "success");
    } catch (error) {
      toast(error.message, "error", "创建失败");
    }
  }

  function bindPage() {
    view.querySelector("#config-search")?.addEventListener("input", (event) => {
      filtering = event.target.value;
      const list = view.querySelector("#config-list");
      if (!list) return;
      const filtered = filteredConfigs();
      list.innerHTML = filtered.map((item) => `<button class="list-item ${item.name === selectedName ? "active" : ""}" data-config="${escapeHtml(item.name)}">
        <span class="item-main"><span class="item-name">${escapeHtml(item.name)}</span><span class="item-sub">${item.error ? "解析失败" : `${Object.keys(item.values || {}).length} 项可解析`}</span></span>
        ${item.error ? '<span class="item-dot"></span>' : ""}
      </button>`).join("") || `<div class="empty-state" style="padding:28px 12px"><div class="empty-desc">没有匹配的配置。</div></div>`;
      bindListButtons();
    });
    bindListButtons();
    const editor = view.querySelector("#config-editor");
    if (editor) {
      editor.addEventListener("input", () => setDraft(editor.value));
    }
    view.querySelectorAll("[data-action]").forEach((button) => {
      const action = button.dataset.action;
      if (action === "save") button.addEventListener("click", save);
      else if (action === "save-as") button.addEventListener("click", saveAs);
      else if (action === "new-config") button.addEventListener("click", newConfig);
      else if (action === "revert") {
        button.addEventListener("click", () => {
          if (!dirty) return;
          draft = lastSaved;
          dirty = false;
          const editorNode = view.querySelector("#config-editor");
          if (editorNode) editorNode.value = draft;
          validateDebounced();
          updateEditorMeta();
        });
      }
    });
  }

  function bindListButtons() {
    view.querySelectorAll("[data-config]").forEach((node) => {
      node.addEventListener("click", () => selectConfig(node.dataset.config));
    });
  }

  load();

  return () => {
    destroyed = true;
    window.removeEventListener("beforeunload", beforeUnload);
    validateDebounced.cancel();
  };
}
