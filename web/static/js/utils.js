/* 通用工具：格式化、弹窗、toast、图标、状态。 */

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function fmtNumber(value, digits = 0) {
  if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString("zh-CN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtLoss(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toFixed(4);
}

export function fmtPercent(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${Number(value).toFixed(digits)}%`;
}

export function fmtFlops(tflops) {
  if (tflops === null || tflops === undefined || Number.isNaN(Number(tflops))) return "—";
  const value = Number(tflops);
  if (!Number.isFinite(value) || value <= 0) return "—";
  if (value >= 1) return `${value.toFixed(2)} TFLOPS`;
  if (value >= 1e-3) return `${(value * 1e3).toFixed(2)} GFLOPS`;
  if (value >= 1e-6) return `${(value * 1e6).toFixed(1)} MFLOPS`;
  return `${value.toExponential(2)} TFLOPS`;
}

export function fmtBytes(bytes) {
  if (!bytes || Number(bytes) <= 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = Number(bytes);
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[index]}`;
}

export function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "—";
  const raw = Math.max(0, Number(seconds));
  if (raw < 10) return `${raw.toFixed(1)}s`;
  const total = Math.max(0, Math.round(raw));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  const secs = total % 60;
  if (minutes < 60) return `${minutes}分 ${secs.toString().padStart(2, "0")}秒`;
  const hours = Math.floor(minutes / 60);
  const mins = minutes % 60;
  if (hours < 24) return `${hours}小时 ${mins}分`;
  const days = Math.floor(hours / 24);
  return `${days}天 ${hours % 24}小时`;
}

export function fmtDate(timestamp) {
  if (!timestamp) return "—";
  const date = new Date(Number(timestamp) * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function fmtDateFull(timestamp) {
  if (!timestamp) return "—";
  const date = new Date(Number(timestamp) * 1000);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString("zh-CN");
}

export function timeAgo(timestamp) {
  if (!timestamp) return "—";
  const seconds = Math.max(0, Date.now() / 1000 - Number(timestamp));
  if (seconds < 45) return "刚刚";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟前`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} 小时前`;
  if (seconds < 86400 * 7) return `${Math.floor(seconds / 86400)} 天前`;
  return fmtDate(timestamp);
}

export function fmtTokens(value) {
  if (!value) return "—";
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  return fmtNumber(value);
}

const STATUS = {
  running: { label: "运行中", cls: "running", dot: true },
  stopping: { label: "停止中", cls: "stopping", dot: true },
  completed: { label: "已完成", cls: "completed" },
  stopped: { label: "已停止", cls: "stopped" },
  failed: { label: "失败", cls: "failed" },
  interrupted: { label: "已中断", cls: "interrupted" },
  cancelled: { label: "已取消", cls: "stopped" },
  preparing: { label: "准备中", cls: "running", dot: true },
};

export function statusInfo(status) {
  return STATUS[status] || { label: status || "未知", cls: "unknown" };
}

export function statusBadge(status, overrideLabel = null) {
  const info = statusInfo(status);
  return `<span class="status-badge ${info.cls}">${
    info.dot ? '<span class="status-dot"></span>' : ""
  }${escapeHtml(overrideLabel || info.label)}</span>`;
}

export function debounce(fn, delay = 350) {
  let timer = null;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
  wrapped.cancel = () => clearTimeout(timer);
  return wrapped;
}

export function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(String(text));
  }
  return new Promise((resolve, reject) => {
    const area = document.createElement("textarea");
    area.value = String(text);
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      resolve();
    } catch (error) {
      reject(error);
    } finally {
      area.remove();
    }
  });
}

export function toast(message, type = "info", title = "") {
  const root = document.getElementById("toast-root");
  if (!root) return;
  const node = document.createElement("div");
  node.className = `toast ${type}`;
  const iconName = type === "success" ? "check" : type === "error" ? "alert" : "info";
  node.innerHTML = `
    <div class="toast-icon">${icon(iconName, 18)}</div>
    <div class="toast-content">
      ${title ? `<div class="toast-title">${escapeHtml(title)}</div>` : ""}
      <div class="toast-message">${escapeHtml(message)}</div>
    </div>
    <button class="toast-close" aria-label="关闭">${icon("x", 14)}</button>
  `;
  root.appendChild(node);
  const remove = () => {
    node.classList.add("leaving");
    setTimeout(() => node.remove(), 180);
  };
  node.querySelector(".toast-close").addEventListener("click", remove);
  setTimeout(remove, 4500);
}

export function spinner(size = 16) {
  return `<span class="spinner" style="width:${size}px;height:${size}px"></span>`;
}

export function loadingBlock(text = "加载中…") {
  return `<div class="loading-block">${spinner(18)}<span>${escapeHtml(text)}</span></div>`;
}

export function emptyState({ iconName = "sparkles", title = "暂无数据", description = "", action = "" } = {}) {
  return `<div class="empty-state">
    <div class="empty-icon">${icon(iconName, 30)}</div>
    <div class="empty-title">${escapeHtml(title)}</div>
    ${description ? `<div class="empty-desc">${escapeHtml(description)}</div>` : ""}
    ${action ? `<div class="empty-action">${action}</div>` : ""}
  </div>`;
}

export function errorBlock(error, retryId = "") {
  const message = error?.message || String(error || "未知错误");
  return `<div class="error-block">
    <div class="error-icon">${icon("alert", 20)}</div>
    <div>
      <div class="error-title">出错了</div>
      <div class="error-message">${escapeHtml(message)}</div>
      ${retryId ? `<button class="btn ghost sm" id="${escapeHtml(retryId)}">重试</button>` : ""}
    </div>
  </div>`;
}

function overlayShell(inner, { closeOnBackdrop = true } = {}) {
  const overlay = document.createElement("div");
  overlay.className = "overlay";
  overlay.innerHTML = inner;
  document.getElementById("modal-root").appendChild(overlay);
  document.body.classList.add("has-overlay");
  const close = () => {
    overlay.classList.add("leaving");
    setTimeout(() => {
      overlay.remove();
      if (!document.querySelector(".overlay")) document.body.classList.remove("has-overlay");
    }, 160);
  };
  if (closeOnBackdrop) {
    overlay.addEventListener("mousedown", (event) => {
      if (event.target === overlay) close();
    });
  }
  requestAnimationFrame(() => overlay.classList.add("visible"));
  return { overlay, close };
}

export function confirmDialog({
  title = "确认操作",
  message = "",
  confirmText = "确认",
  cancelText = "取消",
  danger = false,
  requireText = null,
  requireLabel = "请输入确认文本",
} = {}) {
  return new Promise((resolve) => {
    const needText = requireText !== null && requireText !== undefined;
    const { overlay, close } = overlayShell(`
      <div class="modal" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3>${escapeHtml(title)}</h3>
          <button class="icon-btn modal-close" aria-label="关闭">${icon("x", 18)}</button>
        </div>
        <div class="modal-body">
          ${message ? `<p class="modal-message">${escapeHtml(message)}</p>` : ""}
          ${needText ? `<label class="field modal-require">
            <span>${escapeHtml(requireLabel)}</span>
            <input type="text" class="input" autocomplete="off" spellcheck="false" placeholder="${escapeHtml(requireText)}">
            <small>输入 <code>${escapeHtml(requireText)}</code> 以确认</small>
          </label>` : ""}
        </div>
        <div class="modal-footer">
          <button class="btn ghost modal-cancel">${escapeHtml(cancelText)}</button>
          <button class="btn ${danger ? "danger" : "primary"} modal-confirm" ${needText ? "disabled" : ""}>${escapeHtml(confirmText)}</button>
        </div>
      </div>
    `);
    const confirmBtn = overlay.querySelector(".modal-confirm");
    const input = overlay.querySelector(".modal-require input");
    let done = false;
    const finish = (value) => {
      if (done) return;
      done = true;
      close();
      document.removeEventListener("keydown", onKey);
      setTimeout(() => resolve(value), 0);
    };
    const onKey = (event) => {
      if (event.key === "Escape") finish(false);
      if (event.key === "Enter" && !confirmBtn.disabled) finish(true);
    };
    if (input) {
      input.addEventListener("input", () => {
        confirmBtn.disabled = input.value !== requireText;
      });
      setTimeout(() => input.focus(), 30);
    } else {
      setTimeout(() => confirmBtn.focus(), 30);
    }
    overlay.querySelector(".modal-close").addEventListener("click", () => finish(false));
    overlay.querySelector(".modal-cancel").addEventListener("click", () => finish(false));
    confirmBtn.addEventListener("click", () => finish(true));
    document.addEventListener("keydown", onKey);
  });
}

export function promptDialog({
  title = "输入",
  label = "",
  value = "",
  placeholder = "",
  confirmText = "确定",
  hint = "",
} = {}) {
  return new Promise((resolve) => {
    const { overlay, close } = overlayShell(`
      <div class="modal modal-small" role="dialog" aria-modal="true">
        <div class="modal-header">
          <h3>${escapeHtml(title)}</h3>
          <button class="icon-btn modal-close" aria-label="关闭">${icon("x", 18)}</button>
        </div>
        <div class="modal-body">
          <label class="field">
            ${label ? `<span>${escapeHtml(label)}</span>` : ""}
            <input class="input" type="text" value="${escapeHtml(value)}" placeholder="${escapeHtml(placeholder)}" spellcheck="false" autocomplete="off">
            ${hint ? `<small>${escapeHtml(hint)}</small>` : ""}
          </label>
        </div>
        <div class="modal-footer">
          <button class="btn ghost modal-cancel">取消</button>
          <button class="btn primary modal-confirm">${escapeHtml(confirmText)}</button>
        </div>
      </div>
    `);
    const input = overlay.querySelector("input");
    let done = false;
    const finish = (result) => {
      if (done) return;
      done = true;
      close();
      document.removeEventListener("keydown", onKey);
      setTimeout(() => resolve(result), 0);
    };
    const submit = () => finish(input.value.trim());
    const onKey = (event) => {
      if (event.key === "Escape") finish(null);
      if (event.key === "Enter") submit();
    };
    overlay.querySelector(".modal-close").addEventListener("click", () => finish(null));
    overlay.querySelector(".modal-cancel").addEventListener("click", () => finish(null));
    overlay.querySelector(".modal-confirm").addEventListener("click", submit);
    document.addEventListener("keydown", onKey);
    setTimeout(() => {
      input.focus();
      input.select();
    }, 30);
  });
}

export function openDrawer({ title, subtitle = "", content = "", footer = "", onClose = null, width = 860 }) {
  const overlay = document.createElement("div");
  overlay.className = "overlay drawer-overlay";
  overlay.innerHTML = `
    <aside class="drawer" style="--drawer-width:${width}px" role="dialog" aria-modal="true">
      <header class="drawer-header">
        <div>
          <h2>${escapeHtml(title)}</h2>
          ${subtitle ? `<p>${escapeHtml(subtitle)}</p>` : ""}
        </div>
        <button class="icon-btn drawer-close" aria-label="关闭">${icon("x", 20)}</button>
      </header>
      <div class="drawer-body"></div>
      <footer class="drawer-footer"></footer>
    </aside>
  `;
  document.getElementById("modal-root").appendChild(overlay);
  document.body.classList.add("has-overlay");
  const body = overlay.querySelector(".drawer-body");
  const footerNode = overlay.querySelector(".drawer-footer");
  if (typeof content === "string") body.innerHTML = content;
  else if (content) body.appendChild(content);
  if (typeof footer === "string") footerNode.innerHTML = footer;
  else if (footer) footerNode.appendChild(footer);

  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    overlay.classList.add("leaving");
    document.removeEventListener("keydown", onKey);
    setTimeout(() => {
      overlay.remove();
      if (!document.querySelector(".overlay")) document.body.classList.remove("has-overlay");
      if (onClose) onClose();
    }, 180);
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  overlay.querySelector(".drawer-close").addEventListener("click", close);
  overlay.addEventListener("mousedown", (event) => {
    if (event.target === overlay) close();
  });
  document.addEventListener("keydown", onKey);
  requestAnimationFrame(() => overlay.classList.add("visible"));
  return { close, body, footer: footerNode, overlay };
}

const ICONS = {
  train: '<path d="M4 19V5m0 14h16M7.5 15.5l3.2-4.2 3 2.7 4.3-6.5"/>',
  sample: '<path d="M12 3l1.6 4.4L18 9l-4.4 1.6L12 15l-1.6-4.4L6 9l4.4-1.6L12 3z"/><path d="M18.5 14.5l.9 2.4 2.4.9-2.4.9-.9 2.4-.9-2.4-2.4-.9 2.4-.9.9-2.4z"/><path d="M5 16.5l.6 1.6 1.6.6-1.6.6L5 21l-.6-1.7L2.8 18.7l1.6-.6L5 16.5z"/>',
  config: '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h7M15 18h5"/><circle cx="15" cy="6" r="2"/><circle cx="8" cy="12" r="2"/><circle cx="12" cy="18" r="2"/>',
  data: '<ellipse cx="12" cy="5.5" rx="7.5" ry="3"/><path d="M4.5 5.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6"/><path d="M4.5 11.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6"/>',
  checkpoint: '<path d="M5 4.5h11.5L19 7v12.5H5z"/><path d="M8 4.5v5h7v-5M8 19.5v-6h8v6"/>',
  system: '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  refresh: '<path d="M20 11a8 8 0 1 0-2.3 6.1"/><path d="M20 4v7h-7"/>',
  download: '<path d="M12 3v12M7 10l5 5 5-5M5 21h14"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6.5 7l.8 13h9.4l.8-13M10 11v5M14 11v5"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  play: '<path d="M8 5v14l11-7z"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>',
  moon: '<path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 9v5M12 17h.01"/>',
  check: '<path d="M5 12l5 5L20 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7h.01"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
  folder: '<path d="M3 7.5A1.5 1.5 0 0 1 4.5 6H10l2 2h7.5A1.5 1.5 0 0 1 21 9.5v8A1.5 1.5 0 0 1 19.5 19h-15A1.5 1.5 0 0 1 3 17.5z"/>',
  chart: '<path d="M4 20V4M4 20h16M8 16l3-5 3 3 5-8"/>',
  sparkles: '<path d="M12 3l1.4 4.1L17.5 8.5l-4.1 1.4L12 14l-1.4-4.1-4.1-1.4 4.1-1.4L12 3z"/><path d="M18 15l.7 2.3L21 18l-2.3.7L18 21l-.7-2.3L15 18l2.3-.7L18 15z"/>',
  back: '<path d="M15 5l-7 7 7 7"/>',
  external: '<path d="M14 4h6v6M20 4l-9 9M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
  file: '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
  chevronRight: '<path d="M9 6l6 6-6 6"/>',
};

export function icon(name, size = 18, cls = "") {
  const body = ICONS[name] || ICONS.sparkles;
  return `<svg class="icon ${cls}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

export function percentOf(value, total) {
  if (!total || Number(total) <= 0) return 0;
  return Math.max(0, Math.min(100, (Number(value) / Number(total)) * 100));
}

export function progressBar(percent, cls = "") {
  return `<div class="progress-track ${cls}"><div class="progress-fill" style="width:${Math.max(0, Math.min(100, percent))}%"></div></div>`;
}

export function truncate(value, length = 80) {
  const text = String(value ?? "");
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

export function formatApiError(error) {
  if (!error) return "未知错误";
  if (typeof error === "string") return error;
  if (error.message) return error.message;
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}

export function setButtonLoading(button, loading, text = "请稍候…") {
  if (!button) return;
  if (loading) {
    button.dataset.originalHtml = button.innerHTML;
    button.disabled = true;
    button.innerHTML = `${spinner(14)}<span>${escapeHtml(text)}</span>`;
  } else {
    if (button.dataset.originalHtml) button.innerHTML = button.dataset.originalHtml;
    button.disabled = false;
  }
}
