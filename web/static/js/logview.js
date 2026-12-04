/* 日志查看器。 */

function classifyLine(line) {
  if (/Traceback \(most recent call last\)|^\w*(Error|Exception):|RuntimeError|CUDA error|MPS backend/i.test(line)) {
    return "error";
  }
  if (/saving checkpoint/i.test(line)) return "success";
  if (/^\s*step \d+:/.test(line)) return "eval";
  if (/^\s*iter \d+:/.test(line)) return "iter";
  if (/Overriding:|Initializing|Resuming|compiling/i.test(line)) return "meta";
  if (/warning|警告/i.test(line)) return "warn";
  return "";
}

export class LogView {
  constructor(container, { maxLines = 4000, onChange = null } = {}) {
    this.container = container;
    this.maxLines = maxLines;
    this.onChange = onChange;
    this.lines = [];
    this.query = "";
    this.autoscroll = true;
    this.container.classList.add("log-view");
    this.container.textContent = "";
    this._empty = document.createElement("div");
    this._empty.className = "log-empty";
    this._empty.textContent = "暂无日志输出";
    this.container.appendChild(this._empty);
  }

  setLines(lines = []) {
    this.lines = lines.slice(-this.maxLines);
    this._renderAll();
  }

  append(line) {
    if (!line) return;
    this.lines.push(line);
    if (this.lines.length > this.maxLines) this.lines.splice(0, this.lines.length - this.maxLines);
    this._notify();
    if (this.query && !line.toLowerCase().includes(this.query.toLowerCase())) return;
    this._appendNode(line);
    this._trimDom();
    if (this.autoscroll) this._scrollBottom();
  }

  appendMany(lines = []) {
    if (!lines.length) return;
    if (this._empty.parentNode) this._empty.remove();
    const fragment = document.createDocumentFragment();
    for (const line of lines) {
      if (!line) continue;
      this.lines.push(line);
      if (this.query && !line.toLowerCase().includes(this.query.toLowerCase())) continue;
      fragment.appendChild(this._makeNode(line));
    }
    if (this.lines.length > this.maxLines) this.lines.splice(0, this.lines.length - this.maxLines);
    this.container.appendChild(fragment);
    this._trimDom();
    this._notify();
    if (this.autoscroll) this._scrollBottom();
  }

  setFilter(query) {
    this.query = String(query || "").trim();
    this._renderAll();
  }

  setAutoscroll(enabled) {
    this.autoscroll = Boolean(enabled);
    if (this.autoscroll) this._scrollBottom();
  }

  clear() {
    this.lines = [];
    this._renderAll();
  }

  _makeNode(line) {
    const node = document.createElement("div");
    node.className = `log-line ${classifyLine(line)}`.trim();
    node.textContent = line;
    return node;
  }

  _appendNode(line) {
    if (this._empty.parentNode) this._empty.remove();
    this.container.appendChild(this._makeNode(line));
  }

  _renderAll() {
    this.container.textContent = "";
    const fragment = document.createDocumentFragment();
    const query = this.query.toLowerCase();
    let count = 0;
    for (const line of this.lines) {
      if (query && !line.toLowerCase().includes(query)) continue;
      fragment.appendChild(this._makeNode(line));
      count += 1;
    }
    if (count === 0) {
      const empty = document.createElement("div");
      empty.className = "log-empty";
      empty.textContent = this.query ? "没有匹配的日志行" : "暂无日志输出";
      fragment.appendChild(empty);
    }
    this.container.appendChild(fragment);
    this._notify();
    if (this.autoscroll) this._scrollBottom();
  }

  _trimDom() {
    while (this.container.childElementCount > this.maxLines + 1) {
      this.container.firstElementChild.remove();
    }
  }

  _scrollBottom() {
    this.container.scrollTop = this.container.scrollHeight;
  }

  _notify() {
    if (this.onChange) this.onChange(this.lines.length);
  }

  destroy() {
    this.container.textContent = "";
  }
}
