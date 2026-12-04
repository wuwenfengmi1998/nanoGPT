/* 系统信息页面。 */

import { api } from "../api.js";
import {
  copyText,
  escapeHtml,
  fmtBytes,
  fmtNumber,
  icon,
  loadingBlock,
  toast,
} from "../utils.js";

export function renderSystem(view) {
  let destroyed = false;
  let system = null;

  async function load() {
    try {
      const data = await api.get("/api/system");
      if (destroyed) return;
      system = data;
      renderPage();
    } catch (error) {
      if (destroyed) return;
      view.innerHTML = `<div class="page-head"><div><div class="eyebrow">SYSTEM</div><h1>系统</h1></div></div>
        <div class="error-block"><div class="error-icon">${icon("alert", 20)}</div><div><div class="error-title">无法读取系统信息</div><div class="error-message">${escapeHtml(error.message)}</div><button class="btn ghost sm" data-action="retry">重试</button></div></div>`;
    }
  }

  function infoRow(label, value, mono = false) {
    return `<div class="info-row"><span class="label">${escapeHtml(label)}</span><span class="value ${mono ? "mono" : ""}">${value}</span></div>`;
  }

  function pathRow(label, path) {
    return `<div class="info-row"><span class="label">${escapeHtml(label)}</span><span class="value mono pathline">${escapeHtml(path)}<button class="copy-mini" data-copy="${escapeHtml(path)}" title="复制">${icon("copy", 13)}</button></span></div>`;
  }

  function renderPage() {
    const torch = system.torch || {};
    const memory = system.memory;
    const disk = system.disk;
    const platform = system.platform || {};
    const python = system.python || {};
    const worker = python.worker || "";
    const serverCommand = `${worker.includes(" ") ? `"${worker}"` : worker} web/server.py --port 8000`;
    const devicePills = [];
    if (torch.mps) devicePills.push(`<span class="pill accent">MPS 可用</span>`);
    if (torch.cuda) devicePills.push(`<span class="pill green">CUDA 可用</span>`);
    if (!torch.mps && !torch.cuda) devicePills.push(`<span class="pill">仅 CPU</span>`);
    if (torch.error) devicePills.push(`<span class="pill red">torch 错误</span>`);

    view.innerHTML = `
      <div class="page-head">
        <div><div class="eyebrow">SYSTEM</div><h1>系统</h1><p class="subtitle">Python / PyTorch 环境、设备可用性和项目路径。</p></div>
        <div class="page-actions"><button class="btn ghost" data-action="refresh">${icon("refresh", 15)} 刷新</button></div>
      </div>
      <div class="info-grid">
        <section class="card">
          <div class="card-header"><div class="card-title">${icon("system", 16)} 计算设备</div><div class="card-actions">${devicePills.join("")}</div></div>
          <div class="card-body info-list">
            ${infoRow("torch 版本", escapeHtml(torch.version || "—"), true)}
            ${infoRow("推荐设备", escapeHtml(torch.recommended_device || "cpu"), true)}
            ${infoRow("CUDA", torch.cuda ? `可用 · ${(torch.cuda_devices || []).map(escapeHtml).join(", ") || "未知设备"}` : "不可用")}
            ${infoRow("MPS", torch.mps ? "可用" : "不可用")}
            ${torch.error ? `<div class="warning-box" style="margin-top:10px">${icon("alert", 17)}<div>${escapeHtml(torch.error)}</div></div>` : ""}
          </div>
        </section>
        <section class="card">
          <div class="card-header"><div class="card-title">${icon("file", 16)} Python 环境</div></div>
          <div class="card-body info-list">
            ${infoRow("Python", escapeHtml(python.version || "—"), true)}
            ${pathRow("服务解释器", python.executable || "—")}
            ${pathRow("训练解释器", worker || "—")}
            ${infoRow("控制台版本", escapeHtml(system.version || "—"), true)}
          </div>
        </section>
        <section class="card">
          <div class="card-header"><div class="card-title">${icon("folder", 16)} 项目路径</div></div>
          <div class="card-body info-list">
            ${pathRow("项目根目录", system.project_root || "—")}
            ${pathRow("运行记录", system.runs_dir || "—")}
            ${infoRow("运行总数", fmtNumber(system.runs?.total || 0))}
            ${infoRow("正在运行", fmtNumber(system.runs?.active || 0))}
          </div>
        </section>
        <section class="card">
          <div class="card-header"><div class="card-title">${icon("chart", 16)} 平台资源</div></div>
          <div class="card-body info-list">
            ${infoRow("系统", `${escapeHtml(platform.system || "—")} ${escapeHtml(platform.release || "")}`)}
            ${infoRow("架构", escapeHtml(platform.machine || "—"), true)}
            ${infoRow("CPU 核心", fmtNumber(system.cpu_count || 0))}
            ${infoRow("内存", memory ? `${fmtBytes(memory.available)} 可用 / ${fmtBytes(memory.total)} 总量` : "—")}
            ${infoRow("磁盘", disk ? `${fmtBytes(disk.free)} 可用 / ${fmtBytes(disk.total)} 总量` : "—")}
          </div>
        </section>
      </div>
      <section class="card about-card">
        <div class="card-header"><div class="card-title">${icon("play", 16)} 启动命令</div><div class="card-actions"><button class="btn ghost sm" data-copy="${escapeHtml(serverCommand)}">${icon("copy", 14)} 复制</button></div></div>
        <div class="card-body">
          <pre class="code-block">cd ${escapeHtml(system.project_root || ".")}
${escapeHtml(serverCommand)}</pre>
          <div class="muted small" style="margin-top:8px">默认只监听 127.0.0.1:8000。控制台没有鉴权，不建议暴露到公网。</div>
        </div>
      </section>
      <section class="card about-card">
        <div class="card-header"><div class="card-title">${icon("info", 16)} 使用说明</div></div>
        <div class="card-body">
          <ul class="tip-list">
            <li>训练和采样都以独立子进程运行；关闭浏览器不会停止训练。</li>
            <li>同一时间只允许一个训练任务，避免显存/内存争抢。</li>
            <li>训练只在 <code>eval_interval</code> 评估时保存检查点，停止可能丢失最近一段进度。</li>
            <li>服务重启后会自动接回仍在运行的训练进程；<code>data/out/runs/</code> 里保留了日志和指标。</li>
            <li>OpenWebText 数据准备需要很大的磁盘空间，页面会在空间不足时提示。</li>
            <li>删除检查点不可恢复，操作前需要输入目录名确认。</li>
          </ul>
        </div>
      </section>
    `;
  }

  async function onClick(event) {
    const copy = event.target.closest("[data-copy]");
    if (copy) {
      try {
        await copyText(copy.dataset.copy);
        toast("已复制", "success");
      } catch {
        toast("复制失败", "error");
      }
      return;
    }
    const target = event.target.closest("[data-action]");
    if (!target) return;
    if (target.dataset.action === "refresh") await load();
    else if (target.dataset.action === "retry") {
      view.innerHTML = `<div class="card"><div class="card-body">${loadingBlock()}</div></div>`;
      await load();
    }
  }

  view.addEventListener("click", onClick);
  view.innerHTML = `<div class="page-head"><div><div class="eyebrow">SYSTEM</div><h1>系统</h1></div></div><div class="card"><div class="card-body">${loadingBlock("读取系统信息…")}</div></div>`;
  load();

  return () => {
    destroyed = true;
    view.removeEventListener("click", onClick);
    void system;
  };
}
