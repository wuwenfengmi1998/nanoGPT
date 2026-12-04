/* 轻量 canvas loss 曲线。 */

function cssVar(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [];
  const span = max - min;
  const step0 = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(step0));
  const norm = step0 / magnitude;
  let step;
  if (norm <= 1) step = 1;
  else if (norm <= 2) step = 2;
  else if (norm <= 5) step = 5;
  else step = 10;
  step *= magnitude;
  const ticks = [];
  const start = Math.ceil(min / step) * step;
  for (let value = start; value <= max + step * 1e-6; value += step) {
    ticks.push(value);
  }
  return ticks;
}

function formatCompact(value) {
  const abs = Math.abs(value);
  if (abs >= 1e9) return `${(value / 1e9).toFixed(1)}B`;
  if (abs >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  if (abs >= 100) return value.toFixed(0);
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(1);
  if (abs >= 0.01) return value.toFixed(2);
  return value.toPrecision(2);
}

function lowerBound(points, x) {
  let lo = 0;
  let hi = points.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].x < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function nearest(points, x) {
  if (!points.length) return null;
  const index = lowerBound(points, x);
  const candidates = [];
  if (index < points.length) candidates.push(points[index]);
  if (index > 0) candidates.push(points[index - 1]);
  candidates.sort((a, b) => Math.abs(a.x - x) - Math.abs(b.x - x));
  return candidates[0] || null;
}

function roundRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

export class LossChart {
  constructor(container, canvas, options = {}) {
    this.container = container;
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.iterPoints = [];
    this.evalTrain = [];
    this.evalVal = [];
    this.maxIter = options.maxIter || 0;
    this.logScale = false;
    this.hover = null;
    this._raf = null;
    this._destroyed = false;
    this._width = 0;
    this._height = 0;
    this._dpr = 1;

    this._onMove = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      this.hover = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      this.schedule();
    };
    this._onLeave = () => {
      this.hover = null;
      this.schedule();
    };
    this.canvas.addEventListener("mousemove", this._onMove);
    this.canvas.addEventListener("mouseleave", this._onLeave);
    this._resize = new ResizeObserver(() => this.resize());
    this._resize.observe(this.container);
    this.resize();
  }

  setData(metrics = [], maxIter = null) {
    this.iterPoints = [];
    this.evalTrain = [];
    this.evalVal = [];
    for (const metric of metrics) {
      this._pushMetric(metric, false);
    }
    this.iterPoints.sort((a, b) => a.x - b.x);
    this.evalTrain.sort((a, b) => a.x - b.x);
    this.evalVal.sort((a, b) => a.x - b.x);
    if (maxIter !== null && maxIter !== undefined && Number(maxIter) > 0) {
      this.maxIter = Number(maxIter);
    } else {
      const maxX = Math.max(
        this.iterPoints.at(-1)?.x || 0,
        this.evalTrain.at(-1)?.x || 0,
        this.evalVal.at(-1)?.x || 0,
        1,
      );
      this.maxIter = Math.max(this.maxIter || 0, maxX);
    }
    this.schedule();
  }

  setMaxIter(maxIter) {
    if (maxIter && Number(maxIter) > 0) this.maxIter = Number(maxIter);
    this.schedule();
  }

  append(metric) {
    if (!metric) return;
    this._pushMetric(metric, true);
    this.schedule();
  }

  _pushMetric(metric, trim) {
    const x = Number(metric.iter);
    if (!Number.isFinite(x)) return;
    if (metric.type === "iter" && metric.loss !== null && metric.loss !== undefined) {
      const y = Number(metric.loss);
      if (Number.isFinite(y)) this.iterPoints.push({ x, y });
      if (trim && this.iterPoints.length > 24000) {
        this.iterPoints = this.iterPoints.filter((_, index) => index % 2 === 0 || index === this.iterPoints.length - 1);
      }
    } else if (metric.type === "eval") {
      if (metric.train_loss !== null && metric.train_loss !== undefined) {
        const y = Number(metric.train_loss);
        if (Number.isFinite(y)) this.evalTrain.push({ x, y });
      }
      if (metric.val_loss !== null && metric.val_loss !== undefined) {
        const y = Number(metric.val_loss);
        if (Number.isFinite(y)) this.evalVal.push({ x, y });
      }
    }
  }

  setLogScale(enabled) {
    this.logScale = Boolean(enabled);
    this.schedule();
  }

  clear() {
    this.iterPoints = [];
    this.evalTrain = [];
    this.evalVal = [];
    this.schedule();
  }

  resize() {
    if (this._destroyed) return;
    const rect = this.container.getBoundingClientRect();
    const width = Math.max(0, rect.width);
    const height = Math.max(0, rect.height);
    this._width = width;
    this._height = height;
    this._dpr = Math.max(1, window.devicePixelRatio || 1);
    this.canvas.width = Math.max(1, Math.round(width * this._dpr));
    this.canvas.height = Math.max(1, Math.round(height * this._dpr));
    this.canvas.style.width = `${width}px`;
    this.canvas.style.height = `${height}px`;
    this.schedule();
  }

  schedule() {
    if (this._destroyed || this._raf) return;
    this._raf = requestAnimationFrame(() => {
      this._raf = null;
      this.draw();
    });
  }

  _y(value) {
    return this.logScale ? Math.log10(Math.max(value, 1e-4)) : value;
  }

  draw() {
    if (this._destroyed) return;
    const ctx = this.ctx;
    const width = this._width;
    const height = this._height;
    if (width < 60 || height < 60) return;

    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const pad = { left: 54, right: 30, top: 14, bottom: 28 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;
    if (plotW <= 10 || plotH <= 10) return;

    const allY = [
      ...this.iterPoints.map((p) => p.y),
      ...this.evalTrain.map((p) => p.y),
      ...this.evalVal.map((p) => p.y),
    ].filter((value) => Number.isFinite(value));
    const maxX = Math.max(
      this.maxIter || 0,
      this.iterPoints.at(-1)?.x || 0,
      this.evalTrain.at(-1)?.x || 0,
      this.evalVal.at(-1)?.x || 0,
      1,
    );
    const xMin = 0;
    const xMax = maxX;
    let yMin = 0;
    let yMax = 1;
    if (allY.length) {
      const transformed = allY.map((value) => this._y(value)).filter((value) => Number.isFinite(value));
      yMin = Math.min(...transformed);
      yMax = Math.max(...transformed);
      if (yMin === yMax) {
        const padY = Math.max(0.05, Math.abs(yMin) * 0.05);
        yMin -= padY;
        yMax += padY;
      } else {
        const padY = (yMax - yMin) * 0.07;
        yMin -= padY;
        yMax += padY;
      }
    }

    const color = {
      grid: cssVar("--chart-grid", "rgba(255,255,255,0.07)"),
      axis: cssVar("--chart-axis", "rgba(255,255,255,0.3)"),
      muted: cssVar("--text-muted", "#8b94a8"),
      iter: cssVar("--chart-iter", "#64748b"),
      train: cssVar("--chart-train", "#38bdf8"),
      val: cssVar("--chart-val", "#fbbf24"),
      tooltipBg: cssVar("--tooltip-bg", "rgba(12,16,24,0.95)"),
      tooltipBorder: cssVar("--tooltip-border", "rgba(255,255,255,0.12)"),
      text: cssVar("--text", "#e6e9f0"),
      panel: cssVar("--panel", "#151a25"),
    };

    const toX = (value) => pad.left + ((value - xMin) / (xMax - xMin || 1)) * plotW;
    const toY = (value) => pad.top + (1 - (this._y(value) - yMin) / (yMax - yMin || 1)) * plotH;

    const yTicks = niceTicks(yMin, yMax, 5);
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    ctx.lineWidth = 1;
    for (const tick of yTicks) {
      const py = pad.top + (1 - (tick - yMin) / (yMax - yMin || 1)) * plotH;
      ctx.strokeStyle = color.grid;
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
      const labelValue = this.logScale ? 10 ** tick : tick;
      ctx.fillStyle = color.muted;
      ctx.fillText(formatCompact(labelValue), pad.left - 8, py);
    }

    const xTicks = niceTicks(xMin, xMax, 5);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const tick of xTicks) {
      if (tick < xMin || tick > xMax) continue;
      const px = toX(tick);
      ctx.strokeStyle = color.grid;
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.fillStyle = color.muted;
      ctx.fillText(formatCompact(tick), px, pad.top + plotH + 8);
    }

    ctx.strokeStyle = color.axis;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + plotH);
    ctx.lineTo(pad.left + plotW, pad.top + plotH);
    ctx.stroke();

    const drawLine = (points, stroke, lineWidth, alpha, circles = false) => {
      if (!points.length) return;
      const step = Math.max(1, Math.ceil(points.length / Math.max(1, plotW * 1.4)));
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      let started = false;
      for (let index = 0; index < points.length; index += step) {
        const point = points[index];
        const px = toX(point.x);
        const py = toY(point.y);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      const last = points.at(-1);
      if (last) ctx.lineTo(toX(last.x), toY(last.y));
      ctx.stroke();
      if (circles && points.length <= 400) {
        ctx.fillStyle = stroke;
        for (let index = 0; index < points.length; index += Math.max(1, Math.floor(points.length / 160))) {
          const point = points[index];
          ctx.beginPath();
          ctx.arc(toX(point.x), toY(point.y), 2.6, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    };

    drawLine(this.iterPoints, color.iter, 1.2, 0.55, false);
    drawLine(this.evalTrain, color.train, 2.2, 1, true);
    drawLine(this.evalVal, color.val, 2.2, 1, true);

    if (this.hover && this.hover.x >= pad.left && this.hover.x <= pad.left + plotW && this.hover.y >= pad.top && this.hover.y <= pad.top + plotH) {
      const dataX = xMin + ((this.hover.x - pad.left) / plotW) * (xMax - xMin);
      const px = toX(dataX);
      ctx.save();
      ctx.strokeStyle = color.muted;
      ctx.globalAlpha = 0.5;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.restore();

      const iterPoint = nearest(this.iterPoints, dataX);
      const trainPoint = nearest(this.evalTrain, dataX);
      const valPoint = nearest(this.evalVal, dataX);
      const lines = [`iter ${formatCompact(Math.round(dataX))}`];
      if (iterPoint) lines.push(`训练 loss  ${iterPoint.y.toFixed(4)}`);
      if (trainPoint) lines.push(`eval train  ${trainPoint.y.toFixed(4)}`);
      if (valPoint) lines.push(`eval val    ${valPoint.y.toFixed(4)}`);
      if (lines.length === 1) return;

      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const lineHeight = 16;
      const textWidth = Math.max(...lines.map((line) => ctx.measureText(line).width));
      const boxW = textWidth + 20;
      const boxH = lines.length * lineHeight + 12;
      let boxX = this.hover.x + 14;
      if (boxX + boxW > pad.left + plotW) boxX = this.hover.x - boxW - 14;
      boxX = Math.max(pad.left + 4, boxX);
      const boxY = Math.min(pad.top + 6, pad.top + plotH - boxH - 4);
      ctx.fillStyle = color.tooltipBg;
      ctx.strokeStyle = color.tooltipBorder;
      roundRect(ctx, boxX, boxY, boxW, boxH, 8);
      ctx.fill();
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      lines.forEach((line, index) => {
        ctx.fillStyle = index === 0 ? color.text : color.muted;
        ctx.fillText(line, boxX + 10, boxY + 12 + index * lineHeight);
      });
      for (const point of [iterPoint, trainPoint, valPoint]) {
        if (!point) continue;
        ctx.beginPath();
        ctx.arc(toX(point.x), toY(point.y), 3, 0, Math.PI * 2);
        ctx.fillStyle = point === iterPoint ? color.iter : point === trainPoint ? color.train : color.val;
        ctx.fill();
      }
    }
  }

  destroy() {
    this._destroyed = true;
    this._resize.disconnect();
    this.canvas.removeEventListener("mousemove", this._onMove);
    this.canvas.removeEventListener("mouseleave", this._onLeave);
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
  }
}
