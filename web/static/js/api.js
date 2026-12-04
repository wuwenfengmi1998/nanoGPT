/* 后端 API 封装与 SSE 连接。 */

async function request(method, path, body) {
  const options = {
    method,
    headers: { Accept: "application/json" },
  };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    const wrapped = new Error("无法连接控制台后端，请确认服务仍在运行");
    wrapped.cause = error;
    throw wrapped;
  }

  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!response.ok) {
    const detail = data?.detail ?? data;
    let message = `HTTP ${response.status}`;
    if (typeof detail === "string") {
      message = detail;
    } else if (Array.isArray(detail)) {
      message = detail.map((item) => item?.msg || JSON.stringify(item)).join("；");
    } else if (detail && typeof detail === "object") {
      message = detail.message || detail.msg || detail.code || message;
    } else if (data && typeof data === "object" && data.message) {
      message = data.message;
    }
    const error = new Error(message);
    error.status = response.status;
    error.code = detail?.code || data?.code || null;
    error.detail = detail;
    throw error;
  }
  return data;
}

export const api = {
  get: (path) => request("GET", path),
  post: (path, body = {}) => request("POST", path, body),
  put: (path, body = {}) => request("PUT", path, body),
  del: (path, body = undefined) => request("DELETE", path, body),
};

export function openRunStream(runId, handlers = {}) {
  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  let closed = false;

  const bind = (name, callback) => {
    source.addEventListener(name, (event) => {
      if (!callback) return;
      let payload = null;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }
      callback(payload);
    });
  };

  bind("snapshot", handlers.onSnapshot);
  bind("logs", handlers.onLogs);
  bind("metrics", handlers.onMetrics);
  bind("state", handlers.onState);
  bind("end", (payload) => {
    if (handlers.onEnd) handlers.onEnd(payload);
    close();
  });

  source.onopen = () => {
    if (handlers.onOpen) handlers.onOpen();
  };
  source.onerror = () => {
    if (!closed && handlers.onError) handlers.onError();
  };

  function close() {
    if (closed) return;
    closed = true;
    source.close();
  }

  return { close, source };
}

export function wsUrl(path) {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}`;
}
