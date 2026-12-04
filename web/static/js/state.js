/* 全局状态与导航。 */

export const appState = {
  system: null,
  theme: localStorage.getItem("nanogpt-theme") || "dark",
  activeRun: null,
  route: null,
};

export function navigate(path) {
  const hash = path.startsWith("#") ? path : `#${path.startsWith("/") ? "" : "/"}${path}`;
  if (window.location.hash === hash) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = hash;
  }
}

export function setBreadcrumb(text) {
  const node = document.getElementById("breadcrumb");
  if (node) node.textContent = text;
}

export function applyTheme(theme) {
  appState.theme = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = appState.theme;
  localStorage.setItem("nanogpt-theme", appState.theme);
  window.dispatchEvent(new CustomEvent("nanogpt-theme-change", { detail: appState.theme }));
}
