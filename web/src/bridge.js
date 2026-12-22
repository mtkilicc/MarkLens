// Tauri v2 IPC bridge (native Rust commands for dialogs & opener — reliable across all OSes)
function tauri() {
  return typeof window !== 'undefined' ? window.__TAURI__ : undefined;
}

export function isTauri() {
  return Boolean(tauri()?.core?.invoke);
}

export async function invoke(cmd, args = {}) {
  const api = tauri()?.core?.invoke;
  if (!api) {
    throw new Error(`Tauri IPC unavailable for command: ${cmd}`);
  }
  return api(cmd, args);
}

export async function listen(event, handler) {
  const fn = tauri()?.event?.listen;
  if (!fn) return () => {};
  return fn(event, handler);
}

export async function openFileDialog() {
  if (!isTauri()) return null;
  return invoke('pick_markdown_file');
}

export async function openFolderDialog() {
  if (!isTauri()) return null;
  return invoke('pick_folder');
}

export async function saveFileDialog({ defaultPath = '', filters = [] } = {}) {
  if (!isTauri()) return null;
  let defaultDir = null;
  let defaultName = defaultPath || null;
  const slashIdx = Math.max(defaultPath.lastIndexOf('/'), defaultPath.lastIndexOf('\\'));
  if (slashIdx >= 0) {
    defaultDir = defaultPath.slice(0, slashIdx) || null;
    defaultName = defaultPath.slice(slashIdx + 1) || null;
  }
  const firstFilter = filters[0] || null;
  return invoke('pick_save_path', {
    defaultName,
    defaultDir,
    filterName: firstFilter ? firstFilter.name : null,
    extensions: firstFilter ? firstFilter.extensions : null,
  });
}

export async function openPathWithOS(target) {
  if (!isTauri()) return;
  return invoke('open_external', { target });
}

export function localImageUrl(rawPath) {
  const encoded = encodeURIComponent(rawPath);
  const isWindows = typeof navigator !== 'undefined' && /Win/i.test(navigator.userAgent);
  return isWindows
    ? `http://mdlocal.localhost/file?path=${encoded}`
    : `mdlocal://file?path=${encoded}`;
}
