// Building blocks for the file operations of the Files panel. They know nothing about the app state.

const clean = (p) => String(p || '').replace(/\\/g, '/').replace(/\/+$/, '');

/** `path` after `from` was renamed or moved to `to`. Paths outside `from` come back unchanged. */
export function remapPath(path, from, to) {
  const p = clean(path);
  const f = clean(from);
  if (!p || !f) return path;
  if (p === f) return to;
  return p.startsWith(`${f}/`) ? `${clean(to)}${p.slice(f.length)}` : path;
}

/** The name of the folder that `path` is in; the whole folder path when it has no name (`/`, `C:/`). */
export function folderName(path) {
  const p = clean(path);
  const dir = p.slice(0, p.lastIndexOf('/') + 1);
  const name = clean(dir).split('/').pop();
  return !name || name.endsWith(':') ? dir : name;
}

/** How much of a name to select for renaming: a file name without its extension, a whole folder name. */
export function renameSelectionEnd(name, isFolder) {
  const dot = name.lastIndexOf('.');
  return isFolder || dot <= 0 ? name.length : dot;
}

/**
 * Shows a menu at (x, y). `items` are `{ label, hint, danger, run }`, or null for a line.
 * Arrow keys move, Enter runs, Esc or a click outside closes and gives the focus back.
 */
export function openContextMenu(items, x, y) {
  document.querySelector('.ctx-menu')?.dispatchEvent(new Event('ctx-close'));
  const before = document.activeElement;
  const menu = document.createElement('div');
  menu.className = 'ctx-menu';
  menu.setAttribute('role', 'menu');

  const close = (refocus) => {
    menu.remove();
    window.removeEventListener('pointerdown', onOutside, true);
    window.removeEventListener('blur', onBlur);
    window.removeEventListener('resize', onBlur);
    window.removeEventListener('wheel', onOutside, true);
    if (refocus && before?.isConnected) before.focus({ preventScroll: true });
  };
  const onOutside = (e) => { if (!menu.contains(e.target)) close(false); };
  const onBlur = () => close(false);

  for (const item of items) {
    if (!item) {
      const line = document.createElement('div');
      line.className = 'ctx-line';
      line.setAttribute('role', 'separator');
      menu.appendChild(line);
      continue;
    }
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `ctx-item${item.danger ? ' danger' : ''}`;
    btn.setAttribute('role', 'menuitem');
    const label = document.createElement('span');
    label.textContent = item.label;
    btn.appendChild(label);
    if (item.hint) {
      const hint = document.createElement('span');
      hint.className = 'ctx-hint';
      hint.textContent = item.hint;
      btn.appendChild(hint);
    }
    btn.addEventListener('click', () => {
      close(true);
      item.run();
    });
    btn.addEventListener('pointerenter', () => btn.focus({ preventScroll: true }));
    menu.appendChild(btn);
  }

  menu.addEventListener('ctx-close', () => close(false));
  menu.addEventListener('contextmenu', (e) => e.preventDefault());
  menu.addEventListener('keydown', (e) => {
    const all = [...menu.querySelectorAll('.ctx-item')];
    const at = all.indexOf(document.activeElement);
    const go = { ArrowDown: at + 1, ArrowUp: at < 0 ? all.length - 1 : at - 1, Home: 0, End: all.length - 1 }[e.key];
    if (go !== undefined) all[(go + all.length) % all.length].focus();
    else if (e.key === 'Escape' || e.key === 'Tab') close(true);
    else return;
    e.preventDefault();
    e.stopPropagation();
  });

  document.body.appendChild(menu);
  const { width, height } = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(4, Math.min(x, window.innerWidth - width - 4))}px`;
  menu.style.top = `${Math.max(4, Math.min(y, window.innerHeight - height - 4))}px`;
  window.addEventListener('pointerdown', onOutside, true);
  window.addEventListener('wheel', onOutside, true);
  window.addEventListener('blur', onBlur);
  window.addEventListener('resize', onBlur);
  menu.tabIndex = -1;
  menu.focus({ preventScroll: true });
}

/**
 * Turns `holder` into a name field. Enter or leaving the field submits a changed name, Esc cancels.
 * `submit(name)` throws to reject a name: the field then stays open and shows why.
 * `done(result, left)` runs once at the end. `left` is true when the focus went elsewhere and must stay there.
 */
export function editName(holder, { value = '', selectionEnd = value.length, placeholder = '', submit, done }) {
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'tree-name-input';
  input.value = value;
  input.placeholder = placeholder;
  input.spellcheck = false;
  input.autocomplete = 'off';
  input.setAttribute('aria-label', placeholder || 'New name');
  const error = document.createElement('div');
  error.className = 'tree-name-error hidden';
  error.setAttribute('role', 'alert');
  holder.replaceChildren(input, error);

  let state = 'open'; // 'open' | 'busy' | 'closed'
  const finish = (result, left = false) => {
    if (state === 'closed') return;
    state = 'closed';
    done(result, left);
  };
  const trySubmit = async (leaving) => {
    if (state !== 'open') return;
    const name = input.value.trim();
    if (!name || name === value) return finish(null, leaving);
    state = 'busy';
    try {
      const result = await submit(name);
      state = 'open';
      finish(result ?? null, leaving);
    } catch (err) {
      state = 'open';
      if (leaving) return finish({ error: String(err) }, true);
      error.textContent = String(err);
      error.classList.remove('hidden');
      input.focus();
    }
  };
  input.addEventListener('keydown', (e) => {
    // Keep app shortcuts and the tree keys away from the field.
    e.stopPropagation();
    if (e.isComposing) return;
    if (e.key === 'Enter') { e.preventDefault(); trySubmit(false); }
    if (e.key === 'Escape') { e.preventDefault(); finish(null); }
  });
  input.addEventListener('input', () => error.classList.add('hidden'));
  input.addEventListener('blur', () => trySubmit(true));
  for (const type of ['click', 'dblclick', 'pointerdown']) input.addEventListener(type, (e) => e.stopPropagation());
  input.focus();
  input.setSelectionRange(0, selectionEnd);
  input.scrollIntoView({ block: 'nearest' });
}

/**
 * Lets the user drag rows of `tree` onto folders. Uses pointer events, because the desktop webview takes
 * over HTML drag and drop. `targetOf(el)` gives `{ el, path }` of the folder under the pointer, or null.
 */
export function enableRowDrag(tree, { rowSelector, targetOf, canDrop, drop }) {
  let drag = null;
  let suppressClick = false;

  const mark = (target) => {
    if (drag.target?.el === target?.el) return;
    drag.target?.el.classList.remove('drop-target');
    target?.el.classList.add('drop-target');
    drag.target = target;
  };
  const end = () => {
    if (!drag) return;
    drag.target?.el.classList.remove('drop-target');
    drag.ghost?.remove();
    drag = null;
    window.removeEventListener('pointermove', onMove, true);
    window.removeEventListener('pointerup', onUp, true);
    window.removeEventListener('pointercancel', end, true);
    window.removeEventListener('keydown', onKey, true);
  };
  const onMove = (e) => {
    if (!drag.ghost) {
      if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6) return;
      drag.ghost = document.createElement('div');
      drag.ghost.className = 'tree-drag-ghost';
      drag.ghost.textContent = drag.name;
      document.body.appendChild(drag.ghost);
    }
    e.preventDefault();
    drag.ghost.style.transform = `translate(${e.clientX + 12}px, ${e.clientY + 8}px)`;
    const under = document.elementFromPoint(e.clientX, e.clientY);
    const target = under && tree.contains(under) ? targetOf(under) : null;
    mark(target && canDrop(drag.path, target.path) ? target : null);
    // Scroll when the pointer is near the top or bottom edge.
    const box = tree.getBoundingClientRect();
    if (e.clientY < box.top + 24) tree.scrollTop -= 8;
    else if (e.clientY > box.bottom - 24) tree.scrollTop += 8;
  };
  const onUp = () => {
    const { path, target, ghost } = drag;
    suppressClick = Boolean(ghost);
    setTimeout(() => { suppressClick = false; }, 0);
    end();
    if (target) drop(path, target.path);
  };
  const onKey = (e) => {
    if (e.key !== 'Escape' || !drag.ghost) return;
    e.preventDefault();
    e.stopPropagation();
    end();
  };

  tree.addEventListener('pointerdown', (e) => {
    const row = e.target.closest(rowSelector);
    if (e.button !== 0 || !row || e.target.closest('button, input')) return;
    end();
    drag = { path: row.dataset.path, name: row.dataset.name, x: e.clientX, y: e.clientY, target: null, ghost: null };
    window.addEventListener('pointermove', onMove, true);
    window.addEventListener('pointerup', onUp, true);
    window.addEventListener('pointercancel', end, true);
    window.addEventListener('keydown', onKey, true);
  });
  // The click that follows a drop must not open the file.
  tree.addEventListener('click', (e) => {
    if (!suppressClick) return;
    e.preventDefault();
    e.stopPropagation();
  }, true);
}
