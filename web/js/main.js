/* ── COSINE · boot ───────────────────────────────────────────────────────
   Mounts each module into its container. Modules are loaded dynamically and
   independently: if one fails to parse, the rest of the instrument still
   works and the broken panel says so instead of blanking the page.
   ───────────────────────────────────────────────────────────────────────── */

import { state, on, actions } from './store.js';
import { refreshPalette, el } from './kit.js';

const MODULES = [
  { id: 'panel',  path: './panel.js',  name: 'Controls' },
  { id: 'space',  path: './space.js',  name: 'The projection' },
  { id: 'pair',   path: './dotlab.js', name: 'Pair analysis' },
  { id: 'rail',   path: './rail.js',   name: 'Dimension rail' },
  { id: 'matrix', path: './matrix.js', name: 'Similarity matrix' },
];

async function mountAll() {
  await Promise.all(MODULES.map(async ({ id, path, name }) => {
    const root = document.getElementById(id);
    if (!root) return;
    try {
      const mod = await import(path);
      if (typeof mod.mount !== 'function') throw new Error(`${path} has no mount() export`);
      mod.mount(root);
    } catch (err) {
      console.error(`[mount:${id}]`, err);
      root.replaceChildren(el('p', { class: 'empty' },
        el('b', { text: name }),
        ' failed to load. ',
        el('span', { class: 'num', text: String(err.message || err) }),
      ));
    }
  }));
}

/* ── theme ────────────────────────────────────────────────────────────── */

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem('cosine.theme'); } catch { /* private mode */ }
  const prefersLight = window.matchMedia('(prefers-color-scheme: light)').matches;
  const theme = saved || (prefersLight ? 'light' : 'dark');

  state.theme = theme;
  document.documentElement.dataset.theme = theme;

  const buttons = {
    dark: document.getElementById('theme-dark'),
    light: document.getElementById('theme-light'),
  };
  const sync = (t) => {
    for (const [key, btn] of Object.entries(buttons)) {
      if (btn) btn.setAttribute('aria-pressed', String(key === t));
    }
  };
  sync(theme);

  for (const [key, btn] of Object.entries(buttons)) {
    btn?.addEventListener('click', () => actions.setTheme(key));
  }

  // Palette lives in CSS, so every canvas must be told the hexes moved.
  on('theme', ({ theme: t }) => { refreshPalette(); sync(t); });
}

/* ── status line ──────────────────────────────────────────────────────── */

function initStatus() {
  const node = document.getElementById('status');
  if (!node) return;
  on('status', ({ status, message }) => {
    node.textContent = message || '';
    node.dataset.state = status;
  });
}

/* ── go ───────────────────────────────────────────────────────────────── */

initTheme();
initStatus();
await mountAll();
actions.boot();

on('lexicon', () => {
  const m = document.getElementById('colophon-model');
  if (m && state.model) m.textContent = state.model;
});
