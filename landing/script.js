// Landing page behaviour: theme toggle, mobile menu. No framework, no build step.

const root = document.documentElement;
const toggle = document.getElementById('themeToggle');
const label = toggle && toggle.querySelector('.theme-label');
const navToggle = document.getElementById('navToggle');
const navLinks = document.getElementById('navLinks');

const STORAGE_KEY = 'lexai-theme';

function applyTheme(theme) {
  root.dataset.theme = theme;
  if (!toggle || !label) return;
  const isDark = theme === 'dark';
  label.textContent = isDark ? 'Dark' : 'Light';
  toggle.setAttribute('aria-pressed', String(isDark));
  // the label describes what a press will do, so it must flip with the state
  toggle.setAttribute('aria-label', isDark ? 'Switch to light appearance' : 'Switch to dark appearance');
}

applyTheme(root.dataset.theme || 'dark');

if (toggle) {
  toggle.addEventListener('click', () => {
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem(STORAGE_KEY, next); } catch (e) { /* private mode */ }
  });
}

// follow the OS preference while the user has not chosen for themselves
if (window.matchMedia) {
  window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', (event) => {
    let stored = null;
    try { stored = localStorage.getItem(STORAGE_KEY); } catch (e) { /* ignore */ }
    if (!stored) applyTheme(event.matches ? 'light' : 'dark');
  });
}

if (navToggle && navLinks) {
  navToggle.addEventListener('click', () => {
    const open = navLinks.classList.toggle('open');
    navToggle.setAttribute('aria-expanded', String(open));
  });
  navLinks.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {
      navLinks.classList.remove('open');
      navToggle.setAttribute('aria-expanded', 'false');
    });
  });
}
