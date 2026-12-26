"""The Light and Dark buttons in the sidebar.

Streamlit lets visitors change the theme only in its own menu at the top right,
and Python code cannot do it. These buttons choose the option in that menu. If
a future Streamlit version changes the menu, it simply opens for the visitor.
"""

from __future__ import annotations

import streamlit as st

HTML = """
<div class="switch" role="group" aria-label="Colour theme">
  <button type="button" data-theme="Light">Light</button>
  <button type="button" data-theme="Dark">Dark</button>
</div>
"""

CSS = """
.switch { display:flex; gap:4px; padding:4px; border-radius:12px;
  background:var(--st-secondary-background-color); font-family:var(--st-font); }
.switch button { flex:1; min-height:38px; border:0; border-radius:9px; cursor:pointer;
  background:transparent; color:var(--st-text-color); font:600 .92rem var(--st-font); }
.switch button[aria-pressed="true"] { background:var(--st-primary-color); color:#FFFFFF; }
.switch button:focus-visible { outline:2px solid var(--st-primary-color); outline-offset:2px; }
"""

JS = """
const wait = (ms) => new Promise((done) => setTimeout(done, ms));

async function choose(name, pages) {
  // Hide the menu while it is used, so it does not flash on the screen.
  const hidden = document.createElement("style");
  hidden.textContent = '[data-testid="stMainMenuPopover"] { opacity:0 !important; }';
  document.head.append(hidden);
  const find = (id) => document.querySelector(`[data-testid="${id}"]`);
  const opener = find("stMainMenu");
  (opener?.querySelector("button") ?? opener)?.click();
  let option = null;
  for (let i = 0; i < 40 && !option; i++) {
    await wait(25);
    option = find(`stMainMenuItem-theme-${name}`);
  }
  option?.click();
  await wait(150);
  if (option && find("stMainMenuPopover")) {
    (opener?.querySelector("button") ?? opener)?.click();  // Close the menu again.
    await wait(300);
  }
  hidden.remove();

  // Streamlit remembers the theme for one page address; copy it to the others.
  const here = window.location.pathname;
  const base = here.slice(0, here.lastIndexOf("/") + 1);
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(`stActiveTheme-${here}-`)) continue;
    const version = key.slice(`stActiveTheme-${here}-`.length);
    for (const page of pages) {
      localStorage.setItem(`stActiveTheme-${base}${page}-${version}`, localStorage.getItem(key));
    }
  }
}

function isDark() {
  const colour = getComputedStyle(document.querySelector(".stApp")).backgroundColor;
  const [red, green, blue] = colour.match(/[0-9.]+/g).map(Number);
  return red + green + blue < 384;
}

export default function ({ parentElement, data, setTriggerValue }) {
  for (const button of parentElement.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.theme === data.active));
    button.onclick = () => choose(button.dataset.theme, data.pages);
  }
  // Our cards and charts are coloured in Python, so run the page again when the
  // theme changes, also when that happens in the menu or in the system settings.
  const timer = setInterval(() => {
    if (isDark() === (data.active === "Dark")) return;
    clearInterval(timer);
    setTriggerValue("changed", isDark() ? "Dark" : "Light");
  }, 200);
  return () => clearInterval(timer);
}
"""

_switch = st.components.v2.component("theme_switch", html=HTML, css=CSS, js=JS)


def theme_switch(page_paths: list[str]) -> None:
    active = "Dark" if st.context.theme.type == "dark" else "Light"
    _switch(
        data={"active": active, "pages": page_paths},
        key="theme-switch",
        height="content",
        on_changed_change=lambda: None,  # Being notified is enough to run the page again.
    )
