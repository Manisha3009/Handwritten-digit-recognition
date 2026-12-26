"""Styles and small building blocks shared by every page."""

from __future__ import annotations

import base64
import html
import io
from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from app.components import theme
from app.components.sidebar import render_sidebar
from src.utils.helpers import DigitAppError

CSS = """
<style>
:root { @VARIABLES@ }
.stMainBlockContainer { max-width:1120px; padding-top:3rem; padding-bottom:4rem; }
h1 { font-size:2.25rem !important; letter-spacing:-.02em; line-height:1.15 !important; }
h2 { font-size:1.4rem !important; letter-spacing:-.01em; }
h3 { font-size:1.1rem !important; }
[data-testid="stCaptionContainer"] { color:var(--muted) !important; opacity:1 !important; }
[data-testid="stCaptionContainer"] p { color:var(--muted) !important; }
.page-intro { color:var(--muted); font-size:1.05rem; max-width:62ch; margin:0 0 .75rem; }

/* Bordered containers become cards. */
[class*="st-key-card"] {
  background:var(--card); border:1px solid var(--line) !important; border-radius:18px !important;
  box-shadow:var(--shadow); padding:1.4rem !important;
}
.tiles { display:grid; gap:.9rem; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); }
.tile { border-radius:16px; padding:1rem 1.15rem; background:var(--grey-soft); }
.tile.mint { background:var(--mint-soft); } .tile.amber { background:var(--amber-soft); }
.tile.coral { background:var(--coral-soft); }
.tile .value { font-family:"Bricolage Grotesque",sans-serif; font-size:1.65rem; font-weight:650; line-height:1.2; }
.tile .label { color:var(--muted); font-size:.9rem; }

.result { display:flex; flex-wrap:wrap; align-items:center; gap:.6rem 1.6rem; background:var(--panel); color:var(--panel-text);
  border-radius:18px; padding:1.2rem 1.5rem; }
.result .digit { font-family:"Bricolage Grotesque",sans-serif; font-size:6rem; overflow-wrap:anywhere; font-weight:700;
  line-height:.95; color:var(--panel-text); min-width:.7em; text-align:center; }
.result.medium .digit { font-size:4rem; } .result.small .digit { font-size:2.4rem; line-height:1.2; text-align:left; }
.result .facts { flex:1 1 230px; }
.result .name { color:var(--panel-muted); font-size:.92rem; }
.result .confidence { font-size:clamp(1.15rem,2.4vw,1.35rem); font-weight:650; line-height:1.25; }
.result .note { color:var(--panel-muted); font-size:.92rem; margin-top:.2rem; }
.result.unsure { background:var(--amber-soft); color:var(--ink); } .result.unsure .digit { color:var(--amber-text); }
.result.unsure .name, .result.unsure .note { color:var(--ink); }
.meter { height:8px; border-radius:8px; background:rgba(128,150,140,.35); margin:.45rem 0; overflow:hidden; }
.meter div { height:100%; border-radius:8px; background:var(--panel-bar); }
.result.unsure .meter div { background:var(--amber); }

.placeholder { border:1.5px dashed var(--soft); border-radius:18px; padding:2.6rem 1.5rem; text-align:center;
  color:var(--muted); background:var(--shade); }
.placeholder b { display:block; color:var(--ink); font-size:1.05rem; margin-bottom:.2rem; }

.digits { display:grid; grid-template-columns:repeat(auto-fill,minmax(84px,1fr)); gap:.8rem; }
.digits figure { margin:0; background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:.5rem; text-align:center; }
.digits img { width:100%; border-radius:8px; image-rendering:pixelated; display:block; }
.digits figure.unsure { background:var(--amber-soft); border-color:var(--amber); }
.digits figcaption { font-size:.88rem; padding-top:.35rem; line-height:1.3; }

.stButton button, .stDownloadButton button { min-height:2.75rem; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a { border-radius:12px; padding:.5rem .75rem; min-height:2.6rem; }
.brand { font-family:"Bricolage Grotesque",sans-serif; font-weight:700; font-size:1.2rem; line-height:1.25; padding:.1rem .75rem .8rem; }

.hero { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:2.5rem; align-items:center; }
.hero h1 { font-family:"Bricolage Grotesque",sans-serif; font-weight:700; font-size:clamp(2.1rem,4.6vw,3.3rem) !important; margin:0 0 .9rem; padding:0; }
.hero p { font-size:1.12rem; color:var(--muted); max-width:46ch; margin:0; line-height:1.55; }
.hero .art { display:grid; grid-template-columns:1fr 1fr; gap:.8rem; }
.hero .art img { width:100%; border-radius:20px; image-rendering:pixelated; display:block; }
.steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(188px,1fr)); gap:.9rem; }
.step { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:1.15rem; box-shadow:var(--shadow); }
.step b { display:block; font-size:1.05rem; margin-bottom:.3rem; }
.step span { color:var(--muted); line-height:1.5; }
@media (max-width:760px) {
  .stMainBlockContainer { padding-top:4.5rem; }
  .hero { grid-template-columns:1fr; gap:1.5rem; } .hero .art { grid-template-columns:repeat(4,1fr); }
  .result { padding:1rem 1.1rem; gap:1rem; } .result .digit { font-size:4.4rem; }
  .result.medium .digit { font-size:2.9rem; } .result.small .digit { font-size:1.8rem; }
  [class*="st-key-card"] { padding:1rem !important; }
}
</style>
"""


def setup_page(title: str, intro: str = "", icon: str = ":material/draw:") -> None:
    """Configure the browser tab, apply the styles and draw the navigation."""
    st.set_page_config(
        page_title=f"{title} | Digit Recognition", page_icon=icon, layout="wide"
    )
    st.html(CSS.replace("@VARIABLES@", theme.css_variables(theme.current())))
    render_sidebar()
    if intro:
        st.title(title, anchor=False)
        st.html(f'<p class="page-intro">{html.escape(intro)}</p>')


def card(name: str):
    """A white rounded container. `name` must be unique on the page."""
    return st.container(border=True, key=f"card-{name}")


def tiles(items: list[tuple[str, str, str]]) -> None:
    """Show (value, label, colour) tiles in a responsive row."""
    cells = "".join(
        f'<div class="tile {colour}"><div class="value">{html.escape(value)}</div>'
        f'<div class="label">{html.escape(label)}</div></div>'
        for value, label, colour in items
    )
    st.html(f'<div class="tiles">{cells}</div>')


def placeholder(title: str, text: str) -> None:
    """An empty state that says what to do next."""
    st.html(f'<div class="placeholder"><b>{html.escape(title)}</b>{html.escape(text)}</div>')


def enlarge(pixels: np.ndarray, factor: int = 8) -> np.ndarray:
    """Enlarge a 28 x 28 image with sharp pixels, so each one can be seen."""
    return cv2.resize(pixels, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def tint(pixels: np.ndarray, paper: str, ink: str) -> np.ndarray:
    """Colour a grayscale digit by blending from the paper to the ink colour."""
    start, end = (np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) for c in (paper, ink))
    share = pixels[..., None] / 255.0
    return (start * (1 - share) + end * share).round().astype(np.uint8)


def data_uri(pixels: np.ndarray) -> str:
    """Encode an image so it can sit directly inside HTML."""
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def digit_grid(images, captions: list[str], alts: list[str], unsure: list[bool] | None = None) -> None:
    """Show digits with a caption under each one. Doubtful ones are highlighted."""
    marks = unsure or [False] * len(captions)
    cells = "".join(
        f'<figure{" class=unsure" if mark else ""}><img src="{data_uri(image)}" alt="{html.escape(alt)}">'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        for image, caption, alt, mark in zip(images, captions, alts, marks)
    )
    st.html(f'<div class="digits">{cells}</div>')


def format_confidence(value: float) -> str:
    """Format 0-1 as a percentage, never rounding up to a false 100%."""
    return "over 99.9%" if value > 0.999 else f"{value:.1%}"


@contextmanager
def friendly_errors() -> Iterator[None]:
    """Show expected problems as a readable message instead of a stack trace."""
    try:
        yield
    except DigitAppError as error:
        st.error(str(error), icon=":material/error:")
