"""The colours of the light and the dark theme.

Streamlit colours its own widgets from .streamlit/config.toml. This file holds
the colours of our cards, results and charts, so change both together.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import streamlit as st


@dataclass(frozen=True)
class Palette:
    ink: str  # Main text.
    muted: str  # Secondary text.
    line: str  # Borders and chart grid lines.
    card: str
    shade: str  # Empty areas inside a card.
    accent: str  # Highlights and the first chart series.
    amber: str  # The second chart series and "unsure" results.
    soft: str  # Chart bars that are not the focus.
    coral: str  # Mistakes.
    panel: str  # Background of the result.
    panel_text: str
    panel_muted: str
    panel_bar: str
    mint_soft: str
    amber_soft: str
    coral_soft: str
    grey_soft: str
    amber_text: str
    coral_text: str
    shadow: str


LIGHT = Palette(
    ink="#17211D", muted="#55625C", line="#DFE5E2", card="#FFFFFF", shade="#F6F8F7",
    accent="#0B7A55", amber="#D48300", soft="#C9D3CE", coral="#E8765A",
    panel="#0F3D2E", panel_text="#FFFFFF", panel_muted="#C4DCD1", panel_bar="#5FDCA6",
    mint_soft="#DDF3E8", amber_soft="#FFF0D0", coral_soft="#FFE4DC", grey_soft="#EDF1EF",
    amber_text="#8A5200", coral_text="#A33E24",
    shadow="0 1px 2px rgba(23,33,29,.05), 0 6px 20px rgba(23,33,29,.05)",
)
DARK = Palette(
    ink="#E8EFEB", muted="#A3B1AA", line="#2E3A35", card="#1A2320", shade="#141B18",
    accent="#2FA878", amber="#D98A1E", soft="#44524C", coral="#C2583F",
    panel="#14503B", panel_text="#FFFFFF", panel_muted="#BFE0D1", panel_bar="#6BE3B0",
    mint_soft="#173A2D", amber_soft="#40300F", coral_soft="#45251D", grey_soft="#26312D",
    amber_text="#FFC766", coral_text="#FFA88F",
    shadow="none",
)


def current() -> Palette:
    """The palette of the theme this visitor is using."""
    return DARK if st.context.theme.type == "dark" else LIGHT


def css_variables(palette: Palette) -> str:
    """Make every colour available to the style sheet, for example --panel-text."""
    return " ".join(
        f"--{field.name.replace('_', '-')}:{getattr(palette, field.name)};"
        for field in fields(palette)
    )
