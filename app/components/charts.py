"""Plotly charts in the app's colours."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components import theme


def show_chart(figure: go.Figure, key: str) -> None:
    st.plotly_chart(figure, theme=None, key=key, config={"displayModeBar": False})


def _style(figure: go.Figure, height: int, **layout) -> go.Figure:
    colours = theme.current()
    figure.update_layout(
        height=height,
        margin={"l": 8, "r": 8, "t": 28, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Figtree, sans-serif", "size": 14, "color": colours.ink},
        hoverlabel={"bgcolor": colours.card, "bordercolor": colours.line, "font": {"color": colours.ink}},
        **layout,
    )
    axis = {"automargin": True, "zeroline": False, "fixedrange": True, "title_font_color": colours.muted}
    return figure.update_xaxes(**axis).update_yaxes(**axis)


def probability_chart(probabilities: np.ndarray) -> go.Figure:
    """One bar per digit, with the predicted digit highlighted."""
    colours = theme.current()
    best = int(np.argmax(probabilities))
    percent = np.asarray(probabilities) * 100
    # Label the prediction and anything else worth noticing; hover has the rest.
    labels = [f"{p:.1f}%" if i == best or p >= 1 else "" for i, p in enumerate(percent)]
    if percent[best] > 99.9:
        labels[best] = ">99.9%"
    figure = go.Figure(
        go.Bar(
            x=[str(d) for d in range(10)],
            y=percent,
            text=labels,
            textposition="outside",
            textangle=0,
            constraintext="none",
            cliponaxis=False,
            marker={"color": [colours.accent if d == best else colours.soft for d in range(10)], "cornerradius": 4},
            hovertemplate="Digit %{x}: %{y:.2f}%<extra></extra>",
        )
    )
    _style(figure, 260, bargap=0.3)
    figure.update_xaxes(type="category")
    return figure.update_yaxes(
        range=[0, 112], tickvals=[0, 50, 100], ticksuffix="%", gridcolor=colours.line
    )


def history_chart(history: dict, metric: str) -> go.Figure:
    """Training and validation curves for 'accuracy' or 'loss'."""
    colours = theme.current()
    percent = metric == "accuracy"
    epochs = list(range(1, len(history[metric]) + 1))
    figure = go.Figure()
    for key, name, colour in (
        (metric, "Training", colours.amber),
        (f"val_{metric}", "Validation", colours.accent),
    ):
        figure.add_scatter(
            x=epochs,
            y=history[key],
            name=name,
            mode="lines",
            line={"color": colour, "width": 2},
            hovertemplate="%{y:.2%}" if percent else "%{y:.4f}",
        )
    _style(
        figure, 300, hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    figure.update_xaxes(title="Epoch", tickformat="d", nticks=8, showgrid=False)
    return figure.update_yaxes(gridcolor=colours.line, tickformat=".0%" if percent else ".2f")


def confusion_chart(matrix: list[list[int]]) -> go.Figure:
    """Correct answers on a calm diagonal, with mistakes shaded by how often they occur."""
    colours = theme.current()
    counts = np.array(matrix)
    correct = np.eye(10, dtype=bool)
    digits = [str(d) for d in range(10)]
    shared = {"x": digits, "y": digits, "xgap": 2, "ygap": 2, "showscale": False}
    figure = go.Figure()
    figure.add_heatmap(
        z=np.where(correct, 1.0, np.nan), customdata=counts,
        colorscale=[[0, colours.mint_soft], [1, colours.mint_soft]],
        hovertemplate="%{customdata} images of %{y} read correctly<extra></extra>", **shared,
    )
    figure.add_heatmap(
        z=np.where(correct, np.nan, counts), zmin=0, zmax=max(1, counts[~correct].max()),
        colorscale=[[0, colours.shade], [1, colours.coral]],
        hovertemplate="A %{y} was read as %{x}: %{z} times<extra></extra>", **shared,
    )
    for (row, column), value in np.ndenumerate(counts):
        if value:
            figure.add_annotation(x=column, y=row, text=str(value), showarrow=False, font={"size": 13})
    _style(figure, 500)
    figure.update_xaxes(title="Predicted digit", type="category", showgrid=False)
    return figure.update_yaxes(
        title="True digit", type="category", autorange="reversed", showgrid=False
    )


def class_count_chart(train: list[int], test: list[int]) -> go.Figure:
    """How many images of each digit MNIST contains."""
    colours = theme.current()
    digits = [str(d) for d in range(10)]
    figure = go.Figure()
    for name, values, colour in (("Training", train, colours.accent), ("Test", test, colours.amber)):
        figure.add_bar(
            x=digits, y=values, name=name, marker={"color": colour, "cornerradius": 4},
            hovertemplate="%{y:,}",
        )
    _style(
        figure, 300, hovermode="x unified", bargap=0.25, bargroupgap=0.08,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    figure.update_xaxes(title="Digit", type="category")
    return figure.update_yaxes(title="Images", gridcolor=colours.line, tickformat=",")


def number_chart(results: list[dict]) -> go.Figure:
    """Share of whole numbers read correctly, by length and spacing."""
    colours = theme.current()
    figure = go.Figure()
    for key, name, colour in (
        ("spaced", "Clear gaps", colours.accent), ("touching", "Touching digits", colours.amber)
    ):
        rows = [row for row in results if key in row]
        figure.add_bar(
            x=[str(row["digits"]) for row in rows],
            y=[row[key] for row in rows],
            name=name,
            text=[f"{row[key]:.0%}" for row in rows],
            textposition="outside",
            textangle=0,
            constraintext="none",
            cliponaxis=False,
            marker={"color": colour, "cornerradius": 4},
            hovertemplate="%{y:.1%}",
        )
    _style(
        figure, 340, hovermode="x unified", bargap=0.3, bargroupgap=0.08,
        legend={"orientation": "h", "y": 1.08, "yanchor": "bottom", "x": 0},
    )
    figure.update_xaxes(title="Digits in the number", type="category")
    return figure.update_yaxes(range=[0, 1.08], tickformat=".0%", gridcolor=colours.line, nticks=5)


def pixel_chart(pixels: np.ndarray) -> go.Figure:
    """The brightness value of every pixel in one image."""
    colours = theme.current()
    figure = go.Figure(
        go.Heatmap(
            z=pixels, colorscale=[[0, colours.shade], [1, colours.accent]], xgap=1, ygap=1,
            colorbar={"title": "Value", "thickness": 10, "outlinewidth": 0},
            hovertemplate="Row %{y}, column %{x}: %{z}<extra></extra>",
        )
    )
    _style(figure, 300)
    figure.update_xaxes(showticklabels=False, showgrid=False, ticks="", constrain="domain")
    return figure.update_yaxes(
        autorange="reversed", showticklabels=False, showgrid=False, ticks="", scaleanchor="x",
        constrain="domain",
    )
