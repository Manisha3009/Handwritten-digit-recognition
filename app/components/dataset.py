"""Cached access to MNIST for the pages that show it."""

from __future__ import annotations

import streamlit as st

from src.data.load_dataset import load_mnist


@st.cache_resource(show_spinner="Loading MNIST. The first time takes a little longer ...")
def get_mnist():
    """Load MNIST once and share it between visitors. Treat it as read-only."""
    return load_mnist()
