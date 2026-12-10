from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "captionnet_frontend"

st.set_page_config(
    page_title="Flickr8k CaptionNet - Vision-Language Inference Studio",
    page_icon="eye",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none;
    }
    .block-container {
        max-width: none;
        padding: 0;
    }
    iframe { display: block; }
    </style>
    """,
    unsafe_allow_html=True,
)

if not (FRONTEND_DIR / "index.html").is_file():
    st.error("The Flickr8k CaptionNet frontend is missing.")
else:
    captionnet = declare_component("captionnet", path=str(FRONTEND_DIR))
    captionnet(key="captionnet_realtime")
