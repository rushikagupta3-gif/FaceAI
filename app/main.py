"""FaceVitals AI app entry point (shared by both people).

    streamlit run app/main.py
"""

import os
import sys

import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

st.set_page_config(page_title="FaceVitals AI", layout="wide")
page = st.sidebar.radio("Page", ["Scanner", "Results"])
st.sidebar.caption("Research prototype — not a medical or diagnostic tool.")

if page == "Scanner":
    try:
        from app import scanner  # Person 1: app/scanner.py should expose render()
        scanner.render()
    except ImportError:
        st.title("Scanner")
        st.info("The scanner page (app/scanner.py, Person 1) has not been merged yet.")
else:
    from app import results
    results.render()
