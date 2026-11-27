"""
CIFAR-100 results dashboard (Streamlit).

Run from the project folder:
    streamlit run dashboard/app.py

Shows results and error analysis. No model is loaded, so the app stays
light enough for free hosting (no torch needed).
"""

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, CYAN, ORANGE = "#3b82f6", "#06b6d4", "#f97316"
HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="CIFAR-100", page_icon="🖼️", layout="wide")
st.markdown(
    """<style>
    .card {background: linear-gradient(145deg,#131c2e,#0f1829);
           border:1px solid #22304a; border-radius:16px; padding:16px 18px;}
    .t {color:#8fa3c4; font-size:0.85rem;}
    .v {color:#e6edf7; font-size:1.8rem; font-weight:700;}
    .s {color:#06b6d4; font-size:0.85rem;}
    </style>""", unsafe_allow_html=True)
LAYOUT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
              font=dict(color="#e6edf7"), margin=dict(l=10, r=10, t=30, b=10))


def card(col, title, value, sub=""):
    """Render one KPI card."""
    col.markdown(f'<div class="card"><div class="t">{title}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def show(name, caption):
    """Show an image from dashboard/assets if it exists."""
    path = os.path.join(HERE, "assets", name)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")


st.title("CIFAR-100 Image Classifier")
st.caption("100 classes, 32x32 images, PyTorch. 50,000 train / 10,000 test images. "
           "Random guessing gives 1%.")

tab1, tab2, tab3 = st.tabs(["Results", "Training", "Errors"])

with tab1:
    cols = st.columns(3)
    card(cols[0], "SimpleCNN (CPU, 20 epochs)", "63.65%", "top-5: 88.62%")
    card(cols[1], "SmallResNet (T4, 30 epochs)", "73.97%", "top-5: 93.07%")
    card(cols[2], "ResNet + Cutout, MixUp, smoothing", "75.63%", "top-5 not measured")
    st.write("")
    models = ["SimpleCNN", "SmallResNet", "ResNet + regularization"]
    fig = go.Figure(go.Bar(x=models, y=[63.65, 73.97, 75.63],
                           marker_color=[BLUE, CYAN, ORANGE],
                           text=["63.65%", "73.97%", "75.63%"], textposition="outside"))
    fig.update_layout(height=360, yaxis_title="Top-1 accuracy, %",
                      yaxis_range=[0, 90], **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.write("The plain ResNet overfits (97.5% train vs 73.9% test). Cutout, MixUp "
             "and label smoothing added about 1.7 points.")

with tab2:
    show("curves_simple.png", "Training curves, SimpleCNN")
    st.write("Train and test accuracy stay close for SimpleCNN, so it does not "
             "overfit. ResNet curves were lost with the Colab session; only the "
             "final numbers were kept.")

with tab3:
    left, right = st.columns(2)
    with left:
        show("class_accuracy_simple.png", "Best and worst classes, SimpleCNN")
    with right:
        show("mistakes_simple.png", "Typical mistakes, SimpleCNN")
    st.write("Confusions are logical: girl/woman, maple/oak tree, seal/otter, "
             "plate/bowl, ray/shark.")