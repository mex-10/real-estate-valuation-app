"""
Meridian Price Estimator
A multi-model Streamlit app for predicting house price per unit area.

Run with:  streamlit run app.py
Keep your .pkl files in the same folder as this file.
"""
from pathlib import Path
import os

# Native Streamlit widgets (including the dataframe canvas) use a light theme.
# Set defaults before importing Streamlit; the stylesheet supplies Roboto.
for _key, _value in {
    "STREAMLIT_THEME_BASE": "light",
    "STREAMLIT_THEME_PRIMARY_COLOR": "#28766B",
    "STREAMLIT_THEME_BACKGROUND_COLOR": "#FFFFFF",
    "STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR": "#F5F7F6",
    "STREAMLIT_THEME_TEXT_COLOR": "#25373C",
    "STREAMLIT_THEME_FONT": "sans serif",
}.items():
    os.environ.setdefault(_key, _value)

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Meridian | Property Analytics",
    page_icon="🏙️",
    layout="wide",
)

APP_DIR = Path(__file__).parent

# ----------------------------------------------------------------------------
# CONFIG: edit this block to change models, ranges, and dataset statistics
# ----------------------------------------------------------------------------

# Dataset average of the target column. Replace with
# df["Y house price of unit area"].mean() from your own data.
DATASET_AVG_PRICE = 37.98

# Chart colours (match the CSS below)
NAVY, PANEL, LINE = "#25373C", "#F5F7F6", "#DCE5E1"
GOLD, IVORY, SLATE = "#28766B", "#FFFFFF", "#596B69"

PING_PER_SQM = 1 / 3.30579   # 1 ping = 3.30579 square metres
PING_PER_SQFT = 1 / 35.5832  # 1 ping = 35.5832 square feet

# 6 input features shared by all four models (must match the scaler column order)
TREE_FEATURES = [
    # X1: Decimal year of the sale (e.g., 2013.50 = mid-2013)
    dict(key="date", label="Transaction date", column="X1 transaction date", unit="year",
         type="float", min=2012.6, max=2013.6, default=2013.1, step=0.05, avg=2013.1,
         help="Transaction date as a decimal year (e.g., 2013.5 ≈ mid-2013)."),
    # X2: Property age in years
    dict(key="age", label="House age", column="X2 house age", unit="years",
         type="float", min=0.0, max=45.0, default=20.0, step=0.5, avg=17.7,
         help="Age of the property in years."),
    # X3: Distance to the closest MRT transit station (metres)
    dict(key="distance", label="Distance to nearest MRT",
         column="X3 distance to the nearest MRT station", unit="m",
         type="float", min=0.0, max=6500.0, default=1000.0, step=50.0, avg=1083.9,
         help="Walking distance to the closest MRT station, in metres."),
    # X4: Count of nearby convenience stores within walking distance
    dict(key="stores", label="Convenience stores nearby",
         column="X4 number of convenience stores", unit="stores",
         type="int", min=0, max=10, default=3, step=1, avg=4.1,
         help="Number of convenience stores within walking distance."),
    # X5: Geographic latitude coordinate (°N)
    dict(key="lat", label="Latitude", column="X5 latitude", unit="°N",
         type="float", min=24.93, max=25.02, default=24.97, step=0.005, avg=24.97,
         help="Geographic latitude of the property."),
    # X6: Geographic longitude coordinate (°E)
    dict(key="lon", label="Longitude", column="X6 longitude", unit="°E",
         type="float", min=121.47, max=121.57, default=121.53, step=0.005, avg=121.53,
         help="Geographic longitude of the property."),
]

# To plug in a new model: set status="ready", fill in model_file, scaler_file
# (use None if the model has no scaler), features, presets, and metrics.
# R² estimates for models without a reported R²: 1 - RMSE² / Var(y_test).
# Var(y_test) = 167.75974452024968 for processed_real_estate.csv,
# test_size=0.2 and random_state=42. These estimates assume the same
# test observations and use rounded reported RMSE. Replace with actual
# notebook scores and set r2_estimated=False once confirmed.
MODELS = {
    "linear": dict(
        name="Linear Regression", icon="📈", status="ready",
        blurb="A simple, transparent baseline: price moves in a straight line with each feature.",
        model_file="linear_model.pkl", scaler_file="linear_scaler.pkl",
        features=TREE_FEATURES,
        presets={
            "🏙️ City centre": dict(date=2013.2, age=8.0, distance=300.0, stores=8, lat=24.98, lon=121.54),
            "🏡 Suburban": dict(date=2013.1, age=20.0, distance=1500.0, stores=4, lat=24.97, lon=121.53),
            "🌳 Remote": dict(date=2013.0, age=32.0, distance=4500.0, stores=1, lat=24.95, lon=121.50),
        },
        metrics={"MAE": 5.31, "RMSE": 7.31, "R²": 0.6811},
        r2_estimated=True,
    ),
    "tree": dict(
        name="Decision Tree", icon="🌳", status="ready",
        blurb="Splits properties into groups with rules like a flowchart (max_depth=5).",
        model_file="tree_model.pkl", scaler_file=None,
        features=TREE_FEATURES,
        presets={
            "🏙️ City centre": dict(date=2013.2, age=8.0, distance=300.0, stores=8, lat=24.98, lon=121.54),
            "🏡 Suburban": dict(date=2013.1, age=20.0, distance=1500.0, stores=4, lat=24.97, lon=121.53),
            "🌳 Remote": dict(date=2013.0, age=32.0, distance=4500.0, stores=1, lat=24.95, lon=121.50),
        },
        metrics={"MAE": 5.02, "RMSE": 7.32, "R²": 0.6808},
        r2_estimated=False,
    ),
    "knn": dict(
        name="K-Nearest Neighbours", icon="📍", status="ready",
        blurb="Prices a property by looking at the most similar ones in the data.",
        model_file="knn_model.pkl", scaler_file="knn_scaler.pkl",
        features=TREE_FEATURES,
        presets={
            "🏙️ City centre": dict(date=2013.2, age=8.0, distance=300.0, stores=8, lat=24.98, lon=121.54),
            "🏡 Suburban": dict(date=2013.1, age=20.0, distance=1500.0, stores=4, lat=24.97, lon=121.53),
            "🌳 Remote": dict(date=2013.0, age=32.0, distance=4500.0, stores=1, lat=24.95, lon=121.50),
        },
        metrics={"MAE": 4.53, "RMSE": 6.40, "R²": 0.7558},
        r2_estimated=False,
    ),
    "svr": dict(
        name="Support Vector Regression", icon="🔮", status="ready",
        blurb="Uses an RBF kernel to capture non-linear property pricing patterns.",
        model_file="svr_model.pkl", scaler_file=None,
        features=TREE_FEATURES,
        presets={
            "🏙️ City centre": dict(date=2013.2, age=8.0, distance=300.0, stores=8, lat=24.98, lon=121.54),
            "🏡 Suburban": dict(date=2013.1, age=20.0, distance=1500.0, stores=4, lat=24.97, lon=121.53),
            "🌳 Remote": dict(date=2013.0, age=32.0, distance=4500.0, stores=1, lat=24.95, lon=121.50),
        },
        metrics={"MAE": 3.9999, "RMSE": 5.7351, "R²": 0.8039},
    ),
}

# ----------------------------------------------------------------------------
# TASK PAGES: replace the text and image filenames below. Put your images in an
# "images" folder next to app.py. Missing images show a dashed placeholder.
# Each page shows: page title, then for every section a divider, a title, an
# image and a paragraph. To add a section, copy one dict(...) line group.
# ----------------------------------------------------------------------------

TASK_IMAGE_GAP = 16  # pixels of space between each image and its paragraph
TASK_IMAGE_LAYOUT = [1, 3, 1]  # image sits in the middle number; make it bigger for a larger image

TASK_CONTENT = {
    "task5": dict(
        title="Statistical Inference",
        sections=[
            dict(
                title="Research Question and Method",
                image="task5_boxplot.png",
                paragraph="This section evaluates whether average house prices differ significantly between newer properties (below 10 years) and older properties (10 years or above). Welch's independent two-sample t-test was selected because it compares the means of two independent groups without assuming equal population variances. Using all 414 observations, the dataset was divided into 109 newer properties and 305 older properties, and the test was conducted at a significance level of α = 0.05."
            ),
            dict(
                title="Results and Interpretation",
                image="task5_results.png",
                paragraph="The newer group recorded a mean house price of 46.64, while the older group recorded a mean of 34.89, producing a mean difference of 11.75 units (10,000 NTD per ping). Welch's t-test yielded t = 8.5825 with p = 2.5741 × 10⁻¹⁵ and a 95% confidence interval of [9.0505, 14.4498]. Because the p-value is far below 0.05 and the confidence interval does not include zero, the null hypothesis is rejected. This provides strong statistical evidence that newer properties have higher average prices in the observed dataset, although other variables such as MRT accessibility and location may also contribute to the difference."
            ),
        ],
    ),
}

# ----------------------------------------------------------------------------
# REPORT FIGURES: image files for the Data Preparation, EDA and Statistical Inference pages.
# Put the files in an "images" folder next to this script. A dashed box shows if one is missing.
# ----------------------------------------------------------------------------

REPORT_FIGURES = {
    "selection": "selection.png",
    "cleaning": "cleaning.png",
    "split": "split.png",
    "heatmap": "heatmap.png",
    "scatter": "scatter.png",
    "boxplot": "boxplot.png",
    "stores": "stores.png",
    "inf_store": "inf_store.jpg",
    "inf_mrt": "inf_mrt.jpg",
    "inf_knn": "inf_knn.jpg",
    "inf_age": "inf_age.jpg",
}

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600;700&display=swap');

:root{color-scheme:light;--bg:#FFFFFF;--panel:#FFFFFF;--line:#DCE5E1;--gold:#28766B;--ivory:#25373C;--muted:#596B69;--serif:Roboto,Arial,sans-serif;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#FFFFFF!important;color:var(--ivory)!important;font-family:Roboto,Arial,sans-serif;}
[data-testid="stMainBlockContainer"],.block-container{max-width:1320px;padding-top:3rem;padding-bottom:3rem;}
[data-testid="stHeader"]{background:transparent!important;}
[data-testid="stHeader"] *,[data-testid="stToolbar"] *{color:var(--ivory)!important;}
h1,h2,h3,h4{color:var(--ivory)!important;font-family:var(--serif)!important;font-weight:500!important;letter-spacing:-.025em;}
h1{font-size:2.8rem!important;} h2{font-size:2rem!important;} h3{font-size:1.5rem!important;}
p,label,li,[data-testid="stWidgetLabel"] *{color:var(--ivory);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{color:var(--muted)!important;line-height:1.55;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#FFFFFF,#F5F7F6)!important;border-right:1px solid var(--line);}
[data-testid="stSidebarContent"],[data-testid="stSidebar"] > div{background:transparent!important;}
.brand{padding:12px 4px 22px;display:flex;align-items:center;gap:12px;border-bottom:1px solid var(--line);margin-bottom:12px;}
.brand-mark{border:1px solid var(--gold);width:43px;height:43px;display:grid;place-items:center;font-family:var(--serif);font-size:1.7rem;color:var(--gold);border-radius:2px;}
.brand-name{font-family:var(--serif);font-size:1.45rem;letter-spacing:.10em;text-transform:uppercase;color:var(--ivory);}
.brand-sub,.side-title{font-size:.69rem;letter-spacing:.14em;text-transform:uppercase;color:var(--gold);}
.side-title{margin:12px 0 5px;}
.stButton button,.stDownloadButton button{border:1px solid #28766B!important;border-radius:5px!important;color:var(--gold)!important;background:#FFFFFF!important;min-height:42px;font-weight:500;transition:background .15s,color .15s;}
.stButton button p,.stDownloadButton button p{color:inherit!important;}
.stButton button[kind="primary"],.stButton button[data-testid="stBaseButton-primary"]{background:#28766B!important;color:#25373C!important;border-color:var(--gold)!important;}
.stButton button:hover,.stDownloadButton button:hover{background:#E8F2EE!important;color:#25373C!important;border-color:var(--gold)!important;}
.stButton button:focus-visible,.stDownloadButton button:focus-visible{outline:2px solid #28766B;outline-offset:2px;}
[data-testid="stSidebar"] .stButton button{justify-content:flex-start!important;text-align:left!important;padding:8px 12px!important;border:0!important;border-left:2px solid transparent!important;background:transparent!important;color:var(--muted)!important;border-radius:2px!important;min-height:36px;}
[data-testid="stSidebar"] .stButton button > div{justify-content:flex-start!important;}
[data-testid="stSidebar"] .stButton button[kind="primary"],[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]{background:rgba(40,118,107,.13)!important;color:var(--gold)!important;border-left:2px solid var(--gold)!important;}
[data-testid="stSidebar"] .stButton button:hover{background:rgba(40,118,107,.10)!important;color:var(--ivory)!important;}
[data-testid="stExpander"] details{background:#FFFFFF!important;border-color:var(--line)!important;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--gold)!important;}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"] > div{background:#FFFFFF!important;border-color:var(--line)!important;}
[data-baseweb="input"] input,[data-baseweb="select"] *{color:var(--ivory)!important;-webkit-text-fill-color:var(--ivory)!important;}
[data-testid="stNumberInput"] button{background:#FFFFFF!important;color:var(--ivory)!important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] [role="listbox"]{background:#FFFFFF!important;}
div[data-baseweb="popover"] li,div[data-baseweb="popover"] li *{color:var(--ivory)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--gold)!important;border-color:var(--gold)!important;}
[data-testid="stSlider"] [data-testid="stThumbValue"]{color:var(--gold)!important;}
[data-testid="stMetric"]{background:linear-gradient(145deg,#FFFFFF,#F5F7F6);border:1px solid var(--line);border-radius:7px;padding:18px;}
[data-testid="stMetricLabel"] p{color:var(--muted)!important;}
[data-testid="stMetricValue"]{color:var(--ivory)!important;font-family:var(--serif);}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--panel);border:1px solid var(--line)!important;border-radius:8px;}
[data-testid="stAlert"],[data-testid="stNotification"],[data-testid="stToast"]{background:#E8F2EE!important;border:1px solid #28766B;}
[data-testid="stAlert"] *,[data-testid="stNotification"] *,[data-testid="stToast"] *{color:var(--ivory)!important;}
hr{border-color:var(--line)!important;}
.hero-premium{position:relative;min-height:420px;display:flex;align-items:center;overflow:hidden;background:linear-gradient(120deg,#FFFFFF,#DCE5E1);border:1px solid #DCE5E1;border-radius:10px;margin-bottom:10px;isolation:isolate;box-shadow:0 10px 28px rgba(37,55,60,.10);}
.hero-premium img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center center;z-index:-2;}
.hero-premium:after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(255,255,255,.97) 0%,rgba(255,255,255,.92) 28%,rgba(255,255,255,.58) 48%,rgba(255,255,255,.16) 72%,rgba(255,255,255,0) 100%);z-index:-1;}
.hero-copy{padding:44px;max-width:56%;}
.eyebrow{font-size:.72rem;letter-spacing:.19em;text-transform:uppercase;color:var(--gold);margin-bottom:12px;}
.hero-copy h1{font-size:clamp(2.1rem,4vw,3.8rem)!important;line-height:1.07;margin:0 0 16px!important;}
.hero-copy p{font-size:1rem;line-height:1.7;color:#435653;max-width:420px;margin:0;}
.hero-foot{font-size:.74rem;color:var(--muted);margin-top:25px;letter-spacing:.05em;}
.section-kicker{font-size:.72rem;letter-spacing:.17em;color:var(--gold);text-transform:uppercase;margin-top:13px;}
.model-tile{min-height:108px;padding:4px 2px;}
.model-tile h4{font-size:1.25rem!important;margin:0 0 10px;line-height:1.25;}
.model-tile .metric-line{font-size:.78rem;color:var(--gold);line-height:1.7;}
.model-tile .ordinal{font-size:.68rem;letter-spacing:.14em;color:var(--muted);margin:0 0 9px;}
.module-tile{min-height:72px;padding:2px;}
.module-tile h4{font-size:1.2rem!important;margin:0 0 7px;}
.module-tile p{color:var(--muted);font-size:.85rem;line-height:1.5;margin:0;}
/* Real Streamlit buttons styled as tabs. Only the selected model is rendered. */
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button{border:0!important;border-bottom:2px solid #DCE5E1!important;background:transparent!important;color:var(--muted)!important;border-radius:0!important;min-height:55px;padding:8px 4px;}
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[kind="primary"],:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[data-testid="stBaseButton-primary"]{border-bottom:2px solid var(--gold)!important;background:rgba(40,118,107,.10)!important;color:var(--gold)!important;}
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button:hover{background:#F5F7F6!important;color:var(--ivory)!important;}
.card{border:1px solid var(--line);border-radius:8px;padding:20px;background:var(--panel);}
.card p{color:var(--muted);}
.house-wrap{border:1px solid var(--line);border-radius:8px;overflow:hidden;background:#FFFFFF;margin-bottom:12px;}
.price-card{background:linear-gradient(130deg,#E8F2EE,#FFFFFF);border:1px solid #28766B;border-radius:8px;padding:24px;}
.price-card .label,.price-card .unit,.scale-note{color:var(--muted);font-size:.85rem;}
.price-card .big{font-family:var(--serif);font-size:3.5rem;color:var(--gold);line-height:1.15;}
.scale{position:relative;height:6px;background:#FFFFFF;margin:18px 0 8px;border-radius:6px;}
.scale .fill{position:absolute;top:0;bottom:0;left:0;background:var(--gold);border-radius:6px;}
.scale .avg{position:absolute;top:-4px;bottom:-4px;background:var(--ivory);width:2px;}
.stat-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:10px;}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:15px;}
.stat-label{font-size:.78rem;color:var(--muted);}
.stat-value{font-family:var(--serif);font-size:1.35rem;color:var(--ivory);margin-top:5px;overflow-wrap:anywhere;}
.img-slot{border:1px dashed #D5E1DC;border-radius:6px;min-height:130px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--muted);text-align:center;padding:16px;}
.img-slot span{font-size:.8rem;}
[class*="st-key-task_text"] p{line-height:1.75;color:#435653;}
[data-testid="stTable"] table{width:100%;border-collapse:collapse;background:#FFFFFF;}
[data-testid="stTable"] th{background:#DCE5E1;color:var(--gold);text-align:left;}
[data-testid="stTable"] td,[data-testid="stTable"] th{border-bottom:1px solid var(--line);padding:13px;color:var(--ivory);}
@media(max-width:800px){.hero-premium{min-height:350px}.hero-copy{max-width:80%;padding:26px}.hero-premium:after{background:linear-gradient(90deg,rgba(255,255,255,.98),rgba(255,255,255,.92) 65%,rgba(255,255,255,.62))}.stat-grid{grid-template-columns:1fr;}}

/* Apply the typeface to native widgets as well as custom content. */
html,body,.stApp,[data-testid="stAppViewContainer"],button,input,select,textarea,[data-baseweb="input"],[data-baseweb="select"], [data-testid="stMarkdownContainer"]{font-family:Roboto,Arial,sans-serif!important;}
[data-testid="stMain"],[data-testid="stMainBlockContainer"]{background-color:#FFFFFF!important;}
[data-testid="stHeader"]{background:rgba(255,255,255,.96)!important;}
[data-testid="stMetricValue"],.price-card .big,.stat-value{font-weight:600;}
[data-testid="stTable"] th{background:#DCE5E1!important;color:#25373C!important;font-weight:600;}
[data-testid="stTable"] td{background:#FFFFFF!important;color:#25373C!important;}
[data-testid="stTable"] tr:nth-child(even) td{background:#FFFFFF!important;}
[data-testid="stTable"] table{font-variant-numeric:tabular-nums;}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div{color:#28766B;}
.scale{background:#F5F7F6;}
.best-model{margin:12px 0 8px;padding:22px 24px;border:1px solid #28766B;border-left:4px solid #28766B;border-radius:8px;background:linear-gradient(120deg,#E8F2EE,#FFFFFF);}
.best-model .eyebrow{margin-bottom:8px;}
.best-model h3{font-size:1.65rem!important;margin:0 0 8px!important;}
.best-model p{color:#435653;line-height:1.6;margin:0 0 10px;}
.best-model .best-metrics{font-size:1rem;font-weight:600;color:#28766B;line-height:1.8;}
/* Dedicated property visualisation panel, separate from the input sliders. */
.st-key-property_preview{
    background:#DCE5E1;
    border:1px solid #D5E1DC;
    border-radius:14px;
    padding:clamp(14px,2vw,24px);
    box-sizing:border-box;
    box-shadow:0 4px 16px rgba(37,55,60,.06);
}
.st-key-property_preview .house-wrap{
    background:#FFFFFF;
    border:1px solid #D5E1DC;
    border-radius:10px;
    margin-bottom:4px;
}
.st-key-property_preview [data-testid="stCaptionContainer"],
.st-key-property_preview [data-testid="stCaptionContainer"] p{
    color:#435653!important;
    line-height:1.55;
}

/* Research workspace: lightweight editorial cards, consistent with Meridian. */
.research-label{color:#28766B;font-size:.71rem;letter-spacing:.13em;text-transform:uppercase;font-weight:600;margin:4px 0 7px;}
.research-card{background:#FFFFFF;border:1px solid #DCE5E1;border-radius:12px;padding:20px 22px;margin:0;box-sizing:border-box;}
.research-card h4{font-size:1.15rem!important;margin:0 0 9px;letter-spacing:-.015em;}
.research-card p{font-size:.94rem;color:#435653;line-height:1.62;margin:0;}
.research-card p+p{margin-top:9px;}
.research-card strong{color:#25373C;}
.research-number{font-size:1.85rem;color:#28766B;font-weight:600;line-height:1.15;margin:6px 0;}
.research-split{display:flex;overflow:hidden;border-radius:7px;border:1px solid #DCE5E1;min-height:45px;margin:15px 0 8px;}
.research-split .train{width:80%;background:#DCE5E1;color:#25373C;padding:12px 14px;font-weight:600;}
.research-split .test{width:20%;background:#E8F2EE;color:#25373C;padding:12px 8px;text-align:center;font-weight:600;}
.research-split-labels{display:flex;justify-content:space-between;color:#596B69;font-size:.82rem;gap:8px;}
.research-insight{border-left:3px solid #28766B;background:#F5F7F6;padding:15px 17px;border-radius:0 8px 8px 0;margin:10px 0;line-height:1.6;color:#435653;font-size:.94rem;}
:is(.st-key-eda_research,.st-key-inference_research) [data-baseweb="tab-list"]{gap:10px;flex-wrap:wrap;border-bottom:1px solid #DCE5E1;}
:is(.st-key-eda_research,.st-key-inference_research) [data-baseweb="tab"]{padding:9px 14px;font-weight:500;color:#596B69;}
:is(.st-key-eda_research,.st-key-inference_research) [aria-selected="true"]{color:#28766B!important;}
:is(.st-key-eda_research,.st-key-inference_research) [data-testid="stImage"]{border:1px solid #DCE5E1;border-radius:9px;overflow:hidden;background:#FFFFFF;padding:5px;}
@media(max-width:700px){.research-card{padding:15px;}.research-split .train,.research-split .test{padding:10px 5px;font-size:.8rem;}}


/* Meridian natural palette: charcoal, slate and muted teal. */
:root{--sage:#DCE5E1;--olive:#F5F7F6;--cream:#FFFFFF;--sand:#E8F2EE;--caramel:#28766B;--ink:#25373C;--accent-ink:#28766B;--gold:#28766B;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,var(--olive),var(--sage))!important;}
.brand-mark{background:var(--sage);border-color:var(--caramel);color:var(--ink);}
.stButton button,.stDownloadButton button{transition:background-color .2s ease,border-color .2s ease,color .2s ease,box-shadow .2s ease,transform .2s ease;}
.stButton button:not(:disabled):hover,.stDownloadButton button:not(:disabled):hover{background:var(--sand)!important;border-color:var(--caramel)!important;color:var(--ink)!important;box-shadow:0 4px 12px rgba(37,55,60,.12);transform:translateY(-1px);}
.stButton button[kind="primary"],.stButton button[data-testid="stBaseButton-primary"]{background:var(--caramel)!important;border-color:#28766B!important;color:var(--ink)!important;}
.stButton button[kind="primary"]:hover,.stButton button[data-testid="stBaseButton-primary"]:hover{background:var(--sage)!important;}
[data-testid="stSidebar"] .stButton button:not(:disabled):hover{background:var(--sand)!important;border-left:2px solid var(--caramel)!important;box-shadow:none;transform:translateX(2px);}
[data-testid="stSidebar"] .stButton button[kind="primary"],[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]{background:var(--cream)!important;color:var(--ink)!important;border-left:3px solid var(--caramel)!important;}
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button{background:transparent!important;border-bottom:2px solid var(--sage)!important;}
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button:not(:disabled):hover{background:var(--sand)!important;box-shadow:none;transform:none;border-bottom-color:var(--caramel)!important;}
:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[kind="primary"],:is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[data-testid="stBaseButton-primary"]{background:var(--sage)!important;border-bottom:3px solid var(--caramel)!important;color:var(--ink)!important;}
[data-baseweb="tab"]{transition:background-color .2s ease,color .2s ease;border-radius:6px 6px 0 0;}
[data-baseweb="tab"]:hover{background:var(--sand)!important;color:var(--ink)!important;}
[data-baseweb="tab"][aria-selected="true"]{background:var(--olive)!important;color:var(--ink)!important;}
[data-baseweb="tab-highlight"]{background-color:var(--caramel)!important;}
[data-testid="stMetric"],.research-card,.stat,.price-card,.best-model,.st-key-property_preview,[data-testid="stVerticalBlockBorderWrapper"],div[data-testid="stVerticalBlock"]:has(> div > [data-testid="stMarkdown"] .model-tile),div[data-testid="stVerticalBlock"]:has(> div > [data-testid="stMarkdown"] .module-tile){transition:background-color .2s ease,border-color .2s ease,box-shadow .2s ease;}
[data-testid="stMetric"]:hover,.research-card:hover,.stat:hover,.price-card:hover,.best-model:hover,.st-key-property_preview:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover,div[data-testid="stVerticalBlock"]:has(> div > [data-testid="stMarkdown"] .model-tile):hover,div[data-testid="stVerticalBlock"]:has(> div > [data-testid="stMarkdown"] .module-tile):hover{border-color:var(--caramel)!important;box-shadow:0 5px 16px rgba(37,55,60,.12);}
[data-testid="stMetric"]:hover,.research-card:hover,.stat:hover{background:var(--olive)!important;}
[data-testid="stTable"] tbody tr:hover td,[data-testid="stTable"] tbody tr:nth-child(even):hover td{background:var(--sand)!important;}
[data-testid="stExpander"] summary{transition:background-color .2s ease;}
[data-testid="stExpander"] summary:hover{background:var(--olive)!important;}
[data-baseweb="input"]:hover,[data-baseweb="select"] > div:hover{border-color:var(--caramel)!important;}
[data-testid="stSlider"] [role="slider"]{background:var(--caramel)!important;border-color:#28766B!important;transition:box-shadow .2s ease;}
[data-testid="stSlider"] [role="slider"]:hover{box-shadow:0 0 0 5px rgba(40,118,107,.25);}
[data-testid="stNumberInput"] button:hover{background:var(--sand)!important;}
.scale .fill{background:var(--caramel);}
.hero-premium img{transition:transform .5s ease;}
.hero-premium:hover img{transform:scale(1.015);}
@media(prefers-reduced-motion:reduce){.stApp *, .stApp *::before, .stApp *::after{transition:none!important;animation:none!important;}.stApp *:hover{transform:none!important;}}

/* Dark navigation / white workspace. */
:root{--bg:#FFFFFF;--panel:#FFFFFF;--cream:#FFFFFF;--sidebar-bg:#17272E;--sidebar-surface:#253C43;--sidebar-text:#F6FAF9;--sidebar-muted:#BDCECD;--sidebar-line:#496268;}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"],.block-container{background:#FFFFFF!important;background-color:#FFFFFF!important;}
[data-testid="stHeader"]{background:rgba(255,255,255,.97)!important;}
[data-testid="stSidebar"]{background:#17272E!important;border-right:1px solid #314B50!important;color:var(--sidebar-text)!important;}
[data-testid="stSidebarContent"],[data-testid="stSidebar"] > div{background:transparent!important;}
[data-testid="stSidebar"] .brand{border-bottom-color:var(--sidebar-line);}
[data-testid="stSidebar"] .brand-mark{background:#253C43;color:#FFFFFF;border-color:#81B7A8;}
[data-testid="stSidebar"] .brand-name{color:#FFFFFF!important;}
[data-testid="stSidebar"] .brand-sub,[data-testid="stSidebar"] .side-title{color:var(--sidebar-muted)!important;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] li,[data-testid="stSidebar"] [data-testid="stWidgetLabel"] *{color:var(--sidebar-text)!important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:var(--sidebar-muted)!important;}
[data-testid="stSidebar"] hr{border-color:var(--sidebar-line)!important;}
[data-testid="stSidebar"] .stButton button{background:transparent!important;color:var(--sidebar-text)!important;border-left:3px solid transparent!important;border-radius:5px!important;}
[data-testid="stSidebar"] .stButton button p{color:inherit!important;}
[data-testid="stSidebar"] .stButton button:not(:disabled):hover{background:#314B50!important;color:#FFFFFF!important;border-left:3px solid #81B7A8!important;}
[data-testid="stSidebar"] .stButton button[kind="primary"],[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"], [data-testid="stSidebar"] .stButton button[kind="primary"]:hover,[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:hover{background:#355A5D!important;color:#FFFFFF!important;border-left:3px solid #81B7A8!important;}
[data-testid="stSidebar"] [data-baseweb="input"],[data-testid="stSidebar"] [data-baseweb="base-input"],[data-testid="stSidebar"] [data-baseweb="select"] > div{background:#253C43!important;border-color:#47646A!important;}
[data-testid="stSidebar"] [data-baseweb="input"] input,[data-testid="stSidebar"] [data-baseweb="select"] *{color:#F6FAF9!important;-webkit-text-fill-color:#F6FAF9!important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button{background:#253C43!important;color:#F6FAF9!important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover{background:#3C585C!important;}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] *,[data-testid="stSidebar"] [data-testid="stSidebarHeader"] svg{color:#FFFFFF!important;fill:currentColor;}
[data-testid="stMain"] .stButton button[kind="primary"],[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"]{color:#FFFFFF!important;border-color:#28766B!important;}
[data-testid="stMain"] .stButton button[kind="primary"]:hover,[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"]:hover{background:#205C54!important;color:#FFFFFF!important;}
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[kind="primary"],[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[data-testid="stBaseButton-primary"]{background:#E8F2EE!important;color:#205C54!important;border:0!important;border-bottom:3px solid #28766B!important;}


/* Natural editorial finish: subtle gradient navigation, white workspace, teal accents. */
:root {
  --bg:#FFFFFF; --panel:#FFFFFF; --line:#DCE5E1; --gold:#28766B;
  --ivory:#25373C; --muted:#596B69; --sage:#DCE5E1; --olive:#F5F7F6;
  --cream:#FFFFFF; --sand:#E8F2EE; --caramel:#28766B; --ink:#25373C;
  --sidebar-text:#F6FAF9; --sidebar-muted:#BDCECD; --sidebar-line:rgba(255,255,255,.15);
}
[data-testid="stSidebar"] {
  background:linear-gradient(155deg,#15252C 0%,#253D48 48%,#315C58 100%)!important;
  border-right:0!important;
}
[data-testid="stSidebarContent"],[data-testid="stSidebar"] > div {background:transparent!important;}
[data-testid="stSidebar"] .brand-mark{background:rgba(255,255,255,.075);border-color:#81B7A8;border-radius:10px;color:#F6FAF9;}
[data-testid="stSidebar"] .brand-name{font-weight:600;letter-spacing:.07em;}
[data-testid="stSidebar"] .brand-sub,[data-testid="stSidebar"] .side-title{color:#C2D4D2!important;}
[data-testid="stSidebar"] .stButton button{border-radius:8px!important;min-height:40px;padding:9px 12px!important;}
[data-testid="stSidebar"] .stButton button:not(:disabled):hover{background:rgba(255,255,255,.09)!important;border-left:3px solid #81B7A8!important;}
[data-testid="stSidebar"] .stButton button[kind="primary"],
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover,
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]:hover{background:rgba(129,183,168,.18)!important;color:#FFFFFF!important;border-left:3px solid #81B7A8!important;}
[data-testid="stSidebar"] [data-baseweb="input"],[data-testid="stSidebar"] [data-baseweb="base-input"],[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-testid="stNumberInput"] button{background:#263C42!important;border-color:#526C70!important;color:#F6FAF9!important;}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover{background:#3B575A!important;}
[data-testid="stMainBlockContainer"],.block-container{max-width:1320px;padding-top:2.6rem;padding-bottom:3.5rem;}
/* A two-part hero keeps the user's photograph clear, not washed out by a full-width overlay. */
.hero-premium{min-height:380px;background:#F5F7F6;border:1px solid #E1E8E4;border-radius:18px;box-shadow:0 6px 24px rgba(37,55,60,.055);margin-bottom:12px;}
.hero-premium img{left:46%;right:0;width:54%;height:100%;object-position:center 59%;}
.hero-premium:after{background:linear-gradient(90deg,#F5F7F6 0%,#F5F7F6 44%,rgba(245,247,246,.75) 47%,rgba(245,247,246,0) 57%);}
.hero-copy{max-width:46%;padding:clamp(23px,3.2vw,48px);box-sizing:border-box;}
.hero-copy h1{font-size:clamp(2rem,3vw,3.15rem)!important;font-weight:600!important;letter-spacing:-.035em;}
.hero-copy p{color:#435653;font-size:1rem;line-height:1.65;}
.hero-foot{letter-spacing:.04em;font-size:.7rem;}
/* Neutral, softly separated content cards. */
[data-testid="stMetric"],.card,.stat,.research-card,[data-testid="stVerticalBlockBorderWrapper"]{background:#FFFFFF!important;border:1px solid #DCE5E1!important;border-radius:12px;box-shadow:0 2px 10px rgba(37,55,60,.035);}
[data-testid="stMetric"]{padding:17px 19px;}
[data-testid="stMetricValue"]{font-size:1.8rem;}
[data-testid="stMetric"]:hover,.research-card:hover,.stat:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover{background:#FAFCFB!important;border-color:#9EBDB3!important;box-shadow:0 5px 16px rgba(37,55,60,.07);}
.model-tile h4{font-size:1.12rem!important;font-weight:600!important;}
.module-tile h4{font-size:1.12rem!important;}
.eyebrow,.section-kicker,.research-label{color:#28766B!important;letter-spacing:.12em;font-weight:600;}
.stButton button,.stDownloadButton button{border:1px solid #CAD9D4!important;background:#FFFFFF!important;color:#205C54!important;border-radius:8px!important;min-height:42px;}
.stButton button:not(:disabled):hover,.stDownloadButton button:not(:disabled):hover{background:#E8F2EE!important;border-color:#8AB3A6!important;color:#205C54!important;box-shadow:0 4px 12px rgba(37,55,60,.08);}
[data-testid="stMain"] .stButton button[kind="primary"],[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"]{background:#28766B!important;border-color:#28766B!important;color:#FFFFFF!important;}
[data-testid="stMain"] .stButton button[kind="primary"]:hover,[data-testid="stMain"] .stButton button[data-testid="stBaseButton-primary"]:hover{background:#205C54!important;color:#FFFFFF!important;}
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button{background:transparent!important;border:0!important;border-bottom:2px solid #DCE5E1!important;border-radius:6px 6px 0 0!important;color:#596B69!important;}
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button:not(:disabled):hover{background:#F5F7F6!important;color:#205C54!important;box-shadow:none;transform:none;}
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[kind="primary"],[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[kind="primary"]:hover,[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button[data-testid="stBaseButton-primary"]:hover{background:#E8F2EE!important;color:#205C54!important;border:0!important;border-bottom:3px solid #28766B!important;}
.st-key-property_preview{background:#F1F5F3!important;border:1px solid #D5E1DC!important;box-shadow:0 4px 16px rgba(37,55,60,.05);}
.st-key-property_preview .house-wrap{background:#FFFFFF;border-color:#D5E1DC;}
.price-card,.best-model{background:#F1F7F4;border:1px solid #C7DFD6;border-radius:12px;}
.best-model{border-left:4px solid #28766B;}
.price-card .big,.best-model .best-metrics,.research-number{color:#205C54;}
.scale{background:#DCE5E1;}
.research-insight{background:#F1F7F4;border-left-color:#28766B;}
.research-split .train{background:#28766B;color:white;}
.research-split .test{background:#E8F2EE;color:#25373C;}
[data-testid="stTable"] th{background:#F1F5F3!important;color:#25373C!important;}
[data-testid="stTable"] td,[data-testid="stTable"] tr:nth-child(even) td{background:#FFFFFF!important;}
[data-testid="stTable"] tbody tr:hover td,[data-testid="stTable"] tbody tr:nth-child(even):hover td{background:#F1F7F4!important;}
/* Keep warnings/errors semantically distinct rather than turning them green. */
[data-testid="stAlert"],[data-testid="stNotification"]{background:inherit!important;border:1px solid #DCE5E1;}
[data-testid="stToast"]{background:#F1F7F4!important;border:1px solid #C7DFD6;}
@media(max-width:800px){
 .hero-premium{min-height:0;display:flex;flex-direction:column;align-items:stretch;}
 .hero-premium img{position:relative;inset:auto;order:2;width:100%;height:250px;object-position:center 60%;z-index:0;}
 .hero-premium:after{display:none;}
 .hero-copy{max-width:100%;padding:26px;order:1;}
 .hero-copy h1{font-size:2.1rem!important;}
 .hero-foot{margin-top:16px;}
}


/* Interaction and section hierarchy: scoped to native Streamlit widgets. */
:root{--section-stone:#F5F7F6;--section-mint:#EFF6F3;--section-sand:#FAF7F1;--section-blue:#F1F5F8;}
/* EDA tabs: visibly respond to hover and keyboard focus. */
:is(.st-key-eda_research,.st-key-inference_research) [role="tablist"]{gap:8px!important;flex-wrap:wrap!important; padding:4px 3px 6px!important;border-bottom:1px solid #DCE5E1!important;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"]{position:relative;min-height:42px;padding:10px 16px!important;border:1px solid transparent!important;border-radius:8px!important;background:transparent!important;color:#435653!important;cursor:pointer;transition:background-color .18s ease,color .18s ease,border-color .18s ease,box-shadow .18s ease;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"] *{color:inherit!important;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"]:hover{background:#E1EFE9!important;color:#205C54!important;border-color:#B8D4CA!important;box-shadow:0 2px 6px rgba(37,55,60,.09);}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"][aria-selected="true"]{background:#DDEEE7!important;color:#205C54!important;border-color:#A9CFC0!important;font-weight:600!important;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"][aria-selected="true"]:hover{background:#CFE6DC!important;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tab"]:focus-visible{outline:2px solid #28766B!important;outline-offset:2px;}
:is(.st-key-eda_research,.st-key-inference_research) [data-baseweb="tab-highlight"],:is(.st-key-eda_research,.st-key-inference_research) [data-testid="stTabs"] [data-baseweb="tab-highlight"]{background-color:#28766B!important;height:3px!important;}
:is(.st-key-eda_research,.st-key-inference_research) [data-baseweb="tab-border"]{background:#DCE5E1!important;}
/* Sidebar helper text and tooltip trigger. */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] small{color:#E2EFEB!important;opacity:1!important;}
/* Sidebar help: white outlined circle and question mark, transparent center.
   Keep Streamlit's original hover target and tooltip behavior. */
[data-testid="stSidebar"] :is([data-testid="stTooltipIcon"],[data-testid="stTooltipHoverTarget"]):not(:is([data-testid="stTooltipIcon"],[data-testid="stTooltipHoverTarget"]) *){
  display:inline-flex!important;align-items:center;justify-content:center;
  width:18px!important;height:18px!important;min-width:18px;min-height:18px;
  background:transparent url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2024%2024%22%3E%3Ccircle%20cx%3D%2212%22%20cy%3D%2212%22%20r%3D%2210.3%22%20fill%3D%22none%22%20stroke%3D%22white%22%20stroke-width%3D%221.65%22%2F%3E%3Cpath%20d%3D%22M8.2%209.1C8.5%206.9%2010%205.8%2012.2%205.8c2.6%200%204.2%201.6%204.2%203.6%200%201.6-1%202.7-2.5%203.8-1.2.9-1.7%201.5-1.7%202.5h-2.2c0-2%20%20.8-3%202.3-4.2%201.2-.9%201.8-1.4%201.8-2.2%200-1-.8-1.6-2-1.6-1.1%200-1.7.6-1.9%201.7zM10%2017h2.3v2.3H10z%22%20fill%3D%22white%22%2F%3E%3C%2Fsvg%3E") center / 18px 18px no-repeat!important;
  color:transparent!important;fill:none!important;stroke:none!important;
  border:0!important;box-shadow:none!important;opacity:1!important;cursor:help;
  text-shadow:none!important;
}
[data-testid="stSidebar"] :is([data-testid="stTooltipIcon"],[data-testid="stTooltipHoverTarget"]) :not([role="tooltip"]):not([role="tooltip"] *):not([data-testid="stTooltipContent"]):not([data-testid="stTooltipContent"] *){
  color:transparent!important;fill:none!important;stroke:none!important;
  background:transparent!important;border:0!important;box-shadow:none!important;text-shadow:none!important;
}
[data-testid="stSidebar"] :is([data-testid="stTooltipIcon"],[data-testid="stTooltipHoverTarget"]) svg,
[data-testid="stSidebar"] :is([data-testid="stTooltipIcon"],[data-testid="stTooltipHoverTarget"]) svg *{opacity:0!important;}
/* Tooltip popovers can be rendered outside the sidebar in a portal. */
[role="tooltip"],[data-baseweb="tooltip"],[data-testid="stTooltipContent"]{background:#20343C!important;color:#FFFFFF!important;border-radius:7px!important;}
[role="tooltip"] *,[data-baseweb="tooltip"] *,[data-testid="stTooltipContent"] *{color:#FFFFFF!important;opacity:1!important;}
[data-testid="stSidebar"] .sidebar-hint{font-size:.79rem;line-height:1.55;color:#E8F3F0!important;background:rgba(255,255,255,.085);border:1px solid rgba(255,255,255,.18);border-radius:8px;padding:12px 13px;margin:5px 0 8px;}
[data-testid="stSidebar"] .sidebar-hint strong{color:#FFFFFF!important;}
/* Explicit section containers: use light backgrounds without tinting the whole page. */
[class*="st-key-section_"]{border:1px solid #DEE7E3!important;border-radius:14px!important;padding:clamp(14px,2vw,24px)!important;box-sizing:border-box;}
[class*="st-key-section_stone_"]{background:var(--section-stone)!important;}
[class*="st-key-section_mint_"]{background:var(--section-mint)!important;}
[class*="st-key-section_sand_"]{background:var(--section-sand)!important;border-color:#EAE4D9!important;}
[class*="st-key-section_blue_"]{background:var(--section-blue)!important;border-color:#DEE5EB!important;}
[class*="st-key-section_"] [data-testid="stMetric"],[class*="st-key-section_"] .research-card{background:#FFFFFF!important;}
[class*="st-key-section_"] .section-kicker{margin-top:0;}
:is(.st-key-eda_research,.st-key-inference_research){background:#F1F6F4!important;border:1px solid #DEE7E3!important;border-radius:14px!important;padding:clamp(14px,2vw,24px)!important;box-sizing:border-box;}
:is(.st-key-eda_research,.st-key-inference_research) [role="tabpanel"]{padding-top:15px;}
:is(.st-key-eda_research,.st-key-inference_research) .research-card{background:#FFFFFF!important;}
:is(.st-key-eda_research,.st-key-inference_research) .research-insight{background:#E2EFE9!important;}
[class*="st-key-section_"] [data-testid="stTable"]{background:#FFFFFF;border-radius:8px;overflow:hidden;}
[class*="st-key-section_"] [data-testid="stTable"] tbody tr:nth-child(even) td{background:#F7FAF9!important;}
[class*="st-key-section_"] [data-testid="stTable"] tbody tr:hover td{background:#E1EFE9!important;}
@media(prefers-reduced-motion:reduce){:is(.st-key-eda_research,.st-key-inference_research) [role="tab"], [data-testid="stSidebar"] [data-testid="stTooltipIcon"]{transition:none!important;}}

/* Match keyboard and mouse focus to the shared navigation palette. */
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button:focus{box-shadow:none!important;outline:none!important;}
[data-testid="stMain"] :is(.st-key-model_tabs,.st-key-eda_tabs,.st-key-inference_tabs) .stButton button:focus-visible{outline:2px solid #28766B!important;outline-offset:2px!important;}

/* Model Comparison: flat, high-contrast table. Teal header and a tinted
   Model column separate it clearly from the section behind it. Row hover is
   disabled — hovering keeps the row's own background. */
[class*="st-key-section_stone_comparison"] [data-testid="stTable"]{background:#FFFFFF;border:1px solid #B9D2C9;border-radius:10px;overflow:hidden;box-shadow:0 2px 12px rgba(37,55,60,.07);}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] table{background:#FFFFFF;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] thead th,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] th{background:#28766B!important;font-weight:700;letter-spacing:.02em;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] thead th,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] th,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] thead th *{color:#FFFFFF!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] td{color:#25373C!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody td{background:#FFFFFF!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:nth-child(odd) td,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:nth-child(even) td{background:#FFFFFF!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:hover td,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:nth-child(even):hover td{background:#FFFFFF!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr > :first-child{font-weight:600;color:#205C54!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr > td:first-child,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr > th:first-child{background:#EFF6F3!important;}
[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:hover > td:first-child,[class*="st-key-section_stone_comparison"] [data-testid="stTable"] tbody tr:hover > th:first-child{background:#EFF6F3!important;}

/* Quick-look estimated price badge in the property preview header. */
.preview-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:0 0 10px;flex-wrap:wrap;}
.preview-title{font-size:1.5rem;font-weight:500;color:var(--ivory);letter-spacing:-.025em;}
.preview-price{background:#E8F2EE;border:1px solid #28766B;border-radius:999px;padding:6px 16px;font-weight:600;font-size:.95rem;color:#205C54;white-space:nowrap;}
.preview-price small{color:var(--muted);font-weight:400;}

/* Theme-proofing: keep native widgets on the light palette even if a dark
   Streamlit theme is active (browser setting or stale config). */
[data-baseweb="base-input"] input,[data-baseweb="base-input"] textarea,[data-baseweb="input"] textarea{color:var(--ivory)!important;-webkit-text-fill-color:var(--ivory)!important;background:transparent!important;}
[data-baseweb="base-input"] input::placeholder,[data-baseweb="input"] textarea::placeholder{color:#8AA39E!important;-webkit-text-fill-color:#8AA39E!important;}
[data-testid="stSlider"] [data-baseweb="slider"]{background:#E4ECE8!important;}
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]{background:var(--caramel)!important;border-color:#28766B!important;}
[data-testid="stMetricDelta"]{font-weight:600;}
[data-testid="stMain"] a,[data-testid="stMarkdownContainer"] a{color:#28766B!important;}
[data-testid="stMain"] code,[data-testid="stMarkdownContainer"] code{background:#F1F5F3;color:#205C54;border-radius:4px;padding:1px 5px;}
.stApp{--background-color:#FFFFFF;--secondary-background-color:#F5F7F6;--text-color:#25373C;--primary-color:#28766B;--font:"Roboto",Arial,sans-serif;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------

if "vals" not in st.session_state:
    st.session_state.vals = {
        mid: {f["key"]: f["default"] for f in cfg["features"]}
        for mid, cfg in MODELS.items()
    }
for mid, cfg in MODELS.items():
    st.session_state.vals.setdefault(mid, {})
    for f in cfg["features"]:
        st.session_state.vals[mid].setdefault(f["key"], f["default"])
if "nav" not in st.session_state:
    st.session_state.nav = "home"

# One Models page; preserve the selected technique and each model's inputs.
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "linear"

# Migrate navigation state from older versions of the app.
if st.session_state.nav in MODELS:
    st.session_state.selected_model = st.session_state.nav
    st.session_state.nav = "models"

PAGE_LABELS = {
    "home": "🏠 Home",
    "task2": "📝 Data Preparation",
    "task3": "📝 EDA",
    "task5": "📊 Statistical Inference",
    "models": "🏘️ Models",
    "compare": "⚖️ Model Comparison",
}

NAV_GROUPS = [
    ("📝 Tasks", ["task2", "task3", "task5"]),
    ("🧰 Tools", ["compare"]),
]


def go(page_key):
    # Home cards are shortcuts into the single Models page.
    if page_key in MODELS:
        st.session_state.selected_model = page_key
        st.session_state.nav = "models"
    else:
        st.session_state.nav = page_key


def select_model(model_key):
    st.session_state.selected_model = model_key


def select_eda(index):
    st.session_state.selected_eda = index


def select_inference(index):
    st.session_state.selected_inference = index

# ----------------------------------------------------------------------------
# Model helpers
# ----------------------------------------------------------------------------

@st.cache_resource
def load_bundle(model_file, scaler_file):
    model = joblib.load(APP_DIR / model_file)
    scaler = joblib.load(APP_DIR / scaler_file) if scaler_file else None
    return model, scaler


def predict_frame(mid, frame):
    cfg = MODELS[mid]
    model, scaler = load_bundle(cfg["model_file"], cfg["scaler_file"])
    X = scaler.transform(frame) if scaler is not None else frame
    return model.predict(X)


def get_prediction(mid, values):
    cfg = MODELS[mid]
    frame = pd.DataFrame(
        [[values[f["key"]] for f in cfg["features"]]],
        columns=[f["column"] for f in cfg["features"]],
    )
    try:
        return float(predict_frame(mid, frame)[0])
    except FileNotFoundError as err:
        st.error(f"Could not find `{Path(str(err.filename)).name}`. "
                 "Place the model files in the same folder as app.py.")
    except Exception as err:  # noqa: BLE001
        st.error(f"The prediction failed: {err}")
    return None


def size_in_ping():
    size = st.session_state.get("size_val", 25.0)
    unit = st.session_state.get("size_unit", "Ping")
    if unit == "Square metres":
        return size * PING_PER_SQM
    if unit == "Square feet":
        return size * PING_PER_SQFT
    return size


def money(x):
    return f"{x:,.0f}"


def breakdown(pred):
    """Convert a model output (10,000 NTD per ping) into money figures."""
    rate = st.session_state.get("rate_myr", 0.14)
    per_ping_ntd = pred * 10_000
    total_ntd = per_ping_ntd * size_in_ping()
    return dict(
        per_ping_ntd=per_ping_ntd,
        per_ping_myr=per_ping_ntd * rate,
        total_ntd=total_ntd,
        total_myr=total_ntd * rate,
        rate=rate,
    )


# ----------------------------------------------------------------------------
# Input widgets (slider and number box stay in sync)
# ----------------------------------------------------------------------------

def widget_keys(mid, fkey, prefix):
    return f"{prefix}_{mid}_{fkey}_s", f"{prefix}_{mid}_{fkey}_n"


def feature_input(mid, f, prefix, compact=False):
    vals = st.session_state.vals[mid]
    sk, nk = widget_keys(mid, f["key"], prefix)
    if sk not in st.session_state:
        st.session_state[sk] = vals[f["key"]]
    if nk not in st.session_state:
        st.session_state[nk] = vals[f["key"]]

    def from_slider():
        v = st.session_state[sk]
        vals[f["key"]] = v
        st.session_state[nk] = v

    def from_number():
        v = st.session_state[nk]
        vals[f["key"]] = v
        st.session_state[sk] = v

    st.markdown(f"**{f['label']}** ({f['unit']})")
    coordinate_format = {"format": "%.5f"} if f["key"] in ("lat", "lon") else {}
    if compact:
        st.slider(f["label"], min_value=f["min"], max_value=f["max"], step=f["step"],
                  key=sk, on_change=from_slider, label_visibility="collapsed", help=f["help"], **coordinate_format)
        return
    c1, c2 = st.columns([3, 1])
    with c1:
        st.slider(f["label"], min_value=f["min"], max_value=f["max"], step=f["step"],
                  key=sk, on_change=from_slider, label_visibility="collapsed", help=f["help"], **coordinate_format)
    with c2:
        st.number_input(f["label"], min_value=f["min"], max_value=f["max"], step=f["step"],
                        key=nk, on_change=from_number, label_visibility="collapsed", **coordinate_format)
    st.caption(f"Dataset average {f['avg']:g} {f['unit']}, range {f['min']:g} to {f['max']:g}")


def apply_preset(mid, preset):
    st.session_state.vals[mid].update(preset)
    for f in MODELS[mid]["features"]:
        for prefix in ("m", "c"):
            for k in widget_keys(mid, f["key"], prefix):
                st.session_state.pop(k, None)


def sync_inputs(source_mid):
    """Copy one model's inputs to every other ready model (shared features only)."""
    src = st.session_state.vals[source_mid]
    for mid, cfg in MODELS.items():
        if mid == source_mid or cfg["status"] != "ready":
            continue
        vals = st.session_state.vals[mid]
        for key, value in src.items():
            if key in vals:
                vals[key] = value
        # forget the old widget values so the sliders restart from the copied numbers
        for f in cfg["features"]:
            for prefix in ("m", "c"):
                for wk in widget_keys(mid, f["key"], prefix):
                    st.session_state.pop(wk, None)
    st.toast("Inputs applied to all models", icon="🔁")


# --- HOUSE START
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mix(c1, c2, t):
    a, b = _hex_to_rgb(c1), _hex_to_rgb(c2)
    return "#%02x%02x%02x" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _shade(c, f):
    return "#%02x%02x%02x" % tuple(min(255, round(v * f)) for v in _hex_to_rgb(c))


def _lerp(a, b, f):
    return tuple(a[i] + (b[i] - a[i]) * f for i in range(3))


OX, OY = 190, 125  # where world (0, 0, 0) lands in the SVG
FONT = 'font-family="Roboto, Arial, sans-serif"'


def _p(x, y, z=0):
    """Isometric projection of a world point."""
    return OX + (x - y) * 0.866, OY + (x + y) * 0.5 - z


def _poly(pts, fill, stroke="none", op=1.0, sw=0.8):
    points = " ".join(f"{px:.1f},{py:.1f}" for px, py in (_p(*q) for q in pts))
    return (f'<polygon points="{points}" fill="{fill}" fill-opacity="{op}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>')


def _line(p1, p2, stroke, w=1.0, op=1.0, dash=None):
    a, b = _p(*p1), _p(*p2)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="{stroke}" stroke-width="{w}" stroke-opacity="{op}" stroke-linecap="round"{d}/>')


def _box(x, y, z, w, d, h, wall, top=None, edge="#06101F"):
    top = top or _shade(wall, 1.08)
    right = [(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)]
    left = [(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)]
    top_face = [(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)]
    return (_poly(left, _shade(wall, 0.92), edge) + _poly(right, _shade(wall, 0.74), edge)
            + _poly(top_face, top, edge))


def _face_x(xc, y0, y1, z0, z1):  # rectangle on a face that faces +x (right side)
    return [(xc, y0, z0), (xc, y1, z0), (xc, y1, z1), (xc, y0, z1)]


def _face_y(yc, x0, x1, z0, z1):  # rectangle on a face that faces +y (left side)
    return [(x0, yc, z0), (x1, yc, z0), (x1, yc, z1), (x0, yc, z1)]


def _shadow(x, y, w, d, dx=9, dy=7):
    pts = [(x + dx, y + dy, 0), (x + w + dx, y + dy, 0), (x + w + dx, y + d + dy, 0), (x + dx, y + d + dy, 0)]
    return _poly(pts, "#000000", op=0.3)


def _win_x(xc, y0, y1, z0, z1, glass, trim):
    ym, zm = (y0 + y1) / 2, (z0 + z1) / 2
    return (_poly(_face_x(xc, y0 - 1.6, y1 + 1.6, z0 - 1.6, z1 + 1.6), trim)
            + _poly(_face_x(xc, y0, y1, z0, z1), glass)
            + _line((xc, ym, z0), (xc, ym, z1), trim, 1.1) + _line((xc, y0, zm), (xc, y1, zm), trim, 1.1))


def _win_y(yc, x0, x1, z0, z1, glass, trim):
    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
    return (_poly(_face_y(yc, x0 - 1.6, x1 + 1.6, z0 - 1.6, z1 + 1.6), trim)
            + _poly(_face_y(yc, x0, x1, z0, z1), glass)
            + _line((xm, yc, z0), (xm, yc, z1), trim, 1.1) + _line((x0, yc, zm), (x1, yc, zm), trim, 1.1))


def _tree(x, y, t_age):
    """Trees grow fuller as the house gets older."""
    r = 7 + 8 * t_age
    h = 20 + 18 * t_age
    bx, by = _p(x, y, 0)
    tx, ty = _p(x, y, h * 0.55)
    cx, cy = _p(x, y, h * 0.62 + r * 0.6)
    return (
        f'<ellipse cx="{bx + 4:.1f}" cy="{by + 2:.1f}" rx="{r * 0.95:.1f}" ry="{r * 0.4:.1f}" fill="#000" fill-opacity="0.3"/>'
        f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#5A4630" stroke-width="3.2" stroke-linecap="round"/>'
        f'<circle cx="{cx + r * 0.22:.1f}" cy="{cy + r * 0.25:.1f}" r="{r:.1f}" fill="#1B5A4E"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r * 0.92:.1f}" fill="#2F7F6F"/>'
        f'<circle cx="{cx - r * 0.28:.1f}" cy="{cy - r * 0.3:.1f}" r="{r * 0.5:.1f}" fill="#4A9B88" fill-opacity="0.7"/>'
    )


def _house(wall, roof, glass, trim, t_age):
    """Contemporary two-storey architectural model, with age-dependent finish."""
    edge = "#24241f"
    s = _shadow(-4, -4, 82, 66, 10, 8)
    s += _box(-4, -4, 0, 82, 66, 3, "#8c8170", top="#ada18b", edge=edge)
    s += _box(0, 0, 3, 72, 56, 31, wall, edge=edge)
    for lo, hi in ((5, 24), (29, 48), (53, 67)):
        s += _win_y(56, lo, hi, 8, 29, glass, trim)
    for lo, hi in ((5, 24), (31, 51)):
        s += _win_x(72, lo, hi, 8, 29, glass, trim)
    # Floating horizontal slab and recessed second storey.
    s += _box(-4, -3, 34, 80, 64, 5, roof, edge=edge)
    s += _box(5, 3, 39, 61, 43, 27, wall, edge=edge)
    for lo, hi in ((10, 32), (36, 61)):
        s += _win_y(46, lo, hi, 43, 62, glass, trim)
    for lo, hi in ((8, 23), (28, 41)):
        s += _win_x(66, lo, hi, 43, 62, glass, trim)
    s += _box(1, -1, 66, 69, 51, 5, roof, edge=edge)
    # Gold roof fascia and terrace balustrade.
    s += _line((1,50,66),(70,50,66),"#d1b584",1.5)
    s += _poly([(3,60,39),(73,60,39),(73,60,47),(3,60,47)], "#81908a", "#c3bcaa", op=.32)
    for xx in (3,26,49,73):
        s += _line((xx,60,39),(xx,60,47),"#a39a89",.8)
    s += _line((3,60,47),(73,60,47),"#d1b584",1.2)
    s += _box(29,56,0,16,7,3,"#b7ab95",edge=edge)
    if t_age > .45:
        for xx, depth in ((26,7),(50,10),(69,14)):
            s += _line((xx,56,32),(xx,56,32-depth),_shade(wall,.5),1.1,(t_age-.45)*1.6)
    return s


def _station(stx):
    s = _shadow(stx - 6, 10, 42, 40, 8, 6)
    s += _box(stx - 6, 10, 0, 42, 40, 3, "#77746A")
    s += _box(stx, 15, 3, 30, 30, 26, "#777B72")
    for y0, y1 in ((19, 26), (33, 40)):
        s += _poly(_face_x(stx + 30, y0, y1, 12, 22), "#F6DE9C", "#34362F", sw=0.5)
    s += _poly(_face_y(45, stx + 11, stx + 19, 3, 12), "#F6DE9C", "#34362F", sw=0.5)
    s += _poly(_face_y(45, stx + 3, stx + 27, 14, 24), "#292923", "#C9A96E", sw=0.8)
    tx, ty = _p(stx + 7.5, 45, 16.5)
    s += (f'<text transform="matrix(0.866 0.5 0 1 {tx:.1f} {ty:.1f})" font-size="8.5" font-weight="700" '
          f'fill="#F3EFE6" {FONT}>MRT</text>')
    s += _box(stx - 4, 11, 29, 38, 38, 4, "#C9A96E", top=_shade("#C9A96E", 1.12))
    return s


def _shop(x, y, awning):
    s = _shadow(x, y, 22, 20, 6, 5)
    s += _box(x, y, 0, 22, 20, 16, "#D9D0BD", top=awning)
    s += _poly(_face_y(y + 20, x, x + 22, 11, 16), _shade(awning, 0.85), "#06101F", sw=0.5)
    s += _poly(_face_y(y + 20, x + 3, x + 10, 0, 10), "#5C625A", "#34362F", sw=0.5)
    s += _poly(_face_y(y + 20, x + 12, x + 19, 3, 9), "#F6DE9C", "#34362F", sw=0.5)
    return s


def house_svg(age, distance, stores):
    """Isometric scene. Age tints the house and grows the trees, distance moves
    the MRT station, and the store count adds shops along the road."""
    t_age = max(0.0, min(age / 45.0, 1.0))
    t_dist = max(0.0, min(distance / 6500.0, 1.0))
    wall = _mix("#EFE9DD", "#81796C", t_age)
    roof = _mix("#AFA18A", "#504940", t_age)
    glass = _mix("#A8C7C5", "#7C786A", t_age * 0.85)
    trim = _shade(wall, 1.1)
    stx = 86 + t_dist * 72

    items = [(40, _house(wall, roof, glass, trim, t_age)), (stx + 45, _station(stx))]
    for tx, ty, key in ((-12, 14, 2), (-12, 44, 30), (82, -8, 78), (84, 58, 150)):
        items.append((key, _tree(tx, ty, t_age)))
    for hx in (-12, 0, 12, 46, 58, 70):
        items.append((hx + 5.5 + 66.5, _box(hx, 64, 0, 11, 5, 6, "#245E50", top="#2F7F6F")))
    spots = [(x, y) for y in (96, 128) for x in (-10, 22, 54, 86, 118)]
    for i, (x, y) in enumerate(spots[:int(stores)]):
        items.append((x + 11 + y + 10, _shop(x, y, ["#AFA18A", "#6F86AB"][i % 2])))
    scene = "".join(svg for _, svg in sorted(items, key=lambda it: it[0]))

    defs = (
        '<defs>'
        '<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F9FAF7"/>'
        '<stop offset="1" stop-color="#E8F0E9"/></linearGradient>'
        '<radialGradient id="moon"><stop offset="0" stop-color="#F6E7BE" stop-opacity="0.9"/>'
        '<stop offset="0.4" stop-color="#F6E7BE" stop-opacity="0.3"/>'
        '<stop offset="1" stop-color="#F6E7BE" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="glow"><stop offset="0" stop-color="#A8C7C5" stop-opacity="0.75"/>'
        '<stop offset="1" stop-color="#A8C7C5" stop-opacity="0"/></radialGradient>'
        '</defs>'
    )
    stars = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#25373C" fill-opacity="0.55"/>'
                    for x, y, r in ((125, 24, 1), (160, 50, 0.8), (262, 22, 1.1), (255, 58, 0.8),
                                    (142, 36, 0.7), (188, 16, 0.9), (100, 64, 0.7)))
    moon = '<circle cx="215" cy="40" r="26" fill="url(#moon)"/><circle cx="215" cy="40" r="8" fill="#F6E7BE"/>'

    ground = _poly([(-24, 150, 0), (196, 150, 0), (196, 150, -9), (-24, 150, -9)], "#999C8A")
    ground += _poly([(196, -24, 0), (196, 150, 0), (196, 150, -9), (196, -24, -9)], "#818676")
    ground += _poly([(-24, -24), (196, -24), (196, 150), (-24, 150)], "#B5C4AE", "#9BA68D", sw=1)
    ground += _poly([(-14, -14), (84, -14), (84, 70), (-14, 70)], "#B5C092")
    ground += _poly([(30, 61), (42, 61), (42, 70), (30, 70)], "#C8CED9", op=0.55)
    ground += _poly([(-24, 68), (196, 68), (196, 70), (-24, 70)], "#C4C2B8")
    ground += _poly([(-24, 70), (196, 70), (196, 88), (-24, 88)], "#9C9D95")
    ground += _poly([(-24, 88), (196, 88), (196, 90), (-24, 90)], "#C4C2B8")
    ground += _line((-24, 79), (196, 79), SLATE, 1, 0.5, "5 5")
    ground += _line((75, 30, 0), (stx - 7, 30, 0), GOLD, 1.8, 1, "4 3")
    for dx, dy in ((75, 30), (stx - 7, 30)):
        px, py = _p(dx, dy, 0)
        ground += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.4" fill="{GOLD}"/>'

    if age < 5:
        tag = "Brand new"
    elif age < 15:
        tag = "Recent build"
    elif age < 30:
        tag = "Established"
    else:
        tag = "Older home"
    n = int(stores)
    labels = (
        f'<text x="16" y="30" font-size="16" font-weight="500" fill="#25373C" {FONT}>{tag}</text>'
        f'<text x="16" y="48" font-size="11" fill="#596B69" {FONT}>{age:g} years old</text>'
        f'<text x="404" y="30" font-size="16" font-weight="500" fill="#25373C" text-anchor="end" {FONT}>'
        f'{distance:,.0f} m to MRT</text>'
        f'<text x="404" y="48" font-size="11" fill="#596B69" text-anchor="end" {FONT}>'
        f'{n} store{"s" if n != 1 else ""} nearby</text>'
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -8 440 350" width="840" height="640">'
        f'{defs}<rect x="-10" y="-8" width="440" height="350" fill="url(#sky)"/>{ground}{scene}{labels}</svg>'
    )


def house_html(values):
    import base64
    svg = house_svg(values["age"], values["distance"], values["stores"])
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    alt_text = (f"Isometric house, {values['age']:g} years old, {values['distance']:g} metres from the MRT, "
                f"{int(values['stores'])} convenience stores nearby")
    return (f'<div class="house-wrap"><img alt="{alt_text}" '
            f'src="data:image/svg+xml;base64,{b64}" style="width:100%;height:auto;display:block"/></div>')
# --- HOUSE END


# ----------------------------------------------------------------------------
# Result displays
# ----------------------------------------------------------------------------

def scale_html(pred):
    top = 120.0
    fill = max(0.0, min(pred / top, 1.0)) * 100
    avg = DATASET_AVG_PRICE / top * 100
    diff = (pred / DATASET_AVG_PRICE - 1) * 100
    word = "above" if diff >= 0 else "below"
    return (
        f'<div class="scale"><div class="fill" style="width:{fill:.1f}%"></div>'
        f'<div class="avg" style="left:{avg:.1f}%"></div></div>'
        f'<div class="scale-note">{abs(diff):.0f}% {word} the dataset average of {DATASET_AVG_PRICE:.1f} (dark marker)</div>'
    )


def stat_grid(items):
    cells = "".join(
        f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value}</div></div>'
        for label, value in items
    )
    return f'<div class="stat-grid">{cells}</div>'


def show_result(mid, values, pred):
    b = breakdown(pred)
    size = size_in_ping()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            '<div class="price-card">'
            '<div class="label">Estimated price per ping</div>'
            f'<div class="big">{pred:.2f}</div>'
            '<div class="unit">in units of 10,000 NTD per ping</div>'
            f'{scale_html(pred)}'
            '</div>',
            unsafe_allow_html=True,
        )
        if pred <= 0:
            st.warning("The model returned a price at or below zero for these inputs. "
                       "They may be outside the range it was trained on.")
    with c2:
        st.markdown(
            stat_grid([
                ("Per ping (NTD)", f"NT${money(b['per_ping_ntd'])}"),
                ("Per ping (MYR)", f"RM{money(b['per_ping_myr'])}"),
                (f"Total for {size:.1f} ping (NTD)", f"NT${money(b['total_ntd'])}"),
                (f"Total for {size:.1f} ping (MYR)", f"RM{money(b['total_myr'])}"),
            ]),
            unsafe_allow_html=True,
        )
        st.caption(f"Converted at 1 NTD = {b['rate']:.4f} MYR. Change the rate and property size in the sidebar.")


def style_chart(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor="#25373C", titleColor="#596B69", gridColor="#F7FAF6",
                        domainColor="#DCE5E1", tickColor="#DCE5E1", labelFont="Roboto", titleFont="Roboto")
        .configure_legend(labelColor="#25373C", titleColor="#596B69", labelFont="Roboto", titleFont="Roboto")
    )


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------


def hero_photo():
    # The Home page photo is read from images/hero.png (a tiny blank image is used if the file is missing).
    import base64
    path = APP_DIR / "images" / "hero.png"
    if not path.exists():
        return "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw=="
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def hero_art():
    import base64
    # Original architectural illustration. No remote images or additional assets.
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 480" width="1200" height="480">
    <defs><linearGradient id="sky" x2="0" y2="1"><stop stop-color="#29342f"/><stop offset="1" stop-color="#a99a7b"/></linearGradient>
    <linearGradient id="glass" x2=".8" y2="1"><stop stop-color="#f4d6a0"/><stop offset="1" stop-color="#987850"/></linearGradient>
    <linearGradient id="water" x2="0" y2="1"><stop stop-color="#647c75"/><stop offset="1" stop-color="#273d39"/></linearGradient></defs>
    <rect width="1200" height="480" fill="url(#sky)"/>
    <circle cx="1040" cy="92" r="38" fill="#e8d5a8" opacity=".75"/>
    <path d="M0 305 Q170 195 350 280 T690 265 T1200 245 V480H0Z" fill="#3c473d"/>
    <path d="M0 350 Q210 250 440 326 T900 315 T1200 300 V480H0Z" fill="#29352d"/>
    <path d="M345 370L925 314L1200 390V480H345Z" fill="#a69c86"/>
    <!-- ground-floor mass -->
    <path d="M630 220L1008 187L1140 245L1140 359L1008 322L630 365Z" fill="#c3b59b" stroke="#39362e" stroke-width="2"/>
    <path d="M1008 187L1140 245L1140 359L1008 322Z" fill="#766c5c"/>
    <path d="M661 241L980 211L980 320L661 356Z" fill="url(#glass)" stroke="#39362e" stroke-width="5"/>
    <path d="M730 234L730 348M810 227V339M890 219V330M661 284L980 252" stroke="#493d30" stroke-width="5"/>
    <path d="M1025 218L1119 257V342L1025 316Z" fill="url(#glass)" stroke="#39362e" stroke-width="5"/>
    <path d="M1071 237V327" stroke="#493d30" stroke-width="5"/>
    <!-- projecting slab -->
    <path d="M595 214L1009 165L1166 232L1166 248L1009 183L595 232Z" fill="#252722"/>
    <path d="M595 214L1009 165L1166 232L753 281Z" fill="#b3a68b"/>
    <!-- upper storey -->
    <path d="M708 118L991 87L1099 137L1099 226L991 178L708 208Z" fill="#ddd0b5" stroke="#39362e" stroke-width="2"/>
    <path d="M991 87L1099 137L1099 226L991 178Z" fill="#92816b"/>
    <path d="M726 134L977 106L977 175L726 200Z" fill="url(#glass)" stroke="#4b4033" stroke-width="5"/>
    <path d="M790 127V193M852 120V186M916 113V180" stroke="#4b4033" stroke-width="4"/>
    <path d="M1004 108L1087 146V210L1004 174Z" fill="url(#glass)" stroke="#4b4033" stroke-width="4"/>
    <path d="M679 112L992 72L1125 130L1125 146L992 89L679 130Z" fill="#272925"/>
    <path d="M679 112L992 72L1125 130L812 169Z" fill="#6b6656"/>
    <path d="M682 130L992 89" stroke="#d9bd87" stroke-width="3"/>
    <path d="M700 213L990 181L990 201L700 235Z" fill="#c8d0bd" opacity=".35" stroke="#d4cbb7" stroke-width="2"/>
    <path d="M700 213V235M775 205V226M850 196V218M925 188V210M990 181V201" stroke="#dbcfb8" stroke-width="2"/>
    <!-- foreground pool and architectural landscaping -->
    <path d="M545 389L903 350L1120 405L756 461Z" fill="#d3c4a6"/>
    <path d="M563 390L901 359L1095 405L755 449Z" fill="url(#water)"/>
    <path d="M608 398L957 365M651 411L1002 378M698 424L1048 391M755 440L1080 405" stroke="#b9d0c0" opacity=".36" stroke-width="2"/>
    <g fill="#27352b"><ellipse cx="1166" cy="290" rx="44" ry="73"/><ellipse cx="571" cy="279" rx="37" ry="67"/><ellipse cx="519" cy="313" rx="38" ry="49"/></g>
    <path d="M1166 283V369M571 277V368M519 311V374" stroke="#544e3e" stroke-width="8"/>
    </svg>"""
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def page_heading(kicker, title, caption):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(caption)


def home_page():
    st.markdown(
        f'<section class="hero-premium"><img src="{hero_photo()}" alt="Contemporary luxury house exterior">'
        '<div class="hero-copy"><div class="eyebrow">Meridian / Property analytics</div>'
        '<h1>Clarity behind<br>every valuation.</h1>'
        '<p>Explore the relationships that shape residential property prices in Xindian, Taiwan. '
        'Compare predictive models, examine the evidence and estimate historical unit prices through a clean, research-led interface.</p>'
        '<div class="hero-foot">UCI REAL ESTATE VALUATION · ACADEMIC PROTOTYPE</div></div></section>',
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1,1,2])
    c1.button("Explore prediction models", key="home_models", on_click=go, args=("models",), type="primary", width="stretch")
    c2.button("Compare performance", key="home_compare", on_click=go, args=("compare",), width="stretch")
    st.divider()
    with st.container(key="section_stone_overview"):
        st.markdown('<div class="section-kicker">01 / The dataset</div>', unsafe_allow_html=True)
        st.header("The analytical overview")
        for col, (label,value) in zip(st.columns(4), [("Transactions","414"),("Predictors","6"),("Prediction models",str(len(MODELS))),("Mean unit price","37.98")]):
            col.metric(label,value)
        st.caption("Mean unit price is expressed in NT$10,000 per ping. Historical observations, not today's market prices.")

    with st.container(key="section_mint_models"):
        st.markdown('<div class="section-kicker">02 / Predictive analytics</div>', unsafe_allow_html=True)
        st.header("Explore the models")
        for i, (col, (mid,cfg)) in enumerate(zip(st.columns(4,gap="medium"), MODELS.items()),1):
            with col:
                with st.container(border=True):
                    metric_line = " · ".join(f"{k} {format_metric(cfg,k)}" for k in ("MAE","RMSE","R²"))
                    st.markdown(f'<div class="model-tile"><div class="ordinal">MODEL {i:02d}</div><h4>{cfg["name"]}</h4><div class="metric-line">{metric_line}</div></div>', unsafe_allow_html=True)
                    st.button("Open model", key=f"open_{mid}", on_click=go, args=(mid,), width="stretch")
        st.caption("Reported test-set evaluation metrics (80/20 split, random_state=42).")

    with st.container(key="section_sand_workflow"):
        st.markdown('<div class="section-kicker">03 / Evidence and workflow</div>', unsafe_allow_html=True)
        st.header("From data to insights")
        modules = [("task2","Data Preparation","Review data quality, selection and preprocessing."),("task3","EDA","Explore distributions and relationships."),("task5","Statistical Inference","Review hypothesis testing and statistical uncertainty.")]
        for col,(key,title,desc) in zip(st.columns(3,gap="medium"),modules):
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="module-tile"><h4>{title}</h4><p>{desc}</p></div>',unsafe_allow_html=True)
                    st.button("Explore",key=f"home_{key}",on_click=go,args=(key,),width="stretch")

    st.divider()
    st.caption("MERIDIAN · Educational decision-support prototype. Not a professional property valuation.")


def soon_page(cfg):
    st.markdown(
        f'<div class="card"><h4>🚧 {cfg["name"]} is coming soon</h4>'
        '<p>This page is reserved. When the model is ready, open the <code>MODELS</code> block at the top of '
        '<code>app.py</code> and fill in this model\'s <code>model_file</code>, <code>scaler_file</code> '
        '(or <code>None</code>), <code>features</code>, <code>presets</code>, and <code>metrics</code>, '
        'then set <code>status</code> to <code>"ready"</code>. Its page and its place in the comparison '
        'will appear automatically.</p></div>',
        unsafe_allow_html=True,
    )


def format_metric(cfg, key):
    value = cfg["metrics"].get(key)
    if value is None:
        return "N/A"
    if key == "R²":
        return f"{value:.4f}"
    return str(value)


def models_page():
    page_heading("Predictive analytics / 01–04", "Models", "Select a technique. Each model retains its own property inputs.")
    selected = st.session_state.get("selected_model", "linear")
    # Tab-style navigation with callbacks ensures Home shortcuts and input state work.
    with st.container(key="model_tabs"):
        for col, (mid,cfg) in zip(st.columns(4,gap="small"), MODELS.items()):
            col.button(cfg["name"], key=f"tab_{mid}", on_click=select_model, args=(mid,),
                       type="primary" if selected == mid else "secondary", width="stretch")
    model_page(selected)


def build_property_map(values, pred, model_name):
    """Render a map of the selected coordinates; no model fitting or geocoding."""
    import folium
    from html import escape
    import math

    lat, lon = float(values["lat"]), float(values["lon"])
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid property coordinates")
    price = (f"NT${pred * 10_000:,.0f} / ping" if pred is not None and math.isfinite(pred)
             else "Prediction unavailable")
    m = folium.Map(location=[lat, lon], zoom_start=15, tiles=None,
                   control_scale=True, scroll_wheel_zoom=False, zoom_control=True,
                   width="100%", height="100%")
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors',
        name="Street map", max_zoom=19,
    ).add_to(m)
    # A visible valuation label uses the same model output as the result panel.
    pin = folium.DivIcon(
        icon_size=(32, 40), icon_anchor=(16, 38), popup_anchor=(0, -36),
        class_name="meridian-map-pin",
        html='<div style="width:32px;height:40px;filter:drop-shadow(0 3px 3px #25373c40)">'
             '<svg viewBox="0 0 32 40" width="32" height="40" xmlns="http://www.w3.org/2000/svg">'
             '<path d="M16 1C7.7 1 1 7.6 1 16c0 10 15 23 15 23s15-13 15-23C31 7.6 24.3 1 16 1Z" fill="#28766B" stroke="white" stroke-width="2"/>'
             '<circle cx="16" cy="15" r="5" fill="white"/></svg></div>',
    )
    popup = (f'<b>{escape(model_name)}</b><br>{escape(price)}<br>'
             f'Latitude: {lat:.5f}° N<br>Longitude: {lon:.5f}° E<br>'
             '<small>Historical model estimate, not a current listing.</small>')
    folium.Marker([lat, lon], icon=pin, popup=folium.Popup(popup, max_width=260),
                  tooltip=folium.Tooltip(price, permanent=True, direction="top", offset=(0, -35),
                                         class_name="meridian-price-tooltip")).add_to(m)
    m.get_root().header.add_child(folium.Element("""<style>
      .meridian-price-tooltip {background:#fff;border:1px solid #CAD9D4;border-radius:7px;
        color:#205C54;font:600 13px Roboto,Arial,sans-serif;padding:7px 10px;
        box-shadow:0 3px 12px #25373c20;white-space:nowrap;}
      .leaflet-container {font-family:Roboto,Arial,sans-serif;}
      .leaflet-control-attribution {font-size:10px;}
      html,body {margin:0;padding:0;}
    </style>"""))
    return m.get_root().render()


def show_property_location(values, pred, model_name):
    """Keep the visual map synchronized with the existing slider values."""
    lat, lon = float(values["lat"]), float(values["lon"])
    st.markdown("#### Property location")
    st.caption(f"Latitude {lat:.5f}° N · Longitude {lon:.5f}° E")
    google_url = f"https://www.google.com/maps/search/?api=1&query={lat:.5f}%2C{lon:.5f}"
    try:
        from streamlit.components.v1 import html as render_html
        render_html(build_property_map(values, pred, model_name), height=300, scrolling=False)
    except ImportError:
        st.info("Install the map library once: `py -m pip install folium`. Predictions still work without it.")
    except Exception:
        st.warning("The embedded map could not be loaded. Use the Google Maps link below to view the coordinates.")
    st.markdown(f"[Open in Google Maps ↗]({google_url})")
    st.caption("Adjust latitude or longitude to move the marker and recalculate the estimated price. "
               "Pan or zoom to explore the map; this does not change the inputs. "
               "Map imagery requires internet access. MRT distance and store count remain manually entered.")


def _transaction_date_label(decimal_year):
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    year = int(decimal_year)
    frac = max(0.0, min(float(decimal_year) - year, 0.9999))
    month = max(1, min(12, int(round(frac * 12)) + 1))
    return f"{months[month - 1]} {year}"


def build_house_3d(values):
    """A controlled 3D miniature that responds to transaction date, house age,
    MRT distance and store count."""
    import math
    import plotly.graph_objects as go

    date = max(2012.6, min(float(values['date']), 2013.6))
    age = max(0., min(float(values['age']), 45.))
    distance = max(0., min(float(values['distance']), 6500.))
    stores = max(0, min(int(values['stores']), 10))

    t_age = age / 45.
    t_date = (date - 2012.6) / (2013.6 - 2012.6)

    # Date changes the scene lighting and landscape mood.
    scene_bg = _mix('#EEF5F4', '#FFF2E2', t_date)
    garden = _mix('#A9C09B', '#9DB78A', t_date)
    road = _mix('#96A4A0', '#A29B92', t_date)
    guide = _mix('#28766B', '#C45748', t_date)

    # Age changes both finish and architecture.
    wall = _mix('#F0EBDF', '#978B77', t_age)
    roof = _mix('#C8BCA4', '#70695E', t_age)
    glass = _mix('#8DB9BF', '#848D85', t_age)
    trim = _mix('#4D605D', '#6B5E54', t_age)
    tree_leaf = _mix('#5C8A6A', '#6E8760', min(1.0, 0.45 + t_date * 0.45))

    if age < 10:
        style_name = 'Brand-new villa'
    elif age < 25:
        style_name = 'Established modern home'
    elif age < 35:
        style_name = 'Mature family home'
    else:
        style_name = 'Classic older home'

    groups = {}

    def mesh(name, colour, vertices, faces):
        vs, fs = groups.setdefault((name, colour), ([], []))
        offset = len(vs)
        vs.extend(vertices)
        fs.extend(tuple(offset + q for q in face) for face in faces)

    def box(name, x, y, z, w, d, h, colour):
        v = [(x,y,z),(x+w,y,z),(x+w,y+d,z),(x,y+d,z),
             (x,y,z+h),(x+w,y,z+h),(x+w,y+d,z+h),(x,y+d,z+h)]
        f = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
             (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        mesh(name, colour, v, f)

    def gable_roof(name, x, y, z, w, d, h, colour):
        v = [(x,y,z),(x+w,y,z),(x+w,y+d,z),(x,y+d,z),(x+w/2,y,z+h),(x+w/2,y+d,z+h)]
        f = [
            (0,2,1),(0,3,2),          # base
            (0,3,5),(0,5,4),          # left slope
            (1,4,5),(1,5,2),          # right slope
            (0,1,4),                  # front triangle
            (3,5,2)                   # back triangle
        ]
        mesh(name, colour, v, f)

    def ellipsoid(name, x, y, z, rx, ry, rz, colour):
        segments, bands = 12, 6
        v = [(x,y,z+rz)]
        for i in range(1,bands):
            phi = math.pi*i/bands
            for j in range(segments):
                theta = 2*math.pi*j/segments
                v.append((x+rx*math.sin(phi)*math.cos(theta),
                          y+ry*math.sin(phi)*math.sin(theta), z+rz*math.cos(phi)))
        v.append((x,y,z-rz)); bottom = len(v)-1
        f = [(0,1+j,1+(j+1)%segments) for j in range(segments)]
        for i in range(bands-2):
            for j in range(segments):
                a=1+i*segments+j; b=1+i*segments+(j+1)%segments
                c=a+segments; d=b+segments
                f.extend([(a,c,d),(a,d,b)])
        f.extend([(bottom,1+(bands-2)*segments+(j+1)%segments,
                   1+(bands-2)*segments+j) for j in range(segments)])
        mesh(name,colour,v,f)

    def windows(name,x,y,z,w,d,h,front_cols=3,side_cols=2,window_scale=1.0):
        front_pad = max(4.0, 5.0 / window_scale)
        side_pad = max(3.5, 5.0 / window_scale)
        for side in (y-.36,y+d+.04):
            for j in range(front_cols):
                xx=x+front_pad+j*(w-front_pad*2)/max(1,front_cols)
                ww=(w-front_pad*2)/max(1,front_cols)-3.2
                box(name,xx,side,z+5,ww*window_scale,.32,h-10,trim)
                box(name,xx+.8,side-.06 if side<y else side+.32,z+6,
                    max(1,ww*window_scale-1.6),.06,h-12,glass)
                box(name,xx+ww*window_scale*.49,side-.13 if side<y else side+.38,z+6,
                    .65,.07,h-12,trim)
        for side in (x-.36,x+w+.04):
            for j in range(side_cols):
                yy=y+side_pad+j*(d-side_pad*2)/max(1,side_cols)
                dd=(d-side_pad*2)/max(1,side_cols)-3.0
                box(name,side,yy,z+5,.32,dd*window_scale,h-10,trim)
                box(name,side-.06 if side<x else side+.32,yy+.8,z+6,
                    .06,max(1,dd*window_scale-1.6),h-12,glass)

    # Landscape and streets.
    box('Landscape',-24,-24,-7,220,174,7,garden)
    box('Garden',-14,-14,.05,98,82,.55,_shade(garden, 0.97))
    box('Road',-24,70,.06,220,18,.35,road)
    for yy in (68,88):
        box('Pavement',-24,yy,.1,220,2,.6,'#D9DDD7')
    for xx in range(-21,194,12):
        box('Road markings',xx,78.7,.43,6,.6,.07,'#F6F4E8')
    box('Entrance path',29,55,.62,16,15,.4,'#D8D0BC')
    box('Villa foundation',-4,-4,.65,82,66,3,'#B6B0A0')

    # Architecture changes with age.
    if age < 10:
        box('House',0,0,3.65,74,58,30,wall)
        windows('Ground floor glazing',0,0,3.65,74,58,30,front_cols=4,side_cols=2,window_scale=1.12)
        box('Terrace slab',-5,-4,33.65,84,66,4.2,roof)
        box('House',4,2,37.85,66,45,28,wall)
        windows('Upper floor glazing',4,2,37.85,66,45,28,front_cols=4,side_cols=2,window_scale=1.08)
        box('Roof',0,-2,65.85,74,53,4.2,roof)
        box('Roof trim',0,-2,70.05,74,53,.8,'#E0DBCD')
        box('Pool',-17,-18,.1,28,10,.16,'#8EC7CF')
        box('Pool border',-17,-18,.2,28,10,.03,'#EEF7F6')
        box('Glass wing',-7,16,4.1,8,18,18,_shade(glass, 1.02))
    elif age < 25:
        box('House',0,0,3.65,72,56,31,wall)
        windows('Ground floor glazing',0,0,3.65,72,56,31,front_cols=3,side_cols=2,window_scale=1.0)
        box('Terrace slab',-4,-3,34.65,80,64,4.5,roof)
        box('House',5,3,39.15,61,43,27,wall)
        windows('Upper floor glazing',5,3,39.15,61,43,27,front_cols=3,side_cols=2,window_scale=1.0)
        box('Roof',1,-1,66.15,69,51,4.5,roof)
        box('Roof trim',1,-1,70.65,69,51,.8,'#DAD4C3')
    elif age < 35:
        box('House',0,0,3.65,70,54,29,wall)
        windows('Ground floor glazing',0,0,3.65,70,54,29,front_cols=3,side_cols=2,window_scale=0.92)
        box('Terrace slab',-4,-3,32.65,78,62,4.5,roof)
        box('House',7,4,37.15,54,38,24,wall)
        windows('Upper floor glazing',7,4,37.15,54,38,24,front_cols=2,side_cols=1,window_scale=0.88)
        box('Roof',2,0,61.15,66,48,5,roof)
        box('Roof trim',2,0,66.15,66,48,.8,'#DAD4C3')
        box('Car porch',-16,6,3.75,16,22,13,_shade(wall, 1.02))
        box('Car porch roof',-17,5,16.75,18,24,1.7,roof)
        box('Porch columns',-14,9,3.75,1.6,1.6,13,'#DED7C7')
        box('Porch columns',-4,9,3.75,1.6,1.6,13,'#DED7C7')
    else:
        box('House',0,0,3.65,68,52,27,wall)
        windows('Ground floor glazing',0,0,3.65,68,52,27,front_cols=2,side_cols=1,window_scale=0.82)
        box('House',8,4,33.15,48,35,20,wall)
        windows('Upper floor glazing',8,4,33.15,48,35,20,front_cols=2,side_cols=1,window_scale=0.8)
        gable_roof('Gable roof',-2,-2,52.6,74,58,16,roof)
        gable_roof('Upper gable roof',6,2,53.2,52,41,12,_shade(roof, 0.98))
        box('Front porch',-6,10,3.7,12,16,11,_shade(wall, 1.05))
        box('Porch roof',-8,8,14.7,16,20,2.1,_shade(roof,1.05))
        box('Chimney',49,10,62.2,4,4,10,_shade(roof,0.86))

    # Shared landscape details.
    for hx in (-12,0,12,46,58,70):
        box('Hedges',hx,64,.7,10,4.8,4,_mix('#527D5F', '#5C755C', t_age))
    for tx,ty in ((-12,14),(-12,44),(82,-8),(84,58)):
        r = 6.5 + 3.8 * min(1.0, 0.3 + t_age)
        h = 11 + 10 * min(1.0, 0.25 + t_age)
        box('Tree trunks',tx-.8,ty-.8,.65,1.6,1.6,h,'#806F58')
        ellipsoid('Tree canopies',tx,ty,h+r*.55,r,r,r*1.1,tree_leaf)

    # Balcony / terrace details for younger homes only.
    if age < 35:
        for xx in (3,20,37,54,73):
            box('Balcony railing',xx,59,39.15 if age < 25 else 37.15,.7,.7,7,'#697C77')
        box('Balcony railing',3,59,45.8 if age < 25 else 43.8,70.7,.7,.7,'#697C77')

    # MRT spacing and shops.
    sx = 86 + distance/6500.*72
    box('MRT foundation',sx-5,10,.65,40,40,2,'#A4A8A0')
    box('MRT station',sx,15,2.65,30,30,25,'#A8B2AD')
    box('MRT roof',sx-4,11,27.65,38,38,3.5,_mix('#698B83', '#8C6A62', t_date*0.6))
    for yy in (19,32):
        box('Station glazing',sx+30.1,yy,9,.35,7,11,'#D8E6DD')
    box('Station entrance',sx+10,45.05,2.7,10,.4,17,'#405C58')
    for xx in range(77,int(sx)-6,5):
        box('MRT distance guide',xx,29,.67,2.7,.9,.2,guide)
    for i,(x,y) in enumerate([(x,y) for y in (96,128) for x in (-10,22,54,86,118)][:stores]):
        box('Convenience stores',x,y,.5,22,18,13,'#DAD3C2')
        box('Shop roofs',x-.6,y-.6,13.5,23.2,19.2,2,('#8FACA0','#A5AFC0')[i%2])
        box('Shop windows',x+3,y+18.05,3,7,.32,7,'#8BAEB0')
        box('Shop doors',x+12,y+18.05,.55,6,.32,10,'#586C65')

    fig = go.Figure()
    for (name,colour),(v,f) in groups.items():
        xx,yy,zz=zip(*v); ii,jj,kk=zip(*f)
        fig.add_trace(go.Mesh3d(x=xx,y=yy,z=zz,i=ii,j=jj,k=kk,
            color=colour,name=name,flatshading=True,hoverinfo='skip',
            lighting=dict(ambient=.72,diffuse=.67,specular=.14,roughness=.85,fresnel=.05),
            lightposition=dict(x=-150,y=80,z=250),showlegend=False))

    fig.add_trace(go.Scatter3d(
        x=[sx+15], y=[30], z=[39], mode='text', text=['MRT'],
        textfont=dict(size=12,color='#205C54',family='Roboto, Arial'), hoverinfo='skip', showlegend=False))

    # Distance label centred over the tick-mark guide between house and station.
    fig.add_trace(go.Scatter3d(
        x=[(80 + sx) / 2], y=[30], z=[44], mode='text',
        text=[f'{distance:,.0f} m'],
        textfont=dict(size=13,color='#205C54',family='Roboto, Arial'),
        hoverinfo='skip', showlegend=False))

    def axis(r):
        return dict(visible=False,showbackground=False,range=r)

    date_label = _transaction_date_label(date)
    fig.update_layout(
        height=390,
        margin=dict(l=0,r=0,t=0,b=0),
        paper_bgcolor=scene_bg,
        plot_bgcolor=scene_bg,
        showlegend=False,
        font=dict(family='Roboto, Arial',color='#25373C'),
        uirevision='meridian-house-3d',
        annotations=[
            dict(x=0.02, y=0.98, xref='paper', yref='paper', xanchor='left', yanchor='top',
                 showarrow=False, align='left',
                 text=(f'<b>{style_name}</b><br><span style="font-size:11px;color:#62726D">'
                       f'{age:g} years old · transaction {date_label}</span>'),
                 bgcolor='rgba(255,255,255,0.72)', bordercolor='rgba(145,151,174,0.35)', borderwidth=1,
                 borderpad=7),
            dict(x=0.02, y=0.82, xref='paper', yref='paper', xanchor='left', yanchor='top',
                 showarrow=False, align='left',
                 text=(f'<b>{distance:,.0f} m to MRT</b><br><span style="font-size:11px;color:#62726D">'
                       f'{stores} store{"s" if stores != 1 else ""} nearby</span>'),
                 bgcolor='rgba(255,255,255,0.72)', bordercolor='rgba(145,151,174,0.35)', borderwidth=1,
                 borderpad=7)
        ],
        scene=dict(
            xaxis=axis([-28,200]),
            yaxis=axis([-28,154]),
            zaxis=axis([-8,85]),
            bgcolor=scene_bg,
            aspectmode='manual',
            aspectratio=dict(x=1.5,y=1.2,z=.61),
            camera=dict(
                eye=dict(x=1.55,y=1.25,z=1.16),
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0.02),
                projection=dict(type='orthographic')
            ),
            dragmode='turntable',
            uirevision='meridian-house-camera'
        )
    )
    return fig


def show_house_3d(values, mid):
    date_label = _transaction_date_label(float(values['date']))
    age=float(values['age']); distance=float(values['distance']); stores=int(values['stores'])
    st.caption(f'Transaction {date_label}  ·  {age:g} years old  ·  {distance:,.0f} m to MRT  ·  {stores} nearby stores')
    try:
        fig=build_house_3d(values)
        st.plotly_chart(fig, key=f'house_3d_{mid}', theme=None, use_container_width=True,
                        config=dict(scrollZoom=True,displaylogo=False,displayModeBar=True,
                                    responsive=True,modeBarButtonsToRemove=['toImage']))
        st.caption('Drag to rotate 360° around the property horizontally · Vertical rotation is kept in a controlled upright turntable view so users do not rotate underneath · Scroll or pinch to zoom.')
    except ImportError:
        st.info('Enable the 3D viewer with `py -m pip install plotly`. The original illustration is available below.')
        st.markdown(house_html(values),unsafe_allow_html=True)
    except Exception:
        st.warning('The 3D scene could not be displayed. Showing the original property illustration instead.')
        st.markdown(house_html(values),unsafe_allow_html=True)
    st.caption('Transaction date changes the scene mood, house age changes both the finish and the architectural form, MRT distance moves the station, and store count changes the nearby shops. Rotation is set to a controlled turntable style: full horizontal rotation with an upright vertical range, rather than a free under-view orbit.')


def model_page(mid):
    cfg = MODELS[mid]
    st.header(cfg["name"])
    st.caption(cfg["blurb"])
    if cfg["status"] != "ready":
        soon_page(cfg)
        return

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(key="section_sand_property_inputs"):
            st.subheader("Property details")
            if cfg["presets"]:
                st.caption("Start from a typical property, then adjust.")
                pcols = st.columns(len(cfg["presets"]))
                for pcol, (pname, pvals) in zip(pcols, cfg["presets"].items()):
                    pcol.button(pname, key=f"preset_{mid}_{pname}", on_click=apply_preset, args=(mid, pvals))
            for f in cfg["features"]:
                feature_input(mid, f, "m")

    values = dict(st.session_state.vals[mid])
    pred = get_prediction(mid, values)
    with right:
        with st.container(key="property_preview"):
            if pred is not None:
                st.markdown(
                    '<div class="preview-head"><span class="preview-title">Your property</span>'
                    f'<span class="preview-price">Est. price&nbsp;{pred:.2f}&nbsp;'
                    '<small>10,000 NTD/ping</small></span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.subheader("Your property")
            show_house_3d(values, mid)
            st.divider()
            show_property_location(values, pred, cfg["name"])

    with st.container(key="section_mint_estimated_price"):
        st.subheader("Estimated price")
        if pred is not None:
            show_result(mid, values, pred)

    if cfg["metrics"]:
        with st.container(key="section_blue_model_accuracy"):
            st.subheader("Model accuracy")
            r2 = cfg["metrics"].get("R²")
            metric_cols = st.columns(3 if r2 is not None else 2)
            m1, m2 = metric_cols[:2]
            mae, rmse = cfg["metrics"].get("MAE"), cfg["metrics"].get("RMSE")
            m1.metric("MAE", f"{mae}", help="Mean absolute error: the typical size of a miss.")
            m2.metric("RMSE", f"{rmse}", help="Root mean squared error: like MAE, but larger misses count more.")
            if r2 is not None:
                metric_cols[2].metric("R²", format_metric(cfg, "R²"),
                                      help="Coefficient of determination on the test set.")
            if cfg.get("r2_estimated"):
                st.caption("≈ R² estimated from rounded RMSE, assuming the documented common test split. "
                           "Confirm against the original model notebook.")
            if mae:
                st.caption(f"On the test data, predictions typically miss by about {mae} units, "
                           f"roughly NT${mae * 10_000:,.0f} per ping.")


def best_reported_model():
    """Rank ready models with all three reported metrics; MAE is the primary criterion."""
    candidates = [(mid, cfg) for mid, cfg in MODELS.items()
                  if cfg.get("status") == "ready"
                  and all(cfg.get("metrics", {}).get(k) is not None for k in ("MAE", "RMSE", "R²"))]
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[1]["metrics"]["MAE"],
                                             item[1]["metrics"]["RMSE"],
                                             -item[1]["metrics"]["R²"]))


def show_best_model():
    result = best_reported_model()
    if result is None:
        st.caption("A best-performing model cannot be selected until evaluation metrics are available.")
        return
    mid, cfg = result
    metrics = cfg["metrics"]
    peers = [c["metrics"] for c in MODELS.values() if c.get("status") == "ready"
             and all(c.get("metrics", {}).get(k) is not None for k in ("MAE", "RMSE", "R²"))]
    leads_all = len(peers) > 1 and all(metrics["MAE"] <= m["MAE"] and metrics["RMSE"] <= m["RMSE"]
                                      and metrics["R²"] >= m["R²"] for m in peers)
    reason = ("It achieves the lowest reported MAE and RMSE and the highest reported R² among the compared models."
              if leads_all else "Selected by lowest reported MAE, with RMSE and R² as tie-breakers.")
    st.markdown(
        '<section class="best-model"><div class="eyebrow">Best-performing model / reported results</div>'
        f'<h3>{cfg["name"]}</h3><p>{reason}</p>'
        f'<div class="best-metrics">MAE {format_metric(cfg, "MAE")} &nbsp;·&nbsp; '
        f'RMSE {format_metric(cfg, "RMSE")} &nbsp;·&nbsp; R² {format_metric(cfg, "R²")}</div>'
        '</section>', unsafe_allow_html=True)
    st.caption("Provisional comparison: confirm that every model was evaluated on the same held-out observations and verify estimated R² scores.")
    st.button("Explore this model", key="open_best_model", on_click=go, args=(mid,), type="primary")


def compare_page():
    page_heading("Evaluation / held-out test data", "Model Comparison", "Compare reported predictive performance rather than individual property price estimates.")

    with st.container(key="section_stone_comparison"):
        rows = []
        for cfg in MODELS.values():
            rows.append({
                "Model": cfg["name"],
                "MAE ↓": format_metric(cfg, "MAE"),
                "RMSE ↓": format_metric(cfg, "RMSE"),
                "R² ↑": format_metric(cfg, "R²"),
            })
        table = pd.DataFrame(rows).set_index("Model")
        st.table(table)
        show_best_model()

    st.caption("MAE and RMSE are in units of 10,000 NTD per ping (lower is better). "
               "R² is unitless (higher is better).")
    st.info("All four models were evaluated on the held-out 83-row test split (80/20 split, random_state=42) "
            "using all 6 predictors (X1–X6).")

    st.divider()
    with st.container(key="section_sand_metric_guide"):
        st.subheader("Understanding the metrics")
        st.markdown("**MAE — Mean Absolute Error:** Average absolute prediction error.\n\n"
                    "**RMSE — Root Mean Squared Error:** Gives more weight to large prediction errors.\n\n"
                    "**R² — Coefficient of Determination:** Measures performance relative to predicting the test-set mean.")
        st.caption("Individual property predictions and saving predictions remain available in Models.")



def report_figure(name, caption):
    # Original figures from the submitted report are loaded from the "images" folder.
    filename = REPORT_FIGURES[name]
    path = APP_DIR / "images" / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.markdown(f'<div class="img-slot">Image goes here<br><span>Save it as images/{filename}</span></div>',
                    unsafe_allow_html=True)
        st.caption(caption)


def research_card(number, heading, body):
    st.markdown(
        f'<div class="research-card"><div class="research-label">{number}</div>'
        f'<h4>{heading}</h4>{body}</div>', unsafe_allow_html=True)


def data_preparation_page():
    page_heading("Research / Task 2", "Data Preparation",
                 "From the original dataset to model-ready predictors.")
    with st.container(key="section_stone_data_overview"):
        for col, (label, value) in zip(st.columns(4), [
            ("Transactions", "414"), ("Predictors", "6"),
            ("Missing values", "0"), ("Duplicate rows", "0")]):
            col.metric(label, value)
        st.caption("Source: UCI Real Estate Valuation dataset, Yeh (2018) · Sindian (Xindian), New Taipei City, Taiwan.")

    with st.container(key="section_mint_selection"):
        st.subheader("Selection & cleaning")
        left, right = st.columns(2, gap="medium")
        with left:
            research_card("2.1 / Data selection", "414 × 8 → 414 × 7",
                '<p>All 414 available records were selected. The <strong>No</strong> identifier was dropped because it merely acts as a row index (1 to 414).</p>'
                '<p>Six predictors and one continuous target were retained.</p>')
        with right:
            research_card("2.2 / Data cleaning", "Quality checks",
                '<p>No missing values, duplicate rows, or invalid negative values were found. No row deletions or imputations were required.</p>'
                '<p>The IQR method flagged three high-price observations: <strong>78.0, 78.3 and 117.5</strong>, which were retained as genuine high-value properties.</p>')
        with st.expander("View predictors and target"):
            st.table(pd.DataFrame([
                ("X1", "Transaction date", "Decimal year"),
                ("X2", "House age", "Years"),
                ("X3", "Distance to nearest MRT", "Metres"),
                ("X4", "Nearby convenience stores", "Count"),
                ("X5", "Latitude", "Degrees N"),
                ("X6", "Longitude", "Degrees E"),
                ("Y", "House price of unit area", "NT$10,000 per ping")
            ], columns=["Variable", "Description", "Unit"]).set_index("Variable"))

    with st.container(key="section_sand_transform"):
        st.subheader("Transformation & integration")
        left, right = st.columns(2, gap="medium")
        with left:
            research_card("2.3 / Data transformation", "Keep the decimal year",
                '<p>Transaction date (X1) stays numeric, e.g. <strong>2013.25</strong>, so algorithms can detect temporal market trends. Seasonal encoding is a possible future improvement.</p>')
        with right:
            research_card("2.4 / Data combination", "One consistent dataset",
                '<p>All predictors and the target exist in a single unified table. No external datasets, joins or schema reconciliation were required.</p>')

    with st.container(key="section_blue_scaling"):
        st.subheader("Train-test split & scaling")
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown('<div class="research-card"><div class="research-label">2.5 / Reproducible split</div>'
                '<h4>80% training · 20% testing</h4><div class="research-split"><div class="train">80%</div><div class="test">20%</div></div>'
                '<div class="research-split-labels"><span>331 training rows</span><span>83 test rows</span></div>'
                '<p style="margin-top:14px">Fixed random seed: <strong>42</strong>. The test set is reserved for final evaluation.</p></div>', unsafe_allow_html=True)
        with right:
            research_card("2.5 / Standardisation", "Comparable feature scales",
                '<p>StandardScaler standardises features to a mean of 0 and standard deviation of 1. The scaler is fitted on training data only, then applied to test data to prevent data leakage.</p>')
            st.latex(r"z=\frac{x-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}")
            st.caption("Reported scaled training mean: 0.0 · Standard deviation: 1.0")
        with st.expander("View original preparation outputs · Figures 2.1, 2.2.1 and 2.5.1"):
            a, b = st.columns(2, gap="medium")
            with a:
                report_figure("selection", "Figure 2.1 · Dataset shape and columns (report p. 7)")
            with b:
                report_figure("cleaning", "Figure 2.2.1 · Missing values, duplicates and outliers (report p. 8)")
                report_figure("split", "Figure 2.5.1 · Split and scaling verification (report p. 9)")

    st.markdown('<div class="research-insight"><strong>Coverage & limitations</strong><br>Historical transactions from August 2012 to August 2013 in Sindian District. '
                'Models require re-validation before use in other regions or periods. Price units are NT$10,000 per ping (1 ping ≈ 3.3 m²).</div>', unsafe_allow_html=True)
    st.caption("Condensed from Task 2, sections 2.1–2.5 · Assignment report pp. 7–9.")

def eda_page():
    page_heading("Research / Task 3", "Exploratory Data Analysis",
                 "Four visual perspectives on the relationships that shape historical property prices.")
    with st.container(key="section_stone_eda_overview"):
        for col,(label,value) in zip(st.columns(4), [
            ("MRT distance · correlation", "−0.67"),
            ("Store count · correlation", "+0.57"),
            ("House age · correlation", "−0.21"),
            ("Observations", "414")]):
            col.metric(label,value)
        st.caption("Correlation coefficients are Pearson values from Figure 3.1. They describe linear associations, not causation.")

    with st.container(key="eda_research"):
        labels = ["Correlation", "MRT distance", "House age", "Convenience stores"]
        selected = st.session_state.get("selected_eda", 0)
        with st.container(key="eda_tabs"):
            for index, (col, label) in enumerate(zip(st.columns(4, gap="small"), labels)):
                col.button(label, key=f"eda_tab_{index}", on_click=select_eda, args=(index,),
                           type="primary" if selected == index else "secondary", width="stretch")
        if selected == 0:
            st.subheader("3.3 · Correlation heatmap")
            st.caption("Tan Sin Yee · Relationships among predictors and house price")
            chart, notes=st.columns([1.75,1],gap="large")
            with chart:
                report_figure("heatmap", "Figure 3.1 · Correlation heatmap (report p. 11)")
            with notes:
                research_card("Key finding", "Location matters",
                    '<p><strong>−0.67</strong> · MRT distance has the strongest negative linear correlation with price.</p>'
                    '<p><strong>+0.57</strong> · Store count has the strongest positive correlation with price.</p>'
                    '<p>Latitude (+0.55) and longitude (+0.52) also show positive associations. Transaction date (+0.09) and house age (−0.21) have weaker linear relationships.</p>')
                st.markdown('<div class="research-insight">Locational convenience is the primary driver of property value, though correlation alone cannot establish causation.</div>', unsafe_allow_html=True)
        elif selected == 1:
            st.subheader("3.4 · MRT distance vs. price")
            st.caption("Mex · Scatterplot")
            chart, notes=st.columns([1.75,1],gap="large")
            with chart:
                report_figure("scatter", "Figure 3.2 · Distance to MRT vs. house price (report p. 12)")
            with notes:
                research_card("Key finding", "Accessibility premium",
                    '<p>Prices tend to be higher within approximately <strong>500 m</strong> of an MRT station.</p>'
                    '<p>Beyond approximately <strong>2,000 m</strong>, prices generally decrease and become more stable.</p>'
                    '<p>Some distant properties retain moderate prices, suggesting other characteristics such as property age or amenities also contribute.</p>')
                st.markdown('<div class="research-insight">The non-linear curved pattern motivates testing non-linear machine learning models during modelling.</div>', unsafe_allow_html=True)
        elif selected == 2:
            st.subheader("3.5 · House age vs. price")
            st.caption("Wai Zhen Hui · Boxplot by five-year age group")
            chart, notes=st.columns([1.75,1],gap="large")
            with chart:
                report_figure("boxplot", "Figure 3.3 · House prices by age group (report p. 13)")
            with notes:
                research_card("Key finding", "A non-linear age pattern",
                    '<p>Properties aged <strong>0–10 years</strong> command the highest median prices, showing a clear "new build" sweet spot.</p>'
                    '<p>Medians decline steadily across the 5–20 year bands before flattening across the 20–40 year range.</p>'
                    '<p>The 40–45-year group shows a slight median uptick but has only eight observations (n = 8) and wide dispersion.</p>')
                st.markdown('<div class="research-insight">House age acts as a meaningful secondary predictor, motivating SVR and the age-group hypothesis test in Task 5.</div>', unsafe_allow_html=True)
        elif selected == 3:
            st.subheader("3.6 · Average price by store count")
            st.caption("Loh Yit Meng · Bar chart with 95% confidence intervals")
            chart, notes=st.columns([1.75,1],gap="large")
            with chart:
                report_figure("stores", "Figure 3.4 · Mean house price by number of nearby convenience stores (report p. 14)")
            with notes:
                research_card("Key finding", "Convenience and value",
                    '<p>Mean prices stay low from 0 to 3 stores (<strong>26.46 to 31.84</strong>), then jump sharply between 3 and 5 stores before flattening across 4+ stores (up to <strong>51.73</strong>).</p>'
                    '<p>This non-linear pattern suggests that convenience store density is a strong, positive predictor of house price. The wide confidence intervals (error bars) indicate that while store count matters, there is still significant price variation within each group, likely driven by other factors like MRT proximity and house age.</p>')
                st.markdown('<div class="research-insight">The step-like shift supports exploring non-linear models like Decision Trees rather than assuming a constant linear effect.</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Condensed from Task 3, sections 3.3–3.6 · Assignment report pp. 11–14. Original figures reproduced without changing the plotted data.")

def inference_tab(heading, byline, question, h0, h1, stats, figure, figure_caption, card, insight):
    st.subheader(heading)
    st.caption(byline)
    research_card(
        "Research Question & Hypotheses (α = 0.05)",
        question,
        f"<p><strong>Null Hypothesis (H₀):</strong> {h0}</p>"
        f"<p><strong>Alternative Hypothesis (H₁):</strong> {h1}</p>",
    )
    st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
    for col, (label, value) in zip(st.columns(len(stats)), stats):
        col.metric(label, value)
    chart, notes = st.columns([1.75, 1], gap="large")
    with chart:
        report_figure(figure, figure_caption)
    with notes:
        research_card("Results & Interpretation", card[0], card[1])
        st.markdown(f'<div class="research-insight">{insight}</div>', unsafe_allow_html=True)


def statistical_inference_page():
    page_heading("Research / Task 5", "Statistical Inference",
                 "Research questions, hypotheses, and results across four Welch's independent two-sample t-tests.")
    with st.container(key="section_stone_inference_overview"):
        for col, (label, value) in zip(st.columns(4), [
            ("Observations", "414"), ("Significance level", "α = 0.05"),
            ("Tests rejecting H₀", "4 of 4"), ("Largest price gap", "+20.02")]):
            col.metric(label, value)
        st.caption("The largest gap is near vs far from an MRT station (≤ 1,000 m vs > 1,000 m). Gaps are in NT$10,000 per ping. "
                   "Significant results show association, not causation.")

    with st.container(key="inference_research"):
        labels = ["Store density", "MRT proximity (1,000 m)", "MRT ultra-proximity (500 m)", "House age"]
        selected = st.session_state.get("selected_inference", 0)
        with st.container(key="inference_tabs"):
            for index, (col, label) in enumerate(zip(st.columns(4, gap="small"), labels)):
                col.button(label, key=f"inference_tab_{index}", on_click=select_inference, args=(index,),
                           type="primary" if selected == index else "secondary", width="stretch")
        if selected == 0:
            inference_tab(
                "5.1 · Store density",
                "Loh Yit Meng · High (≥ 4 stores) vs low (0–3 stores), Welch's t-test",
                "Is there a statistically significant difference in mean house price per unit area between properties in high convenience store density neighbourhoods (≥ 4 stores) and low convenience store density neighbourhoods (0–3 stores) in Sindian District?",
                "μ_High = μ_Low (There is no difference in mean unit house price between high store-density [≥ 4 stores] and low store-density [0–3 stores] neighbourhoods).",
                "μ_High ≠ μ_Low (There is a statistically significant difference in mean unit house price between high store-density [≥ 4 stores] and low store-density [0–3 stores] neighbourhoods).",
                [("High-density mean", "44.91"), ("Low-density mean", "29.24"),
                 ("Difference", "+15.67"), ("p-value", "< .001")],
                "inf_store", "Figure 5.1.2 · Welch's t-test by store density (report p. 29)",
                ("Reject H₀ · Stores go with higher prices",
                 '<p>Areas with <strong>4 or more stores</strong> average <strong>44.91</strong> against '
                 '<strong>29.24</strong> for 0–3 stores, a premium of <strong>+53.60%</strong>.</p>'
                 '<p>The 95% confidence interval for the gap is <strong>13.46–17.89</strong>, and the effect is '
                 'large (Cohen\'s d = 1.4033).</p>'),
                "H₀ is rejected. Store count also correlates strongly with MRT proximity (r = −0.60), so this shows "
                "observational association rather than direct causation.")
            with st.expander("Test details"):
                st.markdown(
                    "- **Groups:** low density n = 183, high density n = 231\n"
                    "- **Variance check:** Levene F = 0.5365, p = .4643 (Welch's t-test applied conservatively)\n"
                    "- **Welch's t-test:** t(357.44) = 13.9174, p = 1.74 × 10⁻³⁵\n"
                    "- **Robustness check:** Mann–Whitney U = 36,477.5, p = 6.93 × 10⁻³⁷")
        elif selected == 1:
            inference_tab(
                "5.2 · MRT proximity (≤ 1,000 m)",
                "Mooi Ee-Xynn · Within 1,000 m vs further away, Welch's t-test",
                "Is there a statistically significant difference in the average house price between properties located within 1,000 meters of an MRT station and those located further away?",
                "μ_Near = μ_Far (There is no statistically significant difference in mean prices between the two groups).",
                "μ_Near ≠ μ_Far (There is a statistically significant difference in mean price between the two groups).",
                [("Near MRT mean", "44.65"), ("Far MRT mean", "24.63"),
                 ("Difference", "+20.02"), ("p-value", "1.09 × 10⁻⁷⁰")],
                "inf_mrt", "Figure 5.2.1 · House prices near vs far from an MRT station (report p. 32)",
                ("Reject H₀ · A clear MRT premium",
                 '<p>The <strong>276</strong> properties within 1,000 m average <strong>44.65</strong>, versus '
                 '<strong>24.63</strong> for the <strong>138</strong> further away.</p>'
                 '<p>The gap is <strong>20.02</strong> units (95% CI 18.25–21.79), with t = 22.2499.</p>'),
                "H₀ is rejected. The 1,000 m cut-off is an analytical choice, and age or neighbourhood "
                "characteristics may also contribute, so the result is not causal.")
        elif selected == 2:
            inference_tab(
                "5.3 · MRT ultra-proximity (≤ 500 m)",
                "Tan Sin Yee · Ultra-Near (≤ 500 m) vs Farther (> 500 m), Welch's t-test",
                "Is there a statistically significant difference in the average house price per unit area between properties located in ultra-close proximity to an MRT station (≤ 500 meters) and those located further away (> 500 meters)?",
                "μ_Ultra-Near = μ_Farther (There is no difference in mean house prices between the two groups).",
                "μ_Ultra-Near ≠ μ_Farther (There is a statistically significant difference in mean house prices).",
                [("Cutoff", "500 m"), ("t-statistic", "16.0418"),
                 ("p-value", "2.51 × 10⁻⁴⁵"), ("Decision", "Reject H₀")],
                "inf_knn", "Figure 5.3.1 · House prices Ultra-Near (≤ 500 m) vs Farther from MRT (report p. 35)",
                ("Reject H₀ · Substantial ultra-proximity premium",
                 '<p>Properties located within <strong>500 m</strong> of an MRT station achieve noticeably higher '
                 'median prices than those beyond 500 m, though with wider variance due to city-centre luxury units.</p>'
                 '<p>Welch\'s t-test yielded <strong>t = 16.0418</strong> (p = 2.5058 × 10⁻⁴⁵), confirming the '
                 '500 m threshold identified during EDA.</p>'),
                "H₀ is rejected, reinforcing MRT distance as the top predictor across the machine learning models. "
                "As an observational test, building quality and local amenities may also contribute.")
        else:
            inference_tab(
                "5.4 · House age",
                "Wai Zhen Hui · Below 10 years vs 10 years or above, Welch's t-test",
                "Is there a statistically significant difference in the average house price per unit area between properties aged below 10 years and properties aged 10 years or above?",
                "μ_Newer = μ_Older (There is no statistically significant difference in the mean house price between newer and older properties).",
                "μ_Newer ≠ μ_Older (There is a statistically significant difference in the mean house price between newer and older properties).",
                [("Newer mean", "46.64"), ("Older mean", "34.89"),
                 ("Difference", "+11.75"), ("p-value", "2.57 × 10⁻¹⁵")],
                "inf_age", "Figure 5.4.1 · House prices by age group (report p. 37)",
                ("Reject H₀ · Newer homes sell for more",
                 '<p>The <strong>109</strong> newer properties average <strong>46.64</strong>, about '
                 '<strong>33.68%</strong> above the <strong>34.89</strong> of the <strong>305</strong> older ones.</p>'
                 '<p>The 95% CI for the gap is <strong>9.0505–14.4498</strong> (t = 8.5825) and excludes zero.</p>'),
                "H₀ is rejected, supporting house age as a predictor in Task 4. The 10-year threshold "
                "comes from Task 3 EDA, and confounders such as MRT access and renovation quality may contribute.")
    st.markdown('<div class="research-insight"><strong>Coverage & limitations</strong><br>All tests use the 414 '
                'transactions from Sindian District in 2012–2013. The cut-offs (4 stores, 1,000 m, 500 m, 10 years) are '
                'analytical choices, so alternative thresholds would slightly alter the estimated differences.</div>',
                unsafe_allow_html=True)
    st.divider()
    st.caption("Condensed from Task 5, sections 5.1–5.4 · Assignment report pp. 28–38. "
               "Original figures reproduced without changing the plotted data.")

def task_page(key):
    content = TASK_CONTENT[key]
    page_heading("Research / analytical workflow", content["title"], {"task2":"Data selection, quality checks and preprocessing.", "task3":"Exploratory data analysis and observed relationships.", "task5":"Hypothesis testing, results and uncertainty."}[key])

    for i, section in enumerate(content["sections"]):
        with st.container(key=f"section_{'stone' if i % 2 == 0 else 'mint'}_inference_{i}"):
            st.subheader(section["title"])
            _, middle, _ = st.columns(TASK_IMAGE_LAYOUT)
            with middle:
                path = APP_DIR / "images" / section["image"]
                if path.exists():
                    st.image(str(path), width="stretch")
                else:
                    st.markdown(
                        f'<div class="img-slot">Image goes here<br><span>Save it as images/{section["image"]}</span></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown(f'<div style="height:{TASK_IMAGE_GAP}px"></div>', unsafe_allow_html=True)
            with st.container(key=f"task_text_{key}_{i}"):
                st.markdown(section["paragraph"])


# Original report figures, embedded to keep this update self-contained.

# ----------------------------------------------------------------------------
# Sidebar and routing
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">M</div><div>'
                '<div class="brand-name">Meridian</div><div class="brand-sub">Property analytics</div></div></div>', unsafe_allow_html=True)
    current = st.session_state.nav
    for group, keys in [("Overview", ["home"]), ("Research", ["task2", "task3", "task5"]), ("Valuation", ["models", "compare"])]:
        st.markdown(f'<div class="side-title">{group}</div>', unsafe_allow_html=True)
        for key in keys:
            # Remove emoji from navigation labels for a restrained editorial look.
            label = PAGE_LABELS[key].split(" ",1)[1]
            st.button(label, key=f"nav_{key}", on_click=go, args=(key,),
                      type="primary" if current == key else "secondary", width="stretch")
    st.divider()
    st.markdown('<div class="side-title">Currency and size</div>', unsafe_allow_html=True)
    st.number_input("NTD to MYR rate", min_value=0.0001, value=0.14, step=0.001, format="%.4f",
                    key="rate_myr", help="1 NTD in Malaysian ringgit. Update this to today's rate.")
    st.number_input("Property size", min_value=1.0, value=25.0, step=1.0, key="size_val")
    st.selectbox("Size unit", ["Ping", "Square metres", "Square feet"], key="size_unit")
    st.markdown('<div class="sidebar-hint"><strong>Currency &amp; size guide</strong><br>'
                'The rate is MYR per 1 NTD. Update it to the current rate if needed. '
                'The rate and property size are used for the money figures on every page.</div>', unsafe_allow_html=True)

page = st.session_state.nav
if page == "home":
    home_page()
elif page == "compare":
    compare_page()
elif page == "task2":
    data_preparation_page()
elif page == "task3":
    eda_page()
elif page == "task5":
    statistical_inference_page()
elif page == "models":
    models_page()
else:
    home_page()