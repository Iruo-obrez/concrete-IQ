"""
app.py
======
CONCRETE IQ: the web application, built with Streamlit.

Start it from inside the project folder with:

    streamlit run app.py

How this file is organised (top to bottom):
    1. Page setup and field definitions
    2. Loading the trained model and its saved results
    3. Logic: validation, prediction and interpretation
    4. Reusable UI pieces (headers, stat cards, chart styling)
    5. Pages: Dashboard, Strength Predictor, Prediction History,
       Model Performance, About Project
    6. Sidebar navigation and main()

Everything shown on screen comes from the trained model (model/) or from the
SQLite prediction history (data/predictions.db). Nothing is hardcoded.
"""

import base64
import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
import streamlit as st

import database as db
from train_model import FEATURES, METRICS_PATH, MODEL_PATH

# =============================================================================
# 1. PAGE SETUP AND FIELD DEFINITIONS
# =============================================================================
st.set_page_config(
    page_title="Concrete IQ · Strength Predictor",
    page_icon="⬛",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

CSS_PATH = Path(__file__).resolve().parent / "style.css"

# A small cube icon (the logo). Streamlit removes inline <svg> tags for safety,
# so the drawing is embedded as an image instead.
CUBE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#0A0A0A" '
    'stroke-width="1.7" stroke-linejoin="round"><path d="M12 2.5 3.5 7v10L12 21.5 20.5 17V7L12 2.5Z"/>'
    '<path d="M3.5 7 12 11.5 20.5 7"/><path d="M12 11.5v10"/></svg>'
)
CUBE_ICON = f'<img src="data:image/svg+xml;base64,{base64.b64encode(CUBE_SVG.encode()).decode()}" alt="">'

# Every input field. "max" is a sanity limit: anything above it is physically
# unrealistic and treated as an input error. "positive" means the value must
# be greater than zero (a concrete mix always contains cement, water, etc.).
FIELDS = {
    "cement":             {"label": "Cement",             "unit": "kg/m³", "placeholder": "e.g. 350", "max": 1000.0, "positive": True},
    "blast_furnace_slag": {"label": "Blast Furnace Slag", "unit": "kg/m³", "placeholder": "e.g. 100", "max": 600.0,  "positive": False},
    "fly_ash":            {"label": "Fly Ash",            "unit": "kg/m³", "placeholder": "e.g. 0",   "max": 400.0,  "positive": False},
    "water":              {"label": "Water",              "unit": "kg/m³", "placeholder": "e.g. 180", "max": 400.0,  "positive": True},
    "superplasticizer":   {"label": "Superplasticizer",   "unit": "kg/m³", "placeholder": "e.g. 6",   "max": 60.0,   "positive": False},
    "coarse_aggregate":   {"label": "Coarse Aggregate",   "unit": "kg/m³", "placeholder": "e.g. 970", "max": 1600.0, "positive": True},
    "fine_aggregate":     {"label": "Fine Aggregate",     "unit": "kg/m³", "placeholder": "e.g. 770", "max": 1400.0, "positive": True},
    "age":                {"label": "Age",                "unit": "days",  "placeholder": "e.g. 28",  "max": 365,    "positive": True},
}

# The form is split into four logical sections.
SECTIONS = [
    {"number": "01", "title": "Cementitious Materials",
     "text": "Binders that react with water and give concrete its strength.",
     "fields": ["cement", "blast_furnace_slag", "fly_ash"]},
    {"number": "02", "title": "Water & Chemical Admixtures",
     "text": "Water drives the hardening reaction; superplasticizer keeps the mix workable with less water.",
     "fields": ["water", "superplasticizer"]},
    {"number": "03", "title": "Aggregates",
     "text": "Gravel (coarse) and sand (fine) that make up most of the concrete's volume.",
     "fields": ["coarse_aggregate", "fine_aggregate"]},
    {"number": "04", "title": "Curing Age",
     "text": "Days since casting. Concrete keeps gaining strength as it cures.",
     "fields": ["age"]},
]

# Sidebar pages and their icons.
PAGES = {
    "Dashboard": ":material/space_dashboard:",
    "Strength Predictor": ":material/science:",
    "Prediction History": ":material/history:",
    "Model Performance": ":material/monitoring:",
    "About Project": ":material/info:",
}


def input_key(feature: str) -> str:
    """Session-state key of the input box for one feature, e.g. 'input_cement'."""
    return f"input_{feature}"


# =============================================================================
# 2. LOADING THE TRAINED MODEL AND ITS SAVED RESULTS
# =============================================================================
@st.cache_resource(show_spinner="Loading model…")
def load_model_bundle(file_modified_time: float) -> dict:
    """Load the saved model file once and keep it in memory.

    `file_modified_time` is only passed in so that Streamlit reloads the
    model automatically if you retrain it while the app is running.
    """
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics(file_modified_time: float) -> dict:
    """Load the evaluation results that train_model.py saved."""
    with open(METRICS_PATH) as f:
        return json.load(f)


# =============================================================================
# 3. LOGIC: VALIDATION, PREDICTION AND INTERPRETATION
# =============================================================================
def validate_inputs(values: dict, metrics: dict) -> tuple[list[str], list[str]]:
    """Check the user's inputs.

    Returns two lists:
        errors   - problems that block the prediction (missing / invalid values)
        warnings - values outside the training data (the prediction still runs)
    """
    errors, warnings = [], []

    for key, field in FIELDS.items():
        value, name = values.get(key), field["label"]
        if value is None:
            errors.append(f"{name} is required.")
        elif not math.isfinite(value):
            errors.append(f"{name} must be a valid number.")
        elif value < 0:
            errors.append(f"{name} cannot be negative.")
        elif field["positive"] and value == 0:
            errors.append(f"{name} must be greater than 0.")
        elif value > field["max"]:
            errors.append(f"{name} cannot be more than {field['max']:g} {field['unit']}.")

    if errors:
        return errors, warnings

    # A Random Forest cannot reliably predict far outside the data it learned
    # from, so we warn when a value is outside the range seen in training.
    ranges = metrics["dataset"]["feature_ranges"]
    for key, field in FIELDS.items():
        low, high = ranges[key]["min"], ranges[key]["max"]
        if not low <= values[key] <= high:
            warnings.append(
                f"{field['label']} ({values[key]:g} {field['unit']}) is outside the "
                f"training range of {low:g}–{high:g} {field['unit']}."
            )
    return errors, warnings


def predict_strength(model, values: dict) -> dict:
    """Run the trained Random Forest on one concrete mix."""
    X = pd.DataFrame([values], columns=FEATURES)
    strength = float(model.predict(X)[0])

    # A Random Forest is a team of decision trees, and its answer is the
    # average of all their answers. Looking at the individual trees shows how
    # much they agree: 80% of the trees predicted between `low` and `high`.
    tree_predictions = [tree.predict(X.to_numpy())[0] for tree in model.estimators_]
    low, high = np.percentile(tree_predictions, [10, 90])

    return {"strength": strength, "tree_low": float(low), "tree_high": float(high),
            "n_trees": len(tree_predictions)}


def strength_over_time(model, values: dict) -> dict:
    """Predict the SAME mix at several curing ages (each point is a real prediction)."""
    ages = [3, 7, 14, 28, 56, 90, 180, 365]
    mixes = pd.DataFrame([{**values, "age": age} for age in ages], columns=FEATURES)
    return {"ages": ages, "strengths": model.predict(mixes).round(2).tolist()}


def interpret_result(strength: float, age: int, metrics: dict) -> list[str]:
    """Explain the prediction in plain English, compared with the training data."""
    strengths = np.array(metrics["dataset"]["strength_values"])
    percentile = float((strengths < strength).mean() * 100)
    if percentile < 100 / 3:
        band = "lower third"
    elif percentile < 200 / 3:
        band = "middle third"
    else:
        band = "upper third"
    mae = metrics["test_metrics"]["mae"]

    return [
        f"For this mix at <b>{age} days</b>, the model estimates a compressive strength "
        f"of about <b>{strength:.1f} MPa</b>.",
        f"That is higher than <b>{percentile:.0f}%</b> of the {len(strengths):,} "
        f"laboratory-tested mixes the model learned from, which places it in the "
        f"<b>{band}</b> of the dataset.",
        f"On test mixes it had never seen, the model's predictions were off by "
        f"<b>{mae:.1f} MPa</b> on average, so treat this as an estimate, not an exact value.",
    ]


def run_prediction(model, metrics: dict):
    """Validate the form, predict, save to history, and remember the result."""
    values = {key: st.session_state[input_key(key)] for key in FEATURES}
    errors, warnings = validate_inputs(values, metrics)

    if errors:
        st.session_state.errors = errors
        st.session_state.result = None
        st.toast(f"Please fix {len(errors)} input problem(s) before predicting.", icon=":material/error:")
        return

    prediction = predict_strength(model, values)
    record_id = db.save_prediction(values, prediction["strength"])

    # If the user loaded a sample mix and did not change it, we also know the
    # real lab-measured strength and can show how close the model was.
    sample = st.session_state.get("sample")
    is_unchanged_sample = sample is not None and all(
        math.isclose(values[key], sample[key]) for key in FEATURES
    )

    st.session_state.errors = []
    st.session_state.result = {
        **prediction,
        "inputs": values,
        "warnings": warnings,
        "record_id": record_id,
        "actual": sample["actual"] if is_unchanged_sample else None,
        "timeline": strength_over_time(model, values),
    }
    st.toast(f"Prediction saved to history (record #{record_id}).", icon=":material/check_circle:")


# --- Button callbacks ---------------------------------------------------------
# Streamlit only lets us change an input box's value BEFORE the box is drawn,
# so buttons that change inputs use callbacks (they run before the page redraws).
def go_to(page: str):
    st.session_state.page = page
    st.session_state.nav_count = st.session_state.get("nav_count", 0) + 1  # see scroll_to_top()


def clear_inputs():
    for key in FEATURES:
        st.session_state[input_key(key)] = None
    st.session_state.result = None
    st.session_state.errors = []
    st.session_state.sample = None


def load_sample_mix(test_set: list[dict]):
    """Fill the form with a real mix from the TEST set (never used in training)."""
    sample = random.choice(test_set)
    for key in FEATURES:
        st.session_state[input_key(key)] = int(sample[key]) if key == "age" else float(sample[key])
    st.session_state.sample = sample
    st.session_state.result = None
    st.session_state.errors = []


def delete_record(record_id: int):
    db.delete_prediction(record_id)
    result = st.session_state.get("result")
    if result and result["record_id"] == record_id:
        result["record_id"] = None  # the result on screen is no longer in history
    st.toast(f"Prediction #{record_id} deleted.", icon=":material/delete:")


def delete_all_records():
    db.delete_all_predictions()
    if st.session_state.get("result"):
        st.session_state.result["record_id"] = None
    st.toast("All prediction history deleted.", icon=":material/delete_sweep:")


def scroll_to_top():
    """After switching pages, jump back to the top (Streamlit keeps the old
    scroll position otherwise) and, on phones, close the sidebar menu.
    This is the only JavaScript in the app; the counter makes the snippet
    different each time so the browser runs it again."""
    if st.session_state.get("nav_count"):
        st.html(
            f"<script>/* {st.session_state.nav_count} */"
            "document.querySelector('[data-testid=\"stMain\"]')?.scrollTo({top: 0});"
            "if (window.innerWidth < 768) document.querySelector("
            "'[data-testid=\"stSidebarCollapseButton\"] button')?.click();</script>",
            unsafe_allow_javascript=True,
        )


def keep_input_values():
    """Streamlit forgets an input's value when it is not on screen (for example,
    while you look at another page). Re-saving the values keeps the form filled."""
    for key in FEATURES:
        st.session_state[input_key(key)] = st.session_state.get(input_key(key))


# =============================================================================
# 4. REUSABLE UI PIECES
# =============================================================================
def page_header(eyebrow: str, title: str, subtitle: str):
    st.html(
        f'<div class="page-header fade-in"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>"
    )


def stat_cards(cards: list[tuple[str, str, str]]):
    """Draw a responsive row of statistic cards from (label, value, note) tuples."""
    items = "".join(
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div><div class="stat-note">{note}</div></div>'
        for label, value, note in cards
    )
    st.html(f'<div class="stat-grid fade-in">{items}</div>')


def card_title(title: str, subtitle: str = ""):
    sub = f'<div class="card-subtitle">{subtitle}</div>' if subtitle else ""
    st.html(f'<div class="card-title">{title}</div>{sub}')


def style_chart(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply the black-and-white look to a Plotly chart."""
    fig.update_layout(
        template="simple_white",
        height=height,
        margin=dict(l=8, r=8, t=8, b=8),
        font=dict(family="Inter, -apple-system, Helvetica, Arial, sans-serif", color="#0A0A0A", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#0A0A0A", font_color="#FFFFFF", bordercolor="#0A0A0A"),
        showlegend=False,
    )
    axis_style = dict(showgrid=True, gridcolor="#F0F0F0", linecolor="#D4D4D4",
                      tickcolor="#D4D4D4", title_font=dict(size=12, color="#737373"))
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def show_chart(fig: go.Figure):
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def fmt(value: float) -> str:
    """Format a number without pointless decimals: 350.0 -> '350', 142.5 -> '142.5'."""
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def composition_rows(values: dict) -> str:
    """HTML rows listing a mix's eight inputs."""
    return "".join(
        f'<div class="kv-row"><span>{FIELDS[key]["label"]}</span>'
        f'<span>{fmt(values[key])} <small>{FIELDS[key]["unit"]}</small></span></div>'
        for key in FEATURES
    )


# =============================================================================
# 5. PAGES
# =============================================================================
def page_dashboard(metrics: dict):
    summary = db.get_summary()
    test, data = metrics["test_metrics"], metrics["dataset"]

    # --- Hero section ----------------------------------------------------------
    with st.container(key="hero"):
        st.html(
            '<div class="hero-text fade-in">'
            '<div class="eyebrow">Machine learning · Concrete engineering</div>'
            "<h1>Concrete Strength<br>Intelligence</h1>"
            "<p>Estimate the compressive strength of a concrete mix from its ingredients and "
            f"curing age, using a Random Forest model trained on {data['rows_used']:,} "
            "laboratory-tested mixes.</p></div>"
        )
        st.button("Open Strength Predictor", type="primary", icon=":material/arrow_forward:",
                  icon_position="right", key="hero_cta", on_click=go_to, args=("Strength Predictor",))
        st.html(
            '<div class="hero-meta">'
            f"<span>{data['rows_used']:,} lab-tested mixes</span>"
            f"<span>{len(FEATURES)} input variables</span>"
            f"<span>{metrics['model']['n_estimators']} decision trees</span>"
            f"<span>Trained {metrics['trained_at'][:10]}</span></div>"
        )

    # --- Key numbers -----------------------------------------------------------
    average = summary["average"]
    stat_cards([
        ("Total predictions", f"{summary['count']:,}", "Saved in your local history"),
        ("Model R² score", f"{test['r2']:.3f}", f"On {data['test_rows']} unseen test mixes"),
        ("Average predicted strength",
         f"{average:.1f}<small>MPa</small>" if average is not None else "—",
         "Across all saved predictions" if average is not None else "No predictions yet"),
        ("Mean absolute error", f"{test['mae']:.2f}<small>MPa</small>", "Average error on test mixes"),
    ])

    # --- How it works + recent predictions --------------------------------------
    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(key="card_how"):
            card_title("How it works", "From mix design to strength estimate in four steps.")
            steps = [
                ("Enter the mix", "Quantities of the seven ingredients per m³, plus the curing age."),
                ("Validate", "Missing, negative or unrealistic values are rejected before predicting."),
                ("Predict", f"{metrics['model']['n_estimators']} decision trees each estimate the strength; the answer is their average."),
                ("Review", "Every prediction is stored in a local SQLite history you can review or delete."),
            ]
            st.html('<div class="steps">' + "".join(
                f'<div class="step"><div class="step-num">{i:02d}</div><div>'
                f'<div class="step-title">{title}</div><div class="step-text">{text}</div></div></div>'
                for i, (title, text) in enumerate(steps, start=1)
            ) + "</div>")

    with right:
        with st.container(key="card_recent"):
            card_title("Recent predictions", "The latest mixes you have analysed.")
            recent = db.get_predictions().head(5)
            if recent.empty:
                st.html('<div class="empty-mini">No predictions yet. Your first one will appear here.</div>')
            else:
                rows = "".join(
                    f'<div class="list-row"><div><div class="list-title">Record #{row.id}</div>'
                    f'<div class="list-sub">{pd.to_datetime(row.created_at):%d %b %Y · %H:%M} · '
                    f"Cement {fmt(row.cement)} · Water {fmt(row.water)} · {row.age} days</div></div>"
                    f'<div class="list-value">{row.predicted_strength:.1f}<small>MPa</small></div></div>'
                    for row in recent.itertuples()
                )
                st.html(f'<div class="list">{rows}</div>')
            st.button("View full history", type="tertiary", icon=":material/arrow_forward:",
                      icon_position="right", key="recent_cta", on_click=go_to, args=("Prediction History",))


def page_predictor(model, metrics: dict):
    page_header(
        "Strength Predictor",
        "Predict compressive strength",
        "Enter the mix design for one cubic metre of concrete and its curing age. "
        "All fields are required; enter 0 for ingredients the mix does not contain.",
    )

    left, right = st.columns([1.2, 1], gap="large")

    # --- Input form ------------------------------------------------------------
    with left:
        with st.form("prediction_form", border=False):
            for section in SECTIONS:
                with st.container(key=f"card_section_{section['number']}"):
                    st.html(
                        f'<div class="section-head"><div class="section-num">{section["number"]}</div>'
                        f'<div><div class="section-title">{section["title"]}</div>'
                        f'<div class="section-text">{section["text"]}</div></div></div>'
                    )
                    # bottom alignment keeps the boxes level when a long label wraps
                    columns = st.columns(3 if len(section["fields"]) == 3 else 2, vertical_alignment="bottom")
                    for column, key in zip(columns, section["fields"]):
                        with column:
                            field, is_age = FIELDS[key], key == "age"
                            st.number_input(
                                f"{field['label']} ({field['unit']})",
                                key=input_key(key),
                                min_value=1 if is_age else 0.0,
                                max_value=field["max"],
                                step=1 if is_age else 1.0,
                                format="%d" if is_age else "%g",
                                placeholder=field["placeholder"],
                            )
                    if section["number"] == "04":
                        with columns[1]:
                            st.html('<div class="field-hint">Standard test ages are 7, 28 and 90 days. '
                                    "The training data covers 1–365 days.</div>")

            with st.container(horizontal=True, key="form_actions"):
                predict_clicked = st.form_submit_button("Predict Strength", type="primary",
                                                        icon=":material/bolt:")
                st.form_submit_button("Clear Inputs", icon=":material/restart_alt:", on_click=clear_inputs)
                st.form_submit_button("Load sample mix", type="tertiary", icon=":material/shuffle:",
                                      on_click=load_sample_mix, args=(metrics["test_set"],),
                                      help="Fill the form with a real mix from the test set, "
                                           "so you can compare the prediction with its lab result.")

    if predict_clicked:
        run_prediction(model, metrics)

    result = st.session_state.get("result")

    # --- Result panel ----------------------------------------------------------
    with right:
        if st.session_state.get("errors"):
            items = "".join(f"<li>{e}</li>" for e in st.session_state.errors)
            st.html(f'<div class="alert fade-in"><div class="alert-title">Please check your inputs</div>'
                    f"<ul>{items}</ul></div>")
        elif result:
            render_result(result, metrics)
        else:
            st.html(
                f'<div class="empty-state"><div class="empty-icon">{CUBE_ICON}</div>'
                '<div class="empty-title">No prediction yet</div>'
                '<div class="empty-text">Fill in the mix design and press <b>Predict Strength</b>. '
                "Tip: <b>Load sample mix</b> fills the form with a real laboratory-tested mix, "
                "so you can compare the model's estimate with the measured strength.</div></div>"
            )

    # --- Analysis row (full width, only after a successful prediction) ---------
    if result and not st.session_state.get("errors"):
        render_analysis(result)


def render_result(result: dict, metrics: dict):
    strength, inputs = result["strength"], result["inputs"]

    # Strength meter: 0 MPa up to just above the strongest mix in the dataset.
    strongest = metrics["dataset"]["strength_values"][-1]
    scale_max = math.ceil(max(strongest, result["tree_high"], strength) / 10) * 10
    def position(value):  # value -> percentage along the meter
        return max(0.0, min(100.0, value / scale_max * 100))
    ticks = "".join(f"<span>{round(scale_max * i / 3)}</span>" for i in range(4))

    st.html(f"""
<div class="result-card fade-in">
  <div class="result-top">
    <div class="eyebrow">Predicted compressive strength</div>
    <div class="result-badge">{f"Record #{result['record_id']}" if result['record_id'] else "Removed from history"}</div>
  </div>
  <div class="result-value">{strength:.1f}<span>MPa</span></div>
  <div class="result-meta">Random Forest estimate at {inputs['age']} days of curing</div>
  <div class="meter">
    <div class="meter-track">
      <div class="meter-fill" style="width:{position(strength):.1f}%"></div>
      <div class="meter-marker" style="left:{position(strength):.1f}%"></div>
    </div>
    <div class="meter-band-row">
      <div class="meter-band" style="left:{position(result['tree_low']):.1f}%;
           width:{position(result['tree_high']) - position(result['tree_low']):.1f}%"></div>
    </div>
    <div class="meter-scale">{ticks}</div>
  </div>
  <div class="result-foot">
    <span class="band-key"></span>
    80% of the {result['n_trees']} trees predicted between
    <b>{result['tree_low']:.1f}</b> and <b>{result['tree_high']:.1f} MPa</b> (scale in MPa)
  </div>
</div>""")

    if result["actual"] is not None:
        difference = strength - result["actual"]
        st.html(
            '<div class="info-card fade-in"><div class="info-title">Checked against the laboratory</div>'
            f'<div class="compare"><div><span>Lab-measured</span><b>{result["actual"]:.1f} MPa</b></div>'
            f'<div><span>Predicted</span><b>{strength:.1f} MPa</b></div>'
            f'<div><span>Difference</span><b>{difference:+.1f} MPa</b></div></div>'
            '<div class="info-text">This sample comes from the test set, so the model never saw it '
            "during training.</div></div>"
        )

    if result["warnings"]:
        items = "".join(f"<li>{w}</li>" for w in result["warnings"])
        st.html(
            '<div class="alert soft fade-in"><div class="alert-title">Outside the training data</div>'
            f"<ul>{items}</ul><div class='alert-note'>The prediction was still made, but it is "
            "less reliable because the model learned from mixes inside these ranges.</div></div>"
        )

    paragraphs = "".join(f"<p>{p}</p>" for p in interpret_result(strength, inputs["age"], metrics))
    st.html(f'<div class="info-card fade-in"><div class="info-title">What this means</div>{paragraphs}</div>')

    st.html(
        '<div class="notice fade-in"><b>Disclaimer.</b> This is a machine learning estimate based on '
        "historical laboratory data. It is not a certified laboratory test and does not confirm that "
        "a mix is suitable for any structural use. Always verify strength with standard testing.</div>"
    )


def render_analysis(result: dict):
    """Mix composition and strength-over-time chart, shown under the form."""
    inputs = result["inputs"]
    binder = inputs["cement"] + inputs["blast_furnace_slag"] + inputs["fly_ash"]
    total_mass = sum(inputs[key] for key in FEATURES if key != "age")

    left, right = st.columns([1, 1.2], gap="medium")
    with left:
        with st.container(key="card_composition"):
            card_title("Mix composition", "The values used for this prediction.")
            derived = (
                f'<div class="kv-row strong"><span>Total binder (cement + slag + fly ash)</span>'
                f"<span>{fmt(binder)} <small>kg/m³</small></span></div>"
                f'<div class="kv-row strong"><span>Water–cement ratio</span>'
                f'<span>{inputs["water"] / inputs["cement"]:.2f}</span></div>'
                f'<div class="kv-row strong"><span>Water–binder ratio</span>'
                f'<span>{inputs["water"] / binder:.2f}</span></div>'
                f'<div class="kv-row strong"><span>Total mass of ingredients</span>'
                f"<span>{fmt(total_mass)} <small>kg/m³</small></span></div>"
            )
            st.html(f'<div class="kv">{composition_rows(inputs)}</div><div class="kv derived">{derived}</div>')

    with right:
        with st.container(key="card_timeline"):
            card_title("Strength development",
                       "Each point is a separate model prediction for this same mix at a different age.")
            timeline = result["timeline"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=timeline["ages"], y=timeline["strengths"], mode="lines+markers",
                line=dict(color="#0A0A0A", width=2.5, shape="spline", smoothing=0.6),
                marker=dict(size=8, color="#FFFFFF", line=dict(color="#0A0A0A", width=2)),
                hovertemplate="%{x} days<br><b>%{y:.1f} MPa</b><extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=[inputs["age"]], y=[result["strength"]], mode="markers",
                marker=dict(size=13, color="#0A0A0A"),
                hovertemplate="Your mix · %{x} days<br><b>%{y:.1f} MPa</b><extra></extra>",
            ))
            fig.update_xaxes(type="log", title="Curing age (days, log scale)",
                             tickvals=timeline["ages"], ticktext=[str(a) for a in timeline["ages"]])
            fig.update_yaxes(title="Predicted strength (MPa)", rangemode="tozero")
            show_chart(style_chart(fig, height=430))


def page_history():
    page_header(
        "Prediction History",
        "Saved predictions",
        "Every prediction is stored locally in a SQLite database on this computer.",
    )
    history = db.get_predictions()

    if history.empty:
        st.html(
            '<div class="empty-state wide"><div class="empty-title">No saved predictions</div>'
            '<div class="empty-text">Predictions you make will be listed here with their date, '
            "time and input values.</div></div>"
        )
        st.button("Make a prediction", type="primary", icon=":material/arrow_forward:",
                  icon_position="right", on_click=go_to, args=("Strength Predictor",))
        return

    strengths = history["predicted_strength"]
    stat_cards([
        ("Records", f"{len(history):,}", "Saved predictions"),
        ("Average", f"{strengths.mean():.1f}<small>MPa</small>", "Mean predicted strength"),
        ("Highest", f"{strengths.max():.1f}<small>MPa</small>", "Strongest predicted mix"),
        ("Lowest", f"{strengths.min():.1f}<small>MPa</small>", "Weakest predicted mix"),
    ])

    with st.container(horizontal=True, key="history_actions"):
        st.download_button("Export CSV", data=history.to_csv(index=False).encode("utf-8"),
                           file_name="concrete_iq_predictions.csv", mime="text/csv",
                           icon=":material/download:", on_click="ignore")
        with st.popover("Clear all", icon=":material/delete_sweep:"):
            count = len(history)
            st.markdown(f"This permanently deletes **{count}** saved prediction{'s' if count != 1 else ''}.")
            st.button("Yes, delete everything", type="primary", key="confirm_clear_all",
                      on_click=delete_all_records)

    for row in history.itertuples():
        with st.container(key=f"card_record_{row.id}"):
            info, value, action = st.columns([3.2, 1.4, 0.9], vertical_alignment="center")
            with info:
                st.html(
                    f'<div class="list-title">Record #{row.id}</div>'
                    f'<div class="list-sub">{pd.to_datetime(row.created_at):%A, %d %B %Y · %H:%M:%S}</div>'
                )
            with value:
                st.html(f'<div class="record-value">{row.predicted_strength:.1f}<small>MPa</small></div>')
            with action:
                st.button("Delete", key=f"delete_{row.id}", icon=":material/delete:", type="tertiary",
                          on_click=delete_record, args=(row.id,))
            with st.expander("View input values"):
                st.html(f'<div class="kv">{composition_rows(row._asdict())}</div>')


def page_performance(metrics: dict):
    test, train = metrics["test_metrics"], metrics["train_metrics"]
    cv, data = metrics["cross_validation"], metrics["dataset"]
    baseline = metrics["baseline_linear_regression"]

    page_header(
        "Model Performance",
        "How accurate is the model?",
        f"All results below were measured on the {data['test_rows']} test mixes (20% of the data) "
        "that the model never saw during training.",
    )
    stat_cards([
        ("R² score", f"{test['r2']:.3f}", f"Explains {test['r2'] * 100:.1f}% of the variation"),
        ("Mean absolute error", f"{test['mae']:.2f}<small>MPa</small>", "Average size of an error"),
        ("Root mean squared error", f"{test['rmse']:.2f}<small>MPa</small>", "Penalises large errors more"),
        (f"{cv['folds']}-fold cross-validation R²", f"{cv['r2_mean']:.3f}",
         f"± {cv['r2_std']:.3f} across folds"),
    ])

    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        with st.container(key="card_scatter"):
            card_title("Actual vs predicted strength",
                       "Each dot is one test mix. Dots on the dashed line were predicted perfectly.")
            test_set = pd.DataFrame(metrics["test_set"])
            limit = math.ceil(max(test_set["actual"].max(), test_set["predicted"].max()) / 10) * 10
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, limit], y=[0, limit], mode="lines", hoverinfo="skip",
                                     line=dict(color="#A3A3A3", dash="dash", width=1.5)))
            fig.add_trace(go.Scatter(
                x=test_set["actual"], y=test_set["predicted"], mode="markers",
                marker=dict(size=8, color="rgba(10,10,10,0.72)", line=dict(color="#FFFFFF", width=1)),
                customdata=test_set["age"],
                hovertemplate="Actual %{x:.1f} MPa<br>Predicted %{y:.1f} MPa<br>Age %{customdata} days<extra></extra>",
            ))
            fig.update_xaxes(title="Actual strength (MPa)", range=[0, limit])
            fig.update_yaxes(title="Predicted strength (MPa)", range=[0, limit])
            show_chart(style_chart(fig, height=420))

    with right:
        with st.container(key="card_metrics_explained"):
            card_title("What the metrics mean")
            explanations = [
                ("R² · coefficient of determination", f"{test['r2']:.3f}",
                 "How much of the variation in strength the model explains. 1.0 would be perfect; "
                 "0 means no better than always guessing the average."),
                ("MAE · mean absolute error", f"{test['mae']:.2f} MPa",
                 "On average, how far a prediction is from the real lab result. Lower is better."),
                ("RMSE · root mean squared error", f"{test['rmse']:.2f} MPa",
                 "Like MAE, but large mistakes count extra. RMSE above MAE shows a few bigger errors."),
            ]
            st.html('<div class="metric-list">' + "".join(
                f'<div class="metric-item"><div class="metric-head"><span>{name}</span><b>{value}</b></div>'
                f'<div class="metric-text">{text}</div></div>' for name, value, text in explanations
            ) + "</div>")

    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(key="card_importance"):
            card_title("Feature importance", "How much the forest relied on each input (sums to 100%).")
            importance = pd.Series(metrics["feature_importance"]).sort_values()
            labels = [FIELDS[key]["label"] for key in importance.index]
            fig = go.Figure(go.Bar(
                x=importance.values * 100, y=labels, orientation="h",
                marker=dict(color=["#0A0A0A" if v >= 0.1 else "#A3A3A3" for v in importance.values]),
                text=[f"{v * 100:.1f}%" for v in importance.values], textposition="outside",
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            ))
            fig.update_xaxes(title="Importance (%)", range=[0, importance.max() * 100 * 1.2], showgrid=False)
            fig.update_yaxes(showgrid=False)
            show_chart(style_chart(fig, height=330))

    with right:
        with st.container(key="card_comparison"):
            card_title("Model comparison",
                       "Random Forest against a simple Linear Regression trained on the same split.")
            st.html(f"""
<table class="table">
  <thead><tr><th>Model</th><th>R²</th><th>MAE</th><th>RMSE</th></tr></thead>
  <tbody>
    <tr class="selected"><td>Random Forest <span class="tag">Selected</span></td>
        <td>{test['r2']:.3f}</td><td>{test['mae']:.2f}</td><td>{test['rmse']:.2f}</td></tr>
    <tr><td>Linear Regression</td>
        <td>{baseline['r2']:.3f}</td><td>{baseline['mae']:.2f}</td><td>{baseline['rmse']:.2f}</td></tr>
  </tbody>
</table>
<div class="card-subtitle spaced">Overfitting check (Random Forest)</div>
<table class="table">
  <thead><tr><th>Data</th><th>R²</th><th>MAE</th><th>RMSE</th></tr></thead>
  <tbody>
    <tr><td>Training set ({data['train_rows']} mixes)</td>
        <td>{train['r2']:.3f}</td><td>{train['mae']:.2f}</td><td>{train['rmse']:.2f}</td></tr>
    <tr><td>Test set ({data['test_rows']} mixes)</td>
        <td>{test['r2']:.3f}</td><td>{test['mae']:.2f}</td><td>{test['rmse']:.2f}</td></tr>
  </tbody>
</table>
<div class="card-note">MAE and RMSE are in MPa. The model scores higher on data it has already
seen, as expected; the test-set row is the honest measure of real-world accuracy.</div>""")

    st.html(
        '<div class="hero-meta dark fade-in">'
        f"<span>Algorithm: Random Forest Regressor</span>"
        f"<span>{metrics['model']['n_estimators']} trees · random_state {metrics['model']['random_state']}</span>"
        f"<span>Split: {data['train_rows']} train / {data['test_rows']} test</span>"
        f"<span>{data['duplicates_removed']} duplicate rows removed</span>"
        f"<span>Trained {metrics['trained_at']} · scikit-learn {metrics['sklearn_version']}</span></div>"
    )


def page_about(metrics: dict):
    data = metrics["dataset"]
    page_header(
        "About Project",
        "About Concrete IQ",
        "A university project that applies machine learning to a classic civil engineering problem.",
    )
    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with st.container(key="card_about"):
            card_title("The problem")
            st.html(
                '<div class="prose"><p>Compressive strength is the most important property of concrete. '
                "It is normally measured by casting test cubes or cylinders, curing them, and crushing "
                "them in a laboratory, which takes days or weeks.</p>"
                "<p>Strength depends on the ingredients and the curing age in a complex, non-linear way. "
                "Concrete IQ learns that relationship from historical laboratory results, so it can "
                "give an instant estimate for a new mix design.</p></div>"
            )
            card_title("How the system works")
            steps = [
                "train_model.py loads and cleans the UCI dataset",
                "The data is split 80% for training and 20% for testing",
                "A Random Forest Regressor learns from the training data",
                "R², MAE and RMSE are measured on the test data",
                "The model is saved with Joblib and loaded by this app",
                "Each prediction is stored in a local SQLite database",
            ]
            st.html('<ol class="pipeline">' + "".join(f"<li>{s}</li>" for s in steps) + "</ol>")

        with st.container(key="card_dataset"):
            card_title("Dataset", f"{data['source']}.")
            ranges = data["feature_ranges"]
            rows = "".join(
                f'<tr><td>{FIELDS[k]["label"]}</td><td>{FIELDS[k]["unit"]}</td>'
                f'<td>{fmt(ranges[k]["min"])} – {fmt(ranges[k]["max"])}</td><td>{fmt(ranges[k]["mean"])}</td></tr>'
                for k in FEATURES
            )
            st.html(
                '<table class="table"><thead><tr><th>Input</th><th>Unit</th><th>Range</th><th>Mean</th></tr>'
                f"</thead><tbody>{rows}</tbody></table>"
                f'<div class="card-note">{data["rows_raw"]:,} rows in the original file; '
                f'{data["duplicates_removed"]} exact duplicates removed, leaving {data["rows_used"]:,}. '
                "Target: compressive strength in MPa. Source: I-C. Yeh (1998), UCI Machine Learning "
                "Repository, licensed CC BY 4.0.</div>"
            )

    with right:
        with st.container(key="card_stack"):
            card_title("Technology")
            stack = [("Python", "Programming language"), ("Pandas & NumPy", "Data processing"),
                     ("Scikit-learn", "Machine learning"), ("Joblib", "Saving the model"),
                     ("Streamlit", "Web interface"), ("Plotly", "Interactive charts"),
                     ("SQLite", "Prediction history")]
            st.html('<div class="kv">' + "".join(
                f'<div class="kv-row"><span>{name}</span><span>{role}</span></div>' for name, role in stack
            ) + "</div>")
        with st.container(key="card_limits"):
            card_title("Limitations")
            limits = [
                "Estimates are only as good as the 1,005 mixes in the dataset.",
                "Inputs outside the training ranges give less reliable results.",
                "Does not consider cement type, aggregate shape, temperature or curing method.",
                "Not a replacement for certified laboratory testing or engineering judgement.",
            ]
            st.html('<ul class="bullets">' + "".join(f"<li>{x}</li>" for x in limits) + "</ul>")


def page_setup_required(problem: str):
    """Shown instead of the app when the model has not been trained yet."""
    page_header("Setup required", "The model is not ready yet", problem)
    with st.container(key="card_setup"):
        card_title("Train the model (takes under a minute)",
                   "Open a terminal in the project folder and run:")
        st.code("python train_model.py", language="bash")
        card_title("Then refresh this page.",
                   "The script trains the Random Forest on the UCI dataset and saves it in the model/ folder.")


# =============================================================================
# 6. SIDEBAR NAVIGATION AND MAIN
# =============================================================================
def render_sidebar(metrics: dict, version_note: str = ""):
    with st.sidebar:
        st.html(
            f'<div class="brand"><div class="brand-mark">{CUBE_ICON}</div><div><div class="brand-name">CONCRETE IQ</div>'
            '<div class="brand-sub">Strength Intelligence</div></div></div>'
            '<div class="nav-label">Menu</div>'
        )
        for page, icon in PAGES.items():
            is_active = st.session_state.page == page
            st.button(page, icon=icon, key=f"nav_{page.lower().replace(' ', '_')}", width="stretch",
                      type="primary" if is_active else "tertiary", on_click=go_to, args=(page,))

        st.html(
            '<div class="model-status"><div class="status-head"><span class="status-dot"></span>'
            "Model loaded</div>"
            f"<div>Random Forest · {metrics['model']['n_estimators']} trees</div>"
            f"<div>Test R² {metrics['test_metrics']['r2']:.3f}</div>"
            f"<div>Trained {metrics['trained_at']}</div>"
            f"{f'<div class=status-warn>{version_note}</div>' if version_note else ''}</div>"
        )
        scroll_to_top()


def main():
    st.html(CSS_PATH)  # load the custom black-and-white styling
    db.init_db()
    st.session_state.setdefault("page", "Dashboard")

    # The app needs the files created by train_model.py.
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        page_setup_required("No trained model was found in the model/ folder.")
        return
    try:
        bundle = load_model_bundle(MODEL_PATH.stat().st_mtime)
        metrics = load_metrics(METRICS_PATH.stat().st_mtime)
    except Exception as error:  # e.g. a damaged file or an incompatible library version
        page_setup_required(f"The saved model could not be loaded ({error}). Retrain it to fix this.")
        return

    # A model saved by a different scikit-learn version may behave differently.
    version_note = ""
    if bundle["sklearn_version"] != sklearn.__version__:
        version_note = (f"Model saved with scikit-learn {bundle['sklearn_version']}, you have "
                        f"{sklearn.__version__}. Run python train_model.py to retrain.")

    keep_input_values()
    render_sidebar(metrics, version_note)

    page = st.session_state.page
    if page == "Dashboard":
        page_dashboard(metrics)
    elif page == "Strength Predictor":
        page_predictor(bundle["model"], metrics)
    elif page == "Prediction History":
        page_history()
    elif page == "Model Performance":
        page_performance(metrics)
    else:
        page_about(metrics)


if __name__ == "__main__":
    main()
