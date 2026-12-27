from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Delivery predictor", page_icon="🛵", layout="wide")

st.markdown("""
<style>
.stApp {background: #fff6f5; color: #2b1a1c;}
.stApp label, .stApp label p {color: #2b1a1c !important; font-weight: 600;}
.hero {background: #c8102e; color: #fff; padding: 28px; border-radius: 18px; margin-bottom: 20px;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: 6px 0 0;}
.stButton button {width: 100%; border-radius: 12px; border: 2px solid #c8102e;
    background: #fff; color: #c8102e; transition: transform .15s;}
.stButton button:hover {transform: translateY(-2px); background: #ffd166; color: #2b1a1c;}
.card {padding: 24px; border-radius: 18px; text-align: center; color: #fff; margin-top: 18px;}
.card .big {font-size: 3rem; font-weight: 800;}
.road {border-bottom: 4px dashed #c8102e; margin-bottom: 18px; overflow: hidden;}
.scooter {display: inline-block; font-size: 2.6rem; animation: ride 7s linear infinite;}
.scooter span {display: inline-block; transform: scaleX(-1);}
@keyframes ride {from {transform: translateX(-60px);} to {transform: translateX(900px);}}
@media (prefers-reduced-motion: reduce) {.scooter {animation: none;}}
.late {background: #b3261e;}
.ontime {background: #1b7f4b;}
</style>
<div class="hero">
  <h1>🛵 Delivery predictor</h1>
  <p>Fill in the order to see how long it may take and whether it may be late.</p>
</div>
<div class="road"><div class="scooter"><span>🛵</span></div></div>
""", unsafe_allow_html=True)

LABELS = {
    "traffic_score": "🚦 Traffic score",
    "distance_km": "📍 Distance (km)",
    "prep_time_min": "🍳 Preparation time (min)",
    "promised_time_min": "⏱️ Promised time (min)",
    "order_value_inr": "💰 Order value (₹)",
    "rider_rating": "⭐ Rider rating",
}


# Smallest and largest values in the training data
RANGES = {
    "traffic_score": (0.0, 3.0),
    "distance_km": (0.4, 14.0),
    "prep_time_min": (4.0, 36.0),
    "promised_time_min": (25.0, 80.0),
}


@st.cache_resource
def load_models():
    return (joblib.load("regression_model.joblib"),
            joblib.load("classification_model.joblib"))


reg, clf = load_models()
features = list(dict.fromkeys(reg["features"] + clf["features"]))
numbers = [f for f in features if not f.startswith("weather_")]
weather_cols = [f for f in features if f.startswith("weather_")]


def reset():
    for key in numbers + ["weather"]:
        st.session_state[key] = None


main, side = st.columns([2.3, 1], gap="large")

with main:
    values = {}
    columns = st.columns(2)
    for i, name in enumerate(numbers):
        low, high = RANGES.get(name, (0.0, None))
        hint = f"{low:g} to {high:g}" if high is not None else "Type a value"
        values[name] = columns[i % 2].number_input(
            LABELS.get(name, name), min_value=low, max_value=high,
            value=None, placeholder=hint, key=name)

    weather = None
    if weather_cols:
        options = ["Other"] + [c.removeprefix("weather_") for c in weather_cols]
        weather = st.radio("🌦️ Weather", options, index=None, horizontal=True, key="weather")
        for c in weather_cols:
            values[c] = int(c == f"weather_{weather}")

    answers = [values[n] for n in numbers] + ([weather] if weather_cols else [])
    filled = sum(a is not None for a in answers)
    st.progress(filled / len(answers), text=f"{filled} of {len(answers)} details filled")

    left, right = st.columns(2)
    predict = left.button("Predict delivery", disabled=filled < len(answers))
    right.button("Clear all", on_click=reset)

    if predict:
        order = pd.DataFrame([values])
        minutes = reg["model"].predict(order[reg["features"]])[0]
        X_late = order[clf["features"]]
        late = clf["model"].predict(X_late)[0]
        score = clf["model"].predict_proba(X_late)[0][1]

        style, word = ("late", "Likely late") if late == 1 else ("ontime", "Likely on time")
        st.markdown(f"""
        <div class="card {style}">
          <div>Predicted delivery time</div>
          <div class="big">{minutes:.0f} min</div>
          <div>{word} (late score {score:.0%})</div>
        </div>
        """, unsafe_allow_html=True)

    if predict:
        promised = values.get("promised_time_min")
        if promised is not None:
            gap = minutes - promised
            a, b, c = st.columns(3)
            a.metric("Predicted", f"{minutes:.0f} min")
            b.metric("Promised", f"{promised:.0f} min")
            c.metric("Difference", f"{gap:+.0f} min")
            if (gap > 0) != (late == 1):
                st.info("The two models disagree on this order, so treat it as uncertain.")
        st.write("Late score")
        st.progress(float(score))
        with st.expander("Order details you entered"):
            st.table(pd.DataFrame({
                "Detail": [LABELS.get(n, n) for n in numbers],
                "Value": [f"{values[n]:g}" for n in numbers],
            }))
            if weather_cols:
                st.write(f"Weather: {weather}")

with side:
    logo = Path("logo.png")
    if logo.exists():
        st.image(str(logo), width=160)
    with st.container(border=True):
        st.subheader("How it works")
        st.write("One model estimates the delivery time. A second model predicts late or on time.")
    with st.container(border=True):
        st.subheader("Inputs")
        st.write("**Traffic score:** use the same scale as your training data.")
        st.write("**Distance:** restaurant to customer, in km.")
        st.write("**Late score:** the model\'s score, not an exact probability.")
