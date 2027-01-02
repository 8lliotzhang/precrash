import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from modelTester import Predict
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score
)


# these are maps of inputs drawn from the data_dictionary for the NCDB 2019. Statistics Canada.
RCFG_MAP = {
    1: "non-intersection",
    2: "intersection of 2+ roads",
    3: "intersection of entrance",
    4: "railroad crossing",
    5: "bridge or overpass",
    6: "tunnel or underpass",
    7: "passing lane",
    8: "ramp",
    9: "traffic circle",
    10: "freeway express lane",
    11: "freeway collector lane",
    12: "freeway transfer lane",
}
WTHR_MAP = {
    1: "clear, sunny",
    2: "overcast, cloudy",
    3: "raining",
    4: "snowing",
    5: "freezing rain/sleet/hail",
    6: "low visibility",
    7: "strong wind",
}
RSUR_MAP = {
    1: "dry, normal",
    2: "wet",
    3: "snow",
    4: "slush, wet snow",
    5: "icy",
    6: "sand/gravel/dirt",
    7: "muddy",
    8: "oil",
    9: "flooded",
}
RALN_MAP = {
    1: "straight, level",
    2: "straight, gradient",
    3: "curved, level",
    4: "curved, gradient",
    5: "top of hill",
    6: "bottom of hill",
}
TRAF_MAP = {
    1: "signals operational",
    2: "signals flashing",
    3: "stop sign",
    4: "yield sign",
    5: "warning sign",
    6: "pedestrian crosswalk",
    7: "police officer",
    8: "school guard",
    9: "school crossing",
    10: "reduced speed zone",
    11: "no passing zone",
    12: "road markings",
    13: "stopped school bus (signals)",
    14: "stopped school bus (no signals)",
    15: "railway crossing (signals + signs)",
    16: "railway crossing (signs only)",
    17: "unspecified",
    18: "not present",
}
TYPE_MAP = {
    1: "light duty vehicle",
}
PSN_MAP = {
    11: "driver",
    12: "front row, center",
    13: "front row, right",
    21: "second row, left",
    22: "second row, center",
    23: "second row, right",
    31: "third row, left",
    32: "third row, center",
    33: "third row, right",
    97: "on other's lap",
}
SAFE_MAP = {
    1: "No safety device used",
    2: "Safety device used",
}
st.sidebar.write("Precrash model demo")
st.sidebar.link_button("See the repo", "https://github.com/8lliotzhang/precrash")
st.sidebar.button("Read the paper")


st.write("### Precrash model demo")


@st.cache_data
def get_curve_data(filepath):
    df = pd.read_csv(filepath)
    y_fatal = (df['y_true'] == 2).astype(int)
    p_fatal = df['p_fatal']

    fpr, tpr, _ = roc_curve(y_fatal, p_fatal)
    roc_auc = roc_auc_score(y_fatal, p_fatal)

    precision, recall, _ = precision_recall_curve(y_fatal, p_fatal)
    pr_auc = average_precision_score(y_fatal, p_fatal)
    baseline = y_fatal.mean()

    return fpr, tpr, roc_auc, precision, recall, pr_auc, baseline


def render_model_inputs(container):
    when, road_vehicle, person = container.columns(3)

    mnth = when.number_input("Month of year (between 1-12)", min_value=1, max_value=12, step=1, key="month_in")
    wday = when.number_input("Day of week (between 1-7)", min_value=1, max_value=7, step=1, key=2)
    hour = when.number_input("Hour of day (between 0-23)", min_value=1, max_value=23, step=1, key=3)
    rcfg = when.selectbox("Road Configuration", options=RCFG_MAP.keys(), format_func=lambda x: RCFG_MAP[x])
    wthr = when.selectbox("Weather", options=WTHR_MAP.keys(), format_func=lambda x: WTHR_MAP[x])

    rsur = road_vehicle.selectbox("Road Surface", options=RSUR_MAP.keys(), format_func=lambda x: RSUR_MAP[x])
    raln = road_vehicle.selectbox("Road Alignment", options=RALN_MAP.keys(), format_func=lambda x: RALN_MAP[x])
    traf = road_vehicle.selectbox("Traffic Control", options=TRAF_MAP.keys(), format_func=lambda x: TRAF_MAP[x])
    vehicle_type = road_vehicle.selectbox("Vehicle Type", options=TYPE_MAP.keys(), format_func=lambda x: TYPE_MAP[x])
    year = road_vehicle.number_input("Vehicle Year", min_value=1908, max_value=2026, step=1, value=2026, key=4)

    sex = person.selectbox("Sex", options=["F", "M"])
    age = person.number_input("Age (between 0-99)", min_value=0, max_value=99, step=1, key=5)
    psn = person.selectbox("Position", options=PSN_MAP.keys(), format_func=lambda x: PSN_MAP[x])
    safe = person.selectbox("Safety Devices", options=SAFE_MAP.keys(), format_func=lambda x: SAFE_MAP[x])

    return {
    "wday": wday,
    "mnth": mnth,
    "hour": hour,
    "rcfg": rcfg,
    "wthr": wthr,
    "rsur": rsur,
    "raln": raln,
    "traf": traf,
    "type": vehicle_type,
    "sex": sex,
    "psn": psn,
    "safe": safe,
    "year": year,
    "age": age,
}

def render_even_more_inputs(container):
    col1, col2, col3 = container.columns(3)

    spd = col1.number_input("Current Speed",min_value=1,value=60, key=6)
    spd_lim = col1.number_input("Speed Limit", min_value=1,value=60, key=7)
    
    dist = col2.number_input("Current Distance", min_value=1,value=40, key=8)
    stop_dist = col2.number_input("Braking Distance",min_value=1,value=50, key=9)

    return{
        "spd": spd,
        "spd_lim":spd_lim,
        "dist": dist,
        "stop_dist": stop_dist
    }
intro = st.container(border=True)
model = st.container(border=True)
results = st.container(border=True)


intro.write("#### About")
intro.write("Placeholder introduction here")
intro.write("Placeholder model explanation here")

model.write("#### Try it")
inputs = render_model_inputs(model)
model.divider()
inputs.update(render_even_more_inputs(model))

if model.button("Go"):
    p_fatal, weigh_factor, riskscore = Predict(**inputs)
    model.write(f"Fatality probability: {p_fatal:.1%}")
    model.write(f"Factor:  {weigh_factor:.3f}")
    model.write(f"Weighted risk score: {riskscore:.3f}")

results.write("#### Performance")
results.write("##### Fatality model")
results.write("The fatality model had moderate performance in overall predictions, but had poor performance in detecting fatalities.")
df = pd.DataFrame(
    [
        {"result": "non-injury", "precision": 0.65, "recall": 0.60, "f1-score": 0.63, "support": 21112},
        {"result": "injury", "precision": 0.66, "recall": 0.70, "f1-score": 0.68, "support": 23574},
        {"result": "fatality", "precision": 0.08, "recall": 0.22, "f1-score": 0.12, "support": 232},
    ]
)
results.dataframe(df, width="stretch")

fpr, tpr, roc_auc, precision, recall, pr_auc, baseline = get_curve_data("outputs/catboost_preds.csv")

left, right = results.columns(2)

with left.card("PR curve", caption=f"AUC: {pr_auc:.3f}"):
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name="Model", line=dict(color="#008060", width=2)))
    fig_pr.add_trace(go.Scatter(x=[0, 1], y=[baseline, baseline], mode="lines", name="Baseline", line=dict(color="gray", dash="dash")))
    fig_pr.update_layout(
        xaxis_title="Recall",
        yaxis_title="Precision",
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        showlegend=False
    )
    st.plotly_chart(fig_pr, use_container_width=True)

with right.card("ROC curve", caption=f"AUC: {roc_auc:.3f}"):
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model", line=dict(color="#FF7000", width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="gray", dash="dash")))
    fig_roc.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        showlegend=False
    )
    st.plotly_chart(fig_roc, use_container_width=True)
results.write("##### Risk model?")
results.write("""The risk model combines multiple independent systems; as such, traditional metrics for accuracy do not apply.


Further studies should explore simulated or real-world trials to evaluate and tune the risk model.""")
