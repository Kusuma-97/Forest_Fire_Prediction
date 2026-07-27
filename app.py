import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Forest Fire Prediction System",
    page_icon="🔥",
    layout="wide",
)

# ── Dark-ish theme tweaks ───────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fixed top padding & tab alignment so top tabs are completely visible */
    .block-container { 
        padding-top: 3.5rem !important; 
    }
    button[data-baseweb="tab"] {
        padding: 8px 16px !important;
    }
    
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #2e3250;
        text-align: center;
    }
    .metric-card .val { font-size: 2rem; font-weight: 800; }
    .metric-card .lbl { font-size: 0.75rem; color: #9094b0; margin-top: 2px; }
    .risk-low    { background:#003d2a; color:#00c896; border:1px solid #00c896;
                   padding:10px 20px; border-radius:8px; font-weight:700; }
    .risk-moderate{ background:#3d3000; color:#ffd600; border:1px solid #ffd600;
                   padding:10px 20px; border-radius:8px; font-weight:700; }
    .risk-high   { background:#3d0000; color:#ff4444; border:1px solid #ff4444;
                   padding:10px 20px; border-radius:8px; font-weight:700; }
</style>
""", unsafe_allow_html=True)

# ── Data loader ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("forestfires.csv")
    df["fire"] = (df["area"] > 0).astype(int)
    return df

df = load_data()

NUM_FEATURES = ["FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]
CAT_FEATURES = ["month", "day"]
MONTHS = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
DAYS   = ["mon","tue","wed","thu","fri","sat","sun"]

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔥 Forest Fire\nPrediction System")
    st.caption("ML-Powered Risk Analysis")
    st.divider()

    st.subheader("⚙️ Model Configuration")
    n_estimators = st.slider("Number of Decision Trees", min_value=10, max_value=200,
                             value=100, step=10)

    st.divider()
    st.subheader("📂 Dataset Statistics")
    st.metric("Total Records",  len(df))
    st.metric("Features",       df.shape[1] - 1)
    st.metric("Fire Events 🔴", int(df["fire"].sum()))
    st.metric("No Fire 🟢",     int((df["fire"] == 0).sum()))
    st.divider()
    st.caption("📍 Montesinho Natural Park, Portugal\n🤖 Algorithm: Random Forest\n📅 UCI ML Repository")

# ── Build / cache pipeline ──────────────────────────────────────────────────────
@st.cache_resource
def build_pipeline(n_est):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              categories=[MONTHS, DAYS]), CAT_FEATURES),
    ])
    clf = RandomForestClassifier(n_estimators=n_est, random_state=42)
    pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["fire"]
    pipe.fit(X, y)
    return pipe

pipeline = build_pipeline(n_estimators)

# ── Tabs ────────────────────────────────────────────────────────────────────────
tab_pred, tab_explore, tab_insights = st.tabs([
    "🔮 Prediction",
    "📊 Data Exploration",
    "🧠 Model Insights",
])

# ══════════════════════════════════════════════════════════════════════════════════
# TAB 1 – PREDICTION
# ══════════════════════════════════════════════════════════════════════════════════
with tab_pred:
    st.header("🔮 Forest Fire Risk Prediction")
    st.caption("Enter environmental conditions to estimate the probability of a forest fire.")

    col_form, col_result = st.columns([1.1, 0.9], gap="large")

    with col_form:
        st.subheader("🌡️ Weather Conditions")
        c1, c2 = st.columns(2)
        with c1:
            temp = st.number_input("Temperature (°C)",  min_value=0.0,  max_value=50.0,  value=22.0, step=1.0)
            wind = st.number_input("Wind Speed (km/h)", min_value=0.0,  max_value=20.0,  value=4.0,  step=1.0)
        with c2:
            rh   = st.number_input("Relative Humidity (%)", min_value=0,    max_value=100,   value=40,   step=1)
            rain = st.number_input("Rainfall (mm)",         min_value=0.0,  max_value=10.0,  value=0.0,  step=1.0)

        st.subheader("🌲 FWI System Indices")
        c3, c4 = st.columns(2)
        with c3:
            ffmc = st.number_input("FFMC – Fine Fuel Moisture Code", min_value=0.0,  max_value=101.0, value=90.5, step=1.0)
            dc   = st.number_input("DC – Drought Code",              min_value=0.0,  max_value=1000.0,value=550.0,step=1.0)
        with c4:
            dmc  = st.number_input("DMC – Duff Moisture Code",       min_value=0.0,  max_value=400.0, value=110.0,step=1.0)
            isi  = st.number_input("ISI – Initial Spread Index",      min_value=0.0,  max_value=60.0,  value=9.0,  step=1.0)

        st.subheader("📅 Temporal Factors")
        c5, c6 = st.columns(2)
        with c5:
            month = st.selectbox("Month", options=MONTHS,
                                 format_func=lambda m: m.capitalize(), index=7)
        with c6:
            day   = st.selectbox("Day of Week", options=DAYS,
                                 format_func=lambda d: d.capitalize(), index=4)

        predict_btn = st.button("🔥 Predict Fire Risk", use_container_width=True, type="primary")

    # ── Result column ────────────────────────────────────────────────────────────
    with col_result:
        st.subheader("📊 Prediction Result")

        if predict_btn:
            input_df = pd.DataFrame([{
                "FFMC": ffmc, "DMC": dmc, "DC": dc, "ISI": isi,
                "temp": temp, "RH": rh, "wind": wind, "rain": rain,
                "month": month, "day": day,
            }])

            prob = pipeline.predict_proba(input_df)[0][1]
            pct  = round(prob * 100, 1)

            # Probability gauge
            st.metric("Fire Occurrence Probability", f"{pct}%")
            st.progress(prob)

            # Risk level
            if pct < 40:
                level, css, icon, msg = (
                    "Low Risk", "risk-low", "✅",
                    "Environmental conditions are relatively safe. Continue standard monitoring procedures."
                )
                st.success(f"**{icon} {level}** — {msg}")
            elif pct < 70:
                level, css, icon, msg = (
                    "Moderate Risk", "risk-moderate", "⚠️",
                    "Some fire risk present. Alert local patrols and limit ignition activities."
                )
                st.warning(f"**{icon} {level}** — {msg}")
            else:
                level, css, icon, msg = (
                    "High Risk", "risk-high", "🚨",
                    "DANGEROUS conditions! Deploy fire watch teams and prepare firefighting resources immediately."
                )
                st.error(f"**{icon} {level}** — {msg}")

            st.divider()

            # Input summary
            st.caption("**Input Summary**")
            summary_cols = st.columns(4)
            pairs = [("🌡️ Temp", f"{temp}°C"), ("💧 RH", f"{rh}%"),
                     ("💨 Wind", f"{wind} km/h"), ("🌧️ Rain", f"{rain} mm"),
                     ("🔥 FFMC", ffmc), ("🌿 DMC", dmc),
                     ("🏜️ DC", dc),  ("📊 ISI", isi)]
            for i, (lbl, val) in enumerate(pairs):
                summary_cols[i % 4].metric(lbl, val)

            # Risk factors
            st.divider()
            st.caption("**Contributing Risk Factors**")
            if temp > 25:
                st.markdown(f"🔴 **High temperature ({temp}°C)** — dries vegetation, raises risk significantly.")
            elif temp > 18:
                st.markdown(f"🟡 **Moderate temperature ({temp}°C)** — contributes to fire conditions.")
            else:
                st.markdown(f"🟢 **Low temperature ({temp}°C)** — helps suppress ignition risk.")

            if rh < 30:
                st.markdown(f"🔴 **Very low humidity ({rh}%)** — extremely dry conditions.")
            elif rh < 50:
                st.markdown(f"🟡 **Low humidity ({rh}%)** — dry conditions support ignition.")
            else:
                st.markdown(f"🟢 **Adequate humidity ({rh}%)** — moisture reduces fire spread.")

            if ffmc > 92:
                st.markdown(f"🔴 **High FFMC ({ffmc})** — fine fuels are very dry.")
            if rain == 0:
                st.markdown("🟡 **No rainfall** — vegetation able to dry out.")
            if month in ["aug", "sep"]:
                st.markdown(f"🔴 **{month.capitalize()}** is a peak fire month in Montesinho Park.")

        else:
            st.info("👈 Fill in the parameters on the left and click **Predict Fire Risk**.")

# ══════════════════════════════════════════════════════════════════════════════════
# TAB 2 – DATA EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════════
with tab_explore:
    st.header("📊 Dataset Exploration")
    st.caption("Montesinho Natural Park forest fire dataset — 517 records, 13 features.")

    # Top metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", len(df))
    m2.metric("Fire Events 🔴", int(df["fire"].sum()))
    m3.metric("No Fire 🟢", int((df["fire"] == 0).sum()))
    m4.metric("Fire Rate", f"{df['fire'].mean()*100:.1f}%")

    st.divider()

    # Fire occurrence distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("🔥 Fire Occurrences by Month")
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#1e2130")
        ax.set_facecolor("#1e2130")
        month_order = MONTHS
        sns.countplot(data=df, x="month", hue="fire", order=month_order, ax=ax,
                      palette={0: "#00c896", 1: "#ff4444"})
        ax.set_xlabel("Month", color="#9094b0")
        ax.set_ylabel("Count", color="#9094b0")
        ax.tick_params(colors="#9094b0")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3250")
        legend = ax.get_legend()
        if legend:
            legend.set_title("Fire", prop={"size": 9})
            legend.get_title().set_color("#9094b0")
            for text in legend.get_texts():
                text.set_color("#9094b0")
                text.set_text("No Fire" if text.get_text() == "0" else "Fire")
            legend.get_frame().set_facecolor("#252840")
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("📅 Fire Occurrences by Day")
        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#1e2130")
        ax.set_facecolor("#1e2130")
        sns.countplot(data=df, x="day", hue="fire", order=DAYS, ax=ax,
                      palette={0: "#00c896", 1: "#ff4444"})
        ax.set_xlabel("Day", color="#9094b0")
        ax.set_ylabel("Count", color="#9094b0")
        ax.tick_params(colors="#9094b0")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3250")
        legend = ax.get_legend()
        if legend:
            legend.set_title("Fire", prop={"size": 9})
            legend.get_title().set_color("#9094b0")
            for text in legend.get_texts():
                text.set_color("#9094b0")
                text.set_text("No Fire" if text.get_text() == "0" else "Fire")
            legend.get_frame().set_facecolor("#252840")
        st.pyplot(fig)
        plt.close()

    st.divider()

    # Numerical distributions
    st.subheader("📈 Feature Distributions")
    feat_cols = st.columns(4)
    plot_features = ["temp", "RH", "wind", "FFMC", "DMC", "DC", "ISI", "rain"]
    colors_list   = ["#ff6b35","#4fa3ff","#00c896","#ffd600","#a855f7","#ff4444","#33d4aa","#ff9500"]

    for i, (feat, color) in enumerate(zip(plot_features, colors_list)):
        with feat_cols[i % 4]:
            fig, ax = plt.subplots(figsize=(3, 2.2))
            fig.patch.set_facecolor("#1e2130")
            ax.set_facecolor("#1e2130")
            ax.hist(df[feat], bins=15, color=color, alpha=0.8, edgecolor="#1e2130")
            ax.set_title(feat, color="#e8eaf6", fontsize=9, fontweight="bold")
            ax.tick_params(colors="#9094b0", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#2e3250")
            st.pyplot(fig)
            plt.close()

    st.divider()

    # Dataset preview
    st.subheader("🗃️ Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True, height=300)

# ══════════════════════════════════════════════════════════════════════════════════
# TAB 3 – MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.header("🧠 Model Insights")
    st.caption(f"Random Forest Classifier · {n_estimators} trees · 27 features after encoding")

    # Model metrics
    from sklearn.model_selection import cross_val_score
    X_full = df[NUM_FEATURES + CAT_FEATURES]
    y_full = df["fire"]

    @st.cache_data
    def get_cv_score(n_est):
        pre = ColumnTransformer([
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore",
                                  categories=[MONTHS, DAYS]), CAT_FEATURES),
        ])
        clf = RandomForestClassifier(n_estimators=n_est, random_state=42)
        pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
        scores = cross_val_score(pipe, X_full, y_full, cv=5, scoring="accuracy")
        return scores.mean(), scores.std()

    with st.spinner("Computing cross-validation score…"):
        cv_mean, cv_std = get_cv_score(n_estimators)

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("CV Accuracy (5-fold)", f"{cv_mean*100:.1f}%", f"±{cv_std*100:.1f}%")
    i2.metric("Training Accuracy",    f"{pipeline.score(X_full, y_full)*100:.1f}%")
    i3.metric("Trees",                n_estimators)
    i4.metric("Features",             "27 (encoded)")

    st.divider()

    col_imp, col_desc = st.columns([1.2, 0.8], gap="large")

    with col_imp:
        st.subheader("🏆 Feature Importance")

        # Extract feature names after encoding
        enc   = pipeline.named_steps["preprocessor"]
        ohe   = enc.named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(CAT_FEATURES))
        all_names = NUM_FEATURES + cat_names

        importances = pipeline.named_steps["classifier"].feature_importances_
        imp_df = (
            pd.DataFrame({"Feature": all_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(15)
            .reset_index(drop=True)
        )

        fig, ax = plt.subplots(figsize=(7, 6))
        fig.patch.set_facecolor("#1e2130")
        ax.set_facecolor("#1e2130")
        colors = plt.cm.YlOrRd(np.linspace(0.4, 0.95, len(imp_df)))[::-1]
        bars = ax.barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1],
                       color=colors, edgecolor="#1e2130")
        ax.set_xlabel("Importance Score", color="#9094b0")
        ax.tick_params(colors="#e8eaf6", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3250")
        # Value labels
        for bar, val in zip(bars, imp_df["Importance"][::-1]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", color="#9094b0", fontsize=8)
        st.pyplot(fig)
        plt.close()

    with col_desc:
        st.subheader("📖 Feature Guide")
        features_info = {
            "temp":     ("🌡️", "Temperature",        "Most influential. Higher temps dry vegetation and dramatically increase risk."),
            "FFMC":     ("🔥", "Fine Fuel Moisture",  "Moisture of litter & fine fuels. High = very dry = high ignition risk."),
            "ISI":      ("💨", "Initial Spread Index","Combines wind + FFMC. Estimates fire spread rate."),
            "DC":       ("🏜️", "Drought Code",         "Deep-layer soil moisture. High = prolonged drought conditions."),
            "DMC":      ("🌿", "Duff Moisture Code",  "Moisture in organic layers. Affects fire depth and intensity."),
            "RH":       ("💧", "Relative Humidity",   "Lower humidity = faster fuel drying = higher risk."),
            "wind":     ("🌬️", "Wind Speed",           "Spreads fire and dries fuels. Higher = more dangerous."),
            "rain":     ("🌧️", "Rainfall",             "Wets fuels and suppresses ignition."),
        }
        for key, (icon, name, desc) in features_info.items():
            with st.expander(f"{icon} {name} (`{key}`)"):
                st.write(desc)
                val_mean = df[key].mean()
                val_std  = df[key].std()
                st.caption(f"Mean: {val_mean:.2f}  |  Std: {val_std:.2f}  |  Range: {df[key].min():.1f} – {df[key].max():.1f}")

    st.divider()

    # Pipeline diagram
    st.subheader("🔬 ML Pipeline")
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    steps = [
        ("📥", "Raw Data",          "517 × 13"),
        ("⚖️", "StandardScaler",    "8 num features"),
        ("🔢", "OneHotEncoder",     "month + day"),
        ("🔗", "ColumnTransformer", "27 features"),
        ("🌲", "Random Forest",     f"{n_estimators} trees"),
        ("🎯", "Prediction",        "Fire / No Fire"),
    ]
    for col, (icon, name, sub) in zip([p1,p2,p3,p4,p5,p6], steps):
        col.markdown(
            f"<div style='background:#252840;border:1px solid #2e3250;border-radius:8px;"
            f"padding:12px;text-align:center;font-size:12px;'>"
            f"<div style='font-size:22px'>{icon}</div>"
            f"<strong>{name}</strong><br>"
            f"<span style='color:#9094b0;font-size:11px'>{sub}</span></div>",
            unsafe_allow_html=True
        )