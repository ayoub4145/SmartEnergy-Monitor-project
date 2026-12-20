"""Dashboard Streamlit de SmartEnergy Monitor.

Lancement : streamlit run dashboard/app.py
(l'API doit tourner : uvicorn backend.main:app)
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.api_client import DEFAULT_API_URL, ApiClient, ApiError  # noqa: E402

# Couleurs : bleu pour la consommation, rouge + marqueur « x » pour les anomalies
# (l'identité ne repose jamais sur la couleur seule), gris pour les seuils.
COLOR_SERIES = "#257de0"
COLOR_ANOMALY = "#ec4647"
COLOR_NEUTRAL = "#8a8a8a"
SPLIT_COLORS = {"validation": "#257de0", "test": "#f47230", "production": "#00b894"}

FEATURES = [
    "AVG_ACTIVE_POWER",
    "MAX_ACTIVE_POWER",
    "MIN_ACTIVE_POWER",
    "STD_ACTIVE_POWER",
    "AVG_REACTIVE_POWER",
    "AVG_VOLTAGE",
    "AVG_INTENSITY",
    "AVG_SUB_METERING_1",
    "AVG_SUB_METERING_2",
    "AVG_SUB_METERING_3",
]

# Valeurs proches d'une fenêtre « normale » du dataset UCI.
DEFAULT_OBSERVATION = {
    "AVG_ACTIVE_POWER": 1.10,
    "MAX_ACTIVE_POWER": 1.40,
    "MIN_ACTIVE_POWER": 0.90,
    "STD_ACTIVE_POWER": 0.15,
    "AVG_REACTIVE_POWER": 0.12,
    "AVG_VOLTAGE": 240.8,
    "AVG_INTENSITY": 4.6,
    "AVG_SUB_METERING_1": 1.1,
    "AVG_SUB_METERING_2": 1.3,
    "AVG_SUB_METERING_3": 6.4,
}

LABELS = {
    "AVG_ACTIVE_POWER": "Puissance active moy. (kW)",
    "MAX_ACTIVE_POWER": "Puissance active max (kW)",
    "MIN_ACTIVE_POWER": "Puissance active min (kW)",
    "STD_ACTIVE_POWER": "Écart-type puissance (kW)",
    "AVG_REACTIVE_POWER": "Puissance réactive moy. (kW)",
    "AVG_VOLTAGE": "Tension moy. (V)",
    "AVG_INTENSITY": "Intensité moy. (A)",
    "AVG_SUB_METERING_1": "Sous-compteur 1 : cuisine (Wh)",
    "AVG_SUB_METERING_2": "Sous-compteur 2 : buanderie (Wh)",
    "AVG_SUB_METERING_3": "Sous-compteur 3 : chauffe-eau / clim (Wh)",
    "WINDOW_START": "Date",
    "ANOMALY_SCORE": "Score d'anomalie",
}

st.set_page_config(page_title="SmartEnergy Monitor", page_icon="⚡", layout="wide")


# --- accès API (mis en cache) ----------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def fetch(api_url: str, path: str, date_columns: tuple[str, ...] = (), **params) -> pd.DataFrame:
    return ApiClient(api_url).get_frame(path, date_columns=date_columns, **params)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_json(api_url: str, path: str, **params):
    return ApiClient(api_url).get(path, **params)


def safe(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except ApiError as exc:
        st.error(str(exc))
        return None


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


# --- barre latérale ----------------------------------------------------------

with st.sidebar:
    st.title("⚡ SmartEnergy Monitor")
    api_url = st.text_input("URL de l'API", DEFAULT_API_URL)

    if st.button("Rafraîchir les données"):
        st.cache_data.clear()

    health = safe(ApiClient(api_url).get, "/health")
    if health:
        if health["model_loaded"]:
            st.success("API connectée, modèle chargé")
        else:
            st.warning(f"API connectée, modèle non chargé : {health.get('model_error')}")

    st.divider()
    st.subheader("Période")
    # Le dataset UCI couvre décembre 2006 à novembre 2010 ;
    # les résultats du modèle couvrent sept. 2009 à nov. 2010.
    start_day = st.date_input("Début", date(2010, 10, 1), min_value=date(2006, 12, 16))
    end_day = st.date_input("Fin", date(2010, 11, 26), min_value=date(2006, 12, 16))
    granularity = st.selectbox(
        "Granularité de la consommation",
        ["hour", "10min", "day"],
        format_func={"10min": "10 minutes", "hour": "Heure", "day": "Jour"}.get,
    )
    split = st.selectbox(
        "Jeu de résultats",
        [None, "validation", "test", "production"],
        format_func=lambda s: "Tous" if s is None else s,
    )

start = datetime.combine(start_day, time.min).isoformat()
end = datetime.combine(end_day, time.max).isoformat()

if start_day > end_day:
    st.error("La date de début doit précéder la date de fin.")
    st.stop()

tab_overview, tab_anomalies, tab_model, tab_predict = st.tabs(
    ["Vue d'ensemble", "Anomalies", "Modèle", "Prédiction"]
)

# --- 1. Vue d'ensemble -------------------------------------------------------

with tab_overview:
    consumption = safe(
        fetch, api_url, "/consumption", ("WINDOW_START",),
        start=start, end=end, granularity=granularity, limit=50000,
    )
    anomalies = safe(
        fetch, api_url, "/anomalies", ("WINDOW_START",),
        start=start, end=end, data_split=split, only_anomalies=True, limit=50000,
    )
    summary = safe(fetch, api_url, "/anomalies/summary")
    manifest = safe(fetch_json, api_url, "/model/info")

    # Indicateurs clés
    c1, c2, c3, c4, c5 = st.columns(5)
    if consumption is not None and not consumption.empty:
        c1.metric("Puissance moyenne", f"{consumption['AVG_ACTIVE_POWER'].mean():.2f} kW")
        c2.metric("Pic de puissance", f"{consumption['MAX_ACTIVE_POWER'].max():.2f} kW")
    if anomalies is not None:
        c3.metric("Anomalies sur la période", f"{len(anomalies):,}".replace(",", " "))
    if summary is not None and not summary.empty:
        scope = summary if split is None else summary[summary["DATA_SPLIT"] == split]
        if not scope.empty:
            rate = scope["ANOMALIES"].sum() / scope["OBSERVATIONS"].sum()
            c4.metric("Taux d'alerte global", f"{rate:.2%}")
    if manifest:
        c5.metric("Modèle", f"{manifest['model_name'].upper()} v{manifest['model_version']}")

    st.subheader("Consommation et anomalies détectées")
    if consumption is None or consumption.empty:
        st.info("Aucune donnée de consommation sur cette période.")
    else:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=consumption["WINDOW_START"],
                y=consumption["AVG_ACTIVE_POWER"],
                mode="lines",
                name="Puissance active moyenne",
                line=dict(color=COLOR_SERIES, width=2),
                hovertemplate="%{y:.2f} kW",
            )
        )
        if anomalies is not None and not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies["WINDOW_START"],
                    y=anomalies["AVG_ACTIVE_POWER"],
                    mode="markers",
                    name="Anomalie (fenêtre de 10 min)",
                    marker=dict(color=COLOR_ANOMALY, size=9, symbol="x"),
                    customdata=anomalies[["ANOMALY_SCORE"]],
                    hovertemplate="%{y:.2f} kW · score %{customdata[0]:.2f}",
                )
            )
        fig.update_yaxes(title="kW")
        st.plotly_chart(style(fig, 430), width="stretch")
        if granularity != "10min":
            st.caption(
                "La courbe est agrégée ; les anomalies sont placées à leur fenêtre "
                "de 10 minutes avec leur propre puissance moyenne."
            )

    st.subheader("Répartition par sous-compteur")
    if consumption is not None and not consumption.empty:
        sub = consumption[["AVG_SUB_METERING_1", "AVG_SUB_METERING_2", "AVG_SUB_METERING_3"]].mean()
        sub_df = pd.DataFrame({"Poste": [LABELS[c] for c in sub.index], "Wh": sub.values})
        fig = px.bar(sub_df, x="Wh", y="Poste", orientation="h", text_auto=".2f")
        fig.update_traces(marker_color=COLOR_SERIES)
        fig.update_layout(yaxis_title=None)
        st.plotly_chart(style(fig, 240), width="stretch")

    with st.expander("Voir les données de consommation"):
        if consumption is not None:
            st.dataframe(consumption, width="stretch", hide_index=True)

# --- 2. Anomalies ------------------------------------------------------------

with tab_anomalies:
    if summary is not None and not summary.empty:
        st.subheader("Synthèse par jeu de résultats")
        st.dataframe(
            summary.assign(ALERT_RATE=lambda d: (d["ALERT_RATE"] * 100).round(2)).rename(
                columns={"ALERT_RATE": "ALERT_RATE (%)"}
            ),
            width="stretch",
            hide_index=True,
        )

    daily = safe(fetch, api_url, "/anomalies/daily", ("DAY",), start=start, end=end)
    st.subheader("Anomalies par jour")
    if daily is None or daily.empty:
        st.info("Aucun résultat de détection sur cette période.")
    else:
        fig = px.bar(daily, x="DAY", y="ANOMALIES", labels={"DAY": "Jour", "ANOMALIES": "Anomalies"})
        fig.update_traces(marker_color=COLOR_ANOMALY, hovertemplate="%{x|%d/%m/%Y} : %{y}")
        st.plotly_chart(style(fig, 300), width="stretch")

    all_results = safe(
        fetch, api_url, "/anomalies", ("WINDOW_START",),
        start=start, end=end, data_split=split, limit=50000,
    )
    if all_results is not None and not all_results.empty:
        left, right = st.columns(2)

        with left:
            st.subheader("Distribution des scores")
            threshold = float(all_results["ANOMALY_THRESHOLD"].iloc[0])
            fig = px.histogram(
                all_results, x="ANOMALY_SCORE", nbins=80, log_y=True,
                labels={"ANOMALY_SCORE": "Score d'anomalie"},
            )
            fig.update_traces(marker_color=COLOR_SERIES)
            fig.add_vline(
                x=threshold, line_dash="dash", line_color=COLOR_NEUTRAL,
                annotation_text=f"Seuil {threshold:.2f}", annotation_position="top right",
            )
            fig.update_layout(yaxis_title="Fenêtres (échelle log)", bargap=0.05)
            st.plotly_chart(style(fig, 340), width="stretch")

        with right:
            st.subheader("Anomalies par heure de la journée")
            flagged = all_results[all_results["IS_ANOMALY"]]
            by_hour = (
                flagged["WINDOW_START"].dt.hour.value_counts().reindex(range(24), fill_value=0)
            )
            fig = px.bar(x=by_hour.index, y=by_hour.values, labels={"x": "Heure", "y": "Anomalies"})
            fig.update_traces(marker_color=COLOR_ANOMALY)
            st.plotly_chart(style(fig, 340), width="stretch")

        st.subheader("Anomalies les plus marquées")
        top = (
            all_results[all_results["IS_ANOMALY"]]
            .sort_values("ANOMALY_SCORE", ascending=False)
            .head(100)
        )
        st.dataframe(top, width="stretch", hide_index=True)
        st.download_button(
            "Télécharger les anomalies (CSV)",
            all_results[all_results["IS_ANOMALY"]].to_csv(index=False).encode("utf-8"),
            file_name="anomalies.csv",
            mime="text/csv",
        )

# --- 3. Modèle ---------------------------------------------------------------

with tab_model:
    if manifest:
        st.subheader(f"Modèle final : {manifest['model_name'].upper()} v{manifest['model_version']}")
        metrics = manifest.get("test_metrics", {})
        cols = st.columns(5)
        for col, (key, label) in zip(
            cols,
            [
                ("precision", "Précision"),
                ("recall", "Rappel"),
                ("f1_score", "F1"),
                ("roc_auc", "ROC AUC"),
                ("average_precision", "Average precision"),
            ],
        ):
            if key in metrics:
                col.metric(label, f"{metrics[key]:.3f}")
        st.caption(
            "Métriques mesurées sur le jeu de test avec anomalies synthétiques injectées "
            f"(seuil calibré {manifest.get('threshold', float('nan')):.3f}, "
            f"taux d'alerte cible {manifest.get('target_alert_rate', 0):.0%})."
        )
        with st.expander("Manifest complet"):
            st.json(manifest)

    runs = safe(fetch, api_url, "/model/experiments", stage="baseline_comparison")
    if runs is not None and not runs.empty:
        st.subheader("Comparaison des approches (MLflow)")
        metric = st.radio(
            "Métrique", ["f1_score", "roc_auc", "precision", "recall", "average_precision"],
            horizontal=True,
        )
        runs = runs.dropna(subset=[metric]).sort_values(metric)
        runs["famille"] = runs["run_name"].str.extract(r"^(isolation_forest|lof|zscore)")[0]
        fig = px.bar(
            runs, x=metric, y="run_name", orientation="h", color="famille",
            color_discrete_map={
                "isolation_forest": "#257de0", "lof": "#f47230", "zscore": "#00b894",
            },
            text_auto=".3f", labels={"run_name": "Run", "famille": "Algorithme"},
        )
        st.plotly_chart(style(fig, 420), width="stretch")
        with st.expander("Tous les runs"):
            st.dataframe(runs, width="stretch", hide_index=True)

# --- 4. Prédiction -----------------------------------------------------------

with tab_predict:
    st.subheader("Tester une fenêtre de 10 minutes")
    st.caption("Saisissez les mesures agrégées d'une fenêtre ; l'API applique le modèle et son seuil calibré.")

    with st.form("predict_form"):
        cols = st.columns(2)
        values = {}
        for i, feature in enumerate(FEATURES):
            values[feature] = cols[i % 2].number_input(
                LABELS[feature], value=DEFAULT_OBSERVATION[feature], format="%.3f"
            )
        submitted = st.form_submit_button("Analyser")

    if submitted:
        result = safe(ApiClient(api_url).predict, [values])
        if result:
            pred = result["predictions"][0]
            if pred["IS_ANOMALY"]:
                st.error(
                    f"⚠️ Anomalie détectée : score {pred['ANOMALY_SCORE']:.3f} "
                    f"> seuil {pred['ANOMALY_THRESHOLD']:.3f}"
                )
            else:
                st.success(
                    f"✅ Comportement normal : score {pred['ANOMALY_SCORE']:.3f} "
                    f"≤ seuil {pred['ANOMALY_THRESHOLD']:.3f}"
                )

    st.divider()
    st.subheader("Analyser un fichier CSV")
    st.caption(f"Colonnes attendues : {', '.join(FEATURES)} (WINDOW_START facultatif).")
    uploaded = st.file_uploader("Fichier CSV", type="csv")
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [f for f in FEATURES if f not in batch.columns]
        if missing:
            st.error(f"Colonnes manquantes : {missing}")
        else:
            columns = FEATURES + (["WINDOW_START"] if "WINDOW_START" in batch.columns else [])
            records = batch[columns].to_dict(orient="records")
            result = safe(ApiClient(api_url).predict, records)
            if result:
                preds = pd.DataFrame(result["predictions"])
                st.metric(
                    "Anomalies détectées",
                    f"{result['n_anomalies']} / {result['n_observations']}",
                )
                st.dataframe(
                    pd.concat([batch.reset_index(drop=True), preds[["ANOMALY_SCORE", "IS_ANOMALY"]]], axis=1),
                    width="stretch",
                    hide_index=True,
                )
