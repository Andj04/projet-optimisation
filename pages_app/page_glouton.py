"""Page Q1 à Q3 : méthodes constructives (gloutons)."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import TAILLES, distance_tournee, fonction_objectif
from glouton import (glouton_strategie1, glouton_strategie2,
                     glouton_multi_tournees, glouton_multi_tournees_s2)
from visualisation import (INSTANCES, SERIES, charger, figure_tournees,
                           figure_animation, figure_instance)

# nom affiché -> (fonction une tournée, fonction tout servir)
METHODES = {
    "S1 - priorité / distance": (glouton_strategie1, glouton_multi_tournees),
    "S2 - gain marginal": (glouton_strategie2, glouton_multi_tournees_s2),
}
COULEUR_METHODE = dict(zip(METHODES, SERIES))

st.header("Méthodes constructives (Q1 à Q3)")


@st.cache_data
def resoudre(n, B, nom, une_tournee):
    coords, p, D = charger(n)
    f_une, f_multi = METHODES[nom]
    t0 = time.perf_counter()
    if une_tournee:
        tournees = [t for t in [f_une(D, p, B)] if t]
    else:
        tournees, _ = f_multi(D, p, B)
    return tournees, time.perf_counter() - t0


@st.cache_data
def balayage_B(n, valeurs_B):
    coords, p, D = charger(n)
    lignes = []
    for B in valeurs_B:
        for nom in METHODES:
            une, _ = resoudre(n, B, nom, True)
            multi, _ = resoudre(n, B, nom, False)
            sol = une[0] if une else []
            lignes.append({
                "B": B, "Méthode": nom,
                "Gain (1 tournée)": fonction_objectif(sol, p),
                "Clients livrés (1 tournée)": len(sol),
                "Tournées pour tout servir": len(multi),
                "Distance totale (tout servir)": sum(distance_tournee(t, D) for t in multi),
            })
    return pd.DataFrame(lignes)


def figure_balayage(df, mesure):
    fig = go.Figure()
    for nom in METHODES:
        d = df[df["Méthode"] == nom]
        fig.add_trace(go.Scatter(x=d["B"], y=d[mesure], mode="lines+markers", name=nom,
                                 line=dict(color=COULEUR_METHODE[nom], width=2),
                                 marker=dict(size=8),
                                 hovertemplate="B = %{x}<br>" + mesure + " : %{y:,.0f}"
                                               "<extra>" + nom + "</extra>"))
    fig.update_layout(title=mesure, height=340, hovermode="x unified",
                      margin=dict(l=10, r=10, t=50, b=10),
                      xaxis_title="Autonomie B", legend=dict(orientation="h", y=-0.25))
    return fig


# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance = st.selectbox("Instance", list(INSTANCES), index=1)
    n = INSTANCES[nom_instance]
    B = st.number_input("Autonomie B", min_value=1.0, step=50.0 if n else 10.0,
                        value=2400.0 if n else 180.0, key=f"B_{nom_instance}")
    mode = st.radio("Mode", ["Une tournée", "Tout servir (plusieurs tournées)"])
    choix = st.multiselect("Méthodes", list(METHODES), default=list(METHODES))

coords, p, D = charger(n)
une_tournee = mode == "Une tournée"

if not choix:
    st.info("Choisis au moins une méthode dans la barre latérale.")
    st.stop()

resultats = {nom: resoudre(n, B, nom, une_tournee) for nom in choix}

# ---------------------------------------------------------------- tableau
lignes = []
for nom, (tournees, temps) in resultats.items():
    dist = sum(distance_tournee(t, D) for t in tournees)
    ligne = {
        "Méthode": nom,
        "Tournées": len(tournees),
        "Clients livrés": f"{sum(len(t) for t in tournees)} / {len(coords) - 1}",
        "Gain total": fonction_objectif([i for t in tournees for i in t], p),
        "Distance totale": round(dist, 1),
        "Temps (ms)": round(temps * 1000, 1),
    }
    if une_tournee:
        ligne["Autonomie restante"] = round(B - dist, 1)
    lignes.append(ligne)
st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

onglet_carte, onglet_anim, onglet_B, onglet_inst = st.tabs(
    ["Tournées", "Animation du parcours", "Influence de B", "Instance"])

# ---------------------------------------------------------------- onglet tournées
with onglet_carte:
    st.caption("Survole un point pour voir le client, sa priorité et son étape. "
               "Molette / sélection pour zoomer, double-clic pour revenir. "
               "Clic sur une tournée dans la légende pour la masquer, double-clic pour l'isoler.")
    colonnes = st.columns(len(resultats))
    for col, (nom, (tournees, _)) in zip(colonnes, resultats.items()):
        with col:
            en_avant = None
            if len(tournees) > len(SERIES):
                en_avant = st.selectbox(f"Tournée mise en évidence ({nom[:2]})",
                                        range(len(tournees)), format_func=lambda k: f"Tournée {k + 1}",
                                        key=f"avant_{nom}")
            st.plotly_chart(figure_tournees(coords, p, D, tournees, nom, en_avant),
                            width="stretch", key=f"carte_{nom}")

# ---------------------------------------------------------------- onglet animation
with onglet_anim:
    nom_anim = st.selectbox("Méthode à animer", choix, key="anim")
    tournees_anim = resultats[nom_anim][0]
    if tournees_anim:
        st.plotly_chart(figure_animation(coords, p, D, tournees_anim, nom_anim),
                        width="stretch", key="animation")
    else:
        st.warning("Aucune tournée réalisable avec cette autonomie.")

# ---------------------------------------------------------------- onglet B
with onglet_B:
    valeurs_B = [120, 150, 180, 210, 240] if n is None else [1800, 2400, 3000, 3600]
    st.caption(f"Les deux stratégies sur {nom_instance} pour B = {valeurs_B}.")
    df = balayage_B(n, tuple(valeurs_B))
    mesures = ["Gain (1 tournée)", "Clients livrés (1 tournée)",
               "Tournées pour tout servir", "Distance totale (tout servir)"]
    for ligne_mesures in (mesures[:2], mesures[2:]):
        for col, m in zip(st.columns(2), ligne_mesures):
            with col:
                st.plotly_chart(figure_balayage(df, m), width="stretch", key=f"bal_{m}")
    with st.expander("Tableau"):
        st.dataframe(df.round(1), hide_index=True, width="stretch")

# ---------------------------------------------------------------- onglet instance
with onglet_inst:
    st.plotly_chart(figure_instance(coords, p, f"{nom_instance} - priorité totale {p.sum():.0f}"),
                    width="stretch", key="instance")
