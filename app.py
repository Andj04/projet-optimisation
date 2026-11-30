"""Interface de visualisation interactive.  Lancer avec :  streamlit run app.py"""
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import (TAILLES, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif)
from glouton import (glouton_strategie1, glouton_strategie2,
                     glouton_multi_tournees, glouton_multi_tournees_s2)

# nom affiché -> (fonction une tournée, fonction tout servir)
METHODES = {
    "S1 - priorité / distance": (glouton_strategie1, glouton_multi_tournees),
    "S2 - gain marginal": (glouton_strategie2, glouton_multi_tournees_s2),
}
INSTANCES = {"Énoncé (10 clients)": None, **{f"{n} clients": n for n in TAILLES}}

# Palette catégorielle (ordre fixe, validé daltonisme) ; au-delà de 8 tournées,
# on ne recycle pas les couleurs : une tournée est mise en évidence, les autres en gris.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#b0b0b0"
ENCRE = "#666666"
COULEUR_METHODE = dict(zip(METHODES, SERIES))

st.set_page_config(page_title="Livraison par drone", layout="wide")
st.title("Optimisation d'une mission de livraison par drone")


# ---------------------------------------------------------------- calculs (en cache)
@st.cache_data
def charger(n):
    coords, p = charger_instance(n)
    return coords, p, calculer_distances(coords)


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


# ---------------------------------------------------------------- figures
def mise_en_page(fig, titre, hauteur=620):
    fig.update_layout(title=titre, height=hauteur, hovermode="closest",
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(itemclick="toggle", itemdoubleclick="toggleothers"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def trace_depot(coords):
    return go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="markers", name="Dépôt",
                      marker=dict(symbol="star", size=20, color=ENCRE,
                                  line=dict(color="white", width=2)),
                      hovertemplate="Dépôt<extra></extra>")


def trace_clients(coords, p, ids, nom, couleur, taille=7):
    ids = list(ids)
    return go.Scatter(x=coords[ids, 0], y=coords[ids, 1], mode="markers", name=nom,
                      marker=dict(size=taille, color=couleur),
                      customdata=np.column_stack([ids, p[ids]]) if ids else None,
                      hovertemplate="Client %{customdata[0]:.0f}<br>"
                                    "Priorité %{customdata[1]:.0f}<extra>" + nom + "</extra>")


def figure_tournees(coords, p, D, tournees, titre, en_avant=None):
    """Carte interactive : survol = client, priorité, étape ; clic légende = masquer."""
    fig = go.Figure()
    servis = {i for t in tournees for i in t}
    reste = [i for i in range(1, len(coords)) if i not in servis]
    if reste:
        fig.add_trace(trace_clients(coords, p, reste, "Non servis", GRIS, 6))

    beaucoup = len(tournees) > len(SERIES)
    ordre = list(range(len(tournees)))
    if beaucoup and en_avant is not None:   # la tournée mise en évidence au premier plan
        ordre = [k for k in ordre if k != en_avant] + [en_avant]

    for k in ordre:
        t = tournees[k]
        tour = [0] + t + [0]
        if beaucoup:
            couleur = SERIES[0] if k == en_avant else GRIS
            epaisseur = 3 if k == en_avant else 1
        else:
            couleur, epaisseur = SERIES[k], 2
        nom = f"Tournée {k + 1}"
        info = (f"{nom} : gain {fonction_objectif(t, p):.0f}, "
                f"distance {distance_tournee(t, D):.0f}, {len(t)} clients")
        fig.add_trace(go.Scatter(x=coords[tour, 0], y=coords[tour, 1], mode="lines",
                                 line=dict(color=couleur, width=epaisseur),
                                 name=nom, legendgroup=nom, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=coords[t, 0], y=coords[t, 1], mode="markers", legendgroup=nom,
            showlegend=False, marker=dict(size=9, color=couleur, line=dict(color="white", width=1)),
            customdata=np.column_stack([t, p[t], np.arange(1, len(t) + 1)]),
            hovertemplate="Client %{customdata[0]:.0f}<br>Priorité %{customdata[1]:.0f}<br>"
                          "Étape %{customdata[2]:.0f}<extra>" + info + "</extra>"))
    fig.add_trace(trace_depot(coords))
    return mise_en_page(fig, titre)


def figure_animation(coords, p, D, tournees, titre, max_images=150):
    """Le drone parcourt ses tournées ; bouton Lecture + curseur."""
    chemin = [0]
    for t in tournees:
        chemin += t + [0]
    chemin = np.array(chemin)
    dist_cum = np.concatenate([[0], np.cumsum(D[chemin[:-1], chemin[1:]])])
    gain_cum = np.cumsum(p[chemin])
    num_tournee = np.cumsum(chemin == 0) - 1          # tournée en cours à chaque étape
    num_tournee[-1] = num_tournee[-2]

    pas = max(1, len(chemin) // max_images)
    etapes = list(range(1, len(chemin) + 1, pas))
    if etapes[-1] != len(chemin):
        etapes.append(len(chemin))

    def legende(k):
        return (f"{titre} - tournée {min(num_tournee[k - 1] + 1, len(tournees))}/{len(tournees)}"
                f" - distance {dist_cum[k - 1]:.0f} - gain {gain_cum[k - 1]:.0f}")

    def donnees(k):
        x, y = coords[chemin[:k], 0], coords[chemin[:k], 1]
        return [go.Scatter(x=x, y=y), go.Scatter(x=[x[-1]], y=[y[-1]])]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=coords[1:, 0], y=coords[1:, 1], mode="markers",
                             name="Clients", marker=dict(size=6, color=GRIS),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="lines+markers",
                             name="Trajet", line=dict(color=SERIES[0], width=2),
                             marker=dict(size=6, color=SERIES[0]), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="markers",
                             name="Drone", marker=dict(symbol="triangle-up", size=16,
                                                       color=SERIES[1],
                                                       line=dict(color="white", width=1.5)),
                             hoverinfo="skip"))
    fig.add_trace(trace_depot(coords))

    fig.frames = [go.Frame(data=donnees(k), traces=[1, 2], name=str(k),
                           layout=go.Layout(title_text=legende(k))) for k in etapes]
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.06, xanchor="left",
                          buttons=[
                              dict(label="▶ Lecture", method="animate",
                                   args=[None, dict(frame=dict(duration=80, redraw=False),
                                                    transition=dict(duration=0),
                                                    fromcurrent=True)]),
                              dict(label="⏸ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                      mode="immediate")])])],
        sliders=[dict(x=0.18, y=-0.02, len=0.82, currentvalue=dict(visible=False),
                      steps=[dict(method="animate", label="",
                                  args=[[str(k)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=False))])
                             for k in etapes])])
    # cadre fixe pour que le zoom ne bouge pas pendant l'animation
    marge = 0.05 * (coords.max() - coords.min())
    fig.update_xaxes(range=[coords[:, 0].min() - marge, coords[:, 0].max() + marge])
    fig.update_yaxes(range=[coords[:, 1].min() - marge, coords[:, 1].max() + marge])
    return mise_en_page(fig, legende(1), hauteur=680)


def figure_instance(coords, p, titre):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=coords[1:, 0], y=coords[1:, 1], mode="markers", name="Clients",
        marker=dict(size=9, color=p[1:], colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]],
                    colorbar=dict(title="Priorité"), line=dict(color="white", width=0.5)),
        customdata=np.column_stack([np.arange(1, len(coords)), p[1:]]),
        hovertemplate="Client %{customdata[0]:.0f}<br>Priorité %{customdata[1]:.0f}<extra></extra>"))
    fig.add_trace(trace_depot(coords))
    fig.update_layout(showlegend=False)
    return mise_en_page(fig, titre)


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
