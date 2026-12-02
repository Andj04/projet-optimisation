"""Fonctions d'affichage partagées par les pages de l'application Streamlit."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from outils import (TAILLES, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif)

INSTANCES = {"Énoncé (10 clients)": None, **{f"{n} clients": n for n in TAILLES}}

# Palette catégorielle (ordre fixe, validé daltonisme) ; au-delà de 8 tournées,
# on ne recycle pas les couleurs : une tournée est mise en évidence, les autres en gris.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#b0b0b0"
ENCRE = "#666666"


@st.cache_data
def charger(n):
    coords, p = charger_instance(n)
    return coords, p, calculer_distances(coords)


def choisir_instance(cle=""):
    """Widgets de la barre latérale : instance + autonomie B."""
    nom = st.selectbox("Instance", list(INSTANCES), index=0, key=f"inst{cle}")
    n = INSTANCES[nom]
    B = st.number_input("Autonomie B", min_value=1.0, step=50.0 if n else 10.0,
                        value=2400.0 if n else 180.0, key=f"B{cle}_{nom}")
    return nom, n, B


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


def figure_tournees(coords, p, D, tournees, titre, en_avant=None, couleur=None, hauteur=620):
    """Carte interactive : survol = client, priorité, étape ; clic légende = masquer.
    `couleur` : impose la couleur quand il n'y a qu'une tournée."""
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
            trait = SERIES[0] if k == en_avant else GRIS
            epaisseur = 3 if k == en_avant else 1
        else:
            trait = couleur if (couleur and len(tournees) == 1) else SERIES[k]
            epaisseur = 2
        nom = f"Tournée {k + 1}"
        info = (f"{nom} : gain {fonction_objectif(t, p):.0f}, "
                f"distance {distance_tournee(t, D):.0f}, {len(t)} clients")
        fig.add_trace(go.Scatter(x=coords[tour, 0], y=coords[tour, 1], mode="lines",
                                 line=dict(color=trait, width=epaisseur),
                                 name=nom, legendgroup=nom, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=coords[t, 0], y=coords[t, 1], mode="markers", legendgroup=nom,
            showlegend=False, marker=dict(size=9, color=trait, line=dict(color="white", width=1)),
            customdata=np.column_stack([t, p[t], np.arange(1, len(t) + 1)]),
            hovertemplate="Client %{customdata[0]:.0f}<br>Priorité %{customdata[1]:.0f}<br>"
                          "Étape %{customdata[2]:.0f}<extra>" + info + "</extra>"))
    fig.add_trace(trace_depot(coords))
    return mise_en_page(fig, titre, hauteur)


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


