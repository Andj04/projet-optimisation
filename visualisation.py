"""Fonctions d'affichage partagées par les pages de l'application Streamlit :
style des graphiques, composants d'interface (en-tête, indicateurs, solution)
et cartes des tournées."""
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from outils import (TAILLES, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif, texte_tournee)

INSTANCES = {"Énoncé (10 clients)": None, **{f"{n} clients": n for n in TAILLES}}

# Palette catégorielle (ordre fixe, validé daltonisme) ; au-delà de 8 tournées,
# on ne recycle pas les couleurs : une tournée est mise en évidence, les autres en gris.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#b0b0b0"
ENCRE = "#666666"
TEXTE = "#1e293b"
GRILLE = "#edf1f6"

# Noms courts et couleurs fixes des méthodes (pages de comparaison et accueil).
# Une méthode inconnue (ex. résultats plus récents que le code chargé) garde son nom
# complet et prend une couleur grise, au lieu de provoquer une erreur.
class _AvecDefaut(dict):
    def __init__(self, donnees, defaut=None):
        super().__init__(donnees)
        self.defaut = defaut

    def __missing__(self, cle):
        return cle if self.defaut is None else self.defaut


COURT = {"Glouton S1": "Glouton S1", "Glouton S2": "Glouton S2",
         "Descente - 1re amélioration": "Descente 1re", "Descente - meilleure amélioration":
         "Descente meill.", "Recuit simulé": "Recuit", "Algorithme génétique": "Génétique",
         "Génétique partiel": "Gén. partiel", "Génétique hybride": "Hybride"}
COULEUR_METHODE = _AvecDefaut(zip(COURT, SERIES), GRIS)
COURT = _AvecDefaut(COURT)

# ---------------------------------------------------------------- style des graphiques
pio.templates["drone"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=13, color="#475569"),
    title=dict(font=dict(size=15, color=TEXTE), x=0, xanchor="left", xref="paper"),
    colorway=SERIES, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=GRILLE, zeroline=False, linecolor="#d5dce6", showline=True,
               ticks="", title=dict(font=dict(size=12))),
    yaxis=dict(gridcolor=GRILLE, zeroline=False, linecolor="#d5dce6", ticks="",
               title=dict(font=dict(size=12))),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                bgcolor="rgba(0,0,0,0)", font=dict(size=12)),
    hoverlabel=dict(bgcolor="white", bordercolor="#d5dce6", font=dict(color=TEXTE, size=12)),
    margin=dict(l=10, r=10, t=56, b=10), bargap=0.35,
))
pio.templates.default = "plotly_white+drone"
CONFIG_GRAPHIQUE = {"displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


def afficher(fig, key=None):
    """Affiche une figure Plotly avec le style de l'application."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config=CONFIG_GRAPHIQUE)


def style(fig, titre="", hauteur=360, legende=None, **kw):
    """Mise en forme commune des graphiques (hors cartes)."""
    fig.update_layout(title=titre, height=hauteur, **kw)
    if legende is not None:
        fig.update_layout(showlegend=legende)
    return fig


# ---------------------------------------------------------------- composants d'interface
def entete(titre, description, questions=None):
    """Titre de page, phrase d'explication et (discrètement) les questions du sujet."""
    st.title(titre)
    badge = f" &nbsp;:gray-badge[:material/menu_book: {questions}]" if questions else ""
    st.markdown(f"<span style='color:#64748b;font-size:1.05rem'>{description}</span>{badge}",
                unsafe_allow_html=True)
    st.write("")


def indicateurs(solution, p, D, B, temps=None, reference=None, bordure=True):
    """Rangée d'indicateurs d'une tournée. `reference` : gain de comparaison (delta)."""
    L = distance_tournee(solution, D)
    gain = fonction_objectif(solution, p)
    N = D.shape[0] - 1
    valeurs = [("Gain (priorités)", f"{gain:.0f}",
                None if reference is None else f"{gain - reference:+.0f} vs initiale"),
               ("Clients livrés", f"{len(solution)} / {N}", None),
               ("Distance", f"{L:.1f}", f"B = {B:.0f}"),
               ("Autonomie restante", f"{B - L:.1f}", None)]
    if temps is not None:
        valeurs.append(("Temps de calcul", f"{temps:.2f} s" if temps >= 0.01 else
                        f"{temps * 1000:.1f} ms", None))
    for col, (nom, val, delta) in zip(st.columns(len(valeurs)), valeurs):
        col.metric(nom, val, delta, border=bordure,
                   delta_color="normal" if nom.startswith("Gain") else "off",
                   delta_arrow="auto" if nom.startswith("Gain") else "off")


def bloc_solution(solution, titre="Tournée complète (dépôt compris)"):
    """Tournée lisible + liste Python, repliable."""
    with st.expander(f":material/route: {titre}", expanded=False):
        st.code(texte_tournee(solution), language=None, wrap_lines=True)
        st.code(f"solution = {solution}", language="python", wrap_lines=True)


def pastille(couleur):
    return (f"<span style='display:inline-block;width:.7rem;height:.7rem;border-radius:50%;"
            f"background:{couleur};margin-right:.45rem'></span>")


@st.cache_data
def charger(n):
    coords, p = charger_instance(n)
    return coords, p, calculer_distances(coords)


def choisir_instance(cle=""):
    """Widgets de la barre latérale : instance + autonomie B."""
    nom = st.selectbox("Instance", list(INSTANCES), index=0, key=f"inst{cle}")
    n = INSTANCES[nom]
    B = st.number_input("Autonomie B", min_value=1.0, step=50.0 if n else 10.0,
                        value=2400.0 if n else 180.0, key=f"B{cle}_{nom}",
                        help="Distance maximale que le drone peut parcourir (aller-retour compris).")
    coords, p, _ = charger(n)
    st.caption(f"{len(coords) - 1} clients · priorité totale {p.sum():.0f}")
    return nom, n, B


# ---------------------------------------------------------------- cartes
def mise_en_page(fig, titre, hauteur=620):
    # titre sur la 1re ligne, légende sur la 2e : ils ne se chevauchent plus
    fig.update_layout(title=dict(text=titre, y=0.99, yanchor="top", yref="container"),
                      height=hauteur, hovermode="closest",
                      margin=dict(l=10, r=10, t=84 if titre else 40, b=10),
                      legend=dict(itemclick="toggle", itemdoubleclick="toggleothers"))
    fig.update_xaxes(showticklabels=False, showline=False, title=None)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showticklabels=False, showline=False,
                     title=None)
    return fig


def trace_depot(coords):
    return go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="markers", name="Dépôt",
                      marker=dict(symbol="star", size=20, color=TEXTE,
                                  line=dict(color="white", width=2)),
                      hovertemplate="Dépôt<extra></extra>")


def trace_clients(coords, p, ids, nom, couleur, taille=7):
    ids = list(ids)
    return go.Scatter(x=coords[ids, 0], y=coords[ids, 1], mode="markers", name=nom,
                      marker=dict(size=taille, color=couleur, opacity=0.6),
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
            epaisseur = 2.2
        nom = "Tournée" if len(tournees) == 1 else f"Tournée {k + 1}"
        info = (f"{nom} : gain {fonction_objectif(t, p):.0f}, "
                f"distance {distance_tournee(t, D):.0f}, {len(t)} clients")
        fig.add_trace(go.Scatter(x=coords[tour, 0], y=coords[tour, 1], mode="lines",
                                 line=dict(color=trait, width=epaisseur),
                                 name=nom, legendgroup=nom, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=coords[t, 0], y=coords[t, 1], mode="markers", legendgroup=nom,
            showlegend=False, marker=dict(size=10, color=trait, line=dict(color="white", width=1.5)),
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

    pas = max(1, len(chemin) // max_images)
    etapes = list(range(1, len(chemin) + 1, pas))
    if etapes[-1] != len(chemin):
        etapes.append(len(chemin))

    def legende(k):
        return (f"{titre} · étape {k - 1}/{len(chemin) - 1} · distance {dist_cum[k - 1]:.0f}"
                f" · gain {gain_cum[k - 1]:.0f}")

    def donnees(k):
        x, y = coords[chemin[:k], 0], coords[chemin[:k], 1]
        return [go.Scatter(x=x, y=y), go.Scatter(x=[x[-1]], y=[y[-1]])]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=coords[1:, 0], y=coords[1:, 1], mode="markers",
                             name="Clients", marker=dict(size=6, color=GRIS, opacity=0.6),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="lines+markers",
                             name="Trajet", line=dict(color=SERIES[0], width=2.2),
                             marker=dict(size=7, color=SERIES[0]), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[coords[0, 0]], y=[coords[0, 1]], mode="markers",
                             name="Drone", marker=dict(symbol="triangle-up", size=16,
                                                       color=SERIES[1],
                                                       line=dict(color="white", width=1.5)),
                             hoverinfo="skip"))
    fig.add_trace(trace_depot(coords))

    fig.frames = [go.Frame(data=donnees(k), traces=[1, 2], name=str(k),
                           layout=go.Layout(title_text=legende(k))) for k in etapes]
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.04, xanchor="left",
                          bgcolor="white", bordercolor="#d5dce6",
                          buttons=[
                              dict(label="▶ Lecture", method="animate",
                                   args=[None, dict(frame=dict(duration=80, redraw=False),
                                                    transition=dict(duration=0),
                                                    fromcurrent=True)]),
                              dict(label="⏸ Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                      mode="immediate")])])],
        sliders=[dict(x=0.2, y=0, len=0.8, currentvalue=dict(visible=False),
                      bgcolor=GRILLE, bordercolor="#d5dce6", tickcolor="rgba(0,0,0,0)",
                      steps=[dict(method="animate", label="",
                                  args=[[str(k)], dict(mode="immediate",
                                                       frame=dict(duration=0, redraw=False))])
                             for k in etapes])])
    # cadre fixe pour que le zoom ne bouge pas pendant l'animation
    marge = 0.05 * (coords.max() - coords.min())
    fig.update_xaxes(range=[coords[:, 0].min() - marge, coords[:, 0].max() + marge])
    fig.update_yaxes(range=[coords[:, 1].min() - marge, coords[:, 1].max() + marge])
    fig = mise_en_page(fig, legende(1), hauteur=640)
    fig.update_layout(margin=dict(b=60))
    return fig


def figure_instance(coords, p, titre, hauteur=620):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=coords[1:, 0], y=coords[1:, 1], mode="markers", name="Clients",
        marker=dict(size=10, color=p[1:], colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]],
                    colorbar=dict(title="Priorité", thickness=12, outlinewidth=0),
                    line=dict(color="white", width=0.8)),
        customdata=np.column_stack([np.arange(1, len(coords)), p[1:]]),
        hovertemplate="Client %{customdata[0]:.0f}<br>Priorité %{customdata[1]:.0f}<extra></extra>"))
    fig.add_trace(trace_depot(coords))
    fig.update_layout(showlegend=False)
    return mise_en_page(fig, titre, hauteur)
