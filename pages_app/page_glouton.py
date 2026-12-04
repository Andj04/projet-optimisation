"""Page Gloutons : méthodes constructives (Q1 à Q3)."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import TAILLES, charger_instance, calculer_distances, distance_tournee, \
    fonction_objectif, texte_tournee
from glouton import glouton_strategie1, glouton_strategie2
from visualisation import (SERIES, charger, choisir_instance, figure_tournees, figure_animation,
                           figure_instance, afficher, style, entete, pastille)

entete("Méthodes gloutonnes",
       "Construire la tournée client par client avec une règle simple, sans jamais revenir "
       "sur un choix.", "Q1 – Q3")

METHODES = {"S1 · priorité / distance": glouton_strategie1,
            "S2 · gain marginal": glouton_strategie2}
REGLES = {"S1 · priorité / distance": "Depuis la position courante c, aller au client qui "
                                      "maximise pᵢ / d(c, i), tant que le retour reste possible.",
          "S2 · gain marginal": "Insérer le client qui maximise pᵢ / ΔD, à la meilleure place "
                                "de la tournée (ΔD = d(a,i) + d(i,b) − d(a,b))."}
COULEUR = dict(zip(METHODES, SERIES))

with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_gl")
    st.subheader("Méthode")
    choix = st.pills("Stratégies", list(METHODES), selection_mode="multi", default=list(METHODES),
                     format_func=lambda m: m.split(" ·")[0]) or []
coords, p, D = charger(n)
N = len(coords) - 1
if not choix:
    st.info("Choisis au moins une stratégie dans la barre latérale.", icon=":material/info:")
    st.stop()


@st.cache_data
def resoudre(n, B, nom):
    coords, p, D = charger(n)
    t0 = time.perf_counter()
    sol = METHODES[nom](D, p, B)
    return sol, time.perf_counter() - t0


@st.cache_data
def balayage_B(n, valeurs_B):
    _, p, D = charger(n)
    lignes = []
    for B in valeurs_B:
        for nom in METHODES:
            sol, _ = resoudre(n, B, nom)
            L = distance_tournee(sol, D)
            lignes.append({"B": B, "Méthode": nom, "Gain": fonction_objectif(sol, p),
                           "Clients livrés": len(sol), "Distance": L, "Autonomie restante": B - L})
    return pd.DataFrame(lignes)


@st.cache_data
def toutes_instances(B_fichiers):
    lignes = []
    for m in [None] + TAILLES:
        coords, p = charger_instance(m)
        D = calculer_distances(coords)
        B_m = 180.0 if m is None else B_fichiers
        for nom, f in METHODES.items():
            t0 = time.perf_counter()
            sol = f(D, p, B_m)
            L = distance_tournee(sol, D)
            lignes.append({"Instance": "Énoncé (10)" if m is None else f"{m} clients", "B": B_m,
                           "Méthode": nom, "Gain": fonction_objectif(sol, p),
                           "Clients livrés": len(sol), "Distance": round(L, 1),
                           "Autonomie restante": round(B_m - L, 1),
                           "Temps (ms)": round(1000 * (time.perf_counter() - t0), 1)})
    return pd.DataFrame(lignes)


resultats = {nom: resoudre(n, B, nom) for nom in choix}

# ---------------------------------------------------------------- résultats (Q1)
for col, (nom, (sol, temps)) in zip(st.columns(len(resultats), gap="medium"), resultats.items()):
    with col.container(border=True):
        st.markdown(f"#### {pastille(COULEUR[nom])}{nom}", unsafe_allow_html=True)
        st.caption(REGLES[nom])
        L = distance_tournee(sol, D)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gain", f"{fonction_objectif(sol, p):.0f}")
        m2.metric("Clients", f"{len(sol)} / {N}")
        m3.metric("Distance", f"{L:.0f}")
        m4.metric("Reste", f"{B - L:.0f}", help="Autonomie restante B − D")
        afficher(figure_tournees(coords, p, D, [sol] if sol else [], "", couleur=COULEUR[nom],
                                 hauteur=460 if n is None else 520), key=f"c_{nom}")
        st.code(texte_tournee(sol), language=None, wrap_lines=True)
        st.caption(f"Calculée en {temps * 1000:.2f} ms")

st.write("")
onglets = st.tabs([":material/play_circle: Animation", ":material/public: Toutes les instances",
                   ":material/battery_5_bar: Influence de l'autonomie",
                   ":material/balance: Avantages et limites", ":material/scatter_plot: Instance"])

with onglets[0]:
    c1, _ = st.columns([1, 2])
    nom_anim = c1.selectbox("Stratégie à animer", choix)
    sol = resultats[nom_anim][0]
    if sol:
        afficher(figure_animation(coords, p, D, [sol], nom_anim))
    else:
        st.warning("Aucun client atteignable avec cette autonomie.")

with onglets[1]:
    st.caption("Q3 · Les deux stratégies sur les cinq instances, de 10 à 1000 clients.")
    c1, _ = st.columns([1, 2])
    B_fichiers = c1.number_input("Autonomie B pour les fichiers (100 à 1000 clients)", 100.0,
                                 20_000.0, 2400.0, 100.0)
    df = toutes_instances(B_fichiers)
    cols = st.columns(3)
    for col, mesure in zip(cols, ("Gain", "Clients livrés", "Distance")):
        fig = go.Figure()
        for nom in METHODES:
            d = df[df["Méthode"] == nom]
            fig.add_trace(go.Bar(x=d["Instance"], y=d[mesure], name=nom.split(" ·")[0],
                                 marker_color=COULEUR[nom]))
        with col:
            afficher(style(fig, mesure, 320, barmode="group"), key=f"q3_{mesure}")
    gagnants = df.loc[df.groupby("Instance", sort=False)["Gain"].idxmax(), ["Instance", "Méthode"]]
    victoires = gagnants["Méthode"].value_counts()
    st.info("**Conclusion.** " + " · ".join(f"{r.Instance} : **{r.Méthode[:2]}**"
                                            for r in gagnants.itertuples())
            + ". " + ", ".join(f"{m[:2]} gagne sur {v} instance(s)" for m, v in victoires.items())
            + ". S2 regarde toute la tournée (coût d'insertion) au lieu de la seule position "
              "courante : elle livre en général plus de clients pour la même autonomie. "
              "Aucune des deux n'atteint l'optimum : ce sont des méthodes myopes.",
            icon=":material/lightbulb:")
    with st.expander("Tableau détaillé"):
        st.dataframe(df, hide_index=True, width="stretch")

with onglets[2]:
    st.caption(f"Effet de l'autonomie B sur l'instance « {nom_instance} ».")
    valeurs_B = (120, 150, 180, 210, 240) if n is None else (1200, 1800, 2400, 3000, 3600)
    dfb = balayage_B(n, valeurs_B)
    for col, mesure in zip(st.columns(3), ("Gain", "Clients livrés", "Autonomie restante")):
        fig = go.Figure()
        for nom in METHODES:
            d = dfb[dfb["Méthode"] == nom]
            fig.add_trace(go.Scatter(x=d["B"], y=d[mesure], mode="lines+markers",
                                     name=nom.split(" ·")[0],
                                     line=dict(color=COULEUR[nom], width=2.5), marker=dict(size=7)))
        with col:
            afficher(style(fig, mesure, 320, xaxis_title="B", hovermode="x unified"),
                     key=f"b_{mesure}")

with onglets[3]:
    st.caption("Q2 · Ce que l'on gagne et ce que l'on perd avec une méthode gloutonne.")
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("##### :material/check_circle: Avantages")
        st.markdown("""- très rapide (polynomial), même sur 1000 clients ;
- simple, sans paramètre à régler ;
- toujours réalisable (D ≤ B vérifié à chaque ajout) ;
- déterministe : même résultat à chaque exécution ;
- bonne solution de départ pour les métaheuristiques.""")
    with c2.container(border=True):
        st.markdown("##### :material/cancel: Limites")
        st.markdown("""- aucune garantie d'optimalité (problème NP-difficile) ;
- choix irrévocables : une erreur précoce n'est jamais corrigée ;
- critère local myope (S1 ignore le coût du retour au dépôt) ;
- l'ordre de visite n'est jamais réoptimisé ;
- de l'autonomie reste souvent inutilisée.""")
    if n is None:
        st.info("Sur l'énoncé (B = 180), l'optimum exact vaut **85** : les gloutons obtiennent "
                "82 (S1) et 79 (S2). C'est l'illustration de leur myopie.",
                icon=":material/lightbulb:")

with onglets[4]:
    afficher(figure_instance(coords, p, f"{nom_instance} · priorité totale {p.sum():.0f}"))
