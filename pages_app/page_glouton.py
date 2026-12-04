"""Page Gloutons : méthodes constructives (Q1 à Q3)."""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import TAILLES, charger_instance, calculer_distances, distance_tournee, \
    fonction_objectif, texte_tournee
from glouton import glouton_strategie1, glouton_strategie2
from visualisation import (SERIES, charger, choisir_instance, figure_tournees,
                           figure_animation, figure_instance)

st.header("Méthodes constructives - gloutons (Q1 à Q3)")
st.caption("Une seule tournée : le drone part du dépôt, choisit les clients à livrer et rentre "
           "sans dépasser son autonomie B. Tous les clients ne sont pas forcément livrés.")

METHODES = {"S1 - priorité / distance": glouton_strategie1,
            "S2 - gain marginal": glouton_strategie2}
COULEUR = dict(zip(METHODES, SERIES))

# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance, n, B = choisir_instance("_gl")
    choix = st.multiselect("Stratégies", list(METHODES), default=list(METHODES))
coords, p, D = charger(n)
if not choix:
    st.info("Choisis au moins une stratégie dans la barre latérale.")
    st.stop()


@st.cache_data
def resoudre(n, B, nom):
    coords, p, D = charger(n)
    t0 = time.perf_counter()
    sol = METHODES[nom](D, p, B)
    return sol, time.perf_counter() - t0


@st.cache_data
def balayage_B(n, valeurs_B):
    lignes = []
    for B in valeurs_B:
        for nom in METHODES:
            sol, _ = resoudre(n, B, nom)
            L = distance_tournee(sol, charger(n)[2])
            lignes.append({"B": B, "Méthode": nom, "Gain": fonction_objectif(sol, charger(n)[1]),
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

onglets = st.tabs(["Q1 · Résultats", "Animation du parcours", "Q2 · Avantages et limites",
                   "Q3 · Comparaison", "Instance"])

# =============================================================== Q1
with onglets[0]:
    st.markdown("**Stratégie 1** : aller au client qui maximise p_i / d(c, i) depuis la position "
                "courante c. **Stratégie 2** : insérer le client qui maximise p_i / ΔD, avec "
                "ΔD = d(a,i) + d(i,b) − d(a,b), à sa meilleure position dans la tournée.")
    lignes = []
    for nom, (sol, temps) in resultats.items():
        L = distance_tournee(sol, D)
        lignes.append({"Méthode": nom, "Gain": fonction_objectif(sol, p),
                       "Clients livrés": f"{len(sol)} / {len(coords) - 1}",
                       "Distance": round(L, 1), "Autonomie restante": round(B - L, 1),
                       "Temps (ms)": round(temps * 1000, 2), "Tournée": texte_tournee(sol)})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    for col, (nom, (sol, _)) in zip(st.columns(len(resultats)), resultats.items()):
        with col:
            st.plotly_chart(figure_tournees(coords, p, D, [sol] if sol else [],
                                            f"{nom}<br><sup>gain {fonction_objectif(sol, p):.0f}, "
                                            f"D = {distance_tournee(sol, D):.0f}</sup>",
                                            couleur=COULEUR[nom]), width="stretch", key=f"c_{nom}")
            st.code(f"solution = {sol}", language="python")

# =============================================================== animation
with onglets[1]:
    nom_anim = st.selectbox("Stratégie à animer", choix)
    sol = resultats[nom_anim][0]
    if sol:
        st.plotly_chart(figure_animation(coords, p, D, [sol], nom_anim), width="stretch")
    else:
        st.warning("Aucun client atteignable avec cette autonomie.")

# =============================================================== Q2
with onglets[2]:
    c1, c2 = st.columns(2)
    c1.markdown("""**Avantages**
- très rapide (polynomial), même sur 1000 clients ;
- simple, sans paramètre à régler ;
- toujours réalisable (D ≤ B vérifié à chaque ajout) ;
- déterministe : même résultat à chaque exécution ;
- bonne solution de départ pour les métaheuristiques.""")
    c2.markdown("""**Inconvénients**
- aucune garantie d'optimalité (problème NP-difficile) ;
- choix irrévocables : un mauvais choix précoce ne peut plus être corrigé ;
- critère local myope (S1 ignore le coût du retour au dépôt) ;
- l'ordre de visite n'est jamais réoptimisé ;
- de l'autonomie reste souvent inutilisée.""")
    if n is None:
        st.info("Sur l'énoncé (B = 180), l'optimum exact vaut 85 : les gloutons obtiennent 82 (S1) "
                "et 79 (S2). C'est l'illustration de leur myopie.")

# =============================================================== Q3
with onglets[3]:
    st.subheader("Sur toutes les instances")
    B_fichiers = st.number_input("B pour les fichiers de 100 à 1000 clients", 100.0, 20_000.0,
                                 2400.0, 100.0)
    df = toutes_instances(B_fichiers)
    c1, c2, c3 = st.columns(3)
    for col, mesure in zip((c1, c2, c3), ("Gain", "Distance", "Clients livrés")):
        fig = go.Figure()
        for nom in METHODES:
            d = df[df["Méthode"] == nom]
            fig.add_trace(go.Bar(x=d["Instance"], y=d[mesure], name=nom, marker_color=COULEUR[nom]))
        fig.update_layout(title=mesure, height=320, barmode="group", margin=dict(l=10, r=10, t=50, b=10),
                          legend=dict(orientation="h", y=-0.25))
        col.plotly_chart(fig, width="stretch", key=f"q3_{mesure}")
    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader(f"Influence de l'autonomie B ({nom_instance})")
    valeurs_B = (120, 150, 180, 210, 240) if n is None else (1200, 1800, 2400, 3000, 3600)
    dfb = balayage_B(n, valeurs_B)
    cols = st.columns(3)
    for col, mesure in zip(cols, ("Gain", "Clients livrés", "Autonomie restante")):
        fig = go.Figure()
        for nom in METHODES:
            d = dfb[dfb["Méthode"] == nom]
            fig.add_trace(go.Scatter(x=d["B"], y=d[mesure], mode="lines+markers", name=nom,
                                     line=dict(color=COULEUR[nom], width=2)))
        fig.update_layout(title=mesure, height=300, xaxis_title="B", hovermode="x unified",
                          margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.3))
        col.plotly_chart(fig, width="stretch", key=f"b_{mesure}")
    gagnants = df.loc[df.groupby("Instance", sort=False)["Gain"].idxmax(), ["Instance", "Méthode"]]
    victoires = gagnants["Méthode"].value_counts()
    detail = ", ".join(f"{r.Instance} : {r.Méthode[:2]}" for r in gagnants.itertuples())
    st.markdown(f"**Conclusion** : meilleur gain par instance ({detail}). "
                + ", ".join(f"{m[:2]} gagne sur {v} instance(s)" for m, v in victoires.items())
                + ". S2 regarde toute la tournée (coût d'insertion) au lieu de la seule position "
                  "courante : elle livre en général plus de clients pour la même autonomie. "
                  "Aucune des deux n'atteint l'optimum : ce sont des méthodes myopes.")

# =============================================================== instance
with onglets[4]:
    st.plotly_chart(figure_instance(coords, p, f"{nom_instance} - priorité totale {p.sum():.0f}"),
                    width="stretch")
