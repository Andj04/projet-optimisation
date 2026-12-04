"""Page d'accueil : le problème en bref, l'optimum sur l'énoncé et les résultats clés."""
import os

import pandas as pd
import streamlit as st

from outils import enumerer_realisables, texte_tournee
from comparaison import FICHIER_Q26, METHODES, tableau_q26
from visualisation import COURT, charger, figure_tournees, afficher, SERIES

st.html(f"""
<div style="background:linear-gradient(120deg,#0e3d7e 0%,#257de0 60%,#4ea3f5 100%);
            border-radius:18px;padding:2.4rem 2.6rem;color:white;margin-bottom:.6rem">
  <div style="font-size:.85rem;letter-spacing:.12em;text-transform:uppercase;opacity:.8">
    Projet d'optimisation · métaheuristiques</div>
  <div style="font-size:2.2rem;font-weight:700;line-height:1.2;margin:.4rem 0 .7rem">
    Optimiser la tournée d'un drone de livraison</div>
  <div style="font-size:1.08rem;max-width:760px;opacity:.92;line-height:1.55">
    Le drone part du dépôt, livre une partie des clients puis revient avant d'épuiser son
    autonomie <b>B</b>. On ne cherche pas à servir tout le monde : on cherche <b>la meilleure
    tournée</b>, celle qui maximise la somme des priorités livrées.</div>
</div>""")

c1, c2, c3 = st.columns(3)
for col, icone, titre, texte in (
        (c1, ":material/target:", "Objectif", "Maximiser **P(T) = Σ pᵢ**, la somme des priorités "
                                              "des clients livrés."),
        (c2, ":material/battery_charging_full:", "Contrainte", "La distance de la tournée, retour "
                                                               "au dépôt compris, respecte **D(T) ≤ B**."),
        (c3, ":material/alt_route:", "Décision", "**Quels** clients livrer et **dans quel ordre** : "
                                                 "un problème d'orientation (NP-difficile).")):
    with col.container(border=True):
        st.markdown(f"#### {icone} {titre}")
        st.markdown(texte)

st.write("")
gauche, droite = st.columns([1.15, 1], gap="large")


@st.cache_data
def optimum_enonce():
    coords, p, D = charger(None)
    return enumerer_realisables(D, p, 180.0)[1]


with gauche:
    coords, p, D = charger(None)
    opt = optimum_enonce()
    st.subheader("L'instance de l'énoncé")
    st.caption("10 clients, B = 180. Tournée optimale obtenue par énumération exhaustive.")
    afficher(figure_tournees(coords, p, D, [opt["solution"]],
                             f"Optimum : gain {opt['gain']:.0f}, distance {opt['distance']:.1f}",
                             hauteur=480), key="opt")
    st.code(texte_tournee(opt["solution"]), language=None)

with droite:
    st.subheader("Résultats clés")
    if os.path.exists(FICHIER_Q26):
        t = tableau_q26(pd.read_csv(FICHIER_Q26))
        score = t.groupby("Méthode")["% du meilleur"].mean().reindex(
            [m for m in METHODES if m in set(t["Méthode"])]).sort_values(ascending=False)
        gagnants = t.loc[t.groupby("Instance", sort=False)["Gain moyen"].idxmax(), "Méthode"]
        champion = score.index[0]
        k1, k2 = st.columns(2)
        k1.metric("Meilleure méthode", COURT[champion], f"{score.iloc[0]:.1f} % du meilleur",
                  delta_color="off", delta_arrow="off", border=True)
        k2.metric("Instances gagnées", f"{(gagnants == champion).sum()} / {gagnants.size}",
                  "toutes tailles confondues", delta_color="off", delta_arrow="off", border=True)
        st.dataframe(pd.DataFrame({"Méthode": score.index, "Score moyen": score.values}),
                     hide_index=True, width="stretch",
                     column_config={"Score moyen": st.column_config.ProgressColumn(
                         "Gain moyen en % du meilleur", min_value=0, max_value=100,
                         format="%.1f %%")})
        st.caption("Moyenne sur les 5 instances (10 à 1000 clients), 10 graines par méthode "
                   "aléatoire. Détail dans *Bilan toutes instances*.")
    else:
        st.info("Les résultats globaux ne sont pas encore calculés (`python comparaison.py`).")

st.divider()
st.subheader("Explorer les méthodes")
cartes = [
    ("pages_app/page_glouton.py", "Gloutons", ":material/bolt:",
     "Construire la tournée client par client avec une règle simple. Instantané, mais myope."),
    ("pages_app/page_recherche_locale.py", "Recherche locale", ":material/trending_up:",
     "Améliorer une solution par petites modifications jusqu'à un optimum local."),
    ("pages_app/page_recuit.py", "Recuit simulé", ":material/local_fire_department:",
     "Accepter parfois une moins bonne solution pour sortir des optima locaux."),
    ("pages_app/page_genetique.py", "Algorithme génétique", ":material/genetics:",
     "Faire évoluer une population de tournées par sélection, croisement et mutation."),
    ("pages_app/page_hybride.py", "Méthode hybride", ":material/hub:",
     "Gloutons + génétique sur des tournées + recherche locale : le meilleur de chaque méthode."),
]
for col, (page, titre, icone, texte) in zip(st.columns(len(cartes)), cartes):
    with col.container(border=True, height="stretch"):
        st.markdown(f"##### {icone} {titre}")
        st.caption(texte)
        st.page_link(page, label="Ouvrir", icon=":material/arrow_forward:")
c1, c2 = st.columns(2)
with c1.container(border=True):
    st.markdown("##### :material/compare_arrows: Comparer sur une instance")
    st.caption("Toutes les méthodes dans les mêmes conditions, paramètres et graines modifiables.")
    st.page_link("pages_app/page_comparaison.py", label="Ouvrir", icon=":material/arrow_forward:")
with c2.container(border=True):
    st.markdown("##### :material/leaderboard: Bilan toutes instances")
    st.caption("De 10 à 1000 clients : qualité, stabilité, temps de calcul et méthode gagnante.")
    st.page_link("pages_app/page_bilan.py", label="Ouvrir", icon=":material/arrow_forward:")
