"""Interface de visualisation.  Lancer avec :  streamlit run app.py"""
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from outils import (TAILLES, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif,
                    afficher_instance, afficher_tournee)
from glouton import (glouton_strategie1, glouton_strategie2,
                     glouton_multi_tournees, glouton_multi_tournees_s2)

# nom affiché -> (fonction une tournée, fonction tout servir)
METHODES = {
    "S1 - priorité / distance": (glouton_strategie1, glouton_multi_tournees),
    "S2 - gain marginal": (glouton_strategie2, glouton_multi_tournees_s2),
}
INSTANCES = {"Énoncé (10 clients)": None, **{f"{n} clients": n for n in TAILLES}}

st.set_page_config(page_title="Livraison par drone", layout="wide")
st.title("Optimisation d'une mission de livraison par drone")


@st.cache_data
def charger(n):
    coords, p = charger_instance(n)
    return coords, p, calculer_distances(coords)


# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance = st.selectbox("Instance", list(INSTANCES))
    n = INSTANCES[nom_instance]
    B = st.number_input("Autonomie B", min_value=1.0, step=50.0 if n else 10.0,
                        value=2400.0 if n else 180.0, key=f"B_{nom_instance}")
    mode = st.radio("Mode", ["Une tournée", "Tout servir (plusieurs tournées)"])
    choix = st.multiselect("Méthodes", list(METHODES), default=list(METHODES))

coords, p, D = charger(n)
une_tournee = mode == "Une tournée"

with st.expander("Voir l'instance"):
    fig, ax = plt.subplots(figsize=(7, 7))
    afficher_instance(coords, p, f"{nom_instance} - priorité totale {p.sum():.0f}", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

if not choix:
    st.info("Choisis au moins une méthode dans la barre latérale.")
    st.stop()

# ---------------------------------------------------------------- calcul
resultats = {}
for nom in choix:
    f_une, f_multi = METHODES[nom]
    t0 = time.perf_counter()
    if une_tournee:
        tournees = [f_une(D, p, B)]
        tournees = [t for t in tournees if t]
    else:
        tournees, _ = f_multi(D, p, B)
    temps = time.perf_counter() - t0
    resultats[nom] = (tournees, temps)

# ---------------------------------------------------------------- tableau
lignes = []
for nom, (tournees, temps) in resultats.items():
    servis = sum(len(t) for t in tournees)
    dist = sum(distance_tournee(t, D) for t in tournees)
    ligne = {
        "Méthode": nom,
        "Tournées": len(tournees),
        "Clients livrés": f"{servis} / {len(coords) - 1}",
        "Gain total": fonction_objectif([i for t in tournees for i in t], p),
        "Distance totale": round(dist, 1),
        "Temps (ms)": round(temps * 1000, 1),
    }
    if une_tournee:
        ligne["Autonomie restante"] = round(B - dist, 1)
    lignes.append(ligne)

st.subheader("Résultats")
st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

# ---------------------------------------------------------------- graphiques
colonnes = st.columns(len(resultats))
for col, (nom, (tournees, _)) in zip(colonnes, resultats.items()):
    with col:
        fig, ax = plt.subplots(figsize=(7, 7))
        afficher_tournee(coords, p, tournees, nom, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        with st.expander("Détail des tournées"):
            for k, t in enumerate(tournees, 1):
                st.write(f"**Tournée {k}** - gain {fonction_objectif(t, p):.0f}, "
                         f"distance {distance_tournee(t, D):.1f}, {len(t)} clients")
                st.code(" → ".join(map(str, [0] + t + [0])), language=None)
