"""Page Présentation : diaporama pour présenter les algorithmes génétiques
partiel et hybride (Q28, Q29), avec des visuels calculés en direct."""
import os
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import distance_tournee, fonction_objectif, texte_tournee
from glouton import glouton_strategie2
from genetique_hybride import (PARAMETRES_HYBRIDE, population_initiale, croisement_communs,
                               recherche_locale_rapide, deux_opt)
from comparaison import FICHIER_Q26, tableau_q26
from visualisation import (SERIES, GRIS, COURT, COULEUR_METHODE, charger, figure_tournees,
                           afficher, style)

# ---------------------------------------------------------------- données des exemples
B100 = 2400.0
P1 = [55, 89, 30, 38, 14, 84, 72, 64, 43, 94, 28, 20]          # exemple de croisement
P2 = [48, 43, 21, 64, 72, 14, 38, 30, 89, 67, 20, 29, 55]       # (100 clients, B = 700)
B_CX = 700.0


@st.cache_data(show_spinner=False)
def population_exemple():
    coords, p, D = charger(100)
    return population_initiale(8, D, np.asarray(p, float), B100, random.Random(0))


@st.cache_data(show_spinner=False)
def croisement_exemple():
    coords, p, D = charger(100)
    journal = []
    enfant, L, communs = croisement_communs(P1, P2, D, np.asarray(p, float), B_CX, journal)
    return enfant, communs, journal


@st.cache_data(show_spinner=False)
def recherche_locale_exemple():
    coords, p, D = charger(100)
    s = glouton_strategie2(D, p, B100)
    court, _ = deux_opt(s, distance_tournee(s, D), D)
    final, _ = recherche_locale_rapide(s, D, np.asarray(p, float), B100)
    return s, court, final


def titre(texte, sous_titre):
    st.markdown(f"<div style='font-size:2.1rem;font-weight:700;color:#0f172a;line-height:1.2'>"
                f"{texte}</div><div style='font-size:1.1rem;color:#64748b;margin:.4rem 0 1.2rem'>"
                f"{sous_titre}</div>", unsafe_allow_html=True)


def encadre(icone, texte_titre, contenu):
    with st.container(border=True, height="stretch"):
        st.markdown(f"##### {icone} {texte_titre}")
        st.markdown(contenu)


# ======================================================================== diapositives
def d_titre():
    st.html("""
<div style="background:linear-gradient(120deg,#0e3d7e 0%,#257de0 60%,#4ea3f5 100%);
            border-radius:18px;padding:3rem 2.8rem;color:white">
  <div style="font-size:.85rem;letter-spacing:.12em;text-transform:uppercase;opacity:.8">
    Optimisation d'une mission de livraison par drone · Q28 – Q29</div>
  <div style="font-size:2.6rem;font-weight:700;line-height:1.15;margin:.6rem 0 1rem">
    Algorithmes génétiques<br>partiel et hybride</div>
  <div style="font-size:1.15rem;max-width:780px;opacity:.92;line-height:1.55">
    Comment rendre l'algorithme génétique efficace sur 1000 clients&nbsp;: travailler
    directement sur des tournées, partir de bonnes solutions et les finir par
    recherche locale.</div>
</div>""")
    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.metric("Génétique classique (1000 clients)", "1 812", "gain moyen", delta_color="off",
              delta_arrow="off", border=True)
    c2.metric("Génétique partiel", "14 168", "× 7,8", border=True)
    c3.metric("Génétique hybride", "15 242", "+27 % vs recuit simulé", border=True)


def d_probleme():
    titre("Pourquoi le génétique classique échoue",
          "Sur 1000 clients, il livre 20 clients quand le glouton S2 en livre 178.")
    c1, c2, c3 = st.columns(3)
    with c1:
        encadre(":material/casino:", "Un mauvais départ",
                "Permutations **aléatoires** des 1000 clients : le décodeur les prend dans "
                "le désordre, le drone fait de longs allers-retours et s'épuise vite.")
    with c2:
        encadre(":material/block:", "Des gènes inutiles",
                "Seuls ~20 gènes sur 1000 finissent dans la tournée : la plupart des "
                "croisements et mutations **ne changent rien**.")
    with c3:
        encadre(":material/route:", "Un ordre jamais optimisé",
                "Rien ne **raccourcit** la tournée : l'autonomie est gaspillée en trajets, "
                "au lieu de servir à livrer d'autres clients.")
    st.write("")
    t = pd.DataFrame({"": ["Clients livrés (1000 clients)", "Gain moyen (1000 clients)"],
                      "Glouton S2": ["178", "12 944"], "Génétique classique": ["20", "1 812"]})
    st.dataframe(t, hide_index=True, width="stretch")


def d_representation():
    titre("Idée 1 · La permutation partielle",
          "Un individu n'est plus une permutation des N clients, mais la tournée elle-même.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        encadre(":material/history:", "Avant : permutation totale",
                "```\n[3, 7, 1, 9, 2, 10, 4, 8, 5, 6]   (N gènes)\n```\n"
                "Un **décodeur** parcourt la permutation et garde les clients tant que "
                "l'autonomie le permet. La plupart des gènes ne servent à rien.")
    with c2:
        encadre(":material/new_releases:", "Maintenant : permutation partielle",
                "```\n[4, 9, 10, 2, 8]   (seulement les clients visités)\n```\n"
                "C'est la représentation de la Q5 : **plus de décodeur**, chaque gène compte, "
                "et toutes les tournées respectent **D ≤ B**.")
    st.info("Conséquence : les opérateurs génétiques doivent travailler sur des listes de "
            "**longueurs différentes** et garder la tournée réalisable. D'où un nouveau "
            "croisement et une nouvelle mutation.", icon=":material/lightbulb:")


def d_population():
    titre("Idée 2 · Une population de départ gloutonne et variée",
          "On part de bonnes tournées, différentes les unes des autres.")
    coords, p, D = charger(100)
    pop = population_exemple()
    c1, c2 = st.columns([1, 1.5], gap="large")
    with c1:
        st.markdown("""- les gloutons **S1** et **S2** ;
- des **gloutons randomisés** : à chaque étape, on tire au hasard parmi les 3–6
  meilleurs clients (rapport p / ΔD) au lieu de prendre toujours le meilleur ;
- **la moitié démarre par un client tiré au hasard** : on explore plusieurs
  régions de la carte.""")
        st.dataframe(pd.DataFrame([{"Individu": i + 1, "Clients": len(ind["tournee"]),
                                    "Gain": ind["fitness"], "Distance": round(ind["distance"], 0)}
                                   for i, ind in enumerate(pop)]),
                     hide_index=True, width="stretch")
    with c2:
        afficher(figure_tournees(coords, p, D, [ind["tournee"] for ind in pop[:4]],
                                 "4 individus de la population initiale (100 clients)",
                                 hauteur=520), key="pop")


def d_croisement():
    titre("Idée 3 · Le croisement « communs + complétion »",
          "Exemple réel sur 100 clients (B = 700) : l'enfant est meilleur que ses deux parents.")
    coords, p, D = charger(100)
    enfant, communs, journal = croisement_exemple()
    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        st.markdown("""1. Garder les clients **communs** aux deux parents (dans l'ordre du parent 1) :
   ce sont probablement de bons choix.
2. Insérer les clients d'**un seul parent**, puis les **autres**, chacun à sa **meilleure
   place**, par meilleur rapport **p / ΔD**, tant que **D ≤ B**.""")
        st.dataframe(pd.DataFrame([{"": nom, "Clients": len(t), "Gain": fonction_objectif(t, p),
                                    "Distance": round(distance_tournee(t, D), 1)}
                                   for nom, t in (("Parent 1", P1), ("Parent 2", P2),
                                                  ("Communs", communs), ("Enfant", enfant))]),
                     hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(journal)[["Client inséré", "Priorité", "Entre", "ΔD", "p / ΔD",
                                            "Gain"]],
                     hide_index=True, width="stretch")
    with c2:
        fig = figure_tournees(coords, p, D, [P1, P2, enfant], "Parents et enfant (zoom)",
                              hauteur=560)
        noms = {"Tournée 1": "Parent 1", "Tournée 2": "Parent 2", "Tournée 3": "Enfant"}
        for trace in fig.data:
            if trace.name in noms:
                trace.name = noms[trace.name]
        zone = coords[[0] + P1 + P2 + enfant]
        marge = 0.25 * (zone.max(axis=0) - zone.min(axis=0)).max()
        fig.update_xaxes(range=[zone[:, 0].min() - marge, zone[:, 0].max() + marge])
        fig.update_yaxes(range=[zone[:, 1].min() - marge, zone[:, 1].max() + marge])
        afficher(fig, key="cx")
    st.success(f"Enfant : gain **{fonction_objectif(enfant, p):.0f}** contre "
               f"{max(fonction_objectif(P1, p), fonction_objectif(P2, p)):.0f} pour le meilleur "
               "parent, avec une tournée plus courte. Il réunit les clients 94 et 28 du parent 1 "
               "et 48, 21 et 29 du parent 2.", icon=":material/check_circle:")


def d_mutation():
    titre("Idée 4 · La mutation par les 4 opérateurs",
          "Avec la probabilité p_m, un opérateur de voisinage tiré au hasard, puis réparation.")
    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        st.dataframe(pd.DataFrame([
            {"Opérateur": "Insertion", "Effet": "ajoute un client non visité"},
            {"Opérateur": "Suppression", "Effet": "retire un client (libère de l'autonomie)"},
            {"Opérateur": "Remplacement", "Effet": "échange un client visité contre un autre"},
            {"Opérateur": "Inversion", "Effet": "retourne un segment (raccourcit la tournée)"},
        ]), hide_index=True, width="stretch")
        st.markdown("**Réparation** : si la tournée dépasse B, on retire le client qui rapporte "
                    "le moins par unité de distance économisée, jusqu'à D ≤ B.")
    with c2:
        _, p, D = charger(None)
        etapes = [("Enfant", [4, 9, 3, 10, 2]), ("Suppression du client 3", [4, 9, 10, 2]),
                  ("Insertion du client 8", [4, 9, 10, 2, 8])]
        st.markdown("**Exemple sur l'énoncé (B = 180)**")
        st.dataframe(pd.DataFrame([{"Étape": nom, "Tournée": texte_tournee(t),
                                    "Gain": fonction_objectif(t, p),
                                    "Distance": round(distance_tournee(t, D), 1)}
                                   for nom, t in etapes]), hide_index=True, width="stretch")
        st.success("Deux mutations suffisent pour atteindre l'**optimum (85)**.",
                   icon=":material/emoji_events:")
    st.info("Contrairement à l'échange de deux positions sur 1000 gènes, chaque mutation "
            "**change vraiment la tournée**.", icon=":material/lightbulb:")


def d_hybridation():
    titre("Partiel → hybride : la recherche locale",
          "Le génétique explore ; la recherche locale « finit le travail » sur les meilleurs.")
    coords, p, D = charger(100)
    s, court, final = recherche_locale_exemple()
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        st.markdown("""On répète jusqu'à ce que plus rien ne s'améliore :
1. **2-opt** : on inverse des segments pour **raccourcir** la tournée ;
2. avec l'autonomie libérée, on **insère** un client ;
3. sinon, on **remplace** un client par un plus rentable.

Appliquée à **20 % des enfants** et **toujours au meilleur** de chaque génération.""")
        st.dataframe(pd.DataFrame([
            {"": "Glouton S2", "Gain": fonction_objectif(s, p), "Clients": len(s),
             "Distance": round(distance_tournee(s, D), 1)},
            {"": "Après 2-opt", "Gain": fonction_objectif(court, p), "Clients": len(court),
             "Distance": round(distance_tournee(court, D), 1)},
            {"": "Après recherche locale", "Gain": fonction_objectif(final, p), "Clients": len(final),
             "Distance": round(distance_tournee(final, D), 1)},
        ]), hide_index=True, width="stretch")
        st.caption("100 clients, B = 2400 : le 2-opt libère ~100 d'autonomie, réutilisée pour "
                   "livrer plus de clients.")
    with c2:
        g, d = st.columns(2)
        with g:
            afficher(figure_tournees(coords, p, D, [s], "Avant (glouton S2)", couleur=GRIS,
                                     hauteur=430), key="rl0")
        with d:
            afficher(figure_tournees(coords, p, D, [final], "Après recherche locale",
                                     couleur=SERIES[7], hauteur=430), key="rl1")
    st.warning("Pourquoi une recherche locale **dédiée** ? Avec la fonction pénalisée, "
               "raccourcir une tournée réalisable ne change pas f : la descente de la Q11 "
               "ne trouvait **aucune** amélioration sur 1000 clients.", icon=":material/info:")


def d_diversite():
    titre("Garder de la diversité : les immigrants",
          "Un problème découvert en testant : la population se bloquait dans la même région.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        encadre(":material/warning:", "Avant (population sans régions, sans immigrants)",
                "100 clients, 6 graines :\n\n`3536 · 2896 · 2896 · 2896 · 3449 · 2896`\n\n"
                "Résultats **bimodaux** : 4 fois sur 6, toute la population converge vers la "
                "même région, moins bonne (≈ 2896).")
    with c2:
        encadre(":material/check_circle:", "Après",
                "- la moitié de la population initiale **démarre dans une région tirée au "
                "hasard** ;\n- si la population stagne, les plus mauvais sont remplacés par des "
                "**immigrants** construits ailleurs.\n\n100 clients, 10 graines : **moyenne "
                "3655**, minimum 3525, maximum 3772.")
    st.info("C'est le rôle que le sujet donne au recuit simulé (« diversifier la recherche ») ; "
            "un **recuit final** autour du meilleur est aussi disponible en option.",
            icon=":material/lightbulb:")


def d_algorithme():
    titre("L'algorithme complet", "Ce qui distingue le partiel de l'hybride : la recherche locale.")
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.code("""population = gloutons S1, S2 + gloutons randomisés (régions)
répéter jusqu'à 100 générations :
    garder les 2 élites
    tant que la population n'est pas pleine :
        A, B   = tournoi(k = 3), tournoi(k = 3)
        enfant = croisement_communs(A, B)        # proba 0,9
        enfant = mutation_4_operateurs(enfant)   # proba 0,3 (+ réparation)
        enfant = recherche_locale(enfant)        # proba 0,2   [hybride]
    recherche locale sur le meilleur enfant      #             [hybride]
    si stagnation : immigrants (30 % des plus mauvais)
    arrêt si 40 générations sans progrès
retourner la meilleure tournée""", language=None)
    with c2:
        noms = {"taille_population": "Taille de la population", "nb_generations": "Générations",
                "p_croisement": "p_c (croisement)", "p_mutation": "p_m (mutation)",
                "taille_tournoi": "Tournoi k", "nb_elites": "Élites",
                "p_recherche_locale": "p_RL (recherche locale)",
                "taille_liste": "Choix du glouton randomisé", "stagnation": "Arrêt sans progrès",
                "part_immigrants": "Part d'immigrants", "recuit_final": "Recuit final"}
        st.dataframe(pd.DataFrame([{"Paramètre": noms[k], "Valeur": str(v)}
                                   for k, v in PARAMETRES_HYBRIDE.items()]),
                     hide_index=True, width="stretch")
        st.caption("Génétique **partiel** = même algorithme avec p_RL = 0 (aucune recherche "
                   "locale).")


def d_resultats():
    titre("Résultats (Q29)", "Gain moyen sur 10 graines, mêmes conditions pour toutes les méthodes.")
    if not os.path.exists(FICHIER_Q26):
        st.info("Résultats non calculés (`python comparaison.py`).")
        return
    t = tableau_q26(pd.read_csv(FICHIER_Q26))
    choix = [m for m in ["Glouton S2", "Recuit simulé", "Algorithme génétique",
                         "Génétique partiel", "Génétique hybride"] if m in set(t["Méthode"])]
    instances = list(dict.fromkeys(t["Instance"]))
    piv = t.pivot(index="Méthode", columns="Instance", values="Gain moyen") \
           .reindex(index=choix, columns=instances).round(1)
    st.dataframe(piv.reset_index(), hide_index=True, width="stretch")
    c1, c2 = st.columns(2, gap="large")
    fig = go.Figure()
    for m in choix:
        d = t[t["Méthode"] == m].set_index("Instance").reindex(instances)
        fig.add_trace(go.Bar(x=instances, y=d["% du meilleur"], name=COURT[m],
                             marker_color=COULEUR_METHODE[m]))
    with c1:
        afficher(style(fig, "Gain moyen en % du meilleur de chaque instance", 400,
                       barmode="group", yaxis_range=[0, 105]))
    fig = go.Figure()
    for m in choix:
        d = t[t["Méthode"] == m].set_index("Instance").reindex(instances)
        fig.add_trace(go.Scatter(x=instances, y=d["Temps moyen (s)"].clip(lower=1e-3),
                                 name=COURT[m], mode="lines+markers",
                                 line=dict(color=COULEUR_METHODE[m], width=2.5)))
    with c2:
        afficher(style(fig, "Temps moyen par exécution (s, échelle log)", 400, yaxis_type="log"))


def d_conclusion():
    titre("Conclusion", "Le meilleur de chaque méthode, au prix d'un temps de calcul plus long.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        encadre(":material/thumb_up:", "Forces",
                "- **meilleur gain moyen sur toutes les instances** (optimum 85 sur l'énoncé, "
                "15 242 sur 1000 clients) ;\n- **très stable** : variation de 0,2 à 3,4 % "
                "selon l'instance ;\n- toutes les tournées respectent **D ≤ B** ;\n"
                "- le partiel seul fait déjà **×7,8** par rapport au génétique classique.")
    with c2:
        encadre(":material/thumb_down:", "Limites et pistes",
                "- plus **lent** : ≈ 26 s par exécution sur 1000 clients (recuit : ≈ 10 s) ;\n"
                "- beaucoup de **paramètres** à régler (onglet « Comparer des réglages ») ;\n"
                "- pistes : limiter la recherche locale aux clients proches, paralléliser "
                "les enfants, adapter p_m à la diversité.")
    st.success("**Message clé** : la représentation et les opérateurs comptent plus que les "
               "paramètres. En travaillant sur des tournées et en les finissant par recherche "
               "locale, le génétique passe de la dernière à la première place.",
               icon=":material/emoji_events:")


DIAPOS = [("Titre", d_titre), ("Pourquoi le classique échoue", d_probleme),
          ("Permutation partielle", d_representation), ("Population initiale", d_population),
          ("Croisement", d_croisement), ("Mutation", d_mutation),
          ("Hybridation : recherche locale", d_hybridation), ("Diversité : immigrants", d_diversite),
          ("Algorithme complet", d_algorithme), ("Résultats", d_resultats),
          ("Conclusion", d_conclusion)]
NOMS = [f"{i + 1} · {nom}" for i, (nom, _) in enumerate(DIAPOS)]


def aller(pas):
    i = NOMS.index(st.session_state.get("diapo", NOMS[0]))
    st.session_state["diapo"] = NOMS[min(max(i + pas, 0), len(NOMS) - 1)]


with st.sidebar:
    st.subheader("Présentation")
    st.radio("Diapositives", NOMS, key="diapo", label_visibility="collapsed")
    st.caption("Astuce : réduis la barre latérale (flèche en haut) et utilise les boutons "
               "Précédent / Suivant pendant l'oral.")

i = NOMS.index(st.session_state.get("diapo", NOMS[0]))
with st.container(border=True):
    DIAPOS[i][1]()
st.write("")
c1, c2, c3 = st.columns([1, 3, 1], vertical_alignment="center")
c1.button("Précédent", icon=":material/arrow_back:", on_click=aller, args=(-1,),
          disabled=i == 0, width="stretch")
c2.progress((i + 1) / len(DIAPOS), text=f"Diapositive {i + 1} / {len(DIAPOS)} · {DIAPOS[i][0]}")
c3.button("Suivant", icon=":material/arrow_forward:", on_click=aller, args=(1,),
          disabled=i == len(DIAPOS) - 1, width="stretch", type="primary")
