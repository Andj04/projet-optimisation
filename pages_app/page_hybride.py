"""Page Méthode hybride (Q28, Q29) : algorithme génétique sur des tournées
(permutations partielles), population gloutonne, recherche locale."""
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, texte_tournee
from recherche_locale import appliquer
from recuit_simule import voisin_aleatoire
from genetique_hybride import (PARAMETRES_HYBRIDE as H, algorithme_genetique_hybride,
                               population_initiale, croisement_communs, reparer,
                               recherche_locale_rapide)
from comparaison import comparer_methodes, tableau_indicateurs
from ui_reglages import section_reglages
from visualisation import (SERIES, GRIS, COURT, COULEUR_METHODE, charger, choisir_instance,
                           figure_tournees, afficher, style, entete, indicateurs, bloc_solution)

entete("Méthode hybride",
       "Un algorithme génétique qui part de solutions gloutonnes, travaille directement sur "
       "des tournées et améliore ses meilleurs enfants par recherche locale.", "Q28 – Q29")

with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_hy")
    coords, p, D = charger(n)
    N = len(coords) - 1
    st.subheader("Algorithme")
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0,
                             help="Fixe le hasard : même graine = même résultat.")
    with st.expander("Population", expanded=True):
        taille = st.number_input("Taille de la population", 4, 500, H["taille_population"])
        nb_gen = st.number_input("Nombre de générations", 1, 5000, H["nb_generations"])
        stagnation = st.number_input("Arrêt après … générations sans progrès (0 = jamais)", 0,
                                     5000, H["stagnation"])
        taille_liste = st.number_input("Diversité du glouton randomisé", 1, 20, H["taille_liste"],
                                       help="Le glouton randomisé choisit au hasard parmi les "
                                            "meilleurs candidats : plus ce nombre est grand, plus "
                                            "la population de départ est variée.")
        immigrants = st.slider("Part d'immigrants en cas de stagnation", 0.0, 0.8,
                               H["part_immigrants"], 0.05,
                               help="Quand la population ne progresse plus, cette part des plus "
                                    "mauvais individus est remplacée par de nouveaux, construits "
                                    "dans une autre région de la carte.")
    with st.expander("Opérateurs génétiques"):
        p_c = st.slider("Probabilité de croisement p_c", 0.0, 1.0, H["p_croisement"], 0.05)
        p_m = st.slider("Probabilité de mutation p_m", 0.0, 1.0, H["p_mutation"], 0.05)
        k = st.number_input("Taille du tournoi k", 1, 50, H["taille_tournoi"])
        e = st.number_input("Nombre d'élites", 0, 50, H["nb_elites"])
    with st.expander("Hybridation", expanded=True):
        p_rl = st.slider("Probabilité de recherche locale sur un enfant", 0.0, 1.0,
                         H["p_recherche_locale"], 0.05,
                         help="0 = algorithme génétique « partiel » seul, sans hybridation. "
                              "Sinon, le meilleur enfant de chaque génération est toujours amélioré.")
        recuit_final = st.checkbox("Recuit simulé final autour du meilleur", H["recuit_final"],
                                   help="Diversification en fin d'exécution (plus lent).")
params = {"taille_population": int(taille), "nb_generations": int(nb_gen), "p_croisement": p_c,
          "p_mutation": p_m, "taille_tournoi": int(k), "nb_elites": int(e),
          "p_recherche_locale": p_rl, "taille_liste": int(taille_liste),
          "stagnation": int(stagnation), "part_immigrants": immigrants,
          "recuit_final": recuit_final}
if e >= taille:
    st.warning("Le nombre d'élites doit être inférieur à la taille de la population.",
               icon=":material/warning:")
    st.stop()


@st.cache_data(show_spinner=False)
def lancer(n, B, graine, params):
    coords, p, D = charger(n)
    return algorithme_genetique_hybride(D, p, B, **dict(params), graine=graine)


@st.cache_data(show_spinner=False)
def population0(n, B, graine, taille, taille_liste):
    coords, p, D = charger(n)
    return population_initiale(taille, D, np.asarray(p, float), B, random.Random(graine),
                               taille_liste)


@st.cache_data(show_spinner=False)
def lancer_comparaison(n, B, methodes, nb, params, version=1):
    coords, p, D = charger(n)
    return comparer_methodes(D, p, B, list(methodes), range(nb), params_hybride=dict(params))


with st.spinner("Évolution de la population..."):
    r = lancer(n, B, graine, tuple(sorted(params.items())))
s = r["solution"]
L = distance_tournee(s, D)

# ---------------------------------------------------------------- résultat
indicateurs(s, p, D, B, r["temps"])
st.caption(f"{r['generations']} générations · {r['evaluations']:,} enfants créés · "
           f"{r['recherches_locales']} recherches locales".replace(",", " ")
           + (" · arrêt anticipé (plus de progrès)" if r["generations"] < nb_gen else ""))
h = pd.DataFrame(r["historique"])
c1, c2 = st.columns([1, 1.15], gap="medium")
with c1:
    afficher(figure_tournees(coords, p, D, [s] if s else [],
                             f"Meilleure tournée · gain {fonction_objectif(s, p):.0f}, D = {L:.0f}",
                             couleur=SERIES[7], hauteur=520), key="carte")
with c2:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        row_heights=[0.65, 0.35],
                        subplot_titles=("Fitness (somme des priorités)",
                                        "Diversité (part de tournées différentes, %)"))
    for col, nom, coul, trait in (("meilleur", "Meilleure", SERIES[7], "solid"),
                                  ("moyenne", "Moyenne", SERIES[0], "solid"),
                                  ("pire", "Pire", GRIS, "dot")):
        fig.add_trace(go.Scatter(x=h["generation"], y=h[col], name=nom,
                                 line=dict(color=coul, width=2.2, dash=trait)), 1, 1)
    fig.add_trace(go.Scatter(x=h["generation"], y=100 * h["diversite"], name="Diversité",
                             line=dict(color=SERIES[1], width=2), showlegend=False), 2, 1)
    fig.update_xaxes(title_text="Génération", row=2, col=1)
    afficher(style(fig, "", 520, hovermode="x unified", margin=dict(t=80), legend=dict(y=1.1)))
bloc_solution(s)

st.write("")
onglets = st.tabs([":material/lightbulb: Principe", ":material/call_merge: Croisement",
                   ":material/shuffle: Mutation et recherche locale",
                   ":material/leaderboard: Face aux autres méthodes",
                   ":material/tune: Comparer des réglages"])

# =============================================================== principe (Q28)
with onglets[0]:
    st.caption("Q28 · Chaque méthode étudiée apporte ce qu'elle fait de mieux.")
    st.dataframe(pd.DataFrame([
        {"Méthode étudiée": "Gloutons (S1, S2, glouton randomisé)", "Rôle dans l'hybride":
         "construire la population initiale", "Pourquoi": "de bonnes tournées dès le départ, "
         "et variées grâce au choix au hasard parmi les meilleurs candidats"},
        {"Méthode étudiée": "Algorithme génétique", "Rôle dans l'hybride":
         "explorer plusieurs régions et combiner les bonnes tournées",
         "Pourquoi": "le croisement garde les clients communs aux deux parents (probablement de "
                     "bons choix) et complète par meilleur rapport p / ΔD"},
        {"Méthode étudiée": "Voisinage (4 opérateurs)", "Rôle dans l'hybride": "mutation",
         "Pourquoi": "insertion, suppression, remplacement ou inversion : chaque mutation change "
                     "vraiment la tournée (plus de gènes inutiles)"},
        {"Méthode étudiée": "Recherche locale", "Rôle dans l'hybride":
         "améliorer les meilleurs enfants", "Pourquoi": "2-opt pour raccourcir la tournée, puis "
         "insertion et remplacement pour utiliser l'autonomie libérée"},
        {"Méthode étudiée": "Diversité (immigrants)", "Rôle dans l'hybride":
         "éviter que toute la population se bloque dans la même région",
         "Pourquoi": "la moitié de la population initiale et les immigrants démarrent par un "
                     "client tiré au hasard : on explore plusieurs régions de la carte"},
        {"Méthode étudiée": "Élitisme", "Rôle dans l'hybride": "conserver les meilleures solutions",
         "Pourquoi": "la meilleure fitness ne baisse jamais"},
        {"Méthode étudiée": "Recuit simulé (option)", "Rôle dans l'hybride":
         "diversifier en fin d'exécution", "Pourquoi": "accepter des dégradations autour du "
         "meilleur pour sortir de son optimum local"},
    ]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2, gap="medium")
    with c1.container(border=True):
        st.markdown("##### :material/swap_horiz: Ce qui change par rapport au génétique classique")
        st.markdown("""- **Individu = la tournée elle-même** (permutation *partielle* : seulement
  les clients visités). Plus de décodeur, tous les gènes comptent.
- **Population gloutonne** au lieu de permutations aléatoires.
- **Croisement « communs + complétion »** au lieu de OX.
- **Mutation par les 4 opérateurs** au lieu de l'échange de deux positions.
- **Recherche locale** sur une partie des enfants (hybridation).
- **Immigrants** : si la population stagne, les plus mauvais sont remplacés par de
  nouvelles tournées construites dans une autre région (diversité).
- Toutes les tournées respectent **D ≤ B** (réparation si besoin).""")
    with c2.container(border=True):
        st.markdown("##### :material/code: Algorithme")
        st.code("""population = gloutons S1, S2 + gloutons randomisés
améliorer les meilleurs par recherche locale
répéter (générations) :
    garder les élites
    tant que la population n'est pas pleine :
        A, B  = tournoi, tournoi
        enfant = croisement_communs(A, B)    # proba p_c
        enfant = mutation(enfant)            # proba p_m, 4 opérateurs
        enfant = recherche_locale(enfant)    # proba p_RL
    recherche locale sur le meilleur enfant
    si stagnation : immigrants (autre région)
    arrêt si plus de progrès
(option) recuit simulé autour du meilleur
retourner la meilleure tournée""", language=None)

# =============================================================== croisement
with onglets[1]:
    st.caption("Le croisement garde les clients communs aux deux parents, dans l'ordre du "
               "parent 1, puis insère à leur meilleure place les clients d'un seul parent, puis "
               "les autres, par meilleur rapport p / ΔD, tant que D ≤ B.")
    pop0 = population0(n, B, graine, int(taille), int(taille_liste))
    c1, c2 = st.columns(2)
    i1 = c1.number_input("Parent 1 (n° d'individu de la population initiale)", 1, len(pop0),
                         min(3, len(pop0)))
    i2 = c2.number_input("Parent 2", 1, len(pop0), min(4, len(pop0)))
    P1, P2 = pop0[i1 - 1]["tournee"], pop0[i2 - 1]["tournee"]
    journal = []
    enfant, L_e, communs = croisement_communs(P1, P2, D, np.asarray(p, float), B, journal)
    lignes = [("Parent 1", P1), ("Parent 2", P2), ("Clients communs", communs), ("Enfant", enfant)]
    st.dataframe(pd.DataFrame([{"": nom, "Tournée": texte_tournee(t), "Clients": len(t),
                                "Gain": fonction_objectif(t, p),
                                "Distance": round(distance_tournee(t, D), 1)}
                               for nom, t in lignes]), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    meilleur_parent = max(fonction_objectif(P1, p), fonction_objectif(P2, p))
    ecart = fonction_objectif(enfant, p) - meilleur_parent
    if ecart > 0:
        st.success(f"L'enfant est **meilleur que ses deux parents** (+{ecart:.0f}).",
                   icon=":material/check_circle:")
    else:
        st.info(f"L'enfant n'est pas meilleur que le meilleur parent ({ecart:+.0f}) : c'est "
                "fréquent quand les parents se ressemblent. La mutation et la recherche locale "
                "prennent le relais.", icon=":material/info:")
    c1, c2 = st.columns([1.2, 1], gap="medium")
    with c1:
        st.markdown("**Insertions pas à pas**")
        if journal:
            st.dataframe(pd.DataFrame(journal), hide_index=True, width="stretch", height=360)
        else:
            st.caption("Aucune insertion possible : l'autonomie est déjà utilisée.")
    with c2:
        afficher(figure_tournees(coords, p, D, [P1, enfant] if P1 and enfant else [],
                                 "Parent 1 (bleu) et enfant (orange)", hauteur=420), key="cx")

# =============================================================== mutation + recherche locale
with onglets[2]:
    st.caption("Mutation : un des 4 opérateurs de voisinage, tiré au hasard, puis réparation si "
               "la tournée dépasse B. Recherche locale : 2-opt pour raccourcir, puis insertion et "
               "remplacement tant que le gain augmente.")
    c1, c2 = st.columns([1, 3], gap="medium")
    tirage = c1.number_input("Tirage", 0, 10_000, 0, key="t_mut")
    pop0 = population0(n, B, graine, int(taille), int(taille_liste))
    depart = pop0[min(2, len(pop0) - 1)]["tournee"]
    alea = random.Random(tirage)
    mv = voisin_aleatoire(depart, set(depart), N, alea)
    mute = appliquer(depart, mv) if mv else list(depart)
    L_m = distance_tournee(mute, D)
    repare, L_r = reparer(mute, L_m, D, np.asarray(p, float), B) if L_m > B else (mute, L_m)
    ameliore, L_a = recherche_locale_rapide(repare, D, np.asarray(p, float), B)
    etapes = [("Individu de départ", depart), (f"Après mutation : {mv[0] if mv else '-'}", mute),
              ("Après réparation (D ≤ B)", repare), ("Après recherche locale", ameliore)]
    with c1:
        st.code(f"mouvement = {mv}", language="python")
        st.metric("Gain : départ → final", f"{fonction_objectif(ameliore, p):.0f}",
                  f"{fonction_objectif(ameliore, p) - fonction_objectif(depart, p):+.0f}")
    with c2:
        st.dataframe(pd.DataFrame([{"Étape": nom, "Clients": len(t), "Gain": fonction_objectif(t, p),
                                    "Distance": round(distance_tournee(t, D), 1),
                                    "Réalisable": distance_tournee(t, D) <= B + 1e-9,
                                    "Tournée": texte_tournee(t)} for nom, t in etapes]),
                     hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        g, d = st.columns(2)
        with g:
            afficher(figure_tournees(coords, p, D, [depart] if depart else [], "Départ",
                                     couleur=GRIS, hauteur=380), key="m0")
        with d:
            afficher(figure_tournees(coords, p, D, [ameliore] if ameliore else [],
                                     "Après mutation + recherche locale", couleur=SERIES[7],
                                     hauteur=380), key="m1")

# =============================================================== comparaison (Q29)
with onglets[3]:
    st.caption("Q29 · Mêmes instance, B et graines pour toutes les méthodes. Les paramètres de "
               "l'hybride sont ceux de la barre latérale ; les autres méthodes gardent leurs "
               "paramètres par défaut. Le bilan sur toutes les instances est dans « Analyse ».")
    choix = ["Glouton S2", "Recuit simulé", "Algorithme génétique", "Génétique partiel",
             "Génétique hybride"]
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    methodes = c1.multiselect("Méthodes", choix, default=choix, format_func=lambda m: COURT[m])
    nb = c2.number_input("Graines", 1, 50, 10 if n is None else 3, key="nb_q29")
    go_ = c3.button("Comparer", type="primary", icon=":material/play_arrow:", width="stretch",
                    key="go_q29")
    if (go_ or n is None) and methodes:
        with st.spinner("Exécution des méthodes..."):
            df, meilleures = lancer_comparaison(n, B, tuple(methodes), int(nb),
                                                tuple(sorted(params.items())))
        t = tableau_indicateurs(df)
        t["% du meilleur"] = 100 * t["Gain moyen"] / t["Gain moyen"].max()
        t = t.sort_values("Gain moyen", ascending=False)
        st.dataframe(t[["Méthode", "Exécutions", "Gain moyen", "Écart-type", "Gain max",
                        "% du meilleur", "Clients moyens", "Distance moyenne",
                        "Temps moyen (s)"]].round(2), hide_index=True, width="stretch",
                     column_config={"% du meilleur": st.column_config.ProgressColumn(
                         "% du meilleur", min_value=0, max_value=100, format="%.1f %%")})
        c1, c2 = st.columns(2, gap="medium")
        ordre = list(t["Méthode"])
        fig = go.Figure(go.Bar(x=[COURT[m] for m in ordre], y=t["Gain moyen"],
                               marker_color=[COULEUR_METHODE[m] for m in ordre],
                               error_y=dict(type="data", array=t["Écart-type"], color="#94a3b8")))
        with c1:
            afficher(style(fig, "Gain moyen ± écart-type", 380, legende=False))
        fig = go.Figure()
        for m in ordre:
            fig.add_trace(go.Scatter(x=[max(t.set_index("Méthode").loc[m, "Temps moyen (s)"], 1e-4)],
                                     y=[t.set_index("Méthode").loc[m, "Gain moyen"]],
                                     mode="markers+text", text=[COURT[m]], textposition="top center",
                                     marker=dict(size=16, color=COULEUR_METHODE[m],
                                                 line=dict(color="white", width=2))))
        with c2:
            afficher(style(fig, "Qualité / temps de calcul", 380, legende=False, xaxis_type="log",
                           xaxis_title="Temps moyen (s, log)", yaxis_title="Gain moyen"))
    elif not methodes:
        st.info("Choisis au moins une méthode.", icon=":material/info:")
    else:
        st.info("Sur 1000 clients, l'hybride prend environ 20 s par graine.",
                icon=":material/schedule:")

# =============================================================== réglages
with onglets[4]:
    st.caption("Donne plusieurs valeurs à un ou deux paramètres : chaque réglage est lancé avec "
               "les mêmes graines, puis classé selon le gain moyen, la stabilité et le temps.")
    section_reglages(
        "hybride", "reg_hybride", D, p, B, params,
        {"Probabilité de recherche locale": ("p_recherche_locale", "float",
                                             sorted({0.0, 0.1, 0.2, 0.5, 1.0, p_rl})),
         "Taille de la population": ("taille_population", "int",
                                     sorted({10, 30, 60, params["taille_population"]})),
         "Nombre de générations": ("nb_generations", "int",
                                   sorted({30, 100, 300, params["nb_generations"]})),
         "Probabilité de mutation p_m": ("p_mutation", "float", sorted({0.1, 0.3, 0.6, p_m})),
         "Probabilité de croisement p_c": ("p_croisement", "float", sorted({0.5, 0.9, 1.0, p_c})),
         "Taille du tournoi k": ("taille_tournoi", "int", sorted({2, 3, 5, params["taille_tournoi"]})),
         "Nombre d'élites": ("nb_elites", "int", sorted({1, 2, 5, params["nb_elites"]})),
         "Diversité du glouton randomisé": ("taille_liste", "int",
                                            sorted({1, 3, 6, params["taille_liste"]})),
         "Part d'immigrants": ("part_immigrants", "float", sorted({0.0, 0.3, 0.5, immigrants})),
         "Recuit simulé final": ("recuit_final", "choix", [False, True])},
        signature=(n, B, tuple(sorted(params.items()))),
        valider=lambda q: ("Écarté : le nombre d'élites doit être inférieur à la taille de la "
                           "population." if q["nb_elites"] >= q["taille_population"] else None),
        nb_defaut=10 if n is None else 3)
