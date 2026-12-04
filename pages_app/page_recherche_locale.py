"""Page Recherche locale : modélisation (Q4 à Q6) et descente (Q7 à Q11)."""
import math
from itertools import islice

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import (distance_tournee, fonction_objectif, valeur_penalisee,
                    lambda_par_defaut, tour_complet, texte_tournee, taille_espace_recherche,
                    enumerer_realisables, est_valide, clients_non_visites, depassement)
from glouton import glouton_strategie1, glouton_strategie2
from recherche_locale import (OPERATEURS, SOLUTIONS_INITIALES, appliquer, delta,
                              taille_voisinage, generer_voisins, descente, comparer,
                              solution_initiale_imposee)
from visualisation import (SERIES, GRIS, charger, choisir_instance, figure_tournees, afficher,
                           style, entete, indicateurs, bloc_solution)

entete("Recherche locale",
       "Partir d'une solution et l'améliorer par petites modifications (insérer, supprimer, "
       "remplacer, inverser) jusqu'à ce qu'aucun voisin ne fasse mieux.", "Q4 – Q11")

COULEUR_OP = dict(zip(("initiale",) + OPERATEURS, [GRIS] + SERIES[:4]))
STRATEGIES = {"Première amélioration": "premiere", "Meilleure amélioration": "meilleure"}

with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_rl")
    coords, p, D = charger(n)
    st.subheader("Descente")
    nom_strat = st.radio("Stratégie", list(STRATEGIES),
                         help="Première : on prend le premier voisin qui améliore. "
                              "Meilleure : on examine tout le voisinage et on prend le meilleur.")
    init = st.selectbox("Solution initiale", list(SOLUTIONS_INITIALES))
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0,
                             help="Fixe le hasard : même graine = même résultat.")
    with st.expander("Réglages avancés"):
        lam_def = lambda_par_defaut(p)
        lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4,
                              help="Par défaut : priorité maximale de l'instance.",
                              key=f"lam_{nom_instance}")
        ops = tuple(st.pills("Opérateurs de voisinage", OPERATEURS, selection_mode="multi",
                             default=OPERATEURS) or ())
N = len(coords) - 1

if not ops:
    st.info("Choisis au moins un opérateur.", icon=":material/info:")
    st.stop()


@st.cache_data
def lancer(n, B, init, graine, strategie, lam, ops):
    coords, p, D = charger(n)
    s0 = SOLUTIONS_INITIALES[init](D, p, B, graine)
    return s0, descente(D, p, B, s0, strategie, lam=lam, operateurs=ops, graine=graine)


@st.cache_data
def lancer_comparaison(n, B, init, nb, lam, ops, version=2):
    # `version` : à incrémenter quand `comparer` change de colonnes, pour que
    # Streamlit ne resserve pas un ancien résultat gardé en cache.
    coords, p, D = charger(n)
    return pd.DataFrame(comparer(D, p, B, range(nb), init, lam, ops))


@st.cache_data
def realisables(B):
    coords, p, D = charger(None)
    return enumerer_realisables(D, p, B)


def grand(x):
    """Affiche un (très) grand entier : exact s'il est lisible, sinon a × 10^b."""
    s = str(x)
    if len(s) <= 15:
        return f"{x:,}".replace(",", " ")
    return f"{s[0]},{s[1:3]} × 10^{len(s) - 1}"


def resume(sol):
    L = distance_tournee(sol, D)
    P = fonction_objectif(sol, p)
    return {"Gain": P, "Distance": round(L, 1), "Clients": len(sol),
            "Autonomie restante": round(B - L, 1), "Réalisable": L <= B + 1e-9,
            "f(S)": round(float(valeur_penalisee(P, L, B, lam)), 2)}


def figure_convergence(hist, titre):
    h = pd.DataFrame(hist)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=("Gain P", "Distance D"))
    fig.add_trace(go.Scatter(x=h["iteration"], y=h["gain"], mode="lines", showlegend=False,
                             line=dict(color=GRIS, width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=h["iteration"], y=h["distance"], mode="lines", showlegend=False,
                             line=dict(color=GRIS, width=1)), 2, 1)
    for op, d in h.groupby("operateur", sort=False):
        for ligne, col in ((1, "gain"), (2, "distance")):
            fig.add_trace(go.Scatter(x=d["iteration"], y=d[col], mode="markers", name=op,
                                     legendgroup=op, showlegend=ligne == 1,
                                     marker=dict(size=7, color=COULEUR_OP[op])), ligne, 1)
    fig.add_hline(y=B, line_dash="dash", line_color=SERIES[7], annotation_text="B", row=2, col=1)
    fig.update_xaxes(title_text="Itération", row=2, col=1)
    return style(fig, titre, 480, hovermode="x unified", margin=dict(t=100),
                 legend=dict(y=1.12))


s0, res = lancer(n, B, init, graine, STRATEGIES[nom_strat], lam, ops)
k0 = len(s0)
sol_f = res["solution"]

# ---------------------------------------------------------------- résultat
indicateurs(sol_f, p, D, B, res["temps"], reference=fonction_objectif(s0, p))
if res["repare"]:
    st.warning("La descente s'est arrêtée hors de la zone réalisable : solution réparée "
               "(augmente λ).", icon=":material/warning:")
usage = pd.Series([h["operateur"] for h in res["historique"][1:]]).value_counts()
st.caption(f"{nom_strat} · {res['iterations']} itérations · mouvements utilisés : "
           + (", ".join(f"{o} × {v}" for o, v in usage.items()) or "aucun"))
a, b = st.columns(2, gap="medium")
L0 = distance_tournee(s0, D)
with a:
    afficher(figure_tournees(coords, p, D, [s0] if s0 else [],
                             f"Solution initiale · gain {fonction_objectif(s0, p):.0f}, "
                             f"D = {L0:.0f}" + (" (dépasse B)" if L0 > B else ""),
                             couleur=GRIS, hauteur=500), key="init")
with b:
    afficher(figure_tournees(coords, p, D, [sol_f] if sol_f else [],
                             f"Après descente · gain {fonction_objectif(sol_f, p):.0f}, "
                             f"D = {distance_tournee(sol_f, D):.0f}", hauteur=500), key="final")
bloc_solution(sol_f)

st.write("")
onglets = st.tabs([":material/show_chart: Convergence", ":material/flag: Solution initiale",
                   ":material/hub: Voisinage", ":material/functions: Modélisation",
                   ":material/leaderboard: Comparaison"])

# =============================================================== convergence (Q9)
with onglets[0]:
    st.caption("Q9 · Même solution initiale, même fonction pénalisée : seule la règle de choix "
               "du voisin change. Chaque point est un mouvement accepté, coloré par opérateur.")
    lignes = []
    for col, (nom, strat) in zip(st.columns(2, gap="medium"), STRATEGIES.items()):
        _, r = lancer(n, B, init, graine, strat, lam, ops)
        lignes.append({"Stratégie": nom, **resume(r["solution"]), "Itérations": r["iterations"],
                       "Temps (s)": round(r["temps"], 3)})
        with col:
            afficher(figure_convergence(r["historique"], nom), key=f"cv_{strat}")
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.info("**Première amélioration** : chaque pas est rapide mais petit (ordre aléatoire). "
            "**Meilleure amélioration** : chaque pas balaie tout le voisinage, mais il en faut "
            "moins.", icon=":material/lightbulb:")

# =============================================================== solution initiale (Q10)
with onglets[1]:
    st.caption("Q10 · Solution imposée : on ajoute les clients un par un tant que le drone peut "
               "encore rentrer (D ≤ B), puis **un de plus**. La solution de départ dépasse B : "
               "c'est la pénalité qui ramène la descente dans la zone réalisable.")
    etapes = []
    for j, c in enumerate(s0):
        L = distance_tournee(s0[:j + 1], D)
        etapes.append({"Étape": j + 1, "Client ajouté": c, "Priorité": p[c],
                       "Distance (avec retour)": round(L, 1), "D ≤ B": L <= B})
    c1, c2 = st.columns([1, 1.4], gap="medium")
    with c1:
        st.markdown(f"**Construction de « {init} »**")
        st.dataframe(pd.DataFrame(etapes), hide_index=True, width="stretch", height=380)
    with c2:
        afficher(figure_tournees(coords, p, D, [s0] if s0 else [],
                                 f"Solution initiale · D = {L0:.0f} (B = {B:.0f})", hauteur=440),
                 key="q10")
    st.markdown("**Descente selon la solution initiale**")
    lignes = []
    for nom_init in SOLUTIONS_INITIALES:
        s, r = lancer(n, B, nom_init, graine, STRATEGIES[nom_strat], lam, ops)
        lignes.append({"Solution initiale": nom_init, "Gain initial": fonction_objectif(s, p),
                       "D initiale": round(distance_tournee(s, D), 1),
                       "Initiale réalisable": distance_tournee(s, D) <= B,
                       **{f"{k} final": v for k, v in resume(r["solution"]).items()
                          if k in ("Gain", "Distance", "Clients")},
                       "Itérations": r["iterations"]})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

# =============================================================== voisinage (Q7, Q8)
with onglets[2]:
    st.caption(f"Q7 · Les quatre opérateurs appliqués à la solution initiale ({k0} clients "
               f"sur {N}).")
    effets = {"insertion": ("sélection +1", "augmente toujours", "augmente"),
              "suppression": ("sélection −1", "diminue toujours", "diminue"),
              "remplacement": ("sélection (échange)", "p_entrant − p_sortant", "variable"),
              "inversion": ("ordre seulement", "inchangé", "variable (2-opt)")}
    tailles = taille_voisinage(k0, N)
    st.dataframe(pd.DataFrame([{"Opérateur": op, "Modifie": effets[op][0], "Effet sur P": effets[op][1],
                                "Effet sur D": effets[op][2], "Nombre de voisins": tailles[op]}
                               for op in OPERATEURS]), hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("##### :material/experiment: Essayer un opérateur")
        c1, c2 = st.columns([1, 3], gap="medium")
        with c1:
            op = st.selectbox("Opérateur", ops)
            tirage = st.number_input("Tirage", 0, 10_000, 0, help="Change le voisin tiré au hasard.")
        voisins = list(islice(generer_voisins(s0, N, np.random.default_rng(tirage), (op,)), 1))
        if not voisins:
            c2.warning("Aucun voisin pour cet opérateur avec cette solution.")
        else:
            mv = voisins[0]
            voisin = appliquer(s0, mv)
            dL, dP = delta(mv, tour_complet(s0), D.tolist(), list(p))
            with c1:
                st.code(f"mouvement = {mv}", language="python")
                st.metric("ΔP", f"{dP:+.0f}")
                st.metric("ΔD (calcul incrémental)", f"{dL:+.2f}")
                st.caption(f"Vérification par recalcul complet : "
                           f"{distance_tournee(voisin, D) - distance_tournee(s0, D):+.2f}")
            with c2:
                g, d = st.columns(2)
                with g:
                    afficher(figure_tournees(coords, p, D, [s0], "Avant", hauteur=420), key="q7a")
                with d:
                    afficher(figure_tournees(coords, p, D, [voisin] if voisin else [], "Après",
                                             couleur=SERIES[1], hauteur=420), key="q7b")

    st.markdown("##### :material/memory: Génération des voisins (Q8)")
    total = sum(tailles[o] for o in ops)
    c1, c2, c3 = st.columns(3)
    c1.metric("Voisins de la solution initiale", f"{total:,}".replace(",", " "), border=True)
    c2.metric("Mémoire si on les stocke tous", f"{total * (k0 + 1) * 8 / 1e6:.2f} Mo", border=True,
              help="nombre de voisins × (k+1) entiers × 8 octets")
    c3.metric("Mémoire avec le générateur", f"{N * 8 / 1e3:.1f} ko", border=True,
              help="seulement la liste des non visités, O(N)")
    st.caption("Le générateur `generer_voisins` produit les mouvements **un par un** (`yield`). "
               "Chaque mouvement est évalué en O(1) avec `delta` (seules les arêtes touchées "
               "changent), puis oublié. Les 10 premiers mouvements produits :")
    rng = np.random.default_rng(graine)
    tour0, Dl, pl = tour_complet(s0), D.tolist(), list(p)
    P0 = fonction_objectif(s0, p)
    lignes = []
    for mv in islice(generer_voisins(s0, N, rng, ops), 10):
        dL, dP = delta(mv, tour0, Dl, pl)
        lignes.append({"Mouvement": str(mv), "ΔP": dP, "ΔD": round(dL, 2),
                       "Δf": round(float(valeur_penalisee(P0 + dP, L0 + dL, B, lam)
                                         - valeur_penalisee(P0, L0, B, lam)), 2)})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

# =============================================================== modélisation (Q4 à Q6)
with onglets[3]:
    sous = st.tabs(["Espace de recherche", "Représentation", "Fonction objectif"])

    with sous[0]:
        st.caption("Q4 · Une solution est un **sous-ensemble ordonné** de k clients parmi N, "
                   "avec k libre de 0 à N.")
        st.latex(r"|E| = \sum_{k=0}^{N} \frac{N!}{(N-k)!} = \lfloor e \cdot N! \rfloor")
        c1, c2 = st.columns([1, 2], gap="medium")
        with c1:
            N4 = st.number_input("Nombre de clients N", 1, 1000, 10)
            E4 = taille_espace_recherche(N4)
            st.metric("|E| (exact)", grand(E4), border=True)
            st.metric("N! (tournées visitant TOUS les clients)", grand(math.factorial(N4)),
                      border=True)
            st.caption(f"|E| / N! = {E4 / math.factorial(N4):.6f} ≈ e = {math.e:.6f}")
        with c2:
            if N4 <= 15:
                lignes, cumul, terme = [], 0, 1
                for k in range(N4 + 1):
                    terme = 1 if k == 0 else terme * (N4 - k + 1)
                    cumul += terme
                    lignes.append({"k clients visités": k, "N!/(N-k)!": grand(terme),
                                   "Cumul": grand(cumul)})
                st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=320)
            else:
                st.info("Le détail par k est affiché jusqu'à N = 15.")

        tailles_n = list(range(1, 101))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tailles_n,
                                 y=[len(str(taille_espace_recherche(nn))) - 1 for nn in tailles_n],
                                 name="log10 |E|", line=dict(color=SERIES[0], width=2.5)))
        fig.add_trace(go.Scatter(x=tailles_n, y=[len(str(math.factorial(nn))) - 1 for nn in tailles_n],
                                 name="log10 N!", line=dict(color=SERIES[1], width=2.5, dash="dot")))
        afficher(style(fig, "Croissance factorielle (ordre de grandeur, en puissance de 10)", 320,
                       xaxis_title="N", yaxis_title="nombre de chiffres − 1",
                       hovermode="x unified"))

        st.markdown("##### Espace de recherche E et ensemble réalisable R (énoncé)")
        st.caption("R = { S ∈ E : D(S) ≤ B }. Comptage exact par énumération avec élagage "
                   "(possible seulement pour une dizaine de clients).")
        B4 = st.slider("Autonomie B", 50, 400, 180, 10, key="B4")
        par_k, opt = realisables(float(B4))
        N10 = len(par_k) - 1
        E_k = [math.perm(N10, k) for k in range(N10 + 1)]
        c1, c2, c3 = st.columns(3)
        c1.metric("|E|", grand(sum(E_k)), border=True)
        c2.metric("|R| (réalisables)", grand(sum(par_k)), border=True)
        c3.metric("Part réalisable", f"{100 * sum(par_k) / sum(E_k):.4f} %", border=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=E_k, name="E (toutes)", marker_color=GRIS))
        fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=[max(v, 0) for v in par_k],
                             name="R (réalisables)", marker_color=SERIES[0]))
        afficher(style(fig, "", 320, barmode="overlay", yaxis_type="log",
                       xaxis_title="k clients visités", yaxis_title="nombre (échelle log)"))
        st.success(f"Optimum exact pour B = {B4} : tournée {texte_tournee(opt['solution'])}, "
                   f"gain {opt['gain']:.0f}, distance {opt['distance']:.2f}",
                   icon=":material/emoji_events:")

    with sous[1]:
        st.caption("Q5 · Liste Python des clients visités, dans l'ordre, **sans le dépôt**. "
                   "Le dépôt est ajouté seulement au calcul : `tour = [0] + solution + [0]`.")
        defaut = "3, 5, 2, 8" if n is None else ", ".join(map(str, glouton_strategie1(D, p, B)[:8]))
        texte = st.text_input("Solution (identifiants séparés par des virgules)", defaut,
                              key=f"sol5_{nom_instance}")
        try:
            solution = [int(x) for x in texte.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            solution = None
        if solution is None:
            st.error("Uniquement des entiers séparés par des virgules.")
        elif not est_valide(solution, N):
            st.error(f"Solution invalide : identifiants entre 1 et {N}, sans dépôt (0) "
                     "et sans doublon.")
        else:
            L = distance_tournee(solution, D)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Gain P", f"{fonction_objectif(solution, p):.0f}", border=True)
            c2.metric("Distance D", f"{L:.1f}", border=True)
            c3.metric("Autonomie restante", f"{B - L:.1f}", border=True)
            c4.metric("Réalisable", "oui" if L <= B else "non", border=True)
            c1, c2 = st.columns([1, 1.4], gap="medium")
            c1.code(f"solution    = {solution}\n"
                    f"tour        = {tour_complet(solution)}\n"
                    f"non visités = {clients_non_visites(solution, N)[:30]}"
                    f"{' ...' if N - len(solution) > 30 else ''}", language="python",
                    wrap_lines=True)
            with c2:
                afficher(figure_tournees(coords, p, D, [solution] if solution else [],
                                         "Tournée représentée", hauteur=460), key="q5")

    with sous[2]:
        st.caption("Q6 · Fonction objectif pénalisée, à **maximiser** : une solution qui dépasse "
                   "B n'est pas interdite pendant la recherche, mais elle perd λ par unité de "
                   "distance en trop.")
        st.latex(r"f(S) = P(S) - \lambda \cdot \max(0,\ D(S) - B)")
        lam6 = st.slider("λ (pénalité par unité de distance en trop)", 0.0, 5 * lam_def, lam_def,
                         lam_def / 20, key=f"lam6_{nom_instance}")
        st.caption(f"λ par défaut = priorité maximale = {lam_def:.0f}")
        exemples = {
            "Initiale imposée (graine 0)": solution_initiale_imposee(D, B, 0),
            "Initiale imposée (graine 1)": solution_initiale_imposee(D, B, 1),
            "Glouton S1": glouton_strategie1(D, p, B),
            "Glouton S2": glouton_strategie2(D, p, B),
        }
        lignes = []
        for nom, s in exemples.items():
            P, L = fonction_objectif(s, p), distance_tournee(s, D)
            lignes.append({"Solution": nom, "Clients": len(s), "Gain P": P,
                           "Distance D": round(L, 1),
                           "Excès max(0, D−B)": round(depassement(L, B), 1),
                           "Réalisable": L <= B,
                           "f(S)": round(float(valeur_penalisee(P, L, B, lam6)), 2)})
        st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        # forme de f pour un gain fixé : plate jusqu'à B puis chute de pente -lambda
        P_ref = lignes[2]["Gain P"]
        xs = np.linspace(0, 1.5 * B, 300)
        fig = go.Figure()
        for k, facteur in enumerate([0.25, 1, 4]):
            fig.add_trace(go.Scatter(x=xs, y=valeur_penalisee(P_ref, xs, B, facteur * lam6),
                                     name=f"λ × {facteur}", line=dict(color=SERIES[k], width=2.5)))
        fig.add_vline(x=B, line_dash="dash", line_color=GRIS, annotation_text="B")
        afficher(style(fig, f"f en fonction de la distance, pour un gain fixé P = {P_ref:.0f}",
                       340, xaxis_title="Distance D(S)", yaxis_title="f(S)",
                       hovermode="x unified"))

# =============================================================== comparaison (Q11)
with onglets[4]:
    st.caption("Q11 · La descente (plusieurs graines) face aux méthodes constructives.")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    nb = c1.slider("Nombre de graines pour la descente", 1, 20, 10)
    lancer_cmp = c2.button("Lancer la comparaison", type="primary", icon=":material/play_arrow:",
                           width="stretch")
    if lancer_cmp or n is None:
        with st.spinner("Calcul en cours..."):
            df = lancer_comparaison(n, B, init, nb, lam, ops)
        stats = (df.groupby("Méthode", sort=False)
                 .agg(**{"Gain moyen": ("Gain", "mean"), "Gain max": ("Gain", "max"),
                         "Écart-type gain": ("Gain", "std"), "Distance moyenne": ("Distance", "mean"),
                         "Clients moyens": ("Clients", "mean"),
                         "Autonomie restante moy.": ("Autonomie restante", "mean"),
                         "Temps moyen (s)": ("Temps (s)", "mean")})
                 .round(2).reset_index())
        c1, c2 = st.columns([1.3, 1], gap="medium")
        with c1:
            st.dataframe(stats, hide_index=True, width="stretch")
            colonnes = [c for c in ("Méthode", "Graine", "Gain", "Distance", "Clients", "Tournée")
                        if c in df.columns]
            meilleures = df.loc[df.groupby("Méthode", sort=False)["Gain"].idxmax(), colonnes]
            st.markdown("**Meilleure solution de chaque méthode**")
            st.dataframe(meilleures.round(1), hide_index=True, width="stretch",
                         column_config={"Tournée": st.column_config.TextColumn(width="large")})
        with c2:
            fig = go.Figure()
            for k, (m, d) in enumerate(df.groupby("Méthode", sort=False)):
                fig.add_trace(go.Box(y=d["Gain"], name=m.replace(" - ", "<br>"),
                                     marker_color=SERIES[k], boxpoints="all"))
            afficher(style(fig, f"Gain obtenu ({nb} graines)", 420, legende=False))
        with st.expander("Toutes les exécutions"):
            st.dataframe(df.round(2), hide_index=True, width="stretch")
    else:
        st.info("Sur les grandes instances, la comparaison prend quelques secondes à une minute.",
                icon=":material/schedule:")
