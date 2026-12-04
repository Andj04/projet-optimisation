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
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Recherche locale (Q4 à Q11)")
st.caption("Partie 5 (Q4 à Q6) : modélisation commune aux métaheuristiques. "
           "Partie 6 (Q7 à Q11) : la descente.")

COULEUR_OP = dict(zip(("initiale",) + OPERATEURS, [GRIS] + SERIES[:4]))
STRATEGIES = {"Première amélioration": "premiere", "Meilleure amélioration": "meilleure"}

# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance, n, B = choisir_instance("_rl")
    init = st.selectbox("Solution initiale (Q10)", list(SOLUTIONS_INITIALES))
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0)
    coords, p, D = charger(n)
    lam_def = lambda_par_defaut(p)
    lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4,
                          help="Par défaut : priorité maximale de l'instance.",
                          key=f"lam_{nom_instance}")
    ops = tuple(st.multiselect("Opérateurs de voisinage", OPERATEURS, default=OPERATEURS))
N = len(coords) - 1

if not ops:
    st.info("Choisis au moins un opérateur.")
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


def grand(x):
    """Affiche un (très) grand entier : exact s'il est lisible, sinon a × 10^b."""
    s = str(x)
    if len(s) <= 15:
        return f"{x:,}".replace(",", " ")
    return f"{s[0]},{s[1:3]} × 10^{len(s) - 1}"


@st.cache_data
def realisables(B):
    coords, p, D = charger(None)
    return enumerer_realisables(D, p, B)


def resume(sol):
    L = distance_tournee(sol, D)
    P = fonction_objectif(sol, p)
    return {"Gain": P, "Distance": round(L, 1), "Clients": len(sol),
            "Autonomie restante": round(B - L, 1), "Réalisable": L <= B + 1e-9,
            "f(S)": round(float(valeur_penalisee(P, L, B, lam)), 2)}


def figure_convergence(hist, titre):
    h = pd.DataFrame(hist)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Gain P", "Distance D"))
    fig.add_trace(go.Scatter(x=h["iteration"], y=h["gain"], mode="lines", showlegend=False,
                             line=dict(color=GRIS, width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=h["iteration"], y=h["distance"], mode="lines", showlegend=False,
                             line=dict(color=GRIS, width=1)), 2, 1)
    for op, d in h.groupby("operateur", sort=False):
        for ligne, col in ((1, "gain"), (2, "distance")):
            fig.add_trace(go.Scatter(x=d["iteration"], y=d[col], mode="markers", name=op,
                                     legendgroup=op, showlegend=ligne == 1,
                                     marker=dict(size=6, color=COULEUR_OP[op])), ligne, 1)
    fig.add_hline(y=B, line_dash="dash", line_color=SERIES[7], annotation_text="B", row=2, col=1)
    fig.update_layout(title=titre, height=460, margin=dict(l=10, r=10, t=60, b=10),
                      hovermode="x unified")
    fig.update_xaxes(title_text="Itération", row=2, col=1)
    return fig


s0, res = lancer(n, B, init, graine, "premiere", lam, ops)
k0 = len(s0)

onglets = st.tabs(["Q4 · Espace de recherche", "Q5 · Représentation", "Q6 · Fonction objectif",
                   "Q7 · Opérateurs", "Q8 · Génération des voisins", "Q9 · Stratégies",
                   "Q10 · Solution initiale", "Q11 · Résultats et comparaison"])

# =============================================================== Q4
with onglets[0]:
    st.markdown(r"Une solution est un **sous-ensemble ordonné** de $k$ clients parmi $N$, "
                r"avec $k$ libre de $0$ à $N$ : "
                r"$|E| = \sum_{k=0}^{N} \frac{N!}{(N-k)!} = \lfloor e \cdot N! \rfloor$")
    c1, c2 = st.columns([1, 2])
    with c1:
        N4 = st.number_input("Nombre de clients N", 1, 1000, 10)
        E4 = taille_espace_recherche(N4)
        st.metric("|E| (exact)", grand(E4))
        st.metric("N! (tournées visitant TOUS les clients)", grand(math.factorial(N4)))
        st.caption(f"|E| / N! = {E4 / math.factorial(N4):.6f} ≈ e = {math.e:.6f}")
    with c2:
        if N4 <= 15:
            lignes, cumul, terme = [], 0, 1
            for k in range(N4 + 1):
                terme = 1 if k == 0 else terme * (N4 - k + 1)
                cumul += terme
                lignes.append({"k clients visités": k, "N!/(N-k)!": grand(terme),
                               "Cumul": grand(cumul)})
            st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=300)
        else:
            st.info("Le détail par k est affiché jusqu'à N = 15.")

    tailles = list(range(1, 101))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tailles, y=[len(str(taille_espace_recherche(nn))) - 1 for nn in tailles],
                             name="log10 |E|", line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=tailles, y=[len(str(math.factorial(nn))) - 1 for nn in tailles],
                             name="log10 N!", line=dict(color=SERIES[1], width=2, dash="dot")))
    fig.update_layout(title="Croissance factorielle (ordre de grandeur, en puissance de 10)",
                      height=320, xaxis_title="N", yaxis_title="nombre de chiffres - 1",
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Espace de recherche E et ensemble réalisable R (instance de l'énoncé)")
    st.caption("R = { S ∈ E : D(S) ≤ B }. Comptage exact par énumération avec élagage "
               "(possible seulement pour une dizaine de clients).")
    B4 = st.slider("Autonomie B", 50, 400, 180, 10, key="B4")
    par_k, opt = realisables(float(B4))
    N10 = len(par_k) - 1
    E_k = [math.perm(N10, k) for k in range(N10 + 1)]
    c1, c2, c3 = st.columns(3)
    c1.metric("|E|", grand(sum(E_k)))
    c2.metric("|R| (réalisables)", grand(sum(par_k)))
    c3.metric("Part réalisable", f"{100 * sum(par_k) / sum(E_k):.4f} %")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=E_k, name="E (toutes)", marker_color=GRIS))
    fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=[max(v, 0) for v in par_k],
                         name="R (réalisables)", marker_color=SERIES[0]))
    fig.update_layout(barmode="overlay", height=320, yaxis_type="log",
                      xaxis_title="k clients visités", yaxis_title="nombre (échelle log)",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.success(f"Optimum exact pour B = {B4} : tournée {tour_complet(opt['solution'])}, "
               f"gain {opt['gain']:.0f}, distance {opt['distance']:.2f}")

# =============================================================== Q5
with onglets[1]:
    st.markdown("**Représentation : liste Python des clients visités, dans l'ordre, "
                "sans le dépôt.** Le dépôt est ajouté seulement au calcul : "
                "`tour = [0] + solution + [0]`.")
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
        c1.metric("Gain P", f"{fonction_objectif(solution, p):.0f}")
        c2.metric("Distance D", f"{L:.1f}")
        c3.metric("Autonomie restante", f"{B - L:.1f}")
        c4.metric("Réalisable", "oui" if L <= B else "non")
        st.code(f"solution    = {solution}\n"
                f"tour        = {tour_complet(solution)}\n"
                f"non visités = {clients_non_visites(solution, N)[:30]}"
                f"{' ...' if N - len(solution) > 30 else ''}", language="python")
        st.plotly_chart(figure_tournees(coords, p, D, [solution] if solution else [],
                                        "Tournée représentée"), width="stretch")

# =============================================================== Q6
with onglets[2]:
    st.markdown(r"$f(S) = P(S) - \lambda \cdot \max(0,\ D(S) - B)$ à **maximiser**.")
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
        lignes.append({"Solution": nom, "Clients": len(s), "Gain P": P, "Distance D": round(L, 1),
                       "Excès max(0, D-B)": round(depassement(L, B), 1),
                       "Réalisable": L <= B, "f(S)": round(float(valeur_penalisee(P, L, B, lam6)), 2)})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

    # forme de f pour un gain fixé : plate jusqu'à B puis chute de pente -lambda
    P_ref = lignes[2]["Gain P"]
    xs = np.linspace(0, 1.5 * B, 300)
    fig = go.Figure()
    for k, facteur in enumerate([0.25, 1, 4]):
        fig.add_trace(go.Scatter(x=xs, y=valeur_penalisee(P_ref, xs, B, facteur * lam6),
                                 name=f"λ × {facteur}", line=dict(color=SERIES[k], width=2)))
    fig.add_vline(x=B, line_dash="dash", line_color=GRIS, annotation_text="B")
    fig.update_layout(title=f"f en fonction de la distance, pour un gain fixé P = {P_ref:.0f}",
                      height=340, xaxis_title="Distance D(S)", yaxis_title="f(S)",
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

# =============================================================== Q7
with onglets[3]:
    st.markdown(f"Voisinage de la solution initiale ({k0} clients sur {N}).")
    effets = {"insertion": ("sélection +1", "augmente toujours", "augmente"),
              "suppression": ("sélection -1", "diminue toujours", "diminue"),
              "remplacement": ("sélection (échange)", "p_entrant - p_sortant", "variable"),
              "inversion": ("ordre seulement", "inchangé", "variable (2-opt)")}
    tailles = taille_voisinage(k0, N)
    st.dataframe(pd.DataFrame([{"Opérateur": op, "Modifie": effets[op][0], "Effet sur P": effets[op][1],
                                "Effet sur D": effets[op][2], "Nombre de voisins": tailles[op]}
                               for op in OPERATEURS]), hide_index=True, width="stretch")

    st.subheader("Essayer un opérateur")
    c1, c2 = st.columns([1, 3])
    with c1:
        op = st.selectbox("Opérateur", ops)
        tirage = st.number_input("Tirage", 0, 10_000, 0, help="Change le voisin tiré au hasard.")
    voisins = [mv for mv in islice(generer_voisins(s0, N, np.random.default_rng(tirage), (op,)), 1)]
    if not voisins:
        st.warning("Aucun voisin pour cet opérateur avec cette solution.")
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
            a, b = st.columns(2)
            a.plotly_chart(figure_tournees(coords, p, D, [s0], "Avant"), width="stretch", key="q7a")
            b.plotly_chart(figure_tournees(coords, p, D, [voisin] if voisin else [], "Après"),
                           width="stretch", key="q7b")

# =============================================================== Q8
with onglets[4]:
    total = sum(tailles[o] for o in ops)
    c1, c2, c3 = st.columns(3)
    c1.metric("Voisins de la solution initiale", f"{total:,}".replace(",", " "))
    c2.metric("Mémoire si on les stocke tous", f"{total * (k0 + 1) * 8 / 1e6:.2f} Mo",
              help="nombre de voisins × (k+1) entiers × 8 octets")
    c3.metric("Mémoire avec le générateur", f"{N * 8 / 1e3:.1f} ko",
              help="seulement la liste des non visités, O(N)")
    st.markdown("Le générateur `generer_voisins` produit les mouvements **un par un** "
                "(`yield`). Chaque mouvement est évalué en O(1) avec `delta` (seules les "
                "arêtes touchées changent), puis oublié. Les 10 premiers mouvements produits :")
    rng = np.random.default_rng(graine)
    tour0, Dl, pl = tour_complet(s0), D.tolist(), list(p)
    lignes = []
    for mv in islice(generer_voisins(s0, N, rng, ops), 10):
        dL, dP = delta(mv, tour0, Dl, pl)
        L0, P0 = distance_tournee(s0, D), fonction_objectif(s0, p)
        lignes.append({"Mouvement": str(mv), "ΔP": dP, "ΔD": round(dL, 2),
                       "Δf": round(float(valeur_penalisee(P0 + dP, L0 + dL, B, lam)
                                         - valeur_penalisee(P0, L0, B, lam)), 2)})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

# =============================================================== Q9
with onglets[5]:
    st.markdown("Même solution initiale, même fonction pénalisée : seule la règle de choix du voisin change.")
    cols = st.columns(2)
    lignes = []
    for col, (nom, strat) in zip(cols, STRATEGIES.items()):
        _, r = lancer(n, B, init, graine, strat, lam, ops)
        lignes.append({"Stratégie": nom, **resume(r["solution"]), "Itérations": r["iterations"],
                       "Temps (s)": round(r["temps"], 3)})
        with col:
            st.plotly_chart(figure_convergence(r["historique"], nom), width="stretch", key=f"cv_{strat}")
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption("Première amélioration : chaque pas est rapide mais petit (ordre aléatoire). "
               "Meilleure amélioration : chaque pas balaie tout le voisinage, mais il en faut moins.")

# =============================================================== Q10
with onglets[6]:
    st.markdown("**Solution imposée :** on ajoute les clients un par un en fin de tournée tant que "
                "le drone peut encore rentrer au dépôt (D ≤ B), puis **un de plus** : la solution "
                "de départ dépasse B. C'est la pénalité qui ramène la descente dans la zone réalisable.")
    etapes, L = [], 0.0
    for j, c in enumerate(s0):
        L = distance_tournee(s0[:j + 1], D)
        etapes.append({"Étape": j + 1, "Client ajouté": c, "Priorité": p[c],
                       "Distance (avec retour)": round(L, 1), "D ≤ B": L <= B})
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"Construction de « {init} » :")
        st.dataframe(pd.DataFrame(etapes), hide_index=True, width="stretch", height=360)
    with c2:
        st.plotly_chart(figure_tournees(coords, p, D, [s0] if s0 else [],
                                        f"Solution initiale - D = {distance_tournee(s0, D):.0f} (B = {B:.0f})"),
                        width="stretch", key="q10")
    st.subheader("Descente selon la solution initiale")
    lignes = []
    for nom_init in SOLUTIONS_INITIALES:
        s, r = lancer(n, B, nom_init, graine, "premiere", lam, ops)
        lignes.append({"Solution initiale": nom_init, "Gain initial": fonction_objectif(s, p),
                       "D initiale": round(distance_tournee(s, D), 1),
                       "Initiale réalisable": distance_tournee(s, D) <= B,
                       **{f"{k} final": v for k, v in resume(r["solution"]).items()
                          if k in ("Gain", "Distance", "Clients")},
                       "Itérations": r["iterations"]})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

# =============================================================== Q11
with onglets[7]:
    nom_strat = st.radio("Stratégie", list(STRATEGIES), horizontal=True)
    _, r = lancer(n, B, init, graine, STRATEGIES[nom_strat], lam, ops)
    if r["repare"]:
        st.warning("La descente s'est arrêtée hors de la zone réalisable : solution réparée "
                   "(augmente λ).")
    usage = pd.Series([h["operateur"] for h in r["historique"][1:]]).value_counts()
    st.markdown(f"**{r['iterations']} itérations**, {r['temps']:.3f} s. Mouvements utilisés : " +
                (", ".join(f"{o} × {v}" for o, v in usage.items()) or "aucun"))
    a, b = st.columns(2)
    a.plotly_chart(figure_tournees(coords, p, D, [s0] if s0 else [],
                                   f"Initiale - gain {fonction_objectif(s0, p):.0f}, D = {distance_tournee(s0, D):.0f}"),
                   width="stretch", key="q11a")
    b.plotly_chart(figure_tournees(coords, p, D, [r["solution"]] if r["solution"] else [],
                                   f"Après descente - gain {fonction_objectif(r['solution'], p):.0f}, "
                                   f"D = {distance_tournee(r['solution'], D):.0f}"),
                   width="stretch", key="q11b")
    sol_f = r["solution"]
    st.markdown("**Solutions (tournées complètes, dépôt compris)**")
    st.dataframe(pd.DataFrame([
        {"": "Initiale", "Tournée": texte_tournee(s0), "Clients": len(s0),
         "Gain": fonction_objectif(s0, p), "Distance": round(distance_tournee(s0, D), 1),
         "Réalisable": distance_tournee(s0, D) <= B},
        {"": "Après descente", "Tournée": texte_tournee(sol_f), "Clients": len(sol_f),
         "Gain": fonction_objectif(sol_f, p), "Distance": round(distance_tournee(sol_f, D), 1),
         "Réalisable": distance_tournee(sol_f, D) <= B},
    ]), hide_index=True, width="stretch",
        column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.code(f"solution = {sol_f}", language="python")

    st.subheader("Comparaison avec les méthodes constructives")
    nb = st.slider("Nombre de graines pour la descente", 1, 20, 10)
    if st.button("Lancer la comparaison", type="primary") or n is None:
        with st.spinner("Calcul en cours..."):
            df = lancer_comparaison(n, B, init, nb, lam, ops)
        stats = (df.groupby("Méthode", sort=False)
                 .agg(**{"Gain moyen": ("Gain", "mean"), "Gain max": ("Gain", "max"),
                         "Écart-type gain": ("Gain", "std"), "Distance moyenne": ("Distance", "mean"),
                         "Clients moyens": ("Clients", "mean"),
                         "Autonomie restante moy.": ("Autonomie restante", "mean"),
                         "Temps moyen (s)": ("Temps (s)", "mean")})
                 .round(2).reset_index())
        st.dataframe(stats, hide_index=True, width="stretch")
        st.markdown("**Meilleure solution trouvée par chaque méthode**")
        colonnes = [c for c in ("Méthode", "Graine", "Gain", "Distance", "Clients", "Tournée")
                    if c in df.columns]
        meilleures = df.loc[df.groupby("Méthode", sort=False)["Gain"].idxmax(), colonnes]
        st.dataframe(meilleures.round(1), hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        fig = go.Figure()
        for k, (m, d) in enumerate(df.groupby("Méthode", sort=False)):
            fig.add_trace(go.Box(y=d["Gain"], name=m, marker_color=SERIES[k], boxpoints="all"))
        fig.update_layout(title=f"Gain obtenu ({nb} graines pour la descente)", height=380,
                          showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
        with st.expander("Toutes les exécutions"):
            st.dataframe(df.round(2), hide_index=True, width="stretch")
    else:
        st.info("Sur les grandes instances, la comparaison prend quelques secondes à une minute.")
