"""Page Q7 à Q11 : recherche locale (descente) sur la fonction objectif pénalisée."""
from itertools import islice

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import (distance_tournee, fonction_objectif, valeur_penalisee,
                    lambda_par_defaut, tour_complet, texte_tournee)
from recherche_locale import (OPERATEURS, SOLUTIONS_INITIALES, appliquer, delta,
                              taille_voisinage, generer_voisins, descente, comparer)
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Recherche locale - descente (Q7 à Q11)")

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

onglets = st.tabs(["Q7 · Opérateurs", "Q8 · Génération des voisins", "Q9 · Stratégies",
                   "Q10 · Solution initiale", "Q11 · Résultats et comparaison"])

# =============================================================== Q7
with onglets[0]:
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
with onglets[1]:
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
with onglets[2]:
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
with onglets[3]:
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
with onglets[4]:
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
