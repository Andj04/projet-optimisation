"""Page Q12 à Q15 : recuit simulé."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, lambda_par_defaut, texte_tournee
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import (parametres_par_defaut, recuit_simule, balayage_parametres,
                           comparer_avec_recuit)
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Recuit simulé (Q12 à Q15)")

# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance, n, B = choisir_instance("_rs")
    coords, p, D = charger(n)
    N = len(coords) - 1
    defaut = parametres_par_defaut(p, N)
    init = st.selectbox("Solution initiale", list(SOLUTIONS_INITIALES))
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0)
    cle = f"_{nom_instance}"
    T_init = st.number_input("Température initiale T_init", 0.01, value=round(defaut["T_init"], 2),
                             help="Par défaut : perdre un client moyen est accepté à 80 %.",
                             key="Ti" + cle)
    T_fin = st.number_input("Température finale T_fin", 0.001, value=round(defaut["T_fin"], 3),
                            help="Par défaut : perdre le plus petit client n'est accepté qu'à 0,1 %.",
                            key="Tf" + cle)
    alpha = st.slider("Coefficient de refroidissement α", 0.50, 0.999, 0.95, 0.005, key="a" + cle)
    max_iter = st.number_input("MaxIter (itérations par palier)", 1, 1_000_000,
                               defaut["max_iter"], key="mi" + cle)
    lam_def = lambda_par_defaut(p)
    lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4, key="l" + cle)
    ops = tuple(st.multiselect("Opérateurs de voisinage", OPERATEURS, default=OPERATEURS))

if not ops:
    st.info("Choisis au moins un opérateur.")
    st.stop()
if T_fin >= T_init:
    st.warning("T_fin doit être inférieure à T_init.")
    st.stop()
paliers = int(np.ceil(np.log(T_fin / T_init) / np.log(alpha)))
st.caption(f"{paliers} paliers de température × {max_iter} itérations = "
           f"{paliers * max_iter:,} itérations au total".replace(",", " "))


@st.cache_data
def lancer(n, B, init, graine, T_init, T_fin, alpha, max_iter, lam, ops):
    coords, p, D = charger(n)
    s0 = SOLUTIONS_INITIALES[init](D, p, B, graine)
    return s0, recuit_simule(D, p, B, s0, T_init, T_fin, alpha, max_iter, lam, ops, graine)


@st.cache_data
def lancer_balayage(n, B, init, facteurs, alphas, nb, lam, ops):
    coords, p, D = charger(n)
    return pd.DataFrame(balayage_parametres(D, p, B, facteurs, alphas, range(nb), init, lam, ops))


@st.cache_data
def lancer_comparaison(n, B, init, nb, lam, ops, params, version=2):
    # `version` : à incrémenter quand les colonnes de la comparaison changent (cache).
    coords, p, D = charger(n)
    return pd.DataFrame(comparer_avec_recuit(D, p, B, range(nb), init, lam, ops, dict(params)))


s0, res = lancer(n, B, init, graine, T_init, T_fin, alpha, max_iter, lam, ops)
h = pd.DataFrame(res["historique"])

onglets = st.tabs(["Q12 · Sortir des optima locaux", "Q13 · Exécution",
                   "Q14 · Effet des paramètres", "Q15 · Comparaison avec la descente"])

# =============================================================== Q12
with onglets[0]:
    st.markdown("Un voisin **moins bon** (Δ = f(Y) − f(S) ≤ 0) est accepté avec la probabilité "
                "**p = exp(Δ / T)**, toujours > 0. Quand T est grande, presque tout passe "
                "(exploration). Quand T baisse, seules les améliorations passent (comme la descente).")
    deltas = np.linspace(-5 * defaut["T_init"], 0, 200)
    fig = go.Figure()
    for k, T in enumerate([T_init, T_init * alpha ** (paliers // 3),
                           T_init * alpha ** (2 * paliers // 3), T_fin]):
        fig.add_trace(go.Scatter(x=deltas, y=np.exp(deltas / T), name=f"T = {T:.2f}",
                                 line=dict(color=SERIES[k], width=2)))
    fig.update_layout(title="Probabilité d'accepter une dégradation", height=340,
                      xaxis_title="Δ = f(Y) − f(S)  (≤ 0 : voisin moins bon)",
                      yaxis_title="p = exp(Δ / T)", margin=dict(l=10, r=10, t=50, b=10),
                      hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.markdown("Sur l'exécution courante : part des **dégradations acceptées** à chaque palier. "
                "Elle est forte au début, puis tend vers 0. C'est ce qui permet de quitter un "
                "optimum local (par exemple supprimer un client pour en insérer deux autres).")
    fig = go.Figure(go.Scatter(x=h["temperature"], y=100 * h["taux_degradations_acceptees"],
                               mode="lines+markers", line=dict(color=SERIES[1], width=2),
                               marker=dict(size=4)))
    fig.update_layout(height=300, xaxis_title="Température (échelle log)", xaxis_type="log",
                      xaxis_autorange="reversed", yaxis_title="% dégradations acceptées",
                      margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

# =============================================================== Q13
with onglets[1]:
    s = res["solution"]
    L = distance_tournee(s, D)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Gain", f"{fonction_objectif(s, p):.0f}")
    c2.metric("Distance", f"{L:.1f}")
    c3.metric("Clients livrés", len(s))
    c4.metric("Autonomie restante", f"{B - L:.1f}")
    c5.metric("Temps", f"{res['temps']:.2f} s")
    if res["repare"]:
        st.warning("Aucune solution réalisable rencontrée : solution réparée (augmente λ).")

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Gain : solution courante et meilleure réalisable",
                                        "Distance de la solution courante", "Température"))
    fig.add_trace(go.Scatter(x=h["palier"], y=h["gain"], name="Gain courant",
                             line=dict(color=SERIES[0], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["meilleur_gain"], name="Meilleur gain réalisable",
                             line=dict(color=SERIES[2], width=2, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["distance"], name="Distance",
                             line=dict(color=SERIES[1], width=2)), 2, 1)
    fig.add_hline(y=B, line_dash="dash", line_color=SERIES[7], annotation_text="B", row=2, col=1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["temperature"], name="T",
                             line=dict(color=GRIS, width=2)), 3, 1)
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    fig.update_xaxes(title_text="Palier de température", row=3, col=1)
    st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    a.plotly_chart(figure_tournees(coords, p, D, [s0] if s0 else [],
                                   f"Initiale - gain {fonction_objectif(s0, p):.0f}, "
                                   f"D = {distance_tournee(s0, D):.0f}"), width="stretch", key="rs_a")
    b.plotly_chart(figure_tournees(coords, p, D, [s] if s else [],
                                   f"Recuit - gain {fonction_objectif(s, p):.0f}, D = {L:.0f}"),
                   width="stretch", key="rs_b")

    st.markdown("**Solutions (tournées complètes, dépôt compris)**")
    lignes_sol = []
    for nom_sol, sol_x in (("Initiale", s0), ("Après recuit simulé", s)):
        L_x = distance_tournee(sol_x, D)
        lignes_sol.append({"": nom_sol, "Tournée": texte_tournee(sol_x), "Clients": len(sol_x),
                           "Gain": fonction_objectif(sol_x, p), "Distance": round(L_x, 1),
                           "Réalisable": L_x <= B + 1e-9})
    st.dataframe(pd.DataFrame(lignes_sol), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.code(f"solution = {s}", language="python")

# =============================================================== Q14
with onglets[2]:
    st.markdown("On fait varier **T_init** (multiple de la valeur par défaut) et **α**, les autres "
                "paramètres restant fixes. Chaque combinaison est lancée avec plusieurs graines.")
    c1, c2, c3 = st.columns(3)
    facteurs = tuple(c1.multiselect("Facteurs de T_init", [0.01, 0.1, 1.0, 10.0, 100.0],
                                    default=[0.1, 1.0, 10.0]))
    alphas = tuple(c2.multiselect("Valeurs de α", [0.5, 0.8, 0.9, 0.95, 0.99],
                                  default=[0.8, 0.9, 0.95, 0.99]))
    nb = c3.slider("Graines", 1, 20, 5 if n else 10, key="nb14")
    if facteurs and alphas and st.button("Lancer le balayage", type="primary"):
        with st.spinner("Calcul en cours..."):
            df = lancer_balayage(n, B, init, facteurs, alphas, nb, lam, ops)
        st.session_state["q14"] = df
    df = st.session_state.get("q14")
    if df is not None:
        stats = (df.groupby(["Facteur T_init", "alpha"])
                 .agg(**{"Gain moyen": ("Gain", "mean"), "Gain max": ("Gain", "max"),
                         "Écart-type": ("Gain", "std"), "Paliers": ("Paliers", "mean"),
                         "Itérations": ("Itérations", "mean"), "Temps moyen (s)": ("Temps (s)", "mean")})
                 .round(2).reset_index())
        c1, c2 = st.columns(2)
        for col, mesure, echelle in ((c1, "Gain moyen", "Blues"), (c2, "Temps moyen (s)", "Oranges")):
            grille = stats.pivot(index="Facteur T_init", columns="alpha", values=mesure)
            fig = go.Figure(go.Heatmap(z=grille.values, x=[str(a) for a in grille.columns],
                                       y=[f"× {f}" for f in grille.index], colorscale=echelle,
                                       text=grille.values.round(1), texttemplate="%{text}"))
            fig.update_layout(title=mesure, height=320, xaxis_title="α", yaxis_title="T_init",
                              margin=dict(l=10, r=10, t=50, b=10))
            col.plotly_chart(fig, width="stretch")
        st.dataframe(stats, hide_index=True, width="stretch")

# =============================================================== Q15
with onglets[3]:
    st.markdown("Mêmes instances, même B, même λ, **mêmes solutions initiales** (mêmes graines) "
                "pour la descente et le recuit.")
    nb15 = st.slider("Graines", 1, 20, 10, key="nb15")
    params = (("T_init", T_init), ("T_fin", T_fin), ("alpha", alpha), ("max_iter", max_iter))
    if st.button("Lancer la comparaison", type="primary", key="b15") or n is None:
        with st.spinner("Calcul en cours..."):
            df = lancer_comparaison(n, B, init, nb15, lam, ops, params)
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
        st.dataframe(df.loc[df.groupby("Méthode", sort=False)["Gain"].idxmax(), colonnes].round(1),
                     hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        fig = go.Figure()
        for k, (m, d) in enumerate(df.groupby("Méthode", sort=False)):
            fig.add_trace(go.Box(y=d["Gain"], name=m, marker_color=SERIES[k], boxpoints="all"))
        fig.update_layout(title=f"Gain obtenu ({nb15} graines)", height=380, showlegend=False,
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Sur les grandes instances, la comparaison peut prendre une à plusieurs minutes.")
