"""Page Recuit simulé (Q12 à Q15)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, lambda_par_defaut
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import (parametres_par_defaut, recuit_simule, balayage_parametres,
                           comparer_avec_recuit)
from visualisation import (SERIES, GRIS, charger, choisir_instance, figure_tournees, afficher,
                           style, entete, indicateurs, bloc_solution)

entete("Recuit simulé",
       "Comme la descente, mais en acceptant parfois une solution moins bonne : c'est ce qui "
       "permet de sortir des optima locaux.", "Q12 – Q15")

with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_rs")
    coords, p, D = charger(n)
    N = len(coords) - 1
    defaut = parametres_par_defaut(p, N)
    cle = f"_{nom_instance}"
    st.subheader("Recuit")
    init = st.selectbox("Solution initiale", list(SOLUTIONS_INITIALES))
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0,
                             help="Fixe le hasard : même graine = même résultat.")
    with st.expander("Température", expanded=True):
        T_init = st.number_input("T initiale", 0.01, value=round(defaut["T_init"], 2),
                                 help="Par défaut : perdre un client moyen est accepté à 80 %.",
                                 key="Ti" + cle)
        T_fin = st.number_input("T finale", 0.001, value=round(defaut["T_fin"], 3),
                                help="Par défaut : perdre le plus petit client n'est accepté "
                                     "qu'à 0,1 %.", key="Tf" + cle)
        alpha = st.slider("Refroidissement α", 0.50, 0.999, 0.95, 0.005, key="a" + cle,
                          help="T ← α·T à chaque palier.")
        max_iter = st.number_input("Itérations par palier", 1, 1_000_000, defaut["max_iter"],
                                   key="mi" + cle)
    with st.expander("Réglages avancés"):
        lam_def = lambda_par_defaut(p)
        lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4, key="l" + cle)
        ops = tuple(st.pills("Opérateurs de voisinage", OPERATEURS, selection_mode="multi",
                             default=OPERATEURS) or ())

if not ops:
    st.info("Choisis au moins un opérateur.", icon=":material/info:")
    st.stop()
if T_fin >= T_init:
    st.warning("La température finale doit être inférieure à la température initiale.",
               icon=":material/warning:")
    st.stop()
paliers = int(np.ceil(np.log(T_fin / T_init) / np.log(alpha)))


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


with st.spinner("Recuit en cours..."):
    s0, res = lancer(n, B, init, graine, T_init, T_fin, alpha, max_iter, lam, ops)
h = pd.DataFrame(res["historique"])
s = res["solution"]
L = distance_tournee(s, D)

# ---------------------------------------------------------------- résultat (Q13)
indicateurs(s, p, D, B, res["temps"], reference=fonction_objectif(s0, p))
st.caption(f"{paliers} paliers de température × {max_iter} itérations = "
           f"{paliers * max_iter:,} itérations au total".replace(",", " "))
if res["repare"]:
    st.warning("Aucune solution réalisable rencontrée : solution réparée (augmente λ).",
               icon=":material/warning:")
a, b = st.columns(2, gap="medium")
L0 = distance_tournee(s0, D)
with a:
    afficher(figure_tournees(coords, p, D, [s0] if s0 else [],
                             f"Solution initiale · gain {fonction_objectif(s0, p):.0f}, "
                             f"D = {L0:.0f}" + (" (dépasse B)" if L0 > B else ""),
                             couleur=GRIS, hauteur=500), key="rs_a")
with b:
    afficher(figure_tournees(coords, p, D, [s] if s else [],
                             f"Après recuit · gain {fonction_objectif(s, p):.0f}, D = {L:.0f}",
                             hauteur=500), key="rs_b")
bloc_solution(s)

st.write("")
onglets = st.tabs([":material/show_chart: Convergence",
                   ":material/thermostat: Accepter une dégradation",
                   ":material/tune: Réglage des paramètres",
                   ":material/leaderboard: Face à la descente"])

with onglets[0]:
    st.caption("Q13 · Évolution de la solution courante palier après palier. Le gain courant "
               "oscille au début (exploration) puis se stabilise quand la température baisse.")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Gain : solution courante et meilleure réalisable",
                                        "Distance de la solution courante", "Température"))
    fig.add_trace(go.Scatter(x=h["palier"], y=h["gain"], name="Gain courant",
                             line=dict(color=SERIES[0], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["meilleur_gain"], name="Meilleur réalisable",
                             line=dict(color=SERIES[2], width=2.5, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["distance"], name="Distance",
                             line=dict(color=SERIES[1], width=2)), 2, 1)
    fig.add_hline(y=B, line_dash="dash", line_color=SERIES[7], annotation_text="B", row=2, col=1)
    fig.add_trace(go.Scatter(x=h["palier"], y=h["temperature"], name="Température",
                             line=dict(color=GRIS, width=2)), 3, 1)
    fig.update_xaxes(title_text="Palier de température", row=3, col=1)
    afficher(style(fig, "", 660, hovermode="x unified", margin=dict(t=80), legend=dict(y=1.07)))

with onglets[1]:
    st.caption("Q12 · Un voisin moins bon (Δ = f(Y) − f(S) ≤ 0) est accepté avec la probabilité "
               "**p = exp(Δ / T)**, toujours > 0. Température élevée : presque tout passe "
               "(exploration). Température basse : seules les améliorations passent.")
    c1, c2 = st.columns(2, gap="medium")
    deltas = np.linspace(-5 * defaut["T_init"], 0, 200)
    fig = go.Figure()
    for k, T in enumerate([T_init, T_init * alpha ** (paliers // 3),
                           T_init * alpha ** (2 * paliers // 3), T_fin]):
        fig.add_trace(go.Scatter(x=deltas, y=np.exp(deltas / T), name=f"T = {T:.2f}",
                                 line=dict(color=SERIES[k], width=2.5)))
    with c1:
        afficher(style(fig, "Probabilité d'accepter une dégradation", 380,
                       xaxis_title="Δ = f(Y) − f(S)  (≤ 0 : voisin moins bon)",
                       yaxis_title="p = exp(Δ / T)", hovermode="x unified"))
    fig = go.Figure(go.Scatter(x=h["temperature"], y=100 * h["taux_degradations_acceptees"],
                               mode="lines+markers", line=dict(color=SERIES[1], width=2.5),
                               marker=dict(size=4)))
    with c2:
        afficher(style(fig, "Dégradations acceptées sur cette exécution", 380,
                       xaxis_title="Température (échelle log, décroissante)", xaxis_type="log",
                       xaxis_autorange="reversed", yaxis_title="% acceptées"))
    st.info("Accepter temporairement une perte permet par exemple de supprimer un client pour "
            "ensuite en insérer deux meilleurs : la descente, elle, reste bloquée.",
            icon=":material/lightbulb:")

with onglets[2]:
    st.caption("Q14 · On fait varier la température initiale (multiple de la valeur par défaut) "
               "et α, les autres paramètres restant fixes. Chaque combinaison est lancée avec "
               "plusieurs graines.")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1], vertical_alignment="bottom")
    facteurs = tuple(c1.multiselect("Facteurs de T initiale", [0.01, 0.1, 1.0, 10.0, 100.0],
                                    default=[0.1, 1.0, 10.0]))
    alphas = tuple(c2.multiselect("Valeurs de α", [0.5, 0.8, 0.9, 0.95, 0.99],
                                  default=[0.8, 0.9, 0.95, 0.99]))
    nb = c3.number_input("Graines", 1, 20, 5 if n else 10, key="nb14")
    if c4.button("Lancer", type="primary", icon=":material/play_arrow:", width="stretch") \
            and facteurs and alphas:
        with st.spinner("Calcul en cours..."):
            st.session_state["q14"] = lancer_balayage(n, B, init, facteurs, alphas, int(nb), lam, ops)
    df = st.session_state.get("q14")
    if df is None:
        st.info("Choisis les valeurs à tester puis clique sur « Lancer ».", icon=":material/tune:")
    else:
        stats = (df.groupby(["Facteur T_init", "alpha"])
                 .agg(**{"Gain moyen": ("Gain", "mean"), "Gain max": ("Gain", "max"),
                         "Écart-type": ("Gain", "std"), "Paliers": ("Paliers", "mean"),
                         "Itérations": ("Itérations", "mean"), "Temps moyen (s)": ("Temps (s)", "mean")})
                 .round(2).reset_index())
        cols = st.columns(2, gap="medium")
        for col, mesure, echelle in ((cols[0], "Gain moyen", "Blues"),
                                     (cols[1], "Temps moyen (s)", "Oranges")):
            grille = stats.pivot(index="Facteur T_init", columns="alpha", values=mesure)
            fig = go.Figure(go.Heatmap(z=grille.values, x=[str(a) for a in grille.columns],
                                       y=[f"× {f}" for f in grille.index], colorscale=echelle,
                                       text=grille.values.round(1), texttemplate="%{text}",
                                       colorbar=dict(thickness=12, outlinewidth=0)))
            with col:
                afficher(style(fig, mesure, 340, xaxis_title="α", yaxis_title="T initiale"),
                         key=f"hm_{mesure}")
        with st.expander("Tableau détaillé"):
            st.dataframe(stats, hide_index=True, width="stretch")

with onglets[3]:
    st.caption("Q15 · Mêmes instance, B et λ, **mêmes solutions initiales** (mêmes graines) "
               "pour la descente et le recuit.")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    nb15 = c1.slider("Graines", 1, 20, 10, key="nb15")
    go15 = c2.button("Lancer la comparaison", type="primary", key="b15",
                     icon=":material/play_arrow:", width="stretch")
    params = (("T_init", T_init), ("T_fin", T_fin), ("alpha", alpha), ("max_iter", max_iter))
    if go15 or n is None:
        with st.spinner("Calcul en cours..."):
            df = lancer_comparaison(n, B, init, nb15, lam, ops, params)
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
            st.markdown("**Meilleure solution de chaque méthode**")
            colonnes = [c for c in ("Méthode", "Graine", "Gain", "Distance", "Clients", "Tournée")
                        if c in df.columns]
            st.dataframe(df.loc[df.groupby("Méthode", sort=False)["Gain"].idxmax(), colonnes].round(1),
                         hide_index=True, width="stretch",
                         column_config={"Tournée": st.column_config.TextColumn(width="large")})
        with c2:
            fig = go.Figure()
            for k, (m, d) in enumerate(df.groupby("Méthode", sort=False)):
                fig.add_trace(go.Box(y=d["Gain"], name=m.replace(" - ", "<br>"),
                                     marker_color=SERIES[k], boxpoints="all"))
            afficher(style(fig, f"Gain obtenu ({nb15} graines)", 420, legende=False))
    else:
        st.info("Sur les grandes instances, la comparaison peut prendre une à plusieurs minutes.",
                icon=":material/schedule:")
