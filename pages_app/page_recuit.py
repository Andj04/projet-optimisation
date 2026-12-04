"""Page Recuit simulé (Q12 à Q15)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, lambda_par_defaut
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import parametres_par_defaut, recuit_simule, comparer_avec_recuit
from ui_reglages import section_reglages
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
base_recuit = {"T_init": float(T_init), "T_fin": float(T_fin), "alpha": float(alpha),
               "max_iter": int(max_iter), "lam": float(lam), "init": init, "operateurs": ops}
paliers = int(np.ceil(np.log(T_fin / T_init) / np.log(alpha)))


@st.cache_data
def lancer(n, B, init, graine, T_init, T_fin, alpha, max_iter, lam, ops):
    coords, p, D = charger(n)
    s0 = SOLUTIONS_INITIALES[init](D, p, B, graine)
    return s0, recuit_simule(D, p, B, s0, T_init, T_fin, alpha, max_iter, lam, ops, graine)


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
                   ":material/tune: Comparer des réglages",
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
    st.caption("Q14 · Donne plusieurs valeurs à un ou deux paramètres : chaque réglage est lancé "
               "avec les mêmes graines, puis classé selon le gain moyen, la stabilité et le temps.")
    T0, Tf0 = float(T_init), float(T_fin)
    section_reglages(
        "recuit", "reg_recuit", D, p, B, base_recuit,
        {"Température initiale": ("T_init", "float", sorted({round(T0 / 10, 3), T0, round(T0 * 10, 2)})),
         "Refroidissement α": ("alpha", "float", sorted({0.8, 0.9, 0.95, 0.99, float(alpha)})),
         "Itérations par palier": ("max_iter", "int", sorted({max(1, int(max_iter) // 5), int(max_iter),
                                                             int(max_iter) * 5})),
         "Température finale": ("T_fin", "float", sorted({round(Tf0 / 10, 4), Tf0, round(Tf0 * 10, 3)})),
         "Pénalité λ": ("lam", "float", sorted({round(lam / 4, 2), float(lam), round(lam * 4, 2)})),
         "Solution initiale": ("init", "choix", list(SOLUTIONS_INITIALES))},
        signature=(n, B, tuple(sorted((k, str(v)) for k, v in base_recuit.items()))),
        valider=lambda q: ("Écarté : la température finale doit être inférieure à l'initiale."
                           if q["T_fin"] >= q["T_init"] else None),
        nb_defaut=10 if n is None else 5)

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
