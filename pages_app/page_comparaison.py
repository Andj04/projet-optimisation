"""Page Comparaison : toutes les méthodes, mêmes conditions, paramètres modifiables."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import lambda_par_defaut
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import parametres_par_defaut
from genetique import PARAMETRES_DEFAUT as AG_DEFAUT
from comparaison import METHODES, DETERMINISTES, INIT_DEFAUT, comparer_methodes, tableau_indicateurs
from visualisation import SERIES, charger, choisir_instance, figure_tournees

st.header("Comparaison des méthodes")
st.caption("Mêmes instance, B, λ et opérateurs pour toutes les méthodes ; les méthodes "
           "aléatoires sont lancées avec les mêmes graines, donc les mêmes solutions initiales.")

COULEUR = dict(zip(METHODES, SERIES))

# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance, n, B = choisir_instance("_cmp")
    coords, p, D = charger(n)
    N = len(coords) - 1
    cle = f"_{nom_instance}"
    methodes = st.multiselect("Méthodes", METHODES, default=METHODES)
    init = st.selectbox("Solution initiale", list(SOLUTIONS_INITIALES),
                        index=list(SOLUTIONS_INITIALES).index(INIT_DEFAUT))
    lam_def = lambda_par_defaut(p)
    lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4, key="l" + cle)
    ops = tuple(st.multiselect("Opérateurs de voisinage", OPERATEURS, default=OPERATEURS))
    limite = st.number_input("Limite de temps par exécution (s, 0 = aucune)", 0.0, 600.0, 0.0,
                             help="Même budget de temps pour la descente et le recuit.")
    with st.expander("Recuit simulé"):
        defaut = parametres_par_defaut(p, N)
        auto = st.checkbox("Paramètres automatiques", True)
        if auto:
            params = defaut
            st.caption(f"T_init = {defaut['T_init']:.2f}, T_fin = {defaut['T_fin']:.3f}, "
                       f"α = {defaut['alpha']}, MaxIter = {defaut['max_iter']}")
        else:
            params = {
                "T_init": st.number_input("T_init", 0.01, value=round(defaut["T_init"], 2), key="ti" + cle),
                "T_fin": st.number_input("T_fin", 0.001, value=round(defaut["T_fin"], 3), key="tf" + cle),
                "alpha": st.slider("α", 0.5, 0.999, 0.95, 0.005, key="al" + cle),
                "max_iter": st.number_input("MaxIter", 1, 1_000_000, defaut["max_iter"], key="mi" + cle),
            }

    with st.expander("Algorithme génétique"):
        params_ag = {
            "taille_population": st.number_input("Taille de la population", 4, 2000,
                                                 AG_DEFAUT["taille_population"], key="ag_t"),
            "nb_generations": st.number_input("Nombre de générations", 1, 20_000,
                                              AG_DEFAUT["nb_generations"], key="ag_g"),
            "p_croisement": st.slider("p_c (croisement)", 0.0, 1.0, AG_DEFAUT["p_croisement"], 0.05, key="ag_c"),
            "p_mutation": st.slider("p_m (mutation)", 0.0, 1.0, AG_DEFAUT["p_mutation"], 0.05, key="ag_m"),
            "taille_tournoi": st.number_input("Taille du tournoi k", 1, 100, AG_DEFAUT["taille_tournoi"], key="ag_k"),
            "nb_elites": st.number_input("Nombre d'élites", 0, 100, AG_DEFAUT["nb_elites"], key="ag_e"),
            "init_glouton": st.checkbox("Population initiale avec les gloutons",
                                        AG_DEFAUT["init_glouton"], key="ag_i"),
        }

if not methodes or not ops:
    st.info("Choisis au moins une méthode et un opérateur.")
    st.stop()
if params["T_fin"] >= params["T_init"]:
    st.warning("Recuit : T_fin doit être inférieure à T_init.")
    st.stop()


@st.cache_data(show_spinner=False)
def lancer(n, B, methodes, nb, graine0, init, lam, ops, params, limite, params_ag, version=3):
    coords, p, D = charger(n)
    return comparer_methodes(D, p, B, list(methodes), range(graine0, graine0 + nb), init, lam, ops,
                             dict(params), limite or None, dict(params_ag))


# ---------------------------------------------------------------- graines
st.subheader("Graines")
c1, c2, c3 = st.columns([1, 1, 2])
nb = c1.number_input("Nombre de graines", 1, 200, 30,
                     help="Nombre d'exécutions de chaque méthode aléatoire (descentes, recuit). "
                          "Chaque graine = une autre solution initiale et un autre tirage aléatoire.")
graine0 = c2.number_input("Première graine", 0, 100_000, 0,
                          help="Les graines utilisées vont de cette valeur à valeur + nombre - 1.")
nb_alea = sum(m not in DETERMINISTES for m in methodes)
c3.markdown(f"Graines **{graine0}** à **{graine0 + nb - 1}** → **{nb * nb_alea + len(methodes) - nb_alea}** "
            f"exécutions au total. Plus de graines = plus de chances de trouver une très bonne "
            f"solution et une moyenne plus fiable, mais un calcul plus long.")
if n is not None and n >= 500 and nb > 20:
    st.caption("Sur 500 ou 1000 clients, chaque exécution du recuit prend plusieurs secondes : "
               "compter plusieurs minutes.")

reglages = (n, B, tuple(methodes), nb, graine0, init, lam, ops, tuple(sorted(params.items())), limite,
            tuple(sorted(params_ag.items())))
if st.button("Lancer la comparaison", type="primary") or (n is None and "cmp" not in st.session_state):
    with st.spinner("Exécution des méthodes..."):
        st.session_state["cmp"] = (reglages, lancer(*reglages))
if "cmp" not in st.session_state:
    st.info("Règle les paramètres dans la barre latérale puis clique sur « Lancer la comparaison ». "
            "Sur 500 ou 1000 clients, compter une à plusieurs minutes.")
    st.stop()

reglages_utilises, (df, meilleures) = st.session_state["cmp"]
if reglages_utilises != reglages:
    st.warning("Les paramètres ont changé depuis le dernier calcul : clique sur "
               "« Lancer la comparaison » pour mettre à jour.")
n_res, B_res, nb_res = reglages_utilises[0], reglages_utilises[1], reglages_utilises[3]
coords, p, D = charger(n_res)
methodes_res = list(dict.fromkeys(df["Méthode"]))
stats = tableau_indicateurs(df)

# ---------------------------------------------------------------- tableau Q26
st.subheader("Tableau comparatif")
meilleure_methode = stats.loc[stats["Gain moyen"].idxmax(), "Méthode"]
st.markdown(f"Meilleur gain moyen : **{meilleure_methode}** "
            f"({stats['Gain moyen'].max():.1f}). Instance : {len(coords) - 1} clients, B = {B_res:.0f}.")
st.dataframe(stats.round(2), hide_index=True, width="stretch")
if set(methodes_res) & DETERMINISTES:
    st.caption("Les gloutons n'ont pas de hasard : une seule exécution, écart-type nul.")

st.subheader("Meilleure solution de chaque méthode")
st.dataframe(pd.DataFrame([{"Méthode": m, "Graine": meilleures[m]["Graine"],
                            "Gain": meilleures[m]["Gain"],
                            "Distance": round(meilleures[m]["Distance"], 1),
                            "Clients": meilleures[m]["Clients"],
                            "Tournée": meilleures[m]["Tournée"]} for m in methodes_res]),
             hide_index=True, width="stretch",
             column_config={"Tournée": st.column_config.TextColumn(width="large")})
choix = st.selectbox("Voir la solution d'une méthode (liste Python)", methodes_res,
                     index=methodes_res.index("Recuit simulé") if "Recuit simulé" in methodes_res else 0)
st.code(f"solution = {meilleures[choix]['solution']}", language="python")


def mise_en_forme(fig, titre, hauteur=360):
    fig.update_layout(title=titre, height=hauteur, margin=dict(l=10, r=10, t=50, b=10),
                      showlegend=False)
    return fig


onglets = st.tabs(["Gains", "Qualité / temps", "Distance et clients", "Tournées",
                   "Convergence", "Toutes les exécutions"])

# ---------------------------------------------------------------- gains
with onglets[0]:
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=stats["Méthode"], y=stats["Gain moyen"],
                           error_y=dict(type="data", array=stats["Écart-type"]),
                           marker_color=[COULEUR[m] for m in stats["Méthode"]],
                           hovertemplate="%{x}<br>Gain moyen %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=stats["Méthode"], y=stats["Gain max"], mode="markers",
                             marker=dict(symbol="diamond", size=11, color="#333"),
                             hovertemplate="%{x}<br>Gain max %{y:.0f}<extra></extra>"))
    c1.plotly_chart(mise_en_forme(fig, "Gain moyen ± écart-type (losange : maximum)"),
                    width="stretch")
    fig = go.Figure()
    for m, d in df.groupby("Méthode", sort=False):
        fig.add_trace(go.Box(y=d["Gain"], name=m, marker_color=COULEUR[m], boxpoints="all",
                             jitter=0.4, pointpos=0))
    c2.plotly_chart(mise_en_forme(fig, f"Dispersion des gains ({nb_res} graines) : stabilité"),
                    width="stretch")

# ---------------------------------------------------------------- qualité / temps
with onglets[1]:
    fig = go.Figure()
    for _, r in stats.iterrows():
        fig.add_trace(go.Scatter(x=[max(r["Temps moyen (s)"], 1e-4)], y=[r["Gain moyen"]],
                                 mode="markers+text", text=[r["Méthode"]], textposition="top center",
                                 marker=dict(size=16, color=COULEUR[r["Méthode"]]),
                                 hovertemplate=f"{r['Méthode']}<br>Temps %{{x:.3f}} s<br>"
                                               "Gain moyen %{y:.1f}<extra></extra>"))
    fig.update_xaxes(type="log", title="Temps moyen par exécution (s, échelle log)")
    fig.update_yaxes(title="Gain moyen")
    st.plotly_chart(mise_en_forme(fig, "Compromis qualité / temps de calcul", 460), width="stretch")
    st.caption("En haut à gauche : bon et rapide. Une méthode plus à droite doit gagner nettement "
               "plus pour justifier son temps.")

# ---------------------------------------------------------------- distance et clients
with onglets[2]:
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(x=stats["Méthode"], y=stats["Distance moyenne"],
                           marker_color=[COULEUR[m] for m in stats["Méthode"]]))
    fig.add_hline(y=B_res, line_dash="dash", line_color=SERIES[7], annotation_text="B")
    c1.plotly_chart(mise_en_forme(fig, "Distance moyenne parcourue"), width="stretch")
    fig = go.Figure(go.Bar(x=stats["Méthode"], y=stats["Clients moyens"],
                           marker_color=[COULEUR[m] for m in stats["Méthode"]]))
    c2.plotly_chart(mise_en_forme(fig, "Nombre moyen de clients livrés"), width="stretch")
    fig = go.Figure(go.Bar(x=stats["Méthode"], y=stats["Autonomie restante moy."],
                           marker_color=[COULEUR[m] for m in stats["Méthode"]]))
    st.plotly_chart(mise_en_forme(fig, "Autonomie restante moyenne B − D(T)", 300), width="stretch")

# ---------------------------------------------------------------- tournées
with onglets[3]:
    st.caption("Meilleure tournée trouvée par chaque méthode.")
    par_ligne = 2 if len(methodes_res) <= 4 else 3
    for debut in range(0, len(methodes_res), par_ligne):
        for col, m in zip(st.columns(par_ligne), methodes_res[debut:debut + par_ligne]):
            b = meilleures[m]
            with col:
                st.plotly_chart(figure_tournees(
                    coords, p, D, [b["solution"]] if b["solution"] else [],
                    f"{m}<br><sup>gain {b['Gain']:.0f}, D = {b['Distance']:.0f}, "
                    f"{b['Clients']} clients</sup>", couleur=COULEUR[m], hauteur=460),
                    width="stretch", key=f"carte_{m}")
                texte = b["Tournée"]
                st.caption(texte if len(texte) < 400 else texte[:400] + " …")

# ---------------------------------------------------------------- convergence
with onglets[4]:
    st.caption("Meilleur gain réalisable au fil de l'exécution (meilleure graine de chaque méthode). "
               "L'axe est en % de l'exécution, car une itération de descente et un palier de "
               "recuit ne sont pas comparables. Les gloutons sont des droites (pas d'itérations).")
    fig = go.Figure()
    for m in methodes_res:
        b = meilleures[m]
        courbe = b["courbe"]
        if courbe:
            x = [100 * i / max(len(courbe) - 1, 1) for i in range(len(courbe))]
            fig.add_trace(go.Scatter(x=x, y=courbe, name=m, mode="lines",
                                     line=dict(color=COULEUR[m], width=2, shape="hv")))
        else:
            fig.add_trace(go.Scatter(x=[0, 100], y=[b["Gain"]] * 2, name=m, mode="lines",
                                     line=dict(color=COULEUR[m], width=2, dash="dot")))
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      xaxis_title="Progression de l'exécution (%)", yaxis_title="Meilleur gain réalisable",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- détail
with onglets[5]:
    st.dataframe(df.round(2), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.download_button("Télécharger (CSV)", df.to_csv(index=False).encode("utf-8"),
                       f"comparaison_{len(coords) - 1}_clients.csv", "text/csv")
