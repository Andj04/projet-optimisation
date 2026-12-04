"""Page Comparer sur une instance (Q26) : toutes les méthodes dans les mêmes conditions,
paramètres et graines modifiables."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import lambda_par_defaut, enumerer_realisables
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import parametres_par_defaut
from genetique import PARAMETRES_DEFAUT as AG_DEFAUT
from comparaison import METHODES, DETERMINISTES, INIT_DEFAUT, comparer_methodes, tableau_indicateurs
from visualisation import (SERIES, GRIS, COURT, COULEUR_METHODE as COULEUR, charger,
                           choisir_instance, figure_tournees, afficher, style, entete, pastille)

entete("Comparer les méthodes sur une instance",
       "Toutes les méthodes dans les mêmes conditions : même instance, même B, même λ et, pour "
       "les méthodes aléatoires, les mêmes graines.", "Q26")


def conclusion(stats):
    """Texte de conclusion à partir du tableau d'indicateurs d'une instance."""
    meilleur = stats.loc[stats["Gain moyen"].idxmax()]
    stoch = stats[stats["Exécutions"] > 1]
    lignes = [f"**{meilleur['Méthode']}** obtient la meilleure qualité moyenne "
              f"(gain moyen {meilleur['Gain moyen']:.1f})."]
    gmax = stats["Gain max"].max()
    qui = ", ".join(stats.loc[stats["Gain max"] >= gmax - 1e-9, "Méthode"])
    lignes.append(f"Meilleure solution trouvée (gain {gmax:.0f}) par : {qui}.")
    if len(stoch):
        stable = stoch.loc[stoch["Variation (%)"].idxmin()]
        lignes.append(f"Méthode aléatoire la plus stable : {stable['Méthode']} "
                      f"(variation {stable['Variation (%)']:.1f} %).")
    rapide = stats.loc[stats["Temps moyen (s)"].idxmin()]
    lignes.append(f"Plus rapide : {rapide['Méthode']} ({rapide['Temps moyen (s)'] * 1000:.1f} ms).")
    return " ".join(lignes)


with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_cmp")
    coords, p, D = charger(n)
    N = len(coords) - 1
    cle = f"_{nom_instance}"
    st.subheader("Méthodes")
    methodes = st.pills("Méthodes comparées", METHODES, selection_mode="multi", default=METHODES,
                        format_func=lambda m: COURT[m]) or []
    with st.expander("Conditions communes"):
        init = st.selectbox("Solution initiale (descente, recuit)", list(SOLUTIONS_INITIALES),
                            index=list(SOLUTIONS_INITIALES).index(INIT_DEFAUT))
        lam_def = lambda_par_defaut(p)
        lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4, key="l" + cle)
        ops = tuple(st.pills("Opérateurs de voisinage", OPERATEURS, selection_mode="multi",
                             default=OPERATEURS) or ())
        limite = st.number_input("Limite de temps par exécution (s, 0 = aucune)", 0.0, 600.0, 0.0,
                                 help="Même budget de temps pour la descente, le recuit et "
                                      "l'algorithme génétique.")
    with st.expander("Recuit simulé"):
        defaut = parametres_par_defaut(p, N)
        auto = st.checkbox("Paramètres automatiques", True)
        if auto:
            params = defaut
            st.caption(f"T_init = {defaut['T_init']:.2f}, T_fin = {defaut['T_fin']:.3f}, "
                       f"α = {defaut['alpha']}, MaxIter = {defaut['max_iter']}")
        else:
            params = {
                "T_init": st.number_input("T initiale", 0.01, value=round(defaut["T_init"], 2), key="ti" + cle),
                "T_fin": st.number_input("T finale", 0.001, value=round(defaut["T_fin"], 3), key="tf" + cle),
                "alpha": st.slider("α", 0.5, 0.999, 0.95, 0.005, key="al" + cle),
                "max_iter": st.number_input("Itérations par palier", 1, 1_000_000, defaut["max_iter"],
                                            key="mi" + cle),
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
    st.info("Choisis au moins une méthode et un opérateur.", icon=":material/info:")
    st.stop()
if params["T_fin"] >= params["T_init"]:
    st.warning("Recuit : la température finale doit être inférieure à l'initiale.",
               icon=":material/warning:")
    st.stop()


@st.cache_data(show_spinner=False)
def lancer(n, B, methodes, nb, graine0, init, lam, ops, params, limite, params_ag, version=4):
    coords, p, D = charger(n)
    return comparer_methodes(D, p, B, list(methodes), range(graine0, graine0 + nb), init, lam,
                             ops, dict(params), limite or None, dict(params_ag))


@st.cache_data(show_spinner=False)
def optimum_exact(n, B):
    """Optimum exact par énumération (seulement pour une dizaine de clients)."""
    coords, p, D = charger(n)
    return enumerer_realisables(D, p, B)[1]["gain"] if len(coords) - 1 <= 12 else None


# ---------------------------------------------------------------- lancement
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1, 1, 2.2, 1.2], vertical_alignment="center")
    nb = c1.number_input("Nombre de graines", 1, 200, 30,
                         help="Nombre d'exécutions de chaque méthode aléatoire. Chaque graine = "
                              "une autre solution initiale et un autre tirage aléatoire.")
    graine0 = c2.number_input("Première graine", 0, 100_000, 0,
                              help="Graines utilisées : de cette valeur à valeur + nombre − 1.")
    nb_alea = sum(m not in DETERMINISTES for m in methodes)
    c3.caption(f"Graines **{graine0}** à **{graine0 + nb - 1}** → "
               f"**{nb * nb_alea + len(methodes) - nb_alea} exécutions**. Plus de graines : "
               "moyenne plus fiable et plus de chances de trouver une très bonne solution, "
               "mais calcul plus long.")
    go_ = c4.button("Comparer", type="primary", icon=":material/play_arrow:",
                    width="stretch")

reglages = (n, B, tuple(methodes), nb, graine0, init, lam, ops, tuple(sorted(params.items())),
            limite, tuple(sorted(params_ag.items())))
if go_ or (n is None and "cmp" not in st.session_state):
    with st.spinner("Exécution des méthodes..."):
        st.session_state["cmp"] = (reglages, lancer(*reglages))
if "cmp" not in st.session_state:
    st.info("Règle les paramètres puis clique sur « Comparer ». "
            "Sur 500 ou 1000 clients, compter une à plusieurs minutes.", icon=":material/schedule:")
    st.stop()

reglages_utilises, (df, meilleures) = st.session_state["cmp"]
if reglages_utilises != reglages:
    st.warning("Les paramètres ont changé depuis le dernier calcul : clique sur "
               "« Comparer » pour mettre à jour.", icon=":material/sync_problem:")
n_res, B_res, nb_res = reglages_utilises[0], reglages_utilises[1], reglages_utilises[3]
coords, p, D = charger(n_res)
methodes_res = list(dict.fromkeys(df["Méthode"]))
stats = tableau_indicateurs(df)

# meilleur gain connu : optimum exact si l'instance est petite, sinon meilleur trouvé
opt = optimum_exact(n_res, B_res)
reference = opt if opt is not None else df["Gain"].max()
nom_ref = "de l'optimum exact" if opt is not None else "du meilleur gain trouvé"
stats[f"% {nom_ref}"] = 100 * stats["Gain moyen"] / reference
stats["Atteint la référence (%)"] = [
    100 * (df.loc[df["Méthode"] == m, "Gain"] >= reference - 1e-9).mean() for m in stats["Méthode"]]
stats.insert(0, "Rang", stats["Gain moyen"].rank(ascending=False, method="min").astype(int))
stats = stats.sort_values("Rang")

# ---------------------------------------------------------------- résumé
st.subheader(f"Résultats · {len(coords) - 1} clients, B = {B_res:.0f}")
k1, k2, k3, k4 = st.columns(4)
t = stats.iloc[0]
k1.metric("Meilleure méthode (gain moyen)", COURT[t["Méthode"]], f"{t['Gain moyen']:.1f}",
          delta_color="off", delta_arrow="off", border=True)
gmax = stats["Gain max"].max()
nb_top = int((stats["Gain max"] >= gmax - 1e-9).sum())
k2.metric("Meilleure solution trouvée", f"{gmax:.0f}",
          (f"optimum exact : {opt:.0f}" if opt is not None else f"par {nb_top} méthode(s)"),
          delta_color="off", delta_arrow="off", border=True)
stoch = stats[stats["Exécutions"] > 1]
if len(stoch):
    s_ = stoch.loc[stoch["Variation (%)"].idxmin()]
    k3.metric("Plus stable (aléatoires)", COURT[s_["Méthode"]],
              f"variation {s_['Variation (%)']:.1f} %", delta_color="off", delta_arrow="off", border=True)
r_ = stats.loc[stats["Temps moyen (s)"].idxmin()]
k4.metric("Plus rapide", COURT[r_["Méthode"]], f"{r_['Temps moyen (s)'] * 1000:.1f} ms",
          delta_color="off", delta_arrow="off", border=True)
st.info(conclusion(stats), icon=":material/lightbulb:")

st.dataframe(stats[["Rang", "Méthode", "Exécutions", "Gain moyen", "Gain max", "Gain min",
                    "Écart-type", f"% {nom_ref}", "Atteint la référence (%)", "Clients moyens",
                    "Distance moyenne", "Temps moyen (s)"]].round(2),
             hide_index=True, width="stretch",
             column_config={f"% {nom_ref}": st.column_config.ProgressColumn(
                 f"% {nom_ref}", min_value=0, max_value=100, format="%.1f %%"),
                 "Atteint la référence (%)": st.column_config.ProgressColumn(
                 "Atteint la référence", min_value=0, max_value=100, format="%.0f %%",
                 help="Part des exécutions qui trouvent le meilleur gain.")})
if set(methodes_res) & DETERMINISTES:
    st.caption("Les gloutons n'ont pas de hasard : une seule exécution, écart-type nul.")

st.write("")
onglets = st.tabs([":material/route: Tournées", ":material/bar_chart: Gains",
                   ":material/speed: Qualité / temps", ":material/straighten: Distance et clients",
                   ":material/show_chart: Convergence", ":material/table: Données"])

with onglets[0]:
    st.caption("Meilleure tournée trouvée par chaque méthode.")
    par_ligne = 2 if len(methodes_res) <= 4 else 3
    for debut in range(0, len(methodes_res), par_ligne):
        for col, m in zip(st.columns(par_ligne, gap="medium"), methodes_res[debut:debut + par_ligne]):
            b = meilleures[m]
            with col.container(border=True):
                st.markdown(f"**{pastille(COULEUR[m])}{m}**", unsafe_allow_html=True)
                st.caption(f"Gain **{b['Gain']:.0f}** · distance {b['Distance']:.0f} · "
                           f"{b['Clients']} clients"
                           + ("" if b["Graine"] is None or pd.isna(b["Graine"])
                              else f" · graine {int(b['Graine'])}"))
                afficher(figure_tournees(coords, p, D, [b["solution"]] if b["solution"] else [],
                                         "", couleur=COULEUR[m], hauteur=400), key=f"carte_{m}")
                with st.expander("Tournée"):
                    st.code(b["Tournée"], language=None, wrap_lines=True)
                    st.code(f"solution = {b['solution']}", language="python", wrap_lines=True)

with onglets[1]:
    ordre = list(stats["Méthode"])
    c1, c2 = st.columns(2, gap="medium")
    fig = go.Figure(go.Bar(x=[COURT[m] for m in ordre], y=stats["Gain moyen"],
                           error_y=dict(type="data", array=stats["Écart-type"], color="#94a3b8"),
                           marker_color=[COULEUR[m] for m in ordre], name="Gain moyen",
                           hovertemplate="%{x}<br>Gain moyen %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[COURT[m] for m in ordre], y=stats["Gain max"], mode="markers",
                             name="Maximum", marker=dict(symbol="diamond", size=11, color="#1e293b"),
                             hovertemplate="%{x}<br>Gain max %{y:.0f}<extra></extra>"))
    fig.add_hline(y=reference, line_dash="dash", line_color=GRIS,
                  annotation_text="optimum" if opt is not None else "meilleur trouvé")
    with c1:
        afficher(style(fig, "Gain moyen ± écart-type, classé", 400, legende=False))
    fig = go.Figure()
    for m in ordre:
        d = df[df["Méthode"] == m]
        fig.add_trace(go.Box(y=d["Gain"], name=COURT[m], marker_color=COULEUR[m],
                             boxpoints="all", jitter=0.4, pointpos=0))
    with c2:
        afficher(style(fig, f"Dispersion des gains ({nb_res} graines) : stabilité", 400,
                       legende=False))

with onglets[2]:
    fig = go.Figure()
    for _, r in stats.iterrows():
        fig.add_trace(go.Scatter(x=[max(r["Temps moyen (s)"], 1e-4)], y=[r["Gain moyen"]],
                                 mode="markers+text", text=[COURT[r["Méthode"]]],
                                 textposition="top center", name=COURT[r["Méthode"]],
                                 marker=dict(size=18, color=COULEUR[r["Méthode"]],
                                             line=dict(color="white", width=2)),
                                 hovertemplate=f"{r['Méthode']}<br>Temps %{{x:.3f}} s<br>"
                                               "Gain moyen %{y:.1f}<extra></extra>"))
    afficher(style(fig, "Compromis qualité / temps de calcul", 460, legende=False,
                   xaxis_type="log", xaxis_title="Temps moyen par exécution (s, échelle log)",
                   yaxis_title="Gain moyen"))
    st.caption("En haut à gauche : bon et rapide. Une méthode plus à droite doit gagner nettement "
               "plus pour justifier son temps. Pour comparer à temps égal, fixe une limite de "
               "temps dans « Conditions communes ».")

with onglets[3]:
    ordre = list(stats["Méthode"])
    t_ = stats.set_index("Méthode")
    for col, mesure, titre in zip(st.columns(3),
                                  ("Distance moyenne", "Clients moyens", "Autonomie restante moy."),
                                  ("Distance moyenne parcourue", "Clients livrés (moyenne)",
                                   "Autonomie restante B − D(T)")):
        fig = go.Figure(go.Bar(x=[COURT[m] for m in ordre], y=t_[mesure],
                               marker_color=[COULEUR[m] for m in ordre]))
        if mesure == "Distance moyenne":
            fig.add_hline(y=B_res, line_dash="dash", line_color=SERIES[7], annotation_text="B")
        with col:
            afficher(style(fig, titre, 360, legende=False), key=f"dc_{mesure}")

with onglets[4]:
    st.caption("Meilleur gain réalisable au fil de l'exécution (meilleure graine de chaque "
               "méthode), en % de l'exécution : une itération de descente, un palier de recuit "
               "et une génération ne sont pas comparables. Gloutons : droites en pointillés.")
    fig = go.Figure()
    for m in methodes_res:
        b = meilleures[m]
        courbe = b["courbe"]
        if courbe:
            x = [100 * i / max(len(courbe) - 1, 1) for i in range(len(courbe))]
            fig.add_trace(go.Scatter(x=x, y=courbe, name=COURT[m], mode="lines",
                                     line=dict(color=COULEUR[m], width=2.5, shape="hv")))
        else:
            fig.add_trace(go.Scatter(x=[0, 100], y=[b["Gain"]] * 2, name=COURT[m], mode="lines",
                                     line=dict(color=COULEUR[m], width=2, dash="dot")))
    afficher(style(fig, "", 460, xaxis_title="Progression de l'exécution (%)",
                   yaxis_title="Meilleur gain réalisable", hovermode="x unified"))

with onglets[5]:
    st.dataframe(df.round(2), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.download_button("Télécharger (CSV)", df.to_csv(index=False).encode("utf-8"),
                       f"comparaison_{len(coords) - 1}_clients.csv", "text/csv",
                       icon=":material/download:")
