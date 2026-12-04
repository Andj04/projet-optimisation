"""Page Comparaison des méthodes (Q26, Q27) : une instance avec paramètres
modifiables, ou toutes les instances (résultats précalculés ou recalculés)."""
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import lambda_par_defaut, enumerer_realisables
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import parametres_par_defaut
from genetique import PARAMETRES_DEFAUT as AG_DEFAUT
from comparaison import (METHODES, DETERMINISTES, INIT_DEFAUT, INSTANCES, FICHIER_Q26,
                         comparer_methodes, comparer_instances, tableau_indicateurs, tableau_q26,
                         nom_instance as nom_inst)
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Comparaison des méthodes (Q26, Q27)")
COULEUR = dict(zip(METHODES, SERIES))
COURT = {"Glouton S1": "Glouton S1", "Glouton S2": "Glouton S2",
         "Descente - 1re amélioration": "Descente 1re", "Descente - meilleure amélioration":
         "Descente meill.", "Recuit simulé": "Recuit", "Algorithme génétique": "Génétique"}

mode = st.segmented_control("Vue", ["Une instance (paramètres modifiables)",
                                    "Q26-Q27 · Toutes les instances"],
                            default="Une instance (paramètres modifiables)")


def mise_en_forme(fig, titre, hauteur=360, legende=False):
    fig.update_layout(title=titre, height=hauteur, margin=dict(l=10, r=10, t=50, b=10),
                      showlegend=legende, legend=dict(orientation="h", y=-0.2))
    return fig


def conclusion(stats):
    """Texte de conclusion à partir du tableau d'indicateurs d'une instance."""
    meilleur = stats.loc[stats["Gain moyen"].idxmax()]
    stoch = stats[stats["Exécutions"] > 1]
    lignes = [f"**Meilleure qualité moyenne : {meilleur['Méthode']}** "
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


# ======================================================================================
# VUE 1 : UNE INSTANCE
# ======================================================================================
if mode != "Q26-Q27 · Toutes les instances":
    st.caption("Mêmes instance, B, λ et opérateurs pour toutes les méthodes ; les méthodes "
               "aléatoires sont lancées avec les mêmes graines, donc les mêmes solutions initiales.")
    with st.sidebar:
        st.header("Paramètres")
        nom_instance, n, B = choisir_instance("_cmp")
        coords, p, D = charger(n)
        N = len(coords) - 1
        cle = f"_{nom_instance}"
        methodes = st.multiselect("Méthodes", METHODES, default=METHODES)
        init = st.selectbox("Solution initiale (descente, recuit)", list(SOLUTIONS_INITIALES),
                            index=list(SOLUTIONS_INITIALES).index(INIT_DEFAUT))
        lam_def = lambda_par_defaut(p)
        lam = st.number_input("λ (pénalité)", 0.0, value=lam_def, step=lam_def / 4, key="l" + cle)
        ops = tuple(st.multiselect("Opérateurs de voisinage", OPERATEURS, default=OPERATEURS))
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
        return comparer_methodes(D, p, B, list(methodes), range(graine0, graine0 + nb), init, lam,
                                 ops, dict(params), limite or None, dict(params_ag))

    @st.cache_data(show_spinner=False)
    def optimum_exact(n, B):
        """Optimum exact par énumération (seulement pour une dizaine de clients)."""
        coords, p, D = charger(n)
        return enumerer_realisables(D, p, B)[1]["gain"] if len(coords) - 1 <= 12 else None

    # ---------------------------------------------------------------- graines
    c1, c2, c3 = st.columns([1, 1, 2])
    nb = c1.number_input("Nombre de graines", 1, 200, 30,
                         help="Nombre d'exécutions de chaque méthode aléatoire. Chaque graine = "
                              "une autre solution initiale et un autre tirage aléatoire.")
    graine0 = c2.number_input("Première graine", 0, 100_000, 0,
                              help="Graines utilisées : de cette valeur à valeur + nombre - 1.")
    nb_alea = sum(m not in DETERMINISTES for m in methodes)
    c3.markdown(f"Graines **{graine0}** à **{graine0 + nb - 1}** → "
                f"**{nb * nb_alea + len(methodes) - nb_alea}** exécutions. Plus de graines : "
                "moyenne plus fiable et plus de chances de trouver une très bonne solution, "
                "mais calcul plus long.")

    reglages = (n, B, tuple(methodes), nb, graine0, init, lam, ops, tuple(sorted(params.items())),
                limite, tuple(sorted(params_ag.items())))
    if st.button("Lancer la comparaison", type="primary") or (n is None and "cmp" not in st.session_state):
        with st.spinner("Exécution des méthodes..."):
            st.session_state["cmp"] = (reglages, lancer(*reglages))
    if "cmp" not in st.session_state:
        st.info("Règle les paramètres puis clique sur « Lancer la comparaison ». "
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
    st.subheader(f"Résumé - {len(coords) - 1} clients, B = {B_res:.0f}")
    k1, k2, k3, k4 = st.columns(4)
    t = stats.iloc[0]
    k1.metric("Meilleure méthode (gain moyen)", COURT[t["Méthode"]], f"{t['Gain moyen']:.1f}")
    gmax = stats["Gain max"].max()
    nb_top = int((stats["Gain max"] >= gmax - 1e-9).sum())
    k2.metric("Meilleure solution trouvée", f"{gmax:.0f}",
              f"par {nb_top} méthode(s)", delta_color="off")
    stoch = stats[stats["Exécutions"] > 1]
    if len(stoch):
        s_ = stoch.loc[stoch["Variation (%)"].idxmin()]
        k3.metric("Plus stable (aléatoires)", COURT[s_["Méthode"]],
                  f"variation {s_['Variation (%)']:.1f} %", delta_color="off")
    r_ = stats.loc[stats["Temps moyen (s)"].idxmin()]
    k4.metric("Plus rapide", COURT[r_["Méthode"]], f"{r_['Temps moyen (s)'] * 1000:.1f} ms",
              delta_color="off")
    if opt is not None:
        st.caption(f"Optimum exact de cette instance (énumération complète) : **{opt:.0f}**.")
    st.markdown(conclusion(stats))

    st.dataframe(stats.round(2), hide_index=True, width="stretch",
                 column_config={f"% {nom_ref}": st.column_config.ProgressColumn(
                     f"% {nom_ref}", min_value=0, max_value=100, format="%.1f %%"),
                     "Atteint la référence (%)": st.column_config.ProgressColumn(
                     "Atteint la référence", min_value=0, max_value=100, format="%.0f %%")})
    if set(methodes_res) & DETERMINISTES:
        st.caption("Les gloutons n'ont pas de hasard : une seule exécution, écart-type nul. "
                   "« Atteint la référence » = part des exécutions qui trouvent le meilleur gain.")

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

    onglets = st.tabs(["Gains", "Qualité / temps", "Distance et clients", "Tournées",
                       "Convergence", "Toutes les exécutions"])

    with onglets[0]:
        ordre = list(stats["Méthode"])
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Bar(x=[COURT[m] for m in ordre], y=stats["Gain moyen"],
                               error_y=dict(type="data", array=stats["Écart-type"]),
                               marker_color=[COULEUR[m] for m in ordre],
                               hovertemplate="%{x}<br>Gain moyen %{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[COURT[m] for m in ordre], y=stats["Gain max"], mode="markers",
                                 marker=dict(symbol="diamond", size=11, color="#333"),
                                 hovertemplate="%{x}<br>Gain max %{y:.0f}<extra></extra>"))
        fig.add_hline(y=reference, line_dash="dash", line_color=GRIS,
                      annotation_text="optimum" if opt is not None else "meilleur trouvé")
        c1.plotly_chart(mise_en_forme(fig, "Gain moyen ± écart-type (losange : maximum), classé"),
                        width="stretch")
        fig = go.Figure()
        for m in ordre:
            d = df[df["Méthode"] == m]
            fig.add_trace(go.Box(y=d["Gain"], name=COURT[m], marker_color=COULEUR[m],
                                 boxpoints="all", jitter=0.4, pointpos=0))
        c2.plotly_chart(mise_en_forme(fig, f"Dispersion des gains ({nb_res} graines) : stabilité"),
                        width="stretch")

    with onglets[1]:
        fig = go.Figure()
        for _, r in stats.iterrows():
            fig.add_trace(go.Scatter(x=[max(r["Temps moyen (s)"], 1e-4)], y=[r["Gain moyen"]],
                                     mode="markers+text", text=[COURT[r["Méthode"]]],
                                     textposition="top center",
                                     marker=dict(size=16, color=COULEUR[r["Méthode"]]),
                                     hovertemplate=f"{r['Méthode']}<br>Temps %{{x:.3f}} s<br>"
                                                   "Gain moyen %{y:.1f}<extra></extra>"))
        fig.update_xaxes(type="log", title="Temps moyen par exécution (s, échelle log)")
        fig.update_yaxes(title="Gain moyen")
        st.plotly_chart(mise_en_forme(fig, "Compromis qualité / temps de calcul", 460), width="stretch")
        st.caption("En haut à gauche : bon et rapide. Une méthode plus à droite doit gagner nettement "
                   "plus pour justifier son temps. Pour comparer à temps égal, fixe une limite de "
                   "temps dans la barre latérale.")

    with onglets[2]:
        c1, c2, c3 = st.columns(3)
        ordre = list(stats["Méthode"])
        for col, mesure, titre in ((c1, "Distance moyenne", "Distance moyenne parcourue"),
                                   (c2, "Clients moyens", "Clients livrés (moyenne)"),
                                   (c3, "Autonomie restante moy.", "Autonomie restante B − D(T)")):
            fig = go.Figure(go.Bar(x=[COURT[m] for m in ordre], y=stats[mesure],
                                   marker_color=[COULEUR[m] for m in ordre]))
            if mesure == "Distance moyenne":
                fig.add_hline(y=B_res, line_dash="dash", line_color=SERIES[7], annotation_text="B")
            col.plotly_chart(mise_en_forme(fig, titre), width="stretch", key=f"dc_{mesure}")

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
                fig.add_trace(go.Scatter(x=x, y=courbe, name=m, mode="lines",
                                         line=dict(color=COULEUR[m], width=2, shape="hv")))
            else:
                fig.add_trace(go.Scatter(x=[0, 100], y=[b["Gain"]] * 2, name=m, mode="lines",
                                         line=dict(color=COULEUR[m], width=2, dash="dot")))
        fig.update_layout(xaxis_title="Progression de l'exécution (%)",
                          yaxis_title="Meilleur gain réalisable", hovermode="x unified")
        st.plotly_chart(mise_en_forme(fig, "", 440, legende=True), width="stretch")

    with onglets[5]:
        st.dataframe(df.round(2), hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        st.download_button("Télécharger (CSV)", df.to_csv(index=False).encode("utf-8"),
                           f"comparaison_{len(coords) - 1}_clients.csv", "text/csv")

# ======================================================================================
# VUE 2 : TOUTES LES INSTANCES (Q26, Q27)
# ======================================================================================
else:
    st.caption("Q26 : chaque méthode est exécutée sur chaque instance avec les mêmes graines "
               "(B = 180 pour l'énoncé, B = 2400 pour les fichiers, paramètres par défaut). "
               "Q27 : quelle méthode obtient les meilleurs résultats ?")

    def charger_q26():
        if os.path.exists(FICHIER_Q26):
            return pd.read_csv(FICHIER_Q26), os.path.getmtime(FICHIER_Q26)
        return None, None

    with st.expander("Recalculer (plusieurs minutes)"):
        c1, c2 = st.columns(2)
        insts = c1.multiselect("Instances", INSTANCES, default=INSTANCES, format_func=nom_inst)
        nb = c2.number_input("Nombre de graines", 1, 100, 10, key="nb_q26")
        if st.button("Recalculer la Q26", type="primary") and insts:
            with st.spinner("Exécution de toutes les méthodes sur toutes les instances..."):
                st.session_state["q26"] = (comparer_instances(insts, range(nb)), time.time())

    df, date = st.session_state.get("q26", (None, None))
    if df is None:
        df, date = charger_q26()
    if df is None:
        st.info("Aucun résultat enregistré : lance le calcul ci-dessus "
                "(ou `python comparaison.py` en ligne de commande).")
        st.stop()
    st.caption(f"Résultats du {time.strftime('%d/%m/%Y à %H:%M', time.localtime(date))} - "
               f"{df['Graine'].nunique()} graines par méthode aléatoire.")
    t = tableau_q26(df)
    instances = list(dict.fromkeys(t["Instance"]))
    methodes_res = [m for m in METHODES if m in set(t["Méthode"])]

    # ---------------------------------------------------------------- Q27
    st.subheader("Q27 - Quelle méthode obtient les meilleurs résultats ?")
    gagnants = t.loc[t.groupby("Instance", sort=False)["Gain moyen"].idxmax(), ["Instance", "Méthode"]]
    victoires = gagnants["Méthode"].value_counts()
    moy_pct = t.groupby("Méthode")["% du meilleur"].mean().reindex(methodes_res)
    rang_moyen = (t.assign(Rang=t.groupby("Instance")["Gain moyen"].rank(ascending=False))
                  .groupby("Méthode")["Rang"].mean().reindex(methodes_res))
    champion = moy_pct.idxmax()
    k1, k2, k3 = st.columns(3)
    k1.metric("Meilleure méthode globale", COURT[champion],
              f"{moy_pct[champion]:.1f} % du meilleur en moyenne", delta_color="off")
    k2.metric("Instances gagnées", f"{victoires.get(champion, 0)} / {len(instances)}",
              COURT[champion], delta_color="off")
    stoch = t[t["Exécutions"] > 1]
    var_moy = stoch.groupby("Méthode")["Variation (%)"].mean()
    k3.metric("Méthode aléatoire la plus stable", COURT[var_moy.idxmin()],
              f"variation moyenne {var_moy.min():.1f} %", delta_color="off")
    st.markdown("**Gagnant par instance** : " + " · ".join(
        f"{r.Instance} → **{COURT[r.Méthode]}**" for r in gagnants.itertuples()))
    st.dataframe(pd.DataFrame({"Méthode": methodes_res,
                               "% du meilleur (moyenne)": moy_pct.values,
                               "Rang moyen": rang_moyen.values,
                               "Instances gagnées": [victoires.get(m, 0) for m in methodes_res]})
                 .sort_values("Rang moyen").round(2),
                 hide_index=True, width="stretch",
                 column_config={"% du meilleur (moyenne)": st.column_config.ProgressColumn(
                     "% du meilleur (moyenne)", min_value=0, max_value=100, format="%.1f %%")})

    onglets = st.tabs(["Q26 · Tableau comparatif", "Gain selon l'instance", "Temps et passage à l'échelle",
                       "Stabilité", "Toutes les exécutions"])

    with onglets[0]:
        inst = st.selectbox("Instance", ["Toutes"] + instances)
        vue = t if inst == "Toutes" else t[t["Instance"] == inst]
        st.dataframe(vue.round(2), hide_index=True, width="stretch",
                     column_config={"% du meilleur": st.column_config.ProgressColumn(
                         "% du meilleur", min_value=0, max_value=100, format="%.1f %%")})
        st.download_button("Télécharger le tableau (CSV)", t.to_csv(index=False).encode("utf-8"),
                           "q26_tableau.csv", "text/csv")

    with onglets[1]:
        piv = t.pivot(index="Méthode", columns="Instance", values="% du meilleur") \
               .reindex(index=methodes_res, columns=instances)
        fig = go.Figure(go.Heatmap(z=piv.values, x=instances, y=[COURT[m] for m in piv.index],
                                   colorscale="Blues", zmin=max(0, piv.values.min() - 5), zmax=100,
                                   text=piv.values.round(1), texttemplate="%{text} %",
                                   colorbar=dict(title="%")))
        st.plotly_chart(mise_en_forme(fig, "Gain moyen en % du meilleur de chaque instance", 380),
                        width="stretch")
        fig = go.Figure()
        for m in methodes_res:
            d = t[t["Méthode"] == m]
            fig.add_trace(go.Scatter(x=d["Instance"], y=d["Gain moyen"], name=COURT[m],
                                     mode="lines+markers", line=dict(color=COULEUR[m], width=2),
                                     error_y=dict(type="data", array=d["Écart-type"], thickness=1)))
        fig.update_yaxes(type="log", title="Gain moyen (échelle log)")
        st.plotly_chart(mise_en_forme(fig, "Gain moyen ± écart-type selon l'instance", 400, True),
                        width="stretch")

    with onglets[2]:
        fig = go.Figure()
        for m in methodes_res:
            d = t[t["Méthode"] == m]
            fig.add_trace(go.Scatter(x=d["Instance"], y=d["Temps moyen (s)"].clip(lower=1e-4),
                                     name=COURT[m], mode="lines+markers",
                                     line=dict(color=COULEUR[m], width=2)))
        fig.update_yaxes(type="log", title="Temps moyen par exécution (s, échelle log)")
        st.plotly_chart(mise_en_forme(fig, "Temps de calcul selon la taille de l'instance", 400, True),
                        width="stretch")
        fig = go.Figure()
        for m in methodes_res:
            d = t[t["Méthode"] == m]
            fig.add_trace(go.Scatter(x=d["Temps moyen (s)"].clip(lower=1e-4), y=d["% du meilleur"],
                                     name=COURT[m], mode="markers+text", text=d["Instance"],
                                     textposition="top center", marker=dict(size=11, color=COULEUR[m])))
        fig.update_xaxes(type="log", title="Temps moyen (s, échelle log)")
        fig.update_yaxes(title="% du meilleur")
        st.plotly_chart(mise_en_forme(fig, "Qualité / temps, toutes instances", 440, True),
                        width="stretch")

    with onglets[3]:
        piv = stoch.pivot(index="Méthode", columns="Instance", values="Variation (%)") \
                   .reindex(index=[m for m in methodes_res if m not in DETERMINISTES], columns=instances)
        fig = go.Figure(go.Heatmap(z=piv.values, x=instances, y=[COURT[m] for m in piv.index],
                                   colorscale="Oranges", text=piv.values.round(1),
                                   texttemplate="%{text} %", colorbar=dict(title="%")))
        st.plotly_chart(mise_en_forme(fig, "Variation des gains (écart-type / moyenne) : plus "
                                      "c'est bas, plus la méthode est stable", 340), width="stretch")
        inst = st.selectbox("Dispersion sur l'instance", instances, index=min(1, len(instances) - 1))
        fig = go.Figure()
        for m in methodes_res:
            d = df[(df["Instance"] == inst) & (df["Méthode"] == m)]
            fig.add_trace(go.Box(y=d["Gain"], name=COURT[m], marker_color=COULEUR[m],
                                 boxpoints="all", jitter=0.4, pointpos=0))
        st.plotly_chart(mise_en_forme(fig, f"Gains des exécutions - {inst}", 380), width="stretch")

    with onglets[4]:
        st.dataframe(df.round(2), hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        st.download_button("Télécharger toutes les exécutions (CSV)",
                           df.to_csv(index=False).encode("utf-8"), "q26_executions.csv", "text/csv")
