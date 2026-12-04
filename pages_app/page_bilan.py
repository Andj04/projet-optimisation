"""Page Bilan toutes instances (Q26, Q27) : résultats précalculés (ou recalculés)
de toutes les méthodes sur les cinq instances."""
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from comparaison import (METHODES, DETERMINISTES, INSTANCES, FICHIER_Q26, comparer_instances,
                         tableau_q26, nom_instance as nom_inst)
from visualisation import COURT, COULEUR_METHODE as COULEUR, afficher, style, entete, pastille

entete("Bilan sur toutes les instances",
       "Chaque méthode est exécutée sur les cinq instances, de 10 à 1000 clients, avec les mêmes "
       "graines (B = 180 pour l'énoncé, 2400 pour les fichiers, paramètres par défaut).",
       "Q26 – Q27")

with st.sidebar:
    st.subheader("Recalculer")
    st.caption("Les résultats affichés sont précalculés. Le recalcul prend plusieurs minutes.")
    insts = st.pills("Instances", INSTANCES, selection_mode="multi", default=INSTANCES,
                     format_func=nom_inst) or []
    nb = st.number_input("Nombre de graines", 1, 100, 10, key="nb_q26")
    if st.button("Recalculer", type="primary", icon=":material/refresh:", width="stretch") and insts:
        with st.spinner("Exécution de toutes les méthodes sur toutes les instances..."):
            st.session_state["q26"] = (comparer_instances(insts, range(nb)), time.time())

df, date = st.session_state.get("q26", (None, None))
if df is None and os.path.exists(FICHIER_Q26):
    df, date = pd.read_csv(FICHIER_Q26), os.path.getmtime(FICHIER_Q26)
if df is None:
    st.info("Aucun résultat enregistré : lance le calcul depuis la barre latérale "
            "(ou `python comparaison.py` en ligne de commande).", icon=":material/info:")
    st.stop()

t = tableau_q26(df)
instances = list(dict.fromkeys(t["Instance"]))
# méthodes présentes dans les résultats : ordre de METHODES, puis les éventuelles autres
methodes_res = ([m for m in METHODES if m in set(t["Méthode"])]
                + [m for m in dict.fromkeys(t["Méthode"]) if m not in METHODES])

# ---------------------------------------------------------------- Q27 : verdict
gagnants = t.loc[t.groupby("Instance", sort=False)["Gain moyen"].idxmax(), ["Instance", "Méthode"]]
victoires = gagnants["Méthode"].value_counts()
moy_pct = t.groupby("Méthode")["% du meilleur"].mean().reindex(methodes_res)
rang_moyen = (t.assign(Rang=t.groupby("Instance")["Gain moyen"].rank(ascending=False))
              .groupby("Méthode")["Rang"].mean().reindex(methodes_res))
champion = moy_pct.idxmax()
stoch = t[t["Exécutions"] > 1]
var_moy = stoch.groupby("Méthode")["Variation (%)"].mean()

k1, k2, k3 = st.columns(3)
k1.metric("Meilleure méthode globale", COURT[champion],
          f"{moy_pct[champion]:.1f} % du meilleur en moyenne", delta_color="off", delta_arrow="off", border=True)
k2.metric("Instances gagnées", f"{victoires.get(champion, 0)} / {len(instances)}",
          COURT[champion], delta_color="off", delta_arrow="off", border=True)
k3.metric("Méthode aléatoire la plus stable", COURT[var_moy.idxmin()],
          f"variation moyenne {var_moy.min():.1f} %", delta_color="off", delta_arrow="off", border=True)

c1, c2 = st.columns([1, 1.25], gap="large")
with c1:
    st.markdown("##### :material/emoji_events: Gagnant par instance")
    for r in gagnants.itertuples():
        st.markdown(f"{pastille(COULEUR[r.Méthode])}**{r.Instance}** → {r.Méthode}",
                    unsafe_allow_html=True)
    st.caption(f"Résultats du {time.strftime('%d/%m/%Y à %H:%M', time.localtime(date))} · "
               f"{df['Graine'].nunique()} graines par méthode aléatoire.")
with c2:
    st.markdown("##### :material/leaderboard: Classement général")
    st.dataframe(pd.DataFrame({"Méthode": methodes_res,
                               "% du meilleur (moyenne)": moy_pct.values,
                               "Rang moyen": rang_moyen.values,
                               "Instances gagnées": [victoires.get(m, 0) for m in methodes_res]})
                 .sort_values("Rang moyen").round(2),
                 hide_index=True, width="stretch",
                 column_config={"% du meilleur (moyenne)": st.column_config.ProgressColumn(
                     "% du meilleur (moyenne)", min_value=0, max_value=100, format="%.1f %%")})

st.write("")
onglets = st.tabs([":material/grid_on: Qualité par instance", ":material/speed: Temps de calcul",
                   ":material/stacked_line_chart: Stabilité", ":material/table: Tableau Q26",
                   ":material/dataset: Toutes les exécutions"])

with onglets[0]:
    piv = t.pivot(index="Méthode", columns="Instance", values="% du meilleur") \
           .reindex(index=methodes_res, columns=instances)
    fig = go.Figure(go.Heatmap(z=piv.values, x=instances, y=[COURT[m] for m in piv.index],
                               colorscale="Blues", zmin=max(0, piv.values.min() - 5), zmax=100,
                               text=piv.values.round(1), texttemplate="%{text} %",
                               xgap=3, ygap=3, colorbar=dict(title="%", thickness=12, outlinewidth=0)))
    afficher(style(fig, "Gain moyen en % du meilleur de chaque instance", 380,
                   yaxis_autorange="reversed"))
    fig = go.Figure()
    for m in methodes_res:
        d = t[t["Méthode"] == m]
        fig.add_trace(go.Scatter(x=d["Instance"], y=d["Gain moyen"], name=COURT[m],
                                 mode="lines+markers", line=dict(color=COULEUR[m], width=2.5),
                                 marker=dict(size=8),
                                 error_y=dict(type="data", array=d["Écart-type"], thickness=1)))
    afficher(style(fig, "Gain moyen ± écart-type selon l'instance", 420, yaxis_type="log",
                   yaxis_title="Gain moyen (échelle log)"))

with onglets[1]:
    c1, c2 = st.columns(2, gap="medium")
    fig = go.Figure()
    for m in methodes_res:
        d = t[t["Méthode"] == m]
        fig.add_trace(go.Scatter(x=d["Instance"], y=d["Temps moyen (s)"].clip(lower=1e-4),
                                 name=COURT[m], mode="lines+markers",
                                 line=dict(color=COULEUR[m], width=2.5), marker=dict(size=8)))
    with c1:
        afficher(style(fig, "Temps de calcul selon la taille", 440, yaxis_type="log",
                       yaxis_title="Temps moyen par exécution (s, log)"))
    fig = go.Figure()
    for m in methodes_res:
        d = t[t["Méthode"] == m]
        fig.add_trace(go.Scatter(x=d["Temps moyen (s)"].clip(lower=1e-4), y=d["% du meilleur"],
                                 name=COURT[m], mode="markers",
                                 marker=dict(size=12, color=COULEUR[m],
                                             line=dict(color="white", width=1.5)),
                                 customdata=d["Instance"],
                                 hovertemplate=COURT[m] + " · %{customdata}<br>Temps %{x:.3f} s"
                                               "<br>%{y:.1f} % du meilleur<extra></extra>"))
    with c2:
        afficher(style(fig, "Qualité / temps, toutes instances", 440, xaxis_type="log",
                       xaxis_title="Temps moyen (s, log)", yaxis_title="% du meilleur"))

with onglets[2]:
    piv = stoch.pivot(index="Méthode", columns="Instance", values="Variation (%)") \
               .reindex(index=[m for m in methodes_res if m not in DETERMINISTES], columns=instances)
    fig = go.Figure(go.Heatmap(z=piv.values, x=instances, y=[COURT[m] for m in piv.index],
                               colorscale="Oranges", text=piv.values.round(1),
                               texttemplate="%{text} %", xgap=3, ygap=3,
                               colorbar=dict(title="%", thickness=12, outlinewidth=0)))
    afficher(style(fig, "Variation des gains (écart-type / moyenne) : plus c'est bas, plus la "
                        "méthode est stable", 340, yaxis_autorange="reversed"))
    c1, _ = st.columns([1, 2])
    inst = c1.selectbox("Dispersion sur l'instance", instances, index=min(1, len(instances) - 1))
    fig = go.Figure()
    for m in methodes_res:
        d = df[(df["Instance"] == inst) & (df["Méthode"] == m)]
        fig.add_trace(go.Box(y=d["Gain"], name=COURT[m], marker_color=COULEUR[m],
                             boxpoints="all", jitter=0.4, pointpos=0))
    afficher(style(fig, f"Gains des exécutions · {inst}", 400, legende=False))

with onglets[3]:
    c1, _ = st.columns([1, 2])
    inst = c1.selectbox("Instance", ["Toutes"] + instances)
    vue = t if inst == "Toutes" else t[t["Instance"] == inst]
    st.dataframe(vue.round(2), hide_index=True, width="stretch",
                 column_config={"% du meilleur": st.column_config.ProgressColumn(
                     "% du meilleur", min_value=0, max_value=100, format="%.1f %%")})
    st.download_button("Télécharger le tableau (CSV)", t.to_csv(index=False).encode("utf-8"),
                       "q26_tableau.csv", "text/csv", icon=":material/download:")

with onglets[4]:
    st.dataframe(df.round(2), hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.download_button("Télécharger toutes les exécutions (CSV)",
                       df.to_csv(index=False).encode("utf-8"), "q26_executions.csv", "text/csv",
                       icon=":material/download:")
