"""Section d'interface « Comparer des réglages », partagée par les pages du recuit
simulé et de l'algorithme génétique."""
import re

import plotly.graph_objects as go
import streamlit as st

from reglages import comparer_reglages, classement, ecart_net, grille
from visualisation import SERIES, afficher, style


def _lire_valeurs(texte, type_):
    """'0.8, 0.9 ; 0.95' -> [0.8, 0.9, 0.95] (décimales avec un point)."""
    morceaux = [m for m in re.split(r"[;,\s]+", texte.strip()) if m]
    conv = int if type_ == "int" else float
    valeurs = []
    for m in morceaux:
        v = conv(float(m)) if type_ == "int" else conv(m)
        if v not in valeurs:
            valeurs.append(v)
    return valeurs


def _choix_valeurs(spec, nom, base, cle):
    cle_p, type_, suggestions = spec[nom]
    if type_ == "choix":
        return st.multiselect("Valeurs à tester", suggestions, default=suggestions,
                              format_func=lambda v: {True: "oui", False: "non"}.get(v, str(v)),
                              key=f"{cle}_v_{cle_p}")
    defaut = ", ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in suggestions)
    texte = st.text_input("Valeurs à tester", defaut, key=f"{cle}_v_{cle_p}",
                          help="Séparées par des virgules, décimales avec un point "
                               f"(ex. 0.9, 0.95). Valeur actuelle : {base[cle_p]:g}.")
    try:
        valeurs = _lire_valeurs(texte, type_)
    except ValueError:
        st.error("Uniquement des nombres séparés par des virgules (décimales avec un point).")
        return []
    return valeurs


def section_reglages(methode, cle, D, p, B, base, spec, signature, valider=None, nb_defaut=10):
    """methode : "recuit" ou "genetique".
    spec : {libellé : (clé du paramètre, "float" | "int" | "choix", valeurs proposées)}.
    base : paramètres actuels (barre latérale) ; signature : identifie l'instance et
    les réglages de base, pour prévenir si on les a changés depuis le calcul.
    valider(params) -> message d'erreur ou None, pour écarter les réglages impossibles."""
    libelles = {v[0]: k for k, v in spec.items()}

    with st.container(border=True):
        mode = st.radio("Que veux-tu comparer ?", ["Un paramètre", "Deux paramètres (grille)"],
                        horizontal=True, key=f"{cle}_mode")
        c1, c2 = st.columns([1, 2])
        nom1 = c1.selectbox("Paramètre", list(spec), key=f"{cle}_p1")
        with c2:
            valeurs1 = _choix_valeurs(spec, nom1, base, cle)
        variations = {spec[nom1][0]: valeurs1}
        if mode != "Un paramètre":
            c1, c2 = st.columns([1, 2])
            autres = [n for n in spec if n != nom1]
            nom2 = c1.selectbox("Second paramètre", autres, key=f"{cle}_p2")
            with c2:
                variations[spec[nom2][0]] = _choix_valeurs(spec, nom2, base, cle)

        nb_reglages = 1
        for v in variations.values():
            nb_reglages *= len(v)
        c1, c2, c3, c4 = st.columns([1, 1, 2, 1.1], vertical_alignment="bottom")
        nb = c1.number_input("Graines par réglage", 1, 100, nb_defaut, key=f"{cle}_nb",
                             help="Chaque réglage est lancé avec les mêmes graines : "
                                  "la comparaison est équitable.")
        limite = c2.number_input("Limite de temps (s)", 0.0, 600.0, 0.0, key=f"{cle}_t",
                                 help="0 = aucune. Sinon chaque exécution s'arrête à cette "
                                      "durée : on compare les réglages à budget de temps égal.")
        c3.caption(f"**{nb_reglages} réglage(s) × {nb} graines = {nb_reglages * nb} exécutions.** "
                   "Les autres paramètres sont ceux de la barre latérale.")
        lancer = c4.button("Comparer", type="primary", icon=":material/play_arrow:",
                           width="stretch", key=f"{cle}_go")

    if lancer:
        if not all(variations.values()):
            st.warning("Donne au moins une valeur à chaque paramètre.", icon=":material/warning:")
        else:
            erreurs = set()
            if valider:
                for _, params in grille(base, variations):
                    e = valider(params)
                    if e:
                        erreurs.add(e)
            if erreurs:
                st.error(" ".join(sorted(erreurs)), icon=":material/error:")
            else:
                barre = st.progress(0.0, text="Lancement…")
                df, meilleures = comparer_reglages(
                    methode, D, p, B, base, variations, range(int(nb)), limite or None, libelles,
                    progression=lambda f, nom: barre.progress(f, text=f"{nom} · {100 * f:.0f} %"))
                barre.empty()
                st.session_state[cle] = {"df": df, "meilleures": meilleures, "signature": signature,
                                         "colonnes": [libelles[c] for c in variations], "nb": int(nb)}

    res = st.session_state.get(cle)
    if res is None:
        st.info("Choisis un ou deux paramètres et les valeurs à tester, puis clique sur "
                "« Comparer ».", icon=":material/tune:")
        return
    if res["signature"] != signature:
        st.warning("L'instance ou les paramètres de la barre latérale ont changé depuis ce "
                   "calcul : relance « Comparer » pour mettre à jour.", icon=":material/sync_problem:")
    afficher_resultats(res)


def afficher_resultats(res):
    df, meilleures, colonnes = res["df"], res["meilleures"], res["colonnes"]
    t = classement(df)
    best = t.iloc[0]

    # ------------------------------------------------------------ verdict
    k1, k2, k3 = st.columns(3)
    k1.metric("Meilleur gain moyen", f"{best['Gain moyen']:.1f}",
              f"± {best['Écart-type']:.1f} (écart-type)", delta_color="off", delta_arrow="off",
              border=True)
    actuel = t[t["Actuel"]]
    if len(actuel) and not actuel.iloc[0]["Rang"] == 1:
        a = actuel.iloc[0]
        k2.metric("Gain par rapport au réglage actuel", f"{best['Gain moyen'] - a['Gain moyen']:+.1f}",
                  f"{100 * (best['Gain moyen'] / a['Gain moyen'] - 1):+.1f} %", border=True)
    elif len(actuel):
        k2.metric("Réglage actuel", "déjà le meilleur", delta=None, border=True)
    else:
        k2.metric("Réglage actuel", "non testé", border=True)
    k3.metric("Temps moyen du meilleur", f"{best['Temps moyen (s)']:.2f} s", border=True)

    texte = f"**Meilleur réglage : {best['Réglage']}** (gain moyen {best['Gain moyen']:.1f})."
    if len(t) > 1:
        second = t.iloc[1]
        z = ecart_net(best, second)
        if z >= 2:
            texte += (f" Il devance nettement le 2ᵉ ({second['Réglage']}, "
                      f"{second['Gain moyen']:.1f}) : l'écart dépasse 2 erreurs-types, il n'est "
                      "probablement pas dû au hasard.")
        else:
            rapide = t.iloc[:2].sort_values("Temps moyen (s)").iloc[0]
            texte += (f" Mais l'écart avec le 2ᵉ ({second['Réglage']}, {second['Gain moyen']:.1f}) "
                      "est faible par rapport à la dispersion des résultats : les deux sont "
                      f"**équivalents** compte tenu du hasard. Le plus rapide est "
                      f"{rapide['Réglage']}. Ajoute des graines pour départager.")
    st.success(texte, icon=":material/emoji_events:")

    st.dataframe(t[["Rang", "Réglage", "Actuel", "Gain moyen", "Écart-type", "Gain max", "Gain min",
                    "% du meilleur", "Clients moyens", "Temps moyen (s)"]].round(2),
                 hide_index=True, width="stretch",
                 column_config={"% du meilleur": st.column_config.ProgressColumn(
                     "% du meilleur", min_value=0, max_value=100, format="%.1f %%"),
                     "Actuel": st.column_config.CheckboxColumn(
                         "Actuel", help="Réglage de la barre latérale")})

    ordre = list(dict.fromkeys(df["Réglage"]))          # ordre des valeurs testées
    stats = t.set_index("Réglage").reindex(ordre)
    couleurs = [SERIES[2] if r == best["Réglage"] else (SERIES[0] if not stats.loc[r, "Actuel"]
                                                        else SERIES[3]) for r in ordre]
    court = [r if len(colonnes) > 1 else r.split(" = ", 1)[1] for r in ordre]
    titre_x = " / ".join(colonnes)

    onglets = st.tabs([":material/bar_chart: Gain par réglage", ":material/speed: Qualité / temps",
                       ":material/show_chart: Convergence", ":material/table: Données"])
    with onglets[0]:
        if len(colonnes) == 2:
            c1, c2 = st.columns(2, gap="medium")
            for col, mesure, echelle in ((c1, "Gain moyen", "Blues"), (c2, "Temps moyen (s)", "Oranges")):
                piv = df.groupby(colonnes, sort=False).agg(
                    v=("Gain" if mesure == "Gain moyen" else "Temps (s)", "mean")).reset_index() \
                    .pivot(index=colonnes[0], columns=colonnes[1], values="v")
                piv = piv.reindex(index=list(dict.fromkeys(df[colonnes[0]])),
                                  columns=list(dict.fromkeys(df[colonnes[1]])))
                fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns],
                                           y=[str(i) for i in piv.index], colorscale=echelle,
                                           text=piv.values.round(1 if mesure == "Gain moyen" else 2),
                                           texttemplate="%{text}", xgap=3, ygap=3,
                                           colorbar=dict(thickness=12, outlinewidth=0)))
                with col:
                    afficher(style(fig, mesure, 360, xaxis_title=colonnes[1], yaxis_title=colonnes[0],
                                   xaxis_type="category", yaxis_type="category"),
                             key=f"hm_{mesure}_{id(res)}")
        c1, c2 = st.columns(2, gap="medium")
        fig = go.Figure(go.Bar(x=court, y=stats["Gain moyen"], marker_color=couleurs, name="Gain moyen",
                               error_y=dict(type="data", array=stats["Écart-type"], color="#94a3b8"),
                               hovertemplate="%{x}<br>Gain moyen %{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=court, y=stats["Gain max"], mode="markers", name="Maximum",
                                 marker=dict(symbol="diamond", size=10, color="#1e293b")))
        with c1:
            afficher(style(fig, "Gain moyen ± écart-type (vert : meilleur, jaune : actuel)", 400,
                           legende=False, xaxis_title=titre_x, xaxis_type="category"))
        fig = go.Figure()
        for r, x, c in zip(ordre, court, couleurs):
            fig.add_trace(go.Box(y=df.loc[df["Réglage"] == r, "Gain"], name=x, marker_color=c,
                                 boxpoints="all", jitter=0.4, pointpos=0))
        with c2:
            afficher(style(fig, f"Dispersion des gains ({res['nb']} graines) : stabilité", 400,
                           legende=False, xaxis_title=titre_x, xaxis_type="category"))

    with onglets[1]:
        fig = go.Figure()
        for r, x, c in zip(ordre, court, couleurs):
            fig.add_trace(go.Scatter(x=[max(stats.loc[r, "Temps moyen (s)"], 1e-4)],
                                     y=[stats.loc[r, "Gain moyen"]], mode="markers+text", text=[x],
                                     textposition="top center", name=r,
                                     marker=dict(size=16, color=c, line=dict(color="white", width=2)),
                                     hovertemplate=r + "<br>Temps %{x:.3f} s<br>Gain moyen %{y:.1f}"
                                                       "<extra></extra>"))
        afficher(style(fig, "Compromis qualité / temps", 440, legende=False, xaxis_type="log",
                       xaxis_title="Temps moyen par exécution (s, échelle log)",
                       yaxis_title="Gain moyen"))
        st.caption("En haut à gauche : bon et rapide. Un réglage plus lent doit gagner nettement "
                   "plus pour valoir le coup. Pour comparer à temps égal, fixe une limite de temps.")

    with onglets[2]:
        st.caption("Meilleur gain réalisable au fil de l'exécution (meilleure graine de chaque "
                   "réglage). Les 8 meilleurs réglages sont affichés.")
        fig = go.Figure()
        for k, r in enumerate(list(t["Réglage"])[:8]):
            courbe = meilleures[r]["courbe"]
            fig.add_trace(go.Scatter(x=list(range(len(courbe))), y=courbe, mode="lines", name=r,
                                     line=dict(color=SERIES[k], width=2.5 if k == 0 else 1.8,
                                               shape="hv")))
        afficher(style(fig, "", 440, xaxis_title="Palier / génération",
                       yaxis_title="Meilleur gain réalisable", hovermode="x unified",
                       legend=dict(orientation="v", y=0.02, yanchor="bottom", x=0.99,
                                   xanchor="right", bgcolor="rgba(255,255,255,0.8)")))

    with onglets[3]:
        st.dataframe(df.round(2), hide_index=True, width="stretch",
                     column_config={"Tournée": st.column_config.TextColumn(width="large")})
        st.download_button("Télécharger (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "comparaison_reglages.csv", "text/csv", icon=":material/download:")
