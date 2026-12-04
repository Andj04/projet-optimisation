"""Page Q16 à Q25 : algorithme génétique."""
import random

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, texte_tournee
from genetique import (PARAMETRES_DEFAUT, decoder, population_initiale, tournoi, cle_tri,
                       croisement_ox, mutation_echange, algorithme_genetique, balayage)
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Algorithme génétique (Q16 à Q25)")
st.caption("Individu = permutation de tous les clients. Le décodeur la parcourt et ajoute chaque "
           "client si le drone peut encore le visiter et rentrer : la tournée est toujours "
           "réalisable, et la fitness = somme des priorités des clients de la tournée décodée.")

MODES = {"Sauter le client qui ne rentre pas": "sauter",
         "S'arrêter au premier client qui ne rentre pas": "arreter"}

# ---------------------------------------------------------------- paramètres
with st.sidebar:
    st.header("Paramètres")
    nom_instance, n, B = choisir_instance("_ag")
    coords, p, D = charger(n)
    N = len(coords) - 1
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0)
    d = PARAMETRES_DEFAUT
    taille = st.number_input("Taille de la population", 4, 2000, d["taille_population"])
    nb_gen = st.number_input("Nombre de générations", 1, 20_000, d["nb_generations"])
    p_c = st.slider("Probabilité de croisement p_c", 0.0, 1.0, d["p_croisement"], 0.05)
    p_m = st.slider("Probabilité de mutation p_m", 0.0, 1.0, d["p_mutation"], 0.05)
    k = st.number_input("Taille du tournoi k", 1, 100, d["taille_tournoi"])
    e = st.number_input("Nombre d'élites", 0, 100, d["nb_elites"])
    mode = MODES[st.selectbox("Décodeur", list(MODES))]
    init_glouton = st.checkbox("Ajouter les solutions gloutonnes à la population initiale",
                               d["init_glouton"])
params = {"taille_population": int(taille), "nb_generations": int(nb_gen), "p_croisement": p_c,
          "p_mutation": p_m, "taille_tournoi": int(k), "nb_elites": int(e),
          "mode_decodeur": mode, "init_glouton": init_glouton}
if e >= taille:
    st.warning("Le nombre d'élites doit être inférieur à la taille de la population.")
    st.stop()


@st.cache_data(show_spinner=False)
def lancer(n, B, graine, params):
    coords, p, D = charger(n)
    return algorithme_genetique(D, p, B, **dict(params), graine=graine)


@st.cache_data(show_spinner=False)
def lancer_balayage(n, B, parametre, valeurs, nb, base):
    coords, p, D = charger(n)
    return pd.DataFrame(balayage(D, p, B, parametre, valeurs, range(nb), dict(base)))


Dl, pl = D.tolist(), [float(x) for x in p]
pop0 = population_initiale(int(taille), Dl, pl, B, random.Random(graine), mode)


def court(genes, nb=15):
    return str(genes[:nb])[:-1] + (", ...]" if len(genes) > nb else "]")


onglets = st.tabs(["Q16-Q17 · Population", "Q18 · Tournoi", "Q19 · Croisement OX",
                   "Q20-Q21 · Mutation", "Q22-Q24 · Exécution", "Q25 · Paramètres"])

# =============================================================== Q16-Q17
with onglets[0]:
    st.markdown("**Structure (Q16)** : la population est une liste d'individus ; chacun garde sa "
                "permutation, sa tournée décodée, sa fitness et sa distance, pour ne pas "
                "redécoder à chaque tournoi.")
    st.code('individu = {"genes": [...], "tournee": [...], "fitness": P, "distance": D}',
            language="python")
    st.markdown(f"**Population initiale (Q17)** : {int(taille)} permutations aléatoires, "
                "décodées et évaluées.")
    st.dataframe(pd.DataFrame([{"Individu": i + 1, "Permutation": court(ind["genes"]),
                                "Tournée décodée": texte_tournee(ind["tournee"]),
                                "Fitness": ind["fitness"], "Distance": round(ind["distance"], 1)}
                               for i, ind in enumerate(pop0)]),
                 hide_index=True, width="stretch", height=300)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Histogram(x=[ind["fitness"] for ind in pop0], marker_color=SERIES[0]))
        fig.update_layout(title="Fitness de la population initiale", height=320,
                          xaxis_title="Fitness (somme des priorités)", yaxis_title="Individus",
                          margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Décodage pas à pas du 1er individu**")
        genes = pop0[0]["genes"]
        L, dernier, etapes = 0.0, 0, []
        for c in genes:
            ajout = D[dernier, c] + D[c, 0] - D[dernier, 0]
            ok = L + ajout <= B + 1e-9
            etapes.append({"Client": c, "Priorité": p[c], "Distance si ajouté": round(L + ajout, 1),
                           "Ajouté": "oui" if ok else ("non : sauté" if mode == "sauter" else "non : arrêt")})
            if ok:
                L, dernier = L + ajout, c
            elif mode == "arreter":
                break
        st.dataframe(pd.DataFrame(etapes), hide_index=True, width="stretch", height=280)

# =============================================================== Q18
with onglets[1]:
    st.markdown(f"On tire **k = {int(k)}** individus au hasard et on garde le meilleur. Plus k est "
                "grand, plus les meilleurs sont favorisés (pression de sélection).")
    tirage = st.number_input("Tirage", 0, 10_000, 0, key="t18")
    alea = random.Random(tirage)
    candidats = alea.sample(range(len(pop0)), min(int(k), len(pop0)))
    gagnant = min(candidats, key=lambda i: cle_tri(pop0[i]))
    st.dataframe(pd.DataFrame([{"Individu": i + 1, "Fitness": pop0[i]["fitness"],
                                "Distance": round(pop0[i]["distance"], 1),
                                "Gagnant": "✔" if i == gagnant else ""} for i in candidats]),
                 hide_index=True, width="stretch")
    # pression de sélection : fréquence de sélection selon le rang, sur 5000 tournois
    alea = random.Random(0)
    rang = {id(ind): r for r, ind in enumerate(sorted(pop0, key=cle_tri))}
    compte = [0] * len(pop0)
    for _ in range(5000):
        compte[rang[id(tournoi(pop0, int(k), alea))]] += 1
    fig = go.Figure(go.Bar(x=list(range(1, len(pop0) + 1)), y=[c / 50 for c in compte],
                           marker_color=SERIES[0]))
    fig.update_layout(title=f"Fréquence de sélection selon le rang (5000 tournois, k = {int(k)})",
                      height=300, xaxis_title="Rang dans la population (1 = meilleur)",
                      yaxis_title="% des sélections", margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

# =============================================================== Q19
with onglets[2]:
    st.markdown("On copie un segment du parent 1 au même endroit, puis on remplit les cases vides "
                "de gauche à droite avec les autres clients **dans l'ordre du parent 2**. "
                "L'enfant est toujours une permutation valide (aucun doublon, aucun oubli).")
    P1, P2 = [1, 2, 3, 4, 5, 6, 7, 8], [4, 5, 2, 1, 8, 7, 6, 3]
    c1, c2 = st.columns(2)
    i = c1.number_input("Début du segment (position)", 1, 8, 2) - 1
    j = c2.number_input("Fin du segment (position)", 1, 8, 4) - 1
    if i > j:
        st.warning("Le début doit être avant la fin.")
    else:
        e1, e2 = croisement_ox(P1, P2, None, (i, j))
        st.code(f"Parent 1 : {P1}\nParent 2 : {P2}\n"
                f"Segment de P1 (positions {i + 1} à {j + 1}) : {P1[i:j + 1]}\n"
                f"Enfant 1 : {e1}\n"
                f"Segment de P2 (positions {i + 1} à {j + 1}) : {P2[i:j + 1]}\n"
                f"Enfant 2 : {e2}", language="text")
    st.markdown("**Sur deux individus de la population** (premiers clients seulement) :")
    a, b = pop0[0], pop0[1 % len(pop0)]
    c1g, c2g = croisement_ox(a["genes"], b["genes"], random.Random(graine))
    lignes = [("Parent 1", a["genes"]), ("Parent 2", b["genes"]), ("Enfant 1", c1g), ("Enfant 2", c2g)]
    st.dataframe(pd.DataFrame([{"": nom, "Permutation": court(g),
                                "Fitness après décodage": float(sum(p[c] for c in decoder(g, Dl, B, mode)[0]))}
                               for nom, g in lignes]), hide_index=True, width="stretch")

# =============================================================== Q20-Q21
with onglets[3]:
    st.markdown(f"On tire **u** au hasard entre 0 et 1. Si **u < p_m = {p_m}**, on échange deux "
                "positions tirées au hasard ; sinon l'individu ne change pas.")
    tirage = st.number_input("Tirage", 0, 10_000, 0, key="t20")
    alea = random.Random(tirage)
    u = alea.random()
    alea = random.Random(tirage)
    avant = pop0[0]["genes"]
    apres = mutation_echange(avant, p_m, alea)
    positions = [x + 1 for x in range(len(avant)) if avant[x] != apres[x]]
    st.code(f"u = {u:.3f}  ->  {'u < p_m : mutation' if u < p_m else 'u >= p_m : pas de mutation'}\n"
            f"avant : {court(avant, 20)}\naprès : {court(apres, 20)}"
            + (f"\npositions échangées : {positions}" if positions else ""), language="text")
    t_av, t_ap = decoder(avant, Dl, B, mode)[0], decoder(apres, Dl, B, mode)[0]
    if positions and t_av == t_ap:
        st.info("Mutation **neutre** : les deux positions échangées sont hors de la partie "
                "utilisée par le décodeur, la tournée ne change pas.")
    elif positions:
        st.success(f"Tournée modifiée : fitness {sum(p[c] for c in t_av):.0f} → "
                   f"{sum(p[c] for c in t_ap):.0f}")
    # effet de p_m sur la population : part de mutants et de mutations qui changent la tournée
    alea = random.Random(1)
    mutants = utiles = 0
    for ind in pop0 * 20:
        g = mutation_echange(ind["genes"], p_m, alea)
        if g is not ind["genes"]:
            mutants += 1
            utiles += decoder(g, Dl, B, mode)[0] != ind["tournee"]
    st.markdown(f"Sur {len(pop0) * 20} essais : **{100 * mutants / (len(pop0) * 20):.0f} %** "
                f"d'individus mutés (≈ p_m), dont **{100 * utiles / max(mutants, 1):.0f} %** "
                "changent vraiment la tournée.")

# =============================================================== Q22-Q24
with onglets[4]:
    with st.spinner("Exécution de l'algorithme génétique..."):
        r = lancer(n, B, graine, tuple(sorted(params.items())))
    s = r["solution"]
    L = distance_tournee(s, D)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Gain (fitness)", f"{fonction_objectif(s, p):.0f}")
    c2.metric("Distance", f"{L:.1f}")
    c3.metric("Clients livrés", len(s))
    c4.metric("Autonomie restante", f"{B - L:.1f}")
    c5.metric("Temps", f"{r['temps']:.2f} s")
    st.caption(f"{r['generations']} générations, {r['evaluations']:,} individus évalués. "
               "Grâce à l'élitisme, la meilleure fitness ne baisse jamais.".replace(",", " "))
    h = pd.DataFrame(r["historique"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Fitness", "Diversité (part de tournées différentes)"))
    for col, nom, coul, trait in (("meilleur", "Meilleure trouvée", SERIES[2], "solid"),
                                  ("moyenne", "Moyenne de la population", SERIES[0], "solid"),
                                  ("pire", "Pire de la population", GRIS, "dot")):
        fig.add_trace(go.Scatter(x=h["generation"], y=h[col], name=nom,
                                 line=dict(color=coul, width=2, dash=trait)), 1, 1)
    fig.add_trace(go.Scatter(x=h["generation"], y=100 * h["diversite"], name="Diversité (%)",
                             line=dict(color=SERIES[1], width=2)), 2, 1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")
    fig.update_xaxes(title_text="Génération", row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(figure_tournees(coords, p, D, [s] if s else [],
                                    f"Meilleure tournée - gain {fonction_objectif(s, p):.0f}, D = {L:.0f}"),
                    width="stretch")
    st.markdown("**Solution**")
    st.dataframe(pd.DataFrame([{"Tournée": texte_tournee(s), "Clients": len(s),
                                "Gain": fonction_objectif(s, p), "Distance": round(L, 1)}]),
                 hide_index=True, width="stretch",
                 column_config={"Tournée": st.column_config.TextColumn(width="large")})
    st.code(f"solution = {s}\nindividu = {court(r['individu']['genes'], 30)}", language="python")

# =============================================================== Q25
with onglets[5]:
    st.markdown("On fait varier **un paramètre à la fois**, les autres restant ceux de la barre "
                "latérale, et on lance chaque réglage avec plusieurs graines.")
    CHOIX = {"Taille de la population": ("taille_population", [10, 20, 50, 100, 200]),
             "Nombre de générations": ("nb_generations", [50, 100, 200, 500, 1000]),
             "Probabilité de mutation p_m": ("p_mutation", [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]),
             "Probabilité de croisement p_c": ("p_croisement", [0.0, 0.3, 0.6, 0.9, 1.0]),
             "Taille du tournoi k": ("taille_tournoi", [1, 2, 3, 5, 10]),
             "Nombre d'élites": ("nb_elites", [0, 1, 2, 5, 10]),
             "Décodeur": ("mode_decodeur", ["sauter", "arreter"]),
             "Population initiale avec gloutons": ("init_glouton", [False, True])}
    c1, c2, c3 = st.columns([2, 2, 1])
    nom_p = c1.selectbox("Paramètre", list(CHOIX))
    cle_p, valeurs_def = CHOIX[nom_p]
    valeurs = tuple(c2.multiselect("Valeurs", valeurs_def, default=valeurs_def, key="v_" + cle_p))
    nb = c3.number_input("Graines", 1, 50, 10, key="nb25")
    if valeurs and st.button("Lancer le balayage", type="primary"):
        with st.spinner("Calcul en cours..."):
            st.session_state["q25"] = (nom_p, lancer_balayage(n, B, cle_p, valeurs, int(nb),
                                                              tuple(sorted(params.items()))))
    if "q25" in st.session_state:
        nom_res, df = st.session_state["q25"]
        df = df.assign(Valeur=df["Valeur"].astype(str))
        stats = (df.groupby("Valeur", sort=False)
                 .agg(**{"Gain moyen": ("Gain", "mean"), "Gain max": ("Gain", "max"),
                         "Écart-type": ("Gain", "std"), "Clients moyens": ("Clients", "mean"),
                         "Évaluations": ("Évaluations", "mean"), "Temps moyen (s)": ("Temps (s)", "mean")})
                 .round(2).reset_index())
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Bar(x=stats["Valeur"], y=stats["Gain moyen"], marker_color=SERIES[0],
                               error_y=dict(type="data", array=stats["Écart-type"].fillna(0))))
        fig.add_trace(go.Scatter(x=stats["Valeur"], y=stats["Gain max"], mode="markers",
                                 marker=dict(symbol="diamond", size=10, color="#333")))
        fig.update_layout(title=f"Gain moyen ± écart-type selon « {nom_res} » (losange : max)",
                          height=360, showlegend=False, xaxis_title=nom_res, xaxis_type="category",
                          margin=dict(l=10, r=10, t=50, b=10))
        c1.plotly_chart(fig, width="stretch")
        fig = go.Figure(go.Bar(x=stats["Valeur"], y=stats["Temps moyen (s)"], marker_color=SERIES[1]))
        fig.update_layout(title="Temps moyen par exécution (s)", height=360, xaxis_title=nom_res,
                          xaxis_type="category", margin=dict(l=10, r=10, t=50, b=10))
        c2.plotly_chart(fig, width="stretch")
        st.dataframe(stats, hide_index=True, width="stretch")
        with st.expander("Toutes les exécutions"):
            st.dataframe(df.round(2), hide_index=True, width="stretch")
