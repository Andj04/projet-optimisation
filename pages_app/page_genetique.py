"""Page Algorithme génétique (Q16 à Q25)."""
import random

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from outils import distance_tournee, fonction_objectif, texte_tournee
from genetique import (PARAMETRES_DEFAUT, decoder, population_initiale, tournoi, cle_tri,
                       croisement_ox, mutation_echange, algorithme_genetique)
from ui_reglages import section_reglages
from visualisation import (SERIES, GRIS, charger, choisir_instance, figure_tournees, afficher,
                           style, entete, indicateurs, bloc_solution)

entete("Algorithme génétique",
       "Faire évoluer une population de tournées : les meilleures se reproduisent "
       "(croisement), avec un peu de hasard (mutation).", "Q16 – Q25")

MODES = {"Sauter le client qui ne rentre pas": "sauter",
         "S'arrêter au premier client qui ne rentre pas": "arreter"}

with st.sidebar:
    st.subheader("Instance")
    nom_instance, n, B = choisir_instance("_ag")
    coords, p, D = charger(n)
    N = len(coords) - 1
    st.subheader("Algorithme")
    graine = st.number_input("Graine aléatoire", 0, 10_000, 0,
                             help="Fixe le hasard : même graine = même résultat.")
    d = PARAMETRES_DEFAUT
    with st.expander("Population", expanded=True):
        taille = st.number_input("Taille de la population", 4, 2000, d["taille_population"])
        nb_gen = st.number_input("Nombre de générations", 1, 20_000, d["nb_generations"])
        init_glouton = st.checkbox("Ajouter les solutions gloutonnes au départ", d["init_glouton"])
    with st.expander("Opérateurs génétiques"):
        p_c = st.slider("Probabilité de croisement p_c", 0.0, 1.0, d["p_croisement"], 0.05)
        p_m = st.slider("Probabilité de mutation p_m", 0.0, 1.0, d["p_mutation"], 0.05)
        k = st.number_input("Taille du tournoi k", 1, 100, d["taille_tournoi"])
        e = st.number_input("Nombre d'élites", 0, 100, d["nb_elites"],
                            help="Meilleurs individus recopiés tels quels à chaque génération.")
        mode = MODES[st.selectbox("Décodeur", list(MODES))]
params = {"taille_population": int(taille), "nb_generations": int(nb_gen), "p_croisement": p_c,
          "p_mutation": p_m, "taille_tournoi": int(k), "nb_elites": int(e),
          "mode_decodeur": mode, "init_glouton": init_glouton}
if e >= taille:
    st.warning("Le nombre d'élites doit être inférieur à la taille de la population.",
               icon=":material/warning:")
    st.stop()


@st.cache_data(show_spinner=False)
def lancer(n, B, graine, params):
    coords, p, D = charger(n)
    return algorithme_genetique(D, p, B, **dict(params), graine=graine)


def court(genes, nb=15):
    return str(genes[:nb])[:-1] + (", ...]" if len(genes) > nb else "]")


Dl, pl = D.tolist(), [float(x) for x in p]
pop0 = population_initiale(int(taille), Dl, pl, B, random.Random(graine), mode)

# ---------------------------------------------------------------- résultat (Q22 à Q24)
with st.spinner("Évolution de la population..."):
    r = lancer(n, B, graine, tuple(sorted(params.items())))
s = r["solution"]
L = distance_tournee(s, D)
indicateurs(s, p, D, B, r["temps"])
st.caption(f"{r['generations']} générations · {r['evaluations']:,} individus évalués · "
           "grâce à l'élitisme, la meilleure fitness ne baisse jamais.".replace(",", " "))
h = pd.DataFrame(r["historique"])
c1, c2 = st.columns([1, 1.15], gap="medium")
with c1:
    afficher(figure_tournees(coords, p, D, [s] if s else [],
                             f"Meilleure tournée · gain {fonction_objectif(s, p):.0f}, D = {L:.0f}",
                             couleur=SERIES[2], hauteur=520), key="carte")
with c2:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        row_heights=[0.65, 0.35],
                        subplot_titles=("Fitness (somme des priorités)",
                                        "Diversité (part de tournées différentes, %)"))
    for col, nom, coul, trait in (("meilleur", "Meilleure", SERIES[2], "solid"),
                                  ("moyenne", "Moyenne", SERIES[0], "solid"),
                                  ("pire", "Pire", GRIS, "dot")):
        fig.add_trace(go.Scatter(x=h["generation"], y=h[col], name=nom,
                                 line=dict(color=coul, width=2.2, dash=trait)), 1, 1)
    fig.add_trace(go.Scatter(x=h["generation"], y=100 * h["diversite"], name="Diversité",
                             line=dict(color=SERIES[1], width=2), showlegend=False), 2, 1)
    fig.update_xaxes(title_text="Génération", row=2, col=1)
    afficher(style(fig, "", 520, hovermode="x unified", margin=dict(t=80),
                   legend=dict(y=1.1)))
bloc_solution(s)

st.write("")
onglets = st.tabs([":material/groups: Population", ":material/emoji_events: Sélection",
                   ":material/call_merge: Croisement", ":material/shuffle: Mutation",
                   ":material/tune: Comparer des réglages"])

with onglets[0]:
    st.caption("Q16 – Q17 · Un individu est une **permutation de tous les clients**. Le décodeur "
               "la parcourt et ajoute chaque client si le drone peut encore le visiter et rentrer : "
               "la tournée est toujours réalisable. Fitness = somme des priorités de la tournée.")
    st.code('individu = {"genes": [...], "tournee": [...], "fitness": P, "distance": D}',
            language="python")
    st.dataframe(pd.DataFrame([{"Individu": i + 1, "Permutation": court(ind["genes"]),
                                "Tournée décodée": texte_tournee(ind["tournee"]),
                                "Fitness": ind["fitness"], "Distance": round(ind["distance"], 1)}
                               for i, ind in enumerate(pop0)]),
                 hide_index=True, width="stretch", height=280)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        fig = go.Figure(go.Histogram(x=[ind["fitness"] for ind in pop0], marker_color=SERIES[0]))
        afficher(style(fig, f"Fitness de la population initiale ({len(pop0)} individus)", 340,
                       xaxis_title="Fitness", yaxis_title="Individus"))
    with c2:
        st.markdown("**Décodage pas à pas du 1er individu**")
        genes = pop0[0]["genes"]
        Lc, dernier, etapes = 0.0, 0, []
        for c in genes:
            ajout = D[dernier, c] + D[c, 0] - D[dernier, 0]
            ok = Lc + ajout <= B + 1e-9
            etapes.append({"Client": c, "Priorité": p[c], "Distance si ajouté": round(Lc + ajout, 1),
                           "Ajouté": "oui" if ok else ("non : sauté" if mode == "sauter" else "non : arrêt")})
            if ok:
                Lc, dernier = Lc + ajout, c
            elif mode == "arreter":
                break
        st.dataframe(pd.DataFrame(etapes), hide_index=True, width="stretch", height=300)

with onglets[1]:
    st.caption(f"Q18 · Sélection par tournoi : on tire **k = {int(k)}** individus au hasard et on "
               "garde le meilleur. Plus k est grand, plus les meilleurs sont favorisés.")
    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1:
        tirage = st.number_input("Tirage", 0, 10_000, 0, key="t18")
        alea = random.Random(tirage)
        candidats = alea.sample(range(len(pop0)), min(int(k), len(pop0)))
        gagnant = min(candidats, key=lambda i: cle_tri(pop0[i]))
        st.dataframe(pd.DataFrame([{"Individu": i + 1, "Fitness": pop0[i]["fitness"],
                                    "Distance": round(pop0[i]["distance"], 1),
                                    "Gagnant": "✔" if i == gagnant else ""} for i in candidats]),
                     hide_index=True, width="stretch")
    alea = random.Random(0)
    rang = {id(ind): rg for rg, ind in enumerate(sorted(pop0, key=cle_tri))}
    compte = [0] * len(pop0)
    for _ in range(5000):
        compte[rang[id(tournoi(pop0, int(k), alea))]] += 1
    fig = go.Figure(go.Bar(x=list(range(1, len(pop0) + 1)), y=[c / 50 for c in compte],
                           marker_color=SERIES[0]))
    with c2:
        afficher(style(fig, f"Fréquence de sélection selon le rang (5000 tournois, k = {int(k)})",
                       340, xaxis_title="Rang dans la population (1 = meilleur)",
                       yaxis_title="% des sélections"))

with onglets[2]:
    st.caption("Q19 · Croisement OX : on copie un segment du parent 1 au même endroit, puis on "
               "remplit les cases vides de gauche à droite avec les autres clients **dans l'ordre "
               "du parent 2**. L'enfant est toujours une permutation valide.")
    P1, P2 = [1, 2, 3, 4, 5, 6, 7, 8], [4, 5, 2, 1, 8, 7, 6, 3]
    c1, c2 = st.columns([1, 2], gap="medium")
    with c1:
        i = st.number_input("Début du segment (position)", 1, 8, 2) - 1
        j = st.number_input("Fin du segment (position)", 1, 8, 4) - 1
    with c2:
        if i > j:
            st.warning("Le début doit être avant la fin.")
        else:
            e1, e2 = croisement_ox(P1, P2, None, (i, j))
            st.code(f"Parent 1 : {P1}\nParent 2 : {P2}\n"
                    f"Segment de P1 (positions {i + 1} à {j + 1}) : {P1[i:j + 1]}\n"
                    f"Enfant 1 : {e1}\n"
                    f"Segment de P2 (positions {i + 1} à {j + 1}) : {P2[i:j + 1]}\n"
                    f"Enfant 2 : {e2}", language=None)
    st.markdown("**Sur deux individus de la population** (premiers clients seulement)")
    a, b = pop0[0], pop0[1 % len(pop0)]
    c1g, c2g = croisement_ox(a["genes"], b["genes"], random.Random(graine))
    lignes = [("Parent 1", a["genes"]), ("Parent 2", b["genes"]), ("Enfant 1", c1g), ("Enfant 2", c2g)]
    st.dataframe(pd.DataFrame([{"": nom, "Permutation": court(g),
                                "Fitness après décodage": float(sum(p[c] for c in decoder(g, Dl, B, mode)[0]))}
                               for nom, g in lignes]), hide_index=True, width="stretch")

with onglets[3]:
    st.caption(f"Q20 – Q21 · On tire **u** au hasard entre 0 et 1. Si **u < p_m = {p_m}**, on "
               "échange deux positions tirées au hasard ; sinon l'individu ne change pas.")
    c1, c2 = st.columns([1, 2], gap="medium")
    tirage = c1.number_input("Tirage", 0, 10_000, 0, key="t20")
    alea = random.Random(tirage)
    u = alea.random()
    alea = random.Random(tirage)
    avant = pop0[0]["genes"]
    apres = mutation_echange(avant, p_m, alea)
    positions = [x + 1 for x in range(len(avant)) if avant[x] != apres[x]]
    c2.code(f"u = {u:.3f}  ->  {'u < p_m : mutation' if u < p_m else 'u >= p_m : pas de mutation'}\n"
            f"avant : {court(avant, 20)}\naprès : {court(apres, 20)}"
            + (f"\npositions échangées : {positions}" if positions else ""), language=None)
    t_av, t_ap = decoder(avant, Dl, B, mode)[0], decoder(apres, Dl, B, mode)[0]
    if positions and t_av == t_ap:
        st.info("Mutation **neutre** : les deux positions échangées sont hors de la partie "
                "utilisée par le décodeur, la tournée ne change pas.", icon=":material/info:")
    elif positions:
        st.success(f"Tournée modifiée : fitness {sum(p[c] for c in t_av):.0f} → "
                   f"{sum(p[c] for c in t_ap):.0f}", icon=":material/check_circle:")
    alea = random.Random(1)
    mutants = utiles = 0
    for ind in pop0 * 20:
        g = mutation_echange(ind["genes"], p_m, alea)
        if g is not ind["genes"]:
            mutants += 1
            utiles += decoder(g, Dl, B, mode)[0] != ind["tournee"]
    m1, m2 = st.columns(2)
    m1.metric("Individus mutés", f"{100 * mutants / (len(pop0) * 20):.0f} %", "≈ p_m",
              delta_color="off", delta_arrow="off", border=True)
    m2.metric("Mutations qui changent la tournée", f"{100 * utiles / max(mutants, 1):.0f} %",
              f"sur {len(pop0) * 20} essais", delta_color="off", delta_arrow="off", border=True)

with onglets[4]:
    st.caption("Q25 · Donne plusieurs valeurs à un ou deux paramètres : chaque réglage est lancé "
               "avec les mêmes graines, puis classé selon le gain moyen, la stabilité et le temps.")
    section_reglages(
        "genetique", "reg_ag", D, p, B, params,
        {"Taille de la population": ("taille_population", "int",
                                     sorted({20, 50, 100, 200, params["taille_population"]})),
         "Nombre de générations": ("nb_generations", "int",
                                   sorted({100, 200, 500, params["nb_generations"]})),
         "Probabilité de mutation p_m": ("p_mutation", "float", sorted({0.05, 0.1, 0.2, 0.5, p_m})),
         "Probabilité de croisement p_c": ("p_croisement", "float", sorted({0.3, 0.6, 0.9, 1.0, p_c})),
         "Taille du tournoi k": ("taille_tournoi", "int", sorted({2, 3, 5, 10, params["taille_tournoi"]})),
         "Nombre d'élites": ("nb_elites", "int", sorted({0, 1, 2, 5, params["nb_elites"]})),
         "Décodeur": ("mode_decodeur", "choix", ["sauter", "arreter"]),
         "Gloutons dans la population initiale": ("init_glouton", "choix", [False, True])},
        signature=(n, B, tuple(sorted(params.items()))),
        valider=lambda q: ("Écarté : le nombre d'élites doit être inférieur à la taille de la "
                           "population." if q["nb_elites"] >= q["taille_population"] else None),
        nb_defaut=10 if n is None else 5)
