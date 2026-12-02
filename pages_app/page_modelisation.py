"""Page Q4 à Q6 : espace de recherche, représentation, fonction objectif pénalisée."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from outils import (taille_espace_recherche, enumerer_realisables, tour_complet,
                    est_valide, clients_non_visites, distance_tournee,
                    fonction_objectif, depassement, valeur_penalisee,
                    lambda_par_defaut, epsilon_par_defaut)
from glouton import glouton_strategie1, glouton_strategie2
from recherche_locale import solution_initiale_imposee
from visualisation import SERIES, GRIS, charger, choisir_instance, figure_tournees

st.header("Modélisation pour les métaheuristiques (Q4 à Q6)")


def grand(x):
    """Affiche un (très) grand entier : exact s'il est lisible, sinon a × 10^b."""
    s = str(x)
    if len(s) <= 15:
        return f"{x:,}".replace(",", " ")
    return f"{s[0]},{s[1:3]} × 10^{len(s) - 1}"


@st.cache_data
def realisables(B):
    coords, p, D = charger(None)
    return enumerer_realisables(D, p, B)


onglet4, onglet5, onglet6 = st.tabs(["Q4 · Espace de recherche", "Q5 · Représentation",
                                     "Q6 · Fonction objectif"])

# =============================================================== Q4
with onglet4:
    st.markdown(r"Une solution est un **sous-ensemble ordonné** de $k$ clients parmi $N$, "
                r"avec $k$ libre de $0$ à $N$ : "
                r"$|E| = \sum_{k=0}^{N} \frac{N!}{(N-k)!} = \lfloor e \cdot N! \rfloor$")
    c1, c2 = st.columns([1, 2])
    with c1:
        N = st.number_input("Nombre de clients N", 1, 1000, 10)
        E = taille_espace_recherche(N)
        st.metric("|E| (exact)", grand(E))
        st.metric("N! (tournées visitant TOUS les clients)", grand(math.factorial(N)))
        st.caption(f"|E| / N! = {E / math.factorial(N):.6f} ≈ e = {math.e:.6f}")
    with c2:
        if N <= 15:
            lignes, cumul, terme = [], 0, 1
            for k in range(N + 1):
                terme = 1 if k == 0 else terme * (N - k + 1)
                cumul += terme
                lignes.append({"k clients visités": k, "N!/(N-k)!": grand(terme),
                               "Cumul": grand(cumul)})
            st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch", height=300)
        else:
            st.info("Le détail par k est affiché jusqu'à N = 15.")

    tailles = list(range(1, 101))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tailles, y=[len(str(taille_espace_recherche(n))) - 1 for n in tailles],
                             name="log10 |E|", line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=tailles, y=[len(str(math.factorial(n))) - 1 for n in tailles],
                             name="log10 N!", line=dict(color=SERIES[1], width=2, dash="dot")))
    fig.update_layout(title="Croissance factorielle (ordre de grandeur, en puissance de 10)",
                      height=320, xaxis_title="N", yaxis_title="nombre de chiffres - 1",
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Espace de recherche E et ensemble réalisable R (instance de l'énoncé)")
    st.caption("R = { S ∈ E : D(S) ≤ B }. Comptage exact par énumération avec élagage "
               "(possible seulement pour une dizaine de clients).")
    B4 = st.slider("Autonomie B", 50, 400, 180, 10, key="B4")
    par_k, opt = realisables(float(B4))
    N10 = len(par_k) - 1
    E_k = [math.perm(N10, k) for k in range(N10 + 1)]
    c1, c2, c3 = st.columns(3)
    c1.metric("|E|", grand(sum(E_k)))
    c2.metric("|R| (réalisables)", grand(sum(par_k)))
    c3.metric("Part réalisable", f"{100 * sum(par_k) / sum(E_k):.4f} %")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=E_k, name="E (toutes)", marker_color=GRIS))
    fig.add_trace(go.Bar(x=list(range(N10 + 1)), y=[max(v, 0) for v in par_k],
                         name="R (réalisables)", marker_color=SERIES[0]))
    fig.update_layout(barmode="overlay", height=320, yaxis_type="log",
                      xaxis_title="k clients visités", yaxis_title="nombre (échelle log)",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.success(f"Optimum exact pour B = {B4} : tournée {tour_complet(opt['solution'])}, "
               f"gain {opt['gain']:.0f}, distance {opt['distance']:.2f}")

# =============================================================== Q5 et Q6 : instance
with st.sidebar:
    st.header("Instance (Q5, Q6)")
    nom_instance, n, B = choisir_instance("_mod")
coords, p, D = charger(n)
N_inst = len(coords) - 1

# =============================================================== Q5
with onglet5:
    st.markdown("**Représentation : liste Python des clients visités, dans l'ordre, "
                "sans le dépôt.** Le dépôt est ajouté seulement au calcul : "
                "`tour = [0] + solution + [0]`.")
    defaut = "3, 5, 2, 8" if n is None else ", ".join(map(str, glouton_strategie1(D, p, B)[:8]))
    texte = st.text_input("Solution (identifiants séparés par des virgules)", defaut,
                          key=f"sol5_{nom_instance}")
    try:
        solution = [int(x) for x in texte.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.error("Uniquement des entiers séparés par des virgules.")
        st.stop()
    if not est_valide(solution, N_inst):
        st.error(f"Solution invalide : identifiants entre 1 et {N_inst}, sans dépôt (0) "
                 "et sans doublon.")
    else:
        L = distance_tournee(solution, D)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Gain P", f"{fonction_objectif(solution, p):.0f}")
        c2.metric("Distance D", f"{L:.1f}")
        c3.metric("Autonomie restante", f"{B - L:.1f}")
        c4.metric("Réalisable", "oui" if L <= B else "non")
        st.code(f"solution    = {solution}\n"
                f"tour        = {tour_complet(solution)}\n"
                f"non visités = {clients_non_visites(solution, N_inst)[:30]}"
                f"{' ...' if N_inst - len(solution) > 30 else ''}", language="python")
        st.plotly_chart(figure_tournees(coords, p, D, [solution] if solution else [],
                                        "Tournée représentée"), width="stretch")

# =============================================================== Q6
with onglet6:
    st.markdown(r"$f(S) = P(S) - \lambda \cdot \max(0,\ D(S) - B) - \varepsilon \cdot D(S)$"
                r" à **maximiser**. $\varepsilon$ très petit sert seulement à préférer, "
                r"à gain égal, la tournée la plus courte.")
    lam_def = lambda_par_defaut(p)
    eps = epsilon_par_defaut(D, p)
    lam = st.slider("λ (pénalité par unité de distance en trop)", 0.0, 5 * lam_def, lam_def,
                    lam_def / 20, key=f"lam6_{nom_instance}")
    st.caption(f"λ par défaut = priorité maximale = {lam_def:.0f} ; ε = {eps:.2e}")

    exemples = {
        "Initiale imposée (graine 0)": solution_initiale_imposee(D, B, 0),
        "Initiale imposée (graine 1)": solution_initiale_imposee(D, B, 1),
        "Glouton S1": glouton_strategie1(D, p, B),
        "Glouton S2": glouton_strategie2(D, p, B),
    }
    lignes = []
    for nom, s in exemples.items():
        P, L = fonction_objectif(s, p), distance_tournee(s, D)
        lignes.append({"Solution": nom, "Clients": len(s), "Gain P": P, "Distance D": round(L, 1),
                       "Excès max(0, D-B)": round(depassement(L, B), 1),
                       "Réalisable": L <= B, "f(S)": round(float(valeur_penalisee(P, L, B, lam, eps)), 2)})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")

    # forme de f pour un gain fixé : plate jusqu'à B puis chute de pente -lambda
    P_ref = lignes[2]["Gain P"]
    xs = np.linspace(0, 1.5 * B, 300)
    fig = go.Figure()
    for k, facteur in enumerate([0.25, 1, 4]):
        fig.add_trace(go.Scatter(x=xs, y=valeur_penalisee(P_ref, xs, B, facteur * lam, eps),
                                 name=f"λ × {facteur}", line=dict(color=SERIES[k], width=2)))
    fig.add_vline(x=B, line_dash="dash", line_color=GRIS, annotation_text="B")
    fig.update_layout(title=f"f en fonction de la distance, pour un gain fixé P = {P_ref:.0f}",
                      height=340, xaxis_title="Distance D(S)", yaxis_title="f(S)",
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
