"""Comparer plusieurs réglages des paramètres d'une métaheuristique (Q14, Q25).

On fait varier un ou deux paramètres (les autres restent fixes), on lance chaque
réglage avec plusieurs graines (mêmes graines pour tous les réglages), puis on
classe les réglages selon le gain moyen, la stabilité et le temps de calcul.
"""
import itertools
import math

import pandas as pd

from outils import distance_tournee, fonction_objectif, texte_tournee
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES
from recuit_simule import recuit_simule
from genetique import algorithme_genetique
from genetique_hybride import algorithme_genetique_hybride


def executer_reglage(methode, D, p, B, params, graine, temps_max=None):
    """Une exécution du recuit ("recuit") ou de l'AG ("genetique") avec `params`.
    Retourne (solution, temps, courbe du meilleur gain réalisable)."""
    params = dict(params)
    if methode == "recuit":
        init = params.pop("init")
        ops = params.pop("operateurs", OPERATEURS)
        lam = params.pop("lam", None)
        s0 = SOLUTIONS_INITIALES[init](D, p, B, graine)
        r = recuit_simule(D, p, B, s0, lam=lam, operateurs=ops, graine=graine,
                          temps_max=temps_max, **params)
        courbe = [h["meilleur_gain"] for h in r["historique"]]
    elif methode == "genetique":
        r = algorithme_genetique(D, p, B, graine=graine, temps_max=temps_max, **params)
        courbe = [h["meilleur"] for h in r["historique"]]
    elif methode == "hybride":
        r = algorithme_genetique_hybride(D, p, B, graine=graine, temps_max=temps_max, **params)
        courbe = [h["meilleur"] for h in r["historique"]]
    else:
        raise ValueError(methode)
    return r["solution"], r["temps"], courbe


def grille(base, variations):
    """Toutes les combinaisons des valeurs testées.
    variations = {cle: [valeurs]} -> liste de (valeurs testées, paramètres complets)."""
    cles = list(variations)
    return [(dict(zip(cles, combo)), {**base, **dict(zip(cles, combo))})
            for combo in itertools.product(*(variations[c] for c in cles))]


def texte_valeur(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def comparer_reglages(methode, D, p, B, base, variations, graines, temps_max=None,
                      libelles=None, progression=None):
    """Lance chaque réglage avec chaque graine.
    Retourne (DataFrame : une ligne par exécution,
              meilleure exécution de chaque réglage : solution + courbe)."""
    libelles = libelles or {}
    reglages = grille(base, variations)
    total, fait = len(reglages) * len(graines), 0
    lignes, meilleures = [], {}
    for valeurs, params in reglages:
        nom = ", ".join(f"{libelles.get(c, c)} = {texte_valeur(v)}" for c, v in valeurs.items())
        actuel = all(base.get(c) == v for c, v in valeurs.items())
        for g in graines:
            s, temps, courbe = executer_reglage(methode, D, p, B, params, g, temps_max)
            L = distance_tournee(s, D)
            ligne = {"Réglage": nom, **{libelles.get(c, c): texte_valeur(v) for c, v in valeurs.items()},
                     "Actuel": actuel, "Graine": g, "Gain": fonction_objectif(s, p),
                     "Distance": L, "Clients": len(s), "Temps (s)": temps,
                     "Tournée": texte_tournee(s)}
            lignes.append(ligne)
            if nom not in meilleures or ligne["Gain"] > meilleures[nom]["Gain"]:
                meilleures[nom] = {**ligne, "solution": s, "courbe": courbe}
            fait += 1
            if progression:
                progression(fait / total, nom)
    return pd.DataFrame(lignes), meilleures


def classement(df):
    """Indicateurs par réglage, classés par gain moyen décroissant."""
    t = (df.groupby("Réglage", sort=False)
         .agg(**{"Actuel": ("Actuel", "first"), "Exécutions": ("Gain", "size"),
                 "Gain moyen": ("Gain", "mean"), "Écart-type": ("Gain", "std"),
                 "Gain max": ("Gain", "max"), "Gain min": ("Gain", "min"),
                 "Clients moyens": ("Clients", "mean"), "Temps moyen (s)": ("Temps (s)", "mean")})
         .reset_index())
    t["Écart-type"] = t["Écart-type"].fillna(0.0)
    t["% du meilleur"] = 100 * t["Gain moyen"] / t["Gain moyen"].max()
    t = t.sort_values(["Gain moyen", "Temps moyen (s)"], ascending=[False, True],
                      kind="stable").reset_index(drop=True)
    t.insert(0, "Rang", range(1, len(t) + 1))
    return t


def ecart_net(a, b):
    """Écart entre deux réglages (lignes de `classement`) en nombre d'erreurs-types.
    Au-delà de 2 environ, la différence n'est probablement pas due au hasard."""
    se = math.sqrt(a["Écart-type"] ** 2 / a["Exécutions"] + b["Écart-type"] ** 2 / b["Exécutions"])
    diff = a["Gain moyen"] - b["Gain moyen"]
    return math.inf if se == 0 and diff > 0 else (0.0 if se == 0 else diff / se)
