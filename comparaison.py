"""Partie 9 - Comparaison des méthodes dans des conditions identiques (Q26, Q27).

Toutes les méthodes reçoivent la même instance, le même B, le même lambda, les
mêmes opérateurs et, pour les méthodes aléatoires, les mêmes graines (donc les
mêmes solutions initiales). Usage :  python comparaison.py [n ...]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from outils import (charger_instance, calculer_distances, distance_tournee,
                    fonction_objectif, texte_tournee, lambda_par_defaut)
from glouton import glouton_strategie1, glouton_strategie2
from recherche_locale import OPERATEURS, SOLUTIONS_INITIALES, descente
from recuit_simule import recuit_simule
from genetique import algorithme_genetique
from genetique_hybride import algorithme_genetique_hybride

INIT_DEFAUT = "Imposée - ordre aléatoire (dépasse B)"
METHODES = ["Glouton S1", "Glouton S2", "Descente - 1re amélioration",
            "Descente - meilleure amélioration", "Recuit simulé", "Algorithme génétique",
            "Génétique partiel", "Génétique hybride"]
DETERMINISTES = {"Glouton S1", "Glouton S2"}     # aucun hasard : une seule exécution


def verifier(solution, D, B):
    """Dépôt implicite au début et à la fin, aucun client répété, D <= B."""
    N = D.shape[0] - 1
    assert len(solution) == len(set(solution)), "client répété"
    assert all(1 <= i <= N for i in solution), "client invalide"
    assert distance_tournee(solution, D) <= B + 1e-6, "B dépassé"


def courbe_meilleur(historique, cle_gain="gain"):
    """Meilleur gain RÉALISABLE atteint au fil de l'exécution (None avant le 1er)."""
    meilleur, courbe = None, []
    for h in historique:
        if h.get("realisable") and (meilleur is None or h[cle_gain] > meilleur):
            meilleur = h[cle_gain]
        courbe.append(meilleur)
    return courbe


def executer(methode, D, p, B, graine=0, init=INIT_DEFAUT, lam=None,
             operateurs=OPERATEURS, params_recuit=None, temps_max=None, params_genetique=None,
             params_hybride=None):
    """Lance UNE méthode et renvoie solution, temps et courbe de convergence."""
    lam = lambda_par_defaut(p) if lam is None else lam
    t0 = time.perf_counter()
    courbe = None
    if methode == "Glouton S1":
        sol = glouton_strategie1(D, p, B)
    elif methode == "Glouton S2":
        sol = glouton_strategie2(D, p, B)
    elif methode == "Algorithme génétique":
        # pas de solution initiale imposée : la population est faite de permutations aléatoires
        r = algorithme_genetique(D, p, B, graine=graine, temps_max=temps_max,
                                 **(params_genetique or {}))
        sol = r["solution"]
        courbe = [h["meilleur"] for h in r["historique"]]
    elif methode in ("Génétique partiel", "Génétique hybride"):
        # Q28-Q29 : permutation partielle, population gloutonne, croisement « communs »,
        # mutation par les 4 opérateurs ; l'hybride ajoute la recherche locale
        params = dict(params_hybride or {})
        if methode == "Génétique partiel":
            params["p_recherche_locale"] = 0.0
            params["recuit_final"] = False
        elif params.get("p_recherche_locale", 0.2) <= 0:
            params["p_recherche_locale"] = 0.2
        r = algorithme_genetique_hybride(D, p, B, graine=graine, temps_max=temps_max, **params)
        sol = r["solution"]
        courbe = [h["meilleur"] for h in r["historique"]]
    else:
        s0 = SOLUTIONS_INITIALES[init](D, p, B, graine)
        if methode.startswith("Descente"):
            strat = "premiere" if "1re" in methode else "meilleure"
            r = descente(D, p, B, s0, strat, lam=lam, operateurs=operateurs,
                         graine=graine, temps_max=temps_max)
            courbe = courbe_meilleur(r["historique"])
        elif methode == "Recuit simulé":
            r = recuit_simule(D, p, B, s0, lam=lam, operateurs=operateurs, graine=graine,
                              temps_max=temps_max, **(params_recuit or {}))
            courbe = [h["meilleur_gain"] for h in r["historique"]]
        else:
            raise ValueError(methode)
        sol = r["solution"]
    temps = time.perf_counter() - t0
    verifier(sol, D, B)
    return {"solution": sol, "temps": temps, "courbe": courbe}


def comparer_methodes(D, p, B, methodes=METHODES, graines=range(10), init=INIT_DEFAUT,
                      lam=None, operateurs=OPERATEURS, params_recuit=None, temps_max=None,
                      params_genetique=None, params_hybride=None):
    """Exécute chaque méthode (une fois par graine si elle est aléatoire).
    Retourne (DataFrame de toutes les exécutions, meilleure exécution par méthode)."""
    lignes, meilleures = [], {}
    for m in methodes:
        for g in ([None] if m in DETERMINISTES else graines):
            r = executer(m, D, p, B, 0 if g is None else g, init, lam, operateurs,
                         params_recuit, temps_max, params_genetique, params_hybride)
            s = r["solution"]
            L = distance_tournee(s, D)
            ligne = {"Méthode": m, "Graine": g, "Gain": fonction_objectif(s, p),
                     "Distance": L, "Clients": len(s), "Autonomie restante": B - L,
                     "Temps (s)": r["temps"], "Tournée": texte_tournee(s)}
            lignes.append(ligne)
            if m not in meilleures or ligne["Gain"] > meilleures[m]["Gain"]:
                meilleures[m] = {**ligne, "solution": s, "courbe": r["courbe"]}
    return pd.DataFrame(lignes), meilleures


def tableau_indicateurs(df):
    """Indicateurs de la Q26 : gain, distance, clients, autonomie restante,
    temps d'exécution et stabilité (écart-type, coefficient de variation)."""
    t = (df.groupby("Méthode", sort=False)
         .agg(**{"Exécutions": ("Gain", "size"), "Gain moyen": ("Gain", "mean"),
                 "Gain max": ("Gain", "max"), "Gain min": ("Gain", "min"),
                 "Écart-type": ("Gain", "std"), "Distance moyenne": ("Distance", "mean"),
                 "Clients moyens": ("Clients", "mean"),
                 "Autonomie restante moy.": ("Autonomie restante", "mean"),
                 "Temps moyen (s)": ("Temps (s)", "mean")})
         .reset_index())
    t["Écart-type"] = t["Écart-type"].fillna(0.0)
    t["Variation (%)"] = 100 * t["Écart-type"] / t["Gain moyen"]
    return t


# =============================================================== Q26 : toutes les instances
INSTANCES = [None, 100, 250, 500, 1000]          # None = instance de l'énoncé (10 clients)
FICHIER_Q26 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tableaux",
                           "q26_resultats.csv")


def nom_instance(n):
    return "Énoncé (10 clients)" if n is None else f"{n} clients"


def budget_defaut(n):
    """Autonomie : B = 180 pour l'énoncé, B = 2400 pour les fichiers (donnees/README.txt)."""
    return 180.0 if n is None else 2400.0


def comparer_instances(instances=INSTANCES, graines=range(10), **options):
    """Q26 : toutes les méthodes sur toutes les instances, mêmes graines.
    Retourne un DataFrame (une ligne par exécution) avec les colonnes Instance et B."""
    tables = []
    for n in instances:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        B = budget_defaut(n)
        df, _ = comparer_methodes(D, p, B, graines=graines, **options)
        df.insert(0, "Instance", nom_instance(n))
        df.insert(1, "Clients instance", len(coords) - 1)
        df.insert(2, "B", B)
        tables.append(df)
        print(f"{nom_instance(n)} : terminé", flush=True)
    return pd.concat(tables, ignore_index=True)


def tableau_q26(df):
    """Indicateurs par instance et par méthode, et gain en % du meilleur gain
    moyen de l'instance (pour comparer des instances d'échelles différentes)."""
    t = (df.groupby(["Clients instance", "Instance", "Méthode"], sort=False)
         .agg(**{"Exécutions": ("Gain", "size"), "Gain moyen": ("Gain", "mean"),
                 "Gain max": ("Gain", "max"), "Gain min": ("Gain", "min"),
                 "Écart-type": ("Gain", "std"), "Distance moyenne": ("Distance", "mean"),
                 "Clients moyens": ("Clients", "mean"),
                 "Autonomie restante moy.": ("Autonomie restante", "mean"),
                 "Temps moyen (s)": ("Temps (s)", "mean")})
         .reset_index())
    t["Écart-type"] = t["Écart-type"].fillna(0.0)
    t["Variation (%)"] = 100 * t["Écart-type"] / t["Gain moyen"]
    t["% du meilleur"] = 100 * t["Gain moyen"] / t.groupby("Instance")["Gain moyen"].transform("max")
    return t.sort_values(["Clients instance"], kind="stable").drop(columns="Clients instance")


if __name__ == "__main__":
    # python comparaison.py            -> Q26 sur toutes les instances, enregistré en CSV
    # python comparaison.py 100 500    -> seulement ces instances (affichage)
    if sys.argv[1:]:
        for n in [int(a) for a in sys.argv[1:]]:
            coords, p = charger_instance(n)
            D = calculer_distances(coords)
            df, _ = comparer_methodes(D, p, budget_defaut(n))
            print(f"\n=== {nom_instance(n)}, B = {budget_defaut(n):.0f} ===")
            print(tableau_indicateurs(df).round(2).to_string(index=False))
    else:
        df = comparer_instances()
        os.makedirs(os.path.dirname(FICHIER_Q26), exist_ok=True)
        df.to_csv(FICHIER_Q26, index=False)
        print(tableau_q26(df).round(2).to_string(index=False))
        print(f"\nRésultats enregistrés dans {FICHIER_Q26}")
