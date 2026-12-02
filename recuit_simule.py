"""Partie 7 - Recuit simulé. Q12 à Q15.

Mêmes choix que la recherche locale :
  représentation (Q5) : liste des clients visités, sans le dépôt ;
  objectif (Q6)       : f = P - lambda * max(0, D - B), à maximiser ;
  voisinage (Q7)      : insertion, suppression, remplacement, inversion.
"""
import math
import random
import time

import numpy as np

from outils import (charger_instance, calculer_distances, distance_tournee,
                    fonction_objectif, valeur_penalisee, lambda_par_defaut, texte_tournee)
from recherche_locale import (OPERATEURS, SOLUTIONS_INITIALES, appliquer, delta,
                              reparer, comparer)

TOL = 1e-9


# =============================================================== voisin aléatoire
def voisin_aleatoire(solution, visites, N, alea, operateurs=OPERATEURS):
    """Tire UN mouvement au hasard (au lieu de générer tout le voisinage).
    1) on choisit un opérateur au hasard parmi ceux applicables ;
    2) on tire ses paramètres au hasard.
    `visites` = set(solution), tenu à jour par l'appelant pour trouver vite
    un client non visité (tirage avec rejet)."""
    k = len(solution)
    possibles = [op for op in operateurs if
                 (op == "insertion" and k < N) or
                 (op == "suppression" and k >= 1) or
                 (op == "remplacement" and 1 <= k < N) or
                 (op == "inversion" and k >= 2)]
    if not possibles:
        return None
    op = alea.choice(possibles)

    def client_hors():
        while True:
            c = alea.randint(1, N)
            if c not in visites:
                return c

    if op == "insertion":
        return ("insertion", alea.randint(0, k), client_hors())
    if op == "suppression":
        return ("suppression", alea.randrange(k), None)
    if op == "remplacement":
        return ("remplacement", alea.randrange(k), client_hors())
    i, j = sorted(alea.sample(range(k), 2))
    return ("inversion", i, j)


# =============================================================== réglage automatique
def parametres_par_defaut(p, N, taux_initial=0.8, taux_final=0.001):
    """Valeurs par défaut des paramètres, calculées à partir des priorités.
    Une dégradation « typique » = perdre un client moyen (Δ = -p_moyen) :
      T_init : cette perte est acceptée avec une probabilité de 80 %
      T_fin  : perdre le client le moins prioritaire n'est plus accepté qu'à 0,1 %
      MaxIter: proportionnel à la taille de l'instance."""
    pc = np.asarray(p[1:], dtype=float)
    T_init = -pc.mean() / math.log(taux_initial)
    T_fin = -pc[pc > 0].min() / math.log(taux_final)
    return {"T_init": float(T_init), "T_fin": float(T_fin), "alpha": 0.95,
            "max_iter": 10 * N + 100}


# =============================================================== Q13 : recuit simulé
def recuit_simule(D, p, B, solution_init, T_init=None, T_fin=None, alpha=0.95,
                  max_iter=None, lam=None, operateurs=OPERATEURS, graine=0,
                  temps_max=None):
    """Recuit simulé (pseudo-code du sujet) sur la fonction pénalisée.
    Retourne : meilleure solution réalisable, historique par palier de
    température, nombre d'itérations, temps, etc."""
    N = D.shape[0] - 1
    defaut = parametres_par_defaut(p, N)
    T_init = defaut["T_init"] if T_init is None else T_init
    T_fin = defaut["T_fin"] if T_fin is None else T_fin
    max_iter = defaut["max_iter"] if max_iter is None else max_iter
    lam = lambda_par_defaut(p) if lam is None else lam
    alea = random.Random(graine)
    Dl, pl = D.tolist(), list(p)

    sol = list(solution_init)
    visites = set(sol)
    L, P = distance_tournee(sol, D), fonction_objectif(sol, p)
    f = valeur_penalisee(P, L, B, lam)
    meilleure = (list(sol), P, L) if L <= B + TOL else None

    historique = []
    iterations = 0
    T = T_init
    t0 = time.perf_counter()

    while T > T_fin:
        acceptes = degradations = degradations_acceptees = 0
        for _ in range(max_iter):
            mv = voisin_aleatoire(sol, visites, N, alea, operateurs)
            if mv is None:
                break
            iterations += 1
            dL, dP = delta(mv, [0] + sol + [0], Dl, pl)
            f_y = valeur_penalisee(P + dP, L + dL, B, lam)
            d = f_y - f                                   # Delta = f(Y) - f(S)
            if d <= 0:
                degradations += 1
            if d > 0 or alea.random() < math.exp(d / T):  # règle de Metropolis
                op, a, b = mv
                if op == "suppression":
                    visites.discard(sol[a])
                elif op == "insertion":
                    visites.add(b)
                elif op == "remplacement":
                    visites.discard(sol[a])
                    visites.add(b)
                sol = appliquer(sol, mv)
                L, P, f = L + dL, P + dP, f_y
                acceptes += 1
                if d <= 0:
                    degradations_acceptees += 1
                if L <= B + TOL and (meilleure is None or P > meilleure[1]
                                      or (P == meilleure[1] and L < meilleure[2])):
                    meilleure = (list(sol), P, L)
        # fin du palier : recalcul exact (les petites erreurs d'arrondi s'effacent)
        L, P = distance_tournee(sol, D), fonction_objectif(sol, p)
        f = valeur_penalisee(P, L, B, lam)
        historique.append({
            "palier": len(historique) + 1, "temperature": T, "iterations": iterations,
            "valeur": float(f), "gain": P, "distance": L, "realisable": L <= B + TOL,
            "meilleur_gain": meilleure[1] if meilleure else None,
            "taux_acceptation": acceptes / max_iter,
            "taux_degradations_acceptees": (degradations_acceptees / degradations
                                            if degradations else 0.0)})
        T *= alpha                                        # refroidissement
        if temps_max and time.perf_counter() - t0 > temps_max:
            break

    finale, repare = (meilleure[0], False) if meilleure else (reparer(sol, D, p, B), True)
    return {"solution": finale, "courante": sol, "historique": historique,
            "iterations": iterations, "paliers": len(historique),
            "temps": time.perf_counter() - t0, "repare": repare,
            "parametres": {"T_init": T_init, "T_fin": T_fin, "alpha": alpha,
                           "max_iter": max_iter, "lambda": lam}}


# =============================================================== Q14 : paramètres
def balayage_parametres(D, p, B, facteurs_T=(0.1, 1, 10), alphas=(0.8, 0.9, 0.95, 0.99),
                        graines=range(10), init="Imposée - ordre aléatoire (dépasse B)",
                        lam=None, operateurs=OPERATEURS):
    """Lance le recuit pour chaque (T_init = facteur x T_init par défaut, alpha)
    et chaque graine. Les autres paramètres restent ceux par défaut."""
    N = D.shape[0] - 1
    T0 = parametres_par_defaut(p, N)["T_init"]
    lignes = []
    for fac in facteurs_T:
        for alpha in alphas:
            for g in graines:
                s0 = SOLUTIONS_INITIALES[init](D, p, B, g)
                r = recuit_simule(D, p, B, s0, T_init=fac * T0, alpha=alpha, lam=lam,
                                  operateurs=operateurs, graine=g)
                s = r["solution"]
                lignes.append({"Facteur T_init": fac, "T_init": fac * T0, "alpha": alpha,
                               "Graine": g, "Gain": fonction_objectif(s, p),
                               "Distance": distance_tournee(s, D), "Clients": len(s),
                               "Paliers": r["paliers"], "Itérations": r["iterations"],
                               "Temps (s)": r["temps"]})
    return lignes


# =============================================================== Q15 : comparaison
def comparer_avec_recuit(D, p, B, graines=range(10),
                         init="Imposée - ordre aléatoire (dépasse B)", lam=None,
                         operateurs=OPERATEURS, params=None):
    """Gloutons + descentes (recherche_locale.comparer) + recuit simulé,
    avec les mêmes solutions initiales (mêmes graines)."""
    params = params or {}
    lignes = comparer(D, p, B, graines, init, lam, operateurs)
    for g in graines:
        s0 = SOLUTIONS_INITIALES[init](D, p, B, g)
        r = recuit_simule(D, p, B, s0, lam=lam, operateurs=operateurs, graine=g, **params)
        s = r["solution"]
        L = distance_tournee(s, D)
        assert L <= B + 1e-6 and len(set(s)) == len(s)
        lignes.append({"Méthode": "Recuit simulé", "Graine": g,
                       "Gain": fonction_objectif(s, p), "Distance": L, "Clients": len(s),
                       "Autonomie restante": B - L, "Temps (s)": r["temps"],
                       "Tournée": texte_tournee(s)})
    return lignes


if __name__ == "__main__":
    import pandas as pd
    for n, B in [(None, 180), (100, 2400)]:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        df = pd.DataFrame(comparer_avec_recuit(D, p, B))
        print(f"\n=== {'énoncé (10 clients)' if n is None else f'{n} clients'}, B = {B} ===")
        print(df.groupby("Méthode", sort=False)[["Gain", "Distance", "Clients", "Temps (s)"]]
              .agg(["mean", "max", "std"]).round(2).to_string())
