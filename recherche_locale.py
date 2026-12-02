"""Partie 6 - Recherche locale (descente) avec fonction objectif pénalisée. Q7 à Q11.

Représentation (Q5) : solution = liste des clients visités, sans le dépôt.
Objectif (Q6)       : f = P - lambda * max(0, D - B) - eps * D, à maximiser.
"""
import time

import numpy as np

from outils import (instance_exemple, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif, clients_non_visites,
                    valeur_penalisee, lambda_par_defaut, epsilon_par_defaut)
from glouton import glouton_strategie1, glouton_strategie2

OPERATEURS = ("insertion", "suppression", "remplacement", "inversion")
TOL = 1e-9


# =============================================================== Q7 : opérateurs
# Un mouvement est un triplet (operateur, a, b) :
#   ("insertion",    pos, client)  insère `client` avant solution[pos] (pos = k : à la fin)
#   ("suppression",  pos, None)    retire solution[pos]
#   ("remplacement", pos, client)  remplace solution[pos] par `client` (non visité)
#   ("inversion",    i,   j)       inverse le segment solution[i..j] (i < j)

def appliquer(solution, mouvement):
    """Renvoie le voisin obtenu (nouvelle liste, la solution n'est pas modifiée)."""
    op, a, b = mouvement
    if op == "insertion":
        return solution[:a] + [b] + solution[a:]
    if op == "suppression":
        return solution[:a] + solution[a + 1:]
    if op == "remplacement":
        return solution[:a] + [b] + solution[a + 1:]
    if op == "inversion":
        return solution[:a] + solution[a:b + 1][::-1] + solution[b + 1:]
    raise ValueError(op)


def delta(mouvement, tour, Dl, p):
    """Variation (dD, dP) causée par le mouvement, en O(1) : seules les arêtes
    touchées sont recalculées. `tour` = [0] + solution + [0], Dl = D en listes."""
    op, a, b = mouvement
    if op == "insertion":                       # arête (u, v) -> (u, b, v)
        u, v = tour[a], tour[a + 1]
        return Dl[u][b] + Dl[b][v] - Dl[u][v], p[b]
    if op == "suppression":                     # (u, i, v) -> (u, v)
        u, i, v = tour[a], tour[a + 1], tour[a + 2]
        return Dl[u][v] - Dl[u][i] - Dl[i][v], -p[i]
    if op == "remplacement":                    # (u, i, v) -> (u, b, v)
        u, i, v = tour[a], tour[a + 1], tour[a + 2]
        return Dl[u][b] + Dl[b][v] - Dl[u][i] - Dl[i][v], p[b] - p[i]
    # inversion : (u, x ... y, v) -> (u, y ... x, v), l'intérieur ne change pas
    u, x, y, v = tour[a], tour[a + 1], tour[b + 1], tour[b + 2]
    return Dl[u][y] + Dl[x][v] - Dl[u][x] - Dl[y][v], 0.0


def taille_voisinage(k, N):
    """Nombre de voisins de chaque opérateur pour une tournée de k clients."""
    m = N - k
    return {"insertion": m * (k + 1), "suppression": k,
            "remplacement": k * m, "inversion": k * (k - 1) // 2}


# =============================================================== Q8 : génération
def generer_voisins(solution, N, rng=None, operateurs=OPERATEURS):
    """GÉNÉRATEUR : produit les mouvements un par un, sans jamais les stocker.
    Mémoire O(N) (liste des non visités) au lieu de O(N^2) voisins x O(k).
    Avec `rng`, l'ordre de parcours est aléatoire (utile en première amélioration)."""
    k = len(solution)
    hors = clients_non_visites(solution, N)
    positions = list(range(k))
    ops = list(operateurs)
    if rng is not None:
        rng.shuffle(hors)
        rng.shuffle(positions)
        rng.shuffle(ops)
    for op in ops:
        if op == "insertion":
            for c in hors:
                for pos in (rng.permutation(k + 1) if rng is not None else range(k + 1)):
                    yield ("insertion", int(pos), c)
        elif op == "suppression":
            for pos in positions:
                yield ("suppression", pos, None)
        elif op == "remplacement":
            for pos in positions:
                for c in hors:
                    yield ("remplacement", pos, c)
        elif op == "inversion":
            for i in positions:
                for j in range(i + 1, k):
                    yield ("inversion", i, j)


# =============================================================== Q9 : choix du voisin
def premiere_amelioration(solution, L, P, Dl, p, N, B, lam, eps, rng, operateurs):
    """Parcourt les voisins (ordre aléatoire) et renvoie le PREMIER qui améliore f."""
    tour = [0] + solution + [0]
    f0 = valeur_penalisee(P, L, B, lam, eps)
    for mv in generer_voisins(solution, N, rng, operateurs):
        dL, dP = delta(mv, tour, Dl, p)
        if valeur_penalisee(P + dP, L + dL, B, lam, eps) > f0 + TOL:
            return mv
    return None


def meilleure_amelioration(solution, L, P, D, p, B, lam, eps, operateurs):
    """Évalue TOUT le voisinage et renvoie le MEILLEUR mouvement s'il améliore f.
    Pour la vitesse, les deltas d'un opérateur sont calculés d'un bloc avec numpy
    (on stocke des nombres, pas des solutions voisines)."""
    N = D.shape[0] - 1
    k = len(solution)
    t = np.array([0] + solution + [0])
    hors = np.array(clients_non_visites(solution, N), dtype=int)
    f0 = valeur_penalisee(P, L, B, lam, eps)
    meilleur, mv_meilleur = f0 + TOL, None

    def candidat(f, fabrique):
        nonlocal meilleur, mv_meilleur
        if f.size == 0:
            return
        idx = np.unravel_index(np.nanargmax(f), f.shape)
        if f[idx] > meilleur:
            meilleur, mv_meilleur = f[idx], fabrique(idx)

    U, I, V = t[:-2], t[1:-1], t[2:]           # (précédent, client, suivant)
    if "insertion" in operateurs and hors.size:
        A, Bt = t[:-1], t[1:]
        dL = D[np.ix_(hors, A)] + D[np.ix_(hors, Bt)] - D[A, Bt][None, :]
        f = valeur_penalisee(P + p[hors][:, None], L + dL, B, lam, eps)
        candidat(f, lambda ix: ("insertion", int(ix[1]), int(hors[ix[0]])))
    if "suppression" in operateurs and k:
        dL = D[U, V] - D[U, I] - D[I, V]
        f = valeur_penalisee(P - p[I], L + dL, B, lam, eps)
        candidat(f, lambda ix: ("suppression", int(ix[0]), None))
    if "remplacement" in operateurs and k and hors.size:
        dL = D[np.ix_(hors, U)] + D[np.ix_(hors, V)] - (D[U, I] + D[I, V])[None, :]
        f = valeur_penalisee(P + p[hors][:, None] - p[I][None, :], L + dL, B, lam, eps)
        candidat(f, lambda ix: ("remplacement", int(ix[1]), int(hors[ix[0]])))
    if "inversion" in operateurs and k >= 2:
        u, x, y, v = t[:k], t[1:k + 1], t[1:k + 1], t[2:k + 2]
        dL = (D[u[:, None], y[None, :]] + D[x[:, None], v[None, :]]
              - D[u, x][:, None] - D[y, v][None, :])
        f = valeur_penalisee(P, L + dL, B, lam, eps)
        f[np.tril_indices(k)] = np.nan          # seulement i < j
        candidat(f, lambda ix: ("inversion", int(ix[0]), int(ix[1])))
    return mv_meilleur


# =============================================================== Q10 : solution initiale
def solution_initiale_imposee(D, B, graine=0, ordre="aleatoire"):
    """Solution initiale demandée : on ajoute les clients un par un en fin de
    tournée tant que le drone peut encore rentrer (D <= B), puis on en ajoute
    UN DE PLUS : la solution dépasse B, elle n'est pas réalisable.
    ordre = "aleatoire" (clients tirés au hasard) ou "plus_proche" (client le
    plus proche de la position courante)."""
    N = D.shape[0] - 1
    rng = np.random.default_rng(graine)
    restants = list(rng.permutation(np.arange(1, N + 1)))
    sol, L, dernier = [], 0.0, 0
    while restants:
        if ordre == "plus_proche":
            c = min(restants, key=lambda i: D[dernier, i])
            restants.remove(c)
        else:
            c = restants.pop()
        # on retire le retour au dépôt depuis `dernier`, on passe par c, on rentre
        L += -D[dernier, 0] + D[dernier, c] + D[c, 0]
        sol.append(int(c))
        dernier = c
        if L > B:            # c'est le point "de trop" : on s'arrête juste après
            break
    return sol


SOLUTIONS_INITIALES = {
    "Imposée - ordre aléatoire (dépasse B)": lambda D, p, B, g: solution_initiale_imposee(D, B, g, "aleatoire"),
    "Imposée - plus proche voisin (dépasse B)": lambda D, p, B, g: solution_initiale_imposee(D, B, g, "plus_proche"),
    "Glouton stratégie 1": lambda D, p, B, g: glouton_strategie1(D, p, B),
    "Glouton stratégie 2": lambda D, p, B, g: glouton_strategie2(D, p, B),
    "Vide": lambda D, p, B, g: [],
}


def reparer(solution, D, p, B):
    """Si la descente s'arrête hors de la zone réalisable (rare), on retire le
    client qui rapporte le moins par unité de distance économisée jusqu'à D <= B."""
    sol = list(solution)
    while sol and distance_tournee(sol, D) > B + TOL:
        tour = [0] + sol + [0]
        def ratio(j):
            u, i, v = tour[j], tour[j + 1], tour[j + 2]
            gain_dist = D[u, i] + D[i, v] - D[u, v]
            return p[i] / gain_dist if gain_dist > 0 else np.inf
        sol.pop(min(range(len(sol)), key=ratio))
    return sol


# =============================================================== Q11 : descente
def descente(D, p, B, solution_init, strategie="premiere", lam=None, eps=None,
             operateurs=OPERATEURS, graine=0, max_iter=100_000, temps_max=None):
    """Recherche locale (pseudo-code du sujet) sur la fonction pénalisée.
    strategie = "premiere" (première amélioration) ou "meilleure".
    Retourne un dictionnaire : solution finale (réalisable), optimum local
    atteint, historique de la convergence, temps, etc."""
    N = D.shape[0] - 1
    lam = lambda_par_defaut(p) if lam is None else lam
    eps = epsilon_par_defaut(D, p) if eps is None else eps
    rng = np.random.default_rng(graine)
    Dl, pl = D.tolist(), list(p)

    sol = list(solution_init)
    L, P = distance_tournee(sol, D), fonction_objectif(sol, p)

    def note(it, op):
        return {"iteration": it, "operateur": op, "gain": P, "distance": L,
                "valeur": float(valeur_penalisee(P, L, B, lam, eps)),
                "realisable": L <= B + TOL, "clients": len(sol)}

    historique = [note(0, "initiale")]
    meilleure = (list(sol), P, L) if L <= B + TOL else None
    t0 = time.perf_counter()

    for it in range(1, max_iter + 1):
        if strategie == "premiere":
            mv = premiere_amelioration(sol, L, P, Dl, pl, N, B, lam, eps, rng, operateurs)
        else:
            mv = meilleure_amelioration(sol, L, P, D, p, B, lam, eps, operateurs)
        if mv is None:                      # optimum local : aucun voisin n'améliore
            break
        sol = appliquer(sol, mv)
        L, P = distance_tournee(sol, D), fonction_objectif(sol, p)   # recalcul exact
        historique.append(note(it, mv[0]))
        if L <= B + TOL and (meilleure is None or P > meilleure[1]
                              or (P == meilleure[1] and L < meilleure[2])):
            meilleure = (list(sol), P, L)
        if temps_max and time.perf_counter() - t0 > temps_max:
            break

    finale, repare = (meilleure[0], False) if meilleure else (reparer(sol, D, p, B), True)
    return {"solution": finale, "optimum_local": sol, "historique": historique,
            "iterations": len(historique) - 1, "temps": time.perf_counter() - t0,
            "repare": repare, "lambda": lam, "epsilon": eps}


def comparer(D, p, B, graines=range(10), init="Imposée - ordre aléatoire (dépasse B)",
             lam=None, operateurs=OPERATEURS):
    """Q11 : gloutons vs descente (première et meilleure amélioration).
    Les méthodes aléatoires sont lancées une fois par graine."""
    lignes = []

    def ajouter(methode, graine, sol, temps):
        L = distance_tournee(sol, D)
        assert L <= B + 1e-6 and len(set(sol)) == len(sol)
        lignes.append({"Méthode": methode, "Graine": graine, "Gain": fonction_objectif(sol, p),
                       "Distance": L, "Clients": len(sol), "Autonomie restante": B - L,
                       "Temps (s)": temps})

    for nom, f in [("Glouton S1", glouton_strategie1), ("Glouton S2", glouton_strategie2)]:
        t0 = time.perf_counter()
        sol = f(D, p, B)
        ajouter(nom, None, sol, time.perf_counter() - t0)
    for strat, nom in [("premiere", "Descente - 1re amélioration"),
                       ("meilleure", "Descente - meilleure amélioration")]:
        for g in graines:
            s0 = SOLUTIONS_INITIALES[init](D, p, B, g)
            r = descente(D, p, B, s0, strat, lam=lam, operateurs=operateurs, graine=g)
            ajouter(nom, g, r["solution"], r["temps"])
    return lignes


if __name__ == "__main__":
    import pandas as pd
    for n, B in [(None, 180), (100, 2400)]:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        df = pd.DataFrame(comparer(D, p, B))
        print(f"\n=== {'énoncé (10 clients)' if n is None else f'{n} clients'}, B = {B} ===")
        print(df.groupby("Méthode", sort=False)[["Gain", "Distance", "Clients", "Temps (s)"]]
              .agg(["mean", "max", "std"]).round(2).to_string())
