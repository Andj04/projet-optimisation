"""Partie 10 - Algorithme génétique amélioré et méthode hybride (Q28, Q29).

Différences avec l'algorithme génétique de la partie 8 :
  représentation : permutation PARTIELLE = la tournée elle-même (clients visités,
                   dans l'ordre, sans le dépôt) ; plus de décodeur, tous les gènes servent ;
  population     : construite par des méthodes gloutonnes (S1, S2 et un glouton
                   randomisé), donc bonne et variée dès le départ ;
  croisement     : on garde les clients COMMUNS aux deux parents (dans l'ordre du
                   parent), puis on insère les autres clients des parents, puis le reste,
                   à leur meilleure place, par meilleur rapport p / ΔD, tant que D <= B ;
  mutation       : un des quatre opérateurs de voisinage (insertion, suppression,
                   remplacement, inversion) puis réparation si D > B ;
  hybridation    : recherche locale rapide (2-opt pour raccourcir, puis insertion et
                   remplacement pour gagner) sur une partie des enfants et sur le meilleur
                   de chaque génération ; recuit simulé final optionnel.
Toutes les tournées manipulées respectent D <= B.
"""
import random
import time

import numpy as np

from outils import (charger_instance, calculer_distances, distance_tournee,
                    fonction_objectif, texte_tournee)
from glouton import glouton_strategie1, glouton_strategie2
from recherche_locale import appliquer
from recuit_simule import voisin_aleatoire, recuit_simule, parametres_par_defaut
from genetique import tournoi, cle_tri

TOL = 1e-9
PARAMETRES_HYBRIDE = {
    "taille_population": 30, "nb_generations": 100, "p_croisement": 0.9, "p_mutation": 0.3,
    "taille_tournoi": 3, "nb_elites": 2, "p_recherche_locale": 0.2, "taille_liste": 3,
    "stagnation": 40, "part_immigrants": 0.3, "recuit_final": False,
}


# =============================================================== briques communes
def couts_insertion(sol, cands, D):
    """Pour chaque candidat : plus petit détour ΔD = d(a,c) + d(c,b) - d(a,b) sur toutes
    les arêtes (a, b) de la tournée, et la position correspondante (calcul vectorisé)."""
    t = np.array([0] + list(sol) + [0])
    A, Bv = t[:-1], t[1:]
    c = D[np.ix_(cands, A)] + D[np.ix_(cands, Bv)] - D[A, Bv][None, :]
    pos = c.argmin(axis=1)
    return c[np.arange(len(cands)), pos], pos


def inserer_glouton(sol, L, cands, D, p, B, alea=None, taille_liste=1, journal=None, etape=""):
    """Insère un par un le candidat de meilleur rapport p / ΔD, à sa meilleure place,
    tant que D <= B. Avec `alea` et taille_liste > 1 : choix au hasard parmi les
    `taille_liste` meilleurs (glouton randomisé, pour la diversité)."""
    sol = list(sol)
    cands = np.array(sorted(cands), dtype=int)
    if len(cands):
        dd, pos = couts_insertion(sol, cands, D)
    while len(cands):
        ok = L + dd <= B + TOL
        if not ok.any():
            break
        ratio = np.where(ok, p[cands] / np.maximum(dd, 1e-9), -np.inf)
        if alea is not None and taille_liste > 1:
            top = np.argsort(-ratio)[:min(taille_liste, int(ok.sum()))]
            j = int(alea.choice(list(top)))
        else:
            j = int(ratio.argmax())
        c, k = int(cands[j]), int(pos[j])
        if journal is not None:
            journal.append({"Étape": etape, "Client inséré": c, "Priorité": float(p[c]),
                            "Entre": f"{sol[k - 1] if k > 0 else 0} et {sol[k] if k < len(sol) else 0}",
                            "ΔD": round(float(dd[j]), 1), "p / ΔD": round(float(ratio[j]), 2),
                            "Distance": round(L + float(dd[j]), 1),
                            "Gain": float(p[sol].sum() + p[c]) if sol else float(p[c])})
        a, b = (sol[k - 1] if k > 0 else 0), (sol[k] if k < len(sol) else 0)
        sol.insert(k, c)
        L += float(dd[j])
        cands, dd, pos = np.delete(cands, j), np.delete(dd, j), np.delete(pos, j)
        if not len(cands):
            break
        # mise à jour incrémentale : l'arête (a, b) devient (a, c) et (c, b)
        perdue = pos == k                     # leur meilleure place n'existe plus
        pos = pos + (pos > k)
        via_ac = D[cands, a] + D[cands, c] - D[a, c]
        via_cb = D[cands, c] + D[cands, b] - D[c, b]
        for cout, place in ((via_ac, k), (via_cb, k + 1)):
            mieux = cout < dd - 1e-12
            dd, pos = np.where(mieux, cout, dd), np.where(mieux, place, pos)
        if perdue.any():
            dd[perdue], pos[perdue] = couts_insertion(sol, cands[perdue], D)
    return sol, L


def reparer(sol, L, D, p, B):
    """Tant que D > B : retire le client qui rapporte le moins par unité de distance
    économisée (plus petit p_i / économie)."""
    sol = list(sol)
    while L > B + TOL and sol:
        t = np.array([0] + sol + [0])
        eco = D[t[:-2], t[1:-1]] + D[t[1:-1], t[2:]] - D[t[:-2], t[2:]]
        i = int(np.argmin(p[t[1:-1]] / np.maximum(eco, 1e-9)))
        L -= float(eco[i])
        del sol[i]
    return sol, distance_tournee(sol, D)


def deux_opt(sol, L, D):
    """Inversions de segments (2-opt) tant qu'elles raccourcissent la tournée."""
    sol = list(sol)
    while len(sol) >= 2:
        t = np.array([0] + sol + [0])
        A, Bv = t[:-1], t[1:]
        gain = D[np.ix_(A, A)] + D[np.ix_(Bv, Bv)] - D[A, Bv][:, None] - D[A, Bv][None, :]
        gain = np.triu(gain, 1)                  # paires d'arêtes i < j
        i, j = np.unravel_index(np.argmin(gain), gain.shape)
        if gain[i, j] >= -1e-7:
            break
        sol = sol[:i] + sol[i:j][::-1] + sol[j:]   # inverse les clients entre les 2 arêtes
        L += float(gain[i, j])
    return sol, distance_tournee(sol, D)


def remplacement(sol, L, D, p, B):
    """Meilleur échange « client visité -> client non visité » qui augmente le gain
    (ou garde le gain en raccourcissant) en respectant D <= B. None si aucun."""
    N = D.shape[0] - 1
    hors = np.array(sorted(set(range(1, N + 1)) - set(sol)), dtype=int)
    if not sol or not len(hors):
        return None
    t = np.array([0] + sol + [0])
    u, s, v = t[:-2], t[1:-1], t[2:]
    dD = D[np.ix_(u, hors)] + D[np.ix_(v, hors)] - (D[u, s] + D[s, v])[:, None]
    dP = p[hors][None, :] - p[s][:, None]
    ok = (L + dD <= B + TOL) & ((dP > TOL) | ((np.abs(dP) <= TOL) & (dD < -1e-7)))
    if not ok.any():
        return None
    score = np.where(ok, dP * 1e6 - dD, -np.inf)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    sol = sol[:i] + [int(hors[j])] + sol[i + 1:]
    return sol, L + float(dD[i, j])


def recherche_locale_rapide(sol, D, p, B, max_iter=200):
    """Recherche locale de l'hybride : on raccourcit la tournée (2-opt), ce qui libère
    de l'autonomie, puis on gagne des priorités (insertion, sinon remplacement).
    Toujours réalisable ; s'arrête à un optimum local."""
    N = D.shape[0] - 1
    sol, L = deux_opt(sol, distance_tournee(sol, D), D)
    for _ in range(max_iter):
        hors = sorted(set(range(1, N + 1)) - set(sol))
        n_avant = len(sol)
        sol, L = inserer_glouton(sol, L, hors, D, p, B)
        if len(sol) > n_avant:
            sol, L = deux_opt(sol, L, D)
            continue
        r = remplacement(sol, L, D, p, B)
        if r is None:
            break
        sol, L = deux_opt(*r, D)
    return sol, distance_tournee(sol, D)


# =============================================================== opérateurs génétiques
def individu(sol, L, p):
    return {"tournee": list(sol), "fitness": float(p[sol].sum()) if sol else 0.0, "distance": L}


def nouvel_individu(D, p, B, alea, taille_liste=3, region=False):
    """Glouton randomisé. Avec region=True, la tournée commence par un client tiré au
    hasard (atteignable) : on explore une autre région de la carte."""
    N = D.shape[0] - 1
    r = alea.randint(2, max(2, 2 * taille_liste))           # taille de liste variable
    depart, L = [], 0.0
    if region:
        atteignables = [c for c in range(1, N + 1) if 2 * D[0, c] <= B]
        if atteignables:
            c = alea.choice(atteignables)
            depart, L = [c], 2 * float(D[0, c])
    reste = set(range(1, N + 1)) - set(depart)
    return inserer_glouton(depart, L, reste, D, p, B, alea, r)


def population_initiale(taille, D, p, B, alea, taille_liste=3):
    """Gloutons S1 et S2 + gloutons randomisés (choix au hasard parmi les meilleurs
    candidats), dont la moitié démarre dans une région tirée au hasard : une
    population de bonnes tournées, variées, toutes différentes si possible."""
    pop, vues = [], set()
    for s in (glouton_strategie2(D, p, B), glouton_strategie1(D, p, B)):
        if tuple(s) not in vues and len(pop) < taille:
            pop.append(individu(s, distance_tournee(s, D), p))
            vues.add(tuple(s))
    essais = 0
    while len(pop) < taille and essais < 5 * taille:
        essais += 1
        s, L = nouvel_individu(D, p, B, alea, taille_liste, region=len(pop) % 2 == 0)
        if tuple(s) not in vues:
            pop.append(individu(s, L, p))
            vues.add(tuple(s))
    return pop


def croisement_communs(P1, P2, D, p, B, journal=None):
    """Enfant = clients communs aux deux parents (ordre de P1), puis insertion des
    clients d'un seul parent, puis des autres, par meilleur rapport p / ΔD."""
    N = D.shape[0] - 1
    dans_p2 = set(P2)
    communs = [c for c in P1 if c in dans_p2]
    L = distance_tournee(communs, D)        # <= D(P1) : retirer des clients raccourcit
    candidats = set(P1) ^ dans_p2
    enfant, L = inserer_glouton(communs, L, candidats, D, p, B, journal=journal,
                                etape="clients d'un seul parent")
    autres = set(range(1, N + 1)) - set(enfant) - candidats
    enfant, L = inserer_glouton(enfant, L, autres, D, p, B, journal=journal,
                                etape="autres clients")
    return enfant, L, communs


def mutation(sol, L, D, p, B, p_m, alea):
    """Avec la probabilité p_m : un des 4 opérateurs de voisinage tiré au hasard,
    puis réparation si la tournée dépasse B."""
    if alea.random() >= p_m:
        return sol, L
    N = D.shape[0] - 1
    mv = voisin_aleatoire(sol, set(sol), N, alea)
    if mv is None:
        return sol, L
    sol = appliquer(sol, mv)
    L = distance_tournee(sol, D)
    return reparer(sol, L, D, p, B) if L > B + TOL else (sol, L)


# =============================================================== algorithme complet
def algorithme_genetique_hybride(D, p, B, taille_population=30, nb_generations=100,
                                 p_croisement=0.9, p_mutation=0.3, taille_tournoi=3,
                                 nb_elites=2, p_recherche_locale=0.2, taille_liste=3,
                                 stagnation=40, part_immigrants=0.3, recuit_final=False,
                                 graine=0, temps_max=None):
    """p_recherche_locale = 0 : algorithme génétique « partiel » seul (sans hybridation).
    p_recherche_locale > 0 : chaque enfant est amélioré par recherche locale avec cette
    probabilité, et le meilleur de chaque génération l'est toujours (méthode hybride).
    part_immigrants : après quelques générations sans progrès, cette part des plus mauvais
    individus est remplacée par de nouveaux individus (autre région), pour la diversité."""
    alea = random.Random(graine)
    p = np.asarray(p, dtype=float)
    hybride = p_recherche_locale > 0
    t0 = time.perf_counter()

    pop = population_initiale(taille_population, D, p, B, alea, taille_liste)
    evaluations, nb_rl = len(pop), 0
    if hybride:                              # les meilleurs individus de départ sont améliorés
        pop.sort(key=cle_tri)
        for i in range(min(nb_elites, len(pop))):
            s, L = recherche_locale_rapide(pop[i]["tournee"], D, p, B)
            pop[i] = individu(s, L, p)
            nb_rl += 1
    meilleur = min(pop, key=cle_tri)
    historique, sans_progres = [], 0

    def noter(g):
        f = [ind["fitness"] for ind in pop]
        historique.append({"generation": g, "meilleur": meilleur["fitness"],
                           "moyenne": float(np.mean(f)), "pire": float(np.min(f)),
                           "diversite": len({tuple(ind["tournee"]) for ind in pop}) / len(pop),
                           "recherches_locales": nb_rl})

    noter(0)
    for g in range(1, nb_generations + 1):
        pop.sort(key=cle_tri)
        nouvelle = [dict(ind) for ind in pop[:nb_elites]]
        vues = {tuple(ind["tournee"]) for ind in nouvelle}
        while len(nouvelle) < taille_population:
            a = tournoi(pop, taille_tournoi, alea)
            b = tournoi(pop, taille_tournoi, alea)
            if alea.random() < p_croisement:
                s, L, _ = croisement_communs(a["tournee"], b["tournee"], D, p, B)
            else:
                s, L = list(a["tournee"]), a["distance"]
            s, L = mutation(s, L, D, p, B, p_mutation, alea)
            if hybride and alea.random() < p_recherche_locale:
                s, L = recherche_locale_rapide(s, D, p, B)
                nb_rl += 1
            for _ in range(3):                 # pas de doublon : on force une mutation
                if tuple(s) not in vues:
                    break
                s, L = mutation(s, L, D, p, B, 1.0, alea)
            evaluations += 1
            vues.add(tuple(s))
            nouvelle.append(individu(s, L, p))
        if hybride:                            # le meilleur enfant est toujours amélioré
            i = min(range(nb_elites, len(nouvelle)), key=lambda k: cle_tri(nouvelle[k]),
                    default=None)
            if i is not None:
                s, L = recherche_locale_rapide(nouvelle[i]["tournee"], D, p, B)
                nouvelle[i] = individu(s, L, p)
                nb_rl += 1
        pop = nouvelle
        champion = min(pop, key=cle_tri)
        if cle_tri(champion) < cle_tri(meilleur):
            meilleur, sans_progres = dict(champion), 0
        else:
            sans_progres += 1
        # immigrants : la population stagne -> on remplace les plus mauvais
        frequence = max(5, stagnation // 4) if stagnation else 10
        if part_immigrants > 0 and sans_progres and sans_progres % frequence == 0:
            pop.sort(key=cle_tri)
            vues = {tuple(ind["tournee"]) for ind in pop}
            nb = max(1, int(part_immigrants * len(pop)))
            for i in range(len(pop) - nb, len(pop)):
                if i < nb_elites:
                    continue
                s, L = nouvel_individu(D, p, B, alea, taille_liste, region=True)
                if hybride:
                    s, L = recherche_locale_rapide(s, D, p, B)
                    nb_rl += 1
                if tuple(s) not in vues:
                    vues.add(tuple(s))
                    pop[i] = individu(s, L, p)
                    evaluations += 1
        noter(g)
        if (stagnation and sans_progres >= stagnation) or \
                (temps_max and time.perf_counter() - t0 > temps_max):
            break

    if recuit_final:                         # diversification finale autour du meilleur
        N = D.shape[0] - 1
        defaut = parametres_par_defaut(p, N)
        r = recuit_simule(D, p, B, meilleur["tournee"], T_init=defaut["T_init"] / 10,
                          T_fin=defaut["T_fin"], alpha=0.9, max_iter=max(100, N),
                          graine=graine)
        s, L = recherche_locale_rapide(r["solution"], D, p, B)
        if cle_tri(individu(s, L, p)) < cle_tri(meilleur):
            meilleur = individu(s, L, p)
        historique[-1]["meilleur"] = meilleur["fitness"]

    sol = meilleur["tournee"]
    assert distance_tournee(sol, D) <= B + 1e-6 and len(set(sol)) == len(sol)
    return {"solution": list(sol), "individu": meilleur, "historique": historique,
            "generations": len(historique) - 1, "evaluations": evaluations,
            "recherches_locales": nb_rl, "temps": time.perf_counter() - t0}


if __name__ == "__main__":
    for n, B in [(None, 180.0), (100, 2400.0), (1000, 2400.0)]:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        for prl in (0.0, 0.2):
            r = algorithme_genetique_hybride(D, p, B, p_recherche_locale=prl, graine=0)
            print(f"{n or 10} clients, p_RL = {prl} : gain {fonction_objectif(r['solution'], p):.0f}"
                  f" en {r['temps']:.1f} s ({r['generations']} générations)")
        print("   ", texte_tournee(r["solution"])[:120])
