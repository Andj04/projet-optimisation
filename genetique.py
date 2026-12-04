"""Partie 8 - Algorithme génétique. Q16 à Q25.

Un individu est une PERMUTATION de tous les clients. Le décodeur la parcourt et
ajoute chaque client en fin de tournée si le drone peut encore le visiter et
rentrer au dépôt. Toute tournée décodée est donc réalisable, et la fitness est
simplement P = somme des priorités des clients de la tournée décodée.
"""
import random
import time

from outils import (charger_instance, calculer_distances, fonction_objectif,
                    texte_tournee)
from glouton import glouton_strategie1, glouton_strategie2

PARAMETRES_DEFAUT = {"taille_population": 50, "nb_generations": 200, "p_croisement": 0.9,
                     "p_mutation": 0.2, "taille_tournoi": 3, "nb_elites": 2,
                     "mode_decodeur": "sauter", "init_glouton": False}


# =============================================================== décodeur et évaluation
def decoder(genes, Dl, B, mode="sauter"):
    """Permutation -> tournée réalisable.
    mode "sauter"  : un client qui ne rentre pas est sauté, on essaie les suivants ;
    mode "arreter" : on s'arrête au premier client qui ne rentre pas.
    Retourne (tournée, distance)."""
    tournee, L, dernier = [], 0.0, 0
    for c in genes:
        # on retire le retour dernier -> dépôt, on passe par c, on rentre
        ajout = Dl[dernier][c] + Dl[c][0] - Dl[dernier][0]
        if L + ajout <= B + 1e-9:
            tournee.append(c)
            L += ajout
            dernier = c
        elif mode == "arreter":
            break
    return tournee, L


# =============================================================== Q16 : structure
# Un individu = dictionnaire :
#   {"genes": permutation, "tournee": tournée décodée, "fitness": P, "distance": D}
# La population = liste de ces dictionnaires. La fitness est stockée avec
# l'individu pour ne pas redécoder à chaque tournoi.

def evaluer(genes, Dl, p, B, mode="sauter"):
    tournee, L = decoder(genes, Dl, B, mode)
    return {"genes": genes, "tournee": tournee,
            "fitness": float(sum(p[c] for c in tournee)), "distance": L}


def cle_tri(individu):
    """Meilleure fitness d'abord ; à fitness égale, la tournée la plus courte."""
    return (-individu["fitness"], individu["distance"])


# =============================================================== Q17 : population initiale
def permutation_depuis(tournee, N, alea):
    """Permutation qui commence par `tournee`, suivie des autres clients au hasard
    (sert à glisser une solution gloutonne dans la population)."""
    reste = [c for c in range(1, N + 1) if c not in set(tournee)]
    alea.shuffle(reste)
    return list(tournee) + reste


def population_initiale(taille, Dl, p, B, alea, mode="sauter", individus_imposes=()):
    """`taille` permutations aléatoires, chacune décodée et évaluée.
    `individus_imposes` : permutations à inclure (ex. issues du glouton)."""
    N = len(p) - 1
    population = [evaluer(list(g), Dl, p, B, mode) for g in individus_imposes][:taille]
    while len(population) < taille:
        genes = list(range(1, N + 1))
        alea.shuffle(genes)
        population.append(evaluer(genes, Dl, p, B, mode))
    return population


# =============================================================== Q18 : tournoi
def tournoi(population, k, alea):
    """Tire k individus au hasard et renvoie le meilleur."""
    candidats = alea.sample(population, min(k, len(population)))
    return min(candidats, key=cle_tri)


# =============================================================== Q19 : croisement OX
def croisement_ox(p1, p2, alea, coupures=None):
    """Order Crossover. On copie le segment [i..j] d'un parent dans l'enfant, au
    même endroit, puis on remplit les cases vides de gauche à droite avec les
    autres clients dans l'ordre où ils apparaissent chez l'autre parent.
    Renvoie les deux enfants (rôles des parents inversés)."""
    n = len(p1)
    i, j = coupures if coupures else sorted(alea.sample(range(n), 2))

    def enfant(a, b):
        segment = a[i:j + 1]
        dans = set(segment)
        reste = [c for c in b if c not in dans]     # ordre de b, sans le segment
        return reste[:i] + segment + reste[i:]

    return enfant(p1, p2), enfant(p2, p1)


# =============================================================== Q20 : mutation
def mutation_echange(genes, p_mutation, alea):
    """Avec la probabilité p_mutation : on tire u dans [0, 1) ; si u < p_mutation,
    on échange les clients de deux positions tirées au hasard. Sinon, inchangé."""
    if alea.random() < p_mutation:
        g = list(genes)
        i, j = alea.sample(range(len(g)), 2)
        g[i], g[j] = g[j], g[i]
        return g
    return genes


# =============================================================== Q22 : nouvelle génération
def nouvelle_generation(population, Dl, p, B, alea, taille_tournoi=3, p_croisement=0.9,
                        p_mutation=0.2, nb_elites=2, mode="sauter"):
    """Élitisme : les nb_elites meilleurs sont recopiés tels quels. Le reste est
    rempli d'enfants : 2 tournois -> OX (avec la probabilité p_croisement,
    sinon copies des parents) -> mutation -> décodage et évaluation."""
    taille = len(population)
    nouvelle = sorted(population, key=cle_tri)[:nb_elites]
    while len(nouvelle) < taille:
        p1 = tournoi(population, taille_tournoi, alea)["genes"]
        p2 = tournoi(population, taille_tournoi, alea)["genes"]
        if alea.random() < p_croisement:
            e1, e2 = croisement_ox(p1, p2, alea)
        else:
            e1, e2 = p1, p2
        for e in (e1, e2):
            if len(nouvelle) < taille:
                nouvelle.append(evaluer(mutation_echange(e, p_mutation, alea), Dl, p, B, mode))
    return nouvelle


# =============================================================== Q24 : algorithme complet
def algorithme_genetique(D, p, B, taille_population=50, nb_generations=200, p_croisement=0.9,
                         p_mutation=0.2, taille_tournoi=3, nb_elites=2, mode_decodeur="sauter",
                         init_glouton=False, graine=0, temps_max=None):
    """Algorithme génétique complet. Retourne la meilleure tournée trouvée, son
    individu, l'historique par génération et le temps de calcul."""
    alea = random.Random(graine)
    Dl, pl = D.tolist(), [float(x) for x in p]
    N = D.shape[0] - 1
    t0 = time.perf_counter()

    imposes = []
    if init_glouton:   # quelques bons individus seulement, pour garder la diversité
        imposes = [permutation_depuis(f(D, p, B), N, alea)
                   for f in (glouton_strategie1, glouton_strategie2)]
    population = population_initiale(taille_population, Dl, pl, B, alea, mode_decodeur, imposes)
    meilleur = min(population, key=cle_tri)
    evaluations = len(population)
    historique = []

    def noter(g):
        fit = [ind["fitness"] for ind in population]
        historique.append({
            "generation": g, "meilleur": meilleur["fitness"],
            "meilleur_generation": max(fit), "moyenne": sum(fit) / len(fit), "pire": min(fit),
            # diversité : part des tournées décodées différentes dans la population
            "diversite": len({tuple(ind["tournee"]) for ind in population}) / len(population),
            "evaluations": evaluations, "temps": time.perf_counter() - t0})

    noter(0)
    for g in range(1, nb_generations + 1):
        population = nouvelle_generation(population, Dl, pl, B, alea, taille_tournoi,
                                         p_croisement, p_mutation, nb_elites, mode_decodeur)
        evaluations += len(population) - min(nb_elites, len(population))
        meilleur_g = min(population, key=cle_tri)
        if cle_tri(meilleur_g) < cle_tri(meilleur):
            meilleur = meilleur_g
        noter(g)
        if temps_max and time.perf_counter() - t0 > temps_max:
            break

    return {"solution": list(meilleur["tournee"]), "individu": meilleur,
            "historique": historique, "generations": len(historique) - 1,
            "evaluations": evaluations, "temps": time.perf_counter() - t0}


# =============================================================== Q25 : paramètres
def balayage(D, p, B, parametre, valeurs, graines=range(10), base=None):
    """Fait varier UN paramètre (les autres restent à `base`) et lance chaque
    réglage avec plusieurs graines."""
    base = {**PARAMETRES_DEFAUT, **(base or {})}
    lignes = []
    for v in valeurs:
        for g in graines:
            r = algorithme_genetique(D, p, B, **{**base, parametre: v}, graine=g)
            s = r["solution"]
            lignes.append({"Paramètre": parametre, "Valeur": v, "Graine": g,
                           "Gain": fonction_objectif(s, p), "Distance": r["individu"]["distance"],
                           "Clients": len(s), "Générations": r["generations"],
                           "Évaluations": r["evaluations"], "Temps (s)": r["temps"],
                           "Tournée": texte_tournee(s)})
    return lignes


if __name__ == "__main__":
    alea = random.Random(0)
    # exemple du sujet (coupures aux positions 2 à 4 -> indices 1 à 3)
    e1, e2 = croisement_ox([1, 2, 3, 4, 5, 6, 7, 8], [4, 5, 2, 1, 8, 7, 6, 3], alea, (1, 3))
    print("OX exemple du sujet :", e1, e2)

    import pandas as pd
    for n, B in [(None, 180), (100, 2400)]:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        lignes = []
        for g in range(10):
            r = algorithme_genetique(D, p, B, graine=g)
            lignes.append({"Gain": fonction_objectif(r["solution"], p), "Temps (s)": r["temps"]})
        df = pd.DataFrame(lignes)
        print(f"\n{'énoncé' if n is None else f'{n} clients'}, B = {B} :",
              df.agg(["mean", "max", "std"]).round(2).to_string())
