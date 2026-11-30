import numpy as np
from outils import (instance_exemple, calculer_distances,
                    distance_tournee, fonction_objectif)


def calculer_ratios(D, priorites):
    """Matrice R[c][i] = p_i / d_ci (calculée une seule fois).
    Si d_ci = 0 (points confondus), le ratio vaut +inf : le client est gratuit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R = priorites[None, :] / D
    return R


def trier_candidats(R):
    """Pour chaque position c, liste des clients (1..N, sans c) triés par
    ratio décroissant."""
    n = R.shape[0]
    R = R.copy()
    R[:, 0] = -np.inf                  # le dépôt n'est jamais candidat
    R[np.arange(n), np.arange(n)] = -np.inf   # ni la position courante
    ordre = []
    for c in range(n):
        idx = np.argsort(-R[c], kind="stable")   # ratio décroissant
        ordre.append([int(i) for i in idx if R[c, i] != -np.inf])
    return ordre


def glouton_strategie1(D, priorites, B, ordre=None, deja_visites=None):
    """Une tournée de la stratégie 1 : à chaque étape, aller au client non
    visité de meilleur ratio p_i / d_ci tel que l'on puisse encore le visiter
    et rentrer au dépôt. `deja_visites` : clients servis par les tournées
    précédentes (ils sont ignorés)."""
    if ordre is None:
        ordre = trier_candidats(calculer_ratios(D, priorites))

    courant, distance = 0, 0.0
    visites = set(deja_visites) if deja_visites else set()
    solution = []

    while True:
        choix = None
        for i in ordre[courant]:  # parcours dans l'ordre des ratios
            if i in visites:
                continue
            if distance + D[courant, i] + D[i, 0] <= B:  # réalisable ?
                choix = i
                break
        if choix is None:
            break
        distance += D[courant, choix]
        visites.add(choix)
        solution.append(choix)
        courant = choix

    return solution


def glouton_multi_tournees(D, priorites, B):
    """Sert tous les clients : le drone rentre au dépôt (batterie rechargée à B),
    puis repart pour une nouvelle tournée sans repasser chez les clients déjà
    servis. S'arrête quand tout le monde est servi, ou quand les clients
    restants sont inatteignables (aller-retour depuis le dépôt > B).
    Retourne (liste des tournées, liste des clients non servis)."""
    ordre = trier_candidats(calculer_ratios(D, priorites))  # calculé une fois
    n_clients = D.shape[0] - 1
    servis = set()
    tournees = []

    while len(servis) < n_clients:
        sol = glouton_strategie1(D, priorites, B, ordre, servis)
        if not sol:  # plus aucun client atteignable
            break
        tournees.append(sol)
        servis.update(sol)

    non_servis = [i for i in range(1, n_clients + 1) if i not in servis]
    return tournees, non_servis


def glouton_strategie2(D, priorites, B, deja_visites=None):
    """Une tournée de la stratégie 2 (gain marginal) : on part de la tournée
    vide 0 -> 0. À chaque étape, pour chaque client non visité i et chaque
    arête (a, b) de la tournée, on calcule  dD = d_ai + d_ib - d_ab.
    On insère le client qui maximise p_i / dD, à sa meilleure position,
    à condition que la longueur totale reste <= B."""
    n = D.shape[0]
    non_visites = np.ones(n, dtype=bool)
    non_visites[0] = False
    if deja_visites:
        non_visites[list(deja_visites)] = False
    tour = [0, 0]          # dépôt au début et à la fin
    longueur = 0.0

    while True:
        cand = np.flatnonzero(non_visites)
        if cand.size == 0:
            break
        A = np.array(tour[:-1])          # début de chaque arête
        Bn = np.array(tour[1:])          # fin de chaque arête
        # dD[k, e] = d(a_e, i_k) + d(i_k, b_e) - d(a_e, b_e)  (clients x arêtes)
        dD = D[np.ix_(cand, A)] + D[np.ix_(cand, Bn)] - D[A, Bn][None, :]
        realisable = dD <= B - longueur + 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(dD > 0, priorites[cand][:, None] / dD, np.inf)
        ratio[~realisable] = -np.inf
        k, e = np.unravel_index(np.argmax(ratio), ratio.shape)
        if ratio[k, e] == -np.inf:       # aucune insertion possible
            break
        i = int(cand[k])
        tour.insert(int(e) + 1, i)
        non_visites[i] = False
        longueur += dD[k, e]

    return tour[1:-1]      # sans le dépôt


def glouton_multi_tournees_s2(D, priorites, B):
    """Même principe que glouton_multi_tournees, avec la stratégie 2."""
    n_clients = D.shape[0] - 1
    servis = set()
    tournees = []
    while len(servis) < n_clients:
        sol = glouton_strategie2(D, priorites, B, servis)
        if not sol:
            break
        tournees.append(sol)
        servis.update(sol)
    non_servis = [i for i in range(1, n_clients + 1) if i not in servis]
    return tournees, non_servis


def afficher_resultat(nom, tournees, non_servis, D, p, B):
    print(f"=== {nom} ===")
    for k, sol in enumerate(tournees, 1):
        d = distance_tournee(sol, D)
        print(f"Tournée {k} : {[0] + sol + [0]}  gain={fonction_objectif(sol, p)}"
              f"  distance={d:.2f}  reste={B - d:.2f}")
    print("Nombre de tournées :", len(tournees))
    print("Gain total         :", sum(fonction_objectif(s, p) for s in tournees))
    print("Distance totale    :", round(sum(distance_tournee(s, D) for s in tournees), 2))
    print("Clients non servis :", non_servis)
    print()


if __name__ == "__main__":
    coords, p = instance_exemple()
    D = calculer_distances(coords)
    B = 180

    t1, ns1 = glouton_multi_tournees(D, p, B)
    afficher_resultat("Stratégie 1 : priorité / distance", t1, ns1, D, p, B)

    t2, ns2 = glouton_multi_tournees_s2(D, p, B)
    afficher_resultat("Stratégie 2 : gain marginal", t2, ns2, D, p, B)
