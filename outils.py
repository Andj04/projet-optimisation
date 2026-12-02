import os
import numpy as np

DOSSIER_DONNEES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "donnees")
TAILLES = [100, 250, 500, 1000]


# ---------------------------------------------------------------- données

def instance_exemple():
    """Instance de l'énoncé : dépôt (indice 0) + 10 clients.
    Retourne (coords, priorites) ; la priorité du dépôt vaut 0."""
    coords = np.array([
        [50, 50],  # dépôt
        [20, 30], [30, 70], [60, 80], [80, 65], [90, 30],
        [65, 20], [40, 15], [15, 60], [75, 90], [25, 85],
    ], dtype=float)
    priorites = np.array([0, 10, 15, 8, 20, 12, 18, 7, 14, 25, 11], dtype=float)
    return coords, priorites


def lire_donnees(chemin):
    """Lit un CSV du jeu de données (colonnes id,x,y,reward,is_depot,zone).
    La 1re ligne de données est le dépôt (indice 0, reward = 0)."""
    data = np.genfromtxt(chemin, delimiter=",", skip_header=1,
                         usecols=(1, 2, 3), dtype=float)
    coords = data[:, 0:2]
    priorites = data[:, 2].copy()
    priorites[0] = 0
    return coords, priorites


def charger_instance(n=None):
    """n = None -> instance de l'énoncé (10 clients) ;
    n = 100, 250, 500 ou 1000 -> donnees/drones_{n}_clients.csv."""
    if n is None:
        return instance_exemple()
    return lire_donnees(os.path.join(DOSSIER_DONNEES, f"drones_{n}_clients.csv"))


# ---------------------------------------------------------------- calculs

def calculer_distances(coords):
    """Matrice D (N+1)x(N+1) des distances euclidiennes."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def distance_tournee(solution, D):
    """Longueur de la tournée 0 -> solution -> 0."""
    tour = [0] + list(solution) + [0]
    return sum(D[a, b] for a, b in zip(tour[:-1], tour[1:]))


def fonction_objectif(solution, priorites):
    """Valeur totale P(T) des clients livrés."""
    return sum(priorites[i] for i in solution)


# ---------------------------------------------------------------- Q4 : espace de recherche

def taille_espace_recherche(N):
    """|E| = somme pour k = 0..N de N!/(N-k)!  (sous-ensembles ORDONNÉS de clients).
    Calcul exact en entiers Python (pas de dépassement). Vaut floor(e * N!)."""
    total, terme = 1, 1               # k = 0 : la tournée vide
    for k in range(1, N + 1):
        terme *= N - k + 1            # N!/(N-k)! = N (N-1) ... (N-k+1)
        total += terme
    return total


def enumerer_realisables(D, priorites, B, n_max=12):
    """Parcours exhaustif (en profondeur) des solutions RÉALISABLES (D(T) <= B).
    Élagage : ajouter un client c après `dernier` allonge la tournée de
    d(dernier,c) + d(c,0) - d(dernier,0) >= 0 (inégalité triangulaire), donc si
    un début de tournée est déjà irréalisable, toutes ses suites le sont aussi.
    Retourne (nombre de solutions réalisables par taille k, solution optimale)."""
    N = D.shape[0] - 1
    if N > n_max:
        raise ValueError(f"Énumération limitée à {n_max} clients")
    Dl, p = D.tolist(), list(priorites)
    par_k = [0] * (N + 1)
    meilleur = {"gain": 0.0, "distance": 0.0, "solution": []}
    sol, visite = [], [False] * (N + 1)

    def explorer(dernier, chemin, gain):
        par_k[len(sol)] += 1
        L = chemin + Dl[dernier][0]                       # on referme la tournée
        if gain > meilleur["gain"] or (gain == meilleur["gain"] and L < meilleur["distance"]):
            meilleur.update(gain=gain, distance=L, solution=list(sol))
        for c in range(1, N + 1):
            if not visite[c] and chemin + Dl[dernier][c] + Dl[c][0] <= B:
                visite[c] = True
                sol.append(c)
                explorer(c, chemin + Dl[dernier][c], gain + p[c])
                sol.pop()
                visite[c] = False

    explorer(0, 0.0, 0.0)
    return par_k, meilleur


# ---------------------------------------------------------------- Q5 : représentation
# Une solution = liste Python des clients visités, dans l'ordre, SANS le dépôt.
#   solution = [3, 5, 2, 8]   ->   tournée 0 -> 3 -> 5 -> 2 -> 8 -> 0

def tour_complet(solution):
    """Ajoute le dépôt au début et à la fin."""
    return [0] + list(solution) + [0]


def est_valide(solution, N):
    """Invariants de la représentation : entiers de 1 à N, pas de dépôt, pas de doublon."""
    return (all(isinstance(i, (int, np.integer)) and 1 <= i <= N for i in solution)
            and len(set(solution)) == len(solution))


def clients_non_visites(solution, N):
    """Clients absents de la liste (ils ne sont pas livrés)."""
    dedans = set(solution)
    return [i for i in range(1, N + 1) if i not in dedans]


# ---------------------------------------------------------------- Q6 : objectif pénalisé

def depassement(longueur, B):
    """Excès d'autonomie max(0, D - B)."""
    return max(0.0, longueur - B)


def est_realisable(solution, D, B):
    return distance_tournee(solution, D) <= B + 1e-9


def lambda_par_defaut(priorites):
    """Pénalité par unité de distance en trop : une unité de dépassement coûte
    autant que le client le plus précieux, donc dépasser B ne « paie » jamais."""
    return float(np.max(priorites))


def epsilon_par_defaut(D, priorites):
    """Petit poids sur la distance pour départager deux solutions de même gain
    (la plus courte gagne). Choisi pour que eps * D(T) reste < 1/2 sur toute
    tournée : il ne peut jamais l'emporter sur une différence de priorité."""
    N = D.shape[0] - 1
    return 0.5 / ((N + 1) * float(D.max()))


def valeur_penalisee(gain, longueur, B, lam, eps=0.0):
    """f = P - lambda * max(0, D - B) - eps * D   (calcul à partir de P et D)."""
    return gain - lam * np.maximum(0.0, longueur - B) - eps * longueur


def fonction_objectif_penalisee(solution, priorites, D, B, lam, eps=0.0):
    """Fonction objectif de la Q6, à MAXIMISER. Égale à P(S) (à eps près) si la
    solution est réalisable, et pénalisée proportionnellement au dépassement sinon."""
    return valeur_penalisee(fonction_objectif(solution, priorites),
                            distance_tournee(solution, D), B, lam, eps)


# ---------------------------------------------------------------- affichage

def afficher_instance(coords, priorites, titre="Instance", ax=None, etiquettes=None):
    """Nuage de points : dépôt (étoile rouge) et clients (couleur = priorité)."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    if etiquettes is None:
        etiquettes = len(coords) <= 30
    sc = ax.scatter(coords[1:, 0], coords[1:, 1], c=priorites[1:], s=40,
                    cmap="viridis", edgecolors="none", zorder=2)
    ax.scatter(*coords[0], marker="*", s=300, c="red", edgecolors="black",
               zorder=4, label="Dépôt")
    if etiquettes:
        for i in range(1, len(coords)):
            ax.annotate(str(i), coords[i], xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.figure.colorbar(sc, ax=ax, label="Priorité", shrink=0.8)
    ax.set_title(titre)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.25, 1))
    return ax


def afficher_tournee(coords, priorites, tournees, titre="Tournées", ax=None,
                     fichier=None, etiquettes=None):
    """Trace une ou plusieurs tournées (une couleur par tournée).
    `tournees` : liste de tournées (chacune = liste de clients sans le dépôt)
    ou directement une seule tournée (liste d'entiers)."""
    import matplotlib.pyplot as plt
    if tournees and isinstance(tournees[0], (int, np.integer)):
        tournees = [tournees]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    if etiquettes is None:
        etiquettes = len(coords) <= 30

    # clients non servis en gris, servis en couleur par tournée
    servis = {i for t in tournees for i in t}
    reste = [i for i in range(1, len(coords)) if i not in servis]
    if reste:
        ax.scatter(coords[reste, 0], coords[reste, 1], c="lightgray", s=14,
                   zorder=1, label="Non servis")

    cmap = plt.get_cmap("tab10" if len(tournees) <= 10 else "tab20")
    for k, t in enumerate(tournees):
        tour = [0] + list(t) + [0]
        pts = coords[tour]
        couleur = cmap(k % cmap.N)
        ax.plot(pts[:, 0], pts[:, 1], "-", color=couleur, lw=1.3, alpha=0.9, zorder=2)
        ax.scatter(coords[list(t), 0], coords[list(t), 1], color=couleur, s=20, zorder=3,
                   label=f"Tournée {k + 1} (gain {fonction_objectif(t, priorites):.0f})")
    ax.scatter(*coords[0], marker="*", s=300, c="red", edgecolors="black",
               zorder=4, label="Dépôt")
    if etiquettes:
        for i in range(1, len(coords)):
            ax.annotate(str(i), coords[i], xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_title(titre)
    ax.set_aspect("equal")
    # légende à droite du graphique pour ne pas masquer les points
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7,
              ncol=1 if len(tournees) <= 20 else 2)
    if fichier:
        ax.figure.savefig(fichier, dpi=130, bbox_inches="tight")
    return ax
