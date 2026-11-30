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
