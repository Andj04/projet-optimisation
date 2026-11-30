# Optimisation d'une mission de livraison par drone

Un drone part du dépôt et choisit les clients à livrer pour maximiser la valeur totale des livraisons, sans dépasser son autonomie B. C'est une variante de l'Orienteering Problem.

## Installation
```
pip install -r requirements.txt
```

## Lancer
| Commande | Rôle |
|---|---|
| `python glouton.py` | Stratégies gloutonnes 1 et 2 sur l'instance de l'énoncé (10 clients, B = 180) |
| `python comparaison.py` | Compare les méthodes sur les instances de 100 à 1000 clients (B = 2400) |
| `streamlit run app.py` | Ouvre l'interface de visualisation |

## Organisation
```
donnees/              instances CSV (100, 250, 500 et 1000 clients)
outils.py             lecture des données, distances, objectif, affichage
glouton.py            méthodes constructives (stratégie 1 : p/d, stratégie 2 : gain marginal)
recherche_locale.py   descente (à faire)
recuit_simule.py      recuit simulé (à faire)
genetique.py          algorithme génétique (à faire)
comparaison.py        tableau comparatif
app.py                interface Streamlit
```
