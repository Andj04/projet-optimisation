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
| `python recherche_locale.py` | Descente (1re et meilleure amélioration) comparée aux gloutons |
| `python recuit_simule.py` | Recuit simulé comparé aux gloutons et à la descente |
| `python genetique.py` | Algorithme génétique (exemple OX du sujet, 10 graines) |
| `python genetique_hybride.py` | Méthode hybride (Q28-Q29) : génétique partiel seul puis hybridé, sur 10, 100 et 1000 clients |
| `python comparaison.py` | Q26 : toutes les méthodes sur toutes les instances (10 graines), enregistré dans `tableaux/q26_resultats.csv` |
| `python comparaison.py 100 500` | Tableau comparatif sur les seules instances indiquées |
| `streamlit run app.py` | Ouvre l'interface de visualisation |

## Organisation
```
donnees/              instances CSV (100, 250, 500 et 1000 clients)
outils.py             données, distances, objectif ; Q4 espace de recherche, Q5 représentation, Q6 objectif pénalisé
glouton.py            méthodes constructives (stratégie 1 : p/d, stratégie 2 : gain marginal)
recherche_locale.py   Q7-Q11 : opérateurs, générateur de voisins, descente, solution initiale
recuit_simule.py      Q12-Q15 : voisin aléatoire, recuit simulé, balayage des paramètres, comparaison
genetique.py          Q16-Q25 : décodeur, population, tournoi, croisement OX, mutation, élitisme, AG complet
genetique_hybride.py  Q28-Q29 : méthode hybride (permutation partielle, population gloutonne,
                      croisement « communs », mutation par les 4 opérateurs, recherche locale)
reglages.py           Q14, Q25 : comparer plusieurs réglages de paramètres (mêmes graines)
comparaison.py        Q26 : exécution de toutes les méthodes dans les mêmes conditions, indicateurs
app.py                interface Streamlit (navigation en haut : Accueil, Méthodes, Analyse)
ui_reglages.py        section « Comparer des réglages » (pages recuit et génétique)
visualisation.py      style des graphiques, composants communs (en-tête, indicateurs) et cartes
pages_app/            Accueil ; une page par algorithme : gloutons (Q1-Q3), recherche locale
                      (Q4-Q11), recuit simulé (Q12-Q15), algorithme génétique (Q16-Q25),
                      méthode hybride (Q28-Q29) ; Présentation (diaporama partiel / hybride) ;
                      Comparer sur une instance (Q26) ; Bilan toutes instances (Q26-Q27)
.streamlit/           thème de l'interface (couleurs, police)
assets/               logo
tableaux/             résultats précalculés de la Q26 (lus par l'Accueil et le Bilan)
```
