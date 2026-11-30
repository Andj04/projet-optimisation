JEU DE DONNEES — OPTIMISATION DE LIVRAISONS PAR DRONES
======================================================

Contenu
-------
- drones_100_clients.csv
- drones_250_clients.csv
- drones_500_clients.csv
- drones_1000_clients.csv

Chaque fichier contient un dépôt et n clients. Les instances sont générées
avec une graine fixe (reproductibilité), dans un carré de 1000 x 1000 unités.
Les clients sont répartis en cinq zones denses, avec un bruit uniforme pour
éviter une géométrie trop régulière.

Colonnes
--------
id       : DEPOT ou identifiant client (C0001, ...)
x, y     : coordonnées cartésiennes
reward   : valeur/priorité de livraison (entier positif pour les clients,
           zéro pour le dépôt)
is_depot : 1 pour le dépôt, 0 pour un client
zone     : zone synthétique Z1..Z5 (vide pour le dépôt)

Modèle conseillé
----------------
- Départ et retour obligatoires au DEPOT.
- Chaque client est visité au plus une fois.
- Objectif : maximiser la somme des rewards des clients visités.
- Contrainte : longueur totale de la tournée <= B.
- Distance : euclidienne, d(i,j) = sqrt((x_i-x_j)^2 + (y_i-y_j)^2).
- Budget conseillé : B = 2400 unités pour les quatre tailles.

Important : le budget identique permet de comparer l'effet de la taille
de l'instance dans une même aire géographique. Si le problème est trop
facile/difficile pour un algorithme, tester aussi B = 1800, 3000 et 3600.

Protocole expérimental
----------------------
1. Comparer les méthodes sur les mêmes fichiers et le même budget.
2. Exécuter chaque méthode stochastique au moins 20 fois avec des graines
   différentes, mais conserver les mêmes graines entre méthodes.
3. Rapporter : meilleure valeur, moyenne, écart-type, distance, nombre de
   clients servis, taux de faisabilité et temps d'exécution.
4. Vérifier systématiquement que le dépôt est le premier et dernier sommet,
   qu'aucun client n'est répété et que la distance respecte B.
5. Pour une comparaison équitable, imposer un même budget de calcul
   (par exemple 2 secondes pour 100/250 clients, 5 secondes pour 500,
   10 secondes pour 1000) ou un même nombre d'évaluations.

Conseil de validation
---------------------
Utiliser 100 clients pour déboguer, 250 pour les premiers tests comparatifs,
500 pour la validation principale et 1000 pour tester la robustesse et
l'évolutivité. Ajouter ensuite des instances générées avec d'autres graines.
