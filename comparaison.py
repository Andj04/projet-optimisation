import time
from outils import (TAILLES, charger_instance, calculer_distances,
                    distance_tournee, fonction_objectif)
from glouton import (glouton_strategie1, glouton_strategie2,
                     glouton_multi_tournees, glouton_multi_tournees_s2)

VALEURS_B = [1800, 2400, 3000, 3600]   # budgets conseillés par donnees/README.txt


def verifier(tournees, D, B, n_clients):
    """Pas de client répété, tournées <= B, clients valides."""
    tous = [i for t in tournees for i in t]
    assert len(tous) == len(set(tous)), "client répété"
    assert all(1 <= i <= n_clients for i in tous), "client invalide"
    assert all(distance_tournee(t, D) <= B + 1e-6 for t in tournees), "B dépassé"


if __name__ == "__main__":
    en_tete = (f"{'Instance':>8} {'B':>5} {'Strat.':>6} | {'1 tournée':^24} | "
               f"{'Tout servir':^34}")
    sous = (f"{'':>8} {'':>5} {'':>6} | {'gain':>7} {'dist':>8} {'clients':>7} | "
            f"{'tournées':>8} {'dist tot.':>10} {'non servis':>10} {'temps(s)':>8}")
    print(en_tete)
    print(sous)

    for n in TAILLES:
        coords, p = charger_instance(n)
        D = calculer_distances(coords)
        print("-" * len(sous))

        for B, (nom, une, multi) in [(B, m) for B in VALEURS_B for m in [
            ("S1", glouton_strategie1, glouton_multi_tournees),
            ("S2", glouton_strategie2, glouton_multi_tournees_s2),
        ]]:
            # Cas 1 : une seule tournée (problème d'orienteering)
            sol = une(D, p, B)
            verifier([sol], D, B, n)

            # Cas 2 : servir tous les clients en plusieurs tournées
            t0 = time.perf_counter()
            tournees, non_servis = multi(D, p, B)
            temps = time.perf_counter() - t0
            verifier(tournees, D, B, n)
            dist_tot = sum(distance_tournee(t, D) for t in tournees)

            print(f"{n:>8} {B:>5} {nom:>6} |{fonction_objectif(sol, p):>7.0f} "
                  f"{distance_tournee(sol, D):>8.1f} {len(sol):>7} | "
                  f"{len(tournees):>8} {dist_tot:>10.1f} {len(non_servis):>10} "
                  f"{temps:>8.2f}")
