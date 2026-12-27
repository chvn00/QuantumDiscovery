# Search from known circuits (plan written on 27 December 2026, after the first IBM run and before this simulation)

Reason: on the processor the HEA won in XXZ, and the criterion of the search already preferred it. The random initial population did not reach that structure.

- Single change: the initial population holds the HEA of depth 0, 1 and 2 and the Ising ansatz of depth 1 and 2, with ten starts of the angles each, plus 10 random circuits. The ten starts are charged as ten evaluations: 50 + 10 = 60, and 17 generations remain. Total 400, as before.
- Arms: nominal, with feedback, and oracle, with the same 20 devices and 3 Hamiltonians.
- Primary outcome: feedback from known circuits minus feedback from random ones, and minus HEA, by Hamiltonian. Paired by device, 95 % bootstrap, Wilcoxon with Holm over the 6 comparisons.
- Secondary: feedback minus nominal, both from known circuits; final circuits that descend from a known circuit or that are one of them without changes.
- It is an analysis made after the main data and is presented so in the article, whatever the result.
