# Results summary (generated)

Minimal depth L at which the sweeps + Newton polish reach an exact decomposition (‖W−U‖_F < 1e-12),
the rank of the 64×16L reduced Jacobian there (64 = regular), and the certified decomposition (depth, symmetry used, Krawczyk box radius).

| gate | layout | L exact | rank/64 (plain) | certified at | sym | extra dims | Krawczyk r |
|---|---|---|---|---|---|---|---|
| Toffoli | chain01 | 6 | 56/64 | L=6 | Z0 | 20 | 1e-10 |
| Toffoli | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| Toffoli | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| Toffoli | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| Toffoli | barenco | 5 | 50/64 | L=5 | Z0X2 | 6 | 1e-10 |
| CCZ | chain01 | 6 | 58/64 | L=6 | Z0 | 20 | 1e-10 |
| CCZ | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| CCZ | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| CCZ | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| CCZ | barenco | 5 | 50/64 | L=5 | Z0Z2 | 6 | 1e-10 |
| CCS | chain01 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| CCS | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| CCS | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| CCS | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| CCS | barenco | 5 | 50/64 | L=5 | Z0Z2 | 6 | 1e-10 |
| CCH | chain01 | 6 | 57/64 | L=6 | Z0 | 20 | 1e-10 |
| CCH | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| CCH | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| CCH | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| CCH | barenco | 5 | 50/64 | not certified | - | - | - |
| CCRx(pi/3) | chain01 | 6 | 58/64 | L=6 | Z0 | 20 | 1e-10 |
| CCRx(pi/3) | chain12 | 5 | 49/64 | L=6 | Z0 | 20 | 1e-10 |
| CCRx(pi/3) | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| CCRx(pi/3) | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| CCRx(pi/3) | barenco | 5 | 49/64 | L=5 | Z0X2 | 6 | 1e-10 |
| Deutsch(pi/3) | chain01 | 6 | 58/64 | L=6 | Z0 | 20 | 1e-10 |
| Deutsch(pi/3) | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| Deutsch(pi/3) | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| Deutsch(pi/3) | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| Deutsch(pi/3) | barenco | 5 | 52/64 | L=5 | Z0X2 | 6 | 1e-10 |
| Fredkin | chain01 | 6 | 58/64 | L=6 | Z0 | 20 | 1e-10 |
| Fredkin | chain12 | 6 | 52/64 | L=6 | Z0 | 20 | 1e-10 |
| Fredkin | tri | 5 | 52/64 | L=5 | Z0 | 10 | 1e-10 |
| Fredkin | tri_rev | 6 | 57/64 | L=6 | Z0 | 16 | 1e-10 |
| Fredkin | barenco | 5 | 52/64 | not certified | - | - | - |
| Peres | chain01 | 6 | 56/64 | L=6 | Z0 | 20 | 1e-10 |
| Peres | chain12 | 5 | 45/64 | L=6 | Z0 | 20 | 1e-10 |
| Peres | tri | 5 | 50/64 | L=5 | Z0 | 10 | 1e-10 |
| Peres | tri_rev | 5 | 50/64 | L=5 | X2 | 10 | 1e-10 |
| Peres | barenco | 5 | 52/64 | L=5 | Z0X2 | 6 | 1e-10 |
| Margolus | chain01 | 4 | 43/64 | not certified | - | - | - |
| Margolus | chain12 | 3 | 34/64 | not certified | - | - | - |
| Margolus | tri | 5 | 49/64 | L=6 | Z0 | 14 | 1e-10 |
| Margolus | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| Margolus | barenco | 5 | 50/64 | not certified | - | - | - |
| RCCX | chain01 | 4 | 43/64 | not certified | - | - | - |
| RCCX | chain12 | 3 | 34/64 | not certified | - | - | - |
| RCCX | tri | 5 | 50/64 | L=6 | Z0 | 14 | 1e-10 |
| RCCX | tri_rev | 5 | 50/64 | L=5 | Z1 | 10 | 1e-10 |
| RCCX | barenco | 5 | 49/64 | not certified | - | - | - |
| random | chain01 | 6 | 64/64 | L=6 | none (regular) | 12 | 1e-10 |
| random | chain12 | 6 | 64/64 | L=6 | none (regular) | 12 | 1e-10 |
| random | tri | 6 | 64/64 | L=6 | none (regular) | 12 | 1e-09 |
| random | tri_rev | 6 | 64/64 | L=6 | none (regular) | 12 | 1e-10 |
| random | barenco | - | - | not certified | - | - | - |

Layouts: chain01 = (0,1),(1,2),(0,1),… ; chain12 = (1,2),(0,1),… ; tri = (0,1),(1,2),(0,2),… ; tri_rev = (0,1),(0,2),(1,2),… ; barenco = (1,2),(0,1),(1,2),(0,1),(0,2).
`extra dims` = dimension of the continuous family of genuinely different solutions (beyond gauge) through the certified point.

See `invariants.md` for the per-block Weyl-chamber coordinates of every exact circuit.

Caveat on `extra dims`: the gauge count only includes relative phases and single-qubit unitaries on the qubit shared by consecutive blocks. When a block commutes with some local unitary (e.g. a CNOT with Z on its control), that local can also be passed through the block, which shows up as "extra" directions although it does not change the local-invariant classes of the blocks.

## Not certified

* Margolus and RCCX at 3 blocks ((1,2),(0,1),(1,2)) and 4 blocks (chain01): exact, but singular inside every single-Pauli or two-Pauli symmetric family tested (ranks 26–31 of 32). Both gates only commute with Z0 and Z1.
* The Barenco order for CCH, Fredkin, Margolus, RCCX: exact at 5 but singular in the available symmetric families.
