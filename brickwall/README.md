# Brick-wall decomposition of 3-qubit unitaries — numerical pipeline

Decompose a target `U ∈ U(8)` as a product of `L` arbitrary two-qubit unitaries
(`U = G_{L-1} ⋯ G_1 G_0`, each `G_k` acting on a qubit pair given by a *layout*),
find the solution numerically, and then *prove* that an exact solution exists
next to it.

| file | method |
|---|---|
| `ansatz.py` | layouts (nearest-neighbour chain, all-to-all triangle, Barenco order), embedding of 4×4 blocks into 8×8, circuit product, Pauli basis of the block generators |
| `gates.py` | target gate library (Toffoli, CCZ, CCS, CCH, CCRx, Deutsch, Fredkin, Peres, Margolus, RCCX) with float matrices **and** rigorous interval enclosures |
| `sweeps.py` | alternating optimisation: each block is replaced by the polar factor of its environment (closed-form optimum of `|tr(U†W)|`), random restarts |
| `newton_polish.py` | Gauss–Newton on `W(h) − U = 0` with the retraction `G_k ← G_k exp(i Σ h_j B_j)`; min-norm least-squares step; quadratic convergence to machine precision at regular solutions |
| `gauge_fix.py` | gauge analysis (relative phases + single-qubit unitaries on shared qubits, dimension `4L−4`), structural gauge fixing, rank test for regular vs. singular solutions, selection of 64 free coordinates for a square system |
| `interval.py` | small rigorous interval arithmetic (outward rounding via `nextafter`) on numpy arrays, real and complex |
| `krawczyk.py` | Krawczyk existence/uniqueness test on the square 64×64 reduced system; exact unitarity is guaranteed by writing blocks as `polar(Ĝ_k)·exp(iH_k)` with rigorous series remainders |
| `run_known_gates.py` | driver: all gates × layouts × depths, plain and symmetry-reduced passes; writes `results/` |
| `patterns.py` | enumerate solutions of a symmetry family, descend to and pin exact rational Weyl coordinates (`results/PATTERNS.md`, `results/circuits_nice/`) |
| `pattern_tests.py` | structural tests (equal controlled angles, equal free blocks) on every solution of a family (`results/pattern_tests.json`) |
| `analyze_circuits.py` | gauge-invariant per-block summary (Makhlin invariants, Weyl-chamber coordinates) of the solved circuits, for pattern finding |

Run everything (≈ minutes, uses several cores):

```bash
uv run python brickwall/run_known_gates.py
```

or a subset, e.g. `uv run python brickwall/run_known_gates.py Toffoli Fredkin`.

## The reduced equations and why the certificate is rigorous

`W` and `U` are unitary, so `M = W U†` is unitary. The 64 real equations
`Re M_ij = Im M_ij = 0 (i > j)` and `Im M_ii = 0` force `M` to be upper
triangular and unitary, hence diagonal with entries `±1`; the extra interval
check `Re M_ii > 0` on the Krawczyk box then gives `M = I`. These 64 functions
are local coordinates of `U(8)` near `I`, so a decomposition is a *regular*
solution iff the 64 × 16L reduced Jacobian has rank 64.

Parameter counting for 3 qubits: `16L` block parameters minus `4L − 4` gauge
parameters equals `dim U(8) = 64` exactly at `L = 5`.

## Singular solutions and symmetry reduction

Every known gate tested (Toffoli, CCZ, Fredkin, …) turns out to be a
*critical value* of the brick-wall product map: all numerical solutions have a
rank-deficient reduced Jacobian (clean 1e-16 gap in the singular values) at
every depth, so the plain Krawczyk test cannot apply. Random unitaries are
regular and certify directly.

The fix is to exploit the gate's symmetry. If `U` commutes with a single-qubit
Pauli `P_q`, we change to the local frame where `P_q = Z_q` (conjugating by H
or H·S†, done rigorously in interval arithmetic for the target) and restrict
every block touching qubit `q` to be block-diagonal in that qubit. Inside this
invariant family the circuit commutes with `Z_q` exactly, `M = W U†` is block
diagonal, only 32 (or 16 for two symmetric qubits) equations remain, and the
solutions are regular. The certificate then proves an exact decomposition of
the conjugated target, which maps back to one of `U` by conjugating each
block with the same locals (`ansatz.blocks_to_original_frame`). Sweeps keep
the structure because the per-block optimum of a block-diagonal block is the
polar factor of each diagonal sub-block.

## Interpreting `results/results.md`

* `exact` — Newton polish reached `‖W − U‖_F < 1e-12`.
* `rank`/`fiber`/`extra` — rank of the reduced Jacobian, dimension of the
  solution set through the point, and how much of it is *not* gauge (continuous
  families of genuinely different circuits, typically from symmetries of the
  target).
* `regular` — rank 64. Only regular solutions can be certified by Krawczyk; at
  a singular (fold-type) solution the driver moves on to `L + 1`.
* `sym` — the symmetry used for the reduced pass (`-` = plain pipeline).
* `Krawczyk r` — the box radius (in generator coordinates) in which an exact
  solution is proven to exist and be unique.
* `results/circuits/*.npz` — the certified/exact block unitaries (`Gs`, in the
  original frame), the layout, the target and the chosen free coordinates.
* `results/invariants.md` — output of `analyze_circuits.py`.

## Patterns

See `results/PATTERNS_SUMMARY.md`: every family contains exact rational circuits; doubly-controlled gates on
all-to-all layouts form a generalised Barenco family (one controlled-√U block, two equal controlled blocks, two equal
(1,2) blocks); Fredkin is rigid (two B gates, two CNOT-class, one C-√X-class); the relative-phase Toffolis are
M·CNOT·M with M in (π/4, c2, c3).

## Relation to the design discussion

The pinned claude.ai chat ("Unitary matrix decomposition with eigenvalue
diagonalization", Sep 23) fixed the ansatz and the method chain used here.

| discussion | this code |
|---|---|
| U = (I⊗A)(B⊗I)(I⊗C)(D⊗I)(I⊗E)(F⊗I), six U(4) blocks alternating on qubits (1,2) and (0,1), F⊗I applied first | layout `chain01` at L = 6, i.e. `[(0,1),(1,2),(0,1),(1,2),(0,1),(1,2)]`; other layouts and depths are a generalisation |
| gauge: a U(2) at each of the 5 interfaces, 96 − 20 = 76 ≥ 64 | `gauge_fix.gauge_tangent_vectors`: 4L − 4 directions (L − 1 phases + 3 SU(2) per shared qubit), verified to lie in the Jacobian null space |
| Procrustes sweep: G = Tr(R U† L), block = polar factor | `sweeps.environment` / `optimal_block` |
| Trotter guess from −i log U (only useful near exp(i(I⊗K + L⊗I))) | `sweeps.trotter_guess`; for a target with ε = 0.05 it starts at 1 − F ≈ 2e-6 vs 3e-6 from a random start, for Toffoli it starts at 1 − F ≈ 0.15 because 1.57 of the Pauli weight has three-qubit support |
| Newton: Σ_k P_k† δ_k P_k = −i log(W†U), 64 real equations in 96 unknowns, minimum-norm least squares | `newton_polish.newton_polish_log` (this form) and `newton_polish.newton_polish` (Gauss–Newton on the 128 real entries of W − U); both give the same iterates to rounding and converge to ‖W − U‖ ≈ 3e-15 |
| "fix the gauge so the root is isolated, then certify with Krawczyk" | `gauge_fix.fix_gauge` + `krawczyk.certify` |
| "the parameter count permits a root for an arbitrary U(8) but does not prove one" | confirmed numerically: random targets are reached at 6 blocks and certified; 5 blocks (80 − 16 = 64 parameters) do not reach them; at 6 blocks the solutions are regular but close to a fold (64th singular value ≈ 1e-3 at the sweep point), which is why sweeps plateau at 1 − F ≈ 1e-5 and Newton has to finish the job |

Not in the discussion: the observation that every known gate is a critical
value of the brick-wall map, and the Pauli-symmetry reduction that makes
Krawczyk applicable to them (see above).
