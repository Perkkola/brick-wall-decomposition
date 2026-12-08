# Analytical route: algebraic structure of the brick-wall equations

Complements `../brickwall/` (numerical pipeline).  Everything here concerns the
3-qubit line ansatz  U = G_5 G_4 G_3 G_2 G_1 G_0  with blocks on
(0,1),(1,2),(0,1),(1,2),(0,1),(1,2), the square case (64 equations, 64 free
parameters after the gauge).

| file | purpose |
|---|---|
| `complex_system.py` | complexification (blocks in GL(4,C)), the 32-dimensional complex gauge group, an affine slice with 16 representatives per orbit (`canonicalize`), the real structure `sigma` whose fixed orbits are the unitary solutions, gauge-invariant block invariants |
| `homotopy.py` | gauge-free parameter-homotopy path tracker (RK4 predictor, minimum-norm Newton corrector on all 96 entries) |
| `monodromy.py` | monodromy solver: loops in the parameter space of complex 8x8 matrices, collects all solutions over a base point until no loop finds a new one; resumable (`results/monodromy_state.npz`) |
| `analysis.py` | post-processing: solution count, real solutions via `sigma`, monodromy (Galois) group with sympy, cross-check with the real pipeline |
| `family_dimension.py` | true gauge dimension (interface + commuting-local moves) and dimension of the exact solution families at the known gates |
| `family_check.py` | integrability test of the family directions, analytic form of the Toffoli family |
| `to_toffoli.py`, `fiber_at_toffoli.py` | continuation of the decompositions of a random unitary toward the Toffoli gate (real solutions only / the whole complex solution set) |
| `group_loops.py` | complete monodromy permutations (tight retries, backward tracking), `results/group_perms.npz` |
| `blocks.py` | block systems of the monodromy group (Atkinson closure), imprimitivity chain with within-block Jordan test |
| `local_monodromy.py`, `local_monodromy_zoom.py` | local monodromy around the branch points nearest to the base point (small loops in a random complex line; decides the wreath product) |
| `fiber_post.py`, `fiber_scaling.py` | post-processing of the Toffoli continuation: threshold histograms, gauge-robust dimension per orbit from the delta-scaling of the singular values |
| `toffoli_isolated.py` | the orbits with no linearly shrinking singular value (`lin == 0`) continued to the Toffoli gate itself and projected onto its fiber: rank of the Jacobian there, component dimension, unitarity, real-pipeline rank and Krawczyk attempt; `all` mode sweeps every orbit to delta = 1e-5 |
| `REPORT.md` | findings (final 2026-11-28) |

Run order: `uv run python -I analytic/monodromy.py` (long), then `group_loops.py 4`,
`analysis.py`, `blocks.py all`, `local_monodromy.py 1e-2`, `local_monodromy_zoom.py`,
`fiber_at_toffoli.py`, `fiber_post.py`, `fiber_scaling.py`, `toffoli_isolated.py` (then
`toffoli_isolated.py all`, ~40 min, and `toffoli_isolated.py` again to merge the sweep into its json);
`family_dimension.py` and `family_check.py` are independent. Every result is in `results/`; the dated status
sections below record what was run when.

## Status (2026-11-25, laptop closed mid-run)

* `monodromy.py` was stopped at a clean checkpoint after loop 14: 9124
  gauge orbits, 147 real, lower bound 12 809 via the sigma-pairing argument
  (`results/monodromy_partial.json`, `results/monodromy_run.log`). Resume with
  `uv run python -I analytic/monodromy.py >> analytic/results/monodromy_run.log 2>&1`
  (it reads `results/monodromy_state.npz`). Resumed 2026-11-26 with the loop
  rewritten: the set is closed under sigma after every loop (free conjugate
  partners), only never-tracked solutions plus a random sample of 500 are
  tracked per loop ("batch" phase), and after 3 quiet batch loops every
  solution is tracked ("full" phase) until 2 quiet full loops, which also
  yields the complete permutations for the group analysis. The loop-14
  checkpoint is kept as `results/monodromy_state_loop14.npz`.
* Not yet run: `analysis.py` (group, real count, cross-check) and
  `fiber_at_toffoli.py`; both need the completed state.
* `REPORT.md` has partial numbers in section 2 and a preliminary assessment in
  section 5. Nothing is committed to git.

### 2026-11-26 evening: count complete, analyses pending

The count converged at **15 552** orbits (loop 88, two quiet full loops).
Stopped before the laptop closed, in this order of resumption (each is
idempotent / resumable; run them one at a time, they share the 6 cores):

1. `uv run python -I analytic/analysis.py` (~5-15 min: real count, orbit
   separation, 40-restart sweeps cross-check, Jordan test on whatever
   complete permutations exist) -> `results/monodromy_summary.json`.
2. `uv run python -I analytic/fiber_at_toffoli.py` (~2 h, checkpoints every
   600 solutions in `results/fiber_partial.npz`) -> `results/fiber_at_toffoli.json`.
3. `uv run python -I analytic/group_loops.py 3` (~1 h per loop, saves each
   loop to `results/group_perms.npz`), then rerun `analysis.py` for the group.
4. Fill REPORT.md sections 2, 3 and 5 from those outputs.

### 2026-11-27: analysis done, group loops running

* `analysis.py` on the final set: 260 real orbits, sigma-closed, orbit
  separation 9.4e-3, one component over all 88 loops, all 11 sweeps solutions
  in the set (`results/monodromy_summary.json`). 15 552 = 2^6 * 3^5.
* `fiber_at_toffoli.py` is not stuck, only slow: a few paths per chunk hit the
  tracker's step limit near the singular locus. Step budgets are now capped
  (4000 per segment) and the first chunk takes a few minutes. Run it after the
  group chain; it checkpoints every 600 solutions.
* `group_loops.py`: fixed the backward loop (it must start at p0:
  p0 -> p2 -> p1 -> p0), capped step budgets (6000 default, 40000 tight).
  Running as `group_loops.py 3; analysis.py; blocks.py 300`
  (logs `results/group_loops.log`, `analysis_final.log`, `blocks.log`).
* `blocks.py` (new): minimal block systems by Atkinson's closure and the
  imprimitivity chain; self-test with `blocks.py test`.

### 2026-11-28: group determined, fiber run and local-monodromy test

* Tracker: `homotopy._minnorm` now solves the minimum-norm step by QR of J^H
  (the Gram solve squared the conditioning and caused the ~4 % path
  failures). All previously failing paths complete with it.
* `group_loops.py 4` (QR tracker, ~2 h per loop): loops 1 and 3 complete,
  2 and 4 with 2 and 3 unresolved paths; no new orbits
  (`results/group_perms.npz`, `results/group_loops.log`; the old Gram-solver
  result is `results/group_perms_gramsolver.npz`).
* `analysis.py` + `blocks.py all` (`results/analysis_final.log`,
  `results/blocks.log`): transitive, exactly one block system (two blocks of
  7776 = the sign of prod det G_k / sqrt det U), within a block primitive with
  a long prime cycle -> S_7776 on each block; block-preserving words have
  different cycle types on the two blocks (stabiliser contains A x A).
* `local_monodromy.py r1 r2 ...`: tracks every orbit around a small circle
  p0 + r e^{i theta} V in a random complex line; the permutation is the local
  monodromy of the enclosed branch points and decides S_7776 wr S_2 versus its
  index-2 subgroup (`results/local_monodromy.json`, `.log`).
* `fiber_at_toffoli.py` full run (resumable, `results/fiber_partial.npz`).
* Scratch checks (not in the repo): the determinant-sign classes are 7776 /
  7776 to 1e-13 and agree with the Atkinson block; every single block's
  invariants separate all 15 552 orbits (no tower).
* Local monodromy result: the loop of radius 0.01 about p0 encloses ~38
  simple folds (36 transpositions + one 3-cycle, even by chance); the zoom
  (`local_monodromy_zoom.py`, 75 orbits, seconds per loop) found three odd
  sub-loops and split the 3-cycle into single transpositions. Hence
  **G = S_7776 wr S_2**, the full wreath product.
* `fiber_at_toffoli.py` full run (2 h): arrived 15 551 / 15 551 / 15 521 at
  delta = 0.1 / 0.01 / 0.001, unitary 294 / 448 / 540, max block norm 14.6.
  `fiber_post.py` (threshold histograms) and `fiber_scaling.py` (gauge-robust
  dimension per orbit from the delta-scaling of the singular values; writes
  `results/fiber_scaling.npz/.json`): linear dimension 7 for 45 % of the
  orbits, then 9, 8, 12, 6; the 74 Z0-symmetric unitary orbits mostly go to
  the 12-dimensional family, the unsymmetric unitary ones to 6-7-dimensional
  components. REPORT.md sections 2, 3 and 5 are final.

### 2026-11-30: isolated Toffoli circuits ruled out

* `toffoli_isolated.py` (`results/toffoli_isolated.json`, `.log`, 1 min):
  the 793 `lin == 0` orbits (70 unitary), 16 controls and the 31 lost paths
  continued to delta = 1e-4, 1e-5, 1e-6 and projected onto the Toffoli fiber
  (truncated-SVD Gauss-Newton; `homotopy.track` got a `final_newton=False`
  switch because its full-rank corrector is undefined at the singular
  endpoint). None is regular: s64/s1 <= 2e-16 at the gate for every arrival,
  component dimensions 6 / 7 / 8 / 12 beyond gauge, the smallest singular
  value shrinks by exactly 0.1 per decade below delta = 1e-4 (the `lin == 0`
  signature was pre-asymptotic). All 70 unitary candidates give unitary
  circuits on 6-12-dimensional real families (real-pipeline rank 58-52 of
  64), none certifiable without symmetry. The non-unitary ones and the lost
  paths land on the same components or on the boundary (a singular block).
  `toffoli_isolated.py all` (7 min, `results/toffoli_isolated_all.npz`)
  sweeps every arrived orbit to delta = 1e-5: largest s64/s1 there 1.3e-6,
  ratio 0.1 per decade for 99 %, 576 unitary orbits all on 5-12-dimensional
  components, 1116 boundary orbits. REPORT.md section 3 has the write-up.
