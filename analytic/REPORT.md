# The algebraic structure of the 6-block line decomposition

Status: numerical results on the complexified problem, rigorous only where stated.
Code: this folder; numerical pipeline and gate families: `../brickwall/`.

## 1. The square problem and its complexification

The line ansatz U = G_5 G_4 G_3 G_2 G_1 G_0 with G_k ∈ U(4) on (0,1),(1,2),(0,1),(1,2),(0,1),(1,2)
has 96 real parameters and a 32-dimensional gauge group: a U(2) at each of the 5 interfaces (20)
and an SU(2) for each pair of blocks on the same qubit separated by a block that does not touch
that qubit (qubit 0: blocks 0→2, 2→4; qubit 2: blocks 1→3, 3→5; 12).  So 96 − 32 = 64 = dim U(8):
the problem is square and a generic unitary has finitely many decompositions modulo gauge.
With L blocks on n qubits the count is 9L + 3n + 1 ≥ 4^n, i.e. L ≥ (4^n − 3n − 1)/9, which is the
Yu–Ying lower bound for two-qubit gates; at n = 3 it gives 6 with equality.

Over ℂ the unitarity constraints decouple (G and Ḡ become independent variables and Ḡ is
eliminated by Ḡ = (G^{-1})^T), so the complex solutions are the tuples G_k ∈ GL(4,ℂ) with
G_5⋯G_0 = U, modulo the complexified gauge group GL(2)^5 × SL(2)^4 (32 complex dimensions).
The unitary (real) solutions are the orbits fixed by the real structure σ(G) = (Ḡ^{-1})^T.
The number d of complex solutions of a generic U is an invariant of the ansatz (the degree of the
map (GL(4)^6 / gauge) → GL(8)); the number of real solutions depends on U, changes by ±2 at real
folds, and has the parity of d.

## 2. Computation

A polynomial gauge slice (M_0 = I, M_1 in companion form, (M_2)_{10} = 1 per block, 16
representatives per orbit) was implemented (`complex_system.canonicalize`) but is a bad chart for
path tracking: representatives blow up whenever the gauge element needed to stay on the slice
degenerates, and all Z_0-symmetric tuples lie on its bad locus.  Tracking is therefore done on all
96 entries with minimum-norm Newton steps (`homotopy.py`), exactly as the real Newton polish does,
and orbits are identified afterwards by three degree-0 invariants per block (complexified Makhlin
invariants tr(m)²/det, tr(m²)/det, tr(m)tr(m³)/det², m = U_B^T U_B).

Monodromy (`monodromy.py`): base point p0 = product of six Haar-random unitary blocks (a unitary
matrix, generic for the complex problem), loops p0 → p1 → p2 → p0 through generic complex
matrices, every solution reached is kept; stop after 5 loops without a new solution.

### Status: count complete (2026-11-26), monodromy group determined (2026-11-28)

**Result: 15 552 gauge orbits over a generic unitary target** (state in
`results/monodromy_state.npz`, log in `results/monodromy_run.log`). The run
had two phases. Loops 1-14 tracked every known solution around the triangle
p0 -> p1 -> p2 -> p0 (generic complex parameters, fresh p1, p2 each loop) and
were stopped at 9124. From loop 15 the set was closed under sigma after every
loop (the conjugate of a solution over a unitary p0 is a solution: +3685 at
once) and only never-tracked solutions plus a random sample of 500 were
tracked per loop; after three quiet batch loops, four full loops (every
solution tracked, ~50 min each) found 19 more and then nothing twice.
Counts per loop:

| loop | solutions | new | failed paths | time |
|---:|---:|---:|---:|---:|
| 1-7 | 2, 4, 8, 16, 32, 64, 127 | doubling | 0 | 4-39 s |
| 8 | 253 | 126 | 0 | 114 s |
| 9 | 498 | 245 | 2 | 337 s |
| 10 | 957 | 459 | 26 | 97 s (optimised tracker) |
| 11 | 1783 | 826 | 62 | 234 s |
| 12 | 3292 | 1509 | 81 | 329 s |
| 13 | 5751 | 2459 | 146 | 619 s |
| 14 | 9124 | 3373 | 380 | 1320 s |
| 15 (sigma closure, batch) | 13998 | 703 + 486 sigma | 191 of 4185 | 716 s |
| 16-30 | 15100 | 10-185 per loop | ~4 % | 100-380 s |
| 31-84 | 15533 | 0-20 per loop | ~4 % | ~120 s |
| 85-86 (full) | 15552 | 18, 1 | 541, 646 | ~2700 s |
| 87-88 (full) | 15552 | 0, 0 | 886, 738 | ~3500 s |

Growth ratio per loop: 2.0 (loops 1-6), 1.98, 1.97, 1.92, 1.86, 1.85, 1.75, 1.59.
No collisions (no two tracked solutions ever converged to the same orbit),
so every entry is a distinct gauge orbit. Failed paths (4 % at loop 14) are
tracker breakdowns near close encounters on the generic loop; they are not
lost, the solution is kept and retried on the next loop.

Findings on the final set (`results/monodromy_summary.json`, `analysis.py`):

* **15 552 distinct gauge orbits**, every one verified with residual
  <= 5.5e-13. The smallest relative distance between the invariant vectors
  of two orbits is 9.4e-3, four orders of magnitude above the matching
  tolerance 1e-6, so no orbit was merged or double-counted.
* **Closed under sigma, 260 real.** The set is closed under the real
  structure sigma (0 unmatched), as it must be over a unitary target, and
  contains 260 sigma-fixed orbits: the unitary decompositions of p0 up to
  gauge. Parity is consistent (15 552 and 260 both even).
* **Cross-check with the real pipeline.** 40 random restarts of the sweeps
  converged to 11 distinct unitary decompositions; all 11 are in the set and
  all are sigma-fixed. Random restarts therefore see about 4 % of the real
  fiber of a generic target, and the real pipeline and the complex count
  agree wherever they overlap.
* **Transitive.** The union of the 88 (partial) loop permutations joins all
  15 552 orbits into one component, so the monodromy group is transitive and
  the solution variety over the space of targets is irreducible.
* **15 552 = 2^6 x 3^5 = 2 x 6^5.** A degree of this form is what a tower of
  quadratic and cubic choices would produce, so the group test below was the
  decisive step: it shows that only the factor 2 is structural. Completeness
  of the count rests on two quiet full loops plus sigma-closure, not on a
  trace test; the four group loops below (every orbit tracked, no new orbit)
  add four more quiet full loops.
* Loop-14 snapshot for the record: 9124 orbits, 147 real, 3685 missing
  sigma-partners (`results/monodromy_partial.json`).

### The monodromy group: S_7776 wr S_2, blocks = sign of prod det G_k

**Tracker fix.** The ~4 % path failures of the counting run were a numerical
artefact, not a property of the paths. The minimum-norm predictor and Newton
steps were solved through the Gram matrix J J^H, which squares the
conditioning of the 64 x 96 Jacobian (s64/s1 has median 1.6e-3 over the
fiber and decays smoothly to ~1e-7 when a path passes a branch point).
`homotopy._minnorm` now uses a QR factorisation of J^H; with it every
previously failing path completes on its original segment and every
previously successful one reproduces its image. Retrying a failed path on a
different complex arc is not an option: the branch points are dense enough
that different arcs between the same endpoints give different images.

**Complete permutations** (`group_loops.py`, four loops p0 -> p1 -> p2 -> p0
with fresh generic p1, p2, ~2 h each, `results/group_perms.npz`,
`results/group_loops.log`). Loops 1 and 3 are complete (15 552 of 15 552
paths resolved after a tight retry of the 2-4 paths that collided), loops 2
and 4 have 2 and 3 paths that fail even with the tight tracker and with
backward tracking from the unreached targets. No loop produced a new orbit.

**Exactly one block system.** `blocks.py` computes, for every beta, the
smallest block containing orbits 0 and beta (Atkinson's closure, using the
two complete and the 92 partial permutations). Over all 15 551 values of
beta the closure has size 7776 or 15 552, never anything else: the group is
imprimitive with exactly one proper block system, two blocks of 7776.

**The blocks are the sign of the determinant product.** For every orbit,
prod_k det(G_k) / sqrt(det p0) is +1 or -1 to 1e-13 (7776 orbits each). The
product of the six determinants is gauge-invariant (the gauge elements and
their inverses cancel) and continuous along any path, and its square is
det U; so a loop swaps the two blocks exactly when det U winds an odd number
of times around 0. Generator 0 (loop 1) swaps the blocks, generator 1 (loop 3)
preserves them, as the quotient action S_2 on the two blocks requires.

**Inside a block the group is the full symmetric group S_7776.** Twelve
random words in the two generators that preserve the blocks, restricted to
the block of orbit 0, generate a primitive group (minimal block size 7776
over all 7775 pairs) that contains a cycle of prime length p with
N/2 < p <= N - 3; by Jordan's theorem it contains A_7776, and an odd word
makes it S_7776. Hence the block stabiliser H <= S_7776 x S_7776 projects
onto S_7776 on each block. Block-preserving words have different cycle types
on the two blocks (15 of 20 tested), so H is not the graph of an
automorphism; by Goursat's lemma H contains A_7776 x A_7776, and H is either
S x S or the subgroup of equal parities. Correspondingly the monodromy group
G is either the wreath product S_7776 wr S_2 or its index-2 subgroup
ker(swap * sign). Both complete loops lie in that subgroup (the swapping loop
is odd, the non-swapping one even), as two random elements of the wreath
product would with probability 1/4; more loops cannot settle this
efficiently.

**Decided by the local monodromy** (`local_monodromy.py`,
`results/local_monodromy.json`): a small loop p0 + r e^{i theta} V in a random
complex line through p0 does not wind det U, so it never swaps the blocks;
an odd permutation around such a loop therefore proves G = S_7776 wr S_2,
and its cycle structure is the local monodromy of the enclosed branch points
(a transposition for a simple fold). The loop of
radius 0.01 (direction V of unit Frobenius norm, 12-gon, every orbit tracked,
all 15 552 paths resolved, no collision, 44 min) moves 75 orbits: 36 disjoint
transpositions and one 3-cycle (two folds sharing a sheet), i.e. about 38
simple branch points inside a disc of area 3e-4, a density of order 10^5 per
unit area of the complex line. This is the quantitative form of "branch
points are dense". That loop is even by chance (38 folds); the zoom
(`local_monodromy_zoom.py`, which tracks only the 75 moved orbits around
sub-circles of the same disc) gives
odd permutations at once: the circle of radius 0.005 about p0 moves 13
transpositions and the 3-cycle (odd), and two of the four off-centre circles
of radius 0.0035 move 3 and 7 transpositions (odd). The 3-cycle splits at
radius 0.0025 into the single transposition (1238 12973), and no orbit moves
inside radius 0.00125: the enclosed branch points are simple folds, each a
transposition. An odd element that does not swap the blocks is not in the
index-2 subgroup, so

**G = S_7776 wr S_2**, the full wreath product, of order 2 (7776!)^2: the
largest group compatible with the determinant-sign invariant.

**Meaning.** The only algebraic structure of the generic fiber is the sign
of prod det G_k: over the double cover sqrt(det U) of the target space the
solution variety splits into two irreducible components of degree 7776,
each with full symmetric monodromy. There is no tower of quadratic and cubic
choices behind 6^5 = 7776: the Galois group of each half is S_7776,
non-solvable, so no closed-form inversion (radicals, nested KAK-type
reductions, block-by-block elimination) exists for a generic target. The
tower test confirms this directly: the invariants of any single block already
separate all 15 552 orbits, so no block can be chosen "first" from a finite
list independent of the others. The real structure is compatible with the
blocks (sigma preserves the determinant sign; the 260 real orbits split
142 / 118 between the two blocks).

## 3. The known gates are the critical values: dimensions of their fibers

At the known gates the fiber of the map is positive-dimensional.  `family_dimension.py` computes
null dim of the Jacobian minus the true gauge dimension (interface + commuting-local moves, both
restricted to the symmetry family), and `family_check.py` verifies that every remaining null
direction is integrable (after a step of 1e-2 the Newton correction is of second order, ratio ≈ 1e-3).

| gate / layout | family inside the symmetric ansatz | components of the full fiber |
|---|---|---|
| Toffoli, tri 5 blocks, Z₀ | 3 (5 at the rational points) | symmetric: 3, unsymmetric solutions: 5 |
| Toffoli, Barenco order, Z₀X₂ | 4 | symmetric: 8 in the plain system, unsymmetric: 6 |
| Toffoli, line 6 blocks, Z₀ | 12 | symmetric: 12, unsymmetric: 6–7 |
| Fredkin, tri 5 blocks, Z₀ | 3 | 3 (the per-block classes are rigid, the family moves the relative orientation of the blocks) |
| Fredkin, line 6 blocks, Z₀ | 12 | 8–12 |
| Margolus, chain 3 blocks | 4 (exact to 1e-15) | 4 |
| CCS, CCRx(π/3), Deutsch, tri | 3 | – |

So the Toffoli fiber in the 6-block line has components of different dimensions, and the
Z₀-symmetric family that the Krawczyk certificates live in is the largest one.

Analytic form of the Toffoli family on the tri layout (verified on the exact rational circuit,
residual 6e-14): with controlled blocks C_a = |0⟩⟨0|⊗a₀ + |1⟩⟨1|⊗a₁ on (0,1), C_b on (0,2),
C_d on (0,1) and free blocks M₁, M₂ on (1,2), the circuit is Toffoli iff

    M₁† (x ⊗ y) M₁ ∈ (a₀ ⊗ I) · CNOT · (a₁† ⊗ I) · phase,   x = d₀† d₁,  y = b₀† b₁,
    M₂ = phase · (a₀† ⊗ I) M₁† (d₀† ⊗ b₀†).

That is: a local unitary x ⊗ y conjugated by M₁ must land in the CNOT class dressed on qubit 1
only.  Barenco's circuit is the point x = X, y = V, M₁ = controlled-V; the family is three-dimensional.

### The complete generic fiber continued to Toffoli

`fiber_at_toffoli.py` continues all 15 552 orbits over p0 along the geodesic
p0 -> Toffoli in U(8), detoured into the complex domain (eps t(1-t) R,
eps = 0.15) so that no real fold is hit, and polishes them at the unitary
points U_delta at geodesic distance delta = 0.1, 0.01, 0.001 from Toffoli
(`results/fiber_at_toffoli.json/.npz`, post-processing `fiber_post.py`,
`results/fiber_post.json`, and the scaling analysis
`results/fiber_scaling.json`; 2 h). Results:

| delta | arrived | unitary (sigma-fixed) | largest block norm after balancing |
|---:|---:|---:|---:|
| 0.1 | 15 551 | 294 | 8.8 |
| 0.01 | 15 551 | 448 | 12.2 |
| 0.001 | 15 521 | 540 | 14.6 |

* **Nothing escapes.** No block norm exceeds 15 at any stage (no orbit
  leaves GL(4)^6 towards infinity), and the 31 paths lost at delta = 0.001
  are tracker failures close to the singular point, not divergent
  solutions. The generic fiber coalesces onto the Toffoli fiber, it does not
  disappear to the boundary.
* **The unitary count grows towards Toffoli.** U_delta is unitary, so the
  sigma-fixed orbits over it are its unitary decompositions: 294, 448 and
  540 at the three distances against 260 over the random base point. The
  real count changes between chambers of the real discriminant, and Toffoli
  sits where many chambers meet: the closer the target, the more real
  decompositions. This is the quantitative form of "the known gates are
  degenerate": their positive-dimensional real families are the limits of
  hundreds of isolated real decompositions of nearby targets.
* **Coalescence into families of definite dimension.** Along the
  continuation the singular values of the Jacobian that belong to a
  positive-dimensional component of the limit fiber shrink linearly with
  delta while the others stay put, so the number of singular values below
  c * delta at delta = 0.01 and 0.001 agree. Classifying from the smallest
  singular value upwards (`fiber_scaling.py`: ratio < 0.2 between
  delta = 0.01 and 0.001 is linear, 0.2-0.5 is square-root-like, i.e. a
  fold-type coalescence of two generic orbits), two thirds of the orbits
  (10 310 of 15 520) have only linear directions and their dimension
  spectrum is 7: 6173, 12: 1203, 6: 948, 9: 807, 8: 607, 11: 302, 10: 101,
  0: 134. Over all orbits the linear dimension is 7 for 45 %, then 9, 8, 12
  and 6 (2122, 1462, 1384, 1371); 5210 orbits also carry 1-12 square-root
  directions. 1251 orbits have a block with |det| < 1e-3 after balancing:
  they approach the boundary of GL(4)^6 where a block becomes singular (the
  product of the determinants is fixed, so the other blocks grow, which is
  the slow growth of the block norms in the table), and their spectra (linear
  dimension 9 or 11) are boundary effects rather than families. 793 orbits
  (5 %) have no direction shrinking faster than delta^0.3 between 0.01 and
  0.001; they do not approach isolated regular points of the Toffoli fiber
  (next subsection: continued to the gate, all land on 6-12-dimensional
  components, their linear regime just starts below delta = 1e-3). The dimensions 6, 7 and 12 are exactly those of the
  Toffoli-fiber components computed directly at the gate in the table above
  (Z0-symmetric family 12, unsymmetric components 6-7); the 8-, 9- and
  11-dimensional components are complex components not seen there.
* **Which family the unitary decompositions approach.** Of the 540 unitary
  orbits at delta = 0.001, 74 have three (0,1)-blocks with Weyl coordinates
  c2 = c3 = 0 (controlled-unitary type, the signature of the Z0-symmetric
  family), and 45 of those approach a 12-dimensional component: the
  12-dimensional Z0-symmetric family of the table. The 466 unsymmetric
  unitary orbits approach 7- and 6-dimensional components (175 and 135) and
  12-dimensional ones (28), matching the 6-7-dimensional unsymmetric
  components found directly at Toffoli. Both determinant-sign blocks
  contribute (250 and 290 of the 540). The partial continuation of the 11
  sweeps solutions (`to_toffoli.py`) had already shown that a generic real
  orbit does not stay real on the way (the detour is complex) and that the
  one that did lands on a non-Z0-symmetric component.

### No isolated unitary Toffoli circuit: the `lin == 0` orbits at the gate itself

`toffoli_isolated.py` (2026-11-30, `results/toffoli_isolated.json`, `.log`)
settles the question left open above. A regular isolated point of the
Toffoli fiber would be the limit of exactly one generic orbit (implicit
function theorem), along which all 64 non-gauge singular values of the
64 x 96 Jacobian stay bounded away from zero; so every isolated regular
Toffoli circuit must be among the 793 orbits whose smallest singular value
did not shrink linearly between delta = 0.01 and 0.001 (70 of them unitary
at delta = 0.001), up to the 31 paths lost before delta = 0.001. All of
these, plus 8 + 8 unitary controls known to approach the 12- and the
7-dimensional components, were continued along the geodesic to the unitary
points at delta = 1e-4, 1e-5, 1e-6 (tracker on the short segments between
them) and then projected onto the Toffoli fiber by a truncated-SVD
Gauss-Newton (the tracker cannot finish the last stretch: its full-rank
corrector is undefined at the singular endpoint, and before the fix its RK4
predictor drifted along the component). The 31 lost paths were retried from
delta = 0.01 on the real geodesic.

**Result: none is regular.** Every candidate that reaches Toffoli
(70 of 70 unitary ones, residual <= 1.3e-15) has s64/s1 <= 1.7e-16 there,
with a clean gap to the 52-58 singular values above 1e-4: the number of
null directions beyond the 32 gauge ones is 6, 7, 8 or 12.

| group | n | at Toffoli | regular | component dimension at Toffoli (null directions beyond gauge) | unitary at Toffoli |
|---|---:|---:|---:|---|---:|
| `lin == 0`, unitary at 0.001 | 70 | 70 | 0 | 6: 19, 7: 29, 8: 3, 12: 19 | 68 |
| `lin == 0`, non-unitary | 723 | 546 | 0 | 6: 57, 7: 317, 8: 55, 12: 117; 177 head for a singular block | 1 |
| controls `lin == 12` / `lin == 7` | 8 / 8 | 8 / 8 | 0 | 12: 8 / 7: 8 | 8 / 8 |
| lost before 0.001 | 31 | 2 | 0 | 6: 1, 8: 1; 29 head for a singular block (27 with min det < 1e-3) | 0 |

* **The `lin == 0` signature was pre-asymptotic, not a floor.** Between
  delta = 1e-4 and 1e-6 the smallest singular value of every candidate shrinks
  exactly linearly, by 0.100 per decade (quantiles 0.083-0.102 for the last
  decade; the controls give the same), and the count of singular values below
  1e-4 at delta = 1e-6 equals the null count at Toffoli for 69 of the 70
  unitary candidates (at delta = 1e-3 for none of them). Between 0.01 and
  0.001 these orbits were still passing the fold-like near-coalescences that
  make the real count jump (540 real orbits at delta = 0.001 against 260 at
  the base point): 659 of the 793 carried square-root directions there, and
  the smallest singular value of the others happened to be flat (e.g. orbit
  1191: 5.4e-5 at 0.01, 5.9e-5 at 0.001, then 5.9e-6, 5.9e-7, 5.9e-8). The
  linear regime simply starts later than delta = 1e-3 for them.
* **They are unitary and lie on real families.** 68 of the 70 are sigma-fixed
  at Toffoli (asymmetry <= 3e-6 for 90 %; the remaining two drifted off the
  real locus during the tracked segment 1e-3 -> 1e-4 and are brought back by
  the real pipeline). Polar factors plus the real Newton polish of
  `../brickwall` converge to a unitary circuit (residual < 1e-14) for every
  one of the 70, and `gauge_fix.fix_gauge` there gives reduced rank 58, 57,
  56 or 52 of 64, i.e. the same 6, 7, 8 or 12 extra dimensions beyond the full
  32-dimensional gauge (the real pipeline counts the 12 commuting-local moves
  as "extra"), regular for none; the two known circuits of `../brickwall`
  (plain: rank 56, 8-dimensional component; Z0-symmetric: 12) are at
  invariant distance >= 0.44 from all arrivals. So no Krawczyk certificate
  without symmetry restriction can exist for a Toffoli circuit on this layout,
  and the unitary decompositions are not isolated even in the real sense: the
  real Jacobian rank equals the complex one, so the real locus of each
  component through these points is a 6-, 7-, 8- or 12-parameter family of
  unitary circuits. The certification path itself was checked on a unitary
  orbit over the random base point (regular, certified at r = 1e-9).
* **Where they land.** The 70 arrive at 70 distinct points of the fiber (no
  gauge coincidence). Twelve are Z0-symmetric (all three (0,1) blocks of
  controlled type, c2 = c3 = 0 up to 1e-3 pi) and lie on the 12-dimensional
  Z0-family; seven more land on 12-dimensional components with generic (0,1)
  blocks, i.e. 12-dimensional components outside the symmetric family; the
  6- and 7-dimensional arrivals have generic (0,1) blocks. Special blocks are
  common: 46 of the 70 circuits have their first block at c1 = pi/4, 14
  contain an exact SWAP-class block (Weyl (1/4, 1/4, 1/4) pi) and 3 a
  CNOT-class block; per-block Weyl coordinates are in the json
  (`orbits[*].real.weyl_over_pi`). Both determinant-sign classes contribute
  (36 / 34).
* **The non-unitary `lin == 0` orbits and the lost paths** behave the same
  way: the 546 that arrive land on the same component dimensions, and the
  177 + 29 that do not have 15-42 singular values below 1e-4 and a block
  with |det| < 1e-3 at the last stage reached (the boundary of GL(4)^6 where
  a block degenerates), with sigma-asymmetry >= 0.07; none is unitary and
  none is regular.
* **Completeness sweep.** `toffoli_isolated.py all` (`results/toffoli_isolated_all.npz`,
  7 min) continues every one of the 15 521 arrived orbits to delta = 1e-4
  and 1e-5. 15 424 reach 1e-4 and 14 355 reach 1e-5; of the 1166 that do
  not, 1116 have a block with |det| < 1e-3 (the boundary orbits) and the
  other 50 have at least 18 singular values below 1e-4 and |det| < 3e-2. At
  delta = 1e-5 the largest smallest-singular-value over all orbits is
  1.3e-6 (median 3.8e-8), a thousand times below the generic 1e-3; no orbit
  has s64/s1 > 1e-4, and the ratio between 1e-4 and 1e-5 is 0.100 in the
  median and below 0.104 for 99 % (the five orbits above 0.3 are already at
  s64/s1 <= 1e-6 with six shrinking directions). The component dimensions
  at 1e-5 (singular values below 1e-4) are 7: 6989, 12: 1641, 6: 1140,
  18: 963, 8: 942, 16: 876, 15: 785, then 9-11 and 13-14 (a few hundred) and
  a tail of 15-42 for the orbits heading for a singular block (3347 of the
  3389 with 15 or more have |det| < 1e-2). 576 orbits are unitary at
  delta = 1e-5 (against 540 at 1e-3, the real count still rising), all with
  s64/s1 <= 1.3e-6, on components of dimension 7: 247, 6: 155, 12: 100,
  8: 47, 5: 13, 11: 9, 9: 3, 10: 2. So no generic orbit, unitary or not,
  keeps a singular value bounded away from zero on the way to Toffoli.

So the Toffoli fiber in the 6-block line has no regular point reachable from
the generic fiber: every one of the 15 552 isolated decompositions of a
nearby target coalesces into a positive-dimensional family (dimension 6, 7,
8 or 12 beyond gauge, or the boundary where a block becomes singular), and
every unitary Toffoli circuit on this layout sits on a family of unitary
circuits of the same dimension. Isolated Toffoli decompositions do not
exist here; the section-3 picture of the gate as a critical value is
complete.

## 4. Literature

* **Lower bound.** Yu and Ying, *Optimal simulation of three-qubit gates* (arXiv:1301.3727, Theorem 3.1):
  almost every n-qubit gate needs at least ⌈(4^n − 3n − 1)/9⌉ two-qubit unitaries (KAK form: 3 non-local
  parameters per gate, 3 per single-qubit gate, n_i + 1 single-qubit gates on qubit i).  This is the count of
  §1.  For n = 3 it gives 6 and they ask explicitly whether six suffice, "unfortunately we are not able to solve
  this problem".  They also prove: controlled-controlled-U needs 4 gates if det U = 1 and 5 otherwise (so 5 for
  Toffoli), and Fredkin needs exactly 5 (four are insufficient).  Both agree with the numerics in `../brickwall/`.
* **Local universality.** Cha and Lee, *Every architecture of six two-qubit gates is locally universal on three
  qubits* (arXiv:2609.22176, 2026, 80 pp.): Theorem 7.3, for every support word w the accessible dimension is
  d(w) = min{63, 9 r(w) + 9} (r = reduced length), proved by a computer-certified nonzero 63×63 minor of the
  Jacobian modulo the prime 1 000 003 at a rational point.  Hence six arbitrary two-qubit gates are necessary
  and sufficient for *local* universality on every architecture including the alternating line.  Listed as open:
  global surjectivity, constructive inversion with a convergence guarantee, the solution structure.  They cite
  Huang and Palsberg for "Toffoli requires six nearest-neighbour arbitrary two-qubit gates", matching the
  line results here (6 on the line, 5 with the (0,2) pair), and DiVincenzo–Smolin (Phys. Rev. A 53, 2855, 1996)
  for the first numerical six-gate syntheses.
* **CNOT-based brick walls.** Wierichs, Kottmann, Killoran, *Unitary synthesis with optimal brick wall circuits*
  (arXiv:2511.16736): 14 CZ gates and 63 parameters on a nearest-neighbour line for n = 3 (the Shende–Markov–Bullock
  count), universality conjectured from full Jacobian rank and gradient-descent compilation of Haar-random
  targets; "solving the system of non-linear equations ... numerically or analytically for the parameters using
  computer-assisted methods did not prove fruitful as it was already intractable for n = 3".  Their blocks have at
  most two CZs, i.e. Weyl coordinate c3 = 0; the six-block ansatz here uses generic blocks (18 CNOTs).
  Analytic constructions: 19 CNOTs (Krol and Al-Ars, arXiv:2403.13692), 20 (quantum Shannon decomposition);
  numerical: 15 (Rakyta and Zimborás, Quantum 6, 710).
* **Monodromy and Galois groups.** Duff, Hill, Jensen, Lee, Leykin, Sommars (arXiv:1609.08722) for the
  monodromy solver and its stopping rule; Hauenstein, Rodriguez, Sottile, *Numerical computation of Galois
  groups* (Found. Comput. Math. 2018): monodromy determines the group when it is the full symmetric group, which
  is tested by Jordan's criterion (primitive + a prime cycle of length ≤ N − 3).  No prior application of
  monodromy or Galois groups to gate decomposition was found; the closest is the "monodromy polytope" of Peterson,
  Crooks, Smith (arXiv:1904.10541), a different notion for two-qubit gate depth.
* **Known small-gate results used for comparison.** Barenco et al. (five two-qubit gates for Toffoli, quant-ph/9503016);
  Smolin and DiVincenzo (Fredkin and Toffoli from five two-bit gates); Zhang, Vala, Sastry, Whaley (B gate, two
  applications give any two-qubit gate, quant-ph/0312193).

## 5. Assessment

*Final (2026-11-28).*

* **The generic fiber is known completely.** The 6-block line is a square
  system (64 unknowns modulo a 32-dimensional gauge, 64 equations). Over a
  generic unitary target it has exactly 15 552 isolated gauge orbits, 260
  of them unitary at the base point (the real count can change between the
  chambers cut out by the real discriminant; 40 random restarts of the
  sweeps found 11 of the 260 and nothing outside the set).
* **The monodromy group is S_7776 wr S_2.** The only algebraic structure of
  the fiber is the sign of prod_k det G_k, a gauge-invariant square root of
  det U. Over the double cover sqrt(det U) of the target space the solution
  variety splits into two irreducible components of degree 7776, each with
  the full symmetric group as Galois group. Hence there is no closed-form
  inverse for a generic target: not in radicals (S_7776 is not solvable),
  not by a tower of block-by-block finite choices (no block system inside a
  half, and the invariants of any single block already separate all orbits),
  and not through a hidden symmetry (the block stabiliser is the full
  product S x S, so nothing identifies the two halves). The suggestive
  15 552 = 2 x 6^5 is a property of the number, not of the structure. For
  comparison, the two-qubit KAK problem has a small solvable Galois group,
  which is why it has a formula.
* **The known gates are not generic points.** Toffoli, Fredkin, Margolus,
  CCZ, ... are critical values with positive-dimensional fibers (3-, 4- and
  12-dimensional families on the triangle, Barenco and line layouts,
  section 3). The continuation of the complete generic fiber to Toffoli
  shows how the 15 552 isolated orbits meet those families: 15 521 of them
  arrive at geodesic distance 0.001, none escapes to infinity, 1251 head for
  a singular block, the number of unitary decompositions rises from 260 at a
  random target to 540, and the orbits coalesce onto components of dimension
  mostly 7 (45 %), then 9, 8, 12 and 6. The 12-dimensional Z0-symmetric
  family receives 45 of the 74 unitary orbits of controlled-unitary type and
  the 6-7-dimensional unsymmetric components receive most of the other
  unitary ones, as the direct Jacobian computation at Toffoli predicted.
  Their analytic decompositions exist because the generic isolated solutions
  coalesce there; they do not extrapolate to generic targets. The analytic
  Toffoli family of section 3 is an example: a genuine 3-parameter family,
  parametrised exactly, whose derivation uses the Z0-symmetry and the
  single-CNOT core that a generic unitary lacks. The gate has no isolated
  decomposition at all on the 6-block line: every generic orbit that
  reaches it lands on a 6-, 7-, 8- or 12-dimensional component or on
  the boundary where a block degenerates, and every unitary Toffoli
  circuit sits on a real family of the same dimension (section 3), so
  the symmetry-reduced certificates are the only rigorous ones.
* **What remains possible** is a structured numerical method with
  guarantees rather than a formula: a certified homotopy from the now
  complete generic fiber (one offline computation; per target, continue the
  260 real orbits, or all 15 552 complex ones through a complex detour, to
  the target at well under a second per path, the unitary decompositions
  being the sigma-fixed arrivals), or the algebraic reduction via the block
  invariants, which the tower test shows cannot be triangular. Both stay on
  the backlog with the numerical methods. Whether six blocks suffice for
  *every* unitary (Yu and Ying's question) is a real-surjectivity statement
  that the complex count does not settle; numerically every random unitary
  tried so far had hundreds of real decompositions.
