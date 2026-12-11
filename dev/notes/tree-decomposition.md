# Tree-decomposition permanents (after Cifuentes & Parrilo 2016)

Status (2026-12-11): **phases 0–4 done.** Method name chosen: `:treewidth`. Source: Cifuentes & Parrilo, *Linear Algebra
Appl.* 493 (2016) 45–81 (local copy in `ExtRef/`, gitignored).

## Why

`:frontier` is a dynamic program over a **path** decomposition of the matrix's sparsity:
rows are expanded in one order and the state is the set of used *open* columns. It is
fast when some row order keeps few columns open, and it fails in two ways that a **tree**
decomposition does not.

Measured with the current code (`_frontier_plan`, 2026-12-11):

| Matrix | `:frontier` estimate | Why |
|---|---|---|
| banded, n = 80, w = 3 | 1.1·10⁴ transitions | fine |
| same, rows and columns shuffled | 4.0·10¹² transitions | only two row orders are tried (natural, sorted by first/last nonzero); neither recovers the band |
| arrowhead: banded w = 2 plus a dense first row and column, n = 80 | `Inf` | every row order keeps ~n columns open; over the 64-slot limit |

The arrowhead's bipartite graph has treewidth about 2w + 3 whatever n is: one bag holds
the dense row, the dense column and a window of the band. Shuffling rows and columns does
not change the treewidth at all (the bipartite graph is the same up to relabelling), so
a method that finds its own decomposition is permutation-invariant by construction.

Cifuentes & Parrilo compute per(M) in Õ(n·2^ω) ring operations, ω the treewidth of the
bipartite graph G(M) (rows and columns as vertices, a nonzero as an edge). Their §2.2
shows G is the right graph: tw(G) ≤ tw(G_X) + 1 for the column graph G_X (what a
row-by-row method sees), while tw(G_X) is unbounded for fixed tw(G) (diagonal plus one
dense row: G is a tree, G_X is complete).

## What the paper gives

* **Algorithm 1** (§3): tree decomposition of the *column graph*; each row is assigned
  to a bag containing its nonzeros; tables P_t(Ŷ) over subsets of the bag's columns;
  children combined by a subset convolution. Cancellation-free. Cost Õ(n·4^ω_X).
* **Algorithm 2** (§4): decomposition of the *bipartite graph*; tables over pairs
  (row subset, column subset) of the bag; the recursion (Lemma 10) uses inclusion–
  exclusion, so terms carry signs (−1)^|D|. Cost Õ(n·2^ω).
* Joins are subset convolutions, done fast with Björklund et al. (2007).
* §5–6 (mixed discriminants, hyperdeterminants, mixed volumes) are out of scope.

## Design

Use the bipartite graph (Algorithm 2's setting) but the standard *matching* DP on a nice
tree decomposition (van Rooij et al. 2009, the paper's ref. [28]) instead of Lemma 10's
inclusion–exclusion.

* **State** at a bag: the set S of bag vertices already matched by edges below, a bit
  mask over ≤ 64 slots (the same limit and slot reuse as `:frontier`).
* **Node types** (binary nice decomposition with edges introduced once):
  - leaf: {∅ ↦ 1};
  - introduce vertex v: v ∉ S;
  - introduce edge (a, x) with weight a_ax: new[S ∪ {a, x}] += old[S]·a_ax when a, x ∉ S,
    and new[S] += old[S];
  - forget row a: keep only states with a ∈ S, drop the slot (every row must be matched);
  - forget column x: square case as for rows; for m < n merge both cases (a column may
    stay unused), as `:frontier` already does;
  - join: new[S] = Σ_{S₁ ⊔ S₂ = S} P₁[S₁]·P₂[S₂] (disjoint union: a vertex is matched in
    at most one subtree).
* **State pruning.** Every forgotten vertex below a node is matched, and each matching
  edge uses one row and one column, so in the square case |S ∩ rows| − |S ∩ cols| is a
  constant per node. Like the binomial count in `:frontier`, this cuts the 2^|bag|
  states to a binomial slice.
* **Why not Lemma 10 directly.** Its signs bring cancellation into floating point. The
  matching DP only adds products of entries, like `:frontier`, so floats keep the
  accuracy of a cancellation-free sum (exact for nonnegative inputs up to rounding of
  positive terms). It is exact over any commutative ring either way.
* **Relation to `:frontier`.** On a path decomposition where each row is introduced and
  forgotten at once, this DP is `:frontier`. Tests can use that.
* **Decomposition heuristic** (pure Julia, no new dependency): greedy elimination
  orderings on G (min-degree and min-fill), bag = vertex plus its later neighbours;
  keep the ordering with the smallest estimated DP cost (Σ over nodes of the pruned state
  count). O((m+n)·d²) for degree d. Make it nice (binary joins, one change per node).
* **Joins.** First version: iterate over pairs of nonzero states with disjoint masks
  (cancellation-free; the balance invariant keeps tables small). Later, for the exact
  tiers only (wrapping Int64/Int128, BigInt, modular), a ranked zeta/Möbius subset
  convolution (Björklund et al.) in O(2^w·w²): subtraction is harmless there.
* **Refusal.** A bag of more than 64 vertices (after the heuristic) throws an
  `ArgumentError` that names the width found, as `:frontier` does for open columns.

## Integration

* `METHODS` and `STRUCTURED` gain the new method (name: see open questions).
  `_run_exact`, `_run_field` and the BigInt/modular paths dispatch to `_run_tree` like
  `_run_frontier` (method name `:treewidth`). CPU only: refuse `backend` as `:frontier` does.
* `_consider_structured` adds `_tree_cost(A) * wcost(:tree)`, with constants
  `TREE_COST`, `TREE_SETUP_COST` and wide-accumulator factors in `src/thresholds.jl`,
  measured with `benchmark/calibrate.jl`. The heuristic runs only past
  `STRUCTURE_MIN_COST`, like the other structured planners.
* Block decomposition stays in front: each component is decomposed separately.

## Tests

* Against `ref_perm`/Ryser on random sparse patterns of known small treewidth (trees,
  series-parallel, banded, bordered banded, the Halin-type matrix of the paper's Fig. 4),
  for `Bool`, `Int`, `BigInt`, `Rational`, Gaussian integers, `Float64`, `ComplexF64`
  and the generic ring ℤ/8ℤ (no division).
* Closed form, arrowhead without band: a₁₁ = d₁, a₁ⱼ = rⱼ, aⱼ₁ = cⱼ, aⱼⱼ = dⱼ, zeros
  elsewhere. Then per = Π_{i≥1} dᵢ + Σ_{j≥2} rⱼ cⱼ Π_{i≥2, i≠j} dᵢ (σ fixes 1, or σ is
  the transposition (1 j)). Test at n = 200, past every dense method and `:frontier`.
* Invariance: the same value and the same decomposition width after random row and
  column permutations.
* Agreement with `:frontier` wherever both are feasible.
* Rectangular m < n.
* Refusal: a pattern whose heuristic width exceeds 64 throws, with the width in the
  message.
* `:auto` picks the method for shuffled banded and arrowhead matrices, and does not pick
  it for dense ones.

## Phases

0. **Done (2026-12-11).** `:frontier` also tries the Cuthill–McKee order of G and its
   reverse (`_cuthill_mckee_order`). Shuffled bands now plan exactly as the unshuffled
   band (n = 80, w = 3: 1.1·10⁴ transitions, was 4.0·10¹²). Arrowheads are unchanged.
1. **Done (2026-12-11).** `src/treewidth.jl`: greedy min-degree and min-fill
   elimination of G (`_eliminate`), the elimination tree with each nonzero assigned to
   the bag of its first-eliminated endpoint (`TreeDecomposition`, `_tree_decomposition`),
   the cheaper of the two by estimated cost (`_tree_plan`), and a validity checker for
   the tests. The DP will run on the elimination tree directly (children joined one at
   a time over the parent's bag, then the node's edges, then its vertex forgotten), so no
   separate nice decomposition is built. Elimination stops as soon as only vertices of
   degree ≥ 64 remain (bag over the limit), which also bounds the min-fill work.
   Measured: shuffled band n = 1000, w = 4: width 8, planned in 60 ms; shuffled
   arrowhead n = 1000, w = 3: width 8, 67 ms (`:frontier`: infeasible). The cost
   estimate (states from the balance invariant, joins child by child) is provisional;
   on a dense 20×20 matrix it gives 2.1·10⁷, the same as `:frontier`'s estimate.
2. **Done (2026-12-11).** `_treewidth_dp`: the matching DP on the elimination tree,
   tables as `Dict{UInt64, T}` over bag masks; children joined pairwise over the parent's
   bag (disjoint union, ≤ 3^|bag| pairs), edges introduced, the node's vertex forgotten
   (a row must be matched, a square column too). `method = :treewidth` is wired into
   every exact tier (wrapping Int64/Int128, BigInt, rationals, Gaussian integers) and the
   float path; refused with a backend. Tested against Ryser on 200 random patterns, the
   arrowhead closed form at n = 200 (shuffled too), `:frontier` on bands, F₉₁ for a
   shuffled tridiagonal, ℤ/8ℤ, overflow and refusal. Measured (`BigInt`): arrowhead
   n = 200, w = 3: 26 ms; shuffled n = 1000: 0.47 s; bands within 2.5× of `:frontier`.
   The joins are the naive pairwise product, not the fast subset convolution.
3. **Done (2026-12-11).** `:auto` costs `:treewidth` after `:frontier`
   (`_treewidth_cost`): a planning charge of `TREE_SETUP_COST`·mn +
   `TREE_FILL_COST`·nnz²/(m+n), checked against the best cost so far before any planning,
   plus `TREE_COST` per unit of the estimate; wide accumulators as for `:frontier`. The
   winning plan is handed to the run (now `_Decision.plan`), so it is not planned twice.
   Planning got a heap-ordered elimination and exact incremental fill updates (same
   orders as before: 610/610 on random patterns): 1000 × 1000 shuffled arrowhead, 80 →
   24 ms. Constants measured here (Windows x86-64) and scaled to the M1 units by the
   frontier DP's measured costs. `:auto` picks `:treewidth` for arrowheads, block chains
   and some random sparse matrices, and stays with `:frontier` on bands and grids.
   Remaining `:auto` overhead at n = 1000 is mostly `_multiset_cost` and
   `_multiset_dp_cost` (≈ 50 ms, pre-existing).
4. **Done (2026-12-11).**
   * One pass per node introduces its edges and forgets its vertex (every edge assigned
     to a node contains that vertex, so at most one is used): no table copy per edge.
     Bands and arrowheads 3× faster (arrowhead n = 300, w = 5: 196 → 58 ms).
   * Grouped joins: the smaller table sorted by its bits in the overlap O of the two
     supports; each entry of the larger visits only the groups that are submasks of its
     free bits (or scans). Random sparse 70 × 70: 86 → 31 ms.
   * Cost estimate on supports (the bag vertices a matching below can cover): median
     125 units per estimate unit, quartiles 83–141 (was off by up to 10⁸ on random
     sparse matrices). TREE_COST 130 → 90, plus TREE_NODE_COST per node.
   * Parallel passes (`_tree_pass`) for tables of ≥ 2^10 entries, with the frontier
     DP's bucketed scheme; bitwise identical for any number of tasks (tested with 1, 3,
     8). 16 threads: random sparse 90 × 90 (width 23) 2.7 s → 0.32 s.
   * Not done: fast subset convolution. Tables are sparse (binomial slices of supports,
     not of bags), the grouped join is already output-sensitive, and the transform needs
     dense 2^|bag| arrays and subtraction (cancellation in floating point). Parallelism
     across independent subtrees is also left: elimination trees of bands and arrowheads
     are paths, and the wide cases are already parallel inside passes.
   * Pitfall found: swapping `(ka, va, kb, vb)` by reassignment boxed the variables
     captured by comprehensions in `_tree_join` (4–13× slower, not reported by JET);
     the swap is now a recursive call.
## Open questions

* Keep `:frontier` as the tuned path-decomposition special case (likely), or route
  everything through the tree DP once it is as fast?
* ~~Is min-fill worth its cost over min-degree?~~ Measured 2026-12-11 (one thread,
  Float64, this Windows machine): **yes, keep both.**
  * Hard sparse matrices: random 60×60 with 4 nonzeros per row, min-degree width 25
    (estimate 1.15e12, not runnable) against min-fill width 22 (6.6e9, 8.0 s), about
    170× less work; random 100×100 with 3 per row, 2.9× lower estimate (7.9 s). Grid
    12×12 and arrowheads with a band (300 w=3, 500 w=5): min-fill's DP 1.7–1.9× faster.
  * Cost: min-fill plans in 0.1–12 ms on these; at n = 1000 (bands, arrowhead, random
    with 2 per row) min-degree takes 2.5–3.4 ms and min-fill 2.7–5.4 ms, while `:auto`
    takes 7–14 ms in total. So the overhead is a few ms, only when a tree is planned.
  * Not done: skipping min-fill when min-degree's estimate is small (saves ≤ ~2 ms on
    large easy matrices, adds a threshold to calibrate).
  * Seen: near-ties of the estimate can pick the slower decomposition (arrowhead 300
    w=3: estimates within 0.7 %, min-fill's DP 1.9× faster). Harmless at these sizes.

## References

* D. Cifuentes, P. A. Parrilo, "An efficient tree decomposition method for permanents
  and mixed discriminants", *Linear Algebra Appl.* 493 (2016) 45–81.
  [doi:10.1016/j.laa.2015.12.004](https://doi.org/10.1016/j.laa.2015.12.004)
* J. M. M. van Rooij, H. L. Bodlaender, P. Rossmanith, "Dynamic programming on tree
  decompositions using generalised fast subset convolution", ESA 2009, LNCS 5757,
  566–577. [doi:10.1007/978-3-642-04128-0_51](https://doi.org/10.1007/978-3-642-04128-0_51)
* A. Björklund, T. Husfeldt, P. Kaski, M. Koivisto, "Fourier meets Möbius: fast subset
  convolution", STOC 2007, 67–74.
  [doi:10.1145/1250790.1250801](https://doi.org/10.1145/1250790.1250801)
* B. Courcelle, J. A. Makowsky, U. Rotics, "On the fixed parameter complexity of graph
  enumeration problems definable in monadic second-order logic", *Discrete Appl. Math.*
  108 (2001) 23–52. [doi:10.1016/S0166-218X(00)00221-3](https://doi.org/10.1016/S0166-218X(00)00221-3)
