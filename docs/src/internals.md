```@meta
CurrentModule = MatrixPermanents
```

# Internals

These functions are not part of the public API. They are documented here for
contributors. See [Algorithms](@ref) for the mathematics they implement.

```@docs
MatrixPermanents
AlternatingWeights
TableWeights
_glynn_small
_equilibrate
_balance!
_subtractive
_estimate_block
_gray_block_sum
_gray_sum
_magnitude_bound
_log2_magnitude_bound
_lane_layout
ModLanes
ModTable
_mod_block_sum
_run_modular
_mod_setup
_mod_finish
_mod_sum_backend
_dft_block_sum
_run_dft
_components
_support_rows
_hopcroft_karp!
_perfect_matching
_tarjan_scc!
_fine_decomposition
_column_classes
_class_sizes
_multiset_sum
ModMultiset
_mod_multiset_block_sum
_mod_multiset_sum
_mod_multiset_sum_backend
_float_sum_backend
FrontierPlan
_frontier_dp
_frontier_layer_parallel
TreeDecomposition
_eliminate
_tree_decomposition
_tree_plan
_tree_states
_tree_cost_estimate
_check_tree_decomposition
_treewidth_cost
_tree_pass
_tree_join
_run_treewidth
_treewidth_dp
```
