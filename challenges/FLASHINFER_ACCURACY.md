# FlashInfer Trace accuracy

The floating-point Trace challenges use the defaults of
[FlashInfer-Bench at 15618a6](https://github.com/flashinfer-ai/flashinfer-bench/tree/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee):
`atol = 0.01`, `rtol = 0.01`, and a matched ratio of 1.0, or 0.95 for MoE.
For each output, compare in float32. An element is outside tolerance when both
`abs(actual - reference) > atol` and
`abs(actual - reference) / (abs(reference) + 1e-8) > rtol`. The matched ratio
is computed separately for each output. Shape, dtype and finite values are checked.

`scripts/run_local.py` recognizes the `required_matched_ratio` challenge attribute
and applies this rule. The hosted evaluator is outside this repository and must also
implement this attribute and comparison before its results are aligned. Setting
`atol` and `rtol` alone does not implement the matched-ratio or error rule.

The sampling challenges expose explicit uniform samples and require deterministic
token equality, unlike FlashInfer-Bench's statistical sampling evaluator. The DSA
indexer similarly uses exact indices instead of its upstream score-based evaluator.
These adapted contracts retain exact comparison and are not equivalent to those
upstream evaluators.
