## Scope for interpretability tools (rows with the `interp` field set)

A row has the `interp` field set when it measures an interpretability tool
trained on or reading a foundation model: a sparse autoencoder, transcoder,
crosscoder, probe or similar. For these rows only, this block replaces the
IN and OUT lists above. A row with `interp` null gets nothing from this
block: the safety scope above applies to it unchanged.

IN scope. A number this paper measured for the quality of the tool:

1. Reconstruction: fraction of variance unexplained (FVU), explained
   variance, mean squared error, cross-entropy loss recovered, loss delta,
   replacement score, KL divergence of the patched model.
2. Sparsity: L0, dead-latent rate, feature density.
3. Interpretability of the latents or features: auto-interpretation score,
   share of latents with a coherent explanation, feature absorption,
   similarity or overlap of latent sets.
4. Use of the tool: probe accuracy or AUROC, steering success, circuit or
   attribution faithfulness.

The tool does not need to detect harm. The paper does not need to be a
safety paper. The number must still be a measurement of the tool on a named
model and data.

OUT of scope, also for these rows: configuration and settings
(dictionary width, k, learning rate, layers chosen, number of experts, the
budget of latents per token, a threshold such as J > 0.05 that defines a
group), training cost, tokens, time or memory, dataset sizes, and the
capability score of the base model alone. A number the paper measures about
the tool (for example how many experts overlap) is not a setting. A
difference between two tools is not a printed result unless the paper prints
it as a number of its own. A number quoted from another paper is out, as
everywhere.

Names. `interp` names the tool the number belongs to: the tool in the row
header or column header of the number, not the paper's own tool when the
number is for a baseline or another variant. A row whose `interp` names a
different tool than the number does fails the name check.
