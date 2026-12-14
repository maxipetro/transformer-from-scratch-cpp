# Chapter 7: Making the model learn

So far the model only *computes* gradients. In this chapter we use them. The optimiser turns gradients into weight updates, the training loop repeats that many times, and a first experiment shows that the whole pipeline can learn.

## 7.1 Why plain gradient descent is not enough

The simplest update is $w \leftarrow w - \text{lr} \cdot g$, with one learning rate for all parameters. For transformers this works poorly:

- **Gradient scales differ enormously.** The embedding row of a rare token only gets a small gradient in the few batches where the token appears. LayerNorm gains, attention weights and biases all live on different scales. A single learning rate that is safe for the large gradients is far too small for the small ones.
- **Mini-batch gradients are noisy.** Each batch only gives an estimate of the true gradient, and its direction jumps around from step to step.
