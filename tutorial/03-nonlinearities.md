# Chapter 3: Nonlinearities, normalisation and the loss

In this chapter we build the three remaining "simple" pieces of a transformer: the GELU activation, LayerNorm and the softmax cross-entropy loss. Each one is verified with the gradient checker from chapter 2.

## 3.1 GELU (`activation.h`, `layer.h`)

### Why we need a nonlinearity

A Linear layer is linear, and a stack of linear layers is still just one linear map. Without a nonlinearity in between, stacking linear layers adds nothing and is equivalent to a single linear layer. The feedforward block of the transformer (chapter 6) therefore puts a nonlinearity between two Linear layers. GPT-2 uses the **Gaussian Error Linear Unit**:

$$\text{GELU}(x) = x \cdot \Phi(x), \qquad \Phi(x) = \tfrac{1}{2}\left(1 + \text{erf}\!\left(\tfrac{x}{\sqrt 2}\right)\right)$$

where $\Phi$ is the cumulative distribution function of the standard normal distribution. For large positive $x$ we have $\Phi(x) \approx 1$, so $\text{GELU}(x) \approx x$. For large negative $x$, $\Phi(x) \approx 0$, so $\text{GELU}(x) \approx 0$. In between it bends smoothly. GELU looks like ReLU ($\max(0, x)$) but is smooth and has a small nonzero gradient for slightly negative inputs.

GPT-2 actually uses an approximation of GELU based on `tanh`. We use the exact form, because `std::erf` is part of the standard library and the derivative is much simpler.
