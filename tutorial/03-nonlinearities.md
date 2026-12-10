# Chapter 3: Nonlinearities, normalisation and the loss

In this chapter we build the three remaining "simple" pieces of a transformer: the GELU activation, LayerNorm and the softmax cross-entropy loss. Each one is verified with the gradient checker from chapter 2.

## 3.1 GELU (`activation.h`, `layer.h`)

### Why we need a nonlinearity

A Linear layer is linear, and a stack of linear layers is still just one linear map. Without a nonlinearity in between, stacking linear layers adds nothing and is equivalent to a single linear layer. The feedforward block of the transformer (chapter 6) therefore puts a nonlinearity between two Linear layers. GPT-2 uses the **Gaussian Error Linear Unit**:

$$\text{GELU}(x) = x \cdot \Phi(x), \qquad \Phi(x) = \tfrac{1}{2}\left(1 + \text{erf}\!\left(\tfrac{x}{\sqrt 2}\right)\right)$$

where $\Phi$ is the cumulative distribution function of the standard normal distribution. For large positive $x$ we have $\Phi(x) \approx 1$, so $\text{GELU}(x) \approx x$. For large negative $x$, $\Phi(x) \approx 0$, so $\text{GELU}(x) \approx 0$. In between it bends smoothly. GELU looks like ReLU ($\max(0, x)$) but is smooth and has a small nonzero gradient for slightly negative inputs.

GPT-2 actually uses an approximation of GELU based on `tanh`. We use the exact form, because `std::erf` is part of the standard library and the derivative is much simpler.

### The backward pass

GELU is applied *elementwise*, output $i$ only depends on input $i$. So each input influences exactly one output, and the chain rule needs no sum:

$$dX_i = dY_i \cdot \text{GELU}'(x_i), \qquad \text{GELU}'(x) = \Phi(x) + x\,\varphi(x), \qquad \varphi(x) = \frac{e^{-x^2/2}}{\sqrt{2\pi}}$$

where $\varphi$ is the standard normal density. (Use the product rule and the fact that the derivative of a CDF is its density.) For every elementwise layer, the backward pass is just the incoming gradient times the local derivative.

### Implementation notes

- **Float constants.** Write `0.70710678f` for $1/\sqrt 2$ and `0.39894228f` for $1/\sqrt{2\pi}$, with the `f` suffix. Without it they are `double` literals, and the whole expression is computed in double precision. Consumer GPUs compute doubles at a small fraction of their float speed. This is a good habit for every kernel.
- **Plain free functions are fine inside kernels**, unlike virtual functions. Under `nvc++` the standard math functions like `std::erf` and `std::exp` are mapped to the GPU's own math functions.

### Your Task: Implement GELU

In a new file `activation.h` implement the scalar functions

```cpp
inline float sn_cdf(float x);   // Phi(x)
inline float sn_pdf(float x);   // phi(x)
inline float GELU(float x);
inline float dGELU(float x);
```

and in `layer.h` a layer without parameters:

```cpp
struct GELULayer : public Layer
{
    Tensor forward(const Tensor& x) override;     // caches x
    Tensor backward(const Tensor& dy) override;
};
```

Run `test_gelulayer.cpp`. Since GELU is nonlinear, the central difference has a real $\varepsilon^2$ error now, so expect input errors around $10^{-4}$, larger than for the Linear layer.

## 3.2 LayerNorm (`layer.h`)

### What it does and why

LayerNorm normalises the feature vector of each token independently. For one row $x$ with $C$ features:

$$\mu = \frac{1}{C}\sum_j x_j, \qquad \sigma^2 = \frac{1}{C}\sum_j (x_j - \mu)^2, \qquad r = \frac{1}{\sqrt{\sigma^2 + \epsilon}}$$

$$\hat{x}_j = (x_j - \mu)\, r, \qquad y_j = \gamma_j \hat{x}_j + \beta_j$$

In words, we shift the row so its mean is 0, scale it so its variance is 1, and then let the model rescale and shift it again with the learned parameters $\gamma$ and $\beta$, one per feature. 

Why is this needed? In a deep network the scale of the activations tends to drift from layer to layer, which makes gradients unstable. LayerNorm resets every token to a standard scale, and $\gamma$ and $\beta$ make sure that normalisation does not limit what the model can express. If it really needs a feature with a larger scale, it can learn that. They start at $\gamma = 1$ and $\beta = 0$, so initially LayerNorm just normalises. The small $\epsilon \approx 10^{-5}$ prevents a division by zero for constant rows.

"Layer" norm normalises over the features of *one* token. It never mixes tokens or sequences, so every row can be processed independently. This fits the kernel pattern "one index per row".

### Backward, part 1: $\gamma$ and $\beta$

These two are easy. $\gamma$ and $\beta$ are shared across all rows, so their gradients sum over rows:

$$d\gamma_j = \sum_\text{rows} dY_j\, \hat{x}_j, \qquad d\beta_j = \sum_\text{rows} dY_j$$

This is the same kernel shape as the bias gradient of the Linear layer, one index per column, a serial loop over rows, and `+=` at the end.

### Backward, part 2: $dX$

Let us do first the easy piece. The gradient flowing into $\hat x$ is $d\hat{x}_j = dY_j \gamma_j$.

Now we do the hard part. In the Linear layer, each input fed into the outputs only through products. Here, **every $x_j$ influences every $\hat{x}_i$ of its row**, through three routes: directly through $(x_j - \mu)$, through the mean $\mu$, and through the variance $\sigma^2$ (and so $r$). Let us compute the needed derivatives.

For the mean, $\partial \mu / \partial x_j = 1/C$.

The variance:

$$\frac{\partial \sigma^2}{\partial x_j} = \frac{1}{C}\sum_i 2(x_i - \mu)\left(\delta_{ij} - \tfrac{1}{C}\right) = \frac{2}{C}(x_j - \mu)$$

since the deviations from the mean sum to zero ($\delta_{ij}$ is 1 if $i = j$ and 0 otherwise).

The reciprocal standard deviation $r = (\sigma^2 + \epsilon)^{-1/2}$:

$$\frac{\partial r}{\partial x_j} = -\tfrac{1}{2}(\sigma^2 + \epsilon)^{-3/2} \cdot \tfrac{2}{C}(x_j - \mu) = -\frac{r^3 (x_j - \mu)}{C}$$

And by the product rule, using $(x_i - \mu) r = \hat x_i$:

$$\frac{\partial \hat{x}_i}{\partial x_j} = \left(\delta_{ij} - \tfrac{1}{C}\right) r - (x_i - \mu)\frac{r^3 (x_j - \mu)}{C} = r\left[\delta_{ij} - \tfrac{1}{C} - \tfrac{1}{C}\hat{x}_i \hat{x}_j\right]$$

The chain rule sums over all $i$, since $x_j$ influences every $\hat{x}_i$:

$$\boxed{dx_j = r\left(d\hat{x}_j - \text{mean}(d\hat{x}) - \hat{x}_j \cdot \text{mean}(d\hat{x} \odot \hat{x})\right)}$$

The three terms correspond to the three routes. The first is the direct effect. The second removes the part of the gradient that would shift the whole row, because normalisation cancels any uniform shift. The third removes the part that would scale the whole row, because normalisation cancels uniform scaling too. A consequence you can use as a sanity check is that the components of $dx$ sum to zero in each row.


### Implementation notes

- **Cache $\hat x$ and $r$** in the forward pass. $\hat{x}$ has the shape of the input and $r$ has shape $\{\text{rows}\}$. Then backward does not need to recompute mean and variance. Use `resize` for the caches, so the buffers are reused when the shape does not change between calls.
- **Forward kernel:** One index per row. Inside, one loop for $\mu$, a second loop for $\sigma^2$, then compute $r$ and a third loop writes $\hat x$ and $y$. Use this *two-pass* variance and not the shortcut $E[x^2] - \mu^2$, because in float the shortcut subtracts two large, nearly equal numbers and can even become negative.
- **dX kernel:** One index per row. One loop accumulates the two sums $\sum d\hat x$ and $\sum d\hat x \hat x$ in local variables, computing $d\hat x = dY \gamma$ on the fly. A second loop writes $dx$.
- **$d\gamma$ and $d\beta$ kernel:** One index per column.
- **Row pointers** like `const float* xr = xp + row * cols;` make the loops much easier to read and remove the repeated index arithmetic.
- **Values that are constant inside a loop belong in local variables.** A local `r` lives in a register. Reading `rp[row]` inside the loop is a memory access that the compiler often cannot avoid, because it cannot prove that the other pointers do not point to the same memory (aliasing).


### Your Task: Implement LayerNorm

In `layer.h`:

```cpp
struct LayerNorm : public Layer
{
    LayerNorm(int features);    // gamma = 1, beta = 0

    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::vector<Param*> params() override;   // {&gamma, &beta}

    Param gamma;   // shape {features}
    Param beta;    // shape {features}
};
```

Run `test_layernorm.cpp`. Note that the test fills $\gamma$ and $\beta$ with random values before checking. With $\gamma = 1$ exactly, a bug that forgets $\gamma$ somewhere would be invisible. For the deliberate bug check, drop the `mean(dxhat)` term and confirm that the check fails.

## 3.3 Softmax and cross-entropy (`loss.h`, `parallel.h`)

### Logits and softmax

The last layer of our model maps every token vector to $V$ numbers, one per word in the vocabulary. These raw scores are called **logits**, with shape $\{B, T, V\}$. Softmax turns one row of logits $z$ into a probability distribution:

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

`exp` overflows a float for arguments above about 88. The standard trick is to subtract the row maximum $m$ first, $p_i = e^{z_i - m} / \sum_j e^{z_j - m}$. Mathematically nothing changes since the factor $e^{-m}$ cancels, but now the largest exponential is $e^0 = 1$.
### Cross-entropy

For each position $n$ there is one correct next token $y_n$, the target. The model outputs a row of logits $z_n$ with $V$ entries, and the softmax turns it into probabilities

$$p_{n,j} = \frac{e^{z_{n,j}}}{\sum_k e^{z_{n,k}}}$$

The loss should be small when the model gives the target a high probability and large when it gives it a low one. The standard choice comes from maximum likelihood estimation, and we will sketch the important steps.

The probability that the model with parameters $\theta$ predicts the target at position $n$, given the tokens before it, is

$$P_\theta(y_n \mid x_1, \dots, x_n) = p_{n,y_n}$$

By the chain rule of probability, the likelihood of a whole sequence of $T$ tokens is the product of these conditional probabilities. This is exact and needs no independence assumption.

$$P_\theta(y_1, \dots, y_T \mid x_1) = \prod_{n=1}^T P_\theta(y_n \mid x_1, \dots, x_n) = \prod_{n=1}^T p_{n,y_n}$$

We treat the $B$ sequences of a batch as independent, so the likelihood of the whole batch is the product over all $N = B \cdot T$ positions. A product of many small numbers underflows quickly, so we take the logarithm, which turns it into a sum. The log-likelihood is

$$\ell(\theta) = \sum_{n=1}^N \log p_{n,y_n}$$

Maximising $\ell$ is the same as minimising $-\ell$. Each term of the sum only depends on the logits and the target of one position, so the loss splits into one loss per position

$$L_n = -\log p_{n,y_n}$$

the negative log of the probability the model gave to the correct token. We take the mean instead of the sum, so the size of the loss does not depend on the batch size. This is the cross-entropy loss

$$L = \frac{1}{N} \sum_{n=1}^N L_n$$

If the model gives the correct token probability 1, its loss is 0. If it gives it probability 0.01, the loss is 4.6. A useful sanity check is that if all logits are 0, every token has probability $1/V$ and the loss is exactly $\ln V$.

### Computing the loss safely

Do not compute $L_n$ from the stored probability. If $p_{n,y_n}$ underflows to 0 we get $-\infty$. Instead subtract the row maximum $m_n = \max_k z_{n,k}$ (this does not change the softmax) and use the *log-sum-exp* form

$$L_n = \log \sum_k e^{z_{n,k} - m_n} + m_n - z_{n,y_n}$$

Every exponent is now at most 0, so nothing overflows, and the largest term of the sum is exactly 1, so the logarithm never sees a 0.

### The gradient

With the softmax plugged in, the loss of one position is

$$L_n = \log \sum_k e^{z_{n,k}} - z_{n,y_n}$$

The derivative of $\log \sum_k e^{z_{n,k}}$ with respect to $z_{n,i}$ is exactly the softmax $p_{n,i}$, and the derivative of $z_{n,y_n}$ is 1 if $i = y_n$ and 0 otherwise. The logit $z_{n,i}$ only appears in $L_n$, so the mean contributes a factor $1/N$ and we get

$$\frac{\partial L}{\partial z_{n,i}} = \frac{1}{N} \big( p_{n,i} - \mathbb{1}[i = y_n] \big)$$

The gradient is the predicted distribution minus the correct one-hot distribution. The logit of the correct token is pushed up by $1 - p_{n,y_n}$, and every other logit is pushed down in proportion to the probability the model wrongly gave it. If the model is already certain and correct, the gradient is zero.

This simple result is why softmax and cross-entropy are always implemented together. Done separately, the softmax would need its full $V \times V$ Jacobian per row.

Whatever you do to the loss in `forward` must be reflected in `backward`. Leaving out the $1/N$ gives a relative error of exactly $(N-1)/(N+1)$ for every element, a typical signature of a missing constant factor.

### A first reduction: `parallel_sum`

The per-row losses must be summed into one number. Many threads adding into one variable would be a data race. The standard library has an algorithm made for exactly this, `std::transform_reduce`, which computes one value per index and combines them in a race-free tree. Add a second helper to `parallel.h`:

```cpp
template <class F>
float parallel_sum(int n, F f);   // returns f(0) + f(1) + ... + f(n-1)
```

built just like `parallel_for`, with `std::transform_reduce(policy, first, last, 0.0f, std::plus<>(), f)`.

### Design

The loss is not a `Layer`. It takes the targets as an extra input and returns a single number. Its `backward` takes no argument, because the loss is the end of the chain. Its output is the $dY$ that starts the backward pass through the whole model.

### Your Task: Implement the loss in `loss.h`

```cpp
struct CrossEntropy
{
    // logits {B, T, V} (or {N, V}), targets holds N = B*T token ids
    float forward(const Tensor& logits, const std::vector<int>& targets);   // mean loss
    Tensor backward();                                                      // dL/dlogits

    Tensor m_probs;               // cached probabilities
    std::vector<int> m_targets;   // cached copy of the targets
};
```

- **Copy the targets** into the member instead of storing a pointer to the caller's vector. The vector may not exist anymore when `backward` is called, and it is only a few kilobytes.
- **Forward.** One index per row. Find the row maximum $m$ with a plain loop (do not call `std::max_element` inside a kernel), then compute and store $e^{z_j - m}$ and their sum, normalise, and write the row's loss in the log-sum-exp form into a $\{N\}$ tensor. Then `parallel_sum` it and divide by $N$.
- **Backward.** Elementwise over all logits, with row and column recovered from the index.

Run `test_loss.cpp`. It first checks the $\ln V$ sanity case and then runs a gradient check on the logits.
