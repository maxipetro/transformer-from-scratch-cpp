# Chapter 5: Causal multi-head self-attention

We will now build the heart of the transformer, the attention mechanism. This is the hardest chapter of the tutorial. We take it slowly, first we descuss what attention computes for one head, then multiple heads and the memory layout, then the forward kernels and finally the backward pass.

## 5.1 The problem attention solves

So far every layer processes each token in isolation. After embedding, LayerNorm, Linear and GELU, the vector for "sat" in "the cat sat" knows nothing about "cat". But predicting the next word requires context, since what comes after "sat" depends on who sat, and on everything before.

Attention is the **only** place in the model where tokens exchange information. Each token gathers information from the tokens before it, in a way that the model learns, which earlier tokens are relevant, and what to take from them.


## 5.2 Queries, keys and values

Each token's vector $x_t$ (a row vector of length $C$, see the note below) is projected three times by learned matrices $W_q, W_k, W_v \in \mathbb{R}^{C \times d}$ called the *query*, *key* and *value* matrices, producing three new vectors

$$q_t = x_t W_q \quad\text{"what am I looking for?"}$$
$$k_t = x_t W_k \quad\text{"what do I contain, as seen by others?"}$$
$$v_t = x_t W_v \quad\text{"what do I hand over if someone attends to me?"}$$

each of length $d$, the *head dimension*. Think of a soft dictionary lookup where the query is what you search for, each key is a label on a stored item and the value is the item itself. Instead of returning the single item whose key matches best, attention returns a *weighted mix* of all items.

> **A note on conventions.** In this tutorial every vector is a **row** vector, a row of some $\{T, \cdot\}$ matrix. This matches our row-major tensors and the Linear layer $Y = XW$. Many textbooks use column vectors and write $q_t = W_q' x_t$ with $W_q' = W_q^T$. It is the same computation, transposed. PyTorch's `nn.Linear` stores its weight as $\{\text{out}, \text{in}\}$ for this reason, which is a common source of confusion when reading other code.


### The four steps for one token $t$

**1. Scores.** Compare the query of $t$ with the key of every position $u$:

$$s_{t,u} = \frac{q_t \cdot k_u}{\sqrt d}$$

**2. The causal mask.** Only positions $u \le t$ are allowed. The model is trained to predict token $t+1$ from tokens $0, \dots, t$. If position $t$ could see later tokens it could simply read off the answer, and it would learn nothing useful for generating text, where the future does not exist yet. This is what "causal" and "decoder" mean.

**3. Weights.** We take a softmax over the allowed positions:

$$a_{t,u} = \frac{e^{s_{t,u}}}{\sum_{u' \le t} e^{s_{t,u'}}} \qquad (u \le t)$$

The mask must be applied *before* the softmax. Zeroing entries afterwards would leave rows that do not sum to 1, so the output would no longer be a weighted average.

**4. Output.** The weighted average of the values:

$$o_t = \sum_{u \le t} a_{t,u}\, v_u$$

![Attention weights](img/attention-weights.svg)


### Why divide by $\sqrt d$?

If $q$ and $k$ have independent entries with variance 1, their dot product sums $d$ terms and has variance $d$. With $d = 64$ the scores would typically be around $\pm 8$, and the softmax of numbers that far apart is nearly one-hot. In that saturated region the gradients nearly vanish and learning stalls. Dividing by $\sqrt d$ brings the variance back to 1.

### Matrix form for one sequence

Stacking all $T$ tokens as rows:

$$S = \frac{Q K^T}{\sqrt d} \;\; \{T, T\}, \qquad A = \text{causal\_softmax}(S) \;\; \{T, T\}, \qquad O = A V \;\; \{T, d\}$$

$A$ is lower triangular:

![Causal attention matrix](img/causal-mask.svg)

Row 0 has a single allowed entry, and a softmax over one number is always 1. So $o_0 = v_0$, no matter what $q_0$ and $k_0$ are. The first token can only attend to itself.

### Attention is quadratic

$S$ and $A$ have $T^2$ entries per sequence (and per head), while $Q$ has only $T \cdot d$. Doubling $T$ doubles $Q$ but *quadruples* $S$. All other layers of the model grow linearly with $T$, so for long sequences attention dominates both compute and memory. This is why long-context models need special techniques such as FlashAttention, which never stores $S$ in full. At our scale ($T = 128$ to $256$) this is no problem, but it is the reason not to raise $T_{\max}$ carelessly.

### Exercises

1. Why do $q$, $k$ and $v$ all come from the same $x$? (That is what *self*-attention means.) What would change if keys and values came from a different sequence? (Look up *cross-attention*.)
2. Write out $o_0$ and $o_1$ in terms of $v_0$, $v_1$ and the scores. Why does $o_0$ not depend on any query or key?
3. Doesn't token $t$ lose its own vector $x_t$, since $o_t$ only contains values? (Answer in chapter 6, the residual connection.)

## 5.3 Multiple heads and the memory layout

### Why multiple heads

A single head produces one set of weights per token, one opinion about which earlier tokens matter. But a token usually needs several kinds of context at once, for a verb maybe its subject, the previous word and the last punctuation mark. **Multi-head attention** runs $H$ heads in parallel, each with its own projections and its own attention pattern, each with dimension $d = C/H$. The $H$ outputs of size $d$ are concatenated back to size $C$, and a final **output projection** $W_o$ $\{C, C\}$ mixes information across heads.

### All heads at once

We do not need $H$ separate Linear layers per projection, one Linear layer mapping $C \to C$ computes the queries of *all* heads at once. Its output columns $h \cdot d, \dots, h \cdot d + d - 1$ are exactly the query of head $h$, and the same goes for keys and values. So the attention layer is built from **four Linear layers we already have** plus a new middle part, the *attention core*:

```mermaid
flowchart TB
    x["x {B, T, C}"] --> Lq["Lq: Linear C→C"]
    x --> Lk["Lk: Linear C→C"]
    x --> Lv["Lv: Linear C→C"]
    Lq -- "Q {B, T, C}" --> core["attention core<br/>scores, causal softmax, weighted sum<br/>(per head)"]
    Lk -- "K {B, T, C}" --> core
    Lv -- "V {B, T, C}" --> core
    core -- "O {B, T, C}" --> Lo["Lo: Linear C→C"]
    Lo --> y["y {B, T, C}"]
```

This is where the modular design pays off. Forward, backward, caching and gradients of the four Linear layers already work and are tested. The only new code is the core.

### Reading $\{B, T, C\}$ as $\{B, T, H, d\}$

A tensor $\{B, T, C\}$ can be read as $\{B, T, H, d\}$ without moving any data, because the $C$ features of each token are just $H$ consecutive blocks of $d$. Element $(b, t, h, i)$ sits at

$$(b \cdot T + t)\cdot C + h \cdot d + i$$

Many implementations physically rearrange $Q, K, V$ into $\{B, H, T, d\}$ so each head is contiguous. That costs doing extra transpose kernels in the forward and backward passes. We skip it and compute the offset directly, which is the same idea as the transposed matmuls, where the transpose lived only in the index formula.

The attention weights get their own tensor $A$ of shape $\{B, H, T, T\}$, one $T \times T$ matrix per sequence and head. Element $(b, h, t, u)$ sits at

$$((b \cdot H + h)\cdot T + t)\cdot T + u$$

## 5.4 Forward kernels

**Kernel 1 (score and softmax (fused)).** It runs in parallel, one index per *row* of $A$, that is per $(b, h, t)$. With $B = 16$, $H = 6$, $T = 256$ that is about 25k indices, which gives us plenty of parallelism. The row index $x = (b \cdot H + h)\cdot T + t$ *is* the row number of $A$, so the row starts at `Ap + x*T`. Inside, a serial loop over $u = 0, \dots, t$:

1. compute $s = (q_t \cdot k_u)/\sqrt d$ as a $d$-long dot product, store it into the row of $A$ and keep track of the maximum,
2. replace each entry by $e^{s - \max}$ and sum,
3. multiply each entry by the inverse sum.

This is the same pattern as the loss forward. Three things to watch out for:
- the loops run over **$u \le t$** (including the diagonal)
- the key is read at position **$u$**, the query at position $t$
- the maximum must start at the lowest float (`std::numeric_limits<float>::lowest()`), not at 0, or rows with only negative scores break.

Leave the entries $u > t$ at zero. That requires a freshly zeroed $A$ on every call, so do not reuse it with `resize`.

Row pointers make this kernel much easier to get right:

```cpp
float*       Ar = Ap + x * T;                          // row t of A for (b, h)
const float* qt = Qp + (b * T + t) * C + h * d;        // query of token t, head h
// inside the u-loop:
const float* ku = Kp + (b * T + u) * C + h * d;        // key of token u, head h
```

**Kernel 2, output.** One index per element of $O$ $\{B, T, C\}$, decoded into $(b, t, h, i)$ with $c = x \bmod C$, $h = c / d$, $i = c \bmod d$:

$$O[b, t, h, i] = \sum_{u \le t} A[b, h, t, u] \cdot V[b, u, h, i]$$

## 5.5 Backward

The backward pass runs the forward steps in reverse:

```mermaid
flowchart BT
    dy["dy"] --> Lob["Lo.backward"]
    Lob -- "dO" --> coreb["core backward<br/>3 kernels"]
    coreb -- "dQ" --> Lqb["Lq.backward"]
    coreb -- "dK" --> Lkb["Lk.backward"]
    coreb -- "dV" --> Lvb["Lv.backward"]
    Lqb --> sum(("+"))
    Lkb --> sum
    Lvb --> sum
    sum --> dx["dx"]
```

### The fork at $x$

$x$ was used *three times*, once by each of $L_q$, $L_k$ and $L_v$. The loss depends on $x$ through $Q(x)$, $K(x)$ and $V(x)$, and by the multivariable chain rule

$$\frac{dL}{dx} = \frac{\partial L}{\partial Q}\frac{\partial Q}{\partial x} + \frac{\partial L}{\partial K}\frac{\partial K}{\partial x} + \frac{\partial L}{\partial V}\frac{\partial V}{\partial x}$$

Each term is what one of `Lq/Lk/Lv.backward` returns. **Whenever a quantity is used more than once, its gradient is the sum over its uses.** Every sum in our backward passes so far was this rule. Note that `Lo.backward` is *not* part of this sum. It returns $dO$, the gradient of the core's output, and has to run first.


**The Ccore.** The forward core was $S = QK^T/\sqrt d$, $A = \text{causal\_softmax}(S)$, $O = AV$.

**$O = AV$** is a matmul, exactly like the Linear layer:

$$dA = dO\, V^T, \qquad dV = A^T dO$$

**Softmax.** For one row $a = \text{softmax}(s)$, each $a_u$ depends on every $s_w$ through the shared denominator. With the quotient rule

$$\frac{\partial a_u}{\partial s_w} = a_u(\delta_{uw} - a_w)$$

and the chain rule summing over $u$:

$$ds_w = \sum_u da_u\, a_u(\delta_{uw} - a_w) = a_w\Big(da_w - \sum_u a_u\, da_u\Big)$$

So per row we need one dot product $\sum_u a_u\, da_u$, then an elementwise formula. The mask takes care of itself, because for $u > t$ we have $a_u = 0$, so $ds_u = 0$.

**$S = QK^T/\sqrt d$** is again a matmul:

$$dQ = \frac{dS\, K}{\sqrt d}, \qquad dK = \frac{dS^T Q}{\sqrt d}$$

**Index form.** Writing all of this in index form we get:

$$dA[t,u] = \sum_i dO[t,h,i]\, V[u,h,i] \quad (u \le t)$$
$$dS[t,u] = A[t,u]\Big(dA[t,u] - \sum_{u' \le t} A[t,u']\, dA[t,u']\Big)$$
$$dQ[t,h,i] = \frac{1}{\sqrt d}\sum_{u \le t} dS[t,u]\, K[u,h,i]$$
$$dK[u,h,i] = \frac{1}{\sqrt d}\sum_{t \ge u} dS[t,u]\, Q[t,h,i], \qquad dV[u,h,i] = \sum_{t \ge u} A[t,u]\, dO[t,h,i]$$

Notice the sum ranges of $dK$ and $dV$, they run over **$t \ge u$**. The key and value of token $u$ were used by every *later* token $t$, so their gradients collect contributions from all of those.

### Three race-free kernels

Again the rule is one index per output element, loop over what is summed.

1. **dS.** One index per row $(b, h, t)$, like forward kernel 1. The first loop computes $dA[t,u]$ for $u \le t$, stores it in the row of $dS$, and accumulates $\sum A \cdot dA$ in a local. The second loop overwrites each entry with $dS[t,u]$.
2. **dQ.** One index per element $(b, t, h, i)$, loop over $u \le t$.
3. **dK and dV together.** One index per element $(b, u, h, i)$, loop over $t$ from $u$ to $T-1$, two local sums.

These are fresh tensors, not parameter gradients, so a plain `=` is right here. The `+=` happens inside the Linear layers.

**Activations versus parameters.** $Q, K, V, A$ are *activations*, computed from the input on each forward pass and cached for backward. They are plain `Tensor` members, not `Param`s. The test for any tensor is whether it still mean anything once the current batch is gone. If yes, it is a parameter. $dQ$, $dK$, $dV$, $dS$ are only needed inside one `backward` call, so they are local variables.

## 5.6 Your Task: Implement attention (`attention.h`)

```cpp
struct Attention : public Layer
{
    Attention(int C, int H, std::mt19937& gen);    // asserts C % H == 0

    Tensor forward(const Tensor& x) override;      // x: {B, T, C}
    Tensor backward(const Tensor& dy) override;
    std::vector<Param*> params() override;         // params of Lq, Lk, Lv, Lo

    LinearLayer Lq, Lk, Lv, Lo;
    int m_H;                      // number of heads
    Tensor m_Q, m_K, m_V;         // {B, T, C}, cached for backward
    Tensor m_A;                   // {B, H, T, T}, cached for backward
};
```

`LinearLayer` has no default constructor, so the four layers must be created in the constructor's initializer list.

### Testing

Test the forward pass first, before writing any backward code. `test_attention.cpp` does three things:

1. It compares $A$ and the output with a plain serial reference implementation that loops over $b, h, t, u$ directly from the formulas. This catches index errors in the two forward kernels.
2. It checks that every row of $A$ sums to 1 over $u \le t$ and is 0 for $u > t$.
3. It runs `grad_check` and `accumulation_check` on the whole layer.

One detail about the gradient check. At initialisation the weights are tiny (0.02), so $Q$ and $K$ are tiny, all scores are about 0 and $A$ is nearly uniform. A bug in the softmax backward could hide in those flat rows. The test therefore re-fills the weights of $L_q$ and $L_k$ with a much larger standard deviation (0.5) to make the attention patterns clearly uneven.

**A gradient that is exactly zero.** You will notice that the bias of $L_k$ always has a gradient of (numerically) zero. That is not a bug. The key bias $b_k$ adds $q_t \cdot b_k$ to the scores, and that term is the *same* for every $u$ in row $t$. A softmax does not change when a constant is added to the whole row. So $b_k$ has no effect on the output at all, and its true gradient is 0. Your backward pass agrees, its gradient is $\sum_u dK[u]$, which contains $\sum_u dS[t,u] = \sum_u A(dA - \sum A\,dA) = 0$. This is why the gradient checker only counts an element as failed if it is wrong in absolute *and* relative terms, since two pieces of noise around zero always have a relative error near 1.

For the deliberate bug check, drop the $-\sum A\,dA$ term in kernel 1, or let kernel 3 start at $t = u+1$. Both must fail clearly.
