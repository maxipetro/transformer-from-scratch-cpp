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
