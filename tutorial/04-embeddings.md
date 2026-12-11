# Chapter 4: Embeddings

All layers so far take vectors as input. But the actual input of a language model are **token ids**, plain integers like `[464, 3290, 3332]`. The embedding layer turns these ids into vectors and also adds information about where each token sits in the sequence.

## 4.1 Token embeddings

A token id is just a label, and the numbers itself does not represnt anything meaningful. Id 464 is not "close" to id 465 in any meaningful sense, so we cannot feed the raw numbers into a network. Instead, every entry of the vocabulary gets its own learned vector of $C$ numbers. These vectors form a table

$$E: \{V, C\}, \qquad \text{row } v \text{ is the vector for token } v$$

which we call the embedding matrix, and the forward pass is a lookup, for every position we copy the row that belongs to its token id. Mathematically this is the same as multiplying a one-hot vector by $E$, but the lookup skips all the multiplications by zero. During training $E$ learns a geometry where tokens that behave similarly in text end up with similar vectors.

## 4.2 Positional embeddings

The concept of a positional embedding is less obvious, but essential. Attention (chapter 5) compares tokens with each other, and without extra information it treats its input as a *set* wiuthout order rather than a sequence of tokens. The sequences "Dog bites man" and "man bites dog" would be the same. The model needs to know where each token is in the sequence.

GPT-2 uses the simplest solution, a second learned table with one vector per *position*,

$$P: \{T_{\max}, C\}, \qquad \text{row } t \text{ is the vector for "being at position } t\text{"}$$

and the output for token id $v$ at position $t$ is simply the sum of the embedding vector and the positional vector:

$$x_{b,t} = E_{v} + P_{t}$$

Here, $T_{\max}$ is the **context length**, the longest sequence the model can handle. A position beyond $T_{\max}-1$ has no learned vector. (There are fancier schemes, like the fixed sinusoidal positions of the original transformer paper or rotary embeddings used in most modern models. Learned positions are the simplest and work well at our scale.)


## 4.3 Forward kernel

## 4.3 Forward kernel

The forward pass is purely elementwise, one index per element of the output $\{B, T, C\}$ and a parallel loop over all of them. The index is a single number, but we can compute the row, feature and position from it:

```
r = idx / C          the row, r = b·T + t
c = idx % C          the feature
t = r % T            the position within its sequence
y[idx] = E[ids[r]·C + c] + P[t·C + c]
```

Make sure you see why `t = r % T`. The row $r$ counts through all positions of sequence 0, then of sequence 1 and so on, so the position repeats every $T$ rows.

# 4.4 Backward: scatter-add and a data race

The incoming gradient $dy$ has shape $\{B, T, C\}$. There is no input gradient because token ids are discrete, so "how does the loss change when the id changes slightly" means nothing. We only need the gradients of $P$ and $E$.

**dP** is easy. Each position vector was added to row $t$ of *every* sequence in the batch, so it is shared across the batch:

$$dP_{t,c} = \sum_b dy_{b,t,c}$$

To implement this, we need one index per $(t, c)$ pair and a serial loop over $b$. Note that this launches $T \cdot C$ indices, one per *output* element, not $B \cdot T \cdot C$. A general rule for every reduction kernel is to **launch one index per output element and loop over the dimension that is summed.**

**dE** is where it gets interesting. Row $v$ of $E$ receives gradient from *every position where token $v$ appears*:

$$dE_{v,c} = \sum_{r\,:\,\text{ids}[r] = v} dy_{r,c}$$

The natural approach, parallel over positions $r$ with `dE[ids[r]][c] += dy[r][c]`, is a **data race**. This kind of operation is called a *scatter-add*. Common tokens like "the" or "," appear many times in a batch, so many threads would add into the same row at the same time and updates would be lost. Worse than in the Linear layer, *which* threads collide depends on the data. A test can pass by luck if no token happens to repeat.

There are several ways around it:

| Approach | Race-free? | Cost |
|---|---|---|
| Parallel over vocabulary rows $v$, search all positions for matches | yes | $V \cdot C$ indices each scanning all $B \cdot T$ positions, far too slow |
| Atomics (`std::atomic_ref<float>` with `fetch_add`) | yes | more complex, slow under contention on frequent tokens |
| **Parallel over the $C$ features, serial over positions** | **yes, by construction** | minimal work, only $C$-way parallelism |

We use the third option. Index $c$ loops over all $B \cdot T$ positions and does `dE[ids[r]·C + c] += dy[r·C + c]`. Different indices always write *different columns* of $dE$, so collisions are impossible regardless of the data. Its weakness is that it only uses $C$ threads, but this kernel is tiny compared to the matmuls.

As always, accumulate with `+=`. This is even more important here, because in chapter 6 the embedding matrix $E$ will receive a second gradient contribution from the output layer.

## 4.5 Your Task: Implement the embedding (`embedding.h`)

Like the loss, the embedding does not fit the `Layer` interface. Its input is a list of ids, not a tensor, and it has no input gradient. Both tables live in one struct:

```cpp
struct Embedding
{
    Embedding(int V, int T_max, int C, std::mt19937& gen);   // E, P ~ N(0, 0.02)

    Tensor forward(const std::vector<int>& ids, int B, int T);   // returns {B, T, C}
    void backward(const Tensor& dy);                             // only fills E.g and P.g
    std::vector<Param*> params();                                // {&E, &P}

    Param E;   // {V, C}
    Param P;   // {T_max, C}
};
```

- **Cache a copy of the ids** for the backward pass, for the same lifetime reasons as the targets in the loss.
- **Assert** that `ids.size() == B * T`, that `T <= T_max`, and that every id is in $[0, V)$. An out-of-range id does not crash, it silently reads another token's row or memory outside the table. Checking a few thousand integers costs nothing compared to a single matmul.
- **Inside kernels use `idsp[r]`, a raw pointer, never `ids[r]`.** Using the vector itself would capture a copy of the whole vector into the lambda.

Run `test_embedding.cpp`. Look at how the test data is chosen, it is just as important as the test itself:

- the ids `{3, 1, 3, 3, 0, 1, 6, 3}` **repeat**, otherwise the scatter-add logic is never really tested
- vocabulary rows 2, 4 and 5 are never used, so their gradient must be exactly 0
- $T = 4 < T_{\max} = 6$, so the rows 4 and 5 of $P$ must get zero gradient too.

For the deliberate bug check, use the race-prone version (parallel over positions). It may well still pass on the CPU with these tiny sizes, because collisions are rare and depend on timing. That is exactly what makes races so nasty, and why "race-free by construction" beats "seems to work".
