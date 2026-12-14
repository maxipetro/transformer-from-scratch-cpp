# Chapter 6: From layers to a model

Every computational piece exists now. This chapter is about composition, the feedforward block, the transformer block with its residual connections, and the full GPT-2 model with weight tying. There is little new maths, but a few important rules about how gradients combine.

## 6.1 The feedforward block (`feedforward.h`)

After attention has let the tokens exchange information, the feedforward block processes each token on its own:

$$\text{FFN}(x) = \text{Linear}_2\big(\text{GELU}(\text{Linear}_1(x))\big), \qquad \text{Linear}_1: C \to 4C, \quad \text{Linear}_2: 4C \to C$$

```mermaid
flowchart LR
    x["x {B, T, C}"] --> L1["Linear₁<br/>C → 4C"] --> G["GELU"] --> L2["Linear₂<br/>4C → C"] --> y["y {B, T, C}"]
```

The hidden size $4C$ is the GPT convention. A common interpretation is that attention *gathers* information from the context and the feedforward block *processes* it. It holds about two thirds of the parameters of each block.

### Your Task: Implement the feedforward block

```cpp
struct Feedforward : public Layer
{
    Feedforward(int in, int hidden, int out, std::mt19937& gen);

    Tensor forward(const Tensor& x) override;     // chain L1, GELU, L2
    Tensor backward(const Tensor& dy) override;   // chain in reverse
    std::vector<Param*> params() override;        // params of L1 and L2

    LinearLayer L1, L2;
    GELULayer activation;
};
```

This is about 25 lines, all calls to code you have already tested. There is no separate test file for it, it is tested as part of the transformer block in 6.2. If you want, run `grad_check` on a `Feedforward(5, 8, 5, gen)` yourself.

## 6.2 The transformer block (`transformer.h`)

### Residual connections and the residual stream

At the end of chapter 5 we asked whether a token loses its own vector $x_t$, since the attention output only contains values. It would, if the attention output *replaced* $x_t$. Instead it is **added** to it:

$$x_1 = x + \text{Attn}(\text{LN}_1(x)), \qquad y = x_1 + \text{FFN}(\text{LN}_2(x_1))$$

```mermaid
flowchart TB
    x["x"] --> fork1(( ))
    fork1 --> LN1["LayerNorm₁"] --> A["Attention"] --> add1(("+"))
    fork1 -- "residual stream" --> add1
    add1 --> fork2(( ))
    fork2 --> LN2["LayerNorm₂"] --> F["Feedforward"] --> add2(("+"))
    fork2 -- "residual stream" --> add2
    add2 --> y["y"]
```
A helpful picture is the **residual stream**. Each token has one vector running through the whole model, from the embedding to the output. Every sublayer *reads* from the stream (through a LayerNorm), computes something and *adds* its result back. Nothing ever overwrites the stream, so the token's original identity is still present at the last layer, together with everything the layers added.

This also helps training enormously. The derivative of $x + f(x)$ is $1 + f'(x)$, and the "1" gives the gradient a direct path from the loss back to the embeddings, past every sublayer. Without it the gradient would have to pass through every layer's Jacobian in turn, and in deep networks it tends to vanish or explode on the way.

### Pre-LN versus post-LN

The original transformer from 2017 (and BERT) put the LayerNorm *after* the addition, $x \leftarrow \text{LN}(x + \text{Attn}(x))$. That puts a LayerNorm *on* the stream in every block, so there is no clean identity path, and deep post-LN models are hard to train without a careful warmup. GPT-2 and almost every model since use **pre-LN** as above. The stream is never normalised and each sublayer reads a normalised *copy*. Two consequences that we implement:

- The stream leaving the last block has never been normalised, so the model needs one **final LayerNorm** before the output layer (6.3).
- The variance of the stream grows with every addition. GPT-2 counteracts this by initialising the *last* Linear layer of each branch ($L_o$ in attention and $L_2$ in the feedforward block) with standard deviation $0.02/\sqrt{2N}$ instead of $0.02$, where $N$ is the number of blocks.


### Backward: the residual rule

For $y = x + f(x)$, $x$ reaches the output by two routes. By the same fork rule as for $Q, K, V$ in chapter 5, the gradient is the sum

$$dx = dy + f.\text{backward}(dy)$$

where the direct route has derivative 1 and contributes $dy$ itself. Applied to the block in reverse:

$$dx_1 = dy + \text{LN}_2.\text{backward}\big(\text{FFN}.\text{backward}(dy)\big)$$
$$dx = dx_1 + \text{LN}_1.\text{backward}\big(\text{Attn}.\text{backward}(dx_1)\big)$$

```mermaid
flowchart BT
    dy["dy"] --> fork2(( ))
    fork2 --> Fb["Feedforward.backward"] --> LN2b["LayerNorm₂.backward"] --> add2(("+"))
    fork2 -- "residual stream" --> add2
    add2 -- "dx₁" --> fork1(( ))
    fork1 --> Ab["Attention.backward"] --> LN1b["LayerNorm₁.backward"] --> add1(("+"))
    fork1 -- "residual stream" --> add1
    add1 --> dx["dx"]
```

### Your Task: Implement the transformer block

```cpp
struct Transformer : public Layer
{
    Transformer(int C, int H, int N, std::mt19937& gen);   // N = number of blocks, for the init of Lo and L2

    Tensor forward(const Tensor& x) override;
    Tensor backward(const Tensor& dy) override;
    std::vector<Param*> params() override;   // params of all four sublayers

    Attention attention;
    LayerNorm layernorm1;
    Feedforward feedforward;
    LayerNorm layernorm2;
};
```

Members are initialised in their *declaration* order, regardless of the order in the initializer list, so keep both in the same order.

`params()` must reach all four sublayers. If you forget one, the gradient checker silently skips it, and later the optimiser never trains it. You get a model that learns worse, with no error message.

Run `test_transformer.cpp`. Again the test re-fills all weights with a large standard deviation, and $\gamma, \beta$ of both LayerNorms with random values. Here this matters even more. At normal initialisation both branches contribute almost nothing, so the block's output is about $x$ and $dx$ is about $dy$. A bug inside a branch would then only change $dx$ by a tiny amount and the input check would miss it. For the deliberate bug checks, drop one residual `add_inplace` in backward, or call `layernorm2.backward` before `feedforward.backward`.

## 6.3 The full model (`GPT2.h`)

```mermaid
flowchart TB
    ids["token ids {B, T}"] --> emb["Embedding<br/>E[id] + P[t]"]
    emb --> blocks["Transformer block × N"]
    blocks --> lnf["final LayerNorm<br/>output h (cached)"]
    lnf --> out["output projection<br/>logits = h · Eᵀ"]
    out --> logits["logits {B, T, V}"]
    logits --> ce["CrossEntropy<br/>(outside the model)"]
    E[("embedding table E {V, C}<br/>one Param")] -.-> emb
    E -.-> out
```

### Weight tying

The last step maps each token vector to $V$ logits. Instead of a separate output matrix, GPT-2 reuses the embedding table:

$$\text{logits} = h E^T \qquad \{B, T, C\} \cdot \{C, V\} \to \{B, T, V\}$$

which is `matmul_tb(h, E)`. The idea is that "which vector represents this word" and "which vector predicts this word" should be closely related anyway. For a small model it also saves a lot of parameters, with $V = 8192$ and $C = 256$, $E$ has 2.1M parameters, a large part of the model.

Its backward pass follows the two familiar matmul rules, with $E$ in the role of a transposed weight:

$$dh = d\text{logits} \cdot E, \qquad dE \mathrel{+}= d\text{logits}^T \cdot h$$

that is `matmul(dlogits, E)` and `matmul_ta(dlogits, h)`. Later in the same backward pass the embedding layer adds its scatter-add contribution into the same `E.g`. This is exactly the case our `+=` rule was made for, two contributions into one gradient, one `zero_grad` per step.

Two consequences:
- There is no separate output `Param`. Use `embedding.E` directly in all three places, so there is exactly one table.
- `params()` lists $E$ only once, through the embedding. If it appeared twice, the optimiser would update it twice per step.

### Storing the blocks

Store the blocks as `std::vector<std::unique_ptr<Transformer>>`. A plain `std::vector<Transformer>` may move its elements when it grows, which would invalidate every `Param*` collected from them. And since `Layer` has a user-declared destructor, those moves would be full copies. With `unique_ptr` each block stays at a fixed address forever.

### The loss stays outside

The model returns logits. The training loop calls `loss.forward(logits, targets)` and then `model.backward(loss.backward())`. That keeps the model usable for text generation, where there is no loss.

### Your Task: Implement the model

```cpp
struct GPT2
{
    GPT2(int V, int T_max, int C, int H, int N, std::mt19937& gen);

    Tensor forward(const std::vector<int>& ids, int B, int T);   // returns logits {B, T, V}
    void backward(const Tensor& dlogits);   // tied projection, final LN, blocks in reverse, embedding
    std::vector<Param*> params();           // embedding, all blocks, final LN
    void zero_grad();

    Embedding embedding;
    std::vector<std::unique_ptr<Transformer>> blocks;
    LayerNorm final_layernorm;
    Tensor m_h;   // output of the final LayerNorm, cached for dE
};
```

### Testing the whole model

`test_gpt2.cpp` runs three checks on a tiny model ($V = 7$, $C = 6$, $H = 2$, $N = 2$, $T_{\max} = 5$, $B = 2$, $T = 4$):

1. **The $\ln V$ check.** At initialisation the logits are close to 0, so the first loss must be close to $\ln 7 \approx 1.95$. A much larger value means something is scaled wrong.
2. **An end-to-end gradient check** whose scalar loss is the real cross-entropy loss. There is no input gradient to check (the input is token ids), only parameters. This one test checks everything together, a missing contribution to $E$, a block run in the wrong order, a forgotten residual. Perturbing an element of $E$ changes *both* places where $E$ is used, so the numerical gradient automatically contains both contributions.
3. **An accumulation check** with two backward calls on the same `dlogits`.

As before, the weights are re-filled with a larger standard deviation (0.3) before the gradient check, after the $\ln V$ check.

**Choosing $\varepsilon$.** At normal initialisation the residual stream is tiny (around $\pm 0.03$). Nudging one element of it by $\varepsilon = 0.01$ is a third of its size, and the LayerNorms that read the stream react very nonlinearly. The gradient check then reports 10–50% errors on exactly the parameters that write directly into the stream, $E$, $P$ and the biases of $L_o$ and $L_2$. That is approximation error, not a bug. With $\varepsilon = 10^{-3}$ the errors disappear. The lesson is that **$\varepsilon$ must be small relative to the scale of the values it perturbs.** With the re-filled weights the stream is large enough again, and $\varepsilon = 10^{-2}$ gives a maximum relative error around $6 \cdot 10^{-3}$.

For the deliberate bug check, remove the `add_inplace` into `embedding.E.g`. Parameter 0 ($E$) must fail.
