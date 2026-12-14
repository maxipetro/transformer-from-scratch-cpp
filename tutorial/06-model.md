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
