# Chapter 7: Making the model learn

So far the model only *computes* gradients. In this chapter we use them. The optimiser turns gradients into weight updates, the training loop repeats that many times, and a first experiment shows that the whole pipeline can learn.

## 7.1 Why plain gradient descent is not enough

The simplest way to learn is ordinary gradient descent with update rule $w \leftarrow w - \text{lr} \cdot g$, with one learning rate for all parameters. For transformers this works poorly:

- **Gradient scales differ enormously.** The embedding row of a rare token only gets a small gradient in the few batches where the token appears. LayerNorm gains, attention weights and biases all live on different scales. A single learning rate that is safe for the large gradients is far too small for the small ones.
- **Mini-batch gradients are noisy.** Each batch only gives an estimate of the true gradient, and its direction jumps around from step to step.

## 7.2 Adam

Adam keeps two running averages *per parameter element*:

$$m \leftarrow \beta_1 m + (1 - \beta_1) g \qquad\text{(momentum: the smoothed gradient)}$$
$$v \leftarrow \beta_2 v + (1 - \beta_2) g^2 \qquad\text{(the smoothed squared gradient, a per-element scale)}$$

and updates

$$w \leftarrow w - \text{lr} \cdot \frac{\hat{m}}{\sqrt{\hat v} + \epsilon}$$

$m / \sqrt v$ is roughly "the gradient divided by its own typical size". So every parameter moves by a step of about `lr`, whether its raw gradients are $10^{-5}$ or $10$. And since $m$ averages over many steps, the noise of single batches partly cancels.

**Bias correction.** $m$ and $v$ start at 0, so in the first steps they are biased towards 0. After one step $m = (1 - \beta_1) g$, only 10% of the gradient for $\beta_1 = 0.9$. Adam corrects this with the step count $t$:

$$\hat m = \frac{m}{1 - \beta_1^t}, \qquad \hat v = \frac{v}{1 - \beta_2^t}$$

At $t = 1$ this gives exactly $\hat m = g$ and $\hat v = g^2$, so the first update is $\text{lr} \cdot g/|g|$, so every element moves by exactly `lr`, in the direction that lowers the loss. We will use this as a test.

## 7.3 AdamW: weight decay done right

*Weight decay* shrinks weights slightly towards zero every step, a mild regulariser that keeps weights from growing without bound. The original way was to add $\lambda w$ to the gradient. But with Adam that term gets divided by $\sqrt{\hat v}$ too, so parameters with large gradients barely decay and parameters with small gradients decay strongly. **AdamW** *decouples* the decay and applies it directly to the weights:

$$w \leftarrow w - \text{lr}\left(\frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda w\right)$$

The GPT convention is to decay only the 2D weight matrices (Linear weights, $E$ and $P$) and not biases or LayerNorm $\gamma, \beta$, because shrinking a bias or a LayerNorm gain has no regularising meaning. A simple rule is to **decay a parameter if and only if its shape is 2D.**

Typical values for small GPT models:

| Setting | Value |
|---|---|
| lr (peak) | $3 \cdot 10^{-4}$ to $10^{-3}$ |
| $\beta_1$ | 0.9 |
| $\beta_2$ | 0.95 (GPT style, 0.999 is the classic default) |
| $\epsilon$ | $10^{-8}$ |
| $\lambda$ | 0.1 |

### Implementation notes

- **State per parameter.** Add two tensors `m` and `v` to `Param`, zero-initialised with the shape of `w`. Every weight now needs four floats, value, gradient and two moments. That is 16 bytes per parameter, the number we used to estimate the memory of our model in chapter 0.
- **`step()`** increments $t$ **first** (at $t = 0$ the bias corrections would divide by zero), computes the two correction factors **once** on the host, then runs one elementwise `parallel_for` per parameter.
- **Captures.** Copy the hyperparameters into local variables before the lambda. Using the members inside the lambda would capture `this`.

## 7.4 Gradient clipping

Occasionally a batch produces a huge gradient. One such spike can push the weights far off and corrupt Adam's running averages for many steps. **Gradient clipping** caps the length of the update. Treat all gradients of all parameters as one long vector and compute its norm

$$\|g\| = \sqrt{\sum_\text{params}\sum_\text{elements} g^2}$$

If $\|g\| > \text{max\_norm}$ (usually 1.0), multiply every gradient by $\text{max\_norm}/\|g\|$. The direction is unchanged, only the length is capped. Use `parallel_sum` for the sums of squares, one call per parameter. Return the norm. Printed during training it is one of the best health indicators, and a norm that suddenly jumps often comes right before a loss spike.

Clipping has to happen **between** `backward` and `step()`, so it is a separate function, not part of the optimiser.

## 7.5 Learning rate schedule

For long runs the learning rate should not be constant:

- **Warmup.** Rise linearly from almost 0 to the peak over the first few hundred steps. Early on, Adam's $v$ rests on very few samples, so its step sizes are unreliable.
- **Cosine decay.** Then lower it smoothly along half a cosine to about 10% of the peak at the end. Smaller steps late in training let the model settle into a good region.

$$\text{lr}(t) = \begin{cases} \text{max\_lr} \cdot \frac{t + 1}{\text{warmup}} & t < \text{warmup} \\[4pt] \text{min\_lr} + \tfrac{1}{2}(\text{max\_lr} - \text{min\_lr})\left(1 + \cos\left(\pi \cdot \frac{t - \text{warmup}}{\text{max\_steps} - \text{warmup}}\right)\right) & \text{warmup} \le t < \text{max\_steps} \\[4pt] \text{min\_lr} & t \ge \text{max\_steps}\end{cases}$$

The last case matters, because the cosine is periodic, and without the clamp the learning rate would rise again after `max_steps`. The schedule is a training decision, not an optimiser decision, so it is a free function, and the training loop sets `optimizer.lr` before each step. Use `std::numbers::pi_v<float>` from `<numbers>` instead of the non-standard `M_PI`.

## 7.6 Your Task: Implement the optimiser (`adamw.h`, `param.h`)

Add `Tensor m, v;` to `Param` and create them in its constructor. Then in `adamw.h`:

```cpp
float clip_grad_norm(const std::vector<Param*>& params, float max_norm);   // returns the norm

float lr_at(int t, int warmup_steps, int max_steps, float max_lr, float min_lr);

struct AdamW
{
    AdamW(std::vector<Param*> params, float lr, float beta1, float beta2, float eps, float weight_decay);
    void step();

    std::vector<Param*> params;
    float lr, beta1, beta2, eps, weight_decay;
    int t = 0;   // step counter for the bias correction
};
```

Run `test_adamw.cpp`. It minimises $\sum (w - 3)^2$ for a single parameter of shape $\{5\}$ by setting the gradient $2(w - 3)$ by hand. It checks two things. After the **first** step every element moved by exactly `lr` (this catches any mistake in the bias correction, which the convergence check alone would not find), and after 500 steps every element is close to 3.

Print `lr_at` for a few steps (0, warmup−1, warmup, the middle of the decay and max_steps) and check that you get about 0, max, max, (max+min)/2 and min.

## 7.7 The training step

```mermaid
flowchart LR
    F["forward<br/>logits = model(ids)"] --> L["loss.forward"]
    L --> Z["zero_grad"]
    Z --> B["model.backward(loss.backward())"]
    B --> C["clip_grad_norm"]
    C --> S["optimizer.lr = lr_at(step)<br/>optimizer.step()"]
    S -- "next batch" --> F
```

`zero_grad` can go anywhere between the previous step and this backward pass. Placing it right before backward makes the rule visible, gradients of one step must never leak into the next.

## 7.8 The first proof of life: memorise one sentence

Before training on real data, check that the pipeline can learn anything at all. The simplest test is **overfitting**, training on one short text again and again until the model knows it by heart. If the loss does not drop to almost zero, something is broken, and it is much easier to find now than in a long run.

**Tokens without a tokeniser.** Use the raw bytes of a string as token ids, so $V = 256$ and each character is one token. (Convert through `unsigned char`, because `char` is signed on x86, and any byte above 127 would become a negative id. It does not matter for an ASCII sentence, but it will in chapter 8.)

**Inputs and targets.** Next-token prediction means the target at each position is the *following* token:

```
text    = t h e _ q u i c k ...
inputs  = text[0 … n−2]
targets = text[1 … n−1]
```

At position $t$ the model sees `inputs[0…t]` and must predict `targets[t] = text[t+1]`. The causal mask guarantees that it cannot peek at the answer.

### Your Task: run `test_overfitting.cpp`

It trains a model with $V = 256$, $C = 32$, $H = 4$, $N = 2$ on "the quick brown fox jumps over the lazy dog" with a constant learning rate of $10^{-3}$ and no weight decay (we *want* it to memorise). You should see:

- at step 0 a loss close to $\ln 256 \approx 5.55$,
- a quick drop in the first ~50 steps,
- after a few hundred steps a loss near 0.

At the end the model generates the sentence back greedily. It starts with the first character, runs the model, takes the most likely next byte from the **last row** of the logits, appends it and repeats. If everything works, it writes the full sentence. This is the first time your transformer produces text.

When it does not work, the symptoms point to the cause:

| Symptom | Likely cause |
|---|---|
| loss stays at $\ln V$ | parameters do not update, missing from `params()`, lr is 0, `step()` writes to the wrong buffer |
| loss becomes NaN | lr too large, missing $\epsilon$, bias correction dividing by 0 |
| loss drops, then shoots up | lr too large, try $3 \cdot 10^{-4}$ |
| loss decreases very slowly | lr too small, or the norm is clipped at every step |
