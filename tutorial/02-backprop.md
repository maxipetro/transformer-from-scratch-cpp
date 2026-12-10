# Chapter 2: Layers, backpropagation and gradient checking

So far we can store numbers and multiply matrices. In this chapter we build the first real layer of a neural network, the Linear layer, and the single most important tool of the whole tutorial: the **gradient checker**. Every layer we write from now on will be verified with it before we use it.

## 2.1 What a backward pass has to do

Training a network means changing its weights so that a scalar loss $L$ gets smaller. We have not define yet what this loss is, but we can think of it for now as measuring somehow the difference between the predicted output and the true output that is given by the training data. This loss $L$ will be a single number and it depends on all parameters of our model, in particulkar its weights. In order to minimise $L$, we need the gradient of $L$ with respect to every weight. For this we will use the *chain rule* which lets us split this job into small local pieces, one per layer.

To understand this, think of $L$ as a function of the output $Y_L$ of the last layer and we think of $Y$ as a function of the output $Y_{L-1}$ of the previous layer and of the weights $W_{L-1}$ of that layer, and so on. Let $W_n$ be the weights of the layer $n$. Then $L$ is a function of $Y_n$, which is a function of $W_n$ and $X = Y_{n-1}$, i.e. $L(Y_n(W_n, X))$. Let us drop the subscripts for readability. 

Typically $X$ and $Y$ are matrices representing a batch of data. Thus, we will absue notation and be writing $\frac{\partial L}{\partial Y}$ as a matrix of the same shape as $Y$ with 

$$(\frac{\partial L}{\partial Y})_{ij}:= \frac{\partial L}{\partial Y_{ij}}$$

and similar for $\frac{\partial L}{\partial W}$ and $\frac{\partial L}{\partial X}$. 

What backrogation does is to compute for the layer two things from $dY$:

1. $dX = \partial L / \partial X$, which it **returns** to the previous layer. For that layer it is its own $dY$.
2. $dW = \partial L / \partial W$, which it **adds** to the gradient of its own parameters.

This is done via the chain rule and the exact formula depends on the specific form of the layer. The pattern is roughly this: since $L$ is a function of $Y$, which is a function of $X$ and $W$. We can compute $dX$ and $dW$ from computing $dY$ and computing the derivatives $\frac{\partial Y}{\partial X}$ and $\frac{\partial Y}{\partial W}$, which are specific to the layer. Don't worry if this is not clear yet, you will see it in action below for the linear layer.

A layer never needs to know what the loss is or which layers come after it. It only needs $dY$. This is what makes a modular design possible. We can stack layers like building blocks and the gradients flow back through them in reverse order.

A sanity rule that we will use over and over is that **a gradient always has exactly the shape of the thing it is the gradient of.** If a derived formula produces a different shape, it is wrong.

## 2.2 The `Layer` interface (`layer.h`)

Every layer has the same three-part interface:

```cpp
struct Layer
{
    virtual Tensor forward(const Tensor& x) = 0;
    virtual Tensor backward(const Tensor& dy) = 0;
    virtual std::vector<Param*> params() { return {}; }
    virtual void zero_grad();      // calls zero_grad() on every Param in params()
    virtual ~Layer() = default;
};
```

Some design decisions behind this:

- **`backward` only takes `dy`.** Everything else it needs, for example the input $X$, is cached by `forward`. So `forward` has a side effect, it stores what `backward` will need. This means `backward` always refers to the most recent `forward` call.
- **`params()` returns pointers** to all trainable parameters of the layer. The optimiser and the gradient checker only use this function and never need to know what kind of layer they deal with. Layers without parameters (like GELU later) simply use the default empty list.
- **Here we do need a virtual destructor.** Layers will be stored through base class pointers, and deleting through a base pointer without a virtual destructor is undefined behaviour. This is the opposite advice to the `Tensor` class, where we wrote no destructor at all (rule of zero). `Tensor` is a value type that is moved around all the time, a layer is created once and lives for the whole program.
- **Virtual calls are fine here.** They happen on the host, once per layer per step. Only the lambda bodies inside `parallel_for` run on the GPU, and those never call a virtual function.

### Accumulating gradients

There is one rule that every layer must follow. **Backward passes add (`+=`) into the gradient, they never overwrite it (`=`).** There are two reasons for this:

- **Weight sharing.** In chapter 6 the embedding matrix will be used in two places of the model. Its gradient then has two contributions, which must be added.
- **Gradient accumulation.** With limited GPU memory you might want to compute the gradient of several small batches and sum them before taking one optimiser step.

The consequence is that the training loop must call `zero_grad()` on all parameters before each backward pass.

## 2.3 The Linear layer (`layer.h`)

### Forward

A Linear layer computes

$$Y = X \cdot W + b \qquad X: \{M, K\}, \quad W: \{K, N\}, \quad b: \{N\}, \quad Y: \{M, N\}$$

Here $M$ is the number of rows of $X$. Using the rows trick from chapter 1, a $\{B, T, K\}$ input is simply a matrix with $M = B \cdot T$ rows, so the same layer works for 3D inputs without any changes. The bias $b$ is *broadcast*, the same vector is added to every row.

We store $W$ with shape $\{\text{in}, \text{out}\} = \{K, N\}$, so the forward pass is a plain `matmul` with no transpose.

### Backward

Here is where we now use the chain rule. Write out one output element:

$$Y_{ij} = \sum_k X_{ik} W_{kj} + b_j$$

and ask for each input *which outputs does it influence?* 

**dX.** $X_{ik}$ appears in every $Y_{ij}$ of row $i$, once for each $j$, multiplied by $W_{kj}$. Thus, by the multivariable chain rule (recall that $L(Y_{ij}(X_{ik}))$ is the fucntion we are looking at), its total effect on the loss is a sum over $j$:

$$dX_{ik} = \sum_j dY_{ij} W_{kj} \qquad\Longrightarrow\qquad dX = dY \cdot W^T$$

Make sure that you understand why thats the case, if you are unclear about the chain rule, try to read more about it on the usual ressources or ask an LLM to explain it to you.

**dW.** $W_{kj}$ appears in $Y_{ij}$ for every row $i$, because all tokens share the same weights. So we sum over all rows:

$$dW_{kj} = \sum_i X_{ik}\, dY_{ij} \qquad\Longrightarrow\qquad dW = X^T \cdot dY$$

**db.** $b_j$ is added to $Y_{ij}$ in every row with a factor of 1:

$$db_j = \sum_i dY_{ij}$$

Check the shapes. $dX$ is $\{M, N\} \cdot \{N, K\} = \{M, K\}$, $dW$ is $\{K, M\} \cdot \{M, N\} = \{K, N\}$ and $db$ is $\{N\}$. And now we see why we built the transposed matmuls in chapter 1, $dX$ is exactly `matmul_tb(dy, W)` and $dW$ is exactly `matmul_ta(x, dy)`.

The general lesson, which will come back in LayerNorm, the embeddings and attention, is that **a parameter that is shared across rows gets a gradient that sums over the rows.**

### Kernel design

- **Bias in forward.** One index per output element, element `i` adds `b[i % N]`.
- **db.** We need a column sum. The natural idea, one index per element of `dy` doing `db[i % N] += dy[i]`, is a **data race**. Many threads would add into the same `db[j]` at the same time and updates would be lost. Instead use one index per *column* $j$ and a serial loop over the rows inside. Then every index writes only its own `db[j]`.
- **dW.** `matmul_ta` returns a new tensor, but the gradient must be *added* into `W.g`. Use the helper `add_inplace(dst, src)` from chapter 1.

A general habit for all kernels is to accumulate sums in a local variable (which lives in a register) and write to memory once at the end.

### Initialisation

The weights get random normal values with a small standard deviation of 0.02 (the GPT-2 value). The bias starts at zero.


### Your Task: Implement the `Layer` interface and `LinearLayer` in `layer.h`

Implement in `layer.h` in the `src` directory:

```cpp
struct LinearLayer : public Layer
{
    LinearLayer(int in, int out, std::mt19937& gen);

    Tensor forward(const Tensor& x) override;     // y = x * W + b, caches x
    Tensor backward(const Tensor& dy) override;   // adds into W.g and b.g, returns dx
    std::vector<Param*> params() override;        // {&w, &b}

    Param w;   // shape {in, out}
    Param b;   // shape {out}
};
```

Add an `assert` at the start of `forward` that checks `x.cols() == w.w.rows()`. Shape mismatches between layers are a very common bug when composing a model, and it is much better to crash immediately than to silently compute garbage.

The next subsection is optional but reccomended. If you just want to test your implementation of the linear layer without looking at how this test works, compile and run `test_linearlayer.cpp`. It checks a `LinearLayer(5, 4)` with a 3D input of shape $\{2, 3, 5\}$. You should see maximum relative errors around $10^{-6}$ for the parameters and $10^{-4}$ for the input.

If you want to understand how this test works, read on.


## 2.4 Optional: The gradient checker (`tests/gradcheck.h`)

How do we know that our backward formulas are correct and that we implemented them correctly? If one of them is wrong, the model will still train *somewhat*, so we would never notice it directly. The gradient checker answers one question. **Are the numbers that `backward` produces the true derivatives of the loss?** It does so by computing every derivative a second, independent way and comparing.

### Measuring a derivative

A derivative is the slope of the loss when one number changes. We can simply *measure* that slope by nudging the number in both directions and running the forward pass again:

$$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}$$

For example, for $f(\theta) = \theta^2$ at $\theta = 3$ and $\varepsilon = 0.01$ we get $(3.01^2 - 2.99^2)/0.02 = 6.0 = f'(3)$.

This only uses `forward`, which is simple, and never touches our backward formulas.

**Why the central difference?** Taylor expanding both terms

$$f(\theta \pm \varepsilon) = f(\theta) \pm \varepsilon f'(\theta) + \tfrac{\varepsilon^2}{2} f''(\theta) \pm \tfrac{\varepsilon^3}{6} f'''(\theta) + \dots$$

and subtracting, the $f$ and $\varepsilon^2$ terms cancel, and we get

$$\frac{f(\theta + \varepsilon) - f(\theta - \varepsilon)}{2\varepsilon} = f'(\theta) + \frac{\varepsilon^2}{6} f'''(\theta) + \dots$$

So the error is of order $\varepsilon^2$. The one-sided version $(f(\theta+\varepsilon) - f(\theta))/\varepsilon$ only has an error of order $\varepsilon$.

### A scalar loss for a single layer

A layer outputs a whole tensor, but the checker needs one number. The trick is to create a fixed random tensor $R$ with the shape of $Y$ and define

$$L = \sum_j Y_j R_j$$

Then $\partial L / \partial Y = R$ exactly. So the analytic gradients are what `backward(R)` returns. A random $R$ makes sure that every output element is weighted differently, so no error can cancel out by symmetry.

### The procedure

1. Run `forward(x)`, `zero_grad()`, then `backward(R)`. Keep the returned $dX$ and all `Param::g`. These are the analytic gradients.
2. For every parameter element $\theta$, set $\theta \mathrel{+}= \varepsilon$, run forward, compute $L_+$. Set $\theta \mathrel{-}= 2\varepsilon$, run forward, compute $L_-$. Restore $\theta$. Compare $(L_+ - L_-)/2\varepsilon$ with the analytic gradient.
3. Do the same for every element of the input $x$, comparing against $dX$.

The checker only uses `forward`, `backward` and `params()`, so it works unchanged for every layer we will ever write.

### Floating point precision

This is the part that makes or breaks the checker. A `float` has only about 7 significant digits.

- If $\varepsilon$ is too small, $L_+$ and $L_-$ are almost identical and their difference is rounding noise. If it is too large, the $\varepsilon^2$ term dominates. The total error is roughly $\varepsilon^2 |f'''| + \delta / \varepsilon$, where $\delta \approx 10^{-7}$ is the rounding error. For floats, $\varepsilon$ between $10^{-2}$ and $10^{-3}$ works best. **$\varepsilon$ must also be small relative to the values it perturbs**, which will matter in chapter 6.
- Sum $L$ in `double`.
- Compare with a relative error $|a - n| / (|a| + |n|)$ and accept anything below about $10^{-2}$. That sounds loose, but a real bug almost always gives errors of order 1, like a wrong sign, a wrong index or a missing term.
- Some gradients are exactly zero (we will meet one in chapter 5). Then both values are just noise and the relative error is meaningless. So an element only counts as failed if it is wrong in **both** relative and absolute terms.

### The accumulation check

The gradient check has one blind spot, it calls `zero_grad()` right before `backward`, so a kernel that writes `g = value` gives the same result as one that writes `g += value`. The accumulation check closes this gap. We call `backward(R)` twice without `zero_grad()` in between, and every gradient must be exactly twice the gradient after one call.

### A test that never fails proves nothing

Every time a check passes, break your layer on purpose once, for example drop the bias kernel, swap `matmul_ta` and `matmul_tb` or use `=` instead of `+=`, and confirm that the check fails. This has caught several broken tests during the development of this tutorial.

### Your Task: Test your Linear layer

The gradient checker and the accumulation check are provided in `tests/gradcheck.h`:

```cpp
bool grad_check(Layer& layer, const std::vector<int>& in_shape, std::mt19937& gen,
                float epsilon = 1e-2f, float tolerance = 1e-2f, float abs_tol = 1e-3f);
bool accumulation_check(Layer& layer, const std::vector<int>& in_shape, std::mt19937& gen);
```

Read the file and make sure you understand every step. Then compile and run `test_linearlayer.cpp`. It checks a `LinearLayer(5, 4)` with a 3D input of shape $\{2, 3, 5\}$. You should see maximum relative errors around $10^{-6}$ for the parameters and $10^{-4}$ for the input.
