# Chapter 1: Tensors and matmul

## 1.1 Tensors (`tensor.h`)

We are now getting to the first and most fundamental building block. Tensors. A tensor is a multi-dimensional array of numbers. We will however implement it as an ordinary flat 1D array with *row-major indexing* and remember its shape. Thus a tensor consists of two things:
- the numbers stored as floats in a flat `std::vector<float>`
- the shape such as {B, T, C} stored as a small `std::vector<int>`

Why should we use flat storage? It gives us one single allocation, contiguous in memory, which is good for the CPU cache. It's also exactly the kind of heap buffer whose `.data()` pointer can be captured in a GPU kernel. A nested `std::vector<std::vector<float>>` fails on both counts, it has many separate allocations and no single pointer.

We will typically use tensors of shape {B, T, C} where B is the batch size, T is the sequence length, and C is the number of features per token. For example a tensor of shape {2, 3, 4} contains 2 sequences of 3 tokens each with 4 features per token. The flat buffer will contain 2·3·4 = 24 floats.

### A note on row-major indexing

Row-major indexing means that the flat buffer stores the last dimension contiguously. For example, for a tensor of shape $\{A, B, C\}$, element $(a, b, c)$ sits at

$$\text{index}(a, b, c) = a \cdot B \cdot C + b \cdot C + c$$

Understanding how this indexing works is an important exercise, since almost every kernel in this project computes it (or its inverse). Here are two examples.

#### Example 1: a matrix

A $3 \times 4$ matrix of shape $\{3, 4\}$:

<table>
  <tr><th></th><th>col 0</th><th>col 1</th><th>col 2</th><th>col 3</th></tr>
  <tr><th>row 0</th><td>a00</td><td>a01</td><td>a02</td><td>a03</td></tr>
  <tr><th>row 1</th><td>a10</td><td>a11</td><td><b>a12</b></td><td>a13</td></tr>
  <tr><th>row 2</th><td>a20</td><td>a21</td><td>a22</td><td>a23</td></tr>
</table>

is stored in memory row after row, as one flat array:

<table>
  <tr><th>index</th><td>0</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td><b>6</b></td><td>7</td><td>8</td><td>9</td><td>10</td><td>11</td></tr>
  <tr><th>value</th><td>a00</td><td>a01</td><td>a02</td><td>a03</td><td>a10</td><td>a11</td><td><b>a12</b></td><td>a13</td><td>a20</td><td>a21</td><td>a22</td><td>a23</td></tr>
  <tr><th></th><td colspan="4" align="center">row 0</td><td colspan="4" align="center">row 1</td><td colspan="4" align="center">row 2</td></tr>
</table>

Element $(r, c)$ has index

$$\text{index}(r, c) = r \cdot \text{cols} + c$$

For example, $a_{12}$ has index $1 \cdot 4 + 2 = 6$.

#### Example 2: a three-dimensional tensor

Consider a tensor of shape $\{B, T, C\} = \{2, 3, 4\}$. This means we have 2 sequences of 3 tokens each, with 4 features per token. In memory, the tokens are stored one after another, each as a block of 4 floats:

<table>
  <tr><th>(b, t)</th><td>(0, 0)</td><td>(0, 1)</td><td>(0, 2)</td><td>(1, 0)</td><td>(1, 1)</td><td>(1, 2)</td></tr>
  <tr><th>contents</th><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td></tr>
  <tr><th>row r</th><td align="center">0</td><td align="center">1</td><td align="center">2</td><td align="center">3</td><td align="center">4</td><td align="center">5</td></tr>
  <tr><th></th><td colspan="3" align="center">sequence b = 0</td><td colspan="3" align="center">sequence b = 1</td></tr>
</table>

Element $(b, t, c)$ has index

$$\text{index}(b, t, c) = b \cdot T \cdot C + t \cdot C + c = \underbrace{(b \cdot T + t)}_{\text{row } r} \cdot C + c$$

So the same memory is also a $\{B \cdot T, C\} = \{6, 4\}$ matrix, with row $r = b \cdot T + t$. We will use this trick to "flatten" the leading dimensions of a tensor several times. For example, some layers like Linear, LayerNorm, and GELU treat every token as one row, so a $\{B, T, C\}$ activation becomes a plain $\{B \cdot T, C\}$ matrix without moving any data.

The `Tensor` class will have two methods `rows()` and `cols()`. The method `cols()` returns the last dimension, e.g. `C` for a tensor of shape $\{B, T, C\}$. `rows()` returns the product of all leading dimensions, e.g. `B * T` for a tensor of shape $\{B, T, C\}$.

We will also implement a method `fill_normal()` to initialize the tensor with values from a normal distribution. It takes a random number `std::mt19937` generator by reference, a mean, and a standard deviation as arguments. We will throughout take generators by reference to avoid copying them and to make sure that the random numbers are reproducible. The generator should be seeded once at the beginning of the program, and then passed by reference to all functions that need it.

A few more remarks on the design:

- **Write no destructor and no copy or move functions.** Then the compiler generates all of them correctly (the *rule of zero*). Even `~Tensor() = default;` counts as a user-declared destructor and stops the compiler from generating the move operations, so every move of a large tensor would silently become a full copy.
- **The constructor zero-initialises** (that is what `std::vector::resize` does). Almost every tensor we create is an activation, an output or a gradient, which must start at zero. Only weights are filled with random values, explicitly with `fill_normal`.
- **`resize`** changes the shape and reuses the existing buffer when the size stays the same. Unlike the constructor, it does *not* zero the elements that are already there, so only use it for buffers that a kernel completely overwrites.

### Your Task: Implementing the `Tensor` class in `tensor.h`

Implement the `Tensor` class in a new file `tensor.h` in the `src` directory with the following interface:

```cpp
struct Tensor 
{
    Tensor(const std::vector<int>& new_shape);

    Tensor() = default;

    int size() const;
    int cols() const;
    int rows() const;

    void fill_normal(std::mt19937& gen, float mean = 0.0f, float stddev = 1.0f);

    void resize(const std::vector<int>& new_shape);

    std::vector<int> shape;

    std::vector<float> data;
};
```


## 1.2 Matmul (`tensor.h`)

Next, we will implement matrix multiplication and two variants of it, given by transposing the left or the right matrix.

Mathematically, for matrices $A$ of shape $\{M, K\}$ and $B$ of shape $\{K, N\}$, the product $C = A \cdot B$ has shape $\{M, N\}$ and its elements are
$$C_{ij} = \sum_{k=0}^{K-1} A_{ik} B_{kj}$$

The `matmul` function takes two tensors `A` and `B` as input and returns a new tensor `C`. The core is a kernel that computes the output tensor in parallel, with one index per output element, so $M \cdot N$ indices in total. Every index recovers its row and column and computes one dot product of length $K$:

```cpp
parallel_for(M * N, [=](int x) 
{
    int i = x / N, j = x % N;
    // sum over k of A(i, k) * B(k, j) in a local variable, then write C[x]
});
```

Accumulate the sum in a local variable and write to memory once at the end. Do **not** make the loop over $k$ parallel as well. Many indices would then add into the same sum at the same time, which is a data race, and nested parallel loops are not possible on the GPU anyway. With $M \cdot N$ output elements there is more than enough parallelism.

**The output keeps the leading dimensions of `A`.** Thanks to the rows trick, `A` can be a $\{B, T, K\}$ tensor, which `matmul` treats as a $\{B \cdot T, K\}$ matrix. The result should then have shape $\{B, T, N\}$ and not $\{B \cdot T, N\}$, so copy the shape of `A` and replace only its last dimension. The data is the same either way, but later layers (attention in particular) need to know where one sequence ends and the next begins. Assert that the inner dimensions match.

Implement this kernel as part of a function `matmul` in `tensor.h` with the following interface:

```cpp
Tensor matmul(const Tensor& A, const Tensor& B);      // A: {..., K}, B: {K, N} -> {..., N}
```

There are two variants of `matmul` that you will also implement, which transpose the left or the right matrix before multiplying. We will need them in chapter 2 for the backward pass of the Linear layer. The interface is as follows:

```cpp
Tensor matmul_ta(const Tensor& A, const Tensor& B);   // A stored as {K, M}, B: {K, N} -> 2D {M, N},     computes A^T * B
Tensor matmul_tb(const Tensor& A, const Tensor& B);   // A: {..., K}, B stored as {N, K} -> {..., N},     computes A * B^T
```

Don't implement an explicit transpose that copies the matrix. The transpose exists only in your index formula. It is left as an exercise for you to work out these formulas. For each variant, first write down which *logical* element you need (for example element $(k, j)$ of $B^T$), then ask where that element lives in the matrix *as it is actually stored*, with its stored shape. A quick check. Every output index ($i$ and $j$) must appear in the formula.

`matmul_ta` sums over the rows of `A`, which for a 3D input are all $B \cdot T$ tokens. So its output is always 2D. That is exactly what we need for the gradient of a weight matrix.

We also need two small helpers, which you can implement now:

```cpp
void add_inplace(Tensor& dst, const Tensor& src);   // dst[i] += src[i], elementwise
Tensor transpose(const Tensor& A);                  // a real (copying) transpose of a 2D tensor
```

`add_inplace` will be used for accumulating gradients and for residual connections. `transpose` is used by the tests and, in chapter 12, by the GPU version of `matmul_tb`.

Functions defined in a header must be marked `inline`. Otherwise, as soon as two `.cpp` files include the header and are linked together, the linker reports multiple definitions.

When you are done, compile and run `test_matmul.cpp`, including your `tensor.h` file. It compares your three functions against a plain serial triple loop, using random matrices with odd, unequal sizes. Square or power-of-two sizes hide swapped dimensions. The references for the transposed variants go through `transpose`, so they take a genuinely different computational path. Then break one index in one of your kernels on purpose and check that the test fails. A test that has never failed has not proven anything yet.

## 1.3 Param (`param.h`)

We will store weights together with their gradients in a struct called `Param`. A `Param` is a trainable weight together with its gradient, both with the same shape. The `Param` struct has a method `zero_grad()` that sets the gradient to zero using a small parallel kernel. In chapter 7 we will add two more tensors `m` and `v` of the same shape, which the AdamW optimiser needs. The interface is as follows:

```cpp
struct Param 
{
    Param(const std::vector<int>& shape);   // creates w and g (and later m and v), all zero

    Tensor w;   // the weight, zero-initialised; each layer fills its own weights
    Tensor g;   // its gradient, zero-initialised, same shape
    void zero_grad(); // set g to zero
};
```

`Param` does not initialise the weights randomly itself, because not all parameters should be random. LayerNorm needs some of them to start at 1, and biases start at 0. Each layer initialises its own parameters, since it knows what they mean.

To implement `zero_grad()`, you will use the `parallel_for` function to set all elements of the gradient tensor `g` to zero. Remember the capture rule from chapter 0 and take a raw pointer to the buffer first and capture it by value.

```cpp
    float* gp = g.data.data();
    parallel_for(g.size(), [=](int i) 
    { 
      // set gp[i] to zero
    });
```

Your task is to implement the `Param` struct in a new file `param.h` in the `src` directory, and implement the `zero_grad()` method. It is tested together with the layers in the next chapter.
