# Chapter 1: Tensors and matmul

## 1.1 Tensors (`tensor.h`)

We are now getting to the first and most fundamnetal building block: tensors. A tensor is a multi-dimensional array of numbers. We will implement them however as an ordinary flat 1D arrays with *row-major indexing*  and remember its shape. Thus a tensor consists of two things:
- the numbers stored as floats in a flat `std::vector<float>`
- the shape such as {B, T, C} stored as a small std::vector<int> 

Why should we use flat storage? It gives us one single one allocation, contiguous in memory, which is good for the CPU cache. It's also exactly the kind of heap buffer whose `.data()` pointer can be captured in a GPU kernel. A nested vector `<vector<float>>` fails on both counts, it has many separate allocations and no single pointer.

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

A tensor of shape $\{B, T, C\} = \{2, 3, 4\}$: 2 sequences of 3 tokens each, with 4 features per token. In memory, the tokens are stored one after another, each as a block of 4 floats:

<table>
  <tr><th>(b, t)</th><td>(0, 0)</td><td>(0, 1)</td><td>(0, 2)</td><td>(1, 0)</td><td>(1, 1)</td><td>(1, 2)</td></tr>
  <tr><th>contents</th><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td><td>4 floats</td></tr>
  <tr><th>row r</th><td align="center">0</td><td align="center">1</td><td align="center">2</td><td align="center">3</td><td align="center">4</td><td align="center">5</td></tr>
  <tr><th></th><td colspan="3" align="center">sequence b = 0</td><td colspan="3" align="center">sequence b = 1</td></tr>
</table>

Element $(b, t, c)$ has index

$$\text{index}(b, t, c) = b \cdot T \cdot C + t \cdot C + c = \underbrace{(b \cdot T + t)}_{\text{row } r} \cdot C + c$$

So the same memory is also a $\{B \cdot T, C\} = \{6, 4\}$ matrix, with row $r = b \cdot T + t$. We will use this trick to "flatten" the leading dimensions of a tensor several times: layers like Linear, LayerNorm, and GELU treat every token as one row, so a $\{B, T, C\}$ activation becomes a plain $\{B \cdot T, C\}$ matrix without moving any data.

