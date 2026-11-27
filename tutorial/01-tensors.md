# Chapter 1: Tensors and matmul

## 1.1 Tensors (`tensor.h`)

We are now getting to the first and most fundamnetal building block: tensors. A tensor is a multi-dimensional array of numbers. We will implement them however as an ordinary flat 1D arrays with *row-major indexing*  and remember its shape. Thus a tensor consists of two things:
- the numbers stored as floats in a flat `std::vector<float>`
- the shape such as {B, T, C} stored as a small std::vector<int> 

Why should we use flat storage? It gives us one single one allocation, contiguous in memory, which is good for the CPU cache. It's also exactly the kind of heap buffer whose `.data()` pointer can be captured in a GPU kernel. A nested vector `<vector<float>>` fails on both counts, it has many separate allocations and no single pointer.

We will typically use tensors of shape {B, T, C} where B is the batch size, T is the sequence length, and C is the number of features per token. For example a tensor of shape {2, 3, 4} contains 2 sequences of 3 tokens each with 4 features per token. The flat buffer will contain 2·3·4 = 24 floats.

### A note on row-major indexing
Row-major indexing means that flat buffer stores the last dimension contiguously. For exmaple for shape {A, B, C}, element (a, b, c) sits at

```cpp
index = a*B*C + b*C + c
```

It is an important exercise to understand how the indexing works in a row-major layout. Here are two example sthat illustrate it. A 3×4 matrix of (shape {3, 4}) 

```
          col 0  col 1  col 2  col 3
        ┌──────┬──────┬──────┬──────┐
row 0   │ a00  │ a01  │ a02  │ a03  │
        ├──────┼──────┼──────┼──────┤
row 1   │ a10  │ a11  │ a12  │ a13  │
        ├──────┼──────┼──────┼──────┤
row 2   │ a20  │ a21  │ a22  │ a23  │
        └──────┴──────┴──────┴──────┘
```

is stored in memory row after row, as one flat array:

```
index:    0     1     2     3     4     5     6     7     8     9    10    11
        ┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
        │ a00 │ a01 │ a02 │ a03 │ a10 │ a11 │ a12 │ a13 │ a20 │ a21 │ a22 │ a23 │
        └─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
        └──────── row 0 ──────┘ └──────── row 1 ──────┘ └──────── row 2 ──────┘

element (r, c)  has  index = r · cols + c        e.g. a12 → 1 · 4 + 2 = 6
```


A tensor of shape {B, T, C} = {2, 3, 4}: 2 sequences, 3 tokens each, 4 features per token.

```
memory:  ┌───────────┬───────────┬───────────┬───────────┬───────────┬───────────┐
         │ b0 · t0   │ b0 · t1   │ b0 · t2   │ b1 · t0   │ b1 · t1   │ b1 · t2   │
         │ 4 floats  │ 4 floats  │ 4 floats  │ 4 floats  │ 4 floats  │ 4 floats  │
         └───────────┴───────────┴───────────┴───────────┴───────────┴───────────┘
row r:       0           1           2           3           4           5

element (b, t, c)  has  index = b·T·C + t·C + c  =  (b·T + t) · C + c
                                                     └─ row r ─┘
```

So the same memory is also a {B·T, C} = {6, 4} matrix with r = b·T + t.

