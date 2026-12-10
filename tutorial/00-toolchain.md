# Chapter 0: Toolchain and GPU strategy

## 0.1 Getting code to run on the GPU

Our goal is to get GPU code running using only the standard library. This might sound like a contradiction at first, since CUDA, OpenCL and SYCL are not part of the standard library. But there is actually a way to get parallel GPU execution from the standard library. The C++17 parallel algorithms, also called *stdpar*, allow us to specify an execution policy for an algorithm. For example, `std::for_each` calls `f` once for every element in a range `[first, last)`:
```cpp
    std::for_each(std::execution::par_unseq, first, last, f);
```
By the standard, the execution policy `std::execution::par_unseq` means that the calls *may* run in parallel, and what actually happens depends on the compiler. NVIDIA's `nvc++` with the flag `-stdpar=gpu` compiles `f` into a GPU kernel. `g++` linked against TBB (with the `-ltbb` flag) runs it in parallel on the CPU cores. This allows the same code to run on the CPU or the GPU, depending only on the compiler and the flags.

There are four policies:

| Policy | Meaning |
|---|---|
| `std::execution::seq` | one call after another, in order, like a plain loop |
| `std::execution::par` | calls may run on multiple threads |
| `std::execution::par_unseq` | calls may run on multiple threads **and** be interleaved or vectorised within one thread |
| `std::execution::unseq` (C++20) | vectorised on a single thread only |

We use `par_unseq` because it gives the implementation every freedom at once, threads, vectorisation and GPU offload. `nvc++` only offloads algorithms called with `par` or `par_unseq`, so `unseq` would keep everything on the CPU.

When passing `std::execution::par_unseq`, we promise the compiler three things about `f`:
- **no data races.** No two calls write the same memory location, and no call reads a location while another call writes it
- **no dependence on the order.** Element 5 may be processed before element 2, or at the same moment
- **no locks or other blocking synchronisation.** One thread may interleave several calls, so a call waiting for a mutex held by another call on the same thread would deadlock.

The compiler does not check any of this. Breaking a rule gives undefined behaviour, usually wrong results that change from run to run.

Stdpar imposes the following additional restrictions, which will be relevant for all our code:
- under `-stdpar=gpu`, memory from `new` or `std::vector` becomes CUDA unified memory, which both CPU and GPU can access. Stack variables and globals are not accessible from the GPU.
- lambdas must capture raw pointers by value. We can never capture references to vectors, and never capture `this`.
- no virtual calls, exceptions or allocations inside the lambda.

A typical example of the pattern is the following. Suppose we have two vectors `in` and `out` and we want to multiply each element of `in` by 2 and store it in `out`. We can do this in parallel with the following code:

```cpp
    float* y = out.data();           // pointer into heap memory
    const float* x = in.data();
    auto idx = std::views::iota(0, n);
    std::for_each(std::execution::par_unseq, idx.begin(), idx.end(),
                [=](int i) { y[i] = x[i] * 2.0f; });
```

The important pieces here are that `in` and `out` are vectors, and that we capture their raw pointers by value in the lambda, by first creating the raw pointers `x` and `y`. Each call writes only its own `y[i]`, so there are no races. `std::views::iota` creates a range of the integers from 0 to n-1, which we can iterate over. `[=]` is the default capture-by-value clause.

### What goes wrong with the wrong capture

Both of the following compile and work on the CPU, and both break on the GPU:

```cpp
parallel_for(n, [&](int i) { y[i] = x[i] * 2.0f; });   // captures the *addresses* of the local pointers x and y, which live on the stack

struct Param
{
    Tensor g;
    void zero_grad()
    {
        parallel_for(g.size(), [=](int i) { g.data[i] = 0.0f; });   // g means this->g, so this captures the pointer this
    }
};
```

In a member function, using a member name inside the lambda always captures `this`, even with `[=]`. A good rule for the whole project is **inside a kernel, never write a member name or a `.`**. Only local pointers, indices and plain values should appear there:

```cpp
float* gp = g.data.data();
parallel_for(g.size(), [=](int i) { gp[i] = 0.0f; });
```

## 0.2 The `parallel_for` helper (`parallel.h`)

The parallel loop is hidden behind one helper in `parallel.h`:

```cpp
// parallel.h
#include <algorithm>
#include <execution>
#include <ranges>

#ifdef SERIAL
inline constexpr auto policy = std::execution::seq;
#else
inline constexpr auto policy = std::execution::par_unseq;
#endif

template <class F>
void parallel_for(int n, F f) 
{
    auto idx = std::views::iota(0, n);
    std::for_each(policy, idx.begin(), idx.end(), f);
}
```

`parallel_for(n, f)` calls `f(i)` for `i = 0, 1, ..., n-1` in parallel. It means the same as the plain loop

```cpp
for (int i = 0; i < n; ++i) f(i);
```

plus the promise that the iterations are independent. In our example, the kernel reads:

```cpp
float* y = out.data(); const float* x = in.data();
parallel_for(n, [=](int i) { y[i] = x[i] * 2.0f; });
```

Some details:
- `F` is a template parameter, so the compiler sees the exact lambda and can inline it. That is what allows vectorisation on the CPU and what lets `nvc++` turn it into a GPU kernel. A `std::function` would hide the lambda behind an indirect call, which cannot run on the GPU.
- `std::for_each` is **synchronous**, it returns only after all calls are finished, so the results can be used right after `parallel_for` returns.
- Compiling with `-DSERIAL` makes the whole program serial. Whenever a result looks wrong, a serial build tells you right away whether you are dealing with a race condition or an ordinary bug.

Since all kernels go through this one function, it is the only place that knows about execution policies.

## 0.3 Installing the toolchain

**CPU.** You need `g++` with C++20 support and TBB, e.g. on Arch Linux `sudo pacman -S gcc onetbb`. Without TBB, `g++` silently runs `par_unseq` serially. Your code still works, but uses only one core.

**GPU.** You need an NVIDIA GPU, the `nvc++` compiler from NVIDIA's HPC SDK and a CUDA toolkit. On Arch Linux, install the official packages `nvhpc-compilers` and `cuda`. `nvc++` is installed into a versioned directory under `/opt/nvidia/hpc_sdk`, which is not on your `PATH`, and it has to be told where CUDA is:

```bash
pacman -Ql nvhpc-compilers | grep 'bin/nvc++$'     # shows the exact path
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/<version>/compilers/bin:$PATH
export NVHPC_CUDA_HOME=/opt/cuda
```

Check with `nvc++ --version` and `nvidia-smi`.

**Compiling.** We use C++20 because of `std::views::iota`. From the repository root:

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Isrc tests/test_scale.cpp -ltbb -o test_scale && ./test_scale                 # CPU
g++ -std=c++20 -O3 -Wall -Wextra -DSERIAL -Isrc tests/test_scale.cpp -o test_scale && ./test_scale              # serial
nvc++ -std=c++20 -O3 -stdpar=gpu -DUSE_GPU -Isrc tests/test_scale.cpp -o test_scale && ./test_scale             # GPU
```

`-Isrc` lets the tests find your headers. `-Wall -Wextra` catch many mistakes, like a function that forgets its `return`. On the GPU, add `-Minfo=stdpar` once to see a list of every parallel loop that `nvc++` offloaded. Note that everything after `&&` is a separate command. Flags like `-DUSE_GPU` belong to the compiler, not to your program.

## 0.4 Your Task: `parallel.h` and a first benchmark

Implement `parallel.h` as above. Then compile and run `test_scale.cpp` in the serial, CPU-parallel and GPU builds. It runs three kernels on 50 million floats and prints the time of each run:

1. `y[i] = a * x[i]`,
2. `z[i] = x[i] + y[i]`,
3. a loop of 100 multiply-adds per element.

Ignore the first run of each kernel. It includes one-time costs, and on the GPU the migration of the data to the GPU memory.

You will probably see almost no speedup from multiple cores for the first two kernels, and a clear speedup for the third. On my laptop:

| Kernel | Serial | Parallel (TBB) |
|---|---|---|
| `z[i] = x[i] + y[i]` | ~31 ms | ~26 ms |
| 100 multiply-adds per element | ~2100 ms | ~840 ms |

The addition does one operation per 12 bytes moved (two floats read, one written). 600 MB in 26 ms is about 23 GB/s, roughly what a laptop's RAM delivers. A single core already saturates the memory bus, so more cores cannot help. The kernel is **memory-bound**. The third kernel does 200 floating point operations per 8 bytes and is **compute-bound**, so it scales with the cores. Elementwise kernels in our model are memory-bound, matrix multiplications are compute-bound. That is where the cores and the GPU pay off, and we will come back to this in chapter 12.

Finally, break the capture rule once on purpose. Change `[=]` to `[&]` and run the GPU build. Seeing what happens once will save you hours of debugging later.
