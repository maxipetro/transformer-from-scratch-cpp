# Chapter 0: Toolchain and GPU strategy

## 0.1 Getting code run on the GPU

Our goal is to get GPU code running only using the standard library. While this might sound like a contradiction at first, CUDA, OpenCL, and SYCL are not part if the standard library, there is actually a way to get paralell GPU execution from the standard liberary. The C++17 paralell algorithms, also called *stdpar*, allow that an exection policy can be specified for the execution of an algorithm that call `f` once for every element in a range `[first, last)`
```
    std::for_each(std::execution::par_unseq, first, last, f);
```
and by the standard the execution policy `std::execution::par_unseq` makes this *may* run in paralell, depending on the compiler. NVIDIA's `nvc++` and the flag `-stdpar=gpu` compile it into a GPU kernel.  `g++` linked against TBB (with the `-ltbb` flag) will run it on the CPU in paralell. This allows having the same code run on CPU or GPU depending only on the compiler and the flags.

When passing `std::execution::par_unseq` we promise the compiler that the function `f` is *stateless*, meaning that it does not depend on any state outside of the function and that it does not modify any state outside of the function. This is important because if `f` modifies some state outside of the function, then running it in paralell could lead to *race conditions* and undefined behaviour.

Stdpar imposes the following restrictions which will be relevant for our matrix code:
- Under `-stdpar=gpu` memory from `new` or `std::vector` becomes CUDA unified memory which both CPU and GPU can access. Stack variables and globals are not accessible from the GPU.
- lambdas must capture raw pointers by value. We can never capture references to vectors, and never capture `this`.

```
    float* y = out.data();           // pointer into heap memory
    const float* x = in.data();
    auto idx = std::views::iota(0, n);
    std::for_each(std::execution::par_unseq, idx.begin(), idx.end(),
                [=](int i) { y[i] = x[i] * 2.0f; });
```
