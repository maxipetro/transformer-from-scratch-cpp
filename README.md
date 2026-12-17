# Building a Transformer from Scratch in C++

*Step by step tutorial for building a GPT-2-style language model in pure C++ using only the standard library, with CPU and GPU support*

This repository contains the instructions and code for building a Transformer-based language model similar to GPT-2 from scratch in C++. It builds a BPE tokeniser and an AdamW optimiser, and all gradients are derived by hand in the tutorial and then implemented. The model itself is built in a modular way, one component after the other. It trains on Wikipedia text. The goal is to provide a clear understanding of the underlying mechanics of transformers, both from a theoretical and a practical perspective.

My general view is that the best way to understand something is to actually build it yourself. If you follow along with this tutorial, you will be able to do that. We will write code that can run in parallel on the CPU and on the GPU, and we will build all the components for that, such as tensors and matrix operations, from scratch. The parallel kernels are plain standard C++: lambdas passed to the C++ parallel algorithms, which NVIDIA's `nvc++` compiler turns into GPU kernels. The tutorial is designed to be accessible to anyone with a basic understanding of C++ and machine learning concepts, though the machine learning theory is kept to a minimum.

There are many other great implementations of transformers with a didactical goal out there, for example Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) (C and CUDA) and [nanoGPT](https://github.com/karpathy/nanoGPT) (Python and PyTorch). These other tutorials typically either focus on a very low-level from scratch implementation in C++ which then only runs on your CPU and does not have parallelisation, or use additional libraries to provide GPU support and parallelisation and thus these parts are not implement from scratch by the user. Our goal is to combine the best of two worlds:
- the code you will build runs on both the GPU and the CPU from one single codebase, using only the C++ standard library: no CUDA, no cuBLAS, no PyTorch
- you will learn and understand the underlying mechanics of parallel CPU and GPU execution and kernels by actually writing them yourself
- every backward pass is derived by hand and verified with a numerical gradient check
- we build our own BPE tokeniser and train it on the data itself
- the repo contains tests for each of the components. You will build the component and can easily run the tests to verify that your implementation is correct
- all code in `src/` was human-written by hand, and the aim is to make it easily understandable by humans
- the code has comments all over the place to explain what is going on and why
- we will build a transformer by first building each of the building blocks, such as tensors, matrix operations, attention, feedforward networks and the tokeniser, as independent components and then combine them
- all of this only needs the C++20 standard library, and the same code compiles with `g++` for the CPU and with `nvc++` for the GPU

There are the following caveats:
- the GPU kernels for matrix operations are not as optimised as the ones in libraries like cuBLAS and cuDNN, which are used in PyTorch or TensorFlow, so expect worse GPU performance. You can improve the naive kernels that are (currently) implemented in this repo, for example by adding tiling
- none of the other code is optimised for performance, the focus is on clarity and understanding of the underlying mechanics of transformers


## Requirements

- **CPU:** `g++` with C++20 support and Intel TBB (for example on Arch Linux: `sudo pacman -S gcc onetbb`). Without TBB, `g++` silently runs the parallel algorithms on a single core.
- **GPU (optional):** an NVIDIA GPU, NVIDIA's `nvc++` compiler from the HPC SDK, and a CUDA toolkit.
  - Example for Arch Linux: `sudo pacman -S nvhpc-compilers cuda`, then add the compiler directory to your `PATH` and tell `nvc++` where CUDA is:
    ```bash
    export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/<version>/compilers/bin:$PATH
    export NVHPC_CUDA_HOME=/opt/cuda
    ```
    `pacman -Ql nvhpc-compilers | grep 'bin/nvc++$'` shows the exact path.
- **Data:**
  - [WikiText-103 (raw)](https://huggingface.co/datasets/mattdangerw/wikitext-103-raw), unzipped into `tests/data/wikitext-103-raw-v1/` (chapter 9)
  - a plain text book for testing the tokeniser, e.g. Marx' *Capital* from [Project Gutenberg](https://www.gutenberg.org/), saved as `tests/data/marx-kapital.txt` (chapter 8)

## Compiling and running

You will build the code that implements in model architecture in the `src` directory and run the tests in the `tests` directory. The tests are then using your code to test its functionality with some concrete examples and data. The final model for example will be trained on the WikiText-103 dataset. The tests are compiled from the repository root:


```bash
# CPU
g++ -std=c++20 -O3 -Wall -Wextra -Isrc tests/test_matmul.cpp -ltbb -o test_matmul && ./test_matmul

# CPU, serial (for debugging race conditions)
g++ -std=c++20 -O3 -Wall -Wextra -DSERIAL -Isrc tests/test_matmul.cpp -o test_matmul && ./test_matmul

# GPU
nvc++ -std=c++20 -O3 -stdpar=gpu -DUSE_GPU -Isrc tests/test_matmul.cpp -o test_matmul && ./test_matmul
```

## 0. Overview of the repository and how to follow this tutorial

The main components we will build are: tensors and matrix multiplication, a BPE tokeniser, the AdamW optimiser, multi-head attention, feedforward networks and the transformer block. We will then combine these components to build a GPT-2-style language model.

The folder `src` contains all the final code. Each component that you will build is in one `.h` file. Some files build on each other and some are independent. Each step of the tutorial has the name of the file(s) that will be implemented in its title. Some steps won't have any code to implement but just theory to understand. Use `src` as an answer key if you are stuck.

The folder `tests` contains tests for each of the components. You can run the tests to verify that your implementation is correct, and each step of the tutorial will tell you which test to run. Of course you can also build the tests yourself or skip them. They are there to help with debugging.

The tutorial itself won't contain any code snippets apart from declarations, to make sure your code is compatible with the tests and to give a basic structure. I recommend turning off any AI features in your coding environment.

## 1. The Tutorial

The tutorial is split into chapters. Each chapter has a theory part and a practical part. The theory part explains the underlying mechanics of the component we are building, and the practical part contains instructions for implementing the component in C++. The chapters can be accessed by clicking on the respective link and should be followed in order.

| Chapter | Files | Tests |
|---|---|---|
| [0: Toolchain and GPU strategy (*stdpar*)](tutorial/00-toolchain.md) | `parallel.h` | `test_scale.cpp` |
| [1: Tensors, matmul and parameters](tutorial/01-tensors.md) | `tensor.h`, `param.h` | `test_matmul.cpp` |
| [2: Layers, backpropagation and gradient checking](tutorial/02-backprop.md) | `layer.h` | `test_linearlayer.cpp` |
| [3: Nonlinearities, normalisation and the loss](tutorial/03-nonlinearities.md) | `activation.h`, `layer.h`, `loss.h` | `test_gelulayer.cpp`, `test_layernorm.cpp`, `test_loss.cpp` |
| [4: Embeddings](tutorial/04-embeddings.md) | `embedding.h` | `test_embedding.cpp` |
| [5: Causal multi-head self-attention](tutorial/05-attention.md) | `attention.h` | `test_attention.cpp` |
| [6: From layers to a model](tutorial/06-model.md) | `feedforward.h`, `transformer.h`, `GPT2.h` | `test_transformer.cpp`, `test_gpt2.cpp` |
| [7: Making the model learn](tutorial/07-training.md) | `adamw.h` | `test_adamw.cpp`, `test_overfitting.cpp` |
| [8: The BPE tokeniser](tutorial/08-tokeniser.md) | `tokeniser.h` | `test_tokeniser.cpp` |
| [9: Data: WikiText, cleaning and batching](tutorial/09-data.md) | `dataloader.h`, `train_utils.h` | `test_wikitext_prepare.cpp` |
| [10: Generating text](tutorial/10-generation.md) | `train_utils.h` | |
| [11: Training on Wikipedia](tutorial/11-training-run.md) | `checkpoint.h` | `test_load_save.cpp`, `test_wikitext.cpp` |


## License

This project uses a dual-license setup to separate code from educational content:

* **Code & Snippets:** Licensed under the [MIT License](LICENSE). You are free to use, modify, and distribute the code in personal or commercial projects, provided you include the original copyright notice.
* **Written Tutorial & Media:** All text, guides, images, and diagrams are licensed under [CC BY-NC-SA 4.0](LICENSE-CONTENT) ([full terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)). You may share and adapt the material for non-commercial purposes with proper credit, as long as you distribute any remixes under the same license.

*Disclaimer: All code and instructions in this repository are provided "as is" without warranty of any kind.*
