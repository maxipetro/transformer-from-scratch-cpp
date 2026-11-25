# Building a Transformer from Scratch in C++

*Step by Step tutorial for building a GPT-2-style language model in pure C++ using only the standard library with CPU and GPU support*

This repository contains the instructions and code for building a Transformer-based language model similar to GPT-2 from scratch in C++. It uses and builds a BPE tokeniser and an AdamW optimiser and gradients are computed by hand in the tutorial and then hardcoded. The model itself is built in a modular way by bulding one compoenent after the other. It trains on wikipedia text. The goal is to provide a clear understanding of the underlying mechanics of transformers both from a theoretical and practical perspetcive. 

My general view is that the best way to understand something is to actually build it yourself If you follow along with this tutorial you will be able to do that. We will implement code that can ponetially run on the GPU and we will build all the compoents for that such as tensors and matrix operations from scratch with hand written CUDA kernels. The tutorial is designed to be accessible to anyone with a basic understanding of C++ and machine learning concepts, though the machine learning theory is kept at a minimum.

There are many other great implementations of transformers in C++ out there, the biggest differences with this one are the following:
- the code you will build actually runs on both the GPU and CPU, and the GPU code is written from scratch with hand written CUDA kernels
- you will thus learn and understand the underlying mechanics of parelell GPU executions and kernels by actually writing them yourself
- the repo conatins tests for each of the components. You will build the component and can easily run the tests to verify that your implementation is correct
- everything in this repo is human-written and and the aim is to make it easily understandable by humans
- the code has comments all over the place to explain what is going on and why
- we will build a transformer by first building each of the building blocks such as tensors, matrix operations, attention, feedforward networks, and the tokeniser as independent compents and then combine them
- all of this only needs the C++ standard library and C++17 and the same code compiles with g++ for CPU and nvc++ for GPU

There are the following cavetas:
- hand-written GPU kernes for matrix operations are not as optimised as the ones in libraries like cuBLAS and cuDNN which are used in PyTorch or TensorFlow, so expect worse GPU performance. You can improve the naive kernels that are (currently) implemented in this repo by adding for example tiling
- none of the other code is optimised for performance, the focus is on clarity and understanding of the underlying mechanics of transformers


## 0. Overview of the repository and how to follow this tutorial

The main components we will build are: BPE tokensiser, AdamW optimiser, multi-head attention, feedforward networks, and the transformer block. We will then combine these components to build a GPT-2-style language model.

The folder `src` contains all the final code. Each component that you will build is in one `.h` file. Some files build on eachother and some are independent. Each step of the tutorial has in the title the name of file(s) that will be implemented. Some steps won't have any code to implement but just theory to understand.

The folder `tests` contains tests for each of the components. You can run the tests to verify that your implementation is correct and each step of the tutorial will tell you which test to run. Of course you can also build the tests yourself or skip them. They are there to help with debugging.

The tutorial itself won't contain any code snippets apart from declarations to make sure your code is compatible with the tests and for giving basic structure. I reccomend to turn off any AI features in your coding environment.

## 1. The Tutorial

The tuorial is split into chapters. Each chapter will have a theory part and a practical part. The theory part will explain the underlying mechanics of the component we are building and the practical part will contain instructions for implementing the component in C++. The chapters can be accesed by clicking on the respective link and should be followed in order.

- [Chapter 0: Toolchain and GPU strategy (*stdpar*)](tutorial/00-toolchain.md)
<!-- - [Chapter 1: Tensors and matmul](tutorial/01-tensors.md)
- [Chapter 2: Backpropagation and testing](tutorial/02-backprop.md)
- [Chapter 3: Nonlinearities and normalization](tutorial/03-nonlinearities.md)
- [Chapter 4: Embeddings](tutorial/04-embeddings.md)
- [Chapter 5: Attention](tutorial/05-attention.md)
- [Chapter 6: The model](tutorial/06-model.md)
- [Chapter 7: Training Adam and AdamW](tutorial/07-training.md)
- [Chapter 8: Tokeniser](tutorial/08-tokeniser.md)
- [Chapter 9: Data preparation](tutorial/09-data.md)
- [Chapter 10: Generation](tutorial/10-generation.md)
- [Chapter 11: Performance](tutorial/11-performance.md) -->
