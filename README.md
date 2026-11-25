# Building a Transformer from Scratch in C++

*Step by Step tutorial for building a GPT-2-style language model in pure C++ using only the standard library with CPU and GPU support*

This repository contains the instructions and code for building a Transformer-based language model similar to GPT-2 from scratch in C++. The goal is to provide a clear understanding of the underlying mechanics of transformers both from a theoretical and practical perspetcive. My general view is that the best way to understand something is to actually build it yourself and if you follow along with this tutorial you will be able to do that. We will implement code that can ponetially run on the GPU and we will build all the compoents for that such as tensors and matrix operations from scratch with hand written CUDA kernels. The tutorial is designed to be accessible to anyone with a basic understanding of C++ and machine learning concepts, though the machine learning theory is kept at a minimum.

There are many other great implementations of transformers in C++ out there, the biggest differences with this one are the following:
- the code actually runs on both the GPU and CPU, and the GPU code is written from scratch with hand written CUDA kernels
- the code and tutorial are human-written and not AI-written and aim at being easily understandable by humans
- we will build a transformer by first building each of the building blocks  such as tensors, matrix operations, attention, feedforward networks, and the tokeniser as independent compents and then combine them
- all of this only needs the C++ standard library and C++17 and the same code compiles with g++ for CPU and nvc++ for GPU

There are the following cavetas:
- hand-written GPU kernes for matrix operations are not as optimised as the ones in libraries like cuBLAS and cuDNN which are used in PyTorch or TensorFlow, so expect worse GPU performance


