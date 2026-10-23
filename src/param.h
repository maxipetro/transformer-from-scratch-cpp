#pragma once

#include "tensor.h"
#include "parallel.h"

struct Param 
{
    Param(const std::vector<int>& shape) : w(shape), g(shape) {}

    // the weight, zero-initialized
    Tensor w;
    // its gradient, zero-initialized, same shape 
    Tensor g;

    void zero_grad()
    {
        //use paralel_for to fill the gradient tensor with zeros
        float* gp = g.data.data();
        parallel_for(g.size(), [&](int i) { gp[i] = 0.0f; });
    }
};
