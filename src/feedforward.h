#pragma once

#include <random>

#include "layer.h"
#include "activation.h"
#include "param.h"
#include "parallel.h"

struct Feedforward : public Layer
{
    Feedforward(int in, int hidden, int out, std::mt19937& gen) : L1(in, hidden, gen), L2(hidden, out, gen)
    {

    }

    Tensor forward(const Tensor& x) override
    {
        return L2.forward(activation.forward(L1.forward(x)));
    }

    Tensor backward(const Tensor& dy) override
    {
        return L1.backward(activation.backward(L2.backward(dy)));
    }

    std::vector<Param*> params() override
    {
        auto p = L1.params();
        auto q = L2.params();
        p.insert(p.end(), q.begin(), q.end());
    
        return p;
    }

    LinearLayer L1;
    LinearLayer L2;
    GELULayer activation;
};
