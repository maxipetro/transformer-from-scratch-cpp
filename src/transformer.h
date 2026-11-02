#pragma once

#include <random>
#include <cmath>
#include <initializer_list>

#include "layer.h"
#include "attention.h"
#include "feedforward.h"
#include "activation.h"
#include "param.h"
#include "parallel.h"

struct Transformer : public Layer
{
    Transformer(int C, int H, int N, std::mt19937& gen) : attention(C, H, gen), layernorm1(C), feedforward(C, 4*C, C, gen), layernorm2(C)
    {
        // the weights in thelast linear layers Lo and L2 in the attention block should be initialized with stddev = 0.02 / sqrt(2*N) where N is the number of transformer blocks, as per the GPT-2 paper
        // this is to ensure that the residual connections do not explode in the early stages of training

        float std_res = 0.02f / std::sqrt(2.0f * N);
        attention.Lo.w.w.fill_normal(gen, 0.0f, std_res);
        feedforward.L2.w.w.fill_normal(gen, 0.0f, std_res);

    }

    Tensor forward(const Tensor& x) override
    {
        Tensor x1 = x;
        add_inplace(x1, attention.forward(layernorm1.forward(x))); // add residual connection

        Tensor z = x1;
        add_inplace(z, feedforward.forward(layernorm2.forward(x1))); // add residual connection

        return z;
    }

    Tensor backward(const Tensor& dy) override
    {
        Tensor dx_1 = layernorm2.backward(feedforward.backward(dy));
        add_inplace(dx_1, dy); 

        Tensor dx = layernorm1.backward(attention.backward(dx_1));
        add_inplace(dx, dx_1);
        
        return dx;
    }

    std::vector<Param*> params() override
    {
        auto p = layernorm1.params();
        for(Layer* layer : std::initializer_list<Layer*> {&attention, &feedforward, &layernorm2})
        {
            auto q = layer->params();
            p.insert(p.end(), q.begin(), q.end());
        }
        return p;
    }

    Attention attention;
    LayerNorm layernorm1;

    Feedforward feedforward;
    LayerNorm layernorm2;
};
