#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "layer.h"
#include "gradcheck.h"
#include "transformer.h"
#include "feedforward.h"


int main() 
{
    std::mt19937 gen(13);

    Transformer transformer(6, 2, 2, gen);

    transformer.attention.Lq.w.w.fill_normal(gen, 0.0f, 0.5f);
    transformer.attention.Lk.w.w.fill_normal(gen, 0.0f, 0.5f);
    transformer.attention.Lv.w.w.fill_normal(gen, 0.0f, 0.5f);
    transformer.attention.Lo.w.w.fill_normal(gen, 0.0f, 0.5f);

    transformer.feedforward.L1.w.w.fill_normal(gen, 0.0f, 0.5f);
    transformer.feedforward.L2.w.w.fill_normal(gen, 0.0f, 0.5f);

    transformer.layernorm1.gamma.w.fill_normal(gen, 1.0f, 0.5f);
    transformer.layernorm1.beta.w.fill_normal(gen, 0.0f, 1.0f);
    transformer.layernorm2.gamma.w.fill_normal(gen, 1.0f, 0.5f);
    transformer.layernorm2.beta.w.fill_normal(gen, 0.0f, 1.0f);

    bool passed = grad_check(transformer, {2, 5, 6}, gen);

    if (passed) 
    {
        std::printf("Gradient check passed!\n");
    } 
    else 
    {
        std::printf("Gradient check failed!\n");
    }

    bool passed_accumulation = accumulation_check(transformer, {2, 3, 6}, gen);
    if (passed_accumulation) 
    {
        std::printf("Accumulation check passed!\n");
    } 
    else 
    {
        std::printf("Accumulation check failed!\n");
    }
}
