#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "layer.h"
#include "gradcheck.h"


int main() 
{
    std::mt19937 gen(13);

    LayerNorm layer(5);

    layer.gamma.w.fill_normal(gen, 1.0f, 0.5f);
    layer.beta.w.fill_normal(gen, 0.0f, 1.0f);

    bool passed = grad_check(layer, {2, 3, 5}, gen);

    if (passed) 
    {
        std::printf("Gradient check passed!\n");
    } 
    else 
    {
        std::printf("Gradient check failed!\n");
    }

    bool passed_accumulation = accumulation_check(layer, {2, 3, 5}, gen);
    if (passed_accumulation) 
    {
        std::printf("Accumulation check passed!\n");
    } 
    else 
    {
        std::printf("Accumulation check failed!\n");
    }
}
