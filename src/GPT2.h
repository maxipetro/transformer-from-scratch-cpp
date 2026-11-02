#pragma once

#include <random>
#include <memory>

#include "layer.h"
#include "tensor.h"
#include "activation.h"
#include "param.h"
#include "parallel.h"

#include "embedding.h"
#include "transformer.h"


struct GPT2
{
    // V = vocabulary size, T_max = maximum sequence length, C = embedding dimension, H = number of attention heads, N = number of transformer blocks
    GPT2(int V, int T_max, int C, int H, int N, std::mt19937& gen) : embedding(V, T_max, C, gen), final_layernorm(C)
    {
        for (int i = 0; i < N; i++) 
        {
            blocks.push_back(std::make_unique<Transformer>(C, H, N, gen));
        }
    }

    Tensor forward(const std::vector<int>& ids, int B, int T)  // return logits {B, T, V (vocab size)}
    {
        // ids->embedding->transformer blocks->final layernorm->logits

        m_h = embedding.forward(ids, B, T); // {B, T, C}
        
        for (const auto& block : blocks) 
        {
            m_h = block->forward(m_h); // {B, T, C}
        }

        m_h = final_layernorm.forward(m_h); // {B, T, C}

        return matmul_tb(m_h, embedding.E.w); // {B, T, V} logits, {B, T, C} * {V, C}^T = {B, T, V}
    }

    void backward(const Tensor& dlogits)
    {
        // dlogits {B, T, V} -> dE {V, C} and dh {B, T, C} in embedding layer
        
        Tensor dh = matmul(dlogits, embedding.E.w); // {B, T, C} = {B, T, V} * {V, C}

        add_inplace(embedding.E.g, matmul_ta(dlogits, m_h)); // accumulate dE = dlogits^T * h, {V, C} = {{B, T}, V}^T * {{B, T}, C}, taking {B, T} as a single dimension

        dh = final_layernorm.backward(dh); // {B, T, C}

        for (int i = (int)blocks.size() - 1; i >= 0; i--) 
        {
            dh = blocks[i]->backward(dh); // {B, T, C}
        } 

        embedding.backward(dh); // {B, T, C} -> dE {V, C} and dP {T, C}, no return value
    }

    std::vector<Param*> params()
    {
        std::vector<Param*> p = embedding.params();

        for (const auto& block : blocks) 
        {
            auto q = block->params();
            p.insert(p.end(), q.begin(), q.end());
        }

        auto r = final_layernorm.params();
        p.insert(p.end(), r.begin(), r.end());

        return p;
    }

    // zero the gradients of all parameters in the model
    void zero_grad()
    {
        for (Param* p : params())
        {
            p->zero_grad();
        }
    }

    Embedding embedding;
    std::vector<std::unique_ptr<Transformer>> blocks;
    LayerNorm final_layernorm;

    Tensor m_h; // cache h for backward pass
};
