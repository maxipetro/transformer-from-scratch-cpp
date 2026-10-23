#pragma once

#include <vector>
#include <cassert>
#include <random>

#include "parallel.h"
#include "tensor.h"
#include "param.h"

// Embedding layer for token and positional embeddings a la GPT2
struct Embedding
{   
    //V = vocabulary size, T_max = maximum sequence length, C = embedding dimension
    Embedding(int vocab_size, int max_seq_len, int embedding_dim, std::mt19937& gen) : E({vocab_size, embedding_dim}), P({max_seq_len, embedding_dim})
    {
        // initialize embeddings with normal distribution
        E.w.fill_normal(gen, 0.0f, 0.02f);
        P.w.fill_normal(gen, 0.0f, 0.02f);
    }

    // returns {B, T, C} shaped tensor of embeddings for the given token ids.
    // ids is a vector of size B*T, where B is the batch size and T is the sequence length. Each element of ids is an integer in [0, vocab_size).
    Tensor forward(const std::vector<int>& ids, int B, int T)
    {
        assert(T <= P.w.rows()); // T <= T_max

        assert((int)ids.size() == B * T); // ids should have B*T elements
        
        for (int i = 0; i < (int)ids.size(); i++)
        {
            assert(ids[i] < E.w.rows()); // every id in ids is less than vocab_size
            assert(ids[i] >= 0); // every id in ids is non-negative
        }

        m_ids = ids; // cache ids for backward pass

        const int C = E.w.cols();

        Tensor y({B, T, C}); // output tensor of shape {B, T, C}

        const float* Ep = E.w.data.data();
        const float* Pp = P.w.data.data();

        const int* idsp = ids.data();

        float* yp = y.data.data();

        // y[b,t,:] = E[ids[b,t],:] + P[t,:]
        parallel_for(B * T * C, [=](int x)
        {
            int r = x / C; // the row index of x in the tensor viewed as {B*T, C}, r = b*T + t, recall index of x is (b*T*C + t*C + c)
            int c = x % C; // the feature index of x in the tensor viewed as {B*T, C}, i.e. the index of component of embedding
            // int b = r / T; // the batch index of x in the tensor viewed as {B, T, C}
            int t = r % T; // the position of the token x in the sequence in the tensor viewed as {B, T, C}

            // v = ids[r] is the token id of the token at position t in batch b, E[id[r], c] is then the c-th component of the embedding for that token,
            // and P[t, c] is the c-th component of the positional embedding for position t.

            // we simply add the token embedding and the positional embedding to get the final embedding for the token at position t in batch b
            yp[x] = Ep[idsp[r] * C + c] + Pp[t * C + c];
        });

        return y;
    }

    // fills E.g and P.g
    void backward(const Tensor& dy)
    {
        assert(dy.shape.size() == 3); // dy should have shape {B, T, C} 

        const float* dyp = dy.data.data();
        float* dEp = E.g.data.data();
        float* dPp = P.g.data.data();

        const int B = dy.shape[0];
        const int T = dy.shape[1];
        const int C = dy.shape[2];

        assert(B * T == (int)m_ids.size()); // m_ids should have B*T elements


        // dP[t,c] = sum_{b=0}^{B-1} dy[b,t,c] for each t and c, i.e. we sum over the batch dimension
        parallel_for(T*C, [=](int x)
        {
            int r = x / C; // the row index of x in the tensor viewed as {B*T, C}, r = b*T + t, recall index of x is (b*T*C + t*C + c)
            int c = x % C; // the feature index of x in the tensor viewed as {B*T, C}, i.e. the index of component of embedding
            // int b = r / T; // the batch index of x in the tensor viewed as {B, T, C}
            int t = r % T; // the position of the token x in the sequence in the tensor viewed as {B, T, C}

            float sum = 0.0f;

            for (int b = 0; b < B; b++)
            {
                sum += dyp[b * T * C + t * C + c];
            }

            dPp[x] += sum;
        });

        // dE[v,c] = sum_{r = b*T +t : ids[r] = v} dy[b,t,c] for each v and c, i.e. we sum over all positions in the batch where the token id is v

        int* m_idsp = m_ids.data();

        // we go paralell over the C features and then serial over the B*T positions, switching the order of loops would cause a data-race 
        // since the same token id can appear in different positions in the batch, and we would be writing to the same dE[v,c] from different threads.
        // alternative: use std::atomic_ref<float> with fetch_add
        parallel_for(C, [=](int c)
        {
            for (int r = 0; r < B*T; r++)
            {
                int v = m_idsp[r]; // the token id of the token at position t in batch b

                dEp[v * C + c] += dyp[r * C + c];
            }
        });
    }

    std::vector<Param*> params() 
    {
        return {&E, &P};
    }

    std::vector<int> m_ids; // cache ids for backward pass

    Param E; // embedding matrix of shape {V, C} row v is embedding for token v
    Param P; // positional embedding matrix of shape {T_max, C}
};
