#pragma once

#include <random>
#include <limits>
#include <cmath>
#include <cassert>

#include "layer.h"
#include "param.h"
#include "parallel.h"

struct Attention : public Layer
{
    Attention(int C, int H, std::mt19937& gen) : Lq(C, C, gen), Lk(C, C, gen), Lv(C, C, gen), Lo(C, C, gen), m_H(H)
    {
        assert(C % H == 0);
    }

    Tensor forward(const Tensor& x) override
    {   
        // x is 3D tensor of shape {B, T, C} 
        // where B is the batch size, T is the sequence length, and C is the embedding dimension
        assert(x.shape.size() == 3);

        // x.shape[2] == C
        assert(x.shape[2] == Lq.w.w.rows());

        int B = x.shape[0];
        int T = x.shape[1];
        int C = x.shape[2];

        int H = m_H; // number of heads

        // each shape {B, T, C}
        m_Q = Lq.forward(x);
        m_K = Lk.forward(x);
        m_V = Lv.forward(x);

        Tensor O({B, T, C}); // output tensor of shape {B, T, C}

        m_A = Tensor({B, H, T, T}); // attention scores

        float* Ap = m_A.data.data();

        float* Qp = m_Q.data.data();
        float* Kp = m_K.data.data();
        float* Vp = m_V.data.data();
        float* Op = O.data.data();

        // compute the attention scores

        const int d = C / H;

        float inv_sqrt_d = 1.0f / std::sqrt((float)d);

        // first kernel: compute attention scores and softmax
        // use index per row of A
        parallel_for(B*H*T, [=] (int x)
        {
            int t = x % T;
            int b = x / (H*T);
            int h = (x / T) % H;

            // x = b*H*T + h*T + t
            
            float* Ar = Ap + x*T; // pointer to row t of A for (b, h)
            const float* qt = Qp + (b*T + t)*C + h*d; // pointer to query of token t , head h

            // when computing the softmax, we need to subtract the maximum value for numerical stability, 
            // so we first compute the maximum value of s_t,u for u=0..t
            // set max_s to -infinity so that any value will be larger than it
            float max_s = std::numeric_limits<float>::lowest();

            for(int u = 0; u <= t; u++)
            {   
                const float* ku = Kp + (b*T + u)*C + h*d; // pointer to key of token u, head h

                float s = 0.0f;

                // compute dot product of Q and K for this row and scale
                // this is a d=C/H dimensional dot product
                for(int i = 0; i < d; i++)
                {   
                    // s_t,u = q_t dot k_u / sqrt(d)
                    s += qt[i] * ku[i];
                }

                s = s * inv_sqrt_d;
                // subtract the maximum value for numerical stability
                if (s > max_s)
                {
                    max_s = s;
                }
                
                // store the score in the row of A
                Ar[u] = s;
            }

            // compute each exp(s_t,u - max_s) and their sum 
            float sum_exp = 0.0f;

            for(int u = 0; u <= t; u++)
            {
                float s = Ar[u];

                Ar[u] = std::exp(s - max_s);
                
                sum_exp += Ar[u];
            }

            float inv = 1.0f / sum_exp;

            for(int u = 0; u <= t; u++)
            {   
                // a_t,u = exp(s_t,u - max_s) / sum_{u=0}^{t} exp(s_t,u - max_s)
                float a = Ar[u] * inv;

                Ar[u] = a;
            }
        });


        // second kernel: compute the output O of the attention layer
        // use one index per element of O, which has shape {B, T, C}
        parallel_for(B*T*C, [=](int x)
        {
            // we read {B, T, C} as {B, T , H, d} where d = C/H
            // x = b*T*C + t*C + h*d + i
            int c = x % C; // feature index
            int t = (x / C) % T; // token index
            int b = x / (T*C); // batch index
            int h = c / d; // head index
            int i = c % d; // index within head

            // const float* Ar = Ap + (b*H*T + h*T + t)*T; // pointer to row t of A for (b, h)
            // const float* Vc = Vp + (b*T*C + h*d) + i; // pointer to the i-th component of the head h of the value vector for batch b

            // O[b, t, h, i] = sum_{u=0}^{t} A[b, h, t, u] * V[b, u, h , i]
            // recall A has shape {B, H, T, T} and V has shape {B, T, H, d} where d = C/H
            float sum_o = 0;
            for(int u = 0; u <= t; u++)
            {
                float a = Ap[b*H*T*T + h*T*T + t*T + u]; // A[b, h, t, u]
                float v = Vp[b*T*C + u*C + h*d + i]; // V[b, u, h, i]
                sum_o += a * v;
            }

            Op[x] = sum_o;
        });

        // Y = O*W_o where O has shape {B, T, C} and W_o has shape {C, C}
        return Lo.forward(O);

    }

    Tensor backward(const Tensor& dY) override
    {
        // first kernel, compute dS

        Tensor dS(m_A.shape); // shape {B, H, T, T}

        Tensor dQ(m_Q.shape); // shape {B, T, C}
        Tensor dK(m_K.shape); // shape {B, T, C}
        Tensor dV(m_V.shape); // shape {B, T, C}

        int B = m_Q.shape[0];
        int T = m_Q.shape[1];
        int C = m_Q.shape[2];

        int H = m_H; // number of heads

        const int d = C / H;

        float inv_sqrt_d = 1.0f / std::sqrt((float)d);


        const float* Ap = m_A.data.data(); // pointer to attention scores
        float* dSp = dS.data.data(); // pointer to attention scores
        const float* Qp = m_Q.data.data(); // pointer to query vectors
        const float* Kp = m_K.data.data(); // pointer to key vectors
        const float* Vp = m_V.data.data(); // pointer to value vectors
        float* dQp = dQ.data.data(); // pointer to query gradients
        float* dKp = dK.data.data(); // pointer to key gradients
        float* dVp = dV.data.data(); // pointer to value gradients


        // dO = \partial L / \partial O = \partial L / \partial Y * \partial Y / \partial O = dY * W_o^T = Lo.backward(dY)
        Tensor dO = Lo.backward(dY); // shape {B, T, C}

        const float* dOp = dO.data.data(); // pointer to output gradients

        parallel_for(B*H*T, [=](int x)
        {
            // x = b*H*T + h*T + t
            int t = x % T;
            int b = x / (H*T);
            int h = (x / T) % H;

            float sum_AdA_t = 0.0f;

            const float* Ar = Ap + x*T; // pointer to row x = (b,h,t) = (b*H*T + h*T + t) of A 
            float* dSr = dSp + x*T; // pointer to row x=(b,h,t) of dS
            const float* dOt = dOp + (b*T*C + t*C + h*d); // pointer to the head h of the output gradient for token t, batch b


            // dA = dO * V^T
            // compute dA[t,u] for all u <= t, write into dS directly, compute sum_{u'=0}^{t} A[t,u'] * dA[t,u']) as we go
            for(int u = 0; u <= t; u++)
            {
                const float* Vu = Vp + (b*T*C + u*C + h*d); // pointer to the head h of the value vector for token u, batch b

                float dA_tu = 0.0f;

                for(int i = 0; i < d; i++)
                {
                    dA_tu += dOt[i] * Vu[i];
                }

                dSr[u] = dA_tu;

                sum_AdA_t += Ar[u] * dA_tu;
            }

            // dS[t,u] = A[t,u] * (dA[t,u] - sum_{u'=0}^{t} A[t,u'] * dA[t,u']), the sum was computed before
            // compute dS[t,u] for all u <= t, write it into dS 
            for(int u = 0; u <= t; u++)
            {
                dSr[u] = Ar[u]*(dSr[u] - sum_AdA_t);
            }

        });

        // second kernel compute dQ
        parallel_for(B*T*C, [=](int x)
        {
            // we read {B, T, C} as {B, T , H, d} where d = C/H
            // x = b*T*C + t*C + h*d + i
            int c = x % C; // feature index
            int t = (x / C) % T; // token index
            int b = x / (T*C); // batch index
            int h = c / d; // head index
            int i = c % d; // index within head

            float sum_dQ = 0.0f;

            // dQ = dS * K * 1/sqrt(d)
            // dQ[b, t, h, i] = sum_{u=0}^{t} dS[b, h, t, u] * K[b, u, h, i] * 1/sqrt(d)
            for(int u = 0; u <= t; u++)
            {
                sum_dQ += dSp[b*H*T*T + h*T*T + t*T + u] * Kp[b*T*C + u*C + h*d + i];
            }

            dQp[x] = sum_dQ * inv_sqrt_d;
        });


        // third kernel compute dK and dV
        parallel_for(B*T*C, [=](int x)
        {
            // we read {B, T, C} as {B, T , H, d} where d = C/H
            // x = b*T*C + t*C + h*d + i
            int c = x % C; // feature index
            int u = (x / C) % T; // token index
            int b = x / (T*C); // batch index
            int h = c / d; // head index
            int i = c % d; // index within head

            float sum_dK = 0.0f;
            float sum_dV = 0.0f;

            // dK = dS^t * Q * 1/sqrt(d), dV = A^t * dO
            for(int t = u; t < T; t++)
            {
                sum_dK += dSp[b*H*T*T + h*T*T + t*T + u] * Qp[b*T*C + t*C + h*d + i];
                sum_dV += Ap[b*H*T*T + h*T*T + t*T + u] * dOp[b*T*C + t*C + h*d + i];
            }

            dKp[x] = sum_dK * inv_sqrt_d;
            dVp[x] = sum_dV;
        });

        // dX = dQ * \partial Q/ \partial X + dK * \partial K / \partial X + dV * \partial V / \partial X
        // dQ * \partial Q/ \partial X = Lq.backward(dQ) since Q is output of Lq.forward(X)
        // dK * \partial K / \partial X = Lk.backward(dK)
        // dV * \partial V / \partial X = Lv.backward(dV)

        Tensor dX = Lq.backward(dQ);
        add_inplace(dX, Lk.backward(dK));
        add_inplace(dX, Lv.backward(dV));
        return dX;
    }

    std::vector<Param*> params() override
    {
        auto p = Lq.params();
        for(LinearLayer* layer : {&Lk, &Lv, &Lo})
        {
            auto q = layer->params();
            p.insert(p.end(), q.begin(), q.end());
        }
        return p;
    }

    LinearLayer Lq;
    LinearLayer Lk;
    LinearLayer Lv;
    LinearLayer Lo;

    int m_H; // number of heads
    Tensor m_Q; // shape {B, T, C}, store for backward pass
    Tensor m_K; // shape {B, T, C}, store for backward pass
    Tensor m_V; // shape {B, T, C}, store for backward pass
    Tensor m_A; // shape {B, H, T, T}, store for backward pass

};
