#pragma once

#include <vector>
#include <cmath>
#include <numbers>

#include "param.h"
#include "parallel.h"


// gradient norm clipping routine, computes the norm
float clip_grad_norm(const std::vector<Param*>& params, float max_norm)
{
    // gradient clipping: if the norm of the gradients exceeds max_norm, scale them down to have norm max_norm
    // ||g|| = sqrt(sum over all parameters of sum over all elements of g^2)
    float total_norm = 0.0f;

    for (Param* p : params)
    {
        float* gp = p->g.data.data();

        float total_g = parallel_sum(p->g.size(), [=](int i) {return gp[i] * gp[i];});

        total_norm += total_g;
    }

    total_norm = std::sqrt(total_norm);

    // if total_norm > max_norm, scale all gradients by max_norm / total_norm
    if (total_norm > max_norm)
    {
        float scale = max_norm / total_norm;

        for(Param* p : params)
        {
            float* gp = p->g.data.data();

            parallel_for(p->g.size(), [=](int i) { gp[i] *= scale; });
        }
    }

    return total_norm;
}

// Return the learning rate at a given time step
inline float lr_at(int t, int warmup_steps, int max_steps, float max_lr, float min_lr)
{   
    if(t >= max_steps)
        return min_lr;

    // linear warmup for the first warmup steps, then cosine decay along half a cosine curve
    if (t < warmup_steps)
        return ((float)(t + 1) / (float)warmup_steps) * max_lr;
    else
    {        
        return min_lr + 0.5f*(max_lr - min_lr) * (1.0f + std::cos((t - warmup_steps) / (float)(max_steps - warmup_steps) * std::numbers::pi_v<float>));
    }
}

struct AdamW
{
    AdamW(std::vector<Param*> params, float lr, float beta1, float beta2, float eps, float weight_decay) : params(params), lr(lr), beta1(beta1), beta2(beta2), eps(eps), weight_decay(weight_decay)
    {
    }

    void step()
    {   
        // increment time step
        ++t;

        // copy hyperparameters to local variables for parallel_for capture
        const float l_lr = lr;
        const float l_beta1 = beta1;
        const float l_beta2 = beta2;
        const float l_eps = eps;
        const float l_weight_decay = weight_decay;

        // compute bias correction factors
        const float bc1 = 1.0f - std::pow(l_beta1, t);
        const float bc2 = 1.0f - std::pow(l_beta2, t);

        // update each parameter using AdamW update rule
        for (Param* p : params)
        {
            float* wp = p->w.data.data();
            float* gp = p->g.data.data();
            float* mp = p->m.data.data();
            float* vp = p->v.data.data();

            float lambda = 0.0f;

            // weight decay is applied only to 2D weight matrices
            if (p->w.shape.size() == 2)
            {
                lambda = l_weight_decay;
            }

            parallel_for(p->w.size(), [=](int i) 
            {   
                // update biased first moment estimate
                // m <- beta1 * m + (1 - beta1) * g
                mp[i] = l_beta1 * mp[i] + (1.0f - l_beta1) * gp[i];
                
                // update biased second raw moment estimate
                // v <- beta2 * v + (1 - beta2) * g^2
                vp[i] = l_beta2 * vp[i] + (1.0f - l_beta2) * gp[i] * gp[i];

                // compute bias-corrected first moment estimate
                float m_hat = mp[i] / bc1;

                // compute bias-corrected second raw moment estimate
                float v_hat = vp[i] / bc2;

                // update parameter w
                // w <- w - lr * (m_hat / (sqrt(v_hat) + eps) + lambda * w)
                wp[i] -= l_lr * (m_hat / (std::sqrt(v_hat) + l_eps) + lambda * wp[i]);
            });
        }
    }

    std::vector<Param*> params;

    float lr, beta1, beta2, eps, weight_decay;

    int t = 0; // time step
};
