#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "param.h"
#include "attention.h"
#include "gradcheck.h"

// serial implementation of the attention forward pass for testing purposes
std::vector<Tensor> attention_forward_serial(const Tensor& Q, const Tensor& K, const Tensor& V, int H)
{
    int B = Q.shape[0];
    int T = Q.shape[1];
    int C = Q.shape[2];

    int d = C / H;

    Tensor Aref({B, H, T, T}); // attention scores
    Tensor Oref({B, T, C}); // output tensor of shape {B, T, C}

    
    // plain loops over b, h, t, u to compoute O
    for(int b = 0; b < B; b++)
    {
        for(int h = 0; h < H; h++)
        {
            for(int t = 0; t < T; t++)
            {
                float max_s = -std::numeric_limits<float>::infinity();

                for(int u = 0; u <= t; u++)
                {
                    float s = 0.0f;

                    for(int i = 0; i < d; i++)
                    {
                        s += Q.data[b*T*C + t*C+ h*d + i] * K.data[b*T*C + u*C + h*d + i];    
                    }

                    s = s / std::sqrt(d); 

                    if(s > max_s)
                    {
                        max_s = s;
                    }

                    Aref.data[b*H*T*T + h*T*T + t*T + u] = s;
                }

                float sum_exp = 0.0f;

                for(int u = 0; u <= t; u++)
                {
                    Aref.data[b*H*T*T + h*T*T + t*T + u] = std::exp(Aref.data[b*H*T*T + h*T*T + t*T + u] - max_s);
                    sum_exp += Aref.data[b*H*T*T + h*T*T + t*T + u];
                }

                float inv = 1.0f / sum_exp;

                for(int u = 0; u <= t; u++)
                {
                    Aref.data[b*H*T*T + h*T*T + t*T + u] *= inv;
                }

                for(int i = 0; i < d; i++)
                {
                    float sum_o = 0.0f;

                    for(int u = 0; u <= t; u++)
                    {
                        sum_o += Aref.data[b*H*T*T + h*T*T + t*T + u] * V.data[b*T*C + u*C + h*d + i];
                    }

                    Oref.data[b*T*C + t*C + h*d + i] = sum_o;
                }
            }
        }
    }

    return {Aref, Oref};
}

//compute the maximum relative error of tensor A and B and check shape
float max_rel_err(const Tensor& A, const Tensor& B) 
{
    assert(A.shape == B.shape);

    float max_err = 0.0f;
    for (int i = 0; i < A.size(); ++i)
    {
        float err = std::abs(A.data[i] - B.data[i]) / std::max(1.0f, std::abs(B.data[i]));
        if (err > max_err) 
        {
            max_err = err;
        }
    }
    return max_err;
}

int main()
{   
    std::mt19937 gen(42); // random number generator with fixed seed for reproducibility
    Attention attention(8, 2, gen); // C=8, H=2

    Tensor x({2, 4, 8}); // B=2, T=4, C=8
    x.fill_normal(gen); // fill x with random values

    // A has shape {B, H, T, T} = {2, 2, 4, 4}
    // O has shape {B, T, C} = {2, 4, 8}
    Tensor y = attention.forward(x); // forward pass
    Tensor A = attention.m_A; // attention scores

    auto ref  = attention_forward_serial(attention.m_Q, attention.m_K, attention.m_V, 2); // reference output from serial implementation
    Tensor Aref = ref[0]; // reference attention scores
    Tensor Oref = ref[1]; // reference output from serial implementation

    Tensor yref = attention.Lo.forward(Oref); // reference output from serial implementation
    
    // check that every row sums to 1 over u <= t 
    for(int b = 0; b < 2; b++)
    {
        for (int h = 0; h < 2; h++)
        {
            for (int t = 0; t < 4; t++)
            {
                float sum = 0.0f;
                for (int u = 0; u <= t; u++)
                {
                    sum += A.data[b * 2 * 4 * 4 + h * 4 * 4 + t * 4 + u];
                }
                if (std::abs(sum - 1.0f) > 1e-5)
                    std::printf("Attention row sum check failed for b=%d, h=%d, t=%d: sum=%.6f\n", b, h, t, sum);
                // else
                    // std::printf("Attention row sum check passed for b=%d, h=%d, t=%d: sum=%.6f\n", b, h, t, sum);
            }
        }
    }

    // check that all u > t are zero
    for(int b = 0; b < 2; b++)
    {
        for (int h = 0; h < 2; h++)
        {
            for (int t = 0; t < 4; t++)
            {
                for (int u = t + 1; u < 4; u++)
                {
                    float val = A.data[b * 2 * 4 * 4 + h * 4 * 4 + t * 4 + u];
                    if (std::abs(val) > 1e-5)
                        std::printf("Attention upper triangle check failed for b=%d, h=%d, t=%d, u=%d: value=%.6f\n", b, h, t, u, val);
                    // else
                        // std::printf("Attention upper triangle check passed for b=%d, h=%d, t=%d, u=%d: value=%.6f\n", b, h, t, u, val);
                }
            }
        }
    }

    // check that A and O are close to the reference outputs
    float max_rel_error_A = max_rel_err(A, Aref);
    float max_rel_error_O = max_rel_err(y, yref);

    if(max_rel_error_A > 1e-5)
        std::printf("Attention forward pass check failed for A: max_relative_error=%.6f\n", max_rel_error_A);
    else
        std::printf("Attention forward pass check passed for A: max_relative_error=%.6f\n", max_rel_error_A);

    if(max_rel_error_O > 1e-5)
        std::printf("Attention forward pass check failed for O: max_relative_error=%.6f\n", max_rel_error_O);
    else
        std::printf("Attention forward pass check passed for O: max_relative_error=%.6f\n", max_rel_error_O);



    // Perform gradient check

    Attention attention_for_gradcheck(6, 2, gen); // C=6, H=2, so d = C/H = 3

    attention_for_gradcheck.Lq.w.w.fill_normal(gen, 0.0f, 0.5f);
    attention_for_gradcheck.Lk.w.w.fill_normal(gen, 0.0f, 0.5f);

    bool grad_check_passed = grad_check(attention_for_gradcheck, {2, 5, 6}, gen);
    bool grad_accumulation_check_passed = accumulation_check(attention_for_gradcheck, {2, 5, 6}, gen);

    if (grad_check_passed)
        std::printf("Gradient check passed for Attention layer.\n");
    else
        std::printf("Gradient check failed for Attention layer.\n");
    
    if (grad_accumulation_check_passed)
        std::printf("Gradient accumulation check passed for Attention layer.\n");
    else
        std::printf("Gradient accumulation check failed for Attention layer.\n");

    return 0;
}
