#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "param.h"
#include "GPT2.h"
#include "gradcheck.h"
#include "loss.h"

inline bool grad_check_gpt2(GPT2& gpt2, std::mt19937& gen, float epsilon = 1e-2f, float tolerance = 1e-2f, float abs_tol = 1e-3f)
{
    int B = 2;
    int T = 4;

    CrossEntropy loss;

    float loss_value = 0.0f;


    // random ids
    std::vector<int> ids = {3, 1, 3, 3, 0, 1, 6, 3};

    // random targets
    std::vector<int> targets = {1, 3, 0, 2, 3, 1, 4, 5};


    loss_value = loss.forward(gpt2.forward(ids, B, T), targets);

    std::printf("Initial loss: %.6f\n", loss_value);

    //zero_grad the parameters
    gpt2.zero_grad();

    gpt2.backward(loss.backward());

    bool bad = false;


    // Find the maximum relative error between the analytical gradients and numerical gradients for each parameter and input element.
    float max_relative_error_params = 0.0f;
    int p_idx = 0;
    for (Param* p : gpt2.params())
    {
        float* wp = p->w.data.data();
        float* gp = p->g.data.data();

        for (int i = 0; i < p->w.size(); ++i)
        {
            // Store original value
            float original_value = wp[i];

            // Compute L+
            wp[i] = original_value + epsilon;
            Tensor y_plus = gpt2.forward(ids, B, T);
            double L_plus = loss.forward(y_plus, targets);

            // Compute L-
            wp[i] = original_value - epsilon;
            Tensor y_minus = gpt2.forward(ids, B, T);
            double L_minus = loss.forward(y_minus, targets);

            // Restore original value
            wp[i] = original_value;

            // Compute numerical gradient
            double numerical_grad = (L_plus - L_minus) / (2 * epsilon);
            // Compare with analytical gradient, compute the relative error, report the maximum relative error
            float relative_error = std::abs(numerical_grad - gp[i]) / (std::abs(numerical_grad) + std::abs(gp[i]) + 1e-8f);
            
            if (std::abs(numerical_grad - gp[i]) > abs_tol && relative_error > tolerance)
            {
                std::printf("Gradient check failed for param %d, element %d: numerical=%.6f analytical=%.6f rel=%.4f\n",
                p_idx, i, numerical_grad, gp[i], relative_error);

                bad = true;
            }

            if (std::max((float)std::abs(numerical_grad), std::abs(gp[i])) > abs_tol)
                max_relative_error_params = std::max(max_relative_error_params, relative_error);
        }
        p_idx++;
    }

    std::printf("Maximum relative error (parameters): %.6f\n", max_relative_error_params);

    return !bad;    
}


int main() 
{
    std::mt19937 gen(13);

    GPT2 gpt2(7, 5, 6, 2, 2, gen); // V = 7, C = 6, H = 2, N = 2, T_max = 5, B = 2, T = 4

    int B = 2;
    int T = 4;

    bool grad_check_passed = grad_check_gpt2(gpt2, gen,  1e-3f);

    if (grad_check_passed)
    {
        std::printf("Gradient check passed for GPT2 model.\n");
    }
    else
    {
        std::printf("Gradient check failed for GPT2 model.\n");
    }

}
