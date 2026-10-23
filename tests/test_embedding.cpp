#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "param.h"
#include "embedding.h"


// Perform gradient checking for a embedding layer. The idea is to numerically compute the gradient of the loss 
// with respect to each parameter and input element, and compare it with the analytical gradient computed by the backward pass. 
// The maximum relative error is reported for both parameters and input elements.
inline bool grad_check_embedding(Embedding& embedding, const std::vector<int>& in_shape, std::mt19937& gen)
{
    // Perform gradient checking
    const float epsilon = 1e-2f;
    const float tolerance = 1e-2f;


    // some random ids for testing, in the range [0, vocab_size), some ids are repeated to test accumulation of gradients for the same token id
    std::vector<int> ids = {3, 1, 3, 3, 0, 1, 6, 3};

    // Forward pass
    Tensor y = embedding.forward(ids, in_shape[0], in_shape[1]);

    // Zero_grad the parameters
    for (Param* p : embedding.params()) 
    {
        p->zero_grad();
    }

    // Generate random gradient for output
    Tensor dy(y.shape);
    dy.fill_normal(gen);

    // const float* yp = y.data.data();
    const float* dyp = dy.data.data();

    // The scalar loss function is L = sum (Y ⊙ dy) (elementwise product, then sum)
    // double L = 0.0;
    // for (int i = 0; i < y.size(); ++i)
    // {
    //     L += yp[i] * dyp[i];
    // }

    // Backward pass to compute analyticalgradients
    embedding.backward(dy);

    // Find the maximum relative error between the analytical gradients and numerical gradients for each parameter and input element.
    float max_relative_error_params = 0.0f;
    for (Param* p : embedding.params())
    {
        float* wp = p->w.data.data();
        float* gp = p->g.data.data();

        for (int i = 0; i < p->w.size(); ++i)
        {
            // Store original value
            float original_value = wp[i];

            // Compute L+
            wp[i] = original_value + epsilon;
            Tensor y_plus = embedding.forward(ids, in_shape[0], in_shape[1]);
            double L_plus = 0.0;
            const float* yp_plus = y_plus.data.data();
            for (int j = 0; j < y_plus.size(); ++j)
            {
                L_plus += yp_plus[j] * dyp[j];
            }

            // Compute L-
            wp[i] = original_value - epsilon;
            Tensor y_minus = embedding.forward(ids, in_shape[0], in_shape[1]);
            double L_minus = 0.0;
            const float* yp_minus = y_minus.data.data();
            for (int j = 0; j < y_minus.size(); ++j)
            {
                L_minus += yp_minus[j] * dyp[j];
            }

            // Restore original value
            wp[i] = original_value;

            // Compute numerical gradient
            double numerical_grad = (L_plus - L_minus) / (2 * epsilon);
            // Compare with analytical gradient, compute the relative error, report the maximum relative error
            float relative_error = std::abs(numerical_grad - gp[i]) / (std::abs(numerical_grad) + std::abs(gp[i]) + 1e-8f);

            if (relative_error > tolerance)
            {
                std::printf("Gradient check failed for parameter at index %d: numerical_grad=%.6f, analytical_grad=%.6f, relative_error=%.6f\n", i, numerical_grad, gp[i], relative_error);
                
            }

            if (relative_error > max_relative_error_params)
            {
                max_relative_error_params = relative_error;
            }
        }
    }

    std::printf("Maximum relative error (parameters): %.6f\n", max_relative_error_params);

    return max_relative_error_params < tolerance;
}

inline bool accumulation_check_embedding(Embedding& embedding, const std::vector<int>& in_shape, std::mt19937& gen)
{
    // Perform gradient checking for accumulation of gradients for the same token id

    // some random ids for testing, in the range [0, vocab_size), some ids are repeated to test accumulation of gradients for the same token id
    std::vector<int> ids = {3, 1, 3, 3, 0, 1, 6, 3};

    // Forward pass
    Tensor y = embedding.forward(ids, in_shape[0], in_shape[1]);

    // Zero_grad the parameters
    for (Param* p : embedding.params()) 
    {
        p->zero_grad();
    }

    // Generate random gradient for output
    Tensor dy(y.shape);
    dy.fill_normal(gen);

    // Backward pass to compute gradients
    embedding.backward(dy);

    // Store the gradients after first backward pass
    std::vector<Tensor> original_grads;
    for (Param* p : embedding.params())
    {
        original_grads.push_back(p->g);
    }

    // perform a second backward pass with the same dy
    embedding.backward(dy);

    // Check if the gradients have been accumulated correctly
    bool passed = true;
    for (int i = 0; i < embedding.params().size(); ++i)
    {
        const Tensor& accumulated_grad = embedding.params()[i]->g;
        
        add_inplace(original_grads[i], original_grads[i]); // take 2*g for the original gradient

        //compute the maximum relative error of accumulated_grad and expected_grad
        float max_rel_err = 0.0f;
        const float* acc_data = accumulated_grad.data.data();
        const float* exp_data = original_grads[i].data.data();
        for (int j = 0; j < accumulated_grad.size(); ++j)
        {
            float rel_err = std::abs(acc_data[j] - exp_data[j]) / (std::abs(acc_data[j]) + std::abs(exp_data[j]) + 1e-8f);
            if (rel_err > max_rel_err)
            {
                max_rel_err = rel_err;
            }
        }

        if (max_rel_err > 1e-5)
        {
            std::printf("Accumulation check failed for parameter %d: max_relative_error=%.6f\n", i, max_rel_err);
            passed = false;
        }
    }
    return passed;
}


int main() 
{
    std::mt19937 gen(13);

    //V = 7, C = 5, B = 2, T = 4, T_max = 6

    Embedding embedding(7, 6, 5, gen);

    bool passed = grad_check_embedding(embedding, {2, 4, 5} , gen);

    if (passed) 
    {
        std::printf("Gradient check passed!\n");
    } 
    else 
    {
        std::printf("Gradient check failed!\n");
    }

    bool passed2 = accumulation_check_embedding(embedding, {2, 4, 5}, gen);

    if (passed2) 
    {
        std::printf("Accumulation check passed!\n");
    } 
    else 
    {
        std::printf("Accumulation check failed!\n");
    }
}
