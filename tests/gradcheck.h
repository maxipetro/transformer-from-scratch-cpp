#pragma once

#include <chrono>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>

#include "tensor.h"
#include "layer.h"


// Perform gradient checking for a given layer and input shape. The idea is to numerically compute the gradient of the loss 
// with respect to each parameter and input element, and compare it with the analytical gradient computed by the backward pass. 
// The maximum relative error is reported for both parameters and input elements.
inline bool grad_check(Layer& layer, const std::vector<int>& in_shape, std::mt19937& gen, float epsilon = 1e-2f, float tolerance = 1e-2f, float abs_tol = 1e-3f)
{
    // Generate random input tensor
    Tensor x(in_shape);
    x.fill_normal(gen);

    // Forward pass
    Tensor y = layer.forward(x);

    // Zero_grad the parameters
    for (Param* p : layer.params()) 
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

    // Backward pass to compute analytical gradients
    Tensor dx = layer.backward(dy);

    bool bad = false;

    // Find the maximum relative error between the analytical gradients and numerical gradients for each parameter and input element.
    float max_relative_error_params = 0.0f;
    int p_idx = 0;
    for (Param* p : layer.params())
    {
        float* wp = p->w.data.data();
        float* gp = p->g.data.data();

        for (int i = 0; i < p->w.size(); ++i)
        {
            // Store original value
            float original_value = wp[i];

            // Compute L+
            wp[i] = original_value + epsilon;
            Tensor y_plus = layer.forward(x);
            double L_plus = 0.0;
            const float* yp_plus = y_plus.data.data();
            for (int j = 0; j < y_plus.size(); ++j)
            {
                L_plus += yp_plus[j] * dyp[j];
            }

            // Compute L-
            wp[i] = original_value - epsilon;
            Tensor y_minus = layer.forward(x);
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
            
            if (std::abs(numerical_grad - gp[i]) > abs_tol && relative_error > tolerance)
            {
                std::printf("Gradient check failed for parameter at index %d: numerical_grad=%.6f, analytical_grad=%.6f, relative_error=%.6f\n", i, numerical_grad, gp[i], relative_error);
                std::printf("param %d, element %d: numerical=%.6f analytical=%.6f rel=%.4f\n",
                p_idx, i, numerical_grad, gp[i], relative_error);

                bad = true;
            }

            if (std::max((float)std::abs(numerical_grad), std::abs(gp[i])) > abs_tol)
                max_relative_error_params = std::max(max_relative_error_params, relative_error);
        }

        p_idx++;
    }

    

    // Do the same for elements of the input X, comparing against dX.
    float* dxp = dx.data.data();
    float* xp = x.data.data();

    float max_relative_error_X = 0.0f;
    for (int i = 0; i < x.size(); ++i)
    {
        // Store original value
        float original_value = xp[i];

        // Compute L+
        xp[i] = original_value + epsilon;
        Tensor y_plus = layer.forward(x);
        double L_plus = 0.0f;
        const float* yp_plus = y_plus.data.data();
        for (int j = 0; j < y_plus.size(); ++j)
        {
            L_plus += yp_plus[j] * dyp[j];
        }

        // Compute L-
        xp[i] = original_value - epsilon;
        Tensor y_minus = layer.forward(x);
        double L_minus = 0.0f;
        const float* yp_minus = y_minus.data.data();
        for (int j = 0; j < y_minus.size(); ++j)
        {
            L_minus += yp_minus[j] * dyp[j];
        }

        // Restore original value
        xp[i] = original_value;

        // Compute numerical gradient
        double numerical_grad = (L_plus - L_minus) / (2 * epsilon);

        // Compare with analytical gradient, compute the relative error
        float relative_error = std::abs(numerical_grad - dxp[i]) / (std::abs(numerical_grad) + std::abs(dxp[i]) + 1e-8f);
        
        if (std::abs(numerical_grad - dxp[i]) > abs_tol && relative_error > tolerance)
        {
            std::printf("Gradient check failed for input at index %d: numerical_grad=%.6f, analytical_grad=%.6f, relative_error=%.6f\n", i, numerical_grad, dxp[i], relative_error);
            bad = true;
        }

        if (std::max((float)std::abs(numerical_grad), std::abs(dxp[i])) > abs_tol)
            max_relative_error_X = std::max(max_relative_error_X, relative_error);
    }

    std::printf("Maximum relative error (parameters): %.6f\n", max_relative_error_params);
    std::printf("Maximum relative error (input): %.6f\n", max_relative_error_X);

    return (!bad);
}

// Accumulation check
inline bool accumulation_check(Layer& layer, const std::vector<int>& in_shape, std::mt19937& gen)
{
    // Generate random input tensor
    Tensor x(in_shape);
    x.fill_normal(gen);

    // Forward pass
    Tensor y = layer.forward(x);

    // Zero_grad the parameters
    for (Param* p : layer.params()) 
    {
        p->zero_grad();
    }

    // Generate random gradient for output
    Tensor dy(y.shape);
    dy.fill_normal(gen);

    // Backward pass to compute gradients
    Tensor dx1 = layer.backward(dy);

    // Store the gradients after first backward pass
    std::vector<Tensor> original_grads;
    for (Param* p : layer.params())
    {
        original_grads.push_back(p->g);
    }

    // Perform another backward pass with the same dy
    Tensor dx2 = layer.backward(dy);

    // Check if the gradients have been accumulated correctly
    bool passed = true;
    for (int i = 0; i < layer.params().size(); ++i)
    {
        const Tensor& accumulated_grad = layer.params()[i]->g;
        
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
