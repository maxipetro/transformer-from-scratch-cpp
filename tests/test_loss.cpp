#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"
#include "loss.h"
#include "gradcheck.h"


// gradient check for the cross entropy loss. We will compute the gradient of the loss with respect to the logits and compare it with the numerical gradient.
inline bool grad_check_CE_loss(CrossEntropy& loss, const std::vector<int>& in_shape, std::mt19937& gen)
{
    // Perform gradient checking
    const float epsilon = 1e-2f;
    const float tolerance = 1e-2f;

    // Generate random logits tensor
    Tensor logits(in_shape);
    logits.fill_normal(gen);

    // Generate random targets in [0, cols)
    std::vector<int> targets(logits.rows());
    std::uniform_int_distribution<int> dist(0, logits.cols() - 1);
    for (int i = 0; i < targets.size(); ++i) 
        targets[i] = dist(gen);

    // Forward pass
    loss.forward(logits, targets);

    // Backward pass to compute analyric gradients
    Tensor dlogits = loss.backward();

    // Find the maximum relative error between the analytical gradients and numerical gradients for each element in logits.
    // The scalar loss function is L = cross_entropy, i.e. simply the cross entropy loss 

    float max_relative_error_logits = 0.0f;

    float* logitsp = logits.data.data();
    float* dlogitsp = dlogits.data.data();

    for (int i = 0; i < logits.size(); ++i)
    {
        // Store original value
        float original_value = logitsp[i];

        // Compute L+
        logitsp[i] = original_value + epsilon;
        float L_plus = loss.forward(logits, targets);

        // Compute L-
        logitsp[i] = original_value - epsilon;
        float L_minus = loss.forward(logits, targets);

        // Restore original value
        logitsp[i] = original_value;

        // Compute numerical gradient
        double numerical_grad = (L_plus - L_minus) / (2 * epsilon);

        // Compare with analytical gradient, compute the relative error, report the maximum relative error
        float relative_error = std::abs(numerical_grad - dlogitsp[i]) / (std::abs(numerical_grad) + std::abs(dlogitsp[i]) + 1e-8f);

        if (relative_error > tolerance)
        {
            std::printf("Gradient check failed for parameter at index %d: numerical_grad=%.6f, analytical_grad=%.6f, relative_error=%.6f\n", i, numerical_grad, dlogitsp[i], relative_error);
            
        }

        if (relative_error > max_relative_error_logits)
        {
            max_relative_error_logits = relative_error;
        }
        
    }

    return max_relative_error_logits < tolerance;
}

int main() 
{
    std::mt19937 gen(13);

    CrossEntropy loss;

    Tensor logits({6, 7}); //all zero logits
    std::vector<int> targets = {0, 1, 2, 3, 4, 5};

    float loss_val = loss.forward(logits, targets);

    // check if the loss is approximately equal to -log(1/7) = log(7) ~ 1.945910
    if (std::abs(loss_val - 1.945910f) < 1e-5f) 
    {
        std::printf("CrossEntropy loss test passed! Got: %f\n", loss_val);
    } 
    else 
    {
        std::printf("CrossEntropy loss test failed! Expected ~1.945910, got %f\n", loss_val);
    }

    // now perform gradient check
    bool passed = grad_check_CE_loss(loss, {6, 7}, gen);
    if (passed) 
    {
        std::printf("Gradient check for CrossEntropy loss passed!\n");
    }
    
    else
    {
        std::printf("Gradient check for CrossEntropy loss failed!\n");
    }
}
