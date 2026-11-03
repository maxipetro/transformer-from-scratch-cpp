#include <cstdio>
#include <vector>
#include <random>

#include "adamw.h"
#include "param.h"
#include "tensor.h"

int main()
{
    // test lr_at function
    int warmup_steps = 100;
    int max_steps = 1000;
    float max_lr = 1e-3f;
    float min_lr = 1e-4f;

    float lr = lr_at(550, warmup_steps, max_steps, max_lr, min_lr);
    
    std::printf("Learning rate at step 550: %.6f\n", lr);

    // should be 5.5e-4
    if (std::abs(lr - 5.5e-4f) > 1e-6f)
    {
        std::printf("lr_at test failed: expected=%.6f actual=%.6f\n", 5.5e-4f, lr);
        return 1;
    }

    // Create a simple test case for AdamW
    std::mt19937 gen(42); // random number generator with fixed seed for reproducibility

    // Create a parameter with shape {5} and initialize it with random values
    Param p({5});

    p.w.fill_normal(gen, 0.0f, 1.0f);

    // auto params = std::vector<Param*>{&p};

    AdamW optimizer({&p}, 0.1f, 0.9f, 0.95f, 1e-8, 0);

    for (int i = 0; i < 500; ++i)
    {
        for (int j = 0; j < p.g.size(); ++j)
        {
            // set gradient to g=2*(w-3), the derivative of sum((w-3)^2) w.r.t. w, so the minimum is at w=3
            p.g.data[j] = 2*(p.w.data[j] - 3); 
        }

        // store the weights before the step
        std::vector<float> w0 = p.w.data;   // before the loop

        optimizer.step();

        // after first step that weach element p.w should be w_0 - 0.1 * sign(w - 3) up to about 1e-6
        if(i == 0)
        {
            for (int j = 0; j < p.w.size(); ++j)
            {
                float expected = w0[j] - 0.1f * (p.w.data[j] - 3 > 0 ? 1.0f : -1.0f);
                if (std::abs(p.w.data[j] - expected) > 1e-6f)
                {
                    std::printf("AdamW test failed at first step for element %d: expected=%.6f actual=%.6f\n", j, expected, p.w.data[j]);
                    return 1;
                }
            }
        }
    }

    // check that every element of p.w is close to 3
    bool bad = false;
    for (int j = 0; j < p.w.size(); ++j)
    {
        if (std::abs(p.w.data[j] - 3.0f) > 1e-2f)
        {
            std::printf("AdamW test failed for element %d: expected=3.0 actual=%.6f\n", j, p.w.data[j]);
            bad = true;
        }
    }

    if (bad)
    {
        std::printf("AdamW test failed\n");
        return 1;
    }
    
    else
    {
        std::printf("AdamW test passed\n");
        return 0;
    }
}
