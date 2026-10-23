#pragma once

#include "tensor.h"
#include "param.h"
#include "parallel.h"
#include "activation.h"

struct CrossEntropy
{   
    // computes the cross-entropy loss L for softmax given logits and targets.
    // targets holds B*T token ids
    float forward(const Tensor& logits, const std::vector<int>& targets)
    {   
        assert(logits.rows() == (int)targets.size());

        m_targets = targets;
        m_probs.resize(logits.shape);

        const int rows = logits.rows();
        const int cols = logits.cols();

        const float* logitsp = logits.data.data();
        const int* targetsp = targets.data();

        Tensor loss({rows});

        float* lossp = loss.data.data();

        float* m_probsp = m_probs.data.data();

        parallel_for(rows, [=](int row)
        { 
            float* m_probspr = m_probsp + row * cols; // pointer to this row
            const float* logitspr = logitsp + row * cols; // pointer to this row

            // we compute the maximum logit in the row and later subtract it for numerical reasons (float overflow when taking exp)
            float m = logitspr[0];
            for (int col = 1; col < cols; ++col)
            {
                float logit = logitspr[col];
                if (logit > m) 
                    m = logit;
            }

            float sum_exp = 0.0f;


            // compute sum of exp(z_j - m) and store probabilities in m_probs where z_j is the logits
            for (int col = 0; col < cols; ++col)
            {
                float p = std::exp(logitspr[col] - m);
                sum_exp += p;

                m_probspr[col] = p;
            }
            

            // compute the softmax
            float inv = 1.0f / sum_exp;
    
            for (int col = 0; col < cols; ++col)
                m_probspr[col] *= inv;
            
            // loss L = -log(p_t) = log (sum exp(z_j -m)) + m - z_t where z_t is the logit of the target class and p_t is the probability of the target class
            lossp[row] = std::log(sum_exp) + m - logitspr[targetsp[row]]; 
            
        });

        // sum the loss over all rows and return the mean loss
        float loss_sum = parallel_sum(rows, [=](int row) { return lossp[row]; });

        return loss_sum / rows;
    }

    // computes dL/dlogits (gradient of the loss with respect to the logits)
    Tensor backward()
    {
        Tensor dz(m_probs.shape);

        const int rows = m_probs.rows();
        const int cols = m_probs.cols();

        float* dzp = dz.data.data();

        const int* m_targetsp = m_targets.data();
        const float* m_probsp = m_probs.data.data();

        parallel_for(dz.size(), [=](int x)
        {
            int row = x / cols;
            int col = x % cols;

            // dz_i = p_i - 1{i == t} where t is the target class index and p_i is the probability of class i. Divide by rows to get the mean gradient over the batch
            dzp[x] = (m_probsp[x] - (col == m_targetsp[row] ? 1.0f : 0.0f)) / rows;
        });

        return dz;
    }

    Tensor m_probs; // cache probabilities for backward pass
    std::vector<int> m_targets; // cache targets for backward pass
};
