#pragma once

#include <iostream>

#include "tokeniser.h"
#include "dataloader.h"
#include "loss.h"
#include "GPT2.h"

inline float evaluate(GPT2& model, DataLoader& val_loader, int B, int T, int n_batches, unsigned seed)
{
    val_loader.m_gen.seed(seed); // reset the seed for reproducibility

    CrossEntropy loss;

    double total_loss = 0.0;

    std::vector<int> ids;
    std::vector<int> targets;

    for(int i = 0; i < n_batches; ++i)
    {

        val_loader.next_batch(B, T, ids, targets);

        float loss_value = loss.forward(model.forward(ids, B, T), targets);

        total_loss += loss_value;
    }

    return static_cast<float>(total_loss / n_batches);
}


inline std::string generate(GPT2& model, Tokeniser& tokeniser, const std::string& prompt, int n_tokens, float temperature, int top_k, std::mt19937& gen)
{
    int V = tokeniser.vocab.size();
    int T_max =  model.embedding.P.w.rows();

    std::vector<int> ids = tokeniser.encode(prompt);

    // generate the next n_tokens tokens 
    for (int i = 0; i < n_tokens; ++i)
    {
        // take the last T_max tokens of ids, or all of ids if it is shorter than T_max. Model can see only T_max tokens at a time
        std::vector<int> window = ((int)ids.size() > T_max) ? std::vector<int>(ids.end() - T_max, ids.end()) : ids;
        
        // compute the logits
        Tensor logits = model.forward(window, 1 ,window.size()); 
        
        // get the last row of logits
        int last = (int)window.size() - 1;
        std::vector<float> last_row(logits.data.begin() + last * V, logits.data.begin() + (last + 1) * V);

        // divide the last row by temperature and applysoftmax
        // p_i = softmax(z_i / τ)

        std::vector<float> probs(V);

        for (int j = 0; j < V; ++j)
        {
            probs[j] = last_row[j] / temperature;
        }

        // Apply softmax

        float sum = 0.0f;

        // we compute the maximum logit in the row and later subtract it for numerical reasons (float overflow when taking exp)
        float m = probs[0];

        for (int j = 1; j < V; ++j)
        {
            float logit = probs[j];
            if (logit > m)
                m = logit;
        }

        // compute sum of exp(z_j - m) and store probabilities in probs where z_j is the logits
        for (int j = 0; j < V; ++j)
        {
            probs[j] = std::exp(probs[j] - m);
            sum += probs[j];
        }

        // normalize the probabilities
        for (int j = 0; j < V; ++j)
        {
            probs[j] /= sum;
        }

        // Keep only the k most likely tokens, set all other probabilities to zero, renormalize, and sample from those.
        std::vector<std::pair<int, float>> prob_pairs(V);

        for (int j = 0; j < V; ++j)
        {
            prob_pairs[j] = {j, probs[j]};
        }

        // Ensure top_k is not greater than the number of tokens, so large k can't run past the end
        top_k = std::min(top_k, V);

        // sort the prob_pairs by probability in descending order, and keep only the top_k
        std::partial_sort(prob_pairs.begin(), prob_pairs.begin() + top_k, prob_pairs.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

        // sample the next token from the top_k tokens using std::discrete_distribution

        std::vector<float> w(top_k);
        for (int j = 0; j < top_k; ++j) w[j] = prob_pairs[j].second;
        std::discrete_distribution<int> dist(w.begin(), w.end());

        int next_token = prob_pairs[dist(gen)].first;

        if (next_token == tokeniser.endoftext_id) 
            break;

        ids.push_back(next_token);

    }

    return tokeniser.decode(ids);
}
