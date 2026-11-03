#include <cstdio>
#include <vector>
#include <random>

#include "GPT2.h"
#include "loss.h"
#include "adamw.h"
#include "param.h"
#include "tensor.h"

int main()
{
    // overfitting test for AdamW optimizer

    // example sentence, we use raw bytes of a string as tken ids
    std::string text = "the quick brown fox jumps over the lazy dog";

    // ids = the byte values of the characters in the string, in the range [0, 255]
    std::vector<int> ids(text.begin(), text.end());

    // inputs = text[0,...N-2], targets = text[1,...,N-1]
    std::vector<int> inputs(ids.begin(), ids.end() - 1);
    std::vector<int> targets(ids.begin() + 1, ids.end());

    int V = 256; // vocabulary size

    int B = 1; // batch size
    int T = (int)inputs.size(); // sequence length

    int C = 32; // embedding dimension
    int H = 4; // number of attention heads
    int N = 2; // number of transformer blocks
    int T_max = 64; // maximum sequence length

    float learning_rate = 1e-3f;
    float max_norm = 1.0f;
    float weight_decay = 0.0f;

    std::mt19937 gen(42); // random number generator with fixed seed for reproducibility

    GPT2 gpt2(V, T_max, C, H, N, gen);

    AdamW optimizer(gpt2.params(), learning_rate, 0.9f, 0.95f, 1e-8f, weight_decay);

    CrossEntropy loss;

    // training loop
    for (int epoch = 0; epoch < 1000; ++epoch)
    {
        // forward pass
        Tensor logits = gpt2.forward(inputs, B, T); // {B, T, V}

        // compute loss
        float l = loss.forward(logits, targets);

        // zero grad the parameters
        gpt2.zero_grad();

        // backward pass
        gpt2.backward(loss.backward());

        // rescale gradients if the norm exceeds max_norm
        float grad_norm = clip_grad_norm(gpt2.params(), max_norm);

        // print gradient norm and loss
        std::printf("Epoch %d, Loss: %.6f, Gradient Norm: %.6f\n", epoch, l, grad_norm);

        // update parameters
        optimizer.step();
    }

    // after training, check that the model can predict the next character in the sequence
    std::vector<int> prompt  = {ids[0]};

    std::printf("Prompt: %c\n", (char)prompt[0]);

    std::printf("Generated sequence: ");

    // generate the next character in a loop
    for (int i = 0; i < T - 1; ++i)
    {
        Tensor logits = gpt2.forward(prompt, 1, i+1); // {B=1, T=i, V}
        
        // get the predicted character by taking the argmax of the last row of logits
        std::vector<float> last_row(logits.data.begin() + (i * V), logits.data.end());

        // take the argmax of last_row to get the predicted character id
        int predicted_id = std::distance(last_row.data(), std::max_element(last_row.data(), last_row.data() + V));
        prompt.push_back(predicted_id);

        // print the predicted character
        std::printf("%c", (char)predicted_id);

        // new line
        if (i == T - 2)
            std::printf("\n");
    }



    // Tensor logits = gpt2.forward(inputs, 1, T); // {B, T, V}


}
