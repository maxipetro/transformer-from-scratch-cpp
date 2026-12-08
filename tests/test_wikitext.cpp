// This test requires wikitext-103-raw-v1 dataset to be downloaded and placed in the tests/data directory. It contains the files wiki.train.raw, wiki.valid.raw, and wiki.test.raw. 
// You can download the dataset from HF, e.g. https://huggingface.co/datasets/mattdangerw/wikitext-103-raw/blob/main/wikitext-103-raw-v1.zip

// run with  nvc++ -std=c++20 -O3 -stdpar=gpu -DUSE_GPU -Isrc tests/test_wikitext.cpp -o test_wikitext && ./test_wikitext

#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <cstddef>
#include <chrono>
#include <csignal>


#include "tokeniser.h"
#include "dataloader.h"
#include "GPT2.h"
#include "adamw.h"
#include "loss.h"
#include "checkpoint.h"
#include "train_utils.h"

volatile std::sig_atomic_t stop_requested = 0;
void on_sigint(int) { stop_requested = 1; }

int main()
{
    Tokeniser tokeniser;

    // load tokeniser
    std::ifstream tokeniser_file("tests/data/tokeniser_wikitext.bin");
    if (tokeniser_file.good())
    {
        std::cout << "Loading tokeniser from tests/data/tokeniser_wikitext.bin..." << std::endl;
        tokeniser.load("tests/data/tokeniser_wikitext.bin");
    }

    else
    {
        std::cerr << "Tokeniser file tests/data/tokeniser_wikitext.bin not found. Please run test_wikitext_prepare.cpp first to train and save the tokeniser." << std::endl;
        return 1;
    }

    DataLoader loader(13); // seed 13 for reproducibility
    DataLoader val_loader(42); // seed 42 for reproducibility

    loader.load("tests/data/wikitext_train.bin");
    val_loader.load("tests/data/wikitext_valid.bin");


    int B = 32;
    int T = 128;

    std::vector<int> ids;
    std::vector<int> targets;


    // create a GPT2 model
    int V = 8192; // vocabulary size
    int C = 384; // embedding size times H
    int H = 6; // number of attention heads
    int N = 4; // number of transformer blocks
    int T_max = 128; // maximum sequence length

    float max_norm = 1.0f;

    std::mt19937 gen(42); // random number generator with fixed seed for reproducibility

    GPT2 gpt2(V, T_max, C, H, N, gen);

    CrossEntropy loss;

    // record the time
    auto start = std::chrono::high_resolution_clock::now();

    // learning rate schedule parameters
    int warmup_steps = 1000;
    int max_steps = 30000;
    float max_lr = 1e-3f;
    float min_lr = 1e-4f;
    float weight_decay = 0.1f;

    AdamW optimizer(gpt2.params(), lr_at(0, warmup_steps, max_steps, max_lr, min_lr), 0.9f, 0.95f, 1e-8f, weight_decay);

    // evaluate the model every 500 epochs, save every 100
    int eval_interval = 500;
    int save_interval = 100;

    int start_step = 0;

    // load model if a checkpoint exists
    std::ifstream checkpoint_file("tests/data/gpt2_wikitext.bin");
    if (checkpoint_file.good())
    {
        std::cout << "Loading checkpoint from tests/data/gpt2_wikitext.bin..." << std::endl;
        start_step = load_checkpoint("tests/data/gpt2_wikitext.bin", gpt2, optimizer, loader);
        optimizer.lr = lr_at(start_step, warmup_steps, max_steps, max_lr, min_lr);
        std::cout << "Loaded checkpoint at step " << start_step << std::endl;
    }

    // sample generator for text generation, with a fixed seed for reproducibility
    std::mt19937 sample_gen(7);

    // handle SIGINT to save checkpoint
    std::signal(SIGINT, on_sigint);

    // training loop
    for(int step = start_step; step < max_steps; ++step)
    {
        // report validation loss every eval_interval epochs
        if (step % eval_interval == 0)
        {
            float val_loss = evaluate(gpt2, val_loader, B, T, 30, 42);
            std::printf("Step %d, Validation loss: %.6f\n", step, val_loss);

            // time elapsed since start
            auto end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> elapsed = end - start;
            std::printf("Elapsed time: %.2f seconds\n", elapsed.count());

            // print current learning rate
            std::printf("Current learning rate: %.6f\n", optimizer.lr);

            // generate the text "The cat is a" with 50 tokens, temperature 0.8, top_k 40
            std::cout << "Generating text for promt: " << "The cat is a" << std::endl;
            std::string generated_text = generate(gpt2, tokeniser, "The cat is a", 50, 0.8f, 40, sample_gen);
            std::cout << "Generated text: " << std::endl;
            std::cout << generated_text << std::endl;
        }

        // save checkpoint every save_interval epochs
        if (step % save_interval == 0 && step > 0)
        {
            std::cout << "Saving checkpoint to tests/data/gpt2_wikitext.bin..." << std::endl;
            save_checkpoint("tests/data/gpt2_wikitext.bin", gpt2, optimizer, step, loader);
        }

        float loss_value = 0.0f;

        // get next batch of data
        loader.next_batch(B, T, ids, targets);

        // forward pass
        loss_value = loss.forward(gpt2.forward(ids, B, T), targets);

        // zero grad the parameters
        gpt2.zero_grad();
    
        // backward pass
        gpt2.backward(loss.backward());

        // rescale gradients if the norm exceeds max_norm
        float grad_norm = clip_grad_norm(gpt2.params(), max_norm);


        optimizer.lr = lr_at(step, warmup_steps, max_steps, max_lr, min_lr);
        // update parameters
        optimizer.step();

        // print gradient norm and loss
        std::printf("Step %d, Loss: %.6f, Gradient Norm: %.6f\n", step, loss_value, grad_norm);

        if (stop_requested)
        {
            std::cout << "SIGINT received. Saving checkpoint and exiting..." << std::endl;
            save_checkpoint("tests/data/gpt2_wikitext.bin", gpt2, optimizer, step+1, loader);
            return 0;
        }
    }

    std::cout << "Training completed." << std::endl;

    float val_loss = evaluate(gpt2, val_loader, B, T, 30, 42);
    std::printf("Step %d, Validation loss: %.6f\n", max_steps, val_loss);

    // generate the text "The history of " with 50 tokens, temperature 0.8, top_k 40
    std::cout << "Generating text for promt: " << "The cat is a" << std::endl;
    std::string generated_text = generate(gpt2, tokeniser, "The cat is a", 50, 0.8f, 40, sample_gen);
    std::cout << "Generated text: " << std::endl;
    std::cout << generated_text << std::endl;
    
    // save the model
    std::cout << "Saving checkpoint to tests/data/gpt2_wikitext.bin..." << std::endl;
    save_checkpoint("tests/data/gpt2_wikitext.bin", gpt2, optimizer, max_steps, loader);

    return 0;
}
