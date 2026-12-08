// This test requires wikitext-103-raw-v1 dataset to be downloaded and placed in the tests/data directory. It contains the files wiki.train.raw, wiki.valid.raw, and wiki.test.raw. 
// You can download the dataset from HF, e.g. https://huggingface.co/datasets/mattdangerw/wikitext-103-raw/blob/main/wikitext-103-raw-v1.zip

// run with  nvc++ -std=c++20 -O3 -stdpar=gpu -DUSE_GPU -Isrc tests/test_wikitext.cpp -o test_wikitext && ./test_wikitext

#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <cstddef>
#include <chrono>


#include "tokeniser.h"
#include "dataloader.h"
#include "GPT2.h"
#include "adamw.h"
#include "loss.h"
#include "checkpoint.h"
#include "train_utils.h"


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

    int B = 16;
    int T = 128;

    std::vector<int> ids;
    std::vector<int> targets;

    // create a GPT2 model
    int V = 8192; // vocabulary size
    int C = 256; // embedding size times H
    int H = 4; // number of attention heads
    int N = 4; // number of transformer blocks
    int T_max = 128; // maximum sequence length

    float max_norm = 1.0f;

    std::mt19937 gen(42); // random number generator with fixed seed for reproducibility

    GPT2 gpt2(V, T_max, C, H, N, gen);

    CrossEntropy loss;

    // record the time taken
    auto start = std::chrono::high_resolution_clock::now();

    // learning rate schedule parameters
    int warmup_steps = 200;
    int max_steps = 20;
    float max_lr = 1e-3f;
    float min_lr = 1e-4f;
    float weight_decay = 0.1f;

    AdamW optimizer(gpt2.params(), lr_at(0, warmup_steps, max_steps, max_lr, min_lr), 0.9f, 0.95f, 1e-8f, weight_decay);

    // evaluate the model every 10 epochs
    int eval_interval = 50;

    int start_step = 0;

    std::cout << "Starting training for " << max_steps << " steps..." << std::endl;
    
    // train 20 steps
    for(int step = start_step; step < max_steps; ++step)
    {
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
    }

    std::cout << "Training completed." << std::endl;

    // draw one batch and keep it
    loader.next_batch(B, T, ids, targets);

    // compute the loss of trained model on the batch
    float loss_old = loss.forward(gpt2.forward(ids, B, T), targets);

    // save and construct a new model and optimizer, load the checkpoint,
    std::cout << "Saving checkpoint to tests/data/gpt2_load_save_test.bin..." << std::endl;

    save_checkpoint("tests/data/gpt2_load_save_test.bin", gpt2, optimizer, 20, loader);


    GPT2 gpt2_loaded(V, T_max, C, H, N, gen);
    AdamW optimizer_loaded(gpt2_loaded.params(), lr_at(20, warmup_steps, max_steps, max_lr, min_lr), 0.9f, 0.95f, 1e-8f, weight_decay);

    std::cout << "Loading checkpoint from tests/data/gpt2_load_save_test.bin..." << std::endl;

    int step = load_checkpoint("tests/data/gpt2_load_save_test.bin", gpt2_loaded, optimizer_loaded, loader);

    std::cout << "Loaded checkpoint at step " << step << std::endl;

    float loss_new = loss.forward(gpt2_loaded.forward(ids, B, T), targets);

    // check that the loss of the loaded model is the same as the loss of the trained model with %.9f precision
    std::cout << "Loss of trained model: " << std::fixed << std::setprecision(9) << loss_old << std::endl;
    std::cout << "Loss of loaded model: " << std::fixed << std::setprecision(9) << loss_new << std::endl;


    // one tarinig step wit each model and check that the loss is the same after one step

    loader.next_batch(B, T, ids, targets);

    // trained model
    loss_old = loss.forward(gpt2.forward(ids, B, T), targets);

    // zero grad the parameters
    gpt2.zero_grad();

    // backward pass
    gpt2.backward(loss.backward());

    // rescale gradients if the norm exceeds max_norm
    float grad_norm = clip_grad_norm(gpt2.params(), max_norm);

    // update parameters
    optimizer.step();

    // print gradient norm and loss
    std::printf("Trained Model Loss: %.6f, Gradient Norm: %.6f\n", loss_old, grad_norm);
    
    // loaded model
    loss_new = loss.forward(gpt2_loaded.forward(ids, B, T), targets);

    // zero grad the parameters
    gpt2_loaded.zero_grad();

    // backward pass
    gpt2_loaded.backward(loss.backward());

    // rescale gradients if the norm exceeds max_norm
    grad_norm = clip_grad_norm(gpt2_loaded.params(), max_norm);

    // update parameters
    optimizer_loaded.step();

    // print gradient norm and loss
    std::printf("Loaded Model Loss: %.6f, Gradient Norm: %.6f\n", loss_new, grad_norm);

    float after_old = loss.forward(gpt2.forward(ids, B, T), targets);
    float after_new = loss.forward(gpt2_loaded.forward(ids, B, T), targets);

    std::cout << "Loss of trained model after 1 step: " << std::fixed << std::setprecision(9) << after_old << std::endl;
    std::cout << "Loss of loaded model after 1 step: " << std::fixed << std::setprecision(9) << after_new << std::endl;



}
