# Chapter 11: Training on Wikipedia

Congratulations on making it this far! All pieces that we need to train on Wikipedia are now in place. This chapter puts them together into a training program that can run for days on a laptop, with checkpoints, resuming, validation, samples and logging.

## 11.1 Checkpoints (`checkpoint.h`)

We want to have the option to stop and resume training, for example if your computer crashes or has to reboot. A checkpoint stores everything needed to continue exactly where training stopped, its the saved state of the model, optimiser and data loader. The checkpoint file is a binary stream of bytes, so it is not human-readable.

### What to save

| Part | Why |
|---|---|
| a magic number and a format version | recognise the file type, reject old formats |
| the model configuration $V, T_{\max}, C, H, N$ | refuse to load a checkpoint into a different model |
| the training step | where to resume, and where the schedule is |
| Adam's step counter $t$ | the bias correction depends on it |
| $w$, $m$, $v$ of every parameter, in `params()` order | the weights and Adam's state |
| the training loader's random generator | so a resumed run draws exactly the batches it would have drawn |

No sizes are stored for the tensors. The loading side constructs the model from the same configuration, so every tensor already has the right size, and we read straight into the existing buffers.

**Adam's $m$ and $v$.** Without them a resumed run starts Adam from scratch, which causes a bump in the loss.

**The generator.** `std::mt19937` can be written to a stream with `<<` and read back with `>>`. After restoring it produces exactly the sequence it would have produced next. Put it into a `std::stringstream` and store the string as its length followed by its bytes. Without this, a resumed loader starts its random sequence from the beginning, and the model trains again on batches it has already seen (see 11.5).

### Writing safely

- Write to `path + ".tmp"`, **close** the stream, check it, then `std::filesystem::rename` it to `path`. A rename replaces the old file in one step, so even if the program dies while writing, the previous checkpoint is intact. The check must come *after* `close()`, because the last buffered bytes are only written there.
- When loading, check the magic number, the version, the configuration, and that every read succeeded. A truncated file must fail loudly, not load half the weights.

### Your Task: Implement checkpoints

```cpp
inline void save_checkpoint(const std::string& path, GPT2& model, const AdamW& opt, int step, DataLoader& loader);
inline int  load_checkpoint(const std::string& path, GPT2& model, AdamW& opt, DataLoader& loader);   // returns the step
```

with small helpers `write_int`, `read_int`, `write_tensor`, `read_tensor`, `write_string` and `read_string`.

Test it the strict way (`test_load_save.cpp`). We train some steps, save, load into a freshly constructed model and optimiser, and compare the loss on the same batch. It must match bit for bit. Then take one more optimiser step with each model and compare again. That checks that $m$, $v$ and $t$ were restored, not just the weights.

## 11.2 The training program (`test_wikitext.cpp`)


This chart explaines how the training program in `test_wikitext.cpp` works. It is a simple loop that runs training steps, evaluates and saves checkpoints at intervals, and handles Ctrl+C. Feel free to make changes to the file. It contains all parameters of the model such as $C$, $H$, $N$, the batch size, the learning rate and the intervals for evaluation and saving, and I invite you to experiment with them.

```mermaid
flowchart TB
    start["load tokeniser, train.bin, valid.bin<br/>build model and optimiser"] --> ck{"checkpoint<br/>exists?"}
    ck -- "yes" --> load["load_checkpoint<br/>start_step = saved step"] --> loop
    ck -- "no" --> loop
    loop["for step = start_step … max_steps"] --> ev{"step % eval_interval == 0?"}
    ev -- "yes" --> evb["validation loss, sample text"] --> sv
    ev -- "no" --> sv{"step % save_interval == 0?"}
    sv -- "yes" --> svb["save_checkpoint"] --> tr
    sv -- "no" --> tr["one training step<br/>(chapter 7)"]
    tr --> sig{"Ctrl+C pressed?"}
    sig -- "yes" --> save2["save_checkpoint(step + 1), exit"]
    sig -- "no" --> loop
```

Points that matter:

- **Use the global step for the schedule.** Start the loop at the step returned by `load_checkpoint`, not at 0. Otherwise a resumed run would warm up again, and checkpoints would be labelled with the wrong step. After loading, also set `optimizer.lr = lr_at(start_step, …)`, so the first print shows the right value.
- **Decide `max_steps` before you start.** The cosine schedule is built around it. To train longer later, start a new schedule instead of extending the old one.
- **Save often, evaluate less often.** Writing a checkpoint takes a few seconds. An evaluation with 30 batches plus a sample costs as much as many training steps. Use separate intervals, for example save every 100 steps and evaluate every 500.
- **Save on Ctrl+C.** `std::signal(SIGINT, handler)` from `<csignal>` installs a handler. Almost nothing is safe to call inside a signal handler, so it only sets a flag:

  ```cpp
  volatile std::sig_atomic_t stop_requested = 0;
  void on_sigint(int) { stop_requested = 1; }
  ```

  The loop checks the flag after each step, saves with `step + 1` (that step is complete) and **returns**. If it only `break`s, the code after the loop saves again with `max_steps` and the run is marked as finished.

## 11.3 Running it

- **Log to a file** as well as the terminal, otherwise the scrollback of your terminal drops the beginning of the run. `stdbuf -oL ./test_wikitext 2>&1 | tee -ai runs/run3.log`. `-a` appends after a resume, `-i` makes `tee` ignore Ctrl+C. Without `-i`, Ctrl+C kills `tee` first, and your program dies of a broken pipe before it can save. `stdbuf -oL` makes the output appear line by line.
- **Run it in `tmux`,** so closing the editor or the terminal does not stop it.
- **Keep your computer cool.** Watch the GPU with `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu --format=csv -l 5`. A laptop GPU slows down when it gets hot or the charger is too weak. Capping the clock for example with `sudo nvidia-smi -lgc 300,1400` keeps it cooler, and since our GPU spends much of its time waiting for the CPU (chapter 12), the cap costs surprisingly little speed.

Test resuming before a long run. Run 30 steps without stopping, then start again from scratch, stop at step 10 and resume. The loss lines for steps 10–29 must match exactly.

## 11.4 How much training?

A rule of thumb from scaling-law research (the "Chinchilla" result) is that for a fixed compute budget, the best results come from roughly **20 training tokens per parameter**. The parameter count of our model is dominated by

$$\underbrace{V \cdot C}_{E} + N \cdot \underbrace{12\, C^2}_{\text{one block}}$$

| Model | Parameters | Tokens for ~20× | Steps with $B \cdot T = 4096$ |
|---|---|---|---|
| $C = 256$, $N = 4$ | ~5.3M | ~100M | ~25,000 |
| $C = 384$, $N = 4$ | ~10M | ~200M | ~50,000 |

WikiText-103 has about 130M tokens. One full pass over the data is a natural target.

## 11.5 Sample Results

*Here are the results of the runs made while writing this tutorial, on a GTX 1650 Ti Max-Q.*


A sample for $C=256$, $N=4$, $B=32$ after 12,500 steps of training and a final validation loss of 4.03:

> The story was directed by Chris Cobb. The story follows the murder of Hershel and Tanis after a car accident.

The text is grammatical, Wikipedia-like, and stays on a topic for a sentence or two, but it invents facts and drifts. That is what a model of this size can do, fluent and factual text needs hundreds of millions of parameters and billions of tokens. 

If you have stronger hardware and want a better model, you can try out making the model bigger by changing the parameters. There are also further ways to optimise the training by improving the matmul kernels by adding for example tiling which is also left as an exercise.
