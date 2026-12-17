# Chapter 10: Generating text

In the overfitting test we already generated text greedily, always taking the most likely next token. For a model trained on real text, greedy decoding is a poor choice, it quickly falls into loops ("the city of the city of the city of …"), because once a phrase is likely, repeating it stays likely. Real generation **samples** from the predicted distribution, with two controls.

## 10.1 The generation loop

```mermaid
flowchart TB
    P["ids = encode(prompt)"] --> W["window = last T_max ids"]
    W --> F["logits = model.forward(window, 1, window.size())"]
    F --> R["z = last row of logits"]
    R --> S["temperature, top-k, softmax"]
    S --> D["sample next id"]
    D --> E{"next == endoftext?"}
    E -- "no" --> A["append to ids"] --> W
    E -- "yes" --> O["decode(ids)"]
```

- **The window.** The positional embedding has no rows beyond $T_{\max} - 1$, so the model only ever sees the most recent $T_{\max}$ tokens. Keep the *full* `ids` for decoding, so the prompt and all generated text are returned.
- **The last row.** The logits have one row per position of the window. The prediction for the next token is in the row of the **last** position, `window.size() - 1`.
- **Do the sampling on the host.** It is one row of $V$ numbers per token, nothing for a CPU.

## 10.2 Temperature


The temperature parameter $\tau$ controls how sharp the distribution is. Divide the logits by a temperature $\tau$ before the softmax:

$$p_i = \text{softmax}(z_i / \tau)$$

- $\tau = 1$ samples from the model's actual distribution,
- $\tau < 1$ (for example 0.7) makes the distribution sharper, giving more coherent but less varied text,
- $\tau > 1$ flattens it, which is more surprising, and eventually incoherent.

For $\tau \to 0$, sampling becomes greedy decoding. As always, subtract the row maximum before `exp`, because with $\tau = 0.5$ a logit of 44 already overflows a float.

## 10.3 Top-k

Keep only the $k$ most likely tokens (for example $k = 40$), and sample from those. A small model assigns some probability to thousands of nonsensical tokens. Each one is unlikely, but together they are likely enough that one of them gets picked every few words. Top-k cuts off that long tail.

Useful standard library pieces:

- `std::partial_sort` (or `std::nth_element`) on a vector of `(id, probability)` pairs finds the $k$ largest without sorting everything. Clamp $k$ to at most $V$ first.
- `std::discrete_distribution<int>` takes a list of weights (they need not sum to 1) and draws an index from them. **The index it returns is a position in the top-k list, not a token id.** Look up the id stored at that position.

Give generation its own random generator, so sampling does not change the training batches.

## 10.4 Prompts

The model is not a chatbot. It has only seen Wikipedia articles, which almost never contain questions like "What is a cat?". It simply continues text as if it were in the middle of an article. Good prompts look like the beginning of a Wikipedia sentence, like "The cat is a", "In 1914,", "The album was released on".

**No trailing space.** The tokeniser attaches spaces to the following word, so with "The history of " the model would have to continue after a lone space token, which almost never appears in the training data. Use "The history of" and let the model produce " Rome" as one token.

## 10.5 Your Task: Implement `generate` (`train_utils.h`)

```cpp
inline std::string generate(GPT2& model, Tokeniser& tokeniser, const std::string& prompt,
                            int n_tokens, float temperature, int top_k, std::mt19937& gen);
```

Stop early when the model produces `<|endoftext|>`. Like `evaluate`, `generate` runs forward passes and overwrites the cached activations, so only call it between training steps.

## 10.6 Ideas for better samples

Some of the incoherence of a small model comes from sampling, not from the model. Things to try:

- a lower temperature (0.6–0.7)
- **top-p (nucleus) sampling** keeps the smallest set of tokens whose probabilities add up to $p = 0.9$. It adapts to how sure the model is, which works better than a fixed $k$
- a **repetition penalty** divides the logits of tokens that appeared in the last ~50 tokens by about 1.2 to reduce loops
- a **KV cache**, our loop reruns the model over the whole window for every new token. Real inference systems keep the keys and values of earlier positions. For a few samples during training, the simple version is fine.
