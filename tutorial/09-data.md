# Chapter 9: Data: WikiText, cleaning and batching

So far the model has seen one sentence. This chapter builds everything between "a pile of Wikipedia text" and "a stream of training batches". The goal is to train the model on a large dataset of English Wikipedia articles, which requires cleaning the text, tokenising it, and producing batches of input-target pairs for training.

## 9.1 The data: WikiText-103

Raw Wikipedia dumps are XML full of wiki markup (templates, tables, references, infoboxes), and extracting clean text from them is a project of its own. We use **WikiText-103** instead, a standard language modelling dataset of about 28,000 good and featured English Wikipedia articles with most markup removed, about 516 MB of text and about 130 million tokens with our tokeniser. That is the right scale for a laptop.

Use the **raw** version (`wikitext-103-raw-v1`), not the word-level one, which replaces rare words by an `<unk>` token. The original download link is down, but a copy of the zip is hosted on Hugging Face at https://huggingface.co/datasets/mattdangerw/wikitext-103-raw. It contains `wiki.train.raw`, `wiki.valid.raw` and `wiki.test.raw`, so the split into training and validation data is already done. Put them into `tests/data/wikitext-103-raw-v1/`.

## 9.2 Cleaning the text (`dataloader.h`)

Open `wiki.train.raw` and look at it before writing any code. You will notice two things.

**1. Article structure.** Each article starts with a title line like ` = Valkyria Chronicles III = `, sections look like ` = = Reception = = `, subsections have three `=`. Each other line is a complete paragraph, and blank lines separate them.

**2. Leftovers from word-level tokenisation.** Even the raw version has spaces around punctuation and special codes inside numbers and hyphenated words. Written with `·` for spaces:

| WikiText has | should become |
|---|---|
| `city·,·which` | `city,·which` |
| `known·.` | `known.` |
| `1850·)·was` | `1850)·was` |
| `·(·in` | `·(in` |
| `well·@-@·known` | `well-known` |
| `1·@,@·000` / `3·@.@·5` | `1,000` / `3.5` |
| `city·'s` / `did·n't` | `city's` / `didn't` |
| `the·"·Nameless·",` | `the·"Nameless",` |

If we train on the text as it is, the model learns to write `well @-@ known`.

Notice that every rule *removes* a space, none adds one. A function `clean_text` therefore copies the text character by character and only decides when to skip a space:

- skip a space if the next character is `,` `.` `;` `:` `)` `!` `?` or a newline
- skip a space if it is followed by `'s`, `'t` or `n't`
- skip a space if the last character written is `(` or a newline
- for the `@-@` codes, remove the spaces on both sides and write the middle character
- for quotes, keep a flag `in_quote`. An opening quote drops the space after it, a closing quote drops the space before it. Reset the flag at every newline, so a paragraph with an odd number of quotes does not flip every quote in the rest of the file.

Every rule that looks ahead or back must check its bounds (`i + 2 < text.size()`, `!cleaned.empty()`), and watch the precedence of `&&` and `||`, because `a && b || c` means `(a && b) || c`. Do not aim for perfection. When the cleaned paragraphs read like normal English, stop.

### Lines, titles and end-of-text

After cleaning, process the text line by line:

- **Skip empty lines.**
- **Article titles** are lines starting with `"= "` but not with `"= ="`. Insert `<|endoftext|>` *before* the title, so the title belongs to its article.
- **Strip the `=` markup** of titles and headings of any level. `line.find_first_not_of("= ")` and `line.find_last_not_of("= ")` find the text between the markup in one go, no counting needed.
- **Encode each line plus `"\n"`.** `std::getline` removes the newline, and without it all paragraphs of an article would run together. Keep newlines as their own tokens, in WikiText they are real paragraph boundaries.

The result reads like a normal plain-text article, with `<|endoftext|>`, a title, paragraphs and headings each on their own line.

## 9.3 Encoding the dataset once

Tokenising hundreds of megabytes takes time, so we do it once and save the result as a binary file of `uint16_t`. All ids are below 8192 and fit easily into 16 bits (up to 65,535). That halves the file size compared to `int`, so 130 million tokens take about 260 MB.

The encoder produces `std::vector<int>`. **Convert to `uint16_t` before writing.** Writing the `int` buffer with a byte count of `size() * sizeof(uint16_t)` would write every token as its low half followed by its high half (0), so the file would contain `id₀, 0, id₁, 0, …` and only the first half of the data. Since token 0 decodes to an invisible `'\0'` byte, decoded batches would even look fine.

After writing, check the result. The file size in bytes is 2 × the number of tokens, there are (almost) no zeros in it, there is roughly one `<|endoftext|>` per article, and decoding the first few hundred tokens gives clean text.

### Your Task: The preparation program

`test_wikitext_prepare.cpp` is the preparation program. It

1. reads and cleans `wiki.train.raw` and `wiki.valid.raw`,
2. trains the tokeniser with $V = 8192$ on the first 50 MB of cleaned training text and saves it (this takes a few minutes),
3. encodes both files line by line into `tests/data/wikitext_train.bin` and `tests/data/wikitext_valid.bin`.

Each step is skipped if its output file already exists, so **delete the output files whenever you change the cleaning**. Implement `clean_text` in `dataloader.h`:

```cpp
inline std::string clean_text(const std::string& text);
```

and run the preparation program. It starts by printing `clean_text` applied to three test lines.

## 9.4 Batching

At training time we load `wikitext_train.bin` completely into a `std::vector<uint16_t>`. A batch consists of $B$ random windows of length $T + 1$. For each sequence $b$:

1. pick a random start position $s$ between $0$ and $N - T - 1$,
2. inputs `tokens[s … s+T−1]`,
3. targets `tokens[s+1 … s+T]`.

This is exactly the shift by one from the overfitting experiment, done $B$ times at random places. Windows can cross article boundaries, which is fine and standard. The model sees `<|endoftext|>` in the middle of a window and learns that what comes after it is unrelated.

**The loader owns its own random generator**, seeded with its own number. Then the data order and the model initialisation are independent. Changing the model size, which consumes a different number of random values during initialisation, does not change the batches. In chapter 11 we will also save the state of this generator in the checkpoint.

### Your Task: Implement the data loader (`dataloader.h`)

```cpp
struct DataLoader
{
    DataLoader(int seed);                    // seeds m_gen
    void load(std::string filename);         // reads the whole .bin file
    void next_batch(int B, int T, std::vector<int>& ids, std::vector<int>& targets);

    std::mt19937 m_gen;
    std::vector<uint16_t> data_bin;
};
```

In `load`, resize the vector to `file_size / sizeof(uint16_t)` *before* reading, read exactly `data_bin.size() * sizeof(uint16_t)` bytes (so an odd-sized file can never write past the end), and check that the read succeeded. Test it by decoding the inputs and targets of one batch and checking that the targets are the inputs shifted by one token.

## 9.5 Validation (`train_utils.h`)

The training loss alone cannot tell whether the model learns *language* or just memorises the training text. The validation set can, because it is text the model never trains on.

Every few hundred steps, compute the mean loss over a **fixed** set of validation batches. Reset the validation loader's generator to a fixed seed first, so every evaluation sees the same batches and changes in the validation loss come from the model. Use only forward passes, no backward and no optimiser step. And only call it *between* training steps, because it overwrites the cached activations of all layers.

```cpp
inline float evaluate(GPT2& model, DataLoader& val_loader, int B, int T, int n_batches, unsigned seed);
```

How to read the two curves:

- training and validation loss falling together means the model learns things that generalise
- validation loss slightly above the training loss is normal
- validation loss rising while the training loss keeps falling means overfitting

A common way to report the loss is the **perplexity** $e^L$, which means the model is as uncertain as if it had to choose uniformly among that many tokens. At initialisation it is about $V = 8192$.

Use enough batches for a stable estimate. With 10 batches the validation loss jumps by $\pm 0.05$ between evaluations, which hides the differences you care about late in training. 30 or more is better.
