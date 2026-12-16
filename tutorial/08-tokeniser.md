# Chapter 8: The BPE tokeniser

So far each token was one byte. In this chapter we replace that with a learned vocabulary of character sequences, **byte-pair encoding (BPE)**, the scheme GPT-2 uses. Everything happens on the CPU and has nothing to do with parallel kernels, so this chapter is plain C++ with `std::unordered_map`, `std::string` and `std::vector`.

## 8.1 Bytes, words or something in between?

**Bytes** work for any text with only 256 tokens, but sequences get long. An English word plus its space is about 5–6 bytes, so a context of $T = 256$ bytes holds only about 45 words, and attention's cost grows with $T^2$. The model also has to spend capacity learning to *spell* before it can do anything with a word.

**Whole words** make sequences short and every token meaningful. But large text corpora such as Wikipedia have millions of distinct words, names and numbers and we cannot have a logit for each one, and any word not in the vocabulary could not be represented at all.

**Subword tokens** are the middle ground. Frequent words become single tokens (" the", " of"), rarer words are split into frequent pieces (" unbelievable" might become " un" + "belie" + "vable"). Since the 256 bytes always stay in the vocabulary, *any* text can be encoded, in the worst case it falls back to bytes. Nothing is ever unknown.

## 8.2 How BPE builds a vocabulary

BPE learns which pieces to use from the training text itself, with a simple greedy rule:

1. Start with the 256 byte tokens. The text is a sequence of byte ids.
2. Count every **adjacent pair** of tokens in the text.
3. Take the **most frequent pair**, give it a new id (256, then 257, …) and replace every occurrence of that pair with the new id.
4. Repeat from step 2 until the vocabulary has the target size.

The result is an ordered **list of merges**, "first $(a, b)$ became 256, then $(256, c)$ became 257, …". That list *is* the tokeniser.

![BPE merges](img/bpe-merges.svg)

Some details that matter:

- **Replacing is non-overlapping, left to right.** "aaa" with the pair (a, a) becomes "Z a", not something that merges the middle "a" twice.
- **Ties need a deterministic rule.** In the second row, "Za" and "ab" both occur twice. We pick the pair with the smaller key, so training gives the same result every time.
- **Merges build on earlier merges.** X is made of Z and Y, so one token can come to represent a long string. On real text this is how " the" or "ation" become single tokens.

## 8.3 Pre-tokenisation: we never merge across words

Applied to raw text, BPE would happily create tokens like "e t" (the end of "the" plus the start of "tree"), because that pair is frequent across word boundaries. Such tokens waste space in the vocabulary. So before BPE we split the text into **chunks** and only count and merge pairs *within* a chunk.

We classify each byte as a letter, digit, whitespace or other, and start a new chunk whenever the class changes. GPT-2 also attaches **the space to the start of the following word**, so " the" (with a space) and "the" are different tokens, and most words appear in their spaced form. This makes decoding also trivialn since we just need to concatenate all pieces and the spaces come out right.

| Text | Chunks |
|---|---|
| `Hello world` | `[Hello] [ world]` |
| `a··b` (two spaces) | `[a] [ ] [ b]`, only the last space moves |
| `abc123` | `[abc] [123]`, no space is invented |
| `Zürich, 2024.` | `[Zürich] [,] [ 2024] [.]` |

Two remarks:

- **Treat every byte ≥ 128 as a letter.** Those are the parts of multi-byte UTF-8 characters like "ü", and grouping them with letters keeps words like "Zürich" together.
- **Move the space, do not add one.** When a letter or digit chunk starts and the chunk you are closing ends in a space, take that last space off the old chunk and start the new chunk with it.

The invariant to test is that **concatenating all chunks must give back exactly the original string.**

GPT-2 does this splitting with a regular expression. `std::regex` exists but is slow and handles Unicode poorly, so a hand-written loop is shorter and much faster.

## 8.4 Training efficiently

The naive algorithm rescans the whole text for every merge, which is far too slow for thousands of merges. Two simple measures make it practical:

1. **Count unique chunks, not occurrences.** Wikipedia has billions of words but only a few million *distinct* chunks, and their frequencies are very skewed (" the" appears millions of times). So build a table `chunk → count` first, represent each unique chunk as a vector of ids, and weight each pair by its chunk's count.
2. **Train on a sample.** The frequent patterns are in generalthe same in 50 MB of Wikipedia as in 500 MB, so we can train on a random sample of the text that is not too large.

A pair of two ids can be packed into a single 64-bit key, `((uint64_t)a << 32) | b`, for use in a hash map. Using one helper `pair_key(a, b)` everywhere guarantees that training and encoding pack pairs the same way.

## 8.5 Encoding and decoding

**Decoding** is easy. We keep a table `vocab[id]` of byte strings. `vocab[0…255]` are the single bytes, and each merge $(a, b) \mapsto$ `new` sets `vocab[new] = vocab[a] + vocab[b]`. Decoding concatenates `vocab[id]`.

**Encoding** must apply the merges in the order they were learned, since later merges assume earlier ones already happened (X only exists once Z and Y do). For each chunk:

1. start with its bytes as ids,
2. find the adjacent pair whose merge was learned **earliest** (lowest rank),
3. if there is none, the chunk is done. Otherwise merge it and go back to step 2.

Store the merges in a map `pair → new id`. Since `new id = 256 + rank`, the id is also the rank. In real text the same chunks appear over and over, so a **cache** `chunk → ids` makes encoding many times faster. It is purely an optimisation, the result is identical with or without it. It must be cleared whenever the merges change.

## 8.6 The end-of-text token

Wikipedia is a collection of separate articles. We reserve one extra id, `<|endoftext|>`, and insert it between articles, so the model learns where one document ends and another begins. It is never produced by merging, it is just one more id at the end of the vocabulary. With $V = 8192$ we have 256 bytes, 7935 merges (ids 256 to 8190) and `<|endoftext|>` with id 8191.

Because `split` would break the literal string "<|endoftext|>" into pieces, never put it into text. Insert the id directly into the list of ids.

## 8.7 Choosing the vocabulary size

A larger $V$ means shorter sequences and more meaningful tokens. But the logits $\{B, T, V\}$, their gradients and $E$ $\{V, C\}$ all grow with $V$. With $B = 16$ and $T = 256$, $V = 8192$ gives about 33.5M floats of logits (134 MB), and the same again for the probabilities and the gradient, which is comfortable on a 4 GB GPU. We will typically use **$V = 8192$**. On English Wikipedia this gives about 4 bytes per token.

## 8.8 Your Task: Implement the tokeniser (`tokeniser.h`)

Build the tokeniser bottom up, testing each piece before the next one:

```cpp
inline uint64_t pair_key(int a, int b);
inline int byte_class(unsigned char c);                       // 0 letter (and all bytes >= 128), 1 digit, 2 space, 3 other
inline std::vector<std::string> split(const std::string& s);  // pre-tokenisation
inline std::unordered_map<std::string, long> build_chunk_frequency_table(const std::vector<std::string>& chunks);
inline std::vector<std::pair<std::vector<int>, long>> make_chunk_list(const std::unordered_map<std::string, long>& freq_table);
inline void merge_pair(std::vector<int>& ids, int a, int b, int new_id);     // non-overlapping, left to right
inline std::vector<std::pair<int,int>> bpe_from_token_id_lists(std::vector<std::pair<std::vector<int>, long>>& token_id_lists, int V);

struct Tokeniser
{
    std::vector<std::pair<int,int>> merges;                    // in training order
    std::vector<std::string> vocab;                            // id -> byte string
    std::unordered_map<uint64_t, int> rank;                    // packed pair -> new id
    std::unordered_map<std::string, std::vector<int>> cache;   // chunk -> ids
    int endoftext_id;

    void train(const std::string& text, int V);
    void build_from_merges(int V);   // rebuilds vocab, rank and endoftext_id, used by train and load
    std::vector<int> encode(const std::string& text);
    std::string decode(const std::vector<int>& ids);
    void save(const std::string& filename);   // V, then one "a b" line per merge
    void load(const std::string& filename);
};
```

Watch out for:

- **Signed `char`.** Converting a `std::string` with `std::vector<int> ids(s.begin(), s.end())` turns every byte ≥ 128 into a negative number on x86. Always go through `unsigned char`. With pure ASCII the bug is invisible, the first "ü" breaks everything.
- **Stop early** in training if no pair is left (tiny inputs), and assert afterwards that `vocab.size() == V` and `endoftext_id == V - 1`. The model's $V$ must always match the tokeniser.
- **`train` and `load` share `build_from_merges`**, so they can never get out of sync.

Run `test_tokeniser.cpp`. It checks:

1. the concatenation invariant of `split` on tricky inputs (leading, trailing and double spaces, `abc123`, `Zürich, 2024.`, newlines)
2. `merge_pair` on `[a,a,a,b]`, `[a,b,a,b]` and `[a,a]`
3. training on "aaabdaaabac" with $V = 260$, which gives the merges (a, a), (a, b), (256, 257) and the encoding `[258, 100, 258, 97, 99]`
4. training with $V = 8000$ on a book in `tests/data/marx-kapital.txt` (Marx' *Capital* from Project Gutenberg, download it as plain text first), the round trip `decode(encode(s)) == s` and saving and loading.

When it runs on the book, look at the result:

- **the first merges** should be the classic English ones, " t", "he", " the", "in", "re", " of"
- **bytes per token** on a paragraph that is *not* in the training text should be around 3.5–4.5. A ratio near 1 means merges are not applied, a much higher one means chunks merge across word boundaries
- **the last merges** show the vocabulary of the training text. That is why the tokeniser for the real model is trained on Wikipedia itself (chapter 9).

Training with $V = 8000$ on a 2 MB book takes about a minute with the simple "recount everything per merge" algorithm, which is fine for something that runs once.
