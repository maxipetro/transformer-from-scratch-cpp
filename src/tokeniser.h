#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <map>
#include <utility>
#include <cstdint>
#include <cassert>
#include <limits>
#include <fstream>
#include <sstream>
#include <stdexcept>

// we implement BPE (Byte Pair Encoding) tokenizer here

// pack two 32-bit integers into a 64-bit integer
inline uint64_t pair_key(int a, int b) { return ((uint64_t)a << 32) | (uint32_t)b; }

// first a function that classifies bytes into 4 classes: letter, digit, space, and other
// everything greater than 128 is considered a letter
// 0 = letter, 1 = digit, 2 = space, 3 = other
inline int byte_class(unsigned char c)
{
    if (c >= 128)
        return 0; // letter
    else if (c >= 'a' && c <= 'z')
        return 0; // letter
    else if (c >= 'A' && c <= 'Z')
        return 0; // letter
    else if (c >= '0' && c <= '9')
        return 1; // digit
    else if (c == ' ')
        return 2; // space
    else
        return 3; // other
}

// split a string into chunks by byte class
// start a new chunk whenever the byte class changes, and attach the leading space to the following word
inline std::vector<std::string> split(const std::string& s)
{
    std::vector<std::string> chunks;
    std::string current_chunk;
    int current_class = -1;

    for (unsigned char c : s)
    {
        int c_class = byte_class(c);
        if (c_class != current_class)
        {
            // attach leading space if the new class is a letter or digit and current class is space
            if (current_class == 2 && (c_class == 0 || c_class == 1))
            {
                // remove trailing space from current chunk and attach it to the new chunk
                if (!current_chunk.empty() && current_chunk.back() == ' ')
                {
                    current_chunk.pop_back();
                    if(!current_chunk.empty())
                    {
                        chunks.push_back(current_chunk);
                    }
                    current_chunk.clear();
                    current_chunk += ' ';
                }

                else 
                {
                    if (!current_chunk.empty())
                    {
                        chunks.push_back(current_chunk);
                    }
                    current_chunk.clear();
                }

            }

            else if (!current_chunk.empty())
            {
                chunks.push_back(current_chunk);
                current_chunk.clear();
            }

            current_class = c_class;
        }
        current_chunk += c;
    }

    if (!current_chunk.empty())
    {
        chunks.push_back(current_chunk);
    }

    return chunks;
}

// build a table of unqiue chunks and their frequencies
inline std::unordered_map<std::string, long> build_chunk_frequency_table(const std::vector<std::string>& chunks)
{
    std::unordered_map<std::string, long> freq_table;
    for (const auto& chunk : chunks)
    {
        freq_table[chunk]++;
    }
    return freq_table;
}

// turn the frequency table into a list of (std::vector<int> ids, long count) entries, one per unique chunk, with the ids being the chunk’s bytes
inline std::vector<std::pair<std::vector<int>, long>> make_chunk_list(const std::unordered_map<std::string, long>& freq_table)
{
    std::vector<std::pair<std::vector<int>, long>> token_id_lists;
    for (const auto& pair : freq_table)
    {
        const std::string& chunk = pair.first;
        long count = pair.second;
        std::vector<int> ids;
        for (unsigned char c : chunk) ids.push_back(c);
        token_id_lists.push_back({std::move(ids), count});
    }
    return token_id_lists;
}


    // count all adjacent pairs, weighted by the chunk counts, in an unordered_map<uint64_t, long>
    // std::unordered_map<uint64_t, long> pair_counts;

// merge pairs of chunks 
inline void merge_pair(std::vector<int>& ids, int a, int b, int new_id)
{
    for (int i = 0; i < (int)ids.size(); ++i)
    {
        if (ids[i] == a && i + 1 < (int)ids.size() && ids[i + 1] == b)
        {
            ids[i] = new_id;
            ids.erase(ids.begin() + i + 1);
        }
    }
}



// Pair counting: for each chunk, for each adjacent pair (ids[i], ids[i+1]) we add the chunk’s count to pair_counts[key(a, b)]
// we return the most frequent pairs, these are the pairs that were merged in the BPE algorithm, token_id_lists is updated in place to reflect the merges, and the new ids are assigned starting from 256
inline std::vector<std::pair<int,int>> bpe_from_token_id_lists(std::vector<std::pair<std::vector<int>, long>>& token_id_lists, int V)
{
    int vocabulary_size = V;

    std::vector<std::pair<int,int>> most_frequent_pairs;

    for(int v = 256; v < vocabulary_size - 1; ++v) // create a new id for each merge, starting from 256
    {
        // count all adjacent pairs, weighted by the chunk counts, in a std::map<std::pair<int, int>, long>
        std::map<std::pair<int, int>, long> pair_counts;

        for(const auto& chunk : token_id_lists)
        {
            const std::vector<int>& ids = chunk.first;

            long count = chunk.second;

            for (int64_t i = 0; i + 1 < ids.size(); ++i)
            {
                int a = ids[i];
                int b = ids[i + 1];

                pair_counts[{a, b}] += count;
            }
        }

        // pick the most frequent pair, on ties pick the one with the smaller key
        std::pair<int, int> most_frequent_pair;

        long max_count = 0;
        for (const auto& pair : pair_counts)
        {
            if (pair.second > max_count)
            {
                max_count = pair.second;
                most_frequent_pair = pair.first;
            }
        }

        // if max_count is 0 or pair_counts is empty, then there are no more pairs to merge
        if(max_count == 0 || pair_counts.empty())
        {
            break; // no more pairs to merge
        }

        // add the most frequent pair to the list of most frequent pairs
        most_frequent_pairs.push_back(most_frequent_pair);

        // merge the most frequent pair into a new id, and update the token_id_lists accordingly
        for (auto& chunk : token_id_lists)
        {
            merge_pair(chunk.first, most_frequent_pair.first, most_frequent_pair.second, v);
        }

    }

    return most_frequent_pairs;
}

// the tokeniser
struct Tokeniser
{
    std::vector<std::pair<int,int>> merges; // list of merges, each merge is a pair of token ids
    std::vector<std::string> vocab; // list of token strings, indexed by token id
    std::unordered_map<uint64_t, int> rank; // packed pair -> new id (= 256 + merge index)
    std::unordered_map<std::string, std::vector<int>> cache; // cache for previously encoded chunks
    int endoftext_id; // id of <|endoftext|>

    void save(const std::string& filename)
    {
        std::ofstream file(filename, std::ios::binary);
        
        // write the merges to a text file, one line per merge with the two ids, a b, in training order, write V on the first line.
        file << vocab.size() << "\n";
        for (const auto& merge : merges)
        {
            file << merge.first << " " << merge.second << "\n";
        }
        file.close();
    }

    void build_from_merges(int V)
    {
        // build the vocabulary from the token_id_lists and merges
        vocab.resize(256);

        for (int i = 0; i < 256; ++i)
        {
            vocab[i] = std::string(1, static_cast<char>(i));
        }

        // add the merged tokens to the vocabulary
        for (const auto& merge : merges)
        {
            int a = merge.first;
            int b = merge.second;
            std::string token = vocab[a] + vocab[b];
            vocab.push_back(token);
        }

        // after merges add <|endoftext|>
        endoftext_id = vocab.size();
        vocab.push_back("<|endoftext|>");

        // build the rank map
        rank.clear();
        for (long i = 0; i < merges.size(); ++i)
        {
            int a = merges[i].first;
            int b = merges[i].second;
            uint64_t packed_pair = pair_key(a, b);
            rank[packed_pair] = 256 + i; // new id starts from 256
        }

        assert((int)vocab.size() == V);
        assert(endoftext_id == V - 1);
    }

    void load(const std::string& filename)
    {
        std::ifstream file(filename, std::ios::binary);

        if (!file) 
            throw std::runtime_error("Could not open file for reading: " + filename);
        
        int V;

        file >> V;

        file.ignore(); // ignore the newline character after V
        
        merges.clear();
        cache.clear();
        rank.clear();

        // read the merges back
        while (true)
        {
            int a, b;
            if (!(file >> a >> b))
                break;
            merges.push_back({a, b});
        }

        // rebuild the vocabulary and rank from merges
        build_from_merges(V);

        file.close();
    }

    void train(const std::string& text, int V = 300)
    {
        // clear the cache
        cache.clear();

        // split the text into chunks by byte class
        std::vector<std::string> chunks = split(text);

        // build a table of unqiue chunks and their frequencies
        std::unordered_map<std::string, long> freq_table = build_chunk_frequency_table(chunks);

        // turn the frequency table into a list of (std::vector<int> ids, long count) entries, one per unique chunk, with the ids being the chunk’s bytes
        std::vector<std::pair<std::vector<int>, long>> token_id_lists = make_chunk_list(freq_table);

        // run BPE on the token_id_lists to get the most frequent pairs
        merges = bpe_from_token_id_lists(token_id_lists, V);

        // build the vocabulary and rank from merges
        build_from_merges(V);
    }

    std::vector<int> encode(const std::string& text)
    {
        // split the text into chunks by byte class
        std::vector<std::string> chunks = split(text);

        std::vector<int> encoded;

        for(const auto& chunk : chunks)
        {
            // look the chunk up in the cache,  if found, append the cached ids and continue. After encoding, store the result.
            auto it = cache.find(chunk);
            if (it != cache.end())
            {
                encoded.insert(encoded.end(), it->second.begin(), it->second.end());
                continue;
            }

            // convert the chunk to byte ids
            std::vector<int> byte_ids;
            for (unsigned char c : chunk)
            {
                byte_ids.push_back(c);
            }


            // look at every adjacent pair, and find the one with the smallest value in rank, i.e. the merge learned earliest
            while (true)
            {
                int smallest_rank = std::numeric_limits<int>::max();
                std::pair<int, int> best_pair = {-1, -1};

                for (int i = 0; i + 1 < (int)byte_ids.size(); ++i)
                {
                    int a = byte_ids[i];
                    int b = byte_ids[i + 1];
                    
                    uint64_t packed_pair = pair_key(a, b);

                    auto r_it = rank.find(packed_pair);

                    if (r_it != rank.end())
                    {
                        int r = r_it->second;
                        if (r < smallest_rank)
                        {
                            smallest_rank = r;
                            best_pair = {a, b};
                        }
                    }
                }

                // if we found a best pair, merge it into a new id, and update the byte_ids accordingly
                if (best_pair.first != -1)
                {
                    // the rank is the new id
                    merge_pair(byte_ids, best_pair.first, best_pair.second, smallest_rank);
                }

                else
                {
                    // no more pairs to merge, we are done
                    break;
                }
            }

            // add the byte_ids to the encoded output
            encoded.insert(encoded.end(), byte_ids.begin(), byte_ids.end());
            
            // store the result in the cache
            cache[chunk] = byte_ids;
        }

        return encoded;
    }

    std::string decode(const std::vector<int>& token_ids)
    {
        std::string text;

        for (int id : token_ids)
        {
            text += vocab[id];
        }
        return text;
    }
};
