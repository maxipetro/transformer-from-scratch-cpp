#include <iostream>
#include <fstream>
#include <sstream>

#include "tokeniser.h"


int main()
{
    std::string text = "abc123 the quick brown fox jumps over the lazy dog\ntest. Zürich, 2024.";

    std::vector<std::string> chunks = split(text);

    for (const auto& chunk : chunks)
    {
        std::cout << "[" << chunk << "]" << std::endl;
    }

    // concatenation test
    std::string concatenated;
    for (const auto& chunk : chunks)
    {
        concatenated += chunk;
    }
    std::cout << "Concatenated: [" << concatenated << "]" << std::endl;

    // check if concatenated string is equal to original string
    if (concatenated == text)
    {
        std::cout << "Concatenation test passed!" << std::endl;
    }
    else
    {
        std::cout << "Concatenation test failed!" << std::endl;
        return 1;
    }

    // merge_pair test
    std::vector<int> ids({'a', 'a', 'a', 'b'});

    merge_pair(ids, 'a', 'a', 256);

    // print the ids after merging
    std::cout << "Ids after merging: ";
    for (int id : ids)
    {
        std::cout << id << " ";
    }
    std::cout << std::endl;


    ids = {'a', 'b', 'a', 'b'};

    merge_pair(ids, 'a', 'b', 256);

    // print the ids after merging
    std::cout << "Ids after merging: ";
    for (int id : ids)
    {
        std::cout << id << " ";
    }
    std::cout << std::endl;


    ids = {'a'};

    merge_pair(ids, 'a', 'a', 256);

    // print the ids after merging
    std::cout << "Ids after merging: ";
    for (int id : ids)
    {
        std::cout << id << " ";
    }
    std::cout << std::endl;

    std::string text2 = "aaabdaaabac";

    chunks = split(text2);

    std::unordered_map<std::string, long> freq_table = build_chunk_frequency_table(chunks);

    std::vector<std::pair<std::vector<int>, long>> chunk_list = make_chunk_list(freq_table);

    std::vector<std::pair<int,int>> result = bpe_from_token_id_lists(chunk_list, 300);

    // print the result of bpe_from_token_id_lists
    std::cout << "Result of bpe_from_token_id_lists:" << std::endl;
    for (const auto& pair : result)
    {
        int a = pair.first;
        int b = pair.second;
        std::cout << "Pair: (" << a << ", " << b << ")" << std::endl;
    }

    // print chunk_list
    std::cout << "Chunk list:" << std::endl;
    for (const auto& chunk : chunk_list)
    {
        const std::vector<int>& ids = chunk.first;
        long count = chunk.second;
        std::cout << "Chunk: [";
        for (size_t i = 0; i < ids.size(); ++i)
        {
            std::cout << ids[i];
            if (i + 1 < ids.size())
            {
                std::cout << ", ";
            }
        }
        std::cout << "], Count: " << count << std::endl;
    }

    //the vocab table: vocab[0…255] are single-byte strings, and for each merge k, vocab[256 + k] = vocab[a] + vocab[b]. Print the merges as strings, e.g. "aa" + "ab" → "aaab", which is far easier to read than ids.


    std::vector<std::string> vocab(256);


    std::cout << "Vocabulary table:" << std::endl;

    for (int i = 0; i < 256; ++i)
    {
        vocab[i] = std::string(1, static_cast<char>(i));
        std::cout << "vocab[" << i << "] = " << static_cast<char>(i) << std::endl;
    }

    for(auto [a,b] : result)
    {
        vocab.push_back(vocab[a] + vocab[b]);

        std::cout <<  vocab.back() << " = " << vocab[a] << " + " << vocab[b]  << std::endl;
    }


    // test the tokeniser
    Tokeniser tokeniser;
    text = "aaabdaaabac";

    std::cout << "Training tokeniser on text: " << text << std::endl;

    tokeniser.train(text, 260);

    std::cout << "Encoding text: " << text << std::endl;

    std::vector<int> encoded = tokeniser.encode("aaabdaaabac");

    std::cout << "Encoded: "; // expect Encoded: [258 100 258 97 99 ]
    std::cout << "[";
    for (int id : encoded)
    {
        std::cout << id << " ";
    }
    std::cout << "]" << std::endl;


    std::string decoded = tokeniser.decode(encoded);

    std::cout << "Decoded: " << decoded << "" << std::endl;

    if(decoded == text)
    {
        std::cout << "Encoding/decoding test passed!" << std::endl;
    }

    else
    {
        std::cout << "Encoding/decoding test failed!" << std::endl;
        return 1;
    }


    // now test on .txt file

    std::cout << "Testing tokeniser on file: data/marx-kapital.txt" << std::endl;

    // read the contents of the file "data/marx-kapital.txt" into a string
    std::ifstream file("tests/data/marx-kapital.txt");
    if (!file)
    {
        std::cerr << "Error opening file: data/marx-kapital.txt" << std::endl;
        return 1;
    }

    std::stringstream buffer;
    buffer << file.rdbuf(); // Liest den gesamten Datei-Buffer in den Stream
    text = buffer.str(); // Konvertiert den Stream in einen String

    std::cout << "Training tokeniser on text of length: " << text.size() << std::endl;

    // vocab size 8000
    tokeniser.train(text, 8000);

    //text2 = "The capital is the central element of the capitalist mode of production, and it is the driving force behind the accumulation of wealth and the exploitation of labor.";
    text2 = "Biology is the scientific study of life, bridging the microscopic world of cellular machinery with the vast complexity of global ecosystems. At its core, this dynamic field explores how living organisms—from single-celled bacteria to massive blue whales—grow, reproduce, adapt, and interact with their environments. By deciphering the genetic code written in DNA, biologists can trace the evolutionary history of species and understand the fundamental mechanisms that drive cellular respiration, metabolism, and photosynthesis. Ultimately, studying biology not only unveils the intricate beauty of nature's designs but also provides critical insights into medicine, conservation, and the sustainable future of our planet.";
    
    std::cout << "Encoding text: " << text2 << std::endl;

    encoded = tokeniser.encode(text2);

    std::cout << "Encoded: ";
    std::cout << "[";
    for (int id : encoded)
    {
        std::cout << id << " ";
    }
    std::cout << "]" << std::endl;


    decoded = tokeniser.decode(encoded);

    std::cout << "Decoded: " << decoded << "" << std::endl;

    if(decoded == text2)
    {
        std::cout << "Encoding/decoding test passed!" << std::endl;
    }

    else
    {
        std::cout << "Encoding/decoding test failed!" << std::endl;
        return 1;
    }

    // Print the first and last 30 merges as strings.
    std::cout << "First 30 merges:" << std::endl;
    for (int i = 0; i < std::min(30, (int)tokeniser.merges.size()); ++i)
    {
        int a = tokeniser.merges[i].first;
        int b = tokeniser.merges[i].second;
        std::cout << tokeniser.vocab[a] << " + " << tokeniser.vocab[b] << " -> " << tokeniser.vocab[256 + i] << std::endl;
    }

    std::cout << "Last 30 merges:" << std::endl;
    for (int i = std::max(0, (int)tokeniser.merges.size() - 30); i < (int)tokeniser.merges.size(); ++i)
    {
        int a = tokeniser.merges[i].first;
        int b = tokeniser.merges[i].second;
        std::cout << tokeniser.vocab[a] << " + " << tokeniser.vocab[b] << " -> " << tokeniser.vocab[256 + i] << std::endl;
    }


    std::cout << "Saving tokeniser to file: tests/data/tokeniser_save.bin" << std::endl;

    tokeniser.save("tests/data/tokeniser_save.bin");

    Tokeniser tokeniser2;

    std::cout << "Loading tokeniser from file: tests/data/tokeniser_save.bin" << std::endl;

    tokeniser2.load("tests/data/tokeniser_save.bin");

    encoded = tokeniser2.encode(text2);

    std::cout << "Encoded after save and load: ";
    std::cout << "[";
    for (int id : encoded)
    {
        std::cout << id << " ";
    }
    std::cout << "]" << std::endl;

    return 0;
}
