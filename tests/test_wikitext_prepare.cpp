// This test requires wikitext-103-raw-v1 dataset to be downloaded and placed in the tests/data directory. It contains the files wiki.train.raw, wiki.valid.raw, and wiki.test.raw. 
// You can download the dataset from HF, e.g. https://huggingface.co/datasets/mattdangerw/wikitext-103-raw/blob/main/wikitext-103-raw-v1.zip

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
    // test the clean_text function on a sample text
    std::cout << "Testing clean_text function..." << std::endl;

    std::cout << clean_text("the \" Nameless \", a penal") << std::endl;
    std::cout << clean_text("\" Hello \" and \" Bye \"") << std::endl;
    std::cout << clean_text("an odd \" quote\nnext \" line\" ") << std::endl;


    // read the contents of the file "tests/data/wikitext-103-raw-v1/wiki.train.raw" into a string
    std::ifstream file_train("tests/data/wikitext-103-raw-v1/wiki.train.raw");
    if (!file_train)
    {
        std::cerr << "Could not open file: tests/data/wikitext-103-raw-v1/wiki.train.raw" << std::endl;
        return 1;
    }

    std::ifstream file_val("tests/data/wikitext-103-raw-v1/wiki.valid.raw");
    if (!file_val)
    {
        std::cerr << "Could not open file: tests/data/wikitext-103-raw-v1/wiki.valid.raw" << std::endl;
        return 1;
    }

    std::ostringstream oss;
    oss << file_train.rdbuf();
    std::string content_train = oss.str();

    std::cout << "Loaded wiki.train.raw, size: " << content_train.size() << " bytes" << std::endl;

    std::ostringstream oss2;
    oss2 << file_val.rdbuf();
    std::string content_valid = oss2.str();

    std::cout << "Loaded wiki.valid.raw, size: " << content_valid.size() << " bytes" << std::endl;

    // we need to clean the content. It contains titles with ==, special characters like spaces around punctation

    std::string cleaned_train = clean_text(content_train);
    std::string cleaned_valid = clean_text(content_valid);


    // print the first 10 lines of the cleaned train text
    // std::istringstream iss(cleaned_train);
    // std::string line;
    // int line_count = 0;
    // while (std::getline(iss, line) && line_count < 10)
    // {
    //     std::cout << line << std::endl;
    //     line_count++;
    // }

    Tokeniser tokeniser;

    // train the tokeniser on the cleaned text, with a vocabulary size of 8192

    std::string tokeniser_train_text = cleaned_train.substr(0, std::min(static_cast<size_t>(50 * 1024 * 1024), cleaned_train.size())); // limit to 50mb
    
    // train the tokeniser on the cleaned text, with a vocabulary size of 8192
    std::cout << "Training tokeniser on " << tokeniser_train_text.size() << " bytes of text..." << std::endl;

    // if n save exsists, load it, otherwise train and save it
    std::ifstream tokeniser_file("tests/data/tokeniser_wikitext.bin");
    if (tokeniser_file.good())
    {
        std::cout << "Loading tokeniser from tests/data/tokeniser_wikitext.bin..." << std::endl;
        tokeniser.load("tests/data/tokeniser_wikitext.bin");
    }

    else
    {
        std::cout << "Training tokeniser..." << std::endl;
        tokeniser.train(tokeniser_train_text, 8192);

        std::cout << "Saving tokeniser to tests/data/tokeniser_wikitext.bin..." << std::endl;
        tokeniser.save("tests/data/tokeniser_wikitext.bin");
    }

    
    // check if the econded train file exists, if it does, skip the encoding step
    std::ifstream encoded_train("tests/data/wikitext_train.bin");

    if (!encoded_train.good())
    {
        std::cout << "Encoding the cleaned text and writing to tests/data/wikitext_train.bin..." << std::endl;

        // encode each line using the tokeniser, and write the encoded ids to a binary file "tests/data/wikitext_train.bin" as uint16_t
        std::stringstream stream(cleaned_train);
        std::string line;

        std::vector<int> encoded;

        while (std::getline(stream, line)) 
        {
            // check that line is non-empty
            if (line.empty())
            {
                continue;
            }

            // insert <|endoftext|> at article boundaries
            // article boundaries are indicated by a line that starts with "= " but not with "= ="
            if (line.size() >= 4 && line.substr(0, 2) == "= " && line.substr(0, 3) != "= =")
            {
                encoded.push_back(tokeniser.endoftext_id);
            }
            if (line[0] == '=') 
            {
                std::size_t first = line.find_first_not_of("= ");
                std::size_t last  = line.find_last_not_of("= ");
                line = (first == std::string::npos) ? "" : line.substr(first, last - first + 1);
            }


            // encode the line
            std::vector<int> encoded_line = tokeniser.encode(line+'\n');
            encoded.insert(encoded.end(), encoded_line.begin(), encoded_line.end());
        }

        // append the ids to an output file as uint16_t
        std::ofstream outfile("tests/data/wikitext_train.bin", std::ios::binary);
        std::vector<uint16_t> out(encoded.begin(), encoded.end());
        outfile.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(uint16_t));
    }

    else
    {
        std::cout << "Encoded file tests/data/wikitext_train.bin already exists, skipping encoding step." << std::endl;
    }


    // check if the econded val file exists, if it does, skip the encoding step
    std::ifstream encoded_val("tests/data/wikitext_valid.bin");
    
    if (!encoded_val.good())
    {
        std::cout << "Encoding the cleaned text and writing to tests/data/wikitext_valid.bin..." << std::endl;

        // encode each line using the tokeniser, and write the encoded ids to a binary file "tests/data/wikitext_val.bin" as uint16_t
        std::stringstream stream(cleaned_valid);
        std::string line;

        std::vector<int> encoded;

        while (std::getline(stream, line)) 
        {
            // check that line is non-empty
            if (line.empty())
            {
                continue;
            }

            // insert <|endoftext|> at article boundaries
            // article boundaries are indicated by a line that starts with "= " but not with "= ="
            if (line.size() >= 4 && line.substr(0, 2) == "= " && line.substr(0, 3) != "= =")
            {
                encoded.push_back(tokeniser.endoftext_id);
            }
            if (line[0] == '=') 
            {
                std::size_t first = line.find_first_not_of("= ");
                std::size_t last  = line.find_last_not_of("= ");
                line = (first == std::string::npos) ? "" : line.substr(first, last - first + 1);
            }


            // encode the line
            std::vector<int> encoded_line = tokeniser.encode(line+'\n');
            encoded.insert(encoded.end(), encoded_line.begin(), encoded_line.end());
        }

        // append the ids to an output file as uint16_t
        std::ofstream outfile("tests/data/wikitext_valid.bin", std::ios::binary);
        std::vector<uint16_t> out(encoded.begin(), encoded.end());
        outfile.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(uint16_t));
    }

    else
    {
        std::cout << "Encoded file tests/data/wikitext_valid.bin already exists, skipping encoding step." << std::endl;
    }
}
