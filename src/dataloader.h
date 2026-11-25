#pragma once

#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <random>
#include <cstddef>
#include <stdexcept>
#include <stdexcept>

struct DataLoader
{
    DataLoader(int seed) : m_gen(seed) {}

    int m_seed;
    std::mt19937 m_gen;

    std::vector<uint16_t> data_bin;


    void next_batch(int B, int T, std::vector<int>& ids, std::vector<int>& targets)
    {
        assert((int)data_bin.size() > T + 1);

        std::uniform_int_distribution<> dist(0, static_cast<int>(data_bin.size()) - T - 1);

        ids.resize(B * T);
        targets.resize(B * T);

        for (int i = 0; i < B; i++)
        {
            // pick a random start position s
            int start = dist(m_gen);

            for (int j = 0; j < T; j++)
            {
                // tokens[s, ... , s+T-1]
                ids[i * T + j] = data_bin[start + j];

                // tokens[s+1, ... , s+T]
                targets[i * T + j] = data_bin[start + 1 + j];
            }
        }
    }

    void load(std::string filename)
    {
        std::ifstream file(filename, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("Could not open file for reading: " + filename);
        }

        file.seekg(0, std::ios::end);
        std::size_t file_size = file.tellg();
        file.seekg(0, std::ios::beg);
        data_bin.resize(file_size / sizeof(uint16_t));
        file.read(reinterpret_cast<char*>(data_bin.data()), data_bin.size() * sizeof(uint16_t));
        if (!file) throw std::runtime_error("Error reading " + filename);
        file.close();

        assert(!data_bin.empty());
    }
};


inline std::string clean_text(const std::string& text)
{   

    // this does basic cleaning of the text, removing spaces around punctuation, and replacing @-@ with -, @,@ with ,, and @.@ with .
    std::string cleaned;

    // replace @-@ with -, @,@ with ,, @.@ with ., and remove spaces around ;, :, ), and ( (.

    bool in_quote = false;

    for (long i = 0; i < text.size(); ++i)
    {

        if(!in_quote && text[i] == '"')
        {
            in_quote = true;
            cleaned += '"';
            if(i + 1 < text.size() && text[i + 1] == ' ')
            {
                i += 1;
            }
            
            continue;
        }

        else if(in_quote && text[i] == '"')
        {
            in_quote = false;

            if(!cleaned.empty() && cleaned.back() == ' ')
            {
                cleaned.pop_back();
            }

            cleaned += '"';
            continue;
        }
        
        // reset in_quote = false whenever we copy a '\n'
        if(text[i] == '\n')
        {
            in_quote = false;
        }

        if (text[i] == '@' && i + 2 < text.size() && text[i + 1] == '-' && text[i + 2] == '@')
        {   
            if(!cleaned.empty())
            {
                if(cleaned.back() == ' ')
                {
                    cleaned.pop_back();
                }
            }
        
            cleaned += '-';

            if(i + 3 < text.size() &&text[i + 3] == ' ')
            {
                i += 3;
            }
            else
                i += 2;
        }

        else if (text[i] == '@' && i + 2 < text.size() && text[i + 1] == ',' && text[i + 2] == '@')
        {
            if(!cleaned.empty())
            {
                if(cleaned.back() == ' ')
                {
                    cleaned.pop_back();
                }
            }
            cleaned += ',';

            if(i + 3 < text.size() && text[i + 3] == ' ')
            {
                i += 3;
            }
            else
                i += 2;
        }
        else if (text[i] == '@' && i + 2 < text.size() && text[i + 1] == '.' && text[i + 2] == '@')
        {
            if(!cleaned.empty())
            {
                if(cleaned.back() == ' ')
                {
                    cleaned.pop_back();
                }
            }
            cleaned += '.';

            if(i + 3 < text.size() && text[i + 3] == ' ')
            {
                i += 3;
            }
            else
                i += 2;
        }

        else if (text[i] == ' ')
        {
            if(i + 1 < text.size() && (text[i + 1] == ';' || text[i + 1] == ':' || text[i + 1] == ')' || text[i + 1] == '.' || text[i + 1] == ',' || text[i + 1] == '!' || text[i + 1] == '?' || text[i+1] == '\n' ))
            {
                continue; // skip the space
            }

            else if(i + 2 < text.size() && text[i + 1] == '\'' && text[i + 2] == 's')
            {
                continue; // skip the space
            }

            else if(i + 2 < text.size() && text[i + 1] == '\'' && text[i + 2] == 't')
            {
                continue; // skip the space
            }

            else if(i + 3 < text.size() && text[i + 1] == 'n' && text[i + 2] == '\'' && text[i + 3] == 't')
            {
                continue; // skip the space
            }

            else if(i + 1 < text.size() && text[i + 1] == ' ')
            {
                continue; // skip the space
            }

            else if (!cleaned.empty() && (cleaned.back() == '(' || cleaned.back() == '\n'))
            {
                continue; // skip the space
            }

            else
            {
                cleaned += ' ';
            }
        }


        else
        {
            cleaned += text[i];
        }
    }
    
    return cleaned;
}
