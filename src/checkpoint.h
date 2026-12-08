#pragma once

#include <fstream>
#include <sstream>
#include <string>
#include <random>
#include <stdexcept>
#include <filesystem>

#include "GPT2.h"
#include "adamw.h"
#include "dataloader.h"


// magic number
constexpr int CHECKPOINT_MAGIC = 0x1337;

inline void write_int(std::ofstream& out, int value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

inline void write_tensor(std::ofstream& out, const Tensor& tensor)
{
   out.write(reinterpret_cast<const char*>(tensor.data.data()), tensor.data.size() * sizeof(float));
}

inline void write_string(std::ofstream& out, const std::string& s)
{
    write_int(out, (int)s.size());
    out.write(s.data(), s.size());
}

inline void read_int(std::ifstream& in, int& value)
{
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
}

inline void read_tensor(std::ifstream& in, Tensor& tensor)
{
    in.read(reinterpret_cast<char*>(tensor.data.data()), tensor.data.size() * sizeof(float));
}

inline void read_string(std::ifstream& in, std::string& s)
{
    int size;
    read_int(in, size);

    // reject a negative or absurdly large size (1 MB) before resize
    if (size < 0 || size > 1024 * 1024)
    {
        throw std::runtime_error("Invalid string size in checkpoint file");
    }

    s.resize(size);
    in.read(s.data(), size);
}

inline void save_checkpoint(const std::string& path, GPT2& model, const AdamW& opt, int step, DataLoader& loader)
{
    // Implementation for saving checkpoint

    std::ofstream out(path + ".tmp", std::ios::binary);

    // a random number first to indicate that this is a checkpoint file (magic number)
    int magic_number = CHECKPOINT_MAGIC;
    write_int(out, magic_number);
    // write the format version
    int version = 2;
    write_int(out, version);

    // write model configuraton: V, T_max, C, H, N
    int V = model.embedding.E.w.rows();
    int T_max = model.embedding.P.w.rows();
    int C = model.embedding.E.w.cols();
    int H = model.blocks[0]->attention.m_H;
    int N = model.blocks.size();

    write_int(out, V);
    write_int(out, T_max);
    write_int(out, C);
    write_int(out, H);
    write_int(out, N);

    // write the step number
    write_int(out, step);

    // write adamw step counter
    write_int(out, opt.t);


    // write the model parameters
    for (const auto& param : model.params())
    {
        // write w then m then v as raw floats
        write_tensor(out, param->w);
        write_tensor(out, param->m);
        write_tensor(out, param->v);
    }

    // write the data loader state
    std::stringstream ss;
    ss << loader.m_gen;     // writes the full internal state as text
    write_string(out, ss.str());

    out.close();

    if(!out)
    {
        throw std::runtime_error("Error writing checkpoint file: " + path);
    }

    std::filesystem::rename(path + ".tmp", path);
}

inline int load_checkpoint(const std::string& path, GPT2& model, AdamW& opt, DataLoader& loader) // returns the step number
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("Could not open checkpoint file for reading: " + path);
    }

    // read the magic number
    int magic_number;
    read_int(in, magic_number);

    if (magic_number != CHECKPOINT_MAGIC)
    {
        throw std::runtime_error("Invalid checkpoint file: " + path);
    }

    // read the format version
    int version;
    read_int(in, version);

    if (version != 2)
    {
        throw std::runtime_error("Unsupported checkpoint version: " + std::to_string(version));
    }

    // read model configuration: V, T_max, C, H, N
    int V, T_max, C, H, N;
    read_int(in, V);
    read_int(in, T_max);
    read_int(in, C);
    read_int(in, H);
    read_int(in, N);

    // read the step number
    int step;
    read_int(in, step);

    // read AdamW step counter
    int adamw_step;
    read_int(in, adamw_step);

    // check that the model configuration matches
    if (V != model.embedding.E.w.rows() || T_max != model.embedding.P.w.rows() || C != model.embedding.E.w.cols() || H != model.blocks[0]->attention.m_H || N != (int)model.blocks.size())
    {
        throw std::runtime_error("Checkpoint model configuration does not match the current model.");
    }

    // read the model parameters
    for (const auto& param : model.params())
    {
        read_tensor(in, param->w);
        read_tensor(in, param->m);
        read_tensor(in, param->v);
    }

    // read the data loader state
    std::string loader_state;
    read_string(in, loader_state);
    std::stringstream ss(loader_state);
    ss >> loader.m_gen;     // restores it exactly

    if(!in)
    {
        throw std::runtime_error("Error reading checkpoint file: " + path);
    }

    if (!ss)
    {
        throw std::runtime_error("Could not restore data loader state");
    }

    // set the optimiser step counter
    opt.t = adamw_step;

    in.close();

    return step;
}
