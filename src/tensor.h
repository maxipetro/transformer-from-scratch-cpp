#pragma once

#include <vector>
#include <random>
#include <cassert>

#include "parallel.h"

// A tensor class optimised for GPU and CPU parallelization using C++20 features.

struct Tensor 
{
    Tensor(const std::vector<int>& s) : shape(s) 
    {
        int total_size = 1;
        for (int dim : s) total_size *= dim;

        //the resizing will fill it with 0.
        data.resize(total_size);
    }

    Tensor() = default;

    int size() const { return data.size(); }
    int cols() const { return shape.back(); }
    int rows() const { return size()/cols(); }

    void fill_normal(std::mt19937& gen, float mean = 0.0f, float stddev = 1.0f)
    {
        std::normal_distribution<float> dist(mean, stddev);
        for (float& val : data) val = dist(gen);
    }

    void resize(const std::vector<int>& s)
    {
        shape = s;
        int total_size = 1;
        for (int dim : s) total_size *= dim;
        data.resize(total_size);
    }

    std::vector<int> shape;

    // We use a flat buffer with row-major indexing.
    // for shape {A, B, C} we have (a,b,c) given by index = a*B*C + b*C + c
    // given index x we have a = x / (B*C), b = (x / C) % B, c = x % C
    std::vector<float> data;
};

inline Tensor matmul(const Tensor& A, const Tensor& B)
{   
    const int Acols = A.cols();
    const int Bcols = B.cols();

    assert(B.rows() == Acols);

    std::vector<int> out_shape = A.shape;   
    out_shape.back() = B.cols();
    
    Tensor C(out_shape);


    const int Ccols = C.cols();

    const float* Ap = A.data.data();
    const float* Bp = B.data.data();
    float* Cp = C.data.data();

    parallel_for(C.size(), [=] (int x) 
    {
        int i = x / Ccols;
        int j = x % Ccols;
        float sum = 0.0f;
        
        for (int k = 0; k < Acols; ++k)
        {
            sum += Ap[i * Acols + k] * Bp[k * Bcols + j];
        }

        Cp[x] = sum;
    });

    return C;
}

inline void add_inplace(Tensor& dst, const Tensor& src)
{
    assert(dst.size() == src.size());

    const float* srcp = src.data.data();
    float* dstp = dst.data.data();

    parallel_for(dst.size(), [=](int i)
    {
        dstp[i] += srcp[i];
    });
}

// transpose a matrix, only works for 2D tensors
inline Tensor transpose(const Tensor& A)
{
    const int Arows = A.rows();
    const int Acols = A.cols();

    Tensor At({Acols, Arows});

    const float* Ap = A.data.data();
    float* Atp = At.data.data();

    parallel_for(A.size(), [=] (int x) 
    {

        int i = x / Acols;
        int j = x % Acols;

        Atp[j * Arows + i] = Ap[i * Acols + j];
    
    });

    return At;
}

// for matmul_ta we provide twi kernels: one for GPU and one for CPU efficiency.
// the GPU kernel is element-wise, while the CPU kernel is row-oriented.
// compile with -DUSE_GPU to use the GPU kernel, otherwise the CPU kernel will be used.
#ifdef USE_GPU
    // element-wise versions: one index per output element
    inline Tensor matmul_ta(const Tensor& A, const Tensor& B)
    {   
        const int Arows = A.rows();
        const int Acols = A.cols();
        const int Bcols = B.cols();

        assert(B.rows() == Arows);

        Tensor C({Acols, Bcols});

        const int Ccols = C.cols();

        const float* Ap = A.data.data();
        const float* Bp = B.data.data();
        float* Cp = C.data.data();

        parallel_for(C.size(), [=] (int x) 
        {
            int i = x / Ccols;
            int j = x % Ccols;
            float sum = 0.0f;
            
            for (int k = 0; k < Arows; ++k)
            {
                sum += Ap[k * Acols + i] * Bp[k * Bcols + j];
            }

            Cp[x] = sum;
        });

        return C;
    }
#else
    // row-oriented versions: one index per output row
    inline Tensor matmul_ta(const Tensor& A, const Tensor& B)
    {   
        const int Arows = A.rows();
        const int Acols = A.cols();
        const int Bcols = B.cols();

        assert(B.rows() == Arows);

        Tensor C({Acols, Bcols});

        const int Ccols = C.cols();

        const float* Ap = A.data.data();
        const float* Bp = B.data.data();
        float* Cp = C.data.data();

        parallel_for(Acols, [=] (int i) // one index per row
        {
            float* Cr = Cp + i * Ccols; // pointer to row i of C
            
            for (int k = 0; k < Arows; ++k)
            {
                float a = Ap[ k * Acols + i]; // A[k, i]
                const float* Br = Bp + k * Bcols; // pointer to row k of B
                for(int j = 0; j < Bcols; ++j)
                
                {
                    Cr[j] += a * Br[j]; // C[i, j] += A[k, i] * B[k, j]
                }
            }
        });

        return C;
    }
#endif

// for matmul_tb we provide two kernels: one for GPU and one for CPU efficiency.
// the GPU kernel transposes B and then applies matmul, while the CPU kernel is row-oriented.
// compile with -DUSE_GPU to use the GPU kernel, otherwise the CPU kernel will be used.
#ifdef USE_GPU
    inline Tensor matmul_tb(const Tensor& A, const Tensor& B) { return matmul(A, transpose(B)); }
#else
    inline Tensor matmul_tb(const Tensor& A, const Tensor& B)
    {  
        const int Acols = A.cols();
        const int Bcols = B.cols();

        assert(B.cols() == Acols);

        std::vector<int> out_shape = A.shape;   
        out_shape.back() = B.rows();

        Tensor C(out_shape);

        const int Ccols = C.cols();

        const float* Ap = A.data.data();
        const float* Bp = B.data.data();
        float* Cp = C.data.data();

        parallel_for(C.size(), [=] (int x) 
        {
            int i = x / Ccols;
            int j = x % Ccols;
            float sum = 0.0f;
            
            for (int k = 0; k < Acols; ++k)
            {
                sum += Ap[i * Acols + k] * Bp[j * Bcols + k];
            }

            Cp[x] = sum;
        });

        return C;
    }
#endif
