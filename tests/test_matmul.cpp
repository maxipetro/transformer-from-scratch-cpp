#include <chrono>
#include <cstdio>
#include <vector>
#include <random>

#include "tensor.h"

Tensor matmul_serial(const Tensor& A, const Tensor& B)
{   
    const int Arows = A.rows();
    const int Acols = A.cols();
    const int Bcols = B.cols();

    assert(B.rows() == Acols);

    Tensor C({Arows, Bcols});

    const int Ccols = C.cols();

    const float* Ap = A.data.data();
    const float* Bp = B.data.data();
    float* Cp = C.data.data();

    for (int i = 0; i < Arows; ++i) 
    {
        for (int j = 0; j < Bcols; ++j) 
        {
            for (int k = 0; k < Acols; ++k) 
            {
                Cp[i * Ccols + j] += Ap[i * Acols + k] * Bp[k * Bcols + j];
            }
        }
    }

    return C;
}

Tensor transpose_serial(const Tensor& A)
{
    const int Arows = A.rows();
    const int Acols = A.cols();

    Tensor At({Acols, Arows});

    const float* Ap = A.data.data();
    float* Atp = At.data.data();

    for (int i = 0; i < Arows; ++i) 
    {
        for (int j = 0; j < Acols; ++j) 
        {
            Atp[j * Arows + i] = Ap[i * Acols + j];
        }
    }

    return At;
}


//compute the maximum relative error of tensor A and B and check shape
float max_rel_err(const Tensor& A, const Tensor& B) 
{
    assert(A.shape == B.shape);

    float max_err = 0.0f;
    for (int i = 0; i < A.size(); ++i)
    {
        float err = std::abs(A.data[i] - B.data[i]) / std::max(1.0f, std::abs(B.data[i]));
        if (err > max_err) 
        {
            max_err = err;
        }
    }
    return max_err;
}

bool test_matmul() 
{
    const int Arows = 700, Acols = 130, Bcols = 500;

    Tensor A({Arows, Acols});
    Tensor B({Acols, Bcols});
    Tensor C({Arows, Bcols});
    Tensor C_serial({Arows, Bcols});

    std::mt19937 gen(13);

    A.fill_normal(gen);
    B.fill_normal(gen);

    std::printf("Serial matmul:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C_serial = matmul_serial(A, B);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    std::printf("Parallel matmul:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C = matmul(A, B);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    //compute the maximum relative error of C and C_serial
    float max_rel_error = max_rel_err(C, C_serial);
    std::printf("Maximum relative error: %.2e\n", max_rel_error);

    return max_rel_error < 1e-5;
}

bool test_matmul_ta() 
{
    const int Arows = 130, Acols = 700, Bcols = 500;

    Tensor A({Arows, Acols});
    Tensor B({Arows, Bcols});
    Tensor C({Acols, Bcols});
    Tensor C_serial({Acols, Bcols});

    std::mt19937 gen(13);

    A.fill_normal(gen);
    B.fill_normal(gen);

    std::printf("Serial matmul_ta:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C_serial = matmul_serial(transpose_serial(A), B);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    std::printf("Parallel matmul_ta:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C = matmul_ta(A, B);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    //compute the maximum relative error of C and C_serial
    float max_rel_error = max_rel_err(C, C_serial);
    std::printf("Maximum relative error: %.2e\n", max_rel_error);

    return max_rel_error < 1e-5;
}


bool test_matmul_tb() 
{
    const int Arows = 700, Acols = 130, Brows = 500;

    Tensor A({Arows, Acols});
    Tensor B({Brows, Acols});
    Tensor C({Arows, Brows});
    Tensor C_serial({Arows, Brows});

    std::mt19937 gen(13);

    A.fill_normal(gen);
    B.fill_normal(gen);

    std::printf("Serial matmul_tb:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C_serial = matmul_serial(A, transpose_serial(B));
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    std::printf("Parallel matmul_tb:\n");
    for(int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        C = matmul_tb(A, B);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

    //compute the maximum relative error of C and C_serial
    float max_rel_error = max_rel_err(C, C_serial);
    std::printf("Maximum relative error: %.2e\n", max_rel_error);

    return max_rel_error < 1e-5;
}

int main() 
{
    bool passed_matmul = test_matmul();
    bool passed_matmul_ta = test_matmul_ta();
    bool passed_matmul_tb = test_matmul_tb();
    std::printf("Test matmul: %s\n", passed_matmul ? "PASSED" : "FAILED");
    std::printf("Test matmul_ta: %s\n", passed_matmul_ta ? "PASSED" : "FAILED");
    std::printf("Test matmul_tb: %s\n", passed_matmul_tb ? "PASSED" : "FAILED");
}

