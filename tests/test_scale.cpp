#include <chrono>
#include <cstdio>
#include <vector>
#include "parallel.h"

int main() 
{
    const int n = 50'000'000;
    std::vector<float> x(n, 1.5f), y(n);    // heap buffers

    const float* xp = x.data();             // raw pointers into the heap
    float* yp = y.data();
    const float a = 3.0f;                   // plain value, captured by copy

    for (int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        parallel_for(n, [=](int i) { yp[i] = a * xp[i]; });
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }
    std::printf("y[0] = %f, y[n-1] = %f\n", y[0], y[n - 1]);

    std::vector<float> z(n);

    float* zp = z.data();
    for (int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        parallel_for(n, [=](int i) { zp[i] = xp[i] + yp[i]; });
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }
    std::printf("z[0] = %f, z[n-1] = %f\n", z[0], z[n - 1]);

    for (int run = 0; run < 3; ++run) 
    {
        auto t0 = std::chrono::steady_clock::now();
        parallel_for(n, [=](int i) {
        float v = xp[i];
        for (int k = 0; k < 100; ++k) v = v * 0.999f + 0.001f;
        zp[i] = v; });
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("run %d: %.2f ms\n", run, ms);
    }

}
