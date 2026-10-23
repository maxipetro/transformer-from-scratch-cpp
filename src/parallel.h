#pragma once

#include <algorithm>
#include <execution>
#include <ranges>

// parallel_for: a simple wrapper around std::for_each with a parallel execution policy for debugging and performance testing. 
// It takes a size n and a callable f, and applies f to each index from 0 to n-1 in parallel.
// Compile with -DSERIAL for sequential execution, or without it for parallel execution.

#ifdef SERIAL
inline constexpr auto policy = std::execution::seq;
#else
inline constexpr auto policy = std::execution::par_unseq;
#endif

template <class F>
void parallel_for(int n, F f) 
{
    auto idx = std::views::iota(0, n);
    std::for_each(policy, idx.begin(), idx.end(), f);
}

template <class F>
float parallel_sum(int n, F f) 
{
    auto idx = std::views::iota(0, n);
    return std::transform_reduce(policy, idx.begin(), idx.end(), 0.0f, std::plus<>(), f);
}
