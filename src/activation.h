#pragma once

#include <cmath>


// standard normal cumulative distribution function
inline float sn_cdf(float x)
{
    return 0.5f * (1.0f + std::erf(x * 0.70710678f)); // 0.70710678 = 1/sqrt(2)
}

// standard normal probability density function
inline float sn_pdf(float x)
{
    return std::exp(-0.5f * x * x) * 0.39894228f; // 0.39894228 = 1/sqrt(2*pi)
}

// GELU activation function
inline float GELU(float x)
{
    return x * sn_cdf(x);
}

// GELU activation function derivative
inline float dGELU(float x)
{
    return sn_cdf(x) + x * sn_pdf(x);
}
