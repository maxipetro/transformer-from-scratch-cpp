#pragma once

#include "tensor.h"
#include "param.h"
#include "activation.h"

struct Layer
{
    virtual Tensor forward(const Tensor& x) = 0;
    virtual Tensor backward(const Tensor& dy) = 0;
    virtual std::vector<Param*> params() { return {};}
    virtual ~Layer() = default;
};


struct LinearLayer : public Layer
{
    LinearLayer(int in, int out, std::mt19937& gen) : w({in, out}), b({out}) 
    {
        //initialize weights with normal distribution
        w.w.fill_normal(gen, 0.0f, 0.02f);
    }

    Tensor forward(const Tensor& x) override 
    {
        // y = x * w + b

        Tensor xw = matmul(x, w.w);

        float* xwp = xw.data.data();
        const float* bp = b.w.data.data();

        const int N = b.w.size();

        //add the bias term to each row via broadcasting 
        parallel_for(xw.size(), [=](int i) 
        { 
            xwp[i] = xwp[i] + bp[i % N];
        });

        m_x = x; // store input for backward pass

        return xw;
    }

    Tensor backward(const Tensor& dy) override 
    {
        // compute gradients
        Tensor xdy = matmul_ta(m_x, dy); // gradient of y = x * w + b w.r.t. w is x^T * dy where dy is the gradient of the loss w.r.t. y

        add_inplace(w.g, xdy); // accumulate gradient for w

        // gradient of y = x * w + b w.r.t. b is sum of dy over rows
        const float* dyp = dy.data.data();
        float* dbp = b.g.data.data();

        const int dy_rows = dy.rows();
        const int dy_cols = dy.cols();

        parallel_for(b.w.size(), [=](int i)
        {   
            float sum = 0.0f;

            for(int j = 0; j < dy_rows; ++j)
            {
                sum += dyp[j * dy_cols + i];
            }

            dbp[i] += sum;
        });

        Tensor g_x = matmul_tb(dy, w.w); // gradient of y = x * w + b w.r.t. x is dy * w^T
        
        return g_x;
    }

    std::vector<Param*> params() override 
    {
        return {&w, &b};
    }

    Param w;
    Param b;

    private:
        Tensor m_x; // store input for backward pass
};


struct GELULayer : public Layer
{
    Tensor forward(const Tensor& x) override
    {
        Tensor y  = Tensor(x.shape);

        float* yp = y.data.data();
        const float* xp = x.data.data();

        parallel_for(x.size(), [=](int i)
        {
            yp[i] = GELU(xp[i]);
        });

        m_x = x;

        return y;
    }

    Tensor backward(const Tensor& dy) override
    {
        Tensor dx = Tensor(dy.shape);

        float* dxp = dx.data.data();
        const float* dyp = dy.data.data();
        const float* xp = m_x.data.data();

        parallel_for(dy.size(), [=](int i)
        {
            dxp[i] = dyp[i] * dGELU(xp[i]);
        });

        return dx;
    }

    private:
        Tensor m_x; // store input for backward pass
};


