#pragma once

#include "tensor.h"
#include "param.h"
#include "parallel.h"
#include "activation.h"

struct Layer
{
    virtual Tensor forward(const Tensor& x) = 0;
    virtual Tensor backward(const Tensor& dy) = 0;
    virtual std::vector<Param*> params() { return {};}
    
    virtual void zero_grad() 
    {
        for(Param* p : params())
        {
            p->zero_grad();
        }
    }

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
        assert(x.cols() == w.w.rows());
        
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

struct LayerNorm : public Layer
{   
    LayerNorm(int features) : gamma({features}), beta({features})
    {
        //initialize gamma to 1
        float* gammap = gamma.w.data.data();

        parallel_for(gamma.w.size(), [=](int i)
        {
            gammap[i] = 1.0f;
        });
    }
    
    Tensor forward(const Tensor& x) override
    {   
        assert(x.cols() == gamma.w.size());

        Tensor y = Tensor(x.shape);

        m_xhat.resize(x.shape);
        m_r.resize({x.rows()});

        float epsilon = 1e-5f;

        const float* xp = x.data.data();
        float* xhatp = m_xhat.data.data();
        float* rp = m_r.data.data();
        float* yp = y.data.data();

        const int rows = x.rows();
        const int cols = x.cols();

        const float* gammap = gamma.w.data.data();
        const float* betap = beta.w.data.data();

        // compute mean and variance for each row
        // then normalize and scale/shift with learned parameters gamma and beta
        // y = gamma * xhat + beta where
        // xhat = (x - mu) * r, r = 1 / sqrt(var + epsilon)
        parallel_for(rows, [=](int row)
        {
            const float* xr = xp + row * cols;     // pointer to this row
            float* xhatpr = xhatp + row * cols;     // pointer to this row

            float mu = 0.0f;

            for (int col = 0; col < cols; ++col)
                mu += xr[col];
            
            mu /= cols;

            float var = 0.0f;

            for (int col = 0; col < cols; ++col)
                var += (xr[col] - mu) * (xr[col] - mu);

            var /= cols;

            float r = 1.0f / std::sqrt(var + epsilon);

            rp[row] = r;

            for (int col = 0; col < cols; ++col)
            {
                xhatpr[col] = (xr[col] - mu) * r;
                yp[row*cols + col] = gammap[col]*xhatpr[col] + betap[col];

            }
        });

        return y;
    }

    Tensor backward(const Tensor& dy) override
    {
        Tensor dx = Tensor(dy.shape);

        const float* dyp = dy.data.data();
        const float* xhatp = m_xhat.data.data();
        const float* rp = m_r.data.data();
        float* dxp = dx.data.data();

        const float* gammap = gamma.w.data.data();
        float* dgammap = gamma.g.data.data();
        float* dbetap = beta.g.data.data();
        
        const int rows = dy.rows();
        const int cols = dy.cols();

        // compute gradient dx given by:
        // dx = r * (dxhat  - mean(dxhat) - xhat * mean(dxhat * xhat)) where 
        // dxhat = dy * gamma
        parallel_for(rows, [=](int row)
        {
            const float* dyr = dyp + row * cols;     // pointer to this row
            const float* xhatpr = xhatp + row * cols;     // pointer to this row

            float sum_dxhat = 0.0f;
            float sum_dxhat_xhat = 0.0f;

            // Get the precomputed r value for this row
            float r = rp[row];

            for (int col = 0; col < cols; ++col)
            {
                sum_dxhat += dyr[col] * gammap[col];
                sum_dxhat_xhat += dyr[col] * gammap[col] * xhatpr[col];
            }

            for (int col = 0; col < cols; ++col)
                dxp[row * cols + col] = r * (dyr[col] * gammap[col] - sum_dxhat / cols - xhatpr[col] * sum_dxhat_xhat / cols);

        });

        // compute gradients for gamma and beta
        parallel_for(cols, [=](int col)
        {
            float sum_dgamma = 0.0f;
            float sum_dbeta = 0.0f;

            for(int row = 0; row < rows; ++row)
            {
                sum_dgamma += dyp[row * cols + col] * xhatp[row * cols + col];
                sum_dbeta += dyp[row * cols + col];
            }

            dgammap[col] += sum_dgamma;
            dbetap[col] += sum_dbeta;
        });

        return dx;
    }
    
    Param gamma;
    Param beta;

    std::vector<Param*> params() override 
    {
        return {&gamma, &beta};
    }


    private:
        Tensor m_r; // store for backward pass
        Tensor m_xhat; // store for backward pass
};
