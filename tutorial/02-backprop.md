# Chapter 2: Layers, backpropagation and gradient checking

So far we can store numbers and multiply matrices. In this chapter we build the first real layer of a neural network, the Linear layer, and the single most important tool of the whole tutorial: the **gradient checker**. Every layer we write from now on will be verified with it before we use it.

## 2.1 What a backward pass has to do

Training a network means changing its weights so that a scalar loss $L$ gets smaller. We have not define yet what this loss is, but we can think of it for now as measuring somehow the difference between the predicted output and the true output that is given by the training data. This loss $L$ will be a single number and it depends on all parameters of our model, in particulkar its weights. In order to minimise $L$, we need the gradient of $L$ with respect to every weight. For this we will use the *chain rule* which lets us split this job into small local pieces, one per layer.

To understand this, think of $L$ as a function of the output $Y_L$ of the last layer and we think of $Y$ as a function of the output $Y_{L-1}$ of the previous layer and of the weights $W_{L-1}$ of that layer, and so on. Let $W_n$ be the weights of the layer $n$. Then $L$ is a function of $Y_n$, which is a function of $W_n$ and $X = Y_{n-1}$, i.e. $L(Y_n(W_n, X))$. Let us drop the subscripts for readability. 

Typically $X$ and $Y$ are matrices representing a batch of data. Thus, we will absue notation and be writing $\frac{\partial L}{\partial Y}$ as a matrix of the same shape as $Y$ with 

$$(\frac{\partial L}{\partial Y})_{ij}:= \frac{\partial L}{\partial Y_{ij}}$$

and similar for $\frac{\partial L}{\partial W}$ and $\frac{\partial L}{\partial X}$. 

What backrogation does is to compute for the layer two things from $dY$:

1. $dX = \partial L / \partial X$, which it **returns** to the previous layer. For that layer it is its own $dY$.
2. $dW = \partial L / \partial W$, which it **adds** to the gradient of its own parameters.

This is done via the chain rule and teh exact formula depends on the specific form of the layer. The pattern is roughly this: since $L$ is a function of $Y$, which is a function of $X$ and $W$. We can compute $dX$ and $dW$ from computing $dY$ and computing the derivatives $\frac{\partial Y}{\partial X}$ and $\frac{\partial Y}{\partial W}$, which are specific to the layer.

A layer never needs to know what the loss is or which layers come after it. It only needs $dY$. This is what makes a modular design possible. We can stack layers like building blocks and the gradients flow back through them in reverse order.

A sanity rule that we will use over and over is that **a gradient always has exactly the shape of the thing it is the gradient of.** If a derived formula produces a different shape, it is wrong.
