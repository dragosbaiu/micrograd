# Micrograd from Scratch

A minimal scalar-valued autograd engine and neural network library, built from scratch following Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) series.

## What's included

- `Value` — scalar value with automatic backpropagation via reverse-mode autodiff
- `Neuron`, `Layer`, `MLP` — simple neural network building blocks on top of `Value`
- Computation graph visualization using `graphviz`
- A toy training loop on a small dataset

## Usage

Open `micrograd_from_scratch.ipynb` in Jupyter and run the cells in order.

## Dependencies

- `numpy`
- `matplotlib`
- `graphviz`
- `torch` (used for gradient verification only)
