# KV Cache Handling and Compression in JAX/Flax

## Overview

This repository contains the implementation of the end-of-term homework for **Neural Networks for Data Science**.

The project investigates two important transformer inference optimizations:

1. **KV Caching** for efficient autoregressive generation.
2. **KV Cache Compression** using the **KnormPress** method.

Both techniques are implemented from scratch in **JAX/Flax** and evaluated on the IMDb sentiment classification dataset.

---

## 🖇️ Implemented Exercises

### Exercise 1 – Multi-Head Attention with KV Caching

A custom multi-head attention layer is implemented with support for Key-Value (KV) caching.

Main features:

- Multi-head self-attention in JAX/Flax
- Key and value cache management
- Reuse of previously computed KV tensors
- Reduced inference complexity for sequential generation
- Comparison with standard attention behavior

### Exercise 2 – KV Cache Compression using KnormPress

A compressed KV cache mechanism is implemented following the ideas of the KVPress/KnormPress approach.

Main features:

- L2-norm-based importance scoring of keys
- Top-k token retention strategy
- Configurable compression ratio
- Reduced memory footprint during inference
- Evaluation of compression effects on model performance

---

## <img width="25" height="25" alt="image" src="https://github.com/user-attachments/assets/0fdf2b52-0776-4e4c-88d4-c27d82699aa0" /> Dataset

The experiments use the IMDb Reviews dataset from TensorFlow Datasets.

- Task: Binary sentiment classification
- Training samples: 25,000
- Test samples: 25,000
- Preprocessing: Character-level tokenization
- Maximum sequence length: 512 tokens

For faster experimentation, subsets of the dataset are used during training and evaluation.

---

## ⚙️ Technologies Used

- Python
- JAX
- Flax
- Optax
- TensorFlow Datasets
- NumPy
- Matplotlib

---

## <img width="25" height="25" alt="image" src="https://github.com/user-attachments/assets/424c0fc4-8606-4ef3-bc49-72717e69f9c3" /> Repository Structure

- `KV_CacheHandling.ipynb` – Complete notebook implementation
- `README.md` – Project description

---

## 🎯 Key Concepts

- Transformer Architecture
- Multi-Head Attention
- KV Caching
- Autoregressive Inference
- Memory-Efficient Transformers
- KV Cache Compression
- KnormPress
- JAX/Flax Deep Learning

---

## 👩🏻‍💻 Author

Srishti Kansra  
MSc Data Science for Economics  
Università degli Studi di Milano
