# 3_transformer

A small transformer built on hand-written CUDA kernels, with Python bindings.
Work in progress: the files below are empty placeholders.

```
3_transformer/
├── csrc/
│   ├── training/        kernels with forward and backward passes
│   │   ├── binding.cpp
│   │   └── kernels/
│   └── inference/       forward-only kernels
│       ├── binding.cpp
│       └── kernels/
├── wrapper/             Python wrappers around the bindings
│   ├── training/
│   └── inference/
├── train.py
├── inference.py
└── setup.py
```

Training data is `wizard_of_oz.txt`, placed in this folder (not yet added).
