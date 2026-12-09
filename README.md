# brain.h

A lightweight, dependency-free machine learning library in C for building, training, and saving feedforward neural networks.

## Features

- **Opaque C API**: one public header (`brain.h`), every symbol prefixed `brain_`, internals free to change
- **Activations as an enum**: linear, sigmoid, ReLU, leaky ReLU, tanh, and softmax on the output layer (all serializable)
- **Mini-batch training** with optional multi-threading: each thread owns a workspace, gradients are summed at the end of the batch
- **Optimizers and losses**: SGD, momentum and Adam, with mean squared error or cross-entropy, weight decay, learning-rate decay and gradient clipping
- **Training control**: seeded shuffling, a validation split with early stopping and best-weights restore, and a per-epoch callback
- **Reentrant inference**: `brain_infer_t` for one scratch space per thread, and `brain_predict_batch` for many samples at once
- **Model persistence**: `brain_save` and `brain_load` store the architecture and the weights as float32, float16 or int8, with a CRC-32 check (see `docs/FORMAT.md`), no schema needed to load
- **Error messages**: `brain_last_error` says why the last call on this thread failed
- **Header-only**: copy `brain.h` into your project, or install it with `make install`

---

## Using the library

`brain.h` is header-only. Define `BRAIN_IMPLEMENTATION` in exactly one `.c` file before the include. That file holds the implementation. Every other file includes the header without the define.

```bash
cc -std=c11 -Wall -Wextra -Wpedantic main.c -I/path/to/brain -pthread -lm -o app
```

After `make install`, the header is in `$(PREFIX)/include`, so use `-I$(PREFIX)/include` instead, or `pkg-config --cflags --libs brain` when `$(PREFIX)/lib/pkgconfig` is on `PKG_CONFIG_PATH`.

---

## Building

```bash
make help            # lists the targets (plain make runs make all)
make test            # builds and runs every suite in tests/ (build/tests/)
make check           # same as make test
make all             # builds the suites, the benchmark and the examples, runs nothing
make sanitize        # same suites under AddressSanitizer and UBSan (build/sanitize/)
make tsan            # same suites under ThreadSanitizer (build/tsan/)
make valgrind        # same suites under valgrind (fails if valgrind is not in PATH)
make bench           # builds and runs build/bench/bench (-march=native)
make examples        # builds examples/xor, examples/sine and examples/mnist
make install         # copies brain.h and brain.pc under PREFIX
make uninstall       # removes the two installed files
make clean           # removes build/ and the example products, including *.dSYM
```

Every build uses `-std=c11 -Wall -Wextra -Wpedantic -Wshadow -Werror`. A warning fails the build.

Override the variables on the command line, for example `CC=clang make test` or `make CFLAGS="-O0 -g" test`. The variables are `CC`, `CFLAGS`, `CPPFLAGS`, `LDLIBS`, `PREFIX`, `DESTDIR` and `BUILD`. Overriding `CFLAGS` replaces the default `-O3 -g`.

The sanitizer and valgrind suites build into their own directories, so they never replace the normal test binaries. `PREFIX` defaults to `/usr/local`. `DESTDIR` stages the install for a package and does not change the `prefix` written into `brain.pc`.

`make install` copies `brain.h` to `$(PREFIX)/include/` and writes `$(PREFIX)/lib/pkgconfig/brain.pc`. The directories are created when they do not exist.

### Nix

```bash
nix build            # runs make test in checkPhase, installs to ./result
nix flake check      # the package tests, plus the sanitizer and TSan suites
nix develop          # make, clang-tools, and valgrind (Linux) or lldb (macOS)
```

Nix only sees files that git tracks. Run `git add` on a new file before `nix build` or `nix flake check`, or Nix will not copy it.

---

## Quick start (XOR)

```c
#define BRAIN_IMPLEMENTATION
#include <stdio.h>
#include "brain.h"

int main(void) {
    const float inputs[]  = {0, 0, 0, 1, 1, 0, 1, 1};
    const float targets[] = {0, 1, 1, 0};

    brain_layer_spec_t specs[] = {
        { .size = 2, .activation = BRAIN_ACT_LINEAR },
        { .size = 8, .activation = BRAIN_ACT_TANH },
        { .size = 1, .activation = BRAIN_ACT_SIGMOID },
    };
    brain_t *brain = brain_create(specs, 3);
    if (!brain)
        return 1;

    brain_dataset_t data = {
        .inputs = inputs, .targets = targets,
        .nb_samples = 4, .input_dim = 2, .output_dim = 1,
    };
    brain_train_cfg_t cfg = {
        .epochs = 4000,
        .batch_size = 4,
        .learning_rate = 0.5f,
        .max_threads = 1,
        .log_path = NULL,
    };
    float loss;
    if (brain_train(brain, &data, &cfg, &loss) != 0)
        return 1;

    for (size_t i = 0; i < data.nb_samples; i++) {
        float out;
        brain_predict(brain, inputs + i * 2, &out);
        printf("%.0f XOR %.0f = %.4f (expected %.0f)\n",
            inputs[i * 2], inputs[i * 2 + 1], out, targets[i]);
    }

    brain_save(brain, "xor.brain");
    brain_free(brain);
    return 0;
}
```

---

## Examples

Each example is a standalone folder with a `main.c` and a `Makefile`. The Makefile builds from its own directory and from the repo root.

| Folder | What it shows |
| :--- | :--- |
| `examples/xor` | Classification: train, predict, save to `xor.brain`. |
| `examples/sine` | Regression: fit `sin(x)` with two tanh hidden layers of 16 neurons, Adam with learning-rate decay, batch 32 on 4 threads, per-epoch loss in `sine.log`. |
| `examples/mnist` | Real data: 60,000 handwritten digits, 784-128-64-10 network with a softmax output, Adam and cross-entropy, batch 64, 10% held out for early stopping, an epoch callback that prints accuracy, and a confusion matrix at the end. About 97.4% test accuracy. In the measured run, patience 3 stopped training at epoch 8 and kept the weights of epoch 5. |

```bash
make -C examples/xor run
make -C examples/sine run
```

The MNIST example downloads the dataset (about 11 MB compressed) on first use and needs network access. `make examples-run` skips it.

```bash
make -C examples/mnist run              # 15 epochs, 8 threads
cd examples/mnist && ./mnist 30 4       # epochs, threads
make -C examples/mnist distclean        # also removes data/
```

---

## API

All functions and types are declared in `brain.h`.

| Function | Description |
| :--- | :--- |
| `brain_create(specs, nb_specs)` | Builds a network. `specs[0]` is the input layer (activation ignored). Returns `NULL` on invalid specs or allocation failure. Weights start from a time-based seed. |
| `brain_free(brain)` | Frees the network. |
| `brain_randomize(brain, seed)` | Redraws all weights (Xavier, He for ReLU layers) from `seed` and zeroes the biases. Call it for reproducible runs. |
| `brain_input_dim(brain)`, `brain_output_dim(brain)` | Dimensions of the network. |
| `brain_predict(brain, input, output)` | Forward pass. Not reentrant on the same brain. |
| `brain_infer_create(brain)`, `brain_infer_free(infer)` | Allocate and free the scratch space of one forward pass. `brain_infer_create` returns `NULL` on allocation failure. |
| `brain_infer_predict(brain, infer, input, output)` | Forward pass on a `const` brain. Any number of threads may call it on the same brain at once, each with its own `infer`. |
| `brain_predict_batch(brain, inputs, n, outputs, max_threads)` | Forward pass over `n` samples split across up to `max_threads` threads. Returns `0` on success, `-1` on error. |
| `brain_train(brain, dataset, cfg, &final_loss)` | Mini-batch training with the optimizer and loss from `cfg`. `final_loss` may be `NULL` and receives the training loss of the last epoch that ran. Returns `0` on success, `-1` on error. |
| `brain_last_error()` | Message for the last failure of a `brain_*` call on this thread, or an empty string if none has failed. |
| `brain_save(brain, path)` | Writes the network as float32 in a little-endian binary format with a CRC-32 trailer. It writes `path.tmp` and renames it over `path`, so a failed save leaves an existing file intact. Returns `0` on success, `-1` on error. |
| `brain_save_as(brain, path, precision)` | Same, with `BRAIN_PREC_F32`, `BRAIN_PREC_F16` or `BRAIN_PREC_I8` weights. The header documents the error bound of each. |
| `brain_load(path)` | Reads a file written by `brain_save` or `brain_save_as`, at any precision, and returns a float32 network. Returns `NULL` on a missing, truncated, corrupt or malformed file. |

### Layer spec

| Field | Meaning |
| :--- | :--- |
| `size` | Neurons in the layer. Must be at least 1. |
| `activation` | One of `BRAIN_ACT_LINEAR`, `BRAIN_ACT_SIGMOID`, `BRAIN_ACT_RELU`, `BRAIN_ACT_LEAKY_RELU`, `BRAIN_ACT_TANH`, `BRAIN_ACT_SOFTMAX`. Softmax is valid on the last layer only. |

### Dataset

| Field | Meaning |
| :--- | :--- |
| `inputs` | `nb_samples * input_dim` floats, row by row. |
| `targets` | `nb_samples * output_dim` floats, row by row. |
| `nb_samples`, `input_dim`, `output_dim` | Shape of the data. Must match the network. |

### Training config

| Field | Meaning |
| :--- | :--- |
| `epochs` | Passes over the training samples. Samples are reshuffled every epoch. |
| `batch_size` | Samples per weight update. `0` (or more than the number of training samples) means full batch. |
| `learning_rate` | Step size of epoch 1. The gradient is averaged over the batch. |
| `max_threads` | Upper bound on worker threads per batch. Below 1 means 1, above 256 means 256. Small batches run on fewer threads. |
| `log_path` | Optional file. One `epoch train_loss` line is appended per epoch, plus ` val_loss` when a validation set is used. |
| `seed` | Seed of the per-epoch shuffle. The same seed gives the same sample order. `0` picks a fixed default. |
| `loss` | `BRAIN_LOSS_MSE` (default) or `BRAIN_LOSS_CROSS_ENTROPY`. Cross-entropy needs a softmax or sigmoid output layer. |
| `optimizer` | `BRAIN_OPT_SGD` (default), `BRAIN_OPT_MOMENTUM` or `BRAIN_OPT_ADAM`. |
| `momentum`, `beta1`, `beta2`, `epsilon` | Optimizer constants. `0` selects the default: 0.9, 0.9, 0.999 and 1e-8. |
| `weight_decay` | Decoupled decay of the weights (not the biases), applied as `lr * weight_decay` per batch. |
| `lr_decay` | Multiplies the learning rate once per epoch. `0` or `1` keeps it constant. |
| `clip_norm` | Caps the global L2 norm of the averaged gradient. `0` turns clipping off. |
| `validation_split` | Fraction in `[0, 1)` of the samples held out and never trained on. Their loss is measured after every epoch, and the best epoch's weights are restored when training ends. |
| `patience` | With a validation set, stop after this many epochs in a row without a new best validation loss. `0` never stops early. |
| `on_epoch`, `user` | Optional callback run after every epoch with a `brain_epoch_info_t` (epoch, learning rate, train loss, validation loss). Return non-zero to stop training. |

When `brain_train` returns `-1`, `brain_last_error()` says why. A loss that turns NaN or Inf stops the run at once; reload or re-randomize the weights before reusing the brain.

### Limits

Up to 1024 layers, 65536 neurons per layer and 256 training threads. The implementation needs a C11 compiler, POSIX threads and a little-endian host (the header stops with `#error` on a big-endian one).

---

## License

MIT. See `LICENSE`.

## Project structure

```text
.
├── brain.h              # The library: declarations and implementation
├── docs/
│   └── FORMAT.md        # Byte layout of saved files
├── Makefile
├── flake.nix
├── bench/
│   └── bench.c          # Throughput benchmark
├── tests/
│   ├── check.h          # Test helpers
│   └── *.c              # One executable per suite
└── examples/
    ├── xor/
    ├── sine/
    └── mnist/
```
