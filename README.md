# brain.h

A lightweight, dependency-free machine learning library in C for building, training, and saving feedforward neural networks.

## Features

- **Opaque C API**: one public header (`brain.h`), every symbol prefixed `brain_`, internals free to change
- **Flat matrix layout**: a neuron is a row of its layer's weight matrix, all parameters live in one 64-byte aligned block
- **Activations as an enum**: linear, sigmoid, ReLU, leaky ReLU, tanh (serializable, and the compiler can vectorize the loops)
- **Mini-batch training** with optional multi-threading: each thread owns a workspace, gradients are summed at the end of the batch
- **Model persistence**: `brain_save` and `brain_load` store the architecture and the weights, no schema needed to load
- **Cross-platform builds** via `Makefile` and Nix (`flake.nix`)

---

## Building

```bash
make          # libbrain.so (Linux) or libbrain.dylib (macOS)
make test     # builds and runs every suite in tests/
make examples # builds examples/xor and examples/sine
make install PREFIX=/usr/local
```

With Nix:

```bash
nix build
nix develop
```

---

## Quick start (XOR)

```c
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

Compile it against the sources, or against the installed library:

```bash
cc main.c -I. src/*.c -pthread -lm -o xor
cc main.c -lbrain -lm -o xor          # after make install
```

---

## Examples

Each example is a standalone folder with a `main.c` and a `Makefile` that builds against the sources in this repo.

| Folder | What it shows |
| :--- | :--- |
| `examples/xor` | Classification: train, predict, save to `xor.brain`, reload. |
| `examples/sine` | Regression: fit `sin(x)` with two tanh layers, batch 32 on 4 threads, per-epoch loss in `sine.log`. |

```bash
make -C examples/xor run
make -C examples/sine run
```

---

## API

| Function | Description |
| :--- | :--- |
| `brain_create(specs, nb_specs)` | Builds a network. `specs[0]` is the input layer (activation ignored). Returns `NULL` on invalid specs or allocation failure. |
| `brain_free(brain)` | Frees the network. |
| `brain_randomize(brain, seed)` | Redraws all weights (Xavier, He for ReLU layers) and zeroes the biases. `brain_create` seeds from the clock; call this for reproducible runs. |
| `brain_input_dim(brain)`, `brain_output_dim(brain)` | Dimensions of the network. |
| `brain_predict(brain, input, output)` | Forward pass. Not reentrant on the same brain. |
| `brain_train(brain, dataset, cfg, &final_loss)` | Mini-batch gradient descent on `0.5 * sum((output - target)^2)`. Returns `0` on success, `-1` on error. |
| `brain_save(brain, path)` / `brain_load(path)` | Binary persistence. `brain_load` returns `NULL` on a missing, truncated or malformed file. |

### Training config

| Field | Meaning |
| :--- | :--- |
| `epochs` | Passes over the dataset. Samples are reshuffled every epoch. |
| `batch_size` | Samples per weight update. `0` means full batch. |
| `learning_rate` | Step size. The gradient is averaged over the batch. |
| `max_threads` | Threads per batch (below 1 means 1). Threads are spawned per batch, so it pays off with large batches. |
| `log_path` | Optional file. One `epoch loss` line is appended per epoch. |

### Limits

At most 1024 layers and 65536 neurons per layer. The file format assumes a little-endian host.

---

## Memory layout

For `{2, 4, 1}` there are 2 weight layers (`nb_layers = 2`):

1. `layers[0]`: `in_dim = 2`, `out_dim = 4`, `w` holds 8 floats (`w[i * in_dim + j]`).
2. `layers[1]`: `in_dim = 4`, `out_dim = 1`, `w` holds 4 floats.

All `w` and `b` arrays are slices of one `aligned_alloc(64, ...)` block. Per-pass buffers (`z`, `a`, `delta`, `dw`, `db`) live in a separate `brain_workspace_t`, one per training thread, so the weights stay read-only during forward and backward.

---

## Project structure

```text
.
├── brain.h                  # Public API
├── Makefile
├── flake.nix
├── src/
│   ├── brain_internal.h     # Layers, workspaces, internal helpers
│   ├── brain.c              # Create, free, randomize, workspaces, predict
│   ├── feedforward.c        # Forward pass
│   ├── backpropagate.c      # Backward pass, gradient accumulation
│   ├── train.c              # Mini-batch loop and thread fan-out
│   ├── file.c               # Save and load
│   └── utils.c              # Activations and their derivatives
├── tests/
│   ├── check.h              # Tiny expect/finish helpers
│   ├── xor.c                # XOR, 1 and 4 threads, save/load, invalid input
│   ├── gradient.c           # Finite-difference gradient check, memory layout
│   ├── persistence.c        # Roundtrip, corrupted and truncated files
│   └── training.c           # Determinism, batching, threads, logs, bad arguments
└── examples/
    ├── xor/
    └── sine/
```
