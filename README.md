# brain.h

A lightweight, zero-dependency machine learning library in C for building, training, and saving feedforward neural networks.

## Features

- **Simple C API** exposed through a single public header (`brain.h`)
- **Configurable architectures** via `schema_t` (arbitrary layer counts and sizes)
- **Built-in activation functions**: Sigmoid, ReLU, and Leaky ReLU (plus their derivatives)
- **Single-threaded & multi-threaded training** (`train` and `train_parallelized`)
- **Model persistence**: save and load trained weights to/from disk
- **Cross-platform builds** via `Makefile` and Nix (`flake.nix`)

---

## Building

### With Make

```bash
make
```

This builds `libbrain.so` on Linux or `libbrain.dylib` on macOS.

To install the library and header (defaults to `PREFIX=/usr/local`):

```bash
make install PREFIX=/usr/local
```

### With Nix

```bash
# Build the library in a reproducible sandbox (outputs to ./result)
nix build

# Enter the development shell (compiler, make, clangd, debugger)
nix develop
```

---

## Quick Start (XOR Example)

```c
#include <stdio.h>
#include "brain.h"

int main(void) {
    // 1. Define the network architecture: 2 inputs -> 4 hidden -> 1 output
    size_t layers[] = {2, 4, 1};
    schema_t schema = {
        .layers = layers,
        .nb_layers = 3,
        .activation = sigmoid,
    };

    brain_t *brain = create_brain(schema);
    initialize_weights(brain);

    // 2. Prepare the XOR dataset
    double in0[] = {0.0, 0.0}, out0[] = {0.0};
    double in1[] = {0.0, 1.0}, out1[] = {1.0};
    double in2[] = {1.0, 0.0}, out2[] = {1.0};
    double in3[] = {1.0, 1.0}, out3[] = {0.0};

    sample_t samples[] = {
        {in0, out0},
        {in1, out1},
        {in2, out2},
        {in3, out3},
    };
    dataset_t dataset = {
        .samples = samples,
        .nb_samples = 4,
    };

    // 3. Configure and run training
    training_settings_t settings = {
        .epsilon = 1e-6,
        .epochs = 10000,
        .max_cpu_threads = 4,
        .learning_rate = 0.5,
        .dataset = &dataset,
        .training_log_file = NULL,
    };

    train(brain, settings);
    // Or use multi-threaded training:
    // train_parallelized(brain, settings);

    // 4. Run inference
    for (size_t i = 0; i < dataset.nb_samples; i++) {
        double *pred = feedforward(brain, samples[i].input);
        printf("%.0f XOR %.0f = %.4f (expected %.0f)\n",
            samples[i].input[0], samples[i].input[1],
            pred[0], samples[i].output[0]);
    }

    // 5. Save the trained model and clean up
    save_brain(brain, "xor.brain");
    free_brain(brain);

    return 0;
}
```

Compile and link against `libbrain`:

```bash
cc main.c -I. -L. -lbrain -lm -Wl,-rpath,. -o xor
./xor
```

---

## API Reference

### Core Structures

| Type | Description |
| :--- | :--- |
| `brain_t` | Top-level neural network containing an array of `layer_t *` layers. |
| `layer_t` | A single layer containing an array of `neuron_t *` neurons. |
| `neuron_t` | Holds weights (`w`), gradients (`dw`), bias (`bias`, `db`), `output`, `delta`, and activation function. |
| `schema_t` | Network blueprint: layer sizes array (`layers`), `nb_layers`, and `activation` function pointer. |
| `sample_t` | A single training pair (`double *input`, `double *output`). |
| `dataset_t` | Collection of `sample_t` entries (`samples`, `nb_samples`). |
| `training_settings_t` | Hyperparameters: `epsilon`, `epochs`, `max_cpu_threads`, `learning_rate`, `dataset`, and optional `training_log_file`. |

### Lifecycle

- `brain_t *create_brain(schema_t schema)` — Allocates a network matching the given schema.
- `void initialize_weights(brain_t *brain)` — Initializes all neuron weights and biases.
- `void free_brain(brain_t *brain)` — Frees all memory associated with the network.

### Inference & Backpropagation

- `double *feedforward(brain_t *brain, double *input)` — Runs a forward pass and returns the output layer values.
- `void backpropagate(brain_t *brain, double *predictions, double *expected, double epsilon)` — Computes gradients from predicted vs. expected outputs.
- `void update_weights(brain_t *brain, double learning_rate)` — Applies computed gradients using the given learning rate.

### Training

- `void train(brain_t *brain, training_settings_t settings)` — Trains the network sequentially.
- `void train_parallelized(brain_t *brain, training_settings_t settings)` — Trains the network across up to `settings.max_cpu_threads` threads.

### Persistence

- `void save_brain(brain_t *brain, const char *filename)` — Saves network weights to a file.
- `brain_t *load_brain(const char *filename, schema_t schema)` — Loads a saved network from disk using the matching schema.

### Activation Functions & Utilities

- `sigmoid(double x)` / `sigmoid_derivative(double x)`
- `relu(double x)` / `relu_derivative(double x)`
- `leaky_relu(double x)` / `leaky_relu_derivative(double x)`
- `rand_double(void)`

---

## Project Structure

```text
.
├── brain.h              # Public API header
├── Makefile             # Build & install rules
├── flake.nix            # Nix package & dev shell
└── src/
    ├── brain.c          # Network allocation, initialization, and cleanup
    ├── feedforward.c    # Forward pass
    ├── backpropagate.c  # Gradient computation and weight updates
    ├── train.c          # Sequential and parallelized training loops
    ├── file.c           # Model serialization (save/load)
    └── utils.c          # Activation functions and math helpers
```
