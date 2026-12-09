# Changelog

## [0.2.0] - 2026-12-09

### Added

- Optimizers: SGD, momentum and Adam, with weight decay, learning-rate decay and gradient clipping.
- Losses: mean squared error and cross-entropy.
- `BRAIN_ACT_SOFTMAX` on the output layer, normalised per sample.
- Training control: seeded shuffling, `validation_split` with best-weights restore, `patience` for early stopping and an `on_epoch` callback.
- `brain_infer_t` with `brain_infer_create`, `brain_infer_predict` and `brain_infer_free` for reentrant inference.
- `brain_predict_batch` for multi-threaded prediction over many samples.
- `brain_last_error`, a per-thread message for the last failed call.
- `brain_save`, `brain_save_as` and `brain_load` with float32, float16 and int8 weights and a CRC-32 check. `docs/FORMAT.md` documents the file layout.
- Cache-tiled batched forward and backward passes.
- `examples/mnist`, a benchmark in `bench/`, and sanitizer and ThreadSanitizer targets. CI runs on Linux with gcc and clang and on macOS with clang.

### Changed

- BREAKING: the library is one header, `brain.h`. Define `BRAIN_IMPLEMENTATION` in one `.c` file. The `src/` files are gone.
- BREAKING: `brain_t` is opaque and every symbol is prefixed `brain_`. `schema_t`, `dataset_t`, `train` and `train_parallelized` are replaced by `brain_create`, `brain_dataset_t`, `brain_train_cfg_t` and `brain_train`.
- BREAKING: networks use flat `float` matrices instead of `double` neuron structs.
- `examples/sine` trains with Adam and `examples/xor` reports `brain_last_error` on failure.

### Removed

- The `libbrain.so` and `libbrain.dylib` build targets. `make install` copies `brain.h` and a `brain.pc` file.
- The public `neuron_t`, `layer_t` and `activation_function_t` types.
