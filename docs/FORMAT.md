# brain.h model file format

This document specifies the binary files that `brain_save`, `brain_save_as`
and `brain_load` read and write. A reader in any language can load a model
and run the forward pass from this text alone.

Two versions exist:

- Version 1: written by brain.h before format version 2. Float32 only, no
  checksum. brain.h still reads it.
- Version 2: written by the current brain.h. Adds a precision field and a
  CRC-32 trailer. `brain_save` and `brain_save_as` write version 2.

## Conventions

- Every integer is an unsigned 32-bit value, little-endian, unless the table
  says otherwise.
- Floats are IEEE 754 bit patterns, little-endian: binary32 for float32 and
  binary16 for float16.
- `n` is the number of layer specs, the input layer included.
- `L = n - 1` is the number of weight layers.
- `in_l` and `out_l` are the input and output widths of weight layer `l`
  (`l` runs from 1 to `L`). `in_l` is the size of spec `l - 1` and `out_l` is
  the size of spec `l`.
- `P = sum over l of (in_l * out_l + out_l)` is the number of weights and
  biases in the file.

## Version 2 layout

| Offset | Width | Field | Value |
|---|---|---|---|
| 0 | 4 bytes | magic | ASCII `BRAI` (`42 52 41 49`) |
| 4 | u32 | version | `2` |
| 8 | u32 | count | `n`, from 2 to 1025 |
| 12 | u32 | precision | `0` float32, `1` float16, `2` int8 |
| 16 | 8 bytes x n | layer specs | per spec: u32 size, u32 activation |
| after specs | see below | parameters | one block per weight layer, in order |
| end - 4 | u32 | CRC-32 | checksum of every byte before it |

Layer specs: spec 0 is the input layer. Its size is the input width and its
activation field is always `0`. Spec `i` for `i >= 1` is the output layer of
weight layer `i`. Its size is the layer width and its activation is one of
the codes in the activation table.

### Parameter block per precision

Each weight layer `l` stores its weights first, then its biases. The weight
matrix is row-major by output neuron: the weight from input `j` to output `i`
is at index `i * in_l + j`. Row `i` holds all weights for output `i`.

| Precision | Block for layer `l` | Bytes per block |
|---|---|---|
| 0 float32 | `in_l * out_l` float32 weights, then `out_l` float32 biases | `4 * (in_l * out_l + out_l)` |
| 1 float16 | `in_l * out_l` float16 weights, then `out_l` float16 biases | `2 * (in_l * out_l + out_l)` |
| 2 int8 | float32 `scale_w`, float32 `scale_b`, then `in_l * out_l` int8 weights, then `out_l` int8 biases | `8 + in_l * out_l + out_l` |

For int8 the reader decodes each value as `q * scale`, where `scale_w`
applies to the weights of its layer and `scale_b` applies to the biases of
its layer. `q` is a signed 8-bit integer (two's complement).

### Version 1 layout

Version 1 has no precision field and no trailer. The layout is magic
(`BRAI`), version `1`, count `n`, the `n` layer specs, then float32 weights
and biases for each weight layer in the same order as version 2.

## Activation codes

The activation code is the value stored in the spec of the layer it applies
to. Let `z` be the vector of pre-activations of that layer. The output is `a`.

| Code | Name | `a_i` |
|---|---|---|
| 0 | linear | `z_i` |
| 1 | sigmoid | `1 / (1 + exp(-z_i))` |
| 2 | relu | `z_i` if `z_i > 0`, else `0` |
| 3 | leaky relu | `z_i` if `z_i > 0`, else `0.01 * z_i` |
| 4 | tanh | `tanh(z_i)` |
| 5 | softmax | `exp(z_i - m) / sum_j exp(z_j - m)`, where `m = max_j z_j`, over the outputs of the layer |

Codes above 5 are invalid. The input layer's code is ignored by the forward
pass, but it must still be at most 5 and the writer stores `0`.

Code 5 is implemented. brain.h accepts it on the last layer only and rejects
it on any hidden layer, in `brain_create` and in `brain_load`. Softmax runs
over the outputs of one sample, never across a batch.

## Forward pass

Input `x_0` is the input vector of length `in_1`. For each weight layer `l`
from 1 to `L`:

```text
z_i  = b_l[i] + sum over j of w_l[i * in_l + j] * x_{l-1}[j]    for i in 0 .. out_l - 1
x_l  = activation_l(z)
```

The network output is `x_L`, a vector of length `out_L`. The sum is ordinary
float32 arithmetic. The library accumulates in a different order, so bit-exact
results are not guaranteed; the difference is in the last bits of float32.

## Checksum (version 2 only)

- Algorithm: CRC-32 as in IEEE 802.3 and zlib. Reflected polynomial
  `0xEDB88320`, initial value `0xFFFFFFFF`, final XOR `0xFFFFFFFF`.
- Coverage: every byte from offset 0 up to, but not including, the last four
  bytes of the file. That is magic, version, count, precision, the specs and
  all parameter blocks.
- Storage: the result is written as a little-endian u32 in the last four bytes.
- Check value: the CRC-32 of the ASCII bytes `123456789` is `0xCBF43926`.

A reader must compute the CRC over the bytes before the trailer and reject the
file when it does not match the trailer.

## File size

| Layout | Size formula |
|---|---|
| version 1 (float32) | `12 + 8n + 4P` |
| version 2 float32 | `20 + 8n + 4P` |
| version 2 float16 | `20 + 8n + 2P` |
| version 2 int8 | `20 + 8n + 8L + P` |

Examples. The MNIST shape 784-128-64-10 has `n = 4`, `L = 3` and
`P = 109386`:

| File | Bytes |
|---|---|
| version 2 float32 | 437596 |
| version 2 float16 | 218824 |
| version 2 int8 | 109462 |

The 2-1 example below has `n = 2`, `L = 1` and `P = 3`: float32 is 48 bytes,
int8 is 47 bytes.

## Loader rules

A loader MUST reject the file (return an error, no partial result) when any
rule fails. Check the size before allocating memory for the weights.

1. The file has at least 12 bytes. The first four bytes are `BRAI`.
2. Version is `1` or `2`.
3. For version 2, precision is `0`, `1` or `2`. For version 1, the precision
   is float32.
4. `n` is from 2 to 1025 (1024 weight layers at most).
5. Every spec size is from 1 to 65536 (65536 neurons per layer at most).
6. Every activation code is at most 5.
7. The file size equals the size formula for its version and precision.
   A file with extra bytes at the end is invalid.
8. For version 2, the CRC-32 matches the trailer.
9. For int8, each `scale_w` and `scale_b` is finite and not negative.
10. For int8, no weight or bias byte has the value `-128`. The writer never
    stores it.

Float32 and float16 values may be any bit pattern, including infinity and NaN.
The writer produces a NaN from a float32 NaN, so a reader must allow them.

## Precision conversions

### Float16 (precision 1)

The writer rounds each float32 value to IEEE 754 binary16 with round to
nearest, ties to even:

- A value whose magnitude is 65520 or more becomes infinity with the same
  sign. Values from 65504 up to 65520 round down to 65504, the largest finite
  float16.
- Subnormal binary16 values cover magnitudes below `2^-14`. They are multiples
  of `2^-24`.
- Values smaller than `2^-25` in magnitude become signed zero. A value of
  exactly `2^-25` ties to zero.
- Infinity stays infinity. NaN stays NaN with its sign, and the top payload
  bits are kept with the quiet bit set.
- Signed zero keeps its sign bit.

Error bound on a weight `x`: `|decoded - x| <= max(|x| * 2^-11, 2^-25)`
for every finite `x` below 65520 in magnitude.

### Int8 (precision 2)

For each weight layer, the writer computes:

```text
peak_w  = max over the layer's weights of |w|     (must be finite)
scale_w = peak_w / 127                            (float32)
q       = clamp(round(w / scale_w), -127, 127)   (round halves away from zero)
```

The biases of the layer get their own `scale_b` from the bias peak in the same
way. When the peak is zero, the scale is `0` and every `q` is `0`, so an
all-zero layer loads as zeros.

Decoded value: `w' = q * scale`. Error bound: `|w' - w| <= peak / 254` for
the same layer and kind (weights or biases), plus float32 rounding.

## Worked example: a 2-1 network

Network: input size 2 (linear), output size 1 (sigmoid). The weights come from
`brain_randomize(brain, 7)`. The bias is `0`. The values are real output of
brain.h. The float32 file is 48 bytes:

```text
offset  bytes                            field
0x00    42 52 41 49                      magic "BRAI"
0x04    02 00 00 00                      version 2
0x08    02 00 00 00                      count 2
0x0C    00 00 00 00                      precision 0 (float32)
0x10    02 00 00 00  00 00 00 00         spec 0: size 2, activation 0
0x18    01 00 00 00  01 00 00 00         spec 1: size 1, activation 1 (sigmoid)
0x20    1D DC B4 BF                      w[0][0] = -0x1.69b83ap+0  (-1.41296732)
0x24    55 5E 8D BF                      w[0][1] = -0x1.1abcaap+0  (-1.10444129)
0x28    00 00 00 00                      b[0] = 0
0x2C    74 0F 8D 41                      CRC-32 = 0x418D0F74
```

Hex dump, 48 bytes:

```text
42 52 41 49 02 00 00 00 02 00 00 00 00 00 00 00
02 00 00 00 00 00 00 00 01 00 00 00 01 00 00 00
1D DC B4 BF 55 5E 8D BF 00 00 00 00 74 0F 8D 41
```

Forward pass on input `(1, 0)`: `z = -1.41296732 * 1 + -1.10444129 * 0 + 0`,
so `output = 1 / (1 + exp(1.41296732)) = 0.195766`. Input `(0, 1)` gives
`1 / (1 + exp(1.10444129)) = 0.248909`.

The same network in int8 (47 bytes):

```text
42 52 41 49 02 00 00 00 02 00 00 00 02 00 00 00
02 00 00 00 00 00 00 00 01 00 00 00 01 00 00 00
AE 48 36 3C 00 00 00 00 81 9D 00 56 2F F8 6F
```

Here `scale_w = 0x3C3648AE` (about 0.0111257) and `scale_b = 0`. The weight
bytes `81 9D` are `q = -127` and `q = -99`, so the decoded weights are about
`-1.41296732` and `-1.10144699`. The bias byte `00` is `q = 0`. The last four
bytes are the CRC-32, `0x6FF82F56`.

The test `tests/format.c` (`test_dump_of_the_two_one_network_matches_the_doc`)
checks both hex dumps against the library output.
