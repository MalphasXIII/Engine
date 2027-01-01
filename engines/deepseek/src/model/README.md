# eng_model

CPU reference forward pass of DeepSeek-V4.1, text only. Exactness first; it is the yardstick for the GPU kernels.
Interface: `eng/model/transformer.h` (passes, state, hooks), `sources.h` (file reads, experts and Engram rows, each behind an interface the engine can replace), `ops.h` (weight-free operations), `config.h`.

## Order of operations

`dim` = 5120, `hc` = 4 copies, n = positions in the pass. Shapes are rows x columns.

1. Token embedding, copied into the 4 copies of the stream. The first collapse weights are (1, 0, 0, 0).
2. For each layer:
   - Layers 1 and 14: Engram adds `gate * value` to every copy.
   - Attention sublayer, then feed-forward sublayer. Each computes `pre`, `post` and `comb` from the stream it receives, but collapses the stream with the `pre` of the **previous** sublayer.
   - New copy k = `post[k] * output + sum_j comb[j][k] * copy_j`: the old copy is the row of `comb`.
3. Collapse with the last `pre`, normalise, multiply by the output matrix.

Attention adds together, per query: 128 window positions of its own layer, up to 512 compressed groups, and a sink that takes softmax weight but contributes no value. Keys and values are the same vector, shared by all 64 heads and stored rotated; the output is rotated back by the query's position.

| Layers | Compressed KV and index keys from | Tokens per group | Groups selected at |
|---|---|---|---|
| 0, 1 | none (plain RoPE, base 10000) | | |
| 2-7, 8-13, 14-19 | 2, 8, 14 | 2 | 2, 8, 14 |
| 20-39 | 20 | 1 | 20, 24, 28, 32, 36 |

Layer 20 also keeps 2048 blocks of 8 groups; layers 24 to 36 select inside them only.

## Activation quantisation

DeepSeek's code rounds activations in two different ways:

- **In the attention state.** Window KV becomes fp8 (e4m3, one power-of-two scale per 32). Compressed KV becomes fp4 (e2m1, one e4m3 scale per 16). Index keys *and queries* become fp4 (one power-of-two scale per 32). The rounded values are what is cached, after rotation, so they affect every later token and the choice of the 512 groups.
- **At matrix inputs.** Every matrix shipped in fp8 or fp4 gets an fp8 input: the attention projections, shared and routed experts, Engram and index queries. The router, compressor, index keys, hyper-connections and output matrix do not.

`ActQuant` selects: `Off`, `Cache` (first kind only) or `Full` (both). **The default is `Cache`**: the model was trained with that state, and it can be stored at 4 or 8 bits without further loss. Matrix inputs are left alone because our weights are no longer DeepSeek's fp8/fp4 and our kernels will have their own int8 rounding. This is a judgement, not a quality measurement. llama.cpp rounds neither; compare with it in `Off`.

Not reproduced in any mode: DeepSeek also keeps activations in bf16 between operations. We keep float, and accumulate in double.

## Deliberate choices

- **Images are not supported.** `exp_probs_b_vl.bias`, the router bias of image tokens, is never loaded.
- **Equal index scores** go to the lower position. DeepSeek leaves this open, and llama.cpp picks differently.
- **Groups outside the candidates** are never selected. In DeepSeek's code they could fill up a selection with fewer than 512 candidates, which the released sizes rule out.
- **State** keeps 16 positions more than the window, plus the compressor inputs of the last 17 positions, so any of the last 16 positions can be taken back. The limit counts from the longest length reached.

## Hook names

`layer_in`, `layer_out`, `engram_rows`, `engram_out`, `hc_attn_pre`, `hc_attn_comb`, `hc_ffn_pre`, `hc_ffn_comb`, `attn_in`, `attn_q` (rotated), `window_kv`, `compressed_latent` (before rotation), `compressed_kv`, `index_k`, `index_q`, `attn_values` (before the output projection), `attn_out`, `ffn_in`, `gate_logits`, `shared_expert`, `ffn_out`, `final_norm`. For the three compressed tensors, the first dimension is the group and `first_position` is the first token of the first group.

## Tests

| Test | Expected values come from |
|---|---|
| `model_ops` | Hand calculation and format definitions |
| `model_sequence`, against llama.cpp | llama.cpp on a tiny random model, quantisation off |
| `model_sequence`, against the oracle | A second implementation in `tests/oracle.h`, by the same author |
| `model_sequence`, batches and truncation | The library itself: bit-for-bit equality |
| `model_sequence`, routing trace | The written ERT1 specification |
| `model_real` | Published configuration; otherwise the library itself |

`model_run` generates text from the complete model. With `--trace <file>` it also writes the routing in the ERT1 format of the expert cache (`trace.h`).

No file is mapped, and none stays open between reads: a cached handle slows the unbuffered reads of `eng_io` on the same file.
