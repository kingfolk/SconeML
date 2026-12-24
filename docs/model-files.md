# Model files (M35)

The library `sconeml.safetensors` reads and writes files in the
[safetensors](https://github.com/huggingface/safetensors) format, in which most models
are published. The training example saves its state in such a file, and the GPT-2 example
generates text with the published weights.

```ocaml
open Scone

let () =
  let path = Filename.temp_file "scone" ".safetensors" in
  Safetensors.write ~metadata:["step","12"] path [
    "w",any_tensor (tensor_f16 ~shape:[|2;2|] [|1.;2.;3.;4.|]);
    "b",any_tensor (tensor_f32 ~shape:[|2|] [|0.5;-0.5|])];
  let file = Safetensors.read path in
  assert (Safetensors.metadata file = ["step","12"]);
  assert (values_f16 (Safetensors.tensor F16 file "w") = [|1.;2.;3.;4.|]);
  Sys.remove path
```

- `read` maps the file into memory. A tensor is a view of the mapping, so nothing is read
  before it is used, and `Device.of_tensor` makes the only copy. The file must not be
  changed in place or shortened while tensors of it are in use.
- Files are not trusted. The size of the header, the JSON, all types, shapes and positions
  are checked before `read` returns. The tensors must cover the data without gap or
  overlap. Anything else raises `Safetensors.Malformed`.
- Tensors of types that Scone lacks, such as F64 and BF16, may be in a file, but reading
  them raises `Invalid_argument`.
- `write` stores a new file beside the old one and then replaces it, so a reader, or a
  crash, never sees a part. Mappings of the old file stay valid.
- `Safetensors.Json` is the JSON reader for the files that come with a model.
- `Scone.tensor_bytes` and `Scone.tensor_of_bytes` give the memory of tensors to other
  formats, without copies.

## Training state

`Training.save` stores the loss, the number of updates, the weights and both means of
Adam. `Training.resume` continues from the file, and later updates have the same bits as
without the break. The caller must continue its own sequence of batches.

## GPT-2

```sh
dune exec examples/gpt2_generate.exe -- DIRECTORY "The dog" --count 40 --half
```

The directory holds `config.json`, `model.safetensors`, `vocab.json` and `merges.txt` of
[GPT-2 small](https://huggingface.co/openai-community/gpt2), which are no part of this
repository. `gpt2.ml` differs from the smaller [Transformer
example](movement-and-results.md#the-transformer-example) in biases, one matrix for
queries, keys and values, and types: tokens are i32, and weights are f32 or, with `--half`,
[f16](element-types.md). Arithmetic is f32 in both cases. `bpe.ml` splits text into the
tokens of GPT-2.

Time per token on an Apple M1, for 13 tokens of prompt and room for 101, reading each
token back: medians of 80 tokens of `bindings/ocaml/bench/gpt2_bench.ml`, whose variants
take turns in random order ([data](benchmarks/m35-m1.csv)). The machine was very busy
with other programs, so the ratios say more than the times.

| Weights | Kernel | Memory for weights | Time per token | Ratio |
| --- | --- | ---: | ---: | ---: |
| f32 | `Auto` | 490 MiB | 19.5 ms | 1.00 |
| f16 | `Auto` | 245 MiB | 14.9 ms | 0.77 |
| f32 | `Fast` | 490 MiB | 19.4 ms | 0.99 |
| f16 | `Fast` | 245 MiB | 14.7 ms | 0.75 |

A token needs every weight once, so reading them is much of the work, and f16 helps.
`Fast` does not apply to products with one row. Loading and compiling took 1.5 to 2.7 s in
total with less load on the machine, and up to 9 s here.

## Verification

- `file_contracts` reads bytes written by hand, checks round trips of arbitrary bits, and
  rejects over 30 kinds of wrong headers, every shortened file and random damage.
- `gpt2_contracts` writes a small random model in the published format and compares the
  tokens with a direct reading of the merge rules, and generated text and scores with plain
  loops in double precision (`gpt2_reference.ml`), for f32 and f16 weights on all kernels.
  One step of each program has the same bits on the CPU and Metal.
- `training_contracts` compares resumed with uninterrupted training.
- `gpt2_check` does the same comparison with the published weights, and compares tokens and
  the text after "The dog" with those in the tests of the transformers library. All 18 tokens
  after each of two prompts are the best ones of the loops, with f32 weights and with f16
  weights, and no score differs by more than 8e-4, where scores are around -100.
  It takes a directory and is skipped without one; `SCONEML_GPT2_DIR` gives it to
  `tools/validate-ocaml.sh`.
