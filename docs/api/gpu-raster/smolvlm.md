# SmolVLM

Prefill a vision-language sequence and generate or continue tokens with resident decoder state.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUSmolVLM`

Load one or more caller-owned safetensors byte arrays with `loadSmolVLMWeights(graph, sources,
model?)`. The adapter validates required tensor names, shapes, and dtypes before converting F16,
BF16 or F32 weights to float32 device buffers. The caller holds the returned owner and calls
`destroy()` after destroying compiled graphs that use its weights. Workloads with their own uploaded
float32 buffers can supply a tensor map matching `getSmolVLMWeightShapes(model?)`.

Pass each prepared image's crop tiles in row-major order followed by its global tile. A single image
can supply one global tile. Each 512 × 512 model tile emits 64 image tokens. `GPUSmolVLMTensorTile`
is the shared `GPUModelTensorInputOutput` port. Supply packed float32 NCHW pixels after checkpoint
normalization to [-1, 1], one uint32 validity word per pixel, and one uint32 `status.complete`. A
failed certificate or any zero validity word suppresses token publication. The model reads the
prepared values directly into the convolutional patch embedding. The 12 SigLIP-style transformer
blocks feed a connector that packs each spatial 4 × 4 patch block before projection.

Supply expanded token IDs or a caller-provided `BytePairTokenizer` and chat messages. If the
rendered prompt contains `<image>`, its tokenizer ID must equal `model.imageTokenId`. The
tokenizer encodes the full prompt as one sequence. Each reserved image ID must originate at a
rendered placeholder, and every rendered placeholder must supply its slot. The graph
replaces image marker occurrences with ordered vision rows and prefills the causal cache. It uses
split-half RoPE, RMSNorm, grouped-query attention and SwiGLU. Each initial graph encoding restarts
generation and encodes the prepared images once.

Provide a uint32 `output.tokenIds` of length `maximumNewTokens` (one by default) and separate
one-word uint32 buffers for all five statuses. `count` is the live prefix, including any emitted end
token. The tail holds `0xffffffff`. The default checkpoint stops on token `49279`, while token `2`
remains usable as a generated token. `complete` and `converged` both certify a healthy end-token
stop. `iterationLimitReached` reports a healthy initial budget stop with its generated prefix
preserved. An incompatible checkpoint produces `weightMismatch = 1` and zero tokens. A numerical or
sampler failure preserves the emitted prefix and clears both stopping flags.

Each encoding accepts one sequence with 1–2,048 prompt tokens and up to 32 ordered tiles.
Unrolled generation is capped at 32 tokens and can reach the command limit earlier.
For SmolVLM-256M, each float32 embedding or language-model head view needs a
113,541,120-byte storage binding.
[SmolVLM-256M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)

### Checkpoint qualification

On 2026-12-05, headless Chromium on Apple Metal passed the SmolVLM-256M-Instruct checkpoint test
at revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` in 12.4 s. The test compares sampled
vision, connector and decoder activations, the full first-step logit vector, and all 16 cached
greedy tokens against a float32 PyTorch reference for one prepared image tile. Set
`VITE_SMOLVLM_WEIGHTS` to the absolute path of the staged checkpoint and reference directory, then
run `yarn vitest run --project headless gpu-smolvlm-checkpoint.spec.ts` from the repository root.

## `GPUSmolVLMDecodeStep`

To continue a sequence beyond the initial graph's command budget, reserve a non-transient
`GPUSmolVLMContinuation` and pass it to the initial `GPUSmolVLM`. For each decoder layer, reserve
separate packed float32 key and value buffers of `capacity × keyValueHeadCount × headWidth` and one
uint32 count. Also reserve separate uint32 buffers for three state words and one word each for
position and token, plus separate float32 cosine and sine buffers of `capacity × headWidth / 2`.
Import the same physical buffers in both graphs. The initial graph initializes the state, encodes
vision and prefill once, and leaves the last generated token ready to append. `loadSmolVLMWeights`
returns `importToGraph` for borrowing the same checkpoint buffers in the step graph.

Compile the step graph once and submit it after the initial graph on the same queue. Repeated step
submissions append the previous token and emit at most one token per submission. Preserve the model,
checkpoint and state buffer identities for the sequence. The step's `count` is zero or one, and its
`iterationLimitReached` reports cache capacity. Before appending, every layer's count must equal
the current `position`, and the previous generated count must be positive and at most
`position`. Failure clears step health before any layer writes to its cache.
EOS and cache exhaustion leave the existing prefix
in place. A new initial graph submission restarts the sequence. Each contributor retains the shared
command-node ceiling.

For a 32-token sequence with one global tile and a short text prompt on SmolVLM-256M, reserve
`promptTokenCount + 31` cache rows, run the default one-token initial graph once, then submit the
compiled decode step up to 31 times. Keep the single-graph budget separate from total sequence
length. One global tile with a 65-token prompt admits up to 12 tokens in the unrolled initial graph
under the shared command ceiling.

Greedy generation selects the lowest ID on a tie. For seeded sampling pass an eight-word GPU view
from `getGPUNeuralTokenSamplingParameterValues`. Each draw adds the generated token ordinal to the
caller's Philox step word, with uint32 wraparound. Greedy and sampling reuse the shared selection
kernels. The GPU gate suppresses every later decode and sampler dispatch after EOS. The installed
packed max reduction and radix sort leaves expose enough structure to derive their flat dispatch
dimensions. An encode-time check verifies those dimensions against their actual direct dispatch
calls.

Construction preflights the exact shared attention summary size for the largest vision head group,
the selected prompt layout, and the decode cache capacity. Configurations whose summary binding
exceeds the device limit are refused with its required byte size before scratch registration.
