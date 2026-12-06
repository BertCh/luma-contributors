# Florence-2

Encode an image and task prompt, generate tokens and decode grounded boxes.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUFlorence2`

Create an `encode` contributor and a `decode` contributor. Encoder memory and its completion word
are the same caller-owned buffers at the two stages. Reuse the compiled decoder graph to generate
subsequent tokens. The model uses float32 arithmetic and uploads. The Microsoft model card and
[checkpoint repository licence](https://huggingface.co/microsoft/Florence-2-base/raw/main/LICENSE)
list MIT. The reference Python implementation carries an Apache-2.0 header. The WGSL implementation
follows the published model equations and uses the shared neural convolution, layer normalization,
matrix multiplication, attention, K/V cache and argmax kernels.

- Use `encodeFlorence2Prompt(tokenizer, '<OD>')` or
  `encodeFlorence2Prompt(tokenizer, '<CAPTION_TO_PHRASE_GROUNDING>', caption)`. Use the
  caller-supplied BART tokenizer with Florence's processor-added IDs from
  `getFlorence2BaseAddedTokens()` when the supplied tokenizer JSON omits them.
  The helper requires `<s>` at ID 0 and `</s>` at ID 2 and supplies exactly one boundary pair
  independently of the tokenizer's postprocessor.
  Inspect the returned tokenization certificate before uploading the unpadded `tokenIds`.
- For checkpoint inference use a 768×768 RGB image with the resize and normalization specified
  by [Microsoft's preprocessing config](https://huggingface.co/microsoft/Florence-2-base/raw/main/preprocessor_config.json).
  Store RGB in three contiguous planes, each in row-major order. Normalize each channel as
  (channel/255 − mean)/standard deviation using means [0.485, 0.456, 0.406] and standard
  deviations [0.229, 0.224, 0.225]. Pass the complete upstream output record as `image`.
  Florence checks the producer certificate and requires every pixel validity word to be nonzero.
  The [video tensor](./video-frame-tensor.md) `florence-2` preset supplies the matching 768×768 stretch and normalization.
  Stretch also supports an explicit crop with every output pixel valid.
  A zero certificate or invalid pixel clears the encoder certificate and causes the decoder
  to return its failure sentinel. For a caller-prepared image, supply the same three ports.
- Pass caller-supplied safetensors bytes to `readFlorence2WeightData(bytes, stage)` and upload each
  named float32 array as its own packed storage view or aligned shard subview. All weight shapes
  are published by `getFlorence2WeightLayout`. The tied word table is split in contiguous
  8192-row shards using its normal checkpoint name with a shard-number suffix. Encode and decode
  can share the same table buffers. The reader expects Microsoft's original checkpoint naming.
  Cross-attention K/V projection weights belong to the encode-stage layout. The decode-stage
  layout contains the cross-attention query and output weights.
- Allocate `encode.output.memory` as `getFlorence2MemoryRowCount(imageSize, promptTokens.length) *
  model.width` float32 words, and `status.complete` as one uint32. The memory starts with
  the projected spatial mean, followed by the projected raster-order image tokens, followed by
  prompt rows. All are BART encoder outputs. An unsuccessful encode fills memory with NaN.
  Also supply `encode.output.crossAttention` with one key/value pair per decoder layer. Each
  view has the same word count as encoder memory and is ordered [decoder head, encoder row,
  head channel]. For each layer, the key and value views must use distinct persistent default
  buffer imports. Import those same physical buffers as `decode.crossAttention` and wire the
  encoder's `status.complete` to `decode.memoryComplete`. Retain the cross-attention buffers
  through decoder replay and re-encode whenever the image, prompt or encoder weights change.
- Allocate one K/V buffer pair per decoder layer. Import the key and value buffers with
  distinct physical allocations bound as default imports. Both must persist across submissions.
  Each view has `cacheCapacity * model.width`
  float32 words, interpreted as [head, cache position, head channel]. Allocate one float32
  logit per vocabulary token and uint32 scalar destinations for the selected token and status.
- Each native step publishes the lowest-ID argmax of the raw logits. Start at position 0 with
  decoder input `2`. For the raw qualification sequence, force BOS `0` as the first emitted
  token, then feed back the raw argmax on each successful step. Stop on EOS `2` or at the token
  budget. This route uses one hypothesis, with no sampling, repeated-trigram blocking, or forced
  final EOS.
  Keep the position within the cache capacity. Position is the committed cache prefix.
  A failed step writes a sentinel token and clears its certificate. Earlier layers may already
  have written the attempted slot. Retry at the same position or reset to position 0 for a new
  image or prompt. Cache positions below the committed prefix remain usable.
- Pass the task and only the generated IDs to `decodeFlorence2Boxes(tokenizer, task, generatedIds, coordinates)`.
  Omit the initial decoder input. The box
  format is `{phrase, box: [minimumX, minimumY, maximumX, maximumY]}`. A location ID denotes
  the centre of one of 1000 bins on each axis. Pass `{width, height}` for a full-frame stretch
  or the matching `GPUVideoFrameTensor.getFrameIdentity(...)` result for a crop or letterbox.
  The frame identity supplies `tensorSize` and `cropTransform.tensorToSource`. The current
  decoder adds 0.5 to convert the parser's centre coordinates to edges, applies the affine, then
  subtracts 0.5 to return to centre coordinates. With a width of 200, `<loc_500>` yields 99.6
  for both full-frame and identity-affine decoding.
  Boxes are left unclipped. If generation ends before EOS,
  the decoder preserves complete leading tuples in a canonical trailing location run and reports
  a partial tuple as invalid. Caption grounding applies Microsoft's phrase exclusions, while
  object detection retains those labels. A complete result requires EOS and zero invalid tuples.
  For text pointing's RF-DETR-style pixel-edge input, call `getFlorence2TextPointingProposals`
  and pass the result to `packGPUTextPointingPhraseProposals` and
  `uploadGPUTextPointingPhraseProposals` from [text-guided instance pointing](./text-pointing.md). These carry the phrase selection,
  source rows, box count and completion. The uploader supplies the `phrase-selected` query.

Compile-time inputs are the stage, model dimensions, image side, decoder cache capacity, and view
shapes and identities. View contents are per submission. Encode once per image/prompt. Decoder
self-attention appends to persistent K/V. Cross-attention reuses projections made once alongside the
encoder memory.

The 768-pixel encoder declares independent window batches on devices with a 128 MiB storage binding
limit. Dense BART encoder attention can require more binding space as the prompt approaches the
position-table limit. Attention scratch sizes are checked before graph resources are declared.
Spatial averaging adds positioned features in float32. If a partial sum becomes nonfinite, the
encoder clears `status.complete` and fills its published memory with NaN.

### Checkpoint qualification

On 2026-12-05, headless Chromium on Apple Metal passed the Florence-2-base checkpoint test at
revision `5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac` in 17.4 s. The test compares sampled vision,
projector and language activations, the full raw first-step logit vector, and all 16 cached
tokens against a float32 PyTorch reference for one caption-grounding prompt. The pinned
checkpoint's `generate()` defaults use three beams, repeated-trigram blocking, and forced EOS
at the length limit.

For opt-in single-hypothesis decoding, call `selectFlorence2GenerationToken` on a certified logit
row with the prefix consisting of decoder start and previously emitted tokens. Set
`noRepeatNgramSize: 3` and `forceEndToken: true` to apply the two constraints. Omission allows
repeated n-grams and leaves EOS to the selected logits. The helper selects the lowest-ID eligible
argmax and returns `0xffffffff` when no finite eligible logit remains. With forced EOS enabled
it returns EOS at the final emission slot. The caller still handles the initial forced BOS and
stops on EOS or at `maximumNewTokens`. A separate qualification
compares this policy with the pinned checkpoint configured for one beam and 16 new tokens.

Set `VITE_FLORENCE2_WEIGHTS` to the absolute path of the staged checkpoint and reference directory.
The raw route is tested in `gpu-florence2-checkpoint.spec.ts` and the constrained route in
`gpu-florence2-generation.spec.ts`.
