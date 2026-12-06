# Byte-pair tokenization

Encode and decode byte-level BPE tokens and prepare SmolVLM and Florence-2 prompts.

Import the public API from `@luma-contributors/analysis/analysis-core`.

## `BytePairTokenizer`

Construct `new BytePairTokenizer(tokenizerJSON)` with parsed, trusted model metadata. The
constructor copies and validates the token tables and builds a pre-tokenizer. It accepts both
historical space-separated merge rows and two-element merge arrays. A merge has its array index as
rank. The encoder selects the lowest rank among adjacent byte pieces, breaking ties at the earliest
position and queuing candidates affected by each merge. UTF-8 segmentation happens before the merge
and reverses during decoding after bytes from every retained ID have joined.

Use `encode(text)` to get an owned `Uint32Array` suitable for embedding lookup. Use
`encodeWithStatus(text)` to inspect vocabulary coverage. `status.complete` equals one when every
UTF-8 byte reaching the model has a byte piece or the whole pre-token is covered by `ignore_merges`.
`status.invalidCount` counts bytes replaced by `unk_token` or omitted when the model lacks an
unknown token. This status concerns vocabulary coverage of the configured pipeline. Normalization,
prefix-space insertion, and whitespace stripping around added tokens are deliberate pipeline steps.
Whitespace stripping affects the intervening text. Added tokens are still matched against their
literal spans, including a token whose spelling begins within the preceding token's stripped space.
`decode(tokenIds, {skipSpecialTokens: true})` filters IDs registered as special in `added_tokens`.
The default preserves them for tasks that carry locations in special tokens. A sequence marker
specified only by a post-processor remains an ordinary ID for decoding. Unknown decode IDs throw,
while invalid UTF-8 sequences formed from known IDs use the standard replacement character. Added
tokens with normalization enabled decode using their normalized spelling, following Hugging Face
Tokenizers 0.23.2. `getTokenId(piece)` and `getToken(tokenId)` inspect the original stored spelling.

Supported tokenizer metadata includes GPT-2 ByteLevel, optional preceding `Digits` or isolated
Unicode regex `Split` stages, Unicode normalization, added tokens with normalization and strip or
word-boundary rules, and ByteLevel or single-sequence RoBERTa post-processing. Omitting
`pre_tokenizer` or `decoder` selects the corresponding ByteLevel default. Explicit `null` for either
stage is refused at construction because it disables that stage in Hugging Face. Pass
`{addSpecialTokens: false}` to omit RoBERTa sequence markers. Model context length and batching
belong to the caller. Arbitrary Hugging Face pipelines, padding, truncation, BPE dropout and
alternate byte-fallback decoders are outside the supported configuration.

The consuming regex subset translates `\d` and `\D` as Unicode decimal digits and their complement,
and `\s` and `\S` as Unicode whitespace and its complement. It also preserves Qwen's scoped
contraction fold and the GPT-2/Qwen trailing-whitespace rule. Standalone assertions, anchors,
wildcard dots, word shorthands and boundaries, backreferences, and nested or intersected character
classes are refused at construction. The translator also refuses non-ASCII `\xHH` byte escapes
(`\x80` through `\xFF`) and `\uHHHH` surrogate escapes (`\uD800` through `\uDFFF`). Regexes come
from trusted model metadata and execute on the JavaScript regex engine.

### SmolVLM prompts

Use `buildSmolVLMPrompt(messages)` with ordered text and image parts. The helper renders the
SmolVLM-256M-Instruct chat template. Each image gets a global block of 64 `<image>` slots by
default. Supply a `tileGrid` for the optional one-based row-major tile blocks before that global
block. The tile grid follows the caller's selected image preprocessing. Use `expandImageTokens:
false` to render the unexpanded chat template or `addGenerationPrompt: false` to omit the final
assistant prefix. The assembled prompt must have exactly one `<image>` placeholder for each image
part before expansion. The same check applies to unexpanded output and catches extra markers formed
across adjacent text parts. The output is ready to encode with the SmolVLM tokenizer JSON, and the
model contributor supplies vision embeddings in slot order.

### Florence-2 task prompts and location output

Use `buildFlorence2Prompt('<OD>')` or `buildFlorence2Prompt('<CAPTION_TO_PHRASE_GROUNDING>',
caption)` to produce text. The grounding template preserves the caller's caption verbatim. The
Florence-2 helper `encodeFlorence2Prompt` from `@luma-contributors/analysis/raster-analysis`
validates the checkpoint's BOS and EOS IDs and adds one
pair of boundaries to the body. `BytePairTokenizer.encodeWithStatus` reports byte coverage and
follows its configured post-processor for sequence markers. The published
`microsoft/Florence-2-base` tokenizer JSON leaves processor-added tokens out. Append the descriptors
returned by `getFlorence2BaseAddedTokens()` to its `added_tokens` before construction. For an
already extended tokenizer or a different checkpoint, use that checkpoint's own IDs. Pass the
dimensions of the image represented by the tokens to
`parseFlorence2Locations(tokenizer.decode(generatedTokenIds), {width, height})` for boxes or add
`'point'` as the third argument for points.

Boxes use `[minimumX, minimumY, maximumX, maximumY]`. Points use `[x, y]`. A coordinate with bin
number `n` maps to `pixelEdgeToCentre((n + 0.5) * (axisSize / 1000))`, using the shared camera
geometry helper. The top-left pixel is centred at `(0, 0)`. The parser carries the preceding phrase
through successive tuples and box wrappers. It buffers each uninterrupted location run, allowing
whitespace between coordinates. A run whose length is indivisible by the tuple size is withheld in
full and counts as one omission in `status.invalidCount`. In aligned runs, each malformed or
inverted tuple is omitted and counted individually. `complete` certifies the parsed location tuples
only. A valid empty response has `complete = 1`. Point mode consumes literal coordinate pairs. For
generated tokens and crop metadata, see [Florence-2](../gpu-raster/florence2.md).

- ByteLevel and split behavior. [Hugging Face Tokenizers components](https://huggingface.co/docs/tokenizers/main/en/components)
- Added-token matching and decode semantics. [Hugging Face Tokenizers 0.23.2 added vocabulary](https://docs.rs/tokenizers/0.23.2/src/tokenizers/tokenizer/added_vocabulary.rs.html), [Hugging Face Tokenizers 0.23.2 pipeline](https://docs.rs/tokenizers/0.23.2/src/tokenizers/tokenizer/mod.rs.html)
- Unicode regex character classes. [Oniguruma regex reference](https://github.com/kkos/oniguruma/blob/master/doc/RE), [ECMAScript character class escapes](https://tc39.es/ecma262/multipage/text-processing.html#sec-compiletocharset)
- Roles, image slots and tile order. [SmolVLM tokenizer configuration](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/tokenizer_config.json), [SmolVLM processor configuration](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/processor_config.json), [Idefics3 image prompt expansion](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/idefics3/processing_idefics3.py)
- Task text, special-token registration and bin centers. [Florence-2-base processor](https://huggingface.co/microsoft/Florence-2-base/blob/main/processing_florence2.py)
