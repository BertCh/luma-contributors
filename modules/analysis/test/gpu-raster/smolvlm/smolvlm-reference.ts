// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {SmolVLMModel} from '../../../src/raster-analysis/smolvlm/smolvlm-parameters';

type Vector = number[];
type Weights = ReadonlyMap<string, Float32Array>;

function dot(first: Readonly<ArrayLike<number>>, second: Readonly<ArrayLike<number>>) {
  let sum = 0;
  for (let channel = 0; channel < first.length; channel++) sum += first[channel] * second[channel];
  return sum;
}

function project(input: Vector, weights: Weights, tensor: string, width: number): Vector {
  const matrix = weights.get(`${tensor}.weight`)!;
  const bias = weights.get(`${tensor}.bias`);
  return Array.from(
    {length: width},
    (_, output) =>
      dot(input, matrix.subarray(output * input.length, (output + 1) * input.length)) +
      (bias?.[output] ?? 0)
  );
}

function normalize(
  input: Vector,
  weights: Weights,
  tensor: string,
  epsilon: number,
  center: boolean
) {
  const scale = weights.get(`${tensor}.weight`)!;
  const shift = weights.get(`${tensor}.bias`);
  const mean = center ? input.reduce((sum, value) => sum + value, 0) / input.length : 0;
  const variance = input.reduce((sum, value) => sum + (value - mean) ** 2, 0) / input.length;
  return input.map(
    (value, channel) =>
      ((value - mean) / Math.sqrt(variance + epsilon)) * scale[channel] + (shift?.[channel] ?? 0)
  );
}

export function referenceAttention(query: Vector, keys: Vector[], values: Vector[]): Vector {
  const logits = keys.map(key => dot(query, key) / Math.sqrt(query.length));
  const maximum = Math.max(...logits);
  const masses = logits.map(logit => Math.exp(logit - maximum));
  const total = masses.reduce((sum, mass) => sum + mass, 0);
  return values[0].map(
    (_, channel) =>
      values.reduce((sum, value, position) => sum + value[channel] * masses[position], 0) / total
  );
}

export function referenceRotate(input: Vector, position: number, theta: number): Vector {
  const halfWidth = input.length / 2;
  const result = [...input];
  for (let pair = 0; pair < halfWidth; pair++) {
    const angle = position / theta ** (pair / halfWidth);
    const first = input[pair];
    const second = input[pair + halfWidth];
    result[pair] = first * Math.cos(angle) - second * Math.sin(angle);
    result[pair + halfWidth] = first * Math.sin(angle) + second * Math.cos(angle);
  }
  return result;
}

export function referenceShuffle(rows: Vector[], side: number, scaleFactor: number): Vector[] {
  const blocks: Vector[] = [];
  for (let top = 0; top < side; top += scaleFactor) {
    for (let left = 0; left < side; left += scaleFactor) {
      const block: Vector = [];
      for (let row = top; row < top + scaleFactor; row++) {
        for (let column = left; column < left + scaleFactor; column++) {
          block.push(...rows[row * side + column]);
        }
      }
      blocks.push(block);
    }
  }
  return blocks;
}

function residual(input: Vector, delta: Vector): Vector {
  return input.map((value, channel) => value + delta[channel]);
}

function attentionRows(
  queries: Vector[],
  keys: Vector[],
  values: Vector[],
  headWidth: number,
  queryHeadCount: number,
  keyValueHeadCount: number,
  causal: boolean,
  theta?: number
) {
  const groupSize = queryHeadCount / keyValueHeadCount;
  return queries.map((row, position) => {
    const result: Vector = [];
    const end = causal ? position + 1 : keys.length;
    for (let queryHead = 0; queryHead < queryHeadCount; queryHead++) {
      const keyHead = Math.floor(queryHead / groupSize);
      const queryStart = queryHead * headWidth;
      const keyStart = keyHead * headWidth;
      let query = row.slice(queryStart, queryStart + headWidth);
      const allowedKeys = keys.slice(0, end).map(key => key.slice(keyStart, keyStart + headWidth));
      const allowedValues = values
        .slice(0, end)
        .map(value => value.slice(keyStart, keyStart + headWidth));
      if (theta !== undefined) {
        query = referenceRotate(query, position, theta);
        for (const [keyPosition, key] of allowedKeys.entries()) {
          allowedKeys[keyPosition] = referenceRotate(key, keyPosition, theta);
        }
      }
      result.push(...referenceAttention(query, allowedKeys, allowedValues));
    }
    return result;
  });
}

export function referenceVision(
  model: SmolVLMModel,
  weights: Weights,
  pixels: Float32Array,
  observe?: (stage: string, values: Vector) => void
): Vector[] {
  const root = 'model.vision_model';
  const {
    imageSize,
    patchSize,
    visionWidth,
    visionHeadCount,
    visionEpsilon,
    visionIntermediateWidth
  } = model;
  observe?.('pixels', Array.from(pixels));
  const side = imageSize / patchSize;
  const positions = weights.get(`${root}.embeddings.position_embedding.weight`)!;
  let rows: Vector[] = [];
  for (let patchRow = 0; patchRow < side; patchRow++) {
    for (let patchColumn = 0; patchColumn < side; patchColumn++) {
      const flattenedPatch: Vector = [];
      for (let channel = 0; channel < 3; channel++) {
        for (let row = 0; row < patchSize; row++) {
          for (let column = 0; column < patchSize; column++) {
            flattenedPatch.push(
              pixels[
                channel * imageSize ** 2 +
                  (patchRow * patchSize + row) * imageSize +
                  patchColumn * patchSize +
                  column
              ]
            );
          }
        }
      }
      const patch = project(
        flattenedPatch,
        weights,
        `${root}.embeddings.patch_embedding`,
        visionWidth
      );
      const positionStart = rows.length * visionWidth;
      rows.push(patch.map((value, channel) => value + positions[positionStart + channel]));
    }
  }
  const gelu = (value: number) =>
    0.5 * value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)));
  for (let layer = 0; layer < model.visionLayerCount; layer++) {
    const prefix = `${root}.encoder.layers.${layer}`;
    const norm = rows.map(row =>
      normalize(row, weights, `${prefix}.layer_norm1`, visionEpsilon, true)
    );
    const projection = (name: string) =>
      norm.map(row => project(row, weights, `${prefix}.self_attn.${name}`, visionWidth));
    const attention = attentionRows(
      projection('q_proj'),
      projection('k_proj'),
      projection('v_proj'),
      visionWidth / visionHeadCount,
      visionHeadCount,
      visionHeadCount,
      false
    );
    rows = rows.map((row, position) => {
      const attended = residual(
        row,
        project(attention[position], weights, `${prefix}.self_attn.out_proj`, visionWidth)
      );
      const normalized = normalize(attended, weights, `${prefix}.layer_norm2`, visionEpsilon, true);
      const intermediate = project(
        normalized,
        weights,
        `${prefix}.mlp.fc1`,
        visionIntermediateWidth
      ).map(gelu);
      return residual(attended, project(intermediate, weights, `${prefix}.mlp.fc2`, visionWidth));
    });
    observe?.(`layer-${layer}`, rows.flat());
  }
  const normalized = rows.map(row =>
    normalize(row, weights, `${root}.post_layernorm`, visionEpsilon, true)
  );
  const tokens = referenceShuffle(normalized, side, model.scaleFactor).map(row =>
    project(row, weights, 'model.connector.modality_projection.proj', model.textWidth)
  );
  observe?.('connector', tokens.flat());
  return tokens;
}

export function referenceText(
  model: SmolVLMModel,
  weights: Weights,
  embeddings: Vector[],
  observe?: (stage: string, rows: Vector[]) => void
) {
  let rows = embeddings;
  const {
    textWidth,
    queryHeadCount,
    keyValueHeadCount,
    headWidth,
    textEpsilon,
    textIntermediateWidth
  } = model;
  const root = 'model.text_model';
  for (let layer = 0; layer < model.textLayerCount; layer++) {
    const prefix = `${root}.layers.${layer}`;
    const normalized = rows.map(row =>
      normalize(row, weights, `${prefix}.input_layernorm`, textEpsilon, false)
    );
    const projection = (name: string, heads: number) =>
      normalized.map(row =>
        project(row, weights, `${prefix}.self_attn.${name}`, heads * headWidth)
      );
    const attention = attentionRows(
      projection('q_proj', queryHeadCount),
      projection('k_proj', keyValueHeadCount),
      projection('v_proj', keyValueHeadCount),
      headWidth,
      queryHeadCount,
      keyValueHeadCount,
      true,
      model.rotaryTheta
    );
    rows = rows.map((row, position) => {
      const attended = residual(
        row,
        project(attention[position], weights, `${prefix}.self_attn.o_proj`, textWidth)
      );
      const feed = normalize(
        attended,
        weights,
        `${prefix}.post_attention_layernorm`,
        textEpsilon,
        false
      );
      const gate = project(feed, weights, `${prefix}.mlp.gate_proj`, textIntermediateWidth);
      const up = project(feed, weights, `${prefix}.mlp.up_proj`, textIntermediateWidth);
      const intermediate = gate.map(
        (value, channel) => (value * up[channel]) / (1 + Math.exp(-value))
      );
      return residual(
        attended,
        project(intermediate, weights, `${prefix}.mlp.down_proj`, textWidth)
      );
    });
    observe?.(`layer-${layer}`, rows);
  }
  return normalize(rows[rows.length - 1], weights, `${root}.norm`, textEpsilon, false);
}

/** Re-evaluate the entire causal prefix per token, so cache offsets cannot affect the oracle. */
export function referenceGeneration(
  model: SmolVLMModel,
  weights: Weights,
  prompt: Uint32Array,
  images: readonly Float32Array[],
  maximumNewTokens: number,
  observe?: (stage: string, values: Vector) => void
) {
  const visualRows = images.flatMap((image, index) =>
    referenceVision(
      model,
      weights,
      image,
      observe && ((stage, values) => observe(`vision-${index}-${stage}`, values))
    )
  );
  const embedding = weights.get('model.text_model.embed_tokens.weight')!;
  const embeddingRow = (token: number) =>
    Array.from(embedding.subarray(token * model.textWidth, (token + 1) * model.textWidth));
  let imageIndex = 0;
  const embeddings = Array.from(prompt, token =>
    token === model.imageTokenId ? visualRows[imageIndex++] : embeddingRow(token)
  );
  const tokens: number[] = [];
  const margins: number[] = [];
  let ended = false;
  while (tokens.length < maximumNewTokens && !ended) {
    const phase = tokens.length === 0 ? 'prefill' : `decode-${tokens.length}`;
    const last = referenceText(
      model,
      weights,
      embeddings,
      observe &&
        ((stage, rows) =>
          observe(`${phase}-${stage}`, tokens.length === 0 ? rows.flat() : rows[rows.length - 1]))
    );
    const logits = project(last, weights, 'lm_head', model.vocabularySize);
    observe?.(`${phase}-logits`, logits);
    const ranked = Array.from(logits.keys()).sort(
      (first, second) => logits[second] - logits[first] || first - second
    );
    const token = ranked[0];
    tokens.push(token);
    margins.push(logits[token] - logits[ranked[1]]);
    ended = model.endTokenIds.includes(token);
    embeddings.push(embeddingRow(token));
  }
  return {tokens, margins, ended};
}
