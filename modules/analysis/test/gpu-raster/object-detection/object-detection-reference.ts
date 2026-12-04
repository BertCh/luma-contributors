// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  ImageObjectDetectionTopology,
  ImageObjectDetectionWeightLayout
} from '../../../src/raster-analysis/object-detection/object-detection-parameters';

type Matrix = number[][];

export const TEST_DETECTION_TOPOLOGY = {
  inputSize: 8,
  patchSize: 2,
  backboneWidth: 4,
  backboneHeads: 2,
  featureStages: [1, 2, 3, 4],
  globalBlocks: [1],
  hiddenWidth: 8,
  selfAttentionHeads: 2,
  crossAttentionHeads: 2,
  decoderLayers: 2,
  feedForwardWidth: 16,
  queryCount: 3
} as const satisfies ImageObjectDetectionTopology;

export function getTestDetectionWeights(layout: ImageObjectDetectionWeightLayout): Float32Array[] {
  const buffers = layout.bufferLengths.map(length => new Float32Array(length));
  let generator = 88675123;
  for (const [name, {buffer, offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    for (let index = 0; index < length; index++) {
      generator = (Math.imul(generator, 1664525) + 1013904223) >>> 0;
      let value = ((generator / 2 ** 32) * 2 - 1) * 0.24;
      if (/\.gamma$|\.norm\d?\.weight$|\.bn\.weight$|enc_output_norm\.0\.weight$/.test(name))
        value += 1;
      if (name === 'class_embed.weight') value *= 0.25;
      if (name === 'class_embed.bias') value = [1.1, 0.8, -0.8][index];
      buffers[buffer][offset + index] = value;
    }
  }
  return buffers;
}

export function getTestDetectionImage(): [number[], number[], number[]] {
  const channel = (seed: number) =>
    Array.from(
      {length: TEST_DETECTION_TOPOLOGY.inputSize ** 2},
      (_, pixel) => ((pixel * (3 + seed) + 2 * seed) % 17) / 17
    );
  return [channel(0), channel(1), channel(2)];
}

function add(first: Matrix, second: Matrix): Matrix {
  return first.map((row, index) => row.map((value, channel) => value + second[index][channel]));
}

function softmax(values: number[]): number[] {
  const maximum = Math.max(...values);
  const shifted = values.map(value => Math.exp(value - maximum));
  const total = shifted.reduce((sum, value) => sum + value, 0);
  return shifted.map(value => value / total);
}

function attention(query: Matrix, key: Matrix, values: Matrix, heads: number): Matrix {
  const headWidth = query[0].length / heads;
  return query.map(queryRow =>
    Array.from({length: heads}, (_, head) => {
      const start = head * headWidth;
      const weights = softmax(
        key.map(
          keyRow =>
            queryRow
              .slice(start, start + headWidth)
              .reduce((sum, value, lane) => sum + value * keyRow[start + lane], 0) /
            Math.sqrt(headWidth)
        )
      );
      return Array.from({length: headWidth}, (_, lane) =>
        values.reduce((sum, row, keyIndex) => sum + weights[keyIndex] * row[start + lane], 0)
      );
    }).flat()
  );
}

function gelu(value: number): number {
  // Integrate the normal density directly. Tiny fixture preactivations are well within this range.
  const subdivisions = 128;
  const step = value / subdivisions;
  let integral = (1 + Math.exp(-(value ** 2) / 2)) / 2;
  for (let index = 1; index < subdivisions; index++) {
    integral += Math.exp(-((step * index) ** 2) / 2);
  }
  return value * (0.5 + (step * integral) / Math.sqrt(2 * Math.PI));
}

function reparameterize([centerX, centerY, width, height]: number[], delta: number[]): number[] {
  return [
    centerX + width * delta[0],
    centerY + height * delta[1],
    width * Math.exp(delta[2]),
    height * Math.exp(delta[3])
  ];
}

export function deformableAttentionOnCPU(
  value: Matrix,
  gridSize: number,
  references: Matrix,
  offsets: Matrix,
  logits: Matrix,
  headCount: number
): Matrix {
  const channelWidth = value[0].length;
  const headWidth = channelWidth / headCount;
  return references.map(([centerX, centerY, width, height], query) =>
    Array.from({length: channelWidth}, (_, channel) => {
      const head = Math.floor(channel / headWidth);
      const probabilities = softmax(logits[query].slice(2 * head, 2 * head + 2));
      return probabilities.reduce((result, probability, tap) => {
        const x = (centerX + (offsets[query][4 * head + 2 * tap] * width) / 4) * gridSize - 0.5;
        const y =
          (centerY + (offsets[query][4 * head + 2 * tap + 1] * height) / 4) * gridSize - 0.5;
        // A direct sum of the tensor-product tent basis over the image. Out-of-bounds basis
        // centres are absent, so this independently implements zero extension.
        const interpolated = value.reduce(
          (sum, row, pixel) =>
            sum +
            row[channel] *
              Math.max(0, 1 - Math.abs((pixel % gridSize) - x)) *
              Math.max(0, 1 - Math.abs(Math.floor(pixel / gridSize) - y)),
          0
        );
        return result + probability * interpolated;
      }, 0);
    })
  );
}

export function detectObjectsOnCPU(options: {
  topology: ImageObjectDetectionTopology;
  layout: ImageObjectDetectionWeightLayout;
  weights: Float32Array[];
  image: readonly number[][];
  classCount: number;
  affine: readonly number[];
  pixelInterpretation: 'area' | 'point';
  threshold: number;
}) {
  const {topology, layout, weights, image, affine, pixelInterpretation, threshold, classCount} =
    options;
  const {backboneWidth, patchSize, inputSize, hiddenWidth, featureStages} = topology;
  const side = inputSize / patchSize;
  const windowSide = side / 2;
  const patchCount = side ** 2;
  const rowNumbers = Array.from({length: patchCount}, (_, row) => row);
  const tensor = (name: string) => {
    const {buffer, offset, shape} = layout.tensors[name];
    return Array.from(
      weights[buffer].subarray(offset, offset + shape.reduce((product, axis) => product * axis, 1))
    );
  };
  const affineLayer = (input: Matrix, name: string, outputWidth: number, bias = true) => {
    const elements = tensor(`${name}.weight`);
    const shift = bias ? tensor(`${name}.bias`) : new Array<number>(outputWidth).fill(0);
    return input.map(row =>
      shift.map((value, channel) =>
        row.reduce(
          (result, element, inner) => result + element * elements[inner * outputWidth + channel],
          value
        )
      )
    );
  };
  const normalize = (input: Matrix, name: string, epsilon: number): Matrix => {
    const gain = tensor(`${name}.weight`);
    const shift = tensor(`${name}.bias`);
    return input.map(row => {
      const mean = row.reduce((sum, value) => sum + value, 0) / row.length;
      const variance = row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / row.length;
      return row.map(
        (value, channel) =>
          ((value - mean) * gain[channel]) / Math.sqrt(variance + epsilon) + shift[channel]
      );
    });
  };
  const activate = (matrix: Matrix, fn: (value: number) => number) =>
    matrix.map(row => row.map(fn));
  const relu = (value: number) => Math.max(0, value);
  const silu = (value: number) => value / (1 + Math.exp(-value));
  const patches = rowNumbers.map(patch =>
    image.flatMap((band, channel) =>
      Array.from({length: patchSize ** 2}, (_, within) => {
        const row = Math.floor(patch / side) * patchSize + Math.floor(within / patchSize);
        const column = (patch % side) * patchSize + (within % patchSize);
        return (
          (band[row * inputSize + column] - [0.485, 0.456, 0.406][channel]) /
          [0.229, 0.224, 0.225][channel]
        );
      })
    )
  );
  const positions = tensor('backbone.pos_embed');
  const positioned = [
    tensor('backbone.cls_token'),
    ...affineLayer(patches, 'backbone.patch_embed.proj', backboneWidth)
  ].map((row, index) =>
    row.map((value, channel) => value + positions[index * backboneWidth + channel])
  );
  const windows = Array.from({length: 4}, (_, window) => [
    0,
    ...rowNumbers
      .filter(
        patch =>
          Math.floor(Math.floor(patch / side) / windowSide) * 2 +
            Math.floor((patch % side) / windowSide) ===
          window
      )
      .map(patch => patch + 1)
  ]);
  let state = windows.map(window => window.map(token => positioned[token]));
  const features: Matrix = rowNumbers.map(() => []);
  for (let block = 0; block < featureStages[featureStages.length - 1]; block++) {
    const prefix = `backbone.blocks.${block}`;
    const compute = (sequence: Matrix): Matrix => {
      const projected = affineLayer(
        normalize(sequence, `${prefix}.norm1`, 1e-6),
        `${prefix}.attn.qkv`,
        3 * backboneWidth
      );
      const tensors = [0, 1, 2].map(part =>
        projected.map(row => row.slice(part * backboneWidth, (part + 1) * backboneWidth))
      );
      const attended = attention(tensors[0], tensors[1], tensors[2], topology.backboneHeads);
      const scaleAttention = tensor(`${prefix}.ls1.gamma`);
      const postAttention = add(
        sequence,
        affineLayer(attended, `${prefix}.attn.proj`, backboneWidth).map(row =>
          row.map((value, channel) => value * scaleAttention[channel])
        )
      );
      const expanded = activate(
        affineLayer(
          normalize(postAttention, `${prefix}.norm2`, 1e-6),
          `${prefix}.mlp.fc1`,
          4 * backboneWidth
        ),
        gelu
      );
      const scaleFeedForward = tensor(`${prefix}.ls2.gamma`);
      return add(
        postAttention,
        affineLayer(expanded, `${prefix}.mlp.fc2`, backboneWidth).map(row =>
          row.map((value, channel) => value * scaleFeedForward[channel])
        )
      );
    };
    if ((topology.globalBlocks as readonly number[]).includes(block)) {
      const length = windows[0].length;
      const full = compute(state.flat());
      state = windows.map((_, window) => full.slice(window * length, (window + 1) * length));
    } else {
      state = state.map(compute);
    }
    if ((featureStages as readonly number[]).includes(block + 1)) {
      for (const [window, sequence] of state.entries()) {
        const normalized = normalize(sequence, 'backbone.norm', 1e-6);
        windows[window]
          .slice(1)
          .forEach((token, index) => features[token - 1].push(...normalized[index + 1]));
      }
    }
  }

  const pointwise = (name: string, input: Matrix) =>
    activate(
      normalize(affineLayer(input, `${name}.conv`, hiddenWidth, false), `${name}.bn`, 1e-6),
      silu
    );
  const halfWidth = hiddenWidth / 2;
  const spatial = (name: string, input: Matrix) => {
    const kernel = tensor(`${name}.conv.weight`);
    const output = rowNumbers.map(pixel =>
      Array.from({length: halfWidth}, (_, channel) =>
        input.reduce((sum, row, sourcePixel) => {
          const rowOffset = Math.floor(sourcePixel / side) - Math.floor(pixel / side);
          const columnOffset = (sourcePixel % side) - (pixel % side);
          if (Math.abs(rowOffset) > 1 || Math.abs(columnOffset) > 1) return sum;
          return row.reduce(
            (accumulator, value, sourceChannel) =>
              accumulator +
              value *
                kernel[
                  (channel * halfWidth + sourceChannel) * 9 + (rowOffset + 1) * 3 + columnOffset + 1
                ],
            sum
          );
        }, 0)
      )
    );
    return activate(normalize(output, `${name}.bn`, 1e-6), silu);
  };
  const split = pointwise('projector.cv1', features);
  const parts = [split.map(row => row.slice(0, halfWidth)), split.map(row => row.slice(halfWidth))];
  for (let block = 0; block < 3; block++) {
    const name = `projector.m.${block}`;
    parts.push(spatial(`${name}.cv2`, spatial(`${name}.cv1`, parts[parts.length - 1])));
  }
  const memory = normalize(
    pointwise(
      'projector.cv2',
      rowNumbers.map(row => parts.flatMap(part => part[row]))
    ),
    'projector.norm',
    1e-6
  );

  const boxHead = (name: string, input: Matrix) => {
    const first = activate(affineLayer(input, `${name}.layers.0`, hiddenWidth), relu);
    const second = activate(affineLayer(first, `${name}.layers.1`, hiddenWidth), relu);
    return affineLayer(second, `${name}.layers.2`, 4);
  };
  const proposalFeatures = normalize(
    affineLayer(memory, 'transformer.enc_output.0', hiddenWidth),
    'transformer.enc_output_norm.0',
    1e-5
  );
  const rank = affineLayer(proposalFeatures, 'transformer.enc_out_class_embed.0', classCount).map(
    row => Math.max(...row)
  );
  const selected = [...rowNumbers]
    .sort((first, second) => rank[second] - rank[first])
    .slice(0, topology.queryCount);
  const proposalDeltas = boxHead(
    'transformer.enc_out_bbox_embed.0',
    selected.map(row => proposalFeatures[row])
  );
  const learned = tensor('refpoint_embed.weight');
  const references = selected.map((pixel, index) =>
    reparameterize(
      reparameterize(
        [((pixel % side) + 0.5) / side, (Math.floor(pixel / side) + 0.5) / side, 0.05, 0.05],
        proposalDeltas[index]
      ),
      learned.slice(index * 4, (index + 1) * 4)
    )
  );
  const sine = references.map(([x, y, width, height]) =>
    [y, x, width, height].flatMap(value =>
      Array.from({length: hiddenWidth / 4}, (_, index) => {
        const theta = (value * 2 * Math.PI) / 10000 ** ((4 * index) / hiddenWidth);
        return [Math.sin(theta), Math.cos(theta)];
      }).flat()
    )
  );
  const position = affineLayer(
    activate(affineLayer(sine, 'transformer.decoder.ref_point_head.layers.0', hiddenWidth), relu),
    'transformer.decoder.ref_point_head.layers.1',
    hiddenWidth
  );
  const learnedQueries = tensor('query_feat.weight');
  let queries = references.map((_, index) =>
    learnedQueries.slice(index * hiddenWidth, (index + 1) * hiddenWidth)
  );
  for (let layer = 0; layer < topology.decoderLayers; layer++) {
    const prefix = `transformer.decoder.layers.${layer}`;
    const positionedQueries = add(queries, position);
    const attended = attention(
      affineLayer(positionedQueries, `${prefix}.self_attn.query`, hiddenWidth),
      affineLayer(positionedQueries, `${prefix}.self_attn.key`, hiddenWidth),
      affineLayer(queries, `${prefix}.self_attn.value`, hiddenWidth),
      topology.selfAttentionHeads
    );
    queries = normalize(
      add(queries, affineLayer(attended, `${prefix}.self_attn.out_proj`, hiddenWidth)),
      `${prefix}.norm1`,
      1e-5
    );
    const crossQuery = add(queries, position);
    const cross = deformableAttentionOnCPU(
      affineLayer(memory, `${prefix}.cross_attn.value_proj`, hiddenWidth),
      side,
      references,
      affineLayer(
        crossQuery,
        `${prefix}.cross_attn.sampling_offsets`,
        4 * topology.crossAttentionHeads
      ),
      affineLayer(
        crossQuery,
        `${prefix}.cross_attn.attention_weights`,
        2 * topology.crossAttentionHeads
      ),
      topology.crossAttentionHeads
    );
    queries = normalize(
      add(queries, affineLayer(cross, `${prefix}.cross_attn.output_proj`, hiddenWidth)),
      `${prefix}.norm2`,
      1e-5
    );
    const widened = activate(
      affineLayer(queries, `${prefix}.linear1`, topology.feedForwardWidth),
      relu
    );
    queries = normalize(
      add(queries, affineLayer(widened, `${prefix}.linear2`, hiddenWidth)),
      `${prefix}.norm3`,
      1e-5
    );
  }
  const final = normalize(queries, 'transformer.decoder.norm', 1e-5);
  const deltas = boxHead('bbox_embed', final);
  const logits = affineLayer(final, 'class_embed', classCount);
  return selectDetectionsOnCPU(
    references.map((reference, index) => reparameterize(reference, deltas[index])),
    logits,
    inputSize,
    affine,
    pixelInterpretation,
    threshold
  );
}

export function selectDetectionsOnCPU(
  boxes: Matrix,
  logits: Matrix,
  size: number,
  [columnX, rowX, originX, columnY, rowY, originY]: readonly number[],
  pixelInterpretation: 'area' | 'point',
  threshold: number
) {
  const round = Math.fround;
  const packedThreshold = round(threshold);
  const packedAffine = [columnX, rowX, originX, columnY, rowY, originY].map(round);
  const [columnScaleX, rowScaleX, offsetX, columnScaleY, rowScaleY, offsetY] = packedAffine;
  const determinant = round(round(columnScaleX * rowScaleY) - round(rowScaleX * columnScaleY));
  if (
    !packedAffine.every(Number.isFinite) ||
    !Number.isFinite(determinant) ||
    determinant === 0 ||
    !(packedThreshold >= 0 && packedThreshold <= 1)
  )
    return {detections: [], invalidCount: 0};

  const originShift = pixelInterpretation === 'point' ? 0.5 : 0;
  const clip = (coordinate: number) => Math.min(1, Math.max(0, coordinate));
  let invalidCount = 0;
  const packedLogits = logits.map(row => row.map(round));
  const usableLogits = packedLogits.map(row => row.every(Number.isFinite));
  const boundsByQuery = boxes.map((box, queryId) => {
    const values = box.map(round);
    const [centerX, centerY, width, height] = values;
    if (!usableLogits[queryId] || !values.every(Number.isFinite) || width <= 0 || height <= 0) {
      invalidCount++;
      return undefined;
    }
    const left = clip(round(centerX - round(width / 2)));
    const right = clip(round(centerX + round(width / 2)));
    const top = clip(round(centerY - round(height / 2)));
    const bottom = clip(round(centerY + round(height / 2)));
    if (left >= right || top >= bottom) return undefined;
    const pixelBox = [left, top, right, bottom].map(edge => round(edge * size));
    const [pixelLeft, pixelTop, pixelRight, pixelBottom] = pixelBox;
    const columns = [round(pixelLeft - originShift), round(pixelRight - originShift)];
    const rows = [round(pixelTop - originShift), round(pixelBottom - originShift)];
    // Enumerate all four corners independently of the shader's interval extrema.
    const corners = columns.flatMap(column =>
      rows.map(row => [
        round(round(offsetX + round(columnScaleX * column)) + round(rowScaleX * row)),
        round(round(offsetY + round(columnScaleY * column)) + round(rowScaleY * row))
      ])
    );
    const horizontal = corners.map(corner => corner[0]);
    const vertical = corners.map(corner => corner[1]);
    const bounds = [
      Math.min(...horizontal),
      Math.min(...vertical),
      Math.max(...horizontal),
      Math.max(...vertical)
    ];
    if (!bounds.every(Number.isFinite) || bounds[0] >= bounds[2] || bounds[1] >= bounds[3]) {
      invalidCount++;
      return undefined;
    }
    return {bounds, pixelBox};
  });
  const ranked = packedLogits.flatMap((row, queryId) =>
    usableLogits[queryId]
      ? row.map((logit, classId) => {
          // Sigmoid saturates at the float32 boundary. Sort its observable score and break ties by ID.
          const tail = round(Math.exp(-Math.abs(logit)));
          return {queryId, classId, score: round((logit >= 0 ? 1 : tail) / round(1 + tail))};
        })
      : []
  );
  ranked.sort(
    (first, second) =>
      second.score - first.score || first.queryId - second.queryId || first.classId - second.classId
  );
  const detections = ranked.slice(0, boxes.length).flatMap(detection => {
    const coordinates = boundsByQuery[detection.queryId];
    return coordinates && detection.score > packedThreshold ? [{...detection, ...coordinates}] : [];
  });
  return {detections, invalidCount};
}

// Its normalized right edge is 2^-35. Both shifted X coordinates round to -0.5.
export const THIN_POINT_DETECTION_FIXTURE = {
  size: 384,
  rawBoxes: [[-(2 ** -11) + 2 ** -35, 0.5, 2 ** -10, 0.5]],
  identityAffine: [1, 0, 0, 0, 1, 0] as const,
  rotatedAffine: [2, 1, 10, 1, -2, 20] as const,
  pixelBox: [0, 96, 3 * 2 ** -28, 288],
  worldBox: [104.5, -555.5, 296.5, -171.5]
};

// Original tile (2, 1) and translated affine from TinyCLIP's grounding fixture.
// Query 2 crosses the left edge, query 1 is entirely outside, and query 2 ranks twice.
export const DETECTOR_GROUNDING_FIXTURE = {
  size: 4,
  affine: [2, 1, 500005, 1, -3, 1999999] as const,
  rawBoxes: [
    [0.625, 0.25, 0.25, 0.5],
    [2, 0.25, 0.25, 0.5],
    [0, 0.25, 0.5, 0.5],
    [0.5, 0.75, 0.5, 0.5],
    [0.5, 0.5, 0.25, 0.25],
    [0.5, 0.5, 0.25, 0.25]
  ],
  logits: [
    [0, 3],
    [8, -8],
    [5, 2],
    [1, -8],
    [0, -8],
    [-8, -8]
  ],
  capacity: 3,
  leftBox: [0, 0, 1, 2],
  rightBox: [2, 0, 3, 2],
  leftWorld: [500005, 1999993, 500009, 2000000],
  rightWorld: [500009, 1999995, 500013, 2000002]
};

export const DEFORMABLE_FIXTURE = {
  values: [
    [1, 11, 2, 22],
    [3, 13, 4, 24],
    [5, 15, 6, 26],
    [7, 17, 8, 28]
  ],
  references: [[0.25, 0.5, 1, 1]],
  offsets: [[0, 0, 2, 0, -1, 0, -3, 0]],
  logits: [[0, Math.log(3), 0, 0]],
  expected: [4.5, 14.5, 1, 6]
};
