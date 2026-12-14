// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUImageFeatureMatchLightGlueOutput} from '../../../src/raster-analysis/image-feature-match-lightglue/gpu-image-feature-match-lightglue';
import {
  ALIKED_WEIGHTS,
  LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH,
  LIGHTGLUE_ASSIGNMENT_WEIGHTS,
  LIGHTGLUE_LAYER_WEIGHTS,
  LIGHTGLUE_PROJECTION_WEIGHTS,
  type WeightLayout
} from '../../../src/raster-analysis/image-feature-match-lightglue/image-feature-match-lightglue-parameters';
import type {GPUImageFeatureMatchLightGlueWeightValues} from '../../../src/raster-analysis/image-feature-match-lightglue/lightglue-safetensors';

type OutputView = <Format extends 'float32' | 'uint32'>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

export function band(values: GraphDataView<'float32'>, validity?: GraphDataView<'uint32'>) {
  return {
    id: values.buffer.id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values},
    validity
  };
}

export function outputViews(
  view: OutputView,
  capacity: number,
  matchCapacity = capacity
): GPUImageFeatureMatchLightGlueOutput {
  const scalar = (name: string) => view(name, 'uint32', 1);
  function counts(name: string) {
    return {
      count: scalar(`${name}.count`),
      requiredCount: scalar(`${name}.requiredCount`),
      overflow: scalar(`${name}.overflow`)
    };
  }
  function features(name: string) {
    return {
      coordinates: view(`${name}.coordinates`, 'float32', capacity * 2),
      scores: view(`${name}.scores`, 'float32', capacity),
      descriptors: view(`${name}.descriptors`, 'float32', capacity * 128),
      validity: view(`${name}.validity`, 'uint32', capacity),
      status: {...counts(name), invalidCount: scalar(`${name}.invalidCount`)}
    };
  }
  return {
    first: features('first'),
    second: features('second'),
    matches: {
      leftRows: view('matches.leftRows', 'uint32', matchCapacity),
      rightRows: view('matches.rightRows', 'uint32', matchCapacity),
      scores: view('matches.scores', 'float32', matchCapacity),
      status: {
        ...counts('matches'),
        complete: scalar('matches.complete'),
        iterationCount: scalar('matches.iterationCount'),
        converged: scalar('matches.converged'),
        iterationLimitReached: scalar('matches.iterationLimitReached')
      }
    }
  };
}

export function zeroWeights(layers: number): GPUImageFeatureMatchLightGlueWeightValues {
  return {
    aliked: new Float32Array(ALIKED_WEIGHTS.length),
    projection: new Float32Array(LIGHTGLUE_PROJECTION_WEIGHTS.length),
    layers: LIGHTGLUE_LAYER_WEIGHTS.slice(0, layers).map(layout => new Float32Array(layout.length)),
    assignment: new Float32Array(LIGHTGLUE_ASSIGNMENT_LAYER_LENGTH * layers)
  };
}

export function randomWeights(layers: number) {
  const weights = zeroWeights(layers);
  let state = 0x13cf208d;
  function random() {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x100000000 - 0.5;
  }
  function fill(target: Float32Array, layout: WeightLayout) {
    for (const tensor of layout.entries.values()) {
      if (tensor.offset >= target.length) break;
      const norm = tensor.name.includes('ffn.1.weight');
      const scale =
        tensor.name.includes('.offset.b') ||
        (tensor.name.startsWith('desc.offset') && tensor.shape.length === 1)
          ? 0.3
          : tensor.name === 'posenc.Wr.weight'
            ? 6
            : tensor.shape.length > 1
              ? 1.7 / Math.sqrt(tensor.length / tensor.shape[0])
              : 0.08;
      for (let index = 0; index < tensor.length; index++) {
        target[tensor.offset + index] = Number(norm) + random() * scale;
      }
    }
  }
  fill(weights.aliked, ALIKED_WEIGHTS);
  fill(weights.projection, LIGHTGLUE_PROJECTION_WEIGHTS);
  weights.layers.forEach((shard, layer) => fill(shard, LIGHTGLUE_LAYER_WEIGHTS[layer]));
  fill(weights.assignment, LIGHTGLUE_ASSIGNMENT_WEIGHTS);
  return weights;
}

/** Force a flat score map with real ALIKED descriptors and a known one-pair assignment. */
export function getReplayFixtureWeights() {
  const weights = zeroWeights(2);
  weights.aliked.set(randomWeights(1).aliked);
  const detector = ALIKED_WEIGHTS.get('score.c3.w');
  weights.aliked.fill(0, detector.offset, detector.offset + detector.length);
  const confidence = LIGHTGLUE_LAYER_WEIGHTS[0].get('token_confidence.0.token.0.bias');
  weights.layers[0][confidence.offset] = 12;
  return weights;
}

/** Make every score sigmoid(1) and every descriptor sample have only channel zero active. */
export function getFlatScoreFixtureWeights() {
  const weights = zeroWeights(1);
  const inverseSeluScale = 1 / 1.0507009873554805;
  weights.aliked[ALIKED_WEIGHTS.get('block1.conv2.b').offset] = inverseSeluScale;
  weights.aliked[ALIKED_WEIGHTS.get('agg1.w').offset] = inverseSeluScale;
  weights.aliked[ALIKED_WEIGHTS.get('score.in1.w').offset] = inverseSeluScale;
  weights.aliked[ALIKED_WEIGHTS.get('score.c1.w').offset + 4] = inverseSeluScale;
  weights.aliked[ALIKED_WEIGHTS.get('score.c2.w').offset + 4] = inverseSeluScale;
  weights.aliked[ALIKED_WEIGHTS.get('score.c3.w').offset + 4] = 1;
  weights.aliked[ALIKED_WEIGHTS.get('desc.sf.w').offset] = -(2 ** -28);
  weights.aliked[ALIKED_WEIGHTS.get('desc.agg.w').offset] = 1;
  return weights;
}

export function getAdaptiveFixture(early: boolean, maximumIterations = 2) {
  const weights = zeroWeights(maximumIterations);
  weights.projection[LIGHTGLUE_PROJECTION_WEIGHTS.get('input_proj.weight').offset] = 1;
  const confidence = LIGHTGLUE_LAYER_WEIGHTS[0];
  weights.layers[0][confidence.get('token_confidence.0.token.0.weight').offset] = early ? 0 : -12;
  weights.layers[0][confidence.get('token_confidence.0.token.0.bias').offset] = early ? 12 : 0;
  for (let layer = 0; layer < maximumIterations; layer++) {
    const name = `log_assignment.${layer}`;
    weights.assignment[LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(`${name}.final_proj.weight`).offset] = 16;
    weights.assignment[LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(`${name}.matchability.weight`).offset] =
      layer === 0 ? 12 : 0;
    weights.assignment[LIGHTGLUE_ASSIGNMENT_WEIGHTS.get(`${name}.matchability.bias`).offset] =
      layer === 0 ? 0 : 8;
  }
  function features(values: number[]) {
    const descriptors = new Float32Array(values.length * 128);
    values.forEach((value, index) => {
      descriptors[index * 128] = value;
    });
    return {
      width: 9,
      height: 9,
      descriptors,
      coordinates: new Float32Array(values.flatMap((_, index) => [2 + index, 3])),
      validity: new Uint32Array(values.length).fill(1)
    };
  }
  const first = features([-1, 0.25, 1]);
  const second = features([1, -1, 0.25]);
  return {weights, first, second};
}

export function texturedPlane(width: number, height: number, phase: number) {
  return Float32Array.from({length: width * height}, (_, index) => {
    const x = index % width;
    const y = Math.floor(index / width);
    return (
      0.5 +
      0.18 * Math.sin(x * 0.63 + y * 0.39 + phase) +
      0.15 * Math.cos(x * 0.21 - y * 0.82 + phase) +
      0.13 * Math.sin(x * y * 0.13 + phase)
    );
  });
}

export function homographyImage(size: number) {
  const image = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const texture =
        Math.sin(x * 0.19 + y * 0.32) + Math.sin(x * 0.47 - y * 0.29) + Math.cos(x * y * 0.011);
      const tileX = Math.floor(x / 8);
      const tileY = Math.floor(y / 7);
      const hashed = Math.imul(tileX + 15 * tileY + 1, 0x45d9f3b) >>> 0;
      image[y * size + x] = 0.5 + 0.07 * texture + ((hashed >>> 22) / 1023 - 0.5) * 0.47;
    }
  }
  // Nonzero projective term in the homogeneous denominator. Invert analytically.
  const horizontalShift = 4;
  const verticalShift = -3;
  const perspective = 0.00055;
  const project = (x: number, y: number) => [
    (x + horizontalShift) / (1 + perspective * x),
    (y + verticalShift) / (1 + perspective * x)
  ];
  const warped = Float32Array.from(image, (_, index) => {
    const x = index % size;
    const y = Math.floor(index / size);
    const sourceX = (x - horizontalShift) / (1 - perspective * x);
    const sourceY = y * (1 + perspective * sourceX) - verticalShift;
    const left = Math.floor(sourceX);
    const top = Math.floor(sourceY);
    const dx = sourceX - left;
    const dy = sourceY - top;
    const at = (column: number, row: number) =>
      column >= 0 && column < size && row >= 0 && row < size ? image[row * size + column] : 0.5;
    return (
      (1 - dy) * ((1 - dx) * at(left, top) + dx * at(left + 1, top)) +
      dy * ((1 - dx) * at(left, top + 1) + dx * at(left + 1, top + 1))
    );
  });
  return {image, warped, project};
}
