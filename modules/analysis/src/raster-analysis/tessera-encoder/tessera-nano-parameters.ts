// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

// The temporal bin determines the attention workgroup's maximum number of keys.
export const TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH = 256;
// Bound the per-pixel raw selection walk while retaining the 256-token subsampling path.
export const TESSERA_NANO_MAXIMUM_OBSERVATIONS = 512;
// Bound the largest activation scratch binding (27 MiB at 256 tokens and 432 channels).
export const TESSERA_NANO_MAXIMUM_PIXEL_COUNT = 64;
export const TESSERA_NANO_EMBEDDING_DIMENSIONS = 128;
export const TESSERA_NANO_PREFIX_DIMENSIONS = Object.freeze([16, 32, 64, 128] as const);

/** @internal Checkpoint architecture shared by the layout and the kernels. */
export const TESSERA_NANO_MODEL = Object.freeze({
  width: 144,
  headCount: 4,
  headWidth: 36,
  layerCount: 2,
  feedForwardWidth: 384,
  fusionInputWidth: 288,
  fusionHiddenWidth: 576
});

export type TesseraNanoWeightTensor = {
  /** Offset in float32 elements from the start of the weight view. */
  readonly offset: number;
  /** Matrices are row-major [input channels, output channels]. */
  readonly shape: readonly number[];
};

export type TesseraNanoWeightLayout = {
  readonly version: 1;
  readonly qkNorm: boolean;
  readonly elementCount: number;
  readonly tensors: Readonly<Record<string, TesseraNanoWeightTensor>>;
};

/** Describes the flat float32 format used by the Nano checkpoint converter. */
export function getTesseraNanoWeightLayout(qkNorm: boolean = false): TesseraNanoWeightLayout {
  const {width, headWidth, layerCount, feedForwardWidth, fusionInputWidth, fusionHiddenWidth} =
    TESSERA_NANO_MODEL;
  let elementCount = 0;
  const tensors: Record<string, TesseraNanoWeightTensor> = {};
  const add = (name: string, ...shape: number[]) => {
    tensors[name] = Object.freeze({offset: elementCount, shape: Object.freeze(shape)});
    elementCount += shape.reduce((product, dimension) => product * dimension, 1);
  };
  const addLinear = (name: string, inputWidth: number, outputWidth: number) => {
    add(`${name}.weight`, inputWidth, outputWidth);
    add(`${name}.bias`, outputWidth);
  };
  const addNorm = (name: string, channels: number) => {
    add(`${name}.weight`, channels);
    add(`${name}.bias`, channels);
  };

  for (const [sensor, bandCount] of [
    ['s2', 10],
    ['s1', 2]
  ] as const) {
    addLinear(`${sensor}.embedFirst`, bandCount, width);
    addLinear(`${sensor}.embedSecond`, width, width);
    for (let layer = 0; layer < layerCount; layer++) {
      const name = `${sensor}.layer${layer}`;
      addLinear(`${name}.queryKeyValue`, width, 3 * width);
      if (qkNorm) {
        add(`${name}.queryNorm`, headWidth);
        add(`${name}.keyNorm`, headWidth);
      }
      addLinear(`${name}.attentionOutput`, width, width);
      addLinear(`${name}.expand`, width, feedForwardWidth);
      addLinear(`${name}.contract`, feedForwardWidth, width);
      addNorm(`${name}.attentionNorm`, width);
      addNorm(`${name}.feedForwardNorm`, width);
    }
    addLinear(`${sensor}.pool`, width, 1);
  }
  addLinear('fusion.expand', fusionInputWidth, fusionHiddenWidth);
  addNorm('fusion.norm', fusionHiddenWidth);
  addLinear('fusion.project', fusionHiddenWidth, TESSERA_NANO_EMBEDDING_DIMENSIONS);

  return Object.freeze({version: 1, qkNorm, elementCount, tensors: Object.freeze(tensors)});
}

/** Validate caller metadata, then use the immutable canonical layout with the same offsets. */
export function captureTesseraNanoWeightLayout(
  id: string,
  layout: TesseraNanoWeightLayout
): TesseraNanoWeightLayout {
  validateRequirement(id, layout?.version === 1, 'weightLayout.version must equal 1');
  const qkNorm = layout.qkNorm;
  validateRequirement(id, typeof qkNorm === 'boolean', 'weightLayout.qkNorm must be a boolean');
  const expected = getTesseraNanoWeightLayout(qkNorm);
  validateRequirement(
    id,
    layout.elementCount === expected.elementCount,
    `weightLayout.elementCount must equal ${expected.elementCount}`
  );
  const tensors = layout.tensors;
  validateRequirement(
    id,
    tensors != null &&
      typeof tensors === 'object' &&
      Object.keys(tensors).length === Object.keys(expected.tensors).length,
    `weightLayout.tensors must contain exactly ${Object.keys(expected.tensors).length} canonical Nano tensors`
  );
  for (const [name, {shape, offset}] of Object.entries(expected.tensors)) {
    const tensor = Object.hasOwn(tensors, name) ? tensors[name] : undefined;
    validateRequirement(
      id,
      tensor?.offset === offset,
      `weightLayout.tensors[${name}].offset must equal ${offset}`
    );
    const actualShape = tensor.shape;
    validateRequirement(
      id,
      Array.isArray(actualShape) &&
        actualShape.length === shape.length &&
        shape.every((dimension, index) => actualShape[index] === dimension),
      `weightLayout.tensors[${name}].shape must equal [${shape.join(', ')}]`
    );
  }
  return expected;
}

/** Maximum padded length that can result from an input stream with this many slots. */
export function getTesseraNanoSequenceCapacity(observationCount: number): number {
  return Math.max(
    1,
    Math.min(TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH, Math.ceil(observationCount / 8) * 8)
  );
}

type ObservationOptions<FloatPort, UintPort> = {
  observationCount: number;
  observations: FloatPort;
  mask?: UintPort;
};

type ConstructionOptions<FloatPort, UintPort> = {
  id?: string;
  pixelCount: number;
  standardize?: boolean;
  sentinel2?: ObservationOptions<FloatPort, UintPort>;
  sentinel1Ascending?: ObservationOptions<FloatPort, UintPort>;
  sentinel1Descending?: ObservationOptions<FloatPort, UintPort>;
  weights: FloatPort;
  weightLayout: TesseraNanoWeightLayout;
  output: {
    vectors: FloatPort;
    validity: UintPort;
    status: {invalidCount: UintPort};
    quantized?: {words: UintPort; scales: FloatPort};
  };
};

/** Snapshot and validate static options shared by the view and named-value constructors. */
export function captureTesseraNanoConfiguration<FloatPort, UintPort>(
  props: ConstructionOptions<FloatPort, UintPort>
) {
  const construction = captureConstructionFields(props, [
    'id',
    'pixelCount',
    'standardize',
    'sentinel2',
    'sentinel1Ascending',
    'sentinel1Descending',
    'weights',
    'weightLayout',
    'output'
  ]);
  const id = construction.id ?? 'tessera-nano-encoder';
  validateCapacity(id, 'pixelCount', construction.pixelCount, 0, TESSERA_NANO_MAXIMUM_PIXEL_COUNT);
  validateRequirement(
    id,
    construction.standardize === undefined || typeof construction.standardize === 'boolean',
    'standardize must be a boolean when supplied'
  );
  const sentinel2 = captureObservationOptions(id, 'sentinel2', construction.sentinel2);
  const sentinel1Ascending = captureObservationOptions(
    id,
    'sentinel1Ascending',
    construction.sentinel1Ascending
  );
  const sentinel1Descending = captureObservationOptions(
    id,
    'sentinel1Descending',
    construction.sentinel1Descending
  );
  validateCapacity(
    id,
    'sentinel1Ascending.observationCount + sentinel1Descending.observationCount',
    (sentinel1Ascending?.observationCount ?? 0) + (sentinel1Descending?.observationCount ?? 0),
    0,
    TESSERA_NANO_MAXIMUM_OBSERVATIONS
  );
  const weightLayout = captureTesseraNanoWeightLayout(id, construction.weightLayout);
  const suppliedOutput = construction.output;
  validateRequirement(
    id,
    suppliedOutput != null,
    'output must supply vectors, validity and status'
  );
  const output = captureConstructionFields(suppliedOutput, [
    'vectors',
    'validity',
    'status',
    'quantized'
  ]);
  const status = output.status;
  const statusMessage = 'output.status must supply only invalidCount';
  validateRequirement(
    id,
    status != null && (typeof status === 'object' || typeof status === 'function'),
    statusMessage
  );
  // Look at descriptors on the whole custom prototype chain without evaluating other getters.
  for (
    let owner: object | null = status;
    owner !== null && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const name of Reflect.ownKeys(owner)) {
      if (owner !== status && name === 'constructor') continue;
      validateRequirement(id, name === 'invalidCount', statusMessage);
    }
  }
  validateRequirement(
    id,
    output.quantized !== null,
    'output.quantized must supply words and scales when supplied'
  );
  const quantized =
    output.quantized === undefined
      ? undefined
      : captureConstructionFields(output.quantized, ['words', 'scales']);

  return {
    ...construction,
    id,
    sentinel2,
    sentinel1Ascending,
    sentinel1Descending,
    weightLayout,
    output: {...output, status: captureConstructionFields(status, ['invalidCount']), quantized}
  };
}

function captureObservationOptions<FloatPort, UintPort>(
  id: string,
  name: string,
  stream: ObservationOptions<FloatPort, UintPort> | undefined
) {
  if (stream === undefined) return undefined;
  validateRequirement(
    id,
    stream !== null && typeof stream === 'object',
    `${name} must be a stream when supplied`
  );
  const snapshot = captureConstructionFields(stream, ['observationCount', 'observations', 'mask']);
  validateCapacity(
    id,
    `${name}.observationCount`,
    snapshot.observationCount,
    1,
    TESSERA_NANO_MAXIMUM_OBSERVATIONS
  );
  return snapshot;
}
