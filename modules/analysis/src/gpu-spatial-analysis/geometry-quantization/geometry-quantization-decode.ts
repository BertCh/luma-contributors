// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {DECODE_VERSIONED_STREAM_WGSL} from './geometry-quantization-kernels';
import {
  GEOMETRY_QUANTIZATION_EXTENT_WORDS,
  getGeometryQuantizationVarintByteLimit,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX
} from './geometry-quantization-parameters';

const DECODE_STATUS_FIELDS = ['invalidCount', 'complete'] as const;

export type GPUGeometryQuantizationDecodeStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof DECODE_STATUS_FIELDS)[number]>
>;

export type GPUGeometryQuantizationDecodeOutput = {
  /** Decoded positions. Positions of invalid features and unused capacity are unspecified. */
  positions: GraphDataView<'float32x2'>;
  /** One row per feature, set only after its complete stream passes validation. */
  validity: GraphDataView<'uint32'>;
  /** Feature rows in stream table order, including invalid rows. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Counts invalid or absent payloads. complete certifies that every feature was decoded. */
  status: GPUGeometryQuantizationDecodeStatus;
};

export type GPUGeometryQuantizationDecodeProps = {
  mode: 'decode';
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Bits per axis of the saved level. */
  bits: number;
  /** Original feature-to-part offsets from the encoding. */
  featureOffsets: GraphDataView<'uint32'>;
  /** Decoded vertex offsets saved with the level, including its terminal entry. */
  partOffsets: GraphDataView<'uint32'>;
  wordOffsets: GraphDataView<'uint32'>;
  byteCounts: GraphDataView<'uint32'>;
  /** Untagged legacy or version 2 coverage streams. The decoder reads the version from the payload. */
  words: GraphDataView<'uint32'>;
  /** First four words are the saved float32 extent. Any saved tolerances are ignored. */
  parameters: GraphDataView<'float32'>;
  output: GPUGeometryQuantizationDecodeOutput;
};

/** Constructor preflight shared by round-trip and decode-only paths. @internal */
export function validateCodecDestinations(
  id: string,
  outputs: Readonly<Record<string, GraphDataView>>,
  inputs: Readonly<Record<string, GraphDataView>>
): void {
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const writableBuffers = new Map<unknown, string>();
  for (const [name, view] of Object.entries(outputs)) {
    const buffer = getGraphViewBufferIdentity(view);
    const previous = writableBuffers.get(buffer);
    validateRequirement(
      id,
      previous === undefined,
      `${name} must use a separate buffer from ${previous}`
    );
    writableBuffers.set(buffer, name);
  }
  validateWritableImportHandles(id, outputs, inputs);
}

export function captureGeometryQuantizationDecode(input: GPUGeometryQuantizationDecodeProps) {
  const captured = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'bits',
    'featureOffsets',
    'partOffsets',
    'wordOffsets',
    'byteCounts',
    'words',
    'parameters',
    'output'
  ]);
  const {
    id = 'geometry-quantization',
    bits,
    featureOffsets,
    partOffsets,
    wordOffsets,
    byteCounts,
    words,
    parameters,
    output
  } = captured;
  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output must be a destination record'
  );
  const copiedOutput = captureConstructionFields(output, [
    'positions',
    'validity',
    'sourceFeatureRows',
    'status'
  ]);
  validateRequirement(
    id,
    copiedOutput.status !== null && typeof copiedOutput.status === 'object',
    'output.status must be a destination record'
  );
  const status = captureWritableStatusFields(id, copiedOutput.status, DECODE_STATUS_FIELDS);
  const inputs = {featureOffsets, partOffsets, wordOffsets, byteCounts, words, parameters};
  for (const [name, view] of Object.entries(inputs)) {
    validateSinglePackedView(view, [name === 'parameters' ? 'float32' : 'uint32'], `${id} ${name}`);
  }
  validateCapacity(id, 'bits', bits, 1, GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS);
  validateCapacity(
    id,
    'partOffsets rows',
    partOffsets.length,
    2,
    GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES + 1
  );
  validateCapacity(id, 'featureOffsets rows', featureOffsets.length, 2, partOffsets.length);
  validateCapacity(id, 'words rows', words.length, 1);
  validateCapacity(
    id,
    'parameters rows',
    parameters.length,
    GEOMETRY_QUANTIZATION_EXTENT_WORDS,
    GEOMETRY_QUANTIZATION_EXTENT_WORDS + GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS
  );
  const featureCount = featureOffsets.length - 1;
  validateViewLength(id, 'wordOffsets', wordOffsets, featureCount + 1);
  validateViewLength(id, 'byteCounts', byteCounts, featureCount);
  const outputs = {
    'output.positions': copiedOutput.positions,
    'output.validity': copiedOutput.validity,
    'output.sourceFeatureRows': copiedOutput.sourceFeatureRows,
    'output.status.invalidCount': status.invalidCount,
    'output.status.complete': status.complete
  };
  validateSinglePackedView(copiedOutput.positions, ['float32x2'], `${id} output.positions`);
  validateCapacity(id, 'output.positions rows', copiedOutput.positions.length, 1);
  for (const [name, view] of [
    ['output.validity', copiedOutput.validity],
    ['output.sourceFeatureRows', copiedOutput.sourceFeatureRows],
    ['output.status.invalidCount', status.invalidCount],
    ['output.status.complete', status.complete]
  ] as const) {
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    validateViewLength(id, name, view, name.startsWith('output.status.') ? 1 : featureCount);
  }
  validateCodecDestinations(id, outputs, inputs);
  return {
    props: Object.freeze({
      ...captured,
      id,
      mode: 'decode' as const,
      output: Object.freeze({...copiedOutput, status})
    }),
    views: Object.freeze({...inputs, ...outputs})
  };
}

export const GEOMETRY_QUANTIZATION_DECODE_NODE_COUNT = 4;

export function getGeometryQuantizationDecodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUGeometryQuantizationDecodeProps
): readonly GPUCommandNode<Parameters>[] {
  const {featureOffsets, partOffsets, wordOffsets, byteCounts, words, parameters, output} = props;
  const featureCount = featureOffsets.length - 1;
  const partCount = partOffsets.length - 1;
  const state = createTransientView(graph, `${id}-decode-state`, 'uint32', featureCount + 2);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const atomicState = getWGSLKernelBinding('codecState', state, 'atomic');
  const operation = 'GPUGeometryQuantization';
  return [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-decode-reset`,
      operation,
      variant: 'decode-reset',
      invocationCount: 1,
      bindings: [write('codecState', state)],
      body: /* wgsl */ `
  codecState[codecStateOffset] = 0u;
  codecState[codecStateOffset + 1u] = 0u;`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-decode-check-offsets`,
      operation,
      variant: 'decode-check-offsets',
      invocationCount: Math.max(featureCount, partCount),
      bindings: [
        read('featureOffsets', featureOffsets),
        read('partOffsets', partOffsets),
        read('wordOffsets', wordOffsets),
        atomicState
      ],
      declarations: /* wgsl */ `
override FEATURE_COUNT: u32;
override PART_COUNT: u32;
override CODEC_WORD_CAPACITY: u32;
override POSITION_CAPACITY: u32;`,
      constants: {
        FEATURE_COUNT: featureCount,
        PART_COUNT: partCount,
        CODEC_WORD_CAPACITY: Math.min(
          words.length,
          GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES * GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX
        ),
        POSITION_CAPACITY: Math.min(
          output.positions.length,
          GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES
        )
      },
      body: /* wgsl */ `
  var invalid = false;
  if (index == 0u) {
    invalid = featureOffsets[featureOffsetsOffset] != 0u ||
      featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != PART_COUNT ||
      partOffsets[partOffsetsOffset] != 0u ||
      partOffsets[partOffsetsOffset + PART_COUNT] > POSITION_CAPACITY ||
      wordOffsets[wordOffsetsOffset] != 0u ||
      wordOffsets[wordOffsetsOffset + FEATURE_COUNT] > CODEC_WORD_CAPACITY;
  }
  if (index < PART_COUNT) {
    invalid = invalid || partOffsets[partOffsetsOffset + index] >
      partOffsets[partOffsetsOffset + index + 1u];
  }
  if (index < FEATURE_COUNT) {
    invalid = invalid || featureOffsets[featureOffsetsOffset + index] >=
      featureOffsets[featureOffsetsOffset + index + 1u] ||
      wordOffsets[wordOffsetsOffset + index] > wordOffsets[wordOffsetsOffset + index + 1u];
  }
  if (invalid) { atomicStore(&codecState[codecStateOffset], 1u); }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-decode-payload`,
      operation,
      variant: 'decode-payload',
      invocationCount: featureCount,
      bindings: [
        read('featureOffsets', featureOffsets),
        read('partOffsets', partOffsets),
        read('wordOffsets', wordOffsets),
        read('byteCounts', byteCounts),
        read('codecWords', words),
        read('parameters', parameters),
        atomicState,
        write('decodedPositions', output.positions)
      ],
      declarations: /* wgsl */ `
override GRID_MAXIMUM: u32;
${DECODE_VERSIONED_STREAM_WGSL}
const MAXIMUM_FEATURE_VERTICES: u32 = ${GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES}u;
fn decodeFeature(index: u32) -> bool {
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  if (!validExtent(minimum, maximum)) { return false; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let first = partOffsets[partOffsetsOffset + firstPart];
  let end = partOffsets[partOffsetsOffset + endPart];
  let base = wordOffsets[wordOffsetsOffset + index];
  let wordCount = wordOffsets[wordOffsetsOffset + index + 1u] - base;
  let byteCount = byteCounts[byteCountsOffset + index];
  let vertexCount = end - first;
  if (vertexCount == 0u || vertexCount > MAXIMUM_FEATURE_VERTICES ||
      endPart - firstPart > vertexCount ||
      byteCount < 2u * vertexCount ||
      byteCount > 2u * VARINT_BYTE_LIMIT * vertexCount + COVERAGE_STREAM_HEADER_BYTES ||
      (byteCount + 3u) / 4u != wordCount) {
    return false;
  }
  let firstWord = codecWords[codecWordsOffset + base];
  var payloadStart = 0u;
  if ((firstWord & 0xffffu) == COVERAGE_STREAM_ESCAPE) {
    if (byteCount < COVERAGE_STREAM_HEADER_BYTES ||
        (firstWord & 0xffffffu) != COVERAGE_STREAM_TAG) { return false; }
    payloadStart = COVERAGE_STREAM_HEADER_BYTES;
  }
  let coordinateBytes = byteCount - payloadStart;
  if (coordinateBytes < 2u * vertexCount ||
      coordinateBytes > 2u * VARINT_BYTE_LIMIT * vertexCount) { return false; }
  for (var part = firstPart; part < endPart; part++) {
    if (partOffsets[partOffsetsOffset + part] == partOffsets[partOffsetsOffset + part + 1u]) {
      return false;
    }
  }
  let tailBytes = byteCount & 3u;
  if (tailBytes != 0u) {
    let tailWord = codecWords[codecWordsOffset + base + wordCount - 1u];
    if ((tailWord >> (8u * tailBytes)) != 0u) { return false; }
  }
  var coordinates: array<vec2i, MAXIMUM_FEATURE_VERTICES>;
  var point = vec2i(0);
  var cursor = payloadStart;
  for (var row = 0u; row < vertexCount; row++) {
    let deltaX = readVarint(base, byteCount, &cursor);
    let deltaY = readVarint(base, byteCount, &cursor);
    if (!deltaX.valid || !deltaY.valid) { return false; }
    point += vec2i(deltaX.difference, deltaY.difference);
    if (any(point < vec2i(0)) || any(point > vec2i(i32(GRID_MAXIMUM)))) { return false; }
    coordinates[row] = point;
  }
  if (cursor != byteCount) { return false; }
  for (var row = 0u; row < vertexCount; row++) {
    let vertex = coordinates[row];
    let word = decodedPositionsOffset + 2u * (first + row);
    if (payloadStart == 0u) {
      decodedPositions[word] = dequantizeAxis(vertex.x, minimum.x, maximum.x);
      decodedPositions[word + 1u] = dequantizeAxis(vertex.y, minimum.y, maximum.y);
    } else {
      decodedPositions[word] = dequantizeCoverageAxis(vertex.x, minimum.x, maximum.x);
      decodedPositions[word + 1u] = dequantizeCoverageAxis(vertex.y, minimum.y, maximum.y);
    }
  }
  return true;
}`,
      constants: {
        GRID_MAXIMUM: 2 ** props.bits - 1,
        VARINT_BYTE_LIMIT: getGeometryQuantizationVarintByteLimit(props.bits)
      },
      body: /* wgsl */ `
  var valid = false;
  if (atomicLoad(&codecState[codecStateOffset]) == 0u) { valid = decodeFeature(index); }
  if (!valid) { atomicAdd(&codecState[codecStateOffset + 1u], 1u); }
  atomicStore(&codecState[codecStateOffset + 2u + index], u32(valid));`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-decode-publish`,
      operation,
      variant: 'decode-publish',
      invocationCount: featureCount,
      bindings: [
        read('codecState', state),
        write('validity', output.validity),
        write('sourceRows', output.sourceFeatureRows),
        write('invalidCount', output.status.invalidCount),
        write('complete', output.status.complete)
      ],
      body: /* wgsl */ `
  validity[validityOffset + index] = codecState[codecStateOffset + 2u + index];
  sourceRows[sourceRowsOffset + index] = index;
  if (index == 0u) {
    let rejected = codecState[codecStateOffset + 1u];
    invalidCount[invalidCountOffset] = rejected;
    complete[completeOffset] = u32(rejected == 0u);
  }`
    })
  ];
}
