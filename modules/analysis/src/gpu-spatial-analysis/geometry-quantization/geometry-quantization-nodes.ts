// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPULineSimplification} from '../line-simplification/gpu-line-simplification';
import {
  getGeometryCoverageLevelNodes,
  getGeometryCoverageSetup
} from './geometry-quantization-coverage-nodes';
import {
  CODEC_PREFIX_WGSL,
  COVERAGE_STREAM_VERSION_WGSL,
  DECODE_STREAM_WGSL,
  DEQUANTIZE_COVERAGE_AXIS_WGSL,
  MEASURE_ERROR_WGSL,
  PLAN_STREAM_WGSL,
  PREPARE_POSITIONS_WGSL,
  QUANTIZE_LEVEL_WGSL,
  VALIDATE_FEATURE_WGSL
} from './geometry-quantization-kernels';
import {
  GEOMETRY_QUANTIZATION_EXTENT_WORDS,
  GEOMETRY_QUANTIZATION_MAXIMUM_ITERATIONS,
  GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX,
  getGeometryQuantizationVarintByteLimit,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES
} from './geometry-quantization-parameters';
import type {GPUGeometryQuantizationProps} from './gpu-geometry-quantization';

const OPERATION = 'GPUGeometryQuantization';

export function getGeometryQuantizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUGeometryQuantizationProps>
): GPUCommandNode<Parameters>[] {
  const {positions, featureOffsets, partOffsets, partKinds, parameters, spatialContext, output} =
    props;
  const useCoverage = props.simplification === 'coverage';
  const vertexCount = positions.length;
  const partCount = partKinds.length;
  const featureCount = featureOffsets.length - 1;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const addKernel = (
    prefix: string,
    variant: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernel,
        id: `${prefix}-${variant}`,
        operation: OPERATION,
        variant
      })
    );
  };
  const shapeConstants = {FEATURE_COUNT: featureCount, PART_COUNT: partCount};
  const shapeOverrides = 'override FEATURE_COUNT: u32;\noverride PART_COUNT: u32;';
  // State word 0 is the partition-error flag and word 1 is the rejected feature count.
  const state = createTransientView(graph, `${id}-state`, 'uint32', 2);
  const atomicState = getWGSLKernelBinding('codecState', state, 'atomic');
  // 0 = malformed partitions, 1 = rejected feature, 2 = accepted feature.
  const featureState = createTransientView(graph, `${id}-feature-state`, 'uint32', featureCount);
  const safePositions = createTransientView(
    graph,
    `${id}-safe-positions`,
    'float32x2',
    vertexCount
  );
  const safePartOffsets = useCoverage
    ? undefined
    : createTransientView(graph, `${id}-safe-offsets`, 'uint32', partCount + 1);
  const importance = useCoverage
    ? undefined
    : createTransientView(graph, `${id}-importance`, 'float32', vertexCount);
  const simplificationConverged = useCoverage
    ? undefined
    : createTransientView(graph, `${id}-converged`, 'uint32', 1);

  addKernel(id, 'reset-state', {
    invocationCount: 1,
    bindings: [write('codecState', state)],
    body: /* wgsl */ `
  codecState[codecStateOffset] = 0u;
  codecState[codecStateOffset + 1u] = 0u;`
  });
  addKernel(id, 'check-partitions', {
    invocationCount: Math.max(featureOffsets.length, partOffsets.length),
    bindings: [
      read('featureOffsets', featureOffsets),
      read('partOffsets', partOffsets),
      atomicState
    ],
    declarations: `${shapeOverrides}\noverride VERTEX_COUNT: u32;`,
    constants: {...shapeConstants, VERTEX_COUNT: vertexCount},
    body: /* wgsl */ `
  var invalid = false;
  if (index < FEATURE_COUNT) {
    invalid = featureOffsets[featureOffsetsOffset + index] >=
      featureOffsets[featureOffsetsOffset + index + 1u];
  }
  if (index < PART_COUNT) {
    invalid = invalid || partOffsets[partOffsetsOffset + index] >=
      partOffsets[partOffsetsOffset + index + 1u];
  }
  if (index == 0u) {
    invalid = invalid || featureOffsets[featureOffsetsOffset] != 0u ||
      featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != PART_COUNT ||
      partOffsets[partOffsetsOffset] != 0u ||
      partOffsets[partOffsetsOffset + PART_COUNT] != VERTEX_COUNT;
  }
  if (invalid) { atomicStore(&codecState[codecStateOffset], 1u); }`
  });
  addKernel(id, 'prepare-simplifier', {
    invocationCount: safePartOffsets ? Math.max(vertexCount, partOffsets.length) : vertexCount,
    bindings: [
      read('positions', positions),
      write('safePositions', safePositions),
      ...(safePartOffsets
        ? [
            read('partOffsets', partOffsets),
            read('codecState', state),
            write('safePartOffsets', safePartOffsets)
          ]
        : [])
    ],
    declarations: `${PREPARE_POSITIONS_WGSL}
override VERTEX_COUNT: u32;
${safePartOffsets ? 'override OFFSET_COUNT: u32;' : ''}`,
    constants: {
      VERTEX_COUNT: vertexCount,
      ...(safePartOffsets ? {OFFSET_COUNT: partOffsets.length} : {})
    },
    body: /* wgsl */ `
  ${
    safePartOffsets
      ? /* wgsl */ `
  if (index < OFFSET_COUNT) {
    safePartOffsets[safePartOffsetsOffset + index] = select(
      partOffsets[partOffsetsOffset + index], 0u, codecState[codecStateOffset] != 0u);
  }`
      : ''
  }
  if (index < VERTEX_COUNT) {
    let word = 2u * index;
    let point = vec2f(positions[positionsOffset + word], positions[positionsOffset + word + 1u]);
    let safePoint = select(vec2f(0.0), point, isCodecPosition(point));
    safePositions[safePositionsOffset + word] = safePoint.x;
    safePositions[safePositionsOffset + word + 1u] = safePoint.y;
  }`
  });
  addKernel(id, 'validate-features', {
    invocationCount: featureCount,
    bindings: [
      read('featureOffsets', featureOffsets),
      read('partOffsets', partOffsets),
      read('partKinds', partKinds),
      read('positions', positions),
      read('parameters', parameters),
      atomicState,
      write('featureState', featureState)
    ],
    declarations: `override LEVEL_COUNT: u32;
const COVERAGE_SIMPLIFICATION: bool = ${useCoverage};
${VALIDATE_FEATURE_WGSL}`,
    constants: {LEVEL_COUNT: output.levels.length},
    body: /* wgsl */ `
  var classification = 0u;
  if (atomicLoad(&codecState[codecStateOffset]) == 0u) {
    classification = select(1u, 2u, featureIsUsable(index));
  }
  if (classification != 2u) { atomicAdd(&codecState[codecStateOffset + 1u], 1u); }
  featureState[featureStateOffset + index] = classification;`
  });
  const coverage = useCoverage
    ? getGeometryCoverageSetup(graph, id, props, state, nodes)
    : undefined;
  if (importance && simplificationConverged && safePartOffsets) {
    nodes.push(
      ...new GPULineSimplification({
        id: `${id}-simplification`,
        positions: safePositions,
        lineOffsets: safePartOffsets,
        spatialContext,
        importance,
        finishSpanLimit: GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES,
        maximumIterations: GEOMETRY_QUANTIZATION_MAXIMUM_ITERATIONS,
        output: {
          status: {converged: simplificationConverged, iterationCount: output.status.iterationCount}
        }
      }).getCommandNodes(graph)
    );
  }

  for (const [levelIndex, level] of output.levels.entries()) {
    const prefix = `${id}-level-${levelIndex}`;
    const quantized = createTransientView(graph, `${prefix}-quantized`, 'uint32x2', vertexCount);
    const stagingWords = createTransientView(
      graph,
      `${prefix}-staging`,
      'uint32',
      GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX * vertexCount
    );
    const localStarts = createTransientView(graph, `${prefix}-part-starts`, 'uint32', partCount);
    const sizes = createTransientView(graph, `${prefix}-sizes`, 'uint32', featureCount + 1);
    const prefixes = createTransientView(graph, `${prefix}-prefixes`, 'uint32', featureCount + 1);
    const gridMaximum = 2 ** level.bits - 1;
    const varintByteLimit = getGeometryQuantizationVarintByteLimit(level.bits);

    const snappedPositions = coverage
      ? createTransientView(graph, `${prefix}-snapped`, 'float32x2', vertexCount)
      : undefined;

    addKernel(prefix, 'quantize', {
      invocationCount: vertexCount,
      bindings: [
        read('safePositions', safePositions),
        ...(importance ? [read('importance', importance)] : []),
        read('parameters', parameters),
        write('quantized', quantized),
        ...(snappedPositions ? [write('snappedPositions', snappedPositions)] : [])
      ],
      declarations: `override GRID_MAXIMUM: u32;
${snappedPositions ? '' : 'override TOLERANCE_WORD: u32;'}
${QUANTIZE_LEVEL_WGSL}
${snappedPositions ? DEQUANTIZE_COVERAGE_AXIS_WGSL : ''}`,
      constants: {
        GRID_MAXIMUM: gridMaximum,
        ...(snappedPositions
          ? {}
          : {TOLERANCE_WORD: GEOMETRY_QUANTIZATION_EXTENT_WORDS + levelIndex})
      },
      body: /* wgsl */ `
  let row = 2u * index;
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  var coordinateWord = 0u;
  if (validExtent(minimum, maximum)) {
    let x = quantizeAxis(safePositions[safePositionsOffset + row], minimum.x, maximum.x);
    let y = quantizeAxis(safePositions[safePositionsOffset + row + 1u], minimum.y, maximum.y);
    coordinateWord = x | (y << 16u);
  }
  quantized[quantizedOffset + row] = coordinateWord;
  ${
    snappedPositions
      ? /* wgsl */ `
  snappedPositions[snappedPositionsOffset + row] = dequantizeCoverageAxis(
    i32(coordinateWord & 65535u), minimum.x, maximum.x);
  snappedPositions[snappedPositionsOffset + row + 1u] = dequantizeCoverageAxis(
    i32(coordinateWord >> 16u), minimum.y, maximum.y);`
      : /* wgsl */ `
  let tolerance = parameters[parametersOffset + TOLERANCE_WORD];
  let priority = importance[importanceOffset + index];
  let keepBit = u32(tolerance == 0.0 || priority > tolerance) << 31u;
  quantized[quantizedOffset + row + 1u] = bitcast<u32>(priority) | keepBit;`
  }`
    });
    const levelFeatureState =
      coverage && snappedPositions
        ? getGeometryCoverageLevelNodes(
            graph,
            prefix,
            props,
            coverage,
            levelIndex,
            state,
            featureState,
            quantized,
            snappedPositions,
            nodes
          )
        : featureState;
    addKernel(prefix, 'encode-plan', {
      invocationCount: featureCount + 1,
      bindings: [
        read('featureOffsets', featureOffsets),
        read('partOffsets', partOffsets),
        read('partKinds', partKinds),
        read('featureState', levelFeatureState),
        read('quantized', quantized),
        write('stagingWords', stagingWords),
        write('localStarts', localStarts),
        write('sizes', sizes)
      ],
      declarations: `override FEATURE_COUNT: u32;
${PLAN_STREAM_WGSL}
${coverage ? COVERAGE_STREAM_VERSION_WGSL : ''}`,
      constants: {FEATURE_COUNT: featureCount, VARINT_BYTE_LIMIT: varintByteLimit},
      body: /* wgsl */ `
  sizes[sizesOffset + index] = 0u;
  if (index == FEATURE_COUNT || featureState[featureStateOffset + index] != 2u) { return; }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let firstVertex = partOffsets[partOffsetsOffset + startPart];
  let header = STAGING_WORDS_PER_VERTEX * firstVertex;
  let base = header + 1u;
  var writer = ${coverage ? 'WordWriter(COVERAGE_STREAM_HEADER_BYTES, COVERAGE_STREAM_TAG)' : 'WordWriter(0u, 0u)'};
  var previous = vec2i(0);
  var vertexCount = 0u;
  for (var part = startPart; part < endPart; part++) {
    localStarts[localStartsOffset + part] = vertexCount;
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    ${
      coverage
        ? ''
        : /* wgsl */ `
    let kind = partKinds[partKindsOffset + part];
    var firstAnchor = end;
    var secondAnchor = end;
    if (kind == SHELL_PART || kind == HOLE_PART) {
      var firstPriority = 0u;
      var secondPriority = 0u;
      for (var row = first + 1u; row + 1u < end; row++) {
        let priority = quantized[quantizedOffset + 2u * row + 1u] & 0x7fffffffu;
        if (firstAnchor == end || priority > firstPriority) {
          secondAnchor = firstAnchor;
          secondPriority = firstPriority;
          firstAnchor = row;
          firstPriority = priority;
        } else if (secondAnchor == end || priority > secondPriority) {
          secondAnchor = row;
          secondPriority = priority;
        }
      }
    }
    `
    }
    for (var row = first; row < end; row++) {
      let word = quantizedOffset + 2u * row;
      if (row == first || row + 1u == end ||
          ${coverage ? '' : 'row == firstAnchor || row == secondAnchor ||'}
          (quantized[word + 1u] & 0x80000000u) != 0u) {
        let coordinateWord = quantized[word];
        let point = vec2i(i32(coordinateWord & 65535u), i32(coordinateWord >> 16u));
        let difference = point - previous;
        appendVarint(base, &writer, difference.x);
        appendVarint(base, &writer, difference.y);
        previous = point;
        vertexCount++;
      }
    }
  }
  if ((writer.cursor & 3u) != 0u) {
    stagingWords[stagingWordsOffset + base + writer.cursor / 4u] = writer.pendingWord;
  }
  stagingWords[stagingWordsOffset + header] = writer.cursor;
  let wordCount = (writer.cursor + 3u) / 4u;
  sizes[sizesOffset + index] = (wordCount << VERTEX_COUNT_BITS) | vertexCount;`
    });
    nodes.push(
      ...new GPUScan({
        id: `${prefix}-scan`,
        mode: 'exclusive',
        input: sizes,
        output: prefixes
      }).getCommandNodes(graph)
    );

    addKernel(prefix, 'publish-stream', {
      invocationCount: featureCount + 1,
      bindings: [
        read('featureOffsets', featureOffsets),
        read('partOffsets', partOffsets),
        read('featureState', levelFeatureState),
        read('stagingWords', stagingWords),
        read('prefixes', prefixes),
        write('codecWords', level.words),
        write('wordOffsets', level.wordOffsets),
        write('byteCounts', level.byteCounts)
      ],
      declarations: `override FEATURE_COUNT: u32;\n${CODEC_PREFIX_WGSL}`,
      constants: {FEATURE_COUNT: featureCount},
      body: /* wgsl */ `
  let firstWord = wordPrefix(prefixes[prefixesOffset + index]);
  wordOffsets[wordOffsetsOffset + index] = firstWord;
  if (index == FEATURE_COUNT) { return; }
  byteCounts[byteCountsOffset + index] = 0u;
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let firstVertex = partOffsets[partOffsetsOffset + startPart];
  let header = stagingWordsOffset + STAGING_WORDS_PER_VERTEX * firstVertex;
  let endWord = wordPrefix(prefixes[prefixesOffset + index + 1u]);
  for (var word = firstWord; word < endWord; word++) {
    codecWords[codecWordsOffset + word] = stagingWords[header + 1u + word - firstWord];
  }
  byteCounts[byteCountsOffset + index] = stagingWords[header];`
    });
    addKernel(prefix, 'publish-offsets', {
      invocationCount: partCount + 1,
      bindings: [
        read('featureOffsets', featureOffsets),
        read('featureState', levelFeatureState),
        read('localStarts', localStarts),
        read('prefixes', prefixes),
        write('decodedOffsets', level.partOffsets)
      ],
      declarations: `${shapeOverrides}\n${CODEC_PREFIX_WGSL}\n${getBinarySearchWGSL('featureOffsets')}`,
      constants: shapeConstants,
      body: /* wgsl */ `
  var row = 0u;
  if (index == PART_COUNT) {
    row = vertexPrefix(prefixes[prefixesOffset + FEATURE_COUNT]);
  } else if (featureState[featureStateOffset] != 0u) {
    let feature = upperBoundFeatureOffsets(0u, FEATURE_COUNT + 1u, index) - 1u;
    row = vertexPrefix(prefixes[prefixesOffset + feature]);
    if (featureState[featureStateOffset + feature] == 2u) {
      row += localStarts[localStartsOffset + index];
    }
  }
  decodedOffsets[decodedOffsetsOffset + index] = row;`
    });
    if (snappedPositions) {
      // Publish the same float32 vertices the topology checks saw, in payload order.
      addKernel(prefix, 'publish-certified-positions', {
        invocationCount: featureCount,
        bindings: [
          read('featureState', levelFeatureState),
          read('featureOffsets', featureOffsets),
          read('partOffsets', partOffsets),
          read('decodedOffsets', level.partOffsets),
          read('quantized', quantized),
          read('snappedPositions', snappedPositions),
          write('decodedPositions', level.positions)
        ],
        body: /* wgsl */ `
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  var destination = decodedOffsets[decodedOffsetsOffset + firstPart];
  for (var part = firstPart; part < endPart; part++) {
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    for (var row = first; row < end; row++) {
      if (row != first && row + 1u != end &&
          (quantized[quantizedOffset + 2u * row + 1u] & 0x80000000u) == 0u) { continue; }
      decodedPositions[decodedPositionsOffset + 2u * destination] =
        snappedPositions[snappedPositionsOffset + 2u * row];
      decodedPositions[decodedPositionsOffset + 2u * destination + 1u] =
        snappedPositions[snappedPositionsOffset + 2u * row + 1u];
      destination++;
    }
  }`
      });
    } else {
      addKernel(prefix, 'decode', {
        invocationCount: featureCount,
        bindings: [
          read('featureOffsets', featureOffsets),
          read('decodedOffsets', level.partOffsets),
          read('wordOffsets', level.wordOffsets),
          read('byteCounts', level.byteCounts),
          read('codecWords', level.words),
          read('parameters', parameters),
          write('decodedPositions', level.positions)
        ],
        declarations: `override GRID_MAXIMUM: u32;\n${DECODE_STREAM_WGSL}`,
        constants: {GRID_MAXIMUM: gridMaximum, VARINT_BYTE_LIMIT: varintByteLimit},
        body: /* wgsl */ `
  let byteCount = byteCounts[byteCountsOffset + index];
  if (byteCount == 0u) { return; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let first = decodedOffsets[decodedOffsetsOffset + firstPart];
  let end = decodedOffsets[decodedOffsetsOffset + endPart];
  let base = wordOffsets[wordOffsetsOffset + index];
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  var cursor = 0u;
  var point = vec2i(0);
  for (var row = first; row < end; row++) {
    let deltaX = readVarint(base, byteCount, &cursor);
    let deltaY = readVarint(base, byteCount, &cursor);
    point += vec2i(deltaX.difference, deltaY.difference);
    let word = decodedPositionsOffset + 2u * row;
    decodedPositions[word] = dequantizeAxis(point.x, minimum.x, maximum.x);
    decodedPositions[word + 1u] = dequantizeAxis(point.y, minimum.y, maximum.y);
  }`
      });
    }
    addKernel(prefix, 'measure', {
      invocationCount: featureCount,
      bindings: [
        read('featureOffsets', featureOffsets),
        read('partOffsets', partOffsets),
        read('partKinds', partKinds),
        read('positions', positions),
        read('decodedOffsets', level.partOffsets),
        read('decodedPositions', level.positions),
        read('featureState', levelFeatureState),
        write('errors', level.errors)
      ],
      declarations: MEASURE_ERROR_WGSL,
      body: /* wgsl */ `
  let word = errorsOffset + 4u * index;
  if (featureState[featureStateOffset + index] != 2u) {
    let missing = getNaN();
    errors[word] = missing;
    errors[word + 1u] = missing;
    errors[word + 2u] = missing;
    errors[word + 3u] = missing;
    return;
  }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  var originalBoundary: BoundarySegments;
  var rebuiltBoundary: BoundarySegments;
  readBoundary(startPart, endPart, false, &originalBoundary);
  readBoundary(startPart, endPart, true, &rebuiltBoundary);
  let forward = measureDirectedError(&originalBoundary, &rebuiltBoundary);
  let reverse = measureDirectedError(&rebuiltBoundary, &originalBoundary);
  var areaChange = CodecSum(0.0, 0.0);
  var lengthChange = CodecSum(0.0, 0.0);
  for (var part = startPart; part < endPart; part++) {
    let original = measurePart(part, false);
    let rebuilt = measurePart(part, true);
    areaChange = addMeasureChange(areaChange, original.area, rebuilt.area);
    lengthChange = addMeasureChange(lengthChange, original.perimeter, rebuilt.perimeter);
  }
  errors[word] = max(forward, reverse);
  errors[word + 1u] = 0.0;
  errors[word + 2u] = areaChange.value + areaChange.correction;
  errors[word + 3u] = lengthChange.value + lengthChange.correction;`
    });
    if (coverage) {
      addKernel(prefix, 'coverage-check-report', {
        invocationCount: featureCount,
        bindings: [
          read('featureState', levelFeatureState),
          read('errors', level.errors),
          read('parameters', parameters),
          getWGSLKernelBinding('summary', coverage.summary, 'atomic')
        ],
        declarations: `override TOLERANCE_WORD: u32;\n${IS_FINITE_VALUE_WGSL}`,
        constants: {TOLERANCE_WORD: GEOMETRY_QUANTIZATION_EXTENT_WORDS + levelIndex},
        body: /* wgsl */ `
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let error = errors[errorsOffset + 4u * index];
  if (!isFiniteValue(error) || error > parameters[parametersOffset + TOLERANCE_WORD]) {
    atomicOr(&summary[summaryOffset], 2u);
  }`
      });
    }
  }

  addKernel(id, 'publish-feature-rows', {
    invocationCount: featureCount,
    bindings: [
      read('featureState', featureState),
      ...(coverage ? [read('summary', coverage.summary)] : []),
      write('validity', output.validity),
      write('sourceRows', output.sourceFeatureRows)
    ],
    body: /* wgsl */ `
  validity[validityOffset + index] = u32(featureState[featureStateOffset + index] == 2u
    ${coverage ? '&& (summary[summaryOffset] & 1u) == 0u' : ''});
  sourceRows[sourceRowsOffset + index] = index;`
  });
  if (coverage) {
    addKernel(id, 'publish-coverage-status', {
      invocationCount: 1,
      bindings: [
        read('codecState', state),
        read('summary', coverage.summary),
        write('invalidCount', output.status.invalidCount),
        write('converged', output.status.converged),
        write('iterationCount', output.status.iterationCount),
        write('iterationLimitReached', output.status.iterationLimitReached),
        write('complete', output.status.complete),
        write('approximation', output.status.approximation)
      ],
      declarations: 'override LEVEL_COUNT: u32;',
      constants: {LEVEL_COUNT: output.levels.length},
      body: /* wgsl */ `
  let rejected = codecState[codecStateOffset + 1u];
  let flags = summary[summaryOffset];
  let exhausted = (flags & 4u) != 0u;
  invalidCount[invalidCountOffset] = rejected;
  converged[convergedOffset] = u32(rejected == 0u && !exhausted);
  iterationCount[iterationCountOffset] = select(0u, LEVEL_COUNT, rejected == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = u32(exhausted);
  complete[completeOffset] = u32(rejected == 0u && flags == 0u);
  approximation[approximationOffset] = 1u;`
    });
    return nodes;
  }

  addKernel(id, 'publish-status', {
    invocationCount: 1,
    bindings: [
      read('codecState', state),
      ...(simplificationConverged
        ? [read('simplificationConverged', simplificationConverged)]
        : []),
      write('invalidCount', output.status.invalidCount),
      write('converged', output.status.converged),
      write('iterationLimitReached', output.status.iterationLimitReached),
      write('complete', output.status.complete),
      write('approximation', output.status.approximation)
    ],
    body: /* wgsl */ `
  let rejected = codecState[codecStateOffset + 1u];
  let finished = simplificationConverged[simplificationConvergedOffset];
  invalidCount[invalidCountOffset] = rejected;
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - finished;
  complete[completeOffset] = u32(rejected == 0u && finished != 0u);
  approximation[approximationOffset] = 1u;`
  });

  return nodes;
}
