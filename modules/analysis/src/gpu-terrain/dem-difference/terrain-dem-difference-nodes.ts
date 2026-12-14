// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGroundScaleWGSL,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  createFixedPointClearNode,
  createFixedPointScaleNodes,
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTerrainDEMDifferenceOutput} from './gpu-terrain-dem-difference';
import {DEM_DIFFERENCE_PARAMETER} from './terrain-dem-difference-parameters';

const OPERATION = 'GPUTerrainDEMDifference';
const VOLUME_PLANE_COUNT = 2;
export const TERRAIN_DEM_DIFFERENCE_COUNT_PLANE_COUNT = 3;
export const TERRAIN_DEM_DIFFERENCE_REDUCTION_COUNT =
  VOLUME_PLANE_COUNT + TERRAIN_DEM_DIFFERENCE_COUNT_PLANE_COUNT;
/** Align subviews used individually by GPUReduction to WebGPU's 256-byte storage alignment. */
const STORAGE_ALIGNMENT_WORD_COUNT = 256 / Uint32Array.BYTES_PER_ELEMENT;
/** Perform one 96-bit atomic merge per group. */
const NET_WORKGROUP_SIZE = 64;
/** Largest biased exponent whose strict power-of-two upper bound is 2^127. */
const MAXIMUM_GROSS_EXPONENT_BITS = 253;

type ElevationViews = {
  values: GraphDataView<'float32'>;
  validity?: GraphDataView<'uint32'>;
};

type DEMDifferenceNodeProps = {
  grid: GPURasterMetadata;
  cellSizeMode: GPURasterCellSizeMode;
  cellCount: number;
  planeStride: number;
  before: ElevationViews;
  after: ElevationViews;
  coverage: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainDEMDifferenceOutput;
};

export function getTerrainDEMDifferencePlaneStride(cellCount: number): number {
  return Math.ceil(cellCount / STORAGE_ALIGNMENT_WORD_COUNT) * STORAGE_ALIGNMENT_WORD_COUNT;
}

function getRowCoordinateWGSL({grid, cellSizeMode}: DEMDifferenceNodeProps): string {
  if (cellSizeMode === 'uniform') {
    return 'let rowSettingsValid = true;';
  }
  const firstEdgeRow = grid.pixelInterpretation === 'point' ? '-0.5' : '0.0';
  return /* wgsl */ `
let originY = parameters[parametersOffset + ${DEM_DIFFERENCE_PARAMETER.originY}u];
let rowStepY = parameters[parametersOffset + ${DEM_DIFFERENCE_PARAMETER.rowStepY}u];
var rowSettingsValid = isFiniteValue(originY) && isFiniteValue(rowStepY) &&
  abs(rowStepY) >= 0x1p-126${cellSizeMode === 'geographic' ? ' && abs(originY) <= 90.0 && abs(rowStepY) <= 180.0' : ''};
var edge = 0.0;
if (rowSettingsValid) {
  ${
    cellSizeMode === 'geographic'
      ? `
  // Compare offsets with distances to the poles to preserve small offsets near ±90.
  let firstOffset = ${firstEdgeRow} * rowStepY;
  let lastOffset = (f32(${grid.height}u) + ${firstEdgeRow}) * rowStepY;
  rowSettingsValid = min(firstOffset, lastOffset) >= -90.0 - originY &&
    max(firstOffset, lastOffset) <= 90.0 - originY;
  `
      : ''
  }
  if (rowSettingsValid) {
    let rowCenter = f32(index / ${grid.width}u) + ${firstEdgeRow} + 0.5;
    edge = originY + rowStepY * rowCenter;
    rowSettingsValid = isFiniteValue(edge)${cellSizeMode === 'geographic' ? ' && abs(edge) < 90.0' : ''};
  }
}`;
}

export function createTerrainDEMDifferenceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: DEMDifferenceNodeProps
): GPUCommandNode<Parameters>[] {
  const {cellSizeMode, cellCount, planeStride, before, after, coverage, parameters, output} = props;
  const scratchId = `${id}-internal`;
  const terms = createTransientView(graph, `${scratchId}-signed-terms`, 'float32', cellCount);
  const volumes = createTransientView(
    graph,
    `${scratchId}-volume-planes`,
    'float32',
    VOLUME_PLANE_COUNT * planeStride
  );
  const counts = createTransientView(
    graph,
    `${scratchId}-count-planes`,
    'uint32',
    TERRAIN_DEM_DIFFERENCE_COUNT_PLANE_COUNT * planeStride
  );
  const grossTotals = createTransientView(graph, `${scratchId}-gross-totals`, 'float32', 2);
  const countTotals = createTransientView(graph, `${scratchId}-count-totals`, 'uint32', 2);
  const scale = createTransientView(graph, `${scratchId}-scale`, 'uint32', 1);
  const netWords = createTransientView(
    graph,
    `${scratchId}-net-words`,
    'uint32',
    FIXED_POINT_WORD_COUNT
  );
  const headroom = getFixedPointHeadroomBits(cellCount);
  // For biased exponent e each term has magnitude below 2^(e - 126). Leave a factor of
  // two below float32 overflow for any gross reduction, regardless of backend sum order.
  const maximumTermExponentBits = MAXIMUM_GROSS_EXPONENT_BITS - Math.ceil(Math.log2(cellCount));
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-integrate-cells`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('beforeElevation', before.values),
        getWGSLKernelBinding('afterElevation', after.values),
        ...(before.validity ? [getWGSLKernelBinding('beforeValidity', before.validity)] : []),
        ...(after.validity ? [getWGSLKernelBinding('afterValidity', after.validity)] : []),
        getWGSLKernelBinding('coverage', coverage),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('terms', terms, 'read_write'),
        getWGSLKernelBinding('counts', counts, 'read_write')
      ],
      declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
override PLANE_STRIDE: u32;`,
      constants: {PLANE_STRIDE: planeStride},
      body: /* wgsl */ `
let validRow = countsOffset + index;
let invalidRow = validRow + PLANE_STRIDE;
let failedRow = invalidRow + PLANE_STRIDE;
terms[termsOffset + index] = 0.0;
counts[validRow] = 0u;
counts[invalidRow] = 0u;

let affineArea = parameters[parametersOffset + ${DEM_DIFFERENCE_PARAMETER.cellArea}u];
let threshold = parameters[parametersOffset + ${DEM_DIFFERENCE_PARAMETER.levelOfDetection}u];
${getRowCoordinateWGSL(props)}
let settingsValid = rowSettingsValid && isFiniteValue(affineArea) && affineArea > 0.0 &&
  isFiniteValue(threshold) && threshold >= 0.0;
counts[failedRow] = u32(!settingsValid);

let fraction = coverage[coverageOffset + index];
if (!isFiniteValue(fraction) || fraction < 0.0 || fraction > 1.0) {
  counts[invalidRow] = 1u;
  return;
}
if (fraction == 0.0) { return; }
${before.validity ? 'if (beforeValidity[beforeValidityOffset + index] == 0u) { counts[invalidRow] = 1u; return; }' : ''}
${after.validity ? 'if (afterValidity[afterValidityOffset + index] == 0u) { counts[invalidRow] = 1u; return; }' : ''}
let beforeHeight = beforeElevation[beforeElevationOffset + index];
let afterHeight = afterElevation[afterElevationOffset + index];
if (!isFiniteValue(beforeHeight) || !isFiniteValue(afterHeight)) {
  counts[invalidRow] = 1u;
  return;
}
if (!settingsValid) { return; }
${
  cellSizeMode === 'uniform'
    ? 'let cellArea = affineArea;'
    : `${getRasterGroundScaleWGSL(cellSizeMode)}
let cellArea = affineArea * (groundScale.x * groundScale.y);`
}
let difference = afterHeight - beforeHeight;
if (!isFiniteValue(difference) || !isFiniteValue(cellArea) || cellArea <= 0.0) {
  counts[failedRow] = 1u;
  counts[invalidRow] = 1u;
  return;
}
if (abs(difference) > threshold) {
  // The covered area is an intermediate in the supported float32 arithmetic.
  let coveredArea = cellArea * fraction;
  if (bitcast<u32>(coveredArea) < 0x00800000u) {
    counts[failedRow] = 1u;
    counts[invalidRow] = 1u;
    return;
  }
  let volume = difference * coveredArea;
  if (!isFiniteValue(volume) || volume == 0.0) {
    counts[failedRow] = 1u;
    counts[invalidRow] = 1u;
    return;
  }
  terms[termsOffset + index] = volume;
}
counts[validRow] = 1u;`
    }),
    ...createFixedPointScaleNodes(graph, {
      id: `${id}-term-scale`,
      operation: OPERATION,
      values: terms,
      scale
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-partition-gross-terms`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('terms', terms),
        getWGSLKernelBinding('scale', scale),
        getWGSLKernelBinding('volumes', volumes, 'read_write')
      ],
      declarations: 'override PLANE_STRIDE: u32;\noverride MAXIMUM_TERM_EXPONENT: u32;',
      constants: {PLANE_STRIDE: planeStride, MAXIMUM_TERM_EXPONENT: maximumTermExponentBits},
      // An unsafe scale yields zero inputs to the float32 reductions. Publication
      // independently checks the integer scale and withholds the entire result.
      body: /* wgsl */ `
var term = 0.0;
if (scale[scaleOffset] <= MAXIMUM_TERM_EXPONENT) { term = terms[termsOffset + index]; }
volumes[volumesOffset + index] = select(0.0, term, term > 0.0);
volumes[volumesOffset + PLANE_STRIDE + index] = select(0.0, -term, term < 0.0);`
    }),
    createFixedPointClearNode(graph, {
      id: `${id}-clear-net`,
      operation: OPERATION,
      words: netWords
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-accumulate-net`,
      operation: OPERATION,
      invocationCount: cellCount,
      workgroupSize: NET_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('terms', terms),
        getWGSLKernelBinding('scale', scale),
        getWGSLKernelBinding('netWords', netWords, 'atomic')
      ],
      declarations: /* wgsl */ `
${FIXED_POINT_WGSL}
${getFixedPointAtomicAddWGSL('netWords')}
override FIXED_POINT_HEADROOM_BITS: u32;
override MAXIMUM_TERM_EXPONENT: u32;
var<workgroup> partials: array<vec3u, ${NET_WORKGROUP_SIZE}>;`,
      constants: {
        FIXED_POINT_HEADROOM_BITS: headroom,
        MAXIMUM_TERM_EXPONENT: maximumTermExponentBits
      },
      body: /* wgsl */ `
let lane = localInvocationIndex;
let exponentBits = scale[scaleOffset];
var entry = vec3u(0u);
if (index < INVOCATION_COUNT && exponentBits <= MAXIMUM_TERM_EXPONENT) {
  let unitExponent = getFixedPointUnitExponent(exponentBits, FIXED_POINT_HEADROOM_BITS);
  entry = quantizeFixedPoint(terms[termsOffset + index], unitExponent);
}
partials[lane] = entry;
workgroupBarrier();
for (var stride = ${NET_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    partials[lane] = addFixedPoint(partials[lane], partials[lane + stride]);
  }
  workgroupBarrier();
}
if (lane == 0u) { addFixedPointToNetWords(0u, partials[0]); }`
    })
  ];

  for (let plane = 0; plane < VOLUME_PLANE_COUNT; plane++) {
    const input = graph.createDataView(volumes.buffer, {
      format: 'float32',
      length: cellCount,
      byteOffset: plane * planeStride * Float32Array.BYTES_PER_ELEMENT
    });
    nodes.push(
      ...new GPUReduction({
        id: `${scratchId}-volume-sum-${plane}`,
        input,
        output: graph.createDataView(grossTotals.buffer, {
          format: 'float32',
          length: 1,
          byteOffset: plane * Float32Array.BYTES_PER_ELEMENT
        }),
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  // Only the final publisher binds each two-word total view. The one-word
  // destinations below are written by separate reduction dispatches.
  const countDestinations = [
    graph.createDataView(countTotals.buffer, {format: 'uint32', length: 1}),
    output.status.invalidCount,
    graph.createDataView(countTotals.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: Uint32Array.BYTES_PER_ELEMENT
    })
  ];
  for (const [plane, destination] of countDestinations.entries()) {
    const input = graph.createDataView(counts.buffer, {
      format: 'uint32',
      length: cellCount,
      byteOffset: plane * planeStride * Uint32Array.BYTES_PER_ELEMENT
    });
    nodes.push(
      ...new GPUReduction({
        id: `${scratchId}-count-sum-${plane}`,
        input,
        output: destination,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('grossTotals', grossTotals),
        getWGSLKernelBinding('countTotals', countTotals),
        getWGSLKernelBinding('invalidTotal', output.status.invalidCount),
        getWGSLKernelBinding('scale', scale),
        getWGSLKernelBinding('netWords', netWords),
        getWGSLKernelBinding('volumeOut', output.volume, 'read_write'),
        getWGSLKernelBinding('validityOut', output.validity, 'read_write'),
        getWGSLKernelBinding('completeOut', output.status.complete, 'read_write')
      ],
      declarations: /* wgsl */ `
${FIXED_POINT_WGSL}
${GET_NAN_WGSL}
override FIXED_POINT_HEADROOM_BITS: u32;
override MAXIMUM_TERM_EXPONENT: u32;`,
      constants: {
        FIXED_POINT_HEADROOM_BITS: headroom,
        MAXIMUM_TERM_EXPONENT: maximumTermExponentBits
      },
      body: /* wgsl */ `
let invalidCount = invalidTotal[invalidTotalOffset];
let exponentBits = scale[scaleOffset];
let usable = exponentBits <= MAXIMUM_TERM_EXPONENT && countTotals[countTotalsOffset + 1u] == 0u &&
  (countTotals[countTotalsOffset] > 0u || invalidCount == 0u);
if (usable) {
  let unitExponent = getFixedPointUnitExponent(exponentBits, FIXED_POINT_HEADROOM_BITS);
  let words = vec3u(netWords[netWordsOffset], netWords[netWordsOffset + 1u], netWords[netWordsOffset + 2u]);
  volumeOut[volumeOutOffset] = grossTotals[grossTotalsOffset];
  volumeOut[volumeOutOffset + 1u] = grossTotals[grossTotalsOffset + 1u];
  volumeOut[volumeOutOffset + 2u] = getFixedPointFloat(words, unitExponent);
} else {
  let missing = getNaN();
  volumeOut[volumeOutOffset] = missing;
  volumeOut[volumeOutOffset + 1u] = missing;
  volumeOut[volumeOutOffset + 2u] = missing;
}
validityOut[validityOutOffset] = u32(usable);
completeOut[completeOutOffset] = u32(usable && invalidCount == 0u);`
    }),
    createFillNode(graph, {
      id: `${id}-publish-approximation`,
      operation: OPERATION,
      view: output.status.approximation,
      type: 'u32',
      value: cellSizeMode === 'uniform' ? '0u' : '1u'
    })
  );
  return nodes;
}
