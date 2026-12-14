// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateMaximumCount} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {GPU_RASTER_COMPONENT_NO_LABEL} from '../connected-components-parameters';
import type {
  GPURasterFrontierTable,
  GPURasterOccupancyFrontiersProps
} from './gpu-raster-occupancy-frontiers';
import {
  FRONTIER_GAIN_WORKGROUP_SIZE,
  FRONTIER_OCCUPANCY_FREE,
  FRONTIER_OCCUPANCY_UNKNOWN,
  getFrontierGainBitsetWordCount,
  type FrontierInformationGain
} from './occupancy-frontier-information-gain-parameters';

const OPERATION = 'GPURasterOccupancyFrontiers';
const MISSING_REPRESENTATIVE = `${GPU_RASTER_COMPONENT_NO_LABEL}u`;
// Published GPUReduction uses three 32-bit arrays for a 256-thread workgroup.
const REDUCTION_WORKGROUP_SIZE = 256;
const REDUCTION_WORKGROUP_WORD_COUNT = REDUCTION_WORKGROUP_SIZE * 3;

export function preflightFrontierInformationGain<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  capacity: number,
  informationGain: FrontierInformationGain
): void {
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  const rayWorkgroupWords = getFrontierGainBitsetWordCount(informationGain.maximumRayOffset) + 1;
  const workgroupWords =
    capacity > 0 ? Math.max(rayWorkgroupWords, REDUCTION_WORKGROUP_WORD_COUNT) : 1;
  validateMaximumCount(
    id,
    'informationGain workgroup storage bytes',
    workgroupWords * wordBytes,
    graph.device.limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  if (capacity === 0) return;
  validateRasterStorageBindings(graph, id, [], {
    'informationGain occupancy states': cellCount * wordBytes,
    'informationGain score and rank column': capacity * wordBytes
  });
  for (const [invocationCount, workgroupSize] of [
    [capacity * FRONTIER_GAIN_WORKGROUP_SIZE, FRONTIER_GAIN_WORKGROUP_SIZE],
    [capacity, REDUCTION_WORKGROUP_SIZE]
  ]) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: `${id} informationGain output.frontiers capacity`,
      bindings: [],
      invocationCount,
      workgroupSize
    });
  }
}

export function createFrontierInformationGainNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterOccupancyFrontiersProps['grid'],
  frontiers: GPURasterFrontierTable,
  informationGain: FrontierInformationGain,
  occupancyStates: GraphDataView<'uint32'> | undefined
) {
  const {rayOffsets, output} = informationGain;
  const {status, bestRepresentative, visibleUnknownCellCount} = output;
  const declarations = getRayOffsetSource(informationGain);
  const statusNode = createWGSLKernelNode(graph, {
    id: `${id}-information-gain-status`,
    operation: OPERATION,
    variant: 'sensor-completeness',
    bindings: [
      getWGSLKernelBinding('rayOffsets', rayOffsets),
      getWGSLKernelBinding('regionComplete', frontiers.status.complete),
      getWGSLKernelBinding('scoreComplete', status.complete, 'read_write'),
      getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
    ],
    invocationCount: FRONTIER_GAIN_WORKGROUP_SIZE,
    workgroupSize: FRONTIER_GAIN_WORKGROUP_SIZE,
    guardIndex: false,
    declarations: `${declarations}\nvar<workgroup> invalidRayCount: atomic<u32>;`,
    body: /* wgsl */ `for (var rayIndex = localInvocationIndex;
       rayIndex < RAY_COUNT; rayIndex += ${FRONTIER_GAIN_WORKGROUP_SIZE}u) {
    if (!isBoundedRay(getRayOffset(rayIndex))) { atomicAdd(&invalidRayCount, 1u); }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let rejectedRays = atomicLoad(&invalidRayCount);
    invalidCount[invalidCountOffset] = rejectedRays;
    let complete = rejectedRays == 0u && regionComplete[regionCompleteOffset] == 1u;
    scoreComplete[scoreCompleteOffset] = select(0u, 1u, complete);
  }`
  });
  if (!occupancyStates) {
    return [
      statusNode,
      createFillNode(graph, {
        id: `${id}-information-gain-best`,
        operation: OPERATION,
        view: bestRepresentative,
        type: 'u32',
        value: MISSING_REPRESENTATIVE
      })
    ];
  }

  const capacity = frontiers.ids.length;
  const groupId = `${id}-internal-information-gain`;
  const rowScratch = createTransientView(graph, `${groupId}-rows`, 'uint32', capacity);
  const maximumScore = createTransientView(graph, `${groupId}-maximum`, 'uint32', 1);
  return [
    statusNode,
    createFrontierRayNode(
      graph,
      id,
      grid,
      frontiers,
      informationGain,
      occupancyStates,
      rowScratch,
      declarations
    ),
    ...new GPUReduction({
      id: `${groupId}-max-score`,
      input: rowScratch,
      output: maximumScore,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-information-gain-publish`,
      operation: OPERATION,
      variant: 'scores-and-winning-candidates',
      bindings: [
        getWGSLKernelBinding('representatives', frontiers.ids),
        getWGSLKernelBinding('count', frontiers.status.count),
        getWGSLKernelBinding('maximumScore', maximumScore),
        getWGSLKernelBinding('rowScratch', rowScratch, 'read_write'),
        getWGSLKernelBinding('visibleUnknownCellCount', visibleUnknownCellCount, 'read_write')
      ],
      invocationCount: capacity,
      body: /* wgsl */ `var candidate = ${MISSING_REPRESENTATIVE};
  if (index < count[countOffset]) {
    let score = rowScratch[rowScratchOffset + index];
    visibleUnknownCellCount[visibleUnknownCellCountOffset + index] = score;
    if (score == maximumScore[maximumScoreOffset]) {
      candidate = representatives[representativesOffset + index];
    }
  }
  rowScratch[rowScratchOffset + index] = candidate;`
    }),
    ...new GPUReduction({
      id: `${groupId}-best`,
      input: rowScratch,
      output: bestRepresentative,
      operation: 'min'
    }).getCommandNodes(graph)
  ];
}

function createFrontierRayNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterOccupancyFrontiersProps['grid'],
  frontiers: GPURasterFrontierTable,
  informationGain: FrontierInformationGain,
  occupancyStates: GraphDataView<'uint32'>,
  rowScratch: GraphDataView<'uint32'>,
  rayOffsetSource: string
) {
  const {width, height} = grid;
  const {rayOffsets, maximumRayOffset, sensorRule} = informationGain;
  const bitsetWordCount = getFrontierGainBitsetWordCount(maximumRayOffset);
  const sideLength = maximumRayOffset * 2 + 1;
  return createWGSLKernelNode(graph, {
    id: `${id}-information-gain-rays`,
    operation: OPERATION,
    variant: sensorRule,
    bindings: [
      getWGSLKernelBinding('rayOffsets', rayOffsets),
      getWGSLKernelBinding('representatives', frontiers.ids),
      getWGSLKernelBinding('count', frontiers.status.count),
      getWGSLKernelBinding('occupancyStates', occupancyStates),
      getWGSLKernelBinding('rowScratch', rowScratch, 'read_write')
    ],
    invocationCount: frontiers.ids.length * FRONTIER_GAIN_WORKGROUP_SIZE,
    workgroupSize: FRONTIER_GAIN_WORKGROUP_SIZE,
    guardIndex: false,
    declarations: /* wgsl */ `${rayOffsetSource}
// WGSL initializes workgroup variables to zero independently for each representative and replay.
var<workgroup> seenUnknown: array<atomic<u32>, ${bitsetWordCount}>;
var<workgroup> visibleCount: atomic<u32>;

fn traceRay(origin: vec2i, endpointOffset: vec2i) {
  let extent = abs(endpointOffset);
  let direction = sign(endpointOffset);
  var crossed = vec2i(0);
  // Compare crossing times (2 * crossed + 1) / (2 * extent) by cross multiplication.
  var crossingOrder = vec2i(extent.y, extent.x);
  for (var crossing = 0i; crossing < 2i * MAXIMUM_RAY_OFFSET; crossing++) {
    if (all(crossed == extent)) { break; }
    let crossColumn = crossed.x < extent.x && (crossed.y == extent.y || crossingOrder.x <= crossingOrder.y);
    let crossRow = crossed.y < extent.y && (crossed.x == extent.x || crossingOrder.y <= crossingOrder.x);
    if (crossColumn) {
      crossed.x += 1i;
      crossingOrder.x += 2i * extent.y;
    }
    if (crossRow) {
      crossed.y += 1i;
      crossingOrder.y += 2i * extent.x;
    }
    let relativeCell = crossed * direction;
    let cell = origin + relativeCell;
    if (any(cell < vec2i(0)) || any(cell >= vec2i(${width}i, ${height}i))) { break; }
    let cellIndex = u32(cell.y) * ${width}u + u32(cell.x);
    let state = occupancyStates[occupancyStatesOffset + cellIndex];
    if (state == ${FRONTIER_OCCUPANCY_UNKNOWN}u) {
      let localCell = vec2u(relativeCell + vec2i(MAXIMUM_RAY_OFFSET));
      let bitIndex = localCell.y * ${sideLength}u + localCell.x;
      let bit = 1u << (bitIndex % 32u);
      let previous = atomicOr(&seenUnknown[bitIndex / 32u], bit);
      if ((previous & bit) == 0u) { atomicAdd(&visibleCount, 1u); }
      ${sensorRule === 'first-unknown' ? 'break;' : ''}
    } else if (state != ${FRONTIER_OCCUPANCY_FREE}u) {
      break;
    }
  }
}`,
    body: /* wgsl */ `if (workgroupIndex >= INVOCATION_COUNT / ${FRONTIER_GAIN_WORKGROUP_SIZE}u) { return; }
  if (workgroupIndex < count[countOffset]) {
    let representative = representatives[representativesOffset + workgroupIndex];
    let origin = vec2i(i32(representative % ${width}u), i32(representative / ${width}u));
    for (var rayIndex = localInvocationIndex;
         rayIndex < RAY_COUNT; rayIndex += ${FRONTIER_GAIN_WORKGROUP_SIZE}u) {
      let endpointOffset = getRayOffset(rayIndex);
      if (isBoundedRay(endpointOffset)) { traceRay(origin, endpointOffset); }
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    rowScratch[rowScratchOffset + workgroupIndex] = atomicLoad(&visibleCount);
  }`
  });
}

function getRayOffsetSource({rayOffsets, maximumRayOffset}: FrontierInformationGain): string {
  return /* wgsl */ `const RAY_COUNT = ${rayOffsets.length}u;
const MAXIMUM_RAY_OFFSET = ${maximumRayOffset}i;
fn getRayOffset(rayIndex: u32) -> vec2i {
  let word = rayOffsetsOffset + rayIndex * 2u;
  return vec2i(rayOffsets[word], rayOffsets[word + 1u]);
}
fn isBoundedRay(endpointOffset: vec2i) -> bool {
  return all(endpointOffset >= vec2i(-MAXIMUM_RAY_OFFSET)) &&
    all(endpointOffset <= vec2i(MAXIMUM_RAY_OFFSET));
}`;
}
