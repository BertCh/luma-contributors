// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

const OPERATION = 'GPURasterZonalStatistics';
const WORKGROUP_SIZE = 256;
const CELLS_PER_PAIR_BLOCK = 4096;
const MAXIMUM_PAIR_PARTIAL_BYTES = 4 * 1024 * 1024;
const MAXIMUM_PAIR_WORKGROUPS = Math.floor(0xffffffff / WORKGROUP_SIZE);
const PAIR_BYTE_LENGTH = 2 * Float32Array.BYTES_PER_ELEMENT;

/** Scaled, nonnegative reliability-weight pairs. Requires IS_FINITE_VALUE_WGSL. @internal */
export const RASTER_WEIGHT_PAIRS_WGSL = /* wgsl */ `
fn needsWeightPairs(weight: f32, squaredWeight: f32, denominator: f32) -> bool {
  // Switch when subtraction can lose at least eight bits or squaring leaves the normal range.
  return weight > 0.0 && isFiniteValue(weight) &&
    (!isFiniteValue(squaredWeight) || bitcast<u32>(squaredWeight) < 0x00800000u ||
      denominator <= weight * 0.00390625);
}

struct WeightPairs {
  weight: f32,
  denominator: f32,
}

fn mergeWeightPairs(first: WeightPairs, second: WeightPairs, totalWeight: f32) -> WeightPairs {
  // Each partial carries W and 2 * P / totalWeight, where P is its sum of distinct pair products.
  // Merge with the cross term. Divide the larger factor first to preserve tiny weights and
  // avoid ever forming a product of two large weights.
  let largerShare = max(first.weight, second.weight) / totalWeight;
  let cross = (2.0 * largerShare) * min(first.weight, second.weight);
  return WeightPairs(first.weight + second.weight, first.denominator + second.denominator + cross);
}`;

/** Scratch and command budget for the data-dependent pair path. @internal */
export type RasterWeightDenominatorPlan = ReturnType<typeof getRasterWeightDenominatorPlan>;

/** The sorted path uses its existing order. The atomic path visits fixed cell blocks per flagged zone. @internal */
export function getRasterWeightDenominatorPlan(
  cellCount: number,
  zoneCapacity: number,
  sorted: boolean,
  storageByteLimit: number
) {
  const blockCount = sorted
    ? 1
    : Math.max(
        1,
        Math.min(
          Math.ceil(cellCount / CELLS_PER_PAIR_BLOCK),
          Math.floor(
            Math.min(MAXIMUM_PAIR_PARTIAL_BYTES, storageByteLimit) /
              (zoneCapacity * PAIR_BYTE_LENGTH)
          )
        )
      );
  const partialCount = blockCount > 1 ? zoneCapacity * blockCount : 0;
  return {
    blockCount,
    cellsPerBlock: Math.floor(cellCount / blockCount),
    extraCells: cellCount % blockCount,
    partialCount,
    partialByteLength: partialCount * PAIR_BYTE_LENGTH,
    commandCount: blockCount > 1 ? 6 : 4
  };
}

type WeightDenominatorViews = {
  id: string;
  zones: GraphDataView<'uint32'>;
  ordering?: {
    sortedRows: GraphDataView<'uint32'>;
    segmentOffsets: GraphDataView<'uint32'>;
  };
  plan: RasterWeightDenominatorPlan;
  weights: GraphDataView<'float32'>;
  validCount: GraphDataView<'uint32'>;
  weightSum: GraphDataView<'float32'>;
  weightSquareSums: GraphDataView<'float32'>;
  weightDenominators: GraphDataView<'float32'>;
};

/** Computes the ordinary divisor and dispatches pair reductions only for exceptional zones. @internal */
export function getRasterWeightDenominatorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  views: WeightDenominatorViews
): GPUCommandNode<Parameters>[] {
  const {id, ordering, plan, weights, weightSum, weightSquareSums, weightDenominators} = views;
  const zoneCapacity = weightDenominators.length;
  const flaggedCount = createTransientView(graph, `${id}-weight-pair-count`, 'uint32', 1);
  const flaggedZones = createTransientView(
    graph,
    `${id}-weight-pair-zones`,
    'uint32',
    zoneCapacity
  );
  const nodes = [
    createFillNode<Parameters>(graph, {
      id: `${id}-weight-pair-reset`,
      operation: OPERATION,
      view: flaggedCount,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-weight-denominators`,
      operation: OPERATION,
      invocationCount: zoneCapacity,
      bindings: [
        {name: 'weightSums', view: weightSum, type: 'f32', access: 'read'},
        {name: 'weightSquareSums', view: weightSquareSums, type: 'f32', access: 'read'},
        {name: 'valueCounts', view: views.validCount, type: 'u32', access: 'read'},
        {name: 'weightDenominators', view: weightDenominators, type: 'f32', access: 'read_write'},
        {name: 'flaggedZones', view: flaggedZones, type: 'u32', access: 'read_write'},
        {name: 'flaggedCount', view: flaggedCount, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}${RASTER_WEIGHT_PAIRS_WGSL}`,
      body: `let weightSum = weightSums[weightSumsOffset + index];
  var denominator = 0.0;
  if (weightSum != 0.0) {
    let squaredWeight = weightSquareSums[weightSquareSumsOffset + index];
    denominator = weightSum - squaredWeight / weightSum;
    if (valueCounts[valueCountsOffset + index] >= 2u && needsWeightPairs(weightSum, squaredWeight, denominator)) {
      let slot = atomicAdd(&flaggedCount[flaggedCountOffset], 1u);
      flaggedZones[flaggedZonesOffset + slot] = index;
    }
  }
  weightDenominators[weightDenominatorsOffset + index] = denominator;`
    })
  ];
  const partials = plan.partialCount
    ? createTransientView(graph, `${id}-weight-pair-partials`, 'float32', plan.partialCount * 2)
    : undefined;
  const scratchWrite: WGSLKernelBinding = partials
    ? {name: 'blockPairs', view: partials, type: 'f32', access: 'read_write'}
    : {name: 'weightDenominators', view: weightDenominators, type: 'f32', access: 'read_write'};
  nodes.push(
    ...getWeightPairWorkgroupNodes(graph, {
      id: `${id}-weight-pair-reduce`,
      flaggedCount,
      flaggedZones,
      weightSum,
      blocksPerZone: plan.blockCount,
      bindings: [
        {name: 'weights', view: weights, type: 'f32', access: 'read'},
        ...(ordering
          ? ([
              {name: 'sortedRows', view: ordering.sortedRows, type: 'u32', access: 'read'},
              {name: 'segmentOffsets', view: ordering.segmentOffsets, type: 'u32', access: 'read'}
            ] as const)
          : ([{name: 'zones', view: views.zones, type: 'u32', access: 'read'}] as const)),
        scratchWrite
      ],
      accumulate: ordering
        ? `let begin = segmentOffsets[segmentOffsetsOffset + zone];
    let end = segmentOffsets[segmentOffsetsOffset + zone + 1u];
    for (var row = begin + localInvocationIndex; row < end; row += ${WORKGROUP_SIZE}u) {
      let cell = sortedRows[sortedRowsOffset + row];
      let cellWeight = weights[weightsOffset + cell];
      if (cellWeight > 0.0) {
        pairs = mergeWeightPairs(pairs, WeightPairs(cellWeight, 0.0), totalWeight);
      }
    }`
        : `let block = task % ${plan.blockCount}u;
    let begin = block * ${plan.cellsPerBlock}u + min(block, ${plan.extraCells}u);
    let end = begin + ${plan.cellsPerBlock}u + u32(block < ${plan.extraCells}u);
    for (var cell = begin + localInvocationIndex; cell < end; cell += ${WORKGROUP_SIZE}u) {
      if (zones[zonesOffset + cell] == zone) {
        let cellWeight = weights[weightsOffset + cell];
        if (cellWeight > 0.0) {
          pairs = mergeWeightPairs(pairs, WeightPairs(cellWeight, 0.0), totalWeight);
        }
      }
    }`,
      publish: partials
        ? `blockPairs[blockPairsOffset + task * 2u] = partialPairs[0].weight;
      blockPairs[blockPairsOffset + task * 2u + 1u] = partialPairs[0].denominator;`
        : 'weightDenominators[weightDenominatorsOffset + zone] = partialPairs[0].denominator;'
    })
  );
  if (partials) {
    nodes.push(
      ...getWeightPairWorkgroupNodes(graph, {
        id: `${id}-weight-pair-merge`,
        flaggedCount,
        flaggedZones,
        weightSum,
        blocksPerZone: 1,
        bindings: [
          {name: 'blockPairs', view: partials, type: 'f32', access: 'read'},
          {name: 'weightDenominators', view: weightDenominators, type: 'f32', access: 'read_write'}
        ],
        accumulate: `let begin = task * ${plan.blockCount}u;
    let end = begin + ${plan.blockCount}u;
    for (var block = begin + localInvocationIndex; block < end; block += ${WORKGROUP_SIZE}u) {
      let offset = blockPairsOffset + block * 2u;
      pairs = mergeWeightPairs(pairs, WeightPairs(blockPairs[offset], blockPairs[offset + 1u]), totalWeight);
    }`,
        publish:
          'weightDenominators[weightDenominatorsOffset + zone] = partialPairs[0].denominator;'
      })
    );
  }
  return nodes;
}

/** A fixed tree per cell block, or per zone when merging the block partials. */
function getWeightPairWorkgroupNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    flaggedCount: GraphDataView<'uint32'>;
    flaggedZones: GraphDataView<'uint32'>;
    weightSum: GraphDataView<'float32'>;
    blocksPerZone: number;
    bindings: readonly WGSLKernelBinding[];
    accumulate: string;
    publish: string;
  }
): GPUCommandNode<Parameters>[] {
  const {id, flaggedCount, flaggedZones, weightSum, blocksPerZone} = props;
  const maximumDispatchedZones = Math.min(
    flaggedZones.length,
    Math.floor(MAXIMUM_PAIR_WORKGROUPS / blocksPerZone)
  );
  const workgroupCount = maximumDispatchedZones * blocksPerZone;
  const dispatch = createWGSLActiveCountDispatch<Parameters>(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    count: flaggedCount,
    maximumItemCount: maximumDispatchedZones,
    invocationsPerItem: blocksPerZone * WORKGROUP_SIZE,
    workgroupSize: WORKGROUP_SIZE
  });
  return [
    dispatch.updateNode,
    createWGSLKernelNode<Parameters>(graph, {
      id,
      operation: OPERATION,
      invocationCount: workgroupCount * WORKGROUP_SIZE,
      workgroupSize: WORKGROUP_SIZE,
      guardIndex: false,
      condition: dispatch.condition,
      bindings: [
        {name: 'flaggedCount', view: flaggedCount, type: 'u32', access: 'read'},
        {name: 'flaggedZones', view: flaggedZones, type: 'u32', access: 'read'},
        {name: 'weightSums', view: weightSum, type: 'f32', access: 'read'},
        ...props.bindings
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}${RASTER_WEIGHT_PAIRS_WGSL}
var<workgroup> activeTaskCount: u32;
var<workgroup> partialPairs: array<WeightPairs, ${WORKGROUP_SIZE}>;`,
      body: `if (workgroupIndex >= ${workgroupCount}u) { return; }
  if (localInvocationIndex == 0u) {
    activeTaskCount = flaggedCount[flaggedCountOffset] * ${blocksPerZone}u;
  }
  let taskCount = workgroupUniformLoad(&activeTaskCount);
  for (var task = workgroupIndex; task < taskCount; task += ${workgroupCount}u) {
    let zone = flaggedZones[flaggedZonesOffset + task / ${blocksPerZone}u];
    let totalWeight = weightSums[weightSumsOffset + zone];
    var pairs = WeightPairs(0.0, 0.0);
    ${props.accumulate}
    partialPairs[localInvocationIndex] = pairs;
    workgroupBarrier();
    for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
      if (localInvocationIndex < stride) {
        partialPairs[localInvocationIndex] = mergeWeightPairs(
          partialPairs[localInvocationIndex], partialPairs[localInvocationIndex + stride], totalWeight);
      }
      workgroupBarrier();
    }
    if (localInvocationIndex == 0u) {
      ${props.publish}
    }
    workgroupBarrier();
    if (taskCount - task <= ${workgroupCount}u) { break; }
  }`
    })
  ];
}
