// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSegmentedSort, type GPUSortSegment} from '@luma.gl/graph/gpu-primitives';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  RADIATION_MERGE_BODY_WGSL,
  RADIATION_MERGE_DECLARATIONS_WGSL
} from '../../gpu-spatial-analysis/radiation-flow-model/radiation-flow-model-kernels';
import {
  RADIATION_MAXIMUM_SEGMENT_SORT_NODES,
  RADIATION_SORT_RUN_WIDTH
} from '../../gpu-spatial-analysis/radiation-flow-model/radiation-flow-model-nodes';
import {
  FLOW_SMOOTHING_BLOCK_WIDTH,
  FLOW_SMOOTHING_MAXIMUM_BLOCK_COUNT,
  FLOW_SMOOTHING_MEAN_STATE_WORD_COUNT,
  FLOW_SMOOTHING_RADIUS_BLOCK_WGSL,
  FLOW_SMOOTHING_RADIUS_CANDIDATES_WGSL,
  FLOW_SMOOTHING_RADIUS_SUMMARY_WGSL,
  FLOW_SMOOTHING_SUMMARY_WORD_COUNT,
  FLOW_SMOOTHING_SUPPORT_WGSL,
  FLOW_SMOOTHING_TILED_MEAN_DECLARATIONS_WGSL,
  getTiledFlowSmoothingMeanWGSL
} from './kernel-flow-smoothing-tiled-kernels';

/** Keeps reused scratch small and a full-width sort bucket below 2,047 WGSL constructors. */
const ORIGINS_PER_TILE = 64;
/** The radius candidate stage binds keys, zone IDs, weights, parameters, summaries and output. */
const TILED_STORAGE_BINDING_COUNT = 6;
const BYTES_PER_WORD = Uint32Array.BYTES_PER_ELEMENT;

export type TiledFlowSmoothingPlan = {
  zoneCount: number;
  tileOriginCount: number;
  tilePairCount: number;
  blockCount: number;
  tileBlockCount: number;
  commandNodeCount: number;
  scratchByteLengths: Readonly<Record<string, number>>;
};

export function getTiledFlowSmoothingPlan(zoneCount: number): TiledFlowSmoothingPlan {
  const tileOriginCount = Math.min(ORIGINS_PER_TILE, zoneCount);
  const tilePairCount = tileOriginCount * zoneCount;
  const blockCount = Math.ceil(zoneCount / FLOW_SMOOTHING_BLOCK_WIDTH);
  const tileBlockCount = tileOriginCount * blockCount;
  const mergeCount = Math.ceil(Math.log2(zoneCount / RADIATION_SORT_RUN_WIDTH));
  const tileCount = Math.ceil(zoneCount / tileOriginCount);
  return {
    zoneCount,
    tileOriginCount,
    tilePairCount,
    blockCount,
    tileBlockCount,
    // One support node, then per tile: keys, local sort, merges, summaries, candidates,
    // radius output, and one node per neighbour block in each weighted pass.
    commandNodeCount:
      1 + tileCount * (4 + RADIATION_MAXIMUM_SEGMENT_SORT_NODES + mergeCount + 2 * blockCount),
    scratchByteLengths: {
      'zoneCount-derived tile distance keys': tilePairCount * BYTES_PER_WORD,
      'zoneCount-derived tile distance zone IDs': tilePairCount * BYTES_PER_WORD,
      'zoneCount-derived exact block totals':
        tileBlockCount * FLOW_SMOOTHING_SUMMARY_WORD_COUNT * BYTES_PER_WORD,
      'zoneCount-derived tile radius candidates': tileBlockCount * 2 * BYTES_PER_WORD,
      'zoneCount-derived weight support': zoneCount * blockCount * 2 * BYTES_PER_WORD,
      'zoneCount-derived tile weighted state':
        tilePairCount * FLOW_SMOOTHING_MEAN_STATE_WORD_COUNT * BYTES_PER_WORD,
      'zoneCount-derived tile origin means': tilePairCount * BYTES_PER_WORD
    }
  };
}

export function preflightTiledFlowSmoothing<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: TiledFlowSmoothingPlan,
  completenessBindingCount: number,
  pairCapacity: number
): void {
  const {limits} = graph.device;
  validateMaximumCount(
    id,
    'flows and output required storage bindings',
    Math.max(TILED_STORAGE_BINDING_COUNT, completenessBindingCount),
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'zoneCount-derived local sort workgroup storage bytes',
    2 * RADIATION_SORT_RUN_WIDTH * BYTES_PER_WORD,
    limits.maxComputeWorkgroupStorageSize
  );
  // The dense kernel matrix is the largest transient allocation, including for pair input.
  validateMaximumCount(
    id,
    'zoneCount-derived dense buffer byteLength',
    plan.zoneCount ** 2 * BYTES_PER_WORD,
    limits.maxBufferSize
  );
  // In the full-width sort bucket, a short final run can still round up to the full width.
  const sortInvocationCount =
    plan.tileOriginCount *
    Math.ceil(plan.zoneCount / RADIATION_SORT_RUN_WIDTH) *
    RADIATION_SORT_RUN_WIDTH;
  preflightWGSLKernelNode(graph, {
    id: `${id} zoneCount-derived local sort`,
    operation: id,
    bindings: [],
    invocationCount: sortInvocationCount,
    workgroupSize: RADIATION_SORT_RUN_WIDTH
  });
  const maximumInvocationCount = Math.max(plan.zoneCount ** 2, pairCapacity);
  preflightWGSLKernelNode(graph, {
    id: `${id} zoneCount-derived dispatch`,
    operation: id,
    bindings: [],
    invocationCount: maximumInvocationCount,
    workgroupSize: getAutomaticWGSLKernelWorkgroupSize(maximumInvocationCount)
  });
}

type TileDistanceRun = {
  distances: GraphDataView<'uint32'>;
  destinations: GraphDataView<'uint32'>;
};

function getFlowSmoothingSortSegments(zoneCount: number, originCount: number): GPUSortSegment[] {
  const segments: GPUSortSegment[] = [];
  for (let origin = 0; origin < originCount; origin++) {
    for (let first = 0; first < zoneCount; first += RADIATION_SORT_RUN_WIDTH) {
      const offset = origin * zoneCount + first;
      segments.push({
        keysOffset: offset,
        valuesOffset: offset,
        outputKeysOffset: offset,
        outputValuesOffset: offset,
        length: Math.min(RADIATION_SORT_RUN_WIDTH, zoneCount - first)
      });
    }
  }
  return segments;
}

export function createTiledFlowSmoothingRadiusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  settings: {
    id: string;
    operation: string;
    plan: TiledFlowSmoothingPlan;
    positions: GraphDataView<'float32x2'>;
    locationWeights: GraphDataView<'float32'>;
    parameters: GraphDataView<'float32'>;
    radii: GraphDataView<'float32'>;
    distanceSource: string;
  }
): GPUCommandNode<Parameters>[] {
  const {id, operation, plan, positions, locationWeights, parameters, radii, distanceSource} =
    settings;
  const {zoneCount, tileOriginCount, tilePairCount, blockCount, tileBlockCount} = plan;
  const summaries = createTransientView(
    graph,
    `${id}-radius-summaries`,
    'uint32',
    tileBlockCount * FLOW_SMOOTHING_SUMMARY_WORD_COUNT
  );
  const candidates = createTransientView(
    graph,
    `${id}-radius-candidates`,
    'uint32x2',
    tileBlockCount
  );
  const createRun = (run: number): TileDistanceRun => ({
    distances: createTransientView(graph, `${id}-distance-keys-${run}`, 'uint32', tilePairCount),
    destinations: createTransientView(graph, `${id}-distance-zones-${run}`, 'uint32', tilePairCount)
  });
  const unsorted = createRun(0);
  const locallySorted = createRun(1);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const blockConstants = {ZONE_COUNT: zoneCount, BLOCK_COUNT: blockCount};
  for (let firstOrigin = 0; firstOrigin < zoneCount; firstOrigin += tileOriginCount) {
    const tileId = `${id}-radius-tile-${firstOrigin}`;
    const originCount = Math.min(tileOriginCount, zoneCount - firstOrigin);
    const pairCount = originCount * zoneCount;
    const radiusBlockCount = originCount * blockCount;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${tileId}-keys`,
        operation,
        variant: 'tiled-distance-keys',
        invocationCount: pairCount,
        constants: {ZONE_COUNT: zoneCount, FIRST_ORIGIN: firstOrigin},
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('distances', unsorted.distances, 'read_write'),
          getWGSLKernelBinding('destinations', unsorted.destinations, 'read_write')
        ],
        declarations: `${distanceSource}
override ZONE_COUNT: u32;
override FIRST_ORIGIN: u32;`,
        body: /* wgsl */ `
  let origin = FIRST_ORIGIN + index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  let distanceKey = bitcast<u32>(rowDistance(origin, destination)) & 0x7fffffffu;
  // Nonnegative distances sort in unsigned bit order; either zero maps to the same key.
  distances[distancesOffset + index] = distanceKey;
  destinations[destinationsOffset + index] = destination;`
      }),
      ...new GPUSegmentedSort({
        id: `${tileId}-local-sort`,
        keys: unsorted.distances,
        values: unsorted.destinations,
        outputKeys: locallySorted.distances,
        outputValues: locallySorted.destinations,
        segments: getFlowSmoothingSortSegments(zoneCount, originCount)
      }).getCommandNodes(graph)
    );

    let sorted = locallySorted;
    let merged = unsorted;
    for (let runWidth = RADIATION_SORT_RUN_WIDTH; runWidth < zoneCount; runWidth *= 2) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${tileId}-merge-${runWidth}`,
          operation,
          variant: 'tiled-distance-merge',
          invocationCount: pairCount,
          constants: {ZONE_COUNT: zoneCount, RUN_WIDTH: runWidth},
          bindings: [
            getWGSLKernelBinding('sortedDistances', sorted.distances),
            getWGSLKernelBinding('sortedDestinations', sorted.destinations),
            getWGSLKernelBinding('mergedDistances', merged.distances, 'read_write'),
            getWGSLKernelBinding('mergedDestinations', merged.destinations, 'read_write')
          ],
          declarations: RADIATION_MERGE_DECLARATIONS_WGSL,
          body: RADIATION_MERGE_BODY_WGSL
        })
      );
      [sorted, merged] = [merged, sorted];
    }

    const prefixInputs = [
      getWGSLKernelBinding('sortedDistances', sorted.distances),
      getWGSLKernelBinding('sortedDestinations', sorted.destinations),
      {name: 'locationWeights', view: locationWeights, type: 'u32', access: 'read'} as const
    ];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${tileId}-summaries`,
        operation,
        variant: 'tiled-radius-summaries',
        invocationCount: radiusBlockCount,
        constants: blockConstants,
        bindings: [...prefixInputs, getWGSLKernelBinding('summaries', summaries, 'read_write')],
        declarations: FLOW_SMOOTHING_RADIUS_BLOCK_WGSL,
        body: FLOW_SMOOTHING_RADIUS_SUMMARY_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${tileId}-first-shells`,
        operation,
        variant: 'tiled-radius-candidates',
        invocationCount: radiusBlockCount,
        constants: blockConstants,
        bindings: [
          ...prefixInputs,
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          getWGSLKernelBinding('summaries', summaries),
          getWGSLKernelBinding('candidates', candidates, 'read_write')
        ],
        declarations: FLOW_SMOOTHING_RADIUS_BLOCK_WGSL,
        body: FLOW_SMOOTHING_RADIUS_CANDIDATES_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${tileId}-publish`,
        operation,
        variant: 'tiled-radius-publish',
        invocationCount: originCount,
        constants: {BLOCK_COUNT: blockCount, FIRST_ORIGIN: firstOrigin},
        bindings: [
          getWGSLKernelBinding('candidates', candidates),
          getWGSLKernelBinding('radii', radii, 'read_write')
        ],
        declarations: 'override BLOCK_COUNT: u32;\noverride FIRST_ORIGIN: u32;',
        body: /* wgsl */ `
  var best = 0xffffffffu;
  var farthest = 0u;
  for (var blockIndex = 0u; blockIndex < ${FLOW_SMOOTHING_MAXIMUM_BLOCK_COUNT}u; blockIndex++) {
    if (blockIndex >= BLOCK_COUNT) { break; }
    let word = candidatesOffset + (index * BLOCK_COUNT + blockIndex) * 2u;
    best = min(best, candidates[word]);
    farthest = max(farthest, candidates[word + 1u]);
  }
  radii[radiiOffset + FIRST_ORIGIN + index] = bitcast<f32>(select(best, farthest, best == 0xffffffffu));`
      })
    );
  }
  return nodes;
}

export function createTiledFlowSmoothingMeanNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  settings: {
    id: string;
    operation: string;
    plan: TiledFlowSmoothingPlan;
    kernelWeights: GraphDataView<'float32'>;
    matrix: GraphDataView<'float32'>;
    smoothed: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, operation, plan, kernelWeights, matrix, smoothed} = settings;
  const {zoneCount, tileOriginCount, tilePairCount, blockCount} = plan;
  const support = createTransientView(
    graph,
    `${id}-weight-support`,
    'uint32x2',
    zoneCount * blockCount
  );
  const meanState = createTransientView(
    graph,
    `${id}-tile-weighted-state`,
    'uint32',
    tilePairCount * FLOW_SMOOTHING_MEAN_STATE_WORD_COUNT
  );
  const rowSmoothed = createTransientView(
    graph,
    `${id}-tile-origin-means`,
    'float32',
    tilePairCount
  );
  const blockDeclarations = /* wgsl */ `
override ZONE_COUNT: u32;
override BLOCK_COUNT: u32;
const BLOCK_WIDTH: u32 = ${FLOW_SMOOTHING_BLOCK_WIDTH}u;`;
  const constants = {ZONE_COUNT: zoneCount, BLOCK_COUNT: blockCount};
  const weightsBinding = getWGSLKernelBinding('kernelWeights', kernelWeights);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-tiled-weight-support`,
      operation,
      variant: 'tiled-weight-support',
      invocationCount: zoneCount * blockCount,
      constants,
      bindings: [weightsBinding, getWGSLKernelBinding('support', support, 'read_write')],
      declarations: blockDeclarations,
      body: FLOW_SMOOTHING_SUPPORT_WGSL
    })
  ];
  for (let firstOrigin = 0; firstOrigin < zoneCount; firstOrigin += tileOriginCount) {
    const originCount = Math.min(tileOriginCount, zoneCount - firstOrigin);
    for (const pass of ['origins', 'destinations'] as const) {
      const origins = pass === 'origins';
      const bindings = [
        weightsBinding,
        getWGSLKernelBinding('support', support),
        {
          name: 'values',
          view: origins ? matrix : rowSmoothed,
          type: 'u32',
          access: 'read'
        } as const,
        getWGSLKernelBinding('meanState', meanState, 'read_write'),
        {
          name: 'means',
          view: origins ? rowSmoothed : smoothed,
          type: 'u32',
          access: 'read_write'
        } as const
      ];
      for (let block = 0; block < blockCount; block++) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-mean-tile-${firstOrigin}-${pass}-${block}`,
            operation,
            variant: `tiled-${pass}`,
            invocationCount: originCount * zoneCount,
            constants: {...constants, FIRST_ORIGIN: firstOrigin, BLOCK: block},
            bindings,
            declarations: `${blockDeclarations}
${FLOW_SMOOTHING_TILED_MEAN_DECLARATIONS_WGSL}`,
            body: getTiledFlowSmoothingMeanWGSL(pass)
          })
        );
      }
    }
  }
  return nodes;
}
