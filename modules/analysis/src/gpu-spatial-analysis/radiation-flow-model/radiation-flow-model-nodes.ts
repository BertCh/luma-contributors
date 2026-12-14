// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedSort, type GPUSortSegment} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getMovementDistanceWGSL} from '../trajectory-staypoints/movement-common';
import type {GPUScalableRadiationFlowModelProps} from './gpu-scalable-radiation-flow-model';
import {
  RADIATION_DISTANCE_KEYS_WGSL,
  RADIATION_FLOW_BODY_WGSL,
  RADIATION_FLOW_DECLARATIONS_WGSL,
  RADIATION_MERGE_BODY_WGSL,
  RADIATION_MERGE_DECLARATIONS_WGSL,
  RADIATION_POPULATION_WGSL,
  RADIATION_PREFIX_BODY_WGSL
} from './radiation-flow-model-kernels';

export const SCALABLE_RADIATION_OPERATION = 'GPUScalableRadiationFlowModel';
/** Longest local run accepted by published GPUSegmentedSort. */
export const RADIATION_SORT_RUN_WIDTH = 256;
/** Published ceiling of one dispatch per padded width (2, 4, …, 256). */
export const RADIATION_MAXIMUM_SEGMENT_SORT_NODES = 8;
/** Largest kernel binding count, used by flow publication. */
export const RADIATION_FLOW_STORAGE_BINDING_COUNT = 7;

const RADIATION_PLANAR_DISTANCE_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
fn rowDistance(first: u32, second: u32) -> f32 {
  let firstOffset = positionsOffset + 2u * first;
  let secondOffset = positionsOffset + 2u * second;
  let firstPosition = vec2f(positions[firstOffset], positions[firstOffset + 1u]);
  let secondPosition = vec2f(positions[secondOffset], positions[secondOffset + 1u]);
  return convertPlanarDistanceValue(
    getPlanarDistanceVectorLength(getPlanarDistanceVector(firstPosition, secondPosition)));
}
`;

type DistanceRun = {
  distances: GraphDataView<'uint32'>;
  destinations: GraphDataView<'uint32'>;
};

export type RadiationTileScratch = {
  runs: readonly [DistanceRun, DistanceRun];
  prefixes: readonly [GraphDataView<'float32x2'>, GraphDataView<'float32x2'>];
  invalidGlobal: GraphDataView<'uint32'>;
};

/** Records one origin tile in the same scratch as the previous and next tiles. */
export function getRadiationTileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  settings: {
    id: string;
    props: GPUScalableRadiationFlowModelProps;
    zoneCount: number;
    firstOrigin: number;
    originCount: number;
    sphereRadius: number | undefined;
    scratch: RadiationTileScratch;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {id, firstOrigin, originCount, zoneCount, props, sphereRadius, scratch} = settings;
  const {runs, prefixes, invalidGlobal} = scratch;
  const invocationCount = originCount * zoneCount;
  const operation = SCALABLE_RADIATION_OPERATION;
  const segments: GPUSortSegment[] = [];
  for (let origin = 0; origin < originCount; origin++) {
    for (let runStart = 0; runStart < zoneCount; runStart += RADIATION_SORT_RUN_WIDTH) {
      const offset = origin * zoneCount + runStart;
      segments.push({
        keysOffset: offset,
        valuesOffset: offset,
        outputKeysOffset: offset,
        outputValuesOffset: offset,
        length: Math.min(RADIATION_SORT_RUN_WIDTH, zoneCount - runStart)
      });
    }
  }
  const localSort = new GPUSegmentedSort({
    id: `${id}-local-sort`,
    keys: runs[0].distances,
    values: runs[0].destinations,
    outputKeys: runs[1].distances,
    outputValues: runs[1].destinations,
    segments
  });
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-distance-keys`,
      operation,
      variant: 'distance-keys',
      invocationCount,
      constants: {ZONE_COUNT: zoneCount, FIRST_ORIGIN: firstOrigin},
      bindings: [
        getWGSLKernelBinding('positions', props.positions),
        getWGSLKernelBinding('invalidGlobal', invalidGlobal),
        getWGSLKernelBinding('distances', runs[0].distances, 'read_write'),
        getWGSLKernelBinding('destinations', runs[0].destinations, 'read_write')
      ],
      declarations: /* wgsl */ `
override ZONE_COUNT: u32;
override FIRST_ORIGIN: u32;
${RADIATION_DISTANCE_KEYS_WGSL}
${sphereRadius === undefined ? RADIATION_PLANAR_DISTANCE_WGSL : getMovementDistanceWGSL(sphereRadius)}`,
      body: /* wgsl */ `
  let origin = FIRST_ORIGIN + index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  var key = RADIATION_SELF_DISTANCE;
  if (destination != origin) {
    key = 0u;
    if (invalidGlobal[invalidGlobalOffset] == 0u) {
      let bits = bitcast<u32>(rowDistance(origin, destination)) & 0x7fffffffu;
      key = select(bits, RADIATION_UNKNOWN_DISTANCE, bits > 0x7f800000u);
    }
  }
  distances[distancesOffset + index] = key;
  destinations[destinationsOffset + index] = destination;`
    }),
    ...localSort.getCommandNodes(graph)
  ];

  let sorted = runs[1];
  let merged = runs[0];
  for (let runWidth = RADIATION_SORT_RUN_WIDTH; runWidth < zoneCount; runWidth *= 2) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-merge-${runWidth}`,
        operation,
        variant: 'merge-distance-runs',
        invocationCount,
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

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-seed-prefix`,
      operation,
      variant: 'seed-population-prefix',
      invocationCount,
      constants: {ZONE_COUNT: zoneCount, FIRST_ORIGIN: firstOrigin},
      bindings: [
        getWGSLKernelBinding('sortedDestinations', sorted.destinations),
        {name: 'populations', view: props.populations, type: 'u32', access: 'read'},
        getWGSLKernelBinding('populationPrefix', prefixes[0], 'read_write')
      ],
      declarations: /* wgsl */ `
override ZONE_COUNT: u32;
override FIRST_ORIGIN: u32;
${RADIATION_POPULATION_WGSL}`,
      body: /* wgsl */ `
  let origin = FIRST_ORIGIN + index / ZONE_COUNT;
  let destination = sortedDestinations[sortedDestinationsOffset + index];
  let bits = select(populations[populationsOffset + destination], 0u, origin == destination);
  let population = getRadiationPopulation(bits);
  let word = populationPrefixOffset + index * 2u;
  populationPrefix[word] = population.x;
  populationPrefix[word + 1u] = population.y;`
    })
  );

  // Fixed doubling schedule. Every pass doubles the covered interval, clipped to the row start.
  let [populationPrefix, nextPrefix] = prefixes;
  for (let stride = 1; stride < zoneCount; stride *= 2) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prefix-${stride}`,
        operation,
        variant: 'population-prefix',
        invocationCount,
        constants: {ZONE_COUNT: zoneCount, PREFIX_STRIDE: stride},
        bindings: [
          getWGSLKernelBinding('previousPrefix', populationPrefix),
          getWGSLKernelBinding('nextPrefix', nextPrefix, 'read_write')
        ],
        declarations: /* wgsl */ `
override ZONE_COUNT: u32;
override PREFIX_STRIDE: u32;
${RADIATION_POPULATION_WGSL}`,
        body: RADIATION_PREFIX_BODY_WGSL
      })
    );
    [populationPrefix, nextPrefix] = [nextPrefix, populationPrefix];
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-flows`,
      operation,
      variant: 'publish-flows',
      invocationCount,
      constants: {
        ZONE_COUNT: zoneCount,
        FIRST_ORIGIN: firstOrigin,
        FINITE_SIZE: Number(props.normalization === 'finite-size')
      },
      bindings: [
        getWGSLKernelBinding('sortedDistances', sorted.distances),
        getWGSLKernelBinding('sortedDestinations', sorted.destinations),
        getWGSLKernelBinding('populationPrefix', populationPrefix),
        {name: 'populations', view: props.populations, type: 'u32', access: 'read'},
        {name: 'outflows', view: props.outflows, type: 'u32', access: 'read'},
        getWGSLKernelBinding('invalidGlobal', invalidGlobal),
        {name: 'flows', view: props.output.flows, type: 'u32', access: 'read_write'}
      ],
      declarations: RADIATION_FLOW_DECLARATIONS_WGSL,
      body: RADIATION_FLOW_BODY_WGSL
    })
  );
  return nodes;
}
