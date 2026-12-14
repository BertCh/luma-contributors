// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapLayer} from '../../session';
import {createNetworkEngine} from '../network-analysis';
import type {ToolImplementation, ToolInput, ToolRun} from '../types';

type Task = 'bands' | 'catchment' | 'disruption';
type NetworkInput = ToolInput &
  Pick<ToolRun, 'values'> &
  Partial<Pick<ToolRun, 'device' | 'signal'>>;
type StreetCapacity = {vertexCount: number; edgeCount: number};

const MAXIMUM_STREET_ROWS = 50_000;
const MAXIMUM_STOP_ROWS = 25_000;
const MAXIMUM_VERTEX_OCCURRENCES = 150_000;
// The shared runner enforces this bound on actual CSR nodes, edges and demand visits.
const MAXIMUM_SEARCH_VISITS = 5_000_000;
const MAXIMUM_GPU_BYTES = 64 * 1024 ** 2;
// GPUNetworkCostMatrix defaults to a million expanded nodes, with up to 32 lanes even
// when that target would recommend fewer. Alignment, row count and scratch limits can reduce it.
const MATRIX_EXPANDED_NODE_TARGET = 1_000_000;
const MATRIX_MINIMUM_RECOMMENDED_LANES = 32;
const streetCapacityByRows = new WeakMap<
  readonly number[],
  WeakMap<MapLayer['features'], StreetCapacity>
>();

function getStreetCapacity({layer, rows, signal}: NetworkInput): StreetCapacity | undefined {
  let byFeatures = streetCapacityByRows.get(rows);
  if (!byFeatures) {
    byFeatures = new WeakMap();
    streetCapacityByRows.set(rows, byFeatures);
  }
  const cached = byFeatures.get(layer.features);
  if (cached) return cached;

  let vertexCount = 0;
  let edgeCount = 0;
  for (const row of rows) {
    signal?.throwIfAborted();
    const geometry = layer.features[row]?.geometry;
    if (geometry?.type !== 'LineString' && geometry?.type !== 'MultiLineString') return undefined;
    const parts = geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
    for (const part of parts) {
      vertexCount += part.length;
      edgeCount += 2 * Math.max(0, part.length - 1);
    }
    if (vertexCount > MAXIMUM_VERTEX_OCCURRENCES) break;
  }
  const counts = {vertexCount, edgeCount};
  byFeatures.set(layer.features, counts);
  return counts;
}

/** Bound input packing and GPU bindings before the shared runner builds the snapped CSR. */
function getNetworkCapacityIssue(input: NetworkInput, task: Task): string | undefined {
  const {device, layers, rows, values} = input;
  if (!rows.length) return 'Include at least one street.';
  if (rows.length > MAXIMUM_STREET_ROWS)
    return 'WebGPU street row limit is 50,000. Filter the selection or choose CPU.';

  const facilities = layers.find(layer => layer.id === values['facilities']);
  const demand = layers.find(layer => layer.id === values['demand']);
  if (facilities?.kind !== 'point') return 'Choose a point layer for facilities.';
  if (demand?.kind !== 'point') return 'Choose a point layer for demand.';
  const facilityCount = facilities.count;
  const demandCount = demand.count;
  if (!facilityCount) return 'Include at least one point for facilities.';
  if (!demandCount) return 'Include at least one point for demand.';
  const stopCount = facilityCount + demandCount;
  if (stopCount > MAXIMUM_STOP_ROWS)
    return 'Choose at most 25,000 combined facility and demand rows.';

  const scenarioCount = task === 'disruption' ? 2 : 1;
  const pairCount = task === 'bands' ? 0 : facilityCount * demandCount;
  if (pairCount * scenarioCount > MAXIMUM_SEARCH_VISITS)
    return 'WebGPU facility–demand pair limit is 5 million across all scenarios. Filter the point layers.';

  // Each snapped stop can insert one vertex and split one segment in both directions.
  const streets = getStreetCapacity(input);
  if (!streets) return 'Select street lines only.';
  const vertexCount = stopCount + streets.vertexCount;
  const edgeCount = 2 * stopCount + streets.edgeCount;
  if (vertexCount > MAXIMUM_VERTEX_OCCURRENCES)
    return 'WebGPU input vertex limit is 150,000. Filter the selection or choose CPU.';

  // Service areas use one lane. Cost-matrix lanes reuse the CSR, and the shared visit check
  // bounds the expanded frontier. Only one matrix batch needs frontier storage at a time.
  const expandedNodeLimit = MAXIMUM_SEARCH_VISITS / scenarioCount - pairCount;
  const matrixBatchLimit = Math.max(
    MATRIX_EXPANDED_NODE_TARGET,
    MATRIX_MINIMUM_RECOMMENDED_LANES * vertexCount
  );
  const frontierRows = pairCount
    ? Math.max(
        vertexCount,
        Math.min(facilityCount * vertexCount, expandedNodeLimit, matrixBatchLimit)
      )
    : vertexCount;
  const matrixBytes = 4 * pairCount;
  if (device) {
    const bindingLimit = Math.min(
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize
    );
    if (matrixBytes > bindingLimit)
      return `WebGPU cost matrix exceeds the ${bindingLimit}-byte binding limit. Choose CPU.`;
    if (8 * Math.max(frontierRows, edgeCount) > bindingLimit)
      return `WebGPU network exceeds the ${bindingLimit}-byte binding limit. Choose CPU.`;
  }

  const estimatedBytes =
    matrixBytes + 16 * frontierRows + 16 * edgeCount + 48 * (vertexCount + stopCount);
  if (estimatedBytes > MAXIMUM_GPU_BYTES)
    return 'WebGPU network exceeds the 64 MiB allocation budget. Choose CPU.';
  return undefined;
}

/** Keep the CPU and WebGPU paths on the same snap, packing and result assembly code. */
export function createCheckedNetworkEngine(
  task: Task,
  searchContributors: string[],
  difference: string
): ToolImplementation {
  const implementation = createNetworkEngine(task, searchContributors);
  const contributors = implementation.contributors ?? searchContributors;
  const provenance = 'WebGPU · ' + contributors.join(', ');
  return {
    ...implementation,
    difference,
    supports: input =>
      implementation.supports?.(input) !== false &&
      getNetworkCapacityIssue(input, task) === undefined,
    async run(input) {
      const {device, progress, signal} = input;
      signal.throwIfAborted();
      if (!device || device.type !== 'webgpu' || device.isLost)
        throw new Error('Street analysis requires a live shared WebGPU device.');
      const capacityIssue = getNetworkCapacityIssue(input, task);
      if (capacityIssue) throw new Error(capacityIssue);
      progress?.(0, 'Preparing the street network');
      const dataset = await implementation.run(input);
      signal.throwIfAborted();
      progress?.(1, 'Finished street analysis');
      if (!dataset.source?.endsWith(provenance))
        return {...dataset, source: [dataset.source, provenance].filter(Boolean).join(' · ')};
      return dataset;
    }
  };
}
