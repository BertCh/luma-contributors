// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  createTransientView,
  GPUCommandGraph,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {
  getGPUNetworkAccessibilityParameterValues,
  getGPUNetworkReachabilityMaximumNodeCount,
  GPU_NETWORK_PATH_MAXIMUM_LENGTH,
  GPUNetworkAccessibility,
  GPUNetworkCostMatrix,
  GPUNetworkPathExtraction,
  GPUNetworkReachability,
  GPUNetworkServiceAreas,
  recommendReachabilityIterations
} from '@luma-contributors/analysis/gpu-network';
import type {packStreets, StreetGraph, StreetStop} from '../network-topology';
import type {ToolRun} from '../types';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

type Topology = ReturnType<typeof packStreets>;
const MAXIMUM_NETWORK_GPU_BYTES = 64 * 1024 ** 2;

function validateAllocation(
  device: Device,
  operation: string,
  largestBinding: number,
  estimatedBytes: number
) {
  const bindingLimit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize
  );
  if (largestBinding > bindingLimit)
    throw new Error(
      `${operation} exceeds the WebGPU ${bindingLimit}-byte binding limit. Choose CPU.`
    );
  if (estimatedBytes > MAXIMUM_NETWORK_GPU_BYTES)
    throw new Error(`${operation} exceeds the WebGPU 64 MiB allocation budget. Choose CPU.`);
}

function validateSearchAllocation(
  device: Device,
  operation: string,
  network: Topology,
  stopCount: number
) {
  const nodeCount = network.offsets.length - 1;
  const nodeLimit = getGPUNetworkReachabilityMaximumNodeCount(device);
  if (nodeCount > nodeLimit)
    throw new Error(
      `${operation} exceeds the WebGPU frontier limit of ${nodeLimit} vertices. Choose CPU.`
    );
  const {maximumIterations, localIterations} = recommendReachabilityIterations({
    nodeCount,
    localIterations: 32,
    // Allow a full chain on small networks. Larger networks use the grid estimate and certify
    // convergence after readback.
    hopEccentricity: Math.min(nodeCount, Math.max(256, Math.sqrt(nodeCount)))
  });
  const edgeCount = network.neighbors.length;
  const offsetBytes = network.offsets.byteLength;
  // Allow for both search phases, including dispatch slots and view/status scratch.
  validateAllocation(
    device,
    operation,
    Math.max(8 * nodeCount, 4 * edgeCount, offsetBytes, 4 * stopCount, 512 * maximumIterations),
    48 * nodeCount + 16 * edgeCount + 24 * stopCount + 1024 * maximumIterations
  );
  return {maximumIterations, localIterations};
}

/** Own every upload, readback and transient for the duration of a search. */
async function withNetworkGraph<Result>(
  {device, signal}: ToolRun,
  run: (search: ReturnType<typeof createSearch>, device: Device) => Promise<Result>
) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('Street analysis requires a live WebGPU device.');
  const search = createSearch(device, signal);
  try {
    return await run(search, device);
  } finally {
    search.destroy();
  }
}

function createSearch(device: Device, signal: AbortSignal) {
  const graph = new GPUCommandGraph(device, {id: 'atlas-streets'});
  const owned: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;

  function column<Format extends 'uint32' | 'float32'>(
    id: string,
    format: Format,
    source: number | Float32Array | Uint32Array
  ) {
    const buffer = device.createBuffer({
      id,
      usage: Buffer.STORAGE | (typeof source === 'number' ? Buffer.COPY_SRC : Buffer.COPY_DST),
      ...(typeof source === 'number' ? {byteLength: source * 4} : {data: source})
    });
    owned.push(buffer);
    const {byteLength, usage} = buffer;
    const view = graph.createDataView(graph.importBuffer({id, byteLength, usage}, buffer), {
      format,
      length: byteLength / 4
    });
    return {buffer, view};
  }

  function streets(
    network: Topology,
    iterations = recommendReachabilityIterations({
      nodeCount: network.offsets.length - 1,
      localIterations: 32
    })
  ) {
    const weights = column('weights', 'float32', network.weights);
    const topology = {
      offsets: column('offsets', 'uint32', network.offsets).view,
      neighbors: column('neighbors', 'uint32', network.neighbors).view,
      weights: weights.view
    };
    const nodeCount = topology.offsets.length - 1;
    return {topology, nodeCount, weights: weights.buffer, ...iterations};
  }
  function words(id: string, length = 1) {
    const {view, buffer} = column(id, 'uint32', length);
    return {view, read: (count = length) => readUint32Buffer(buffer, signal, count)};
  }
  function numbers(id: string, length = 1) {
    const {view, buffer} = column(id, 'float32', length);
    return {view, read: () => readFloat32Buffer(buffer, signal, length)};
  }
  async function submit() {
    signal.throwIfAborted();
    compiled ??= await graph.compileAsync();
    signal.throwIfAborted();
    const encoder = device.createCommandEncoder();
    try {
      compiled.encode(encoder, {parameters: undefined});
      device.submit(encoder.finish());
    } catch (error) {
      encoder.destroy();
      throw error;
    }
  }
  function destroy() {
    try {
      compiled?.destroy();
    } finally {
      try {
        graph.destroy();
      } finally {
        for (const buffer of owned) buffer.destroy();
      }
    }
  }
  return {graph, column, streets, words, numbers, submit, destroy};
}

function requireConvergence(status: Uint32Array, operation = 'WebGPU routing') {
  if (status[0] !== 1)
    throw new Error(operation + ' did not converge within the iteration limit. Choose CPU.');
}

/** Extract only the requested path. Costs and predecessors never leave the graph. */
export function findRoute(input: ToolRun, network: Topology, origin: number, target: number) {
  return withNetworkGraph(
    input,
    async ({graph, streets, column, words, numbers, submit}, device) => {
      const iterations = validateSearchAllocation(device, 'Street route', network, 2);
      const {topology, nodeCount, maximumIterations, localIterations} = streets(
        network,
        iterations
      );
      const predecessors = createTransientView(graph, 'predecessors', 'uint32', nodeCount);
      const costs = createTransientView(graph, 'costs', 'float32', nodeCount);
      const converged = words('converged');
      graph.add(
        new GPUNetworkReachability({
          topology,
          maximumIterations,
          maximumTieIterations: maximumIterations,
          localIterations,
          startNodes: column('origin', 'uint32', Uint32Array.of(origin)).view,
          output: {costs, predecessors, status: {converged: converged.view}}
        })
      );
      const maximumPathLength = Math.min(nodeCount, GPU_NETWORK_PATH_MAXIMUM_LENGTH);
      const path = words('path', maximumPathLength);
      const count = words('count');
      const requiredCount = words('required-count');
      const overflow = words('overflow');
      const truncated = words('truncated');
      const duration = numbers('duration');
      graph.add(
        new GPUNetworkPathExtraction({
          predecessors,
          predecessorsComplete: converged.view,
          costs,
          targets: column('target', 'uint32', Uint32Array.of(target)).view,
          maximumPathLength,
          output: {
            ids: path.view,
            pathCosts: duration.view,
            status: {
              count: count.view,
              requiredCount: requiredCount.view,
              overflow: overflow.view,
              candidateOverflow: truncated.view
            }
          }
        })
      );
      input.progress?.(0.6, 'Computing and extracting the directed route');
      await submit();
      const [status, [length], [required], capacityLoss, walkLoss, [travelMinutes]] =
        await Promise.all([
          converged.read(),
          count.read(),
          requiredCount.read(),
          overflow.read(),
          truncated.read(),
          duration.read()
        ]);
      requireConvergence(status);
      checkStatusWord(
        capacityLoss[0] | walkLoss[0],
        `WebGPU route extraction (path limit ${maximumPathLength} vertices, choose CPU)`
      );
      if (length !== required || length > maximumPathLength)
        throw new Error('The WebGPU route returned an incomplete path. Choose CPU.');
      return {travelMinutes, path: await path.read(length)};
    }
  );
}

type Search = ReturnType<typeof createSearch>;
type StreetInputs = ReturnType<Search['streets']>;
type Stops = {sources: StreetStop[]; targets: StreetStop[]};

function uploadStops({column}: Search, {sources, targets}: Stops) {
  return {
    startNodes: column(
      'sources',
      'uint32',
      Uint32Array.from(sources, stop => stop.node)
    ).view,
    targetNodes: column(
      'targets',
      'uint32',
      Uint32Array.from(targets, stop => stop.node)
    ).view
  };
}

/** One matrix for all facility searches. Only the per-origin reductions and status leave the GPU. */
function addAccessibility(
  search: Search,
  {topology, maximumIterations, localIterations}: StreetInputs,
  {startNodes, targetNodes}: ReturnType<typeof uploadStops>,
  budget: number,
  weights: readonly number[],
  reverse: boolean
) {
  const {graph, column, words, numbers} = search;
  const costs = createTransientView(
    graph,
    'matrix',
    'float32',
    startNodes.length * targetNodes.length
  );
  const converged = createTransientView(graph, 'matrix-converged', 'uint32', 1);
  graph.add(
    new GPUNetworkCostMatrix({
      topology,
      startNodes,
      targetNodes,
      maximumIterations,
      localIterations,
      direction: reverse ? 'target-to-start' : 'start-to-target',
      output: {costs, status: {converged}}
    })
  );
  const parameters = column(
    'budget',
    'float32',
    getGPUNetworkAccessibilityParameterValues({
      threshold: Math.fround(budget)
    })
  ).view;
  function reduce(id: string, values: Float32Array) {
    const scores = numbers(id, reverse ? targetNodes.length : startNodes.length);
    const complete = words(id + '-complete');
    graph.add(
      new GPUNetworkAccessibility({
        id: id + '-accessibility',
        costs,
        costsComplete: converged,
        parameters,
        orientation: reverse ? 'opportunity-rows' : 'origin-rows',
        opportunityWeights: column(id + '-weights', 'float32', values).view,
        cumulative: scores.view,
        status: {complete: complete.view}
      })
    );
    return async () => {
      const [status, result] = await Promise.all([complete.read(), scores.read()]);
      requireConvergence(status);
      if (!result.every(Number.isFinite))
        throw new Error('Reachable weight exceeds float32. Use the CPU engine.');
      return result;
    };
  }
  // The network runner validates the weight column before calling either search.
  const totals = reduce('totals', Float32Array.from(weights));
  const counts =
    reverse || weights.every(weight => weight === 1)
      ? undefined
      : reduce('points', new Float32Array(weights.length).fill(1));
  return async () => {
    const [demand, points] = await Promise.all([totals(), counts?.()]);
    return {demand, points: points ?? demand};
  };
}

export function findCatchments(
  input: ToolRun,
  network: Topology,
  stops: Stops,
  budget: number,
  weights: readonly number[]
) {
  return withNetworkGraph(input, async search => {
    const read = addAccessibility(
      search,
      search.streets(network),
      uploadStops(search, stops),
      budget,
      weights,
      false
    );
    input.progress?.(0.6, 'Measuring reachable demand by directed travel time');
    await search.submit();
    return read();
  });
}

export function findServices(
  input: ToolRun,
  network: Topology,
  stops: Stops,
  closure?: {network: Topology; budget: number; weights: readonly number[]}
) {
  return withNetworkGraph(input, async (search, device) => {
    const {graph, numbers, words} = search;
    const stopCount = stops.sources.length + stops.targets.length;
    if (!stops.sources.length || !stops.targets.length)
      throw new Error('Include at least one facility and one demand point.');
    const iterations = validateSearchAllocation(device, 'Facility assignment', network, stopCount);
    const streetInputs = search.streets(network, iterations);
    const {topology, maximumIterations, localIterations, nodeCount} = streetInputs;
    const {startNodes, targetNodes} = uploadStops(search, stops);
    const assignments = createTransientView(graph, 'assignments', 'uint32', nodeCount);
    const costs = createTransientView(graph, 'costs', 'float32', nodeCount);
    const converged = words('converged');
    graph.add(
      new GPUNetworkServiceAreas({
        topology,
        facilities: startNodes,
        maximumIterations,
        localIterations,
        maximumLabelIterations: maximumIterations,
        output: {assignments, costs, status: {converged: converged.view}}
      })
    );
    const facilities = words('facilities', targetNodes.length);
    const minutes = numbers('minutes', targetNodes.length);
    graph.add(
      new GPUGather({
        id: 'assign',
        source: assignments,
        indices: targetNodes,
        output: facilities.view
      })
    );
    graph.add(
      new GPUGather({id: 'travel', source: costs, indices: targetNodes, output: minutes.view})
    );
    const readAccess =
      closure &&
      addAccessibility(
        search,
        {
          ...streetInputs,
          ...recommendReachabilityIterations({nodeCount, localIterations})
        },
        {startNodes, targetNodes},
        closure.budget,
        closure.weights,
        true
      );
    async function run() {
      await search.submit();
      const [status, labels, durations, access] = await Promise.all([
        converged.read(),
        facilities.read(),
        minutes.read(),
        readAccess?.()
      ]);
      requireConvergence(status, 'WebGPU facility assignment');
      return {assignments: labels, costs: durations, opportunities: access?.demand};
    }
    input.progress?.(0.6, 'Assigning facilities by directed travel time');
    const baseline = await run();
    if (!closure) return {baseline};
    // Closing streets keeps CSR slots, facility and demand projections unchanged.
    input.progress?.(0.8, 'Applying street closures and recomputing accessibility');
    input.signal.throwIfAborted();
    streetInputs.weights.write(closure.network.weights);
    return {baseline, scenario: await run()};
  });
}

/** Encode two incidences per physical segment. Missing direction samples count as zero links. */
export function packJunctionIncidences(streets: StreetGraph['streets']) {
  const nodes = new Uint32Array(streets.length * 2);
  const neighbors = new Float32Array(nodes.length);
  const outgoingSamples = new Float32Array(nodes.length);
  const incomingSamples = new Float32Array(nodes.length);
  streets.forEach(({first, last, forward, reverse}, index) => {
    const start = 2 * index;
    nodes[start] = neighbors[start + 1] = first;
    nodes[start + 1] = neighbors[start] = last;
    outgoingSamples[start] = incomingSamples[start + 1] = Number.isFinite(forward) ? 1 : NaN;
    incomingSamples[start] = outgoingSamples[start + 1] = Number.isFinite(reverse) ? 1 : NaN;
  });
  return {nodes, neighbors, outgoingSamples, incomingSamples};
}

/** Group both ends by junction. Node IDs fit float32 exactly under the street limit. */
export function countLinks(input: ToolRun, {positions, streets}: StreetGraph) {
  return withNetworkGraph(input, async ({graph, words, column, submit}, device) => {
    const {GPUGroupStatistics, getGPUGroupStatisticsMaximumGroupCount} = await import(
      '@luma-contributors/analysis/dataframe-analysis'
    );
    input.signal.throwIfAborted();
    const keyCount = positions.length;
    const groupLimit = getGPUGroupStatisticsMaximumGroupCount(device);
    if (keyCount > groupLimit)
      throw new Error(
        `Street junctions exceed the WebGPU limit of ${groupLimit} junction groups. Choose CPU.`
      );
    const incidenceCount = streets.length * 2;
    // Packed exact unique counts sort incidences. Bound the padded records and dense reductions.
    const sortRows = 2 ** Math.ceil(Math.log2(incidenceCount));
    validateAllocation(
      device,
      'Street junctions',
      Math.max(16 * keyCount, 16 * sortRows),
      192 * keyCount + 192 * sortRows
    );
    const {nodes, neighbors, outgoingSamples, incomingSamples} = packJunctionIncidences(streets);
    const incoming = words('incoming', keyCount);
    const outgoing = words('outgoing', keyCount);
    const degree = words('degree', keyCount);
    const count = words('count');
    const overflow = words('overflow');
    graph.add(
      new GPUGroupStatistics({
        keys: column('nodes', 'uint32', nodes).view,
        keyCount,
        columns: [
          {
            values: column('neighbors', 'float32', neighbors).view,
            statistics: ['uniqueCount'],
            output: {uniqueCount: degree.view}
          },
          {
            values: column('outgoing-samples', 'float32', outgoingSamples).view,
            statistics: ['count'],
            output: {validCount: outgoing.view}
          },
          {
            values: column('incoming-samples', 'float32', incomingSamples).view,
            statistics: ['count'],
            output: {validCount: incoming.view}
          }
        ],
        output: {
          keys: createTransientView(graph, 'keys', 'uint32', keyCount),
          rowCount: createTransientView(graph, 'rows', 'uint32', keyCount),
          status: {count: count.view, overflow: overflow.view}
        }
      })
    );
    input.progress?.(0.6, 'Counting directed links and distinct neighbors');
    await submit();
    const [overflowStatus, [groupCount], degrees, inCounts, outCounts] = await Promise.all([
      overflow.read(),
      count.read(),
      degree.read(),
      incoming.read(),
      outgoing.read()
    ]);
    checkStatusWord(overflowStatus, 'WebGPU junction table (choose CPU)');
    if (groupCount !== keyCount)
      throw new Error('The WebGPU junction table is incomplete. Choose CPU.');
    return {degree: degrees, incoming: inCounts, outgoing: outCounts};
  });
}
