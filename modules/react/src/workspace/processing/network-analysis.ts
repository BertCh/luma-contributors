// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import type {MapFeature} from '../../map/features';
import type {MapDataset, MapLayer} from '../session';
import {acquireSharedDevice} from './gpu/device';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import {buildStreets, packStreets, snapStops} from './network-topology';
import type {ToolImplementation, ToolRun} from './types';
import {createWorkflowBudget} from './workflow-model';

type Topology = ReturnType<typeof packStreets>;
type Task =
  | 'junctions'
  | 'route'
  | 'nearest'
  | 'bands'
  | 'catchment'
  | 'disruption'
  | 'reachability';
const MAXIMUM_VISITS = 5000000;
const MAXIMUM_FINITE_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
// Engine selection and execution reuse the layer's numeric column snapshot.
const weightProfiles = new WeakMap<readonly number[], {valid: boolean; fitsWebGPU: boolean}>();

function getPoints(input: ToolRun, key: string) {
  const points = input.layers.find(layer => layer.id === input.values[key]);
  if (!points || points.kind !== 'point') throw new Error('Choose a point layer for ' + key + '.');
  return points;
}

function inspectWeights(weights: readonly number[]) {
  const cached = weightProfiles.get(weights);
  if (cached) return cached;
  let total = 0;
  let valid = true;
  let hasSubnormalWeights = false;
  for (const weight of weights) {
    if (!Number.isFinite(weight) || weight < 0 || weight > 1e300) {
      valid = false;
      break;
    }
    hasSubnormalWeights ||= weight > 0 && weight < MINIMUM_NORMAL_FLOAT32;
    total += weight;
  }
  const profile = {
    valid,
    fitsWebGPU: valid && !hasSubnormalWeights && Number.isFinite(Math.fround(total))
  };
  weightProfiles.set(weights, profile);
  return profile;
}

function readWeights(layer: MapLayer, key: unknown, webgpu = false) {
  if (!key) return layer.features.map(() => 1);
  const values = layer.columns.find(column => column.key === key)?.values;
  const profile = values ? inspectWeights(values) : undefined;
  if (!values || !profile?.valid)
    throw new Error('Use finite, nonnegative weights up to 1e300 for all of ' + layer.name + '.');
  if (webgpu && !profile.fitsWebGPU)
    throw new Error('These weights exceed the WebGPU range. Use the CPU engine.');
  return values;
}

export function readBands(value: unknown) {
  const bands = String(value ?? '2, 5, 10')
    .split(',')
    .map(item => Number(item.trim()));
  if (
    bands.length > 12 ||
    !bands.every((limit, index) => Number.isFinite(limit) && limit > (bands[index - 1] ?? 0))
  )
    throw new Error('Enter 1–12 increasing positive limits in minutes, separated by commas.');
  return bands;
}

function checkWork(topology: Topology, facilities: number, demand: number) {
  if ((topology.weights.length + topology.offsets.length + demand) * facilities > MAXIMUM_VISITS)
    throw new Error(
      'This many searches exceed 5 million street, node and demand visits. Use fewer facilities or streets.'
    );
}

function isWithinBudget(cost: number, budget: number) {
  return Number.isFinite(cost) && compareWithThreshold(cost, '<=', budget);
}

function measureBandsOnCPU(costs: Float32Array, limits: number[], weights: readonly number[]) {
  const counts = new Uint32Array(limits.length + 2);
  const demand = new Float64Array(limits.length);
  const records = new Uint32Array(costs.length);
  for (const [index, cost] of costs.entries()) {
    const band = Number.isFinite(cost)
      ? limits.findIndex(limit => isWithinBudget(cost, limit))
      : limits.length + 1;
    const record = band < 0 ? limits.length : band;
    records[index] = record;
    counts[record]++;
    if (record < limits.length) demand[record] += weights[index];
  }
  return {records, counts, demand};
}

async function measureBandsOnGPU(
  {device, signal, progress}: ToolRun,
  costs: Float32Array,
  limits: number[],
  weights: readonly number[]
) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('Street analysis requires a live WebGPU device.');
  const [
    {Buffer},
    {createTransientView},
    {GPUGroupStatistics},
    {GPUClassAssignment},
    {defineCommandPipeline},
    {bind},
    {readFloat32Buffer, readUint32Buffer}
  ] = await Promise.all([
    import('@luma.gl/core/api'),
    import('@luma.gl/graph/api'),
    import('@luma-contributors/analysis/dataframe-analysis'),
    import('@luma-contributors/analysis/gpu-spatial-analysis'),
    import('../../core/command-graph'),
    import('../../statistics/commands'),
    import('./gpu/pack')
  ]);
  const groupCount = limits.length + 2;
  const pipeline = defineCommandPipeline({
    id: 'atlas-drive-time-bands',
    build({device: graphDevice, graph, own}) {
      function storage<Format extends 'float32' | 'uint32'>(
        id: string,
        format: Format,
        source: number | Float32Array | Uint32Array
      ) {
        const buffer = own(
          graphDevice.createBuffer({
            id,
            usage:
              Buffer.STORAGE | (typeof source === 'number' ? Buffer.COPY_SRC : Buffer.COPY_DST),
            ...(typeof source === 'number' ? {byteLength: source * 4} : {data: source})
          })
        );
        return {buffer, view: bind(graph, buffer, format)};
      }
      // Use two final classes for costs above the last limit and unreachable (+Infinity) costs.
      const breaks = Float32Array.of(
        0,
        ...limits.map(limit => Math.min(limit, MAXIMUM_FINITE_FLOAT32)),
        MAXIMUM_FINITE_FLOAT32,
        Infinity
      );
      const classes = storage('band-ids', 'uint32', costs.length);
      graph.add(
        new GPUClassAssignment({
          values: storage('travel-minutes', 'float32', costs).view,
          breaks: storage('band-breaks', 'float32', breaks).view,
          classCount: storage('class-count', 'uint32', Uint32Array.of(groupCount)).view,
          intervalClosure: 'right',
          output: classes.view
        })
      );
      const counts = storage('demand-counts', 'uint32', groupCount);
      const demand = storage('demand-totals', 'float32', groupCount);
      const overflow = storage('band-overflow', 'uint32', 1);
      graph.add(
        new GPUGroupStatistics({
          keys: classes.view,
          keyCount: groupCount,
          scaleMode: 'per-group',
          columns: [
            {
              values: storage('demand-weights', 'float32', Float32Array.from(weights)).view,
              statistics: ['sum'],
              output: {
                sum: demand.view,
                fixedPointSum: createTransientView(
                  graph,
                  'demand-sum-words',
                  'uint32x2',
                  groupCount
                )
              }
            }
          ],
          output: {
            keys: createTransientView(graph, 'group-keys', 'uint32', groupCount),
            rowCount: counts.view,
            status: {
              count: createTransientView(graph, 'group-count', 'uint32', 1),
              overflow: overflow.view
            }
          }
        })
      );
      return {
        outputs: {
          records: classes.buffer,
          counts: counts.buffer,
          demand: demand.buffer,
          overflow: overflow.buffer
        },
        bind: () => ({parameters: undefined})
      };
    }
  });
  signal.throwIfAborted();
  progress?.(0.75, 'Classifying and summarizing drive-time bands');
  const session = await pipeline.create(device, undefined);
  try {
    signal.throwIfAborted();
    const {outputs} = session.run(undefined);
    const [[overflow], records, counts, demand] = await Promise.all([
      readUint32Buffer(outputs.overflow, signal),
      readUint32Buffer(outputs.records, signal),
      readUint32Buffer(outputs.counts, signal),
      readFloat32Buffer(outputs.demand, signal)
    ]);
    if (overflow || counts.reduce((total, count) => total + count, 0) !== costs.length)
      throw new Error('The WebGPU drive-time band table is incomplete.');
    if (!demand.every(Number.isFinite))
      throw new Error('Band demand exceeds float32. Use the CPU engine.');
    return {records, counts, demand};
  } finally {
    session.destroy();
  }
}

function result(
  input: ToolRun,
  name: string,
  field: string,
  features: MapFeature[],
  detail: string,
  {
    float32Fields = [],
    copiedLayer
  }: {float32Fields?: readonly string[]; copiedLayer?: MapLayer} = {}
): MapDataset {
  const {layer, rows, values} = input;
  const cost =
    values['cost'] === 'field'
      ? 'minutes from ' + values['minutes']
      : (values['speed'] ?? 30) + ' km/h';
  const summary = copiedLayer
    ? getPreservedFieldSummary(copiedLayer, float32Fields)
    : float32Fields.length
      ? [{label: 'float32Fields', value: JSON.stringify(float32Fields)}]
      : undefined;
  return {
    name: name + ' · ' + layer.name,
    source: layer.name + ' · ' + rows.length + ' streets · ' + cost + ' · ' + detail,
    features,
    ...(summary && {summary}),
    style: {field, palette: 'Viridis', size: 6, classes: 5, opacity: 0.93}
  };
}

function withValues(layer: MapLayer, properties: Record<string, unknown>[]) {
  const conflict = Object.keys(properties[0]).find(key => layer.keys.includes(key));
  if (conflict)
    throw new Error(
      layer.name + ' already has a ' + conflict + ' field. Choose the original layer.'
    );
  return layer.features.map((feature, row) => ({
    ...feature,
    properties: {...feature.properties, ...properties[row]}
  }));
}

async function reachability(topology: Topology, origin: number, {signal, device}: ToolRun) {
  const {createNetworkReachabilitySession} = await import('../../network/gpu');
  signal.throwIfAborted();
  const lease = device ? {device, release() {}} : await acquireSharedDevice(signal);
  try {
    const session = await createNetworkReachabilitySession(lease.device, {network: topology});
    try {
      signal.throwIfAborted();
      const result = await session.run(origin);
      signal.throwIfAborted();
      const bytes = await result.costs.readAsync(0, result.count * 4);
      signal.throwIfAborted();
      return new Float32Array(bytes.buffer, bytes.byteOffset, result.count);
    } finally {
      session.destroy();
    }
  } finally {
    lease.release();
  }
}

export function createNetworkEngine(
  task: Exclude<Task, 'reachability'>,
  contributors: string[]
): ToolImplementation {
  return {
    contributors:
      task === 'bands'
        ? [...contributors, 'GPUClassAssignment', 'GPUGroupStatistics']
        : contributors,
    supports: ({layers, values}) => {
      if (task !== 'bands' && task !== 'catchment' && task !== 'disruption') return true;
      const layerKey = task === 'disruption' ? 'facilities' : 'demand';
      const weight = values[task === 'disruption' ? 'opportunities' : 'weight'];
      if (!weight) return true;
      const layer = layers.find(candidate => candidate.id === values[layerKey]);
      const column = layer?.columns.find(candidate => candidate.key === weight);
      return !!column && inspectWeights(column.values).fitsWebGPU;
    },
    difference:
      task === 'junctions'
        ? undefined
        : 'Snapping uses the original coordinates. WebGPU adds costs at float32 precision, which can affect ties and budget boundaries.' +
          (task === 'bands' || task === 'catchment' || task === 'disruption'
            ? ' Demand and accessibility totals use float32 weights and sums.'
            : ''),
    run: input => runNetwork(task, {...input, engine: 'WebGPU'})
  };
}

function countStreetLinks(graph: ReturnType<typeof buildStreets>) {
  const {offsets, neighbors} = packStreets(graph);
  const incoming = new Uint32Array(graph.positions.length);
  const outgoing = new Uint32Array(graph.positions.length);
  const connections = graph.positions.map(() => new Set<number>());
  for (let node = 0; node < graph.positions.length; node++) {
    outgoing[node] = offsets[node + 1] - offsets[node];
    for (let edge = offsets[node]; edge < offsets[node + 1]; edge++) {
      const other = neighbors[edge];
      incoming[other]++;
      connections[node].add(other);
      connections[other].add(node);
    }
  }
  return {degree: connections.map(neighbors => neighbors.size), incoming, outgoing};
}

async function findStreetRoute(topology: Topology, origin: number, target: number) {
  const {computeNetworkReachabilityOnCPU} = await import('@luma-contributors/analysis/gpu-network');
  const search = computeNetworkReachabilityOnCPU({
    topology,
    startNodes: Uint32Array.of(origin)
  });
  const travelMinutes = search.costs[target];
  const path = [target];
  if (Number.isFinite(travelMinutes)) {
    let current = target;
    while (current !== origin) {
      current = search.predecessors[current];
      if (current >= topology.offsets.length - 1 || path.length >= topology.offsets.length - 1)
        throw new Error('Unable to recover the directed route.');
      path.push(current);
    }
  }
  return {travelMinutes, path: path.reverse()};
}

export async function runNetwork(task: Task, input: ToolRun): Promise<MapDataset> {
  const {signal, progress, values, outputLimits} = input;
  signal.throwIfAborted();
  const graph = buildStreets(input);
  const {positions} = graph;
  const gpu =
    input.engine === 'WebGPU' && task !== 'reachability'
      ? await import('./gpu/network-search')
      : undefined;
  signal.throwIfAborted();
  if (task === 'junctions') {
    const {degree, incoming, outgoing} = gpu
      ? await gpu.countLinks(input, graph)
      : countStreetLinks(graph);
    return result(
      input,
      'Junctions',
      'degree',
      positions.map((coordinates, node) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {
          node,
          degree: degree[node],
          incoming: incoming[node],
          outgoing: outgoing[node],
          deadEnd: degree[node] === 1
        }
      })),
      'Shared coordinates form junctions. Degree counts distinct adjacent vertices.'
    );
  }
  const facilities = getPoints(input, 'facilities');
  const budget = Number(values['budget'] ?? 5);
  const float32Budget = Math.fround(budget);
  if (task === 'reachability') {
    const [[origin]] = await snapStops(
      graph,
      [{layer: facilities, row: Number(values['origin'] ?? 1)}],
      input
    );
    if (outputLimits) {
      // Each snapped network node has four output fields.
      const outputRows = positions.length;
      createWorkflowBudget(outputLimits).check(outputRows, outputRows * (1 + 2 * 4));
    }
    progress?.(0.6, 'Computing travel times');
    const costs = await reachability(packStreets(graph), origin.node, input);
    return result(
      input,
      'Reachability',
      'travelMinutes',
      positions.map((coordinates, node) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {
          node,
          travelMinutes: Number.isFinite(costs[node]) ? costs[node] : null,
          withinBudget: isWithinBudget(costs[node], budget),
          origin: node === origin.node
        }
      })),
      'WebGPU · ' +
        facilities.name +
        ' row ' +
        (values['origin'] ?? 1) +
        ' · ' +
        budget +
        ' min · ' +
        4 * (positions.length + 1) +
        ' bytes read',
      {float32Fields: ['travelMinutes']}
    );
  }
  const demand = getPoints(input, 'demand');
  const [sources, targets] = await snapStops(
    graph,
    [
      {layer: facilities, row: task === 'route' ? Number(values['origin'] ?? 1) : undefined},
      {layer: demand, row: task === 'route' ? Number(values['destination'] ?? 1) : undefined}
    ],
    input
  );
  const {computeNetworkReachabilityOnCPU, computeNetworkServiceAreasOnCPU} = await import(
    '@luma-contributors/analysis/gpu-network'
  );
  signal.throwIfAborted();
  const transpose = task === 'nearest' || task === 'disruption';
  const topology = packStreets(graph, transpose);
  if (task === 'disruption') {
    if (!graph.streets.some(street => street.closed))
      throw new Error('Select a closure field with at least one closed street.');
    checkWork(topology, sources.length * 2, targets.length);
  }
  const detail =
    (transpose ? demand.name + ' → ' + facilities.name : facilities.name + ' → ' + demand.name) +
    ' · Excludes off-street travel';
  if (task === 'route') {
    const [origin] = sources;
    const [target] = targets;
    if (target.node === origin.node)
      throw new Error('Both points snap to the same location. Choose different stops.');
    const {travelMinutes, path} = gpu
      ? await gpu.findRoute(input, topology, origin.node, target.node)
      : await findStreetRoute(topology, origin.node, target.node);
    if (!Number.isFinite(travelMinutes))
      throw new Error('No directed route connects the selected points.');
    if (path[0] !== origin.node || path[path.length - 1] !== target.node)
      throw new Error('Unable to recover the directed route.');
    const dataset = result(
      input,
      'Fastest route',
      'travelMinutes',
      [
        {
          type: 'Feature',
          geometry: {type: 'LineString', coordinates: Array.from(path, node => positions[node])},
          properties: {
            from: facilities.labels[Number(values['origin'] ?? 1) - 1],
            to: demand.labels[Number(values['destination'] ?? 1) - 1],
            travelMinutes,
            startSnapMeters: origin.snapMeters,
            endSnapMeters: target.snapMeters
          }
        }
      ],
      detail,
      {float32Fields: ['travelMinutes']}
    );
    dataset.summary = [
      {label: 'Travel time (min)', value: travelMinutes},
      {label: 'Start snap (m)', value: origin.snapMeters},
      {label: 'End snap (m)', value: target.snapMeters},
      ...(dataset.summary ?? [])
    ];
    return dataset;
  }
  if (task === 'catchment') {
    checkWork(topology, sources.length, targets.length);
    const weights = readWeights(demand, values['weight'], Boolean(gpu));
    const totals =
      gpu &&
      (await gpu.findCatchments(input, topology, {sources, targets}, float32Budget, weights));
    const properties = [];
    for (const [row, source] of sources.entries()) {
      if (totals) {
        properties.push({
          pointsReached: totals.points[row],
          reachableDemand: totals.demand[row],
          snapMeters: source.snapMeters
        });
        continue;
      }
      if (row % 16 === 0) {
        progress?.(0.5 + (0.5 * row) / sources.length, 'Measuring each catchment');
        await new Promise(resolve => setTimeout(resolve, 0));
        signal.throwIfAborted();
      }
      const {costs} = computeNetworkReachabilityOnCPU({
        topology,
        startNodes: Uint32Array.of(source.node)
      });
      let pointsReached = 0;
      let reachableDemand = 0;
      targets.forEach(({node}, index) => {
        if (!isWithinBudget(costs[node], budget)) return;
        pointsReached++;
        reachableDemand += weights[index];
      });
      properties.push({pointsReached, reachableDemand, snapMeters: source.snapMeters});
    }
    return result(
      input,
      'Catchments',
      'reachableDemand',
      withValues(facilities, properties),
      detail + ' · ' + budget + ' min · Overlaps count for each facility',
      {copiedLayer: facilities, float32Fields: gpu ? ['reachableDemand'] : []}
    );
  }
  function nearest(network: Topology) {
    const nodeCount = network.offsets.length - 1;
    const visitsPerRound = nodeCount + network.weights.length;
    // Each facility can improve each node's label at most once. If that bound is too large,
    // cap the rounds by assuming every round visits all nodes and outgoing edges.
    const maximumLabelIterations =
      sources.length * visitsPerRound <= MAXIMUM_VISITS
        ? nodeCount
        : Math.min(nodeCount, Math.floor(MAXIMUM_VISITS / visitsPerRound));
    const {assignments, costs, converged} = computeNetworkServiceAreasOnCPU(
      {
        topology: network,
        facilities: Uint32Array.from(sources, source => source.node)
      },
      {computePredecessors: false, maximumLabelIterations, localIterations: 1}
    );
    if (!converged[0])
      throw new Error(
        'Facility assignment did not converge within the label propagation limit. Use fewer facilities or streets.'
      );
    return {
      assignments: Uint32Array.from(targets, target => assignments[target.node]),
      costs: Float32Array.from(targets, target => costs[target.node])
    };
  }
  const closure =
    task === 'disruption'
      ? {
          network: packStreets(graph, true, true),
          budget: float32Budget,
          weights: readWeights(facilities, values['opportunities'], Boolean(gpu))
        }
      : undefined;
  const bandInputs =
    task === 'bands'
      ? {
          bands: readBands(values['bands']),
          weights: readWeights(demand, values['weight'], Boolean(gpu))
        }
      : undefined;
  const search = gpu && (await gpu.findServices(input, topology, {sources, targets}, closure));
  const baseline = search?.baseline ?? nearest(topology);
  const access = targets.map(({snapMeters}, row) => ({
    facility: facilities.labels[baseline.assignments[row]] ?? null,
    facilityRow: baseline.assignments[row] < sources.length ? baseline.assignments[row] + 1 : null,
    travelMinutes: Number.isFinite(baseline.costs[row]) ? baseline.costs[row] : null,
    snapMeters
  }));
  if (task === 'nearest')
    return result(input, 'Nearest facility', 'travelMinutes', withValues(demand, access), detail, {
      copiedLayer: demand,
      float32Fields: ['travelMinutes']
    });
  if (bandInputs) {
    const {bands, weights} = bandInputs;
    const float32Bands = bands.map(Math.fround);
    const {
      records,
      counts,
      demand: totals
    } = gpu
      ? await measureBandsOnGPU(input, baseline.costs, float32Bands, weights)
      : measureBandsOnCPU(baseline.costs, bands, weights);
    const properties = access.map((record, row) => {
      const band = records[row];
      const hasBand = band < bands.length;
      return {
        ...record,
        bandMinutes: bands[band] ?? null,
        band:
          record.travelMinutes === null
            ? 'Unreachable'
            : !hasBand
              ? 'Over ' + bands[bands.length - 1]
              : (bands[band - 1] ?? 0) + '–' + bands[band],
        bandCount: hasBand ? counts[band] : null,
        bandDemand: hasBand ? totals[band] : null
      };
    });
    const dataset = result(
      input,
      'Drive-time bands',
      'bandMinutes',
      withValues(demand, properties),
      detail +
        ' · Inclusive upper bounds in minutes' +
        (gpu ? ' · WebGPU · GPUNetworkServiceAreas, GPUClassAssignment, GPUGroupStatistics' : ''),
      {
        copiedLayer: demand,
        float32Fields: gpu ? ['travelMinutes', 'bandDemand'] : ['travelMinutes']
      }
    );
    dataset.table = bands.map((limit, index) => ({
      throughMinutes: limit,
      points: counts[index],
      demand: totals[index]
    }));
    dataset.summary = [
      {label: 'Outside bands', value: counts[bands.length]},
      {label: 'Disconnected', value: counts[bands.length + 1]},
      ...(dataset.summary ?? [])
    ];
    return dataset;
  }
  const {network: closed, weights} = closure!;
  const scenario = search?.scenario ?? nearest(closed);
  const opportunities = async (network: Topology) => {
    const totals = new Float64Array(targets.length);
    for (const [row, source] of sources.entries()) {
      if (row % 16 === 0) {
        await new Promise(resolve => setTimeout(resolve, 0));
        signal.throwIfAborted();
      }
      const {costs} = computeNetworkReachabilityOnCPU({
        topology: network,
        startNodes: Uint32Array.of(source.node)
      });
      targets.forEach(({node}, index) => {
        if (isWithinBudget(costs[node], budget)) totals[index] += weights[row];
      });
    }
    return totals;
  };
  const before = search?.baseline.opportunities ?? (await opportunities(topology));
  const after = search?.scenario?.opportunities ?? (await opportunities(closed));
  const properties = targets.map((_, row) => {
    const previous = access[row].travelMinutes;
    const updated = Number.isFinite(scenario.costs[row]) ? scenario.costs[row] : null;
    return {
      ...access[row],
      afterMinutes: updated,
      afterFacility: facilities.labels[scenario.assignments[row]] ?? null,
      delayMinutes: previous !== null && updated !== null ? updated - previous : null,
      cutOff: previous !== null && updated === null,
      beforeAccess: before[row],
      afterAccess: after[row],
      accessLost: before[row] - after[row]
    };
  });
  const dataset = result(
    input,
    'Closure impact',
    'accessLost',
    withValues(demand, properties),
    detail + ' · ' + budget + ' min · Closure mask ' + values['closure'],
    {
      copiedLayer: demand,
      float32Fields: gpu
        ? ['travelMinutes', 'afterMinutes', 'beforeAccess', 'afterAccess']
        : ['travelMinutes', 'afterMinutes']
    }
  );
  dataset.summary = [
    {label: 'Cut off', value: properties.filter(record => record.cutOff).length},
    {
      label: 'Points losing access',
      value: properties.filter(record => record.accessLost > 0).length
    },
    {
      label: 'Delayed trips',
      value: properties.filter(record => record.delayMinutes !== null && record.delayMinutes > 0)
        .length
    },
    ...(dataset.summary ?? [])
  ];
  return dataset;
}
