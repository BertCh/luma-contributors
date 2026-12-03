// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUNetworkNearestPOIs,
  GPUStreetStatistics,
  type GPUNetworkNearestPOIsProps,
  type GPUStreetStatisticsProps
} from '../../../src/gpu-network/network-capabilities/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {buildCSR, NONE} from '../network-reachability/network-reachability-oracle';
import {
  getNearestPOIsReference,
  getStreetStatisticsReference,
  NEAREST_POI_COUNT,
  NETWORK_EDGES,
  NETWORK_NODE_COUNT,
  POI_IDS,
  POI_NODES,
  QUERY_NODES,
  SEGMENT_ENDPOINT_DISTANCES,
  SEGMENT_LENGTHS,
  STREET_OFFSETS
} from './network-capabilities-oracle';

function createViewFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'network-capabilities'});
  let nextView = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${nextView++}`, format, length);
  return {graph, view};
}

function createPOIFixture(queryCount = QUERY_NODES.length) {
  const {graph, view} = createViewFixture();
  const rankCount = queryCount * NEAREST_POI_COUNT;
  const props: GPUNetworkNearestPOIsProps = {
    topology: {
      offsets: view('uint32', NETWORK_NODE_COUNT + 1),
      neighbors: view('uint32', NETWORK_EDGES.length),
      weights: view('float32', NETWORK_EDGES.length)
    },
    queryNodes: view('uint32', queryCount),
    poiNodes: view('uint32', POI_NODES.length),
    poiIds: view('uint32', POI_IDS.length),
    neighborCount: NEAREST_POI_COUNT,
    laneCount: 2,
    maximumIterations: 8,
    localIterations: 1,
    output: {
      poiRows: view('uint32', rankCount),
      poiIds: view('uint32', rankCount),
      costs: view('float32', rankCount),
      validity: view('uint32', rankCount),
      status: {
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        iterationCount: view('uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

function createStreetFixture(segmentCount = SEGMENT_LENGTHS.length) {
  const {graph, view} = createViewFixture();
  const streetCount = STREET_OFFSETS.length - 1;
  const props: GPUStreetStatisticsProps = {
    streetOffsets: view('uint32', streetCount + 1),
    segmentLengths: view('float32', segmentCount),
    segmentEndpointDistances: view('float32', segmentCount),
    output: {
      segmentCount: view('uint32', streetCount),
      validCount: view('uint32', streetCount),
      sum: view('float32', streetCount),
      mean: view('float32', streetCount),
      circuity: view('float32', streetCount),
      validity: view('uint32', streetCount),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, props, view};
}

it('the POI oracle ranks directed travel, stable IDs, duplicate entrances and missing ranks', () => {
  const result = getNearestPOIsReference(
    buildCSR(NETWORK_NODE_COUNT, NETWORK_EDGES),
    QUERY_NODES,
    POI_NODES,
    POI_IDS,
    NEAREST_POI_COUNT
  );
  expect(result.poiIds).toEqual([
    40,
    700,
    1,
    0x80000000,
    700,
    1,
    0x80000000,
    0x90000000,
    1,
    700,
    0x80000000,
    0x90000000,
    11,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE
  ]);
  expect(result.poiRows).toEqual([
    3,
    2,
    6,
    1,
    4,
    6,
    1,
    5,
    6,
    0,
    1,
    5,
    10,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE,
    NONE
  ]);
  expect(result.costs).toEqual([
    2,
    2,
    3,
    3,
    0,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    0,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity
  ]);
});

it('validates POI bounds, formats, lengths, status fields and aliasing at construction', () => {
  const {props, view} = createPOIFixture();
  const create = (overrides: Partial<GPUNetworkNearestPOIsProps>) => () =>
    new GPUNetworkNearestPOIs({...props, ...overrides});
  expect(create({neighborCount: 0})).toThrow(
    /^network-nearest-pois neighborCount must be an integer in \[1, 16\]/
  );
  expect(create({neighborCount: 17})).toThrow(/neighborCount must be an integer in \[1, 16\]/);
  expect(create({laneCount: 6})).toThrow(/laneCount must be an integer in \[1, 5\]/);
  expect(create({maximumIterations: 1025})).toThrow(
    /maximumIterations must be an integer in \[1, 1024\]/
  );
  expect(create({localIterations: 0})).toThrow(/localIterations must be an integer in \[1, 64\]/);
  expect(create({queryNodes: view('uint32', 0)})).toThrow(
    /queryNodes rows must be an integer in \[1, 2147483647\]/
  );
  expect(create({poiNodes: view('uint32', 0)})).toThrow(
    /poiNodes rows must be an integer in \[1, 64\]/
  );
  expect(create({poiNodes: view('uint32', 65)})).toThrow(
    /poiNodes rows must be an integer in \[1, 64\]/
  );
  expect(create({poiIds: view('uint32', 1)})).toThrow(/poiIds must have 11 rows/);
  expect(create({activeIterations: view('uint32', 2)})).toThrow(
    /activeIterations must have 1 rows/
  );
  expect(create({topology: {...props.topology, weights: view('float32', 1)}})).toThrow(
    /topology.weights length must equal topology.neighbors length/
  );
  const invalidFormat = view(
    'uint32',
    props.output.costs.length
  ) as unknown as typeof props.output.costs;
  expect(create({output: {...props.output, costs: invalidFormat}})).toThrow(
    /output.costs must be packed, uint32-aligned float32 GPU data/
  );
  for (const name of ['poiRows', 'poiIds', 'costs', 'validity'] as const) {
    expect(
      create({output: {...props.output, [name]: view(props.output[name].format, 19)}})
    ).toThrow(new RegExp(`output\\.${name} must have 20 rows`));
  }
  for (const name of ['iterationCount', 'iterationLimitReached', 'converged'] as const) {
    expect(
      create({
        output: {...props.output, status: {...props.output.status, [name]: view('uint32', 2)}}
      })
    ).toThrow(new RegExp(`output\\.status\\.${name} must have 1 rows`));
  }
  const unknownStatus = {...props.output.status, overflow: view('uint32', 1)};
  expect(create({output: {...props.output, status: unknownStatus}})).toThrow(
    /output.status.overflow has no writer/
  );
  expect(create({output: {...props.output, validity: props.output.poiRows}})).toThrow(/output/);
  expect(create({activeIterations: props.output.status.converged})).toThrow(
    /outputs must not share buffers with inputs/
  );
  const manyQueries = createPOIFixture(40).props;
  expect(
    () => new GPUNetworkNearestPOIs({...manyQueries, laneCount: 1, maximumIterations: 1024})
  ).toThrow(/estimated command node count must be at most 32768/);
});

it('declares all POI batches within the estimate and snapshots validated rank shape', () => {
  const {graph, props, view} = createPOIFixture();
  const producer = new GPUNetworkNearestPOIs(props);
  props.neighborCount = 1;
  props.queryNodes = view('uint32', 1);
  props.output.poiRows = view('uint32', 1);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const relaxation = sources.get('network-nearest-pois-batch-0-reachability-relax-0');
  expect(relaxation).toMatch(/storageBarrier\(\);\s+workgroupBarrier\(\);/);
  const ranks = sources.configurations.filter(({id}) => id.endsWith('-rank'));
  expect(ranks).toHaveLength(3);
  for (const {source, constants} of ranks) {
    expect(getStorageBindingCount(source)).toBe(8);
    expect(source).toContain('if (queryRow >= QUERY_COUNT)');
    expect(source).toContain('queryRow * NEIGHBOR_COUNT + rank');
    expect(constants['NEIGHBOR_COUNT']).toBe(4);
  }
});

it('the street oracle distinguishes physical segments, weighted circuity, gaps and lost input', () => {
  const result = getStreetStatisticsReference(
    STREET_OFFSETS,
    SEGMENT_LENGTHS,
    SEGMENT_ENDPOINT_DISTANCES
  );
  expect(result).toEqual({
    segmentCount: [3, 0, 1, 4, 2],
    validCount: [3, 0, 1, 1, 0],
    sum: [18, 0, 3, 2, 0],
    mean: [6, NaN, 3, 2, NaN],
    circuity: [2.25, NaN, NaN, 2, NaN],
    validity: [1, 0, 1, 1, 0],
    complete: 0
  });
  const malformed = getStreetStatisticsReference(
    Uint32Array.of(0, 2, 1, 3),
    Float32Array.of(1, 1, 1),
    Float32Array.of(1, 1, 1)
  );
  expect(malformed.segmentCount).toEqual([0, 0, 0]);
  expect(malformed.validity).toEqual([0, 0, 0]);
  expect(malformed.complete).toBe(0);
});

it('the street oracle distinguishes the input range from the circuity range', () => {
  const settings = Uint32Array.of(0, 1, 2, 3, 4);
  const lengths = Float32Array.of(3e38, 2 ** 95, 2 ** 95, 1);
  const chords = Float32Array.of(0.5, 2 ** -32, 2 ** -34, 2 ** -149);
  expect(getStreetStatisticsReference(settings, lengths, chords)).toEqual({
    segmentCount: [1, 1, 1, 1],
    validCount: [0, 1, 1, 0],
    sum: [0, 2 ** 95, 2 ** 95, 0],
    mean: [NaN, 2 ** 95, 2 ** 95, NaN],
    circuity: [NaN, 2 ** 127, NaN, NaN],
    validity: [0, 1, 1, 0],
    complete: 0
  });
});

it('validates street port shapes, supported status and aliased inputs and outputs', () => {
  const {props, view} = createStreetFixture();
  const create = (overrides: Partial<GPUStreetStatisticsProps>) => () =>
    new GPUStreetStatistics({...props, ...overrides});
  expect(create({streetOffsets: view('uint32', 1)})).toThrow(
    /^street-statistics streetOffsets rows must be an integer in \[2, 2147483647\]/
  );
  expect(create({segmentEndpointDistances: view('float32', 9)})).toThrow(
    /segmentEndpointDistances must have 10 rows/
  );
  const invalidFormat = view(
    'float32',
    props.streetOffsets.length
  ) as unknown as typeof props.streetOffsets;
  expect(create({streetOffsets: invalidFormat})).toThrow(
    /streetOffsets must be packed, uint32-aligned uint32 GPU data/
  );
  for (const name of [
    'segmentCount',
    'validCount',
    'sum',
    'mean',
    'circuity',
    'validity'
  ] as const) {
    expect(create({output: {...props.output, [name]: view(props.output[name].format, 4)}})).toThrow(
      new RegExp(`output\\.${name} must have 5 rows`)
    );
  }
  expect(create({output: {...props.output, status: {complete: view('uint32', 2)}}})).toThrow(
    /output.status.complete must have 1 rows/
  );
  const unknownStatus = {complete: props.output.status.complete, overflow: view('uint32', 1)};
  expect(create({output: {...props.output, status: unknownStatus}})).toThrow(
    /output.status.overflow has no writer/
  );
  expect(create({output: {...props.output, mean: props.output.sum}})).toThrow(/output/);
  const alias = createStreetFixture(STREET_OFFSETS.length - 1).props;
  expect(
    () => new GPUStreetStatistics({...alias, output: {...alias.output, sum: alias.segmentLengths}})
  ).toThrow(/outputs must not share buffers with inputs/);
});

it('street graph validates before reducing and has a writer for every empty-input output', () => {
  const {graph, props} = createStreetFixture();
  const nodes = new GPUStreetStatistics(props).getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('street-statistics-validate-offsets')).toContain('atomicOr');
  expect(sources.get('street-statistics-normalize-offsets')).toContain('select(0u');
  expect(sources.get('street-statistics-prepare-segments')).toContain(
    'lengthMagnitude <= bitcast<u32>(MAXIMUM_SEGMENT_LENGTH)'
  );
  expect(sources.get('street-statistics-publish-circuity')).toMatch(
    /if \(total <= min\(chord, 1\.0\) \* MAXIMUM_CIRCUITY\)\s*\{\s*ratio = total \/ chord;/
  );
  expect(nodes.map(node => node.id).filter(id => id.includes('-reduce-'))).toEqual([
    'street-statistics-reduce-valid-count',
    'street-statistics-reduce-length',
    'street-statistics-reduce-chord'
  ]);
  expect(getStorageBindingCount(sources.get('street-statistics-publish-length') ?? '')).toBe(8);
  const empty = createStreetFixture(0);
  const foreign = createViewFixture();
  const endView = (fixture: typeof foreign) =>
    fixture.graph.createDataView(fixture.view('float32', 1).buffer, {
      format: 'float32',
      length: 0,
      byteOffset: 4
    });
  const emptyProps = {
    ...empty.props,
    segmentLengths: endView(empty),
    segmentEndpointDistances: endView(empty)
  };
  const emptyIds = new GPUStreetStatistics(emptyProps)
    .getCommandNodes(empty.graph)
    .map(node => node.id);
  expect(emptyIds).toContain('street-statistics-empty-valid-count');
  expect(emptyIds).toContain('street-statistics-publish-status');
  expect(emptyIds.some(id => id.includes('-reduce-'))).toBe(false);
  for (const field of ['segmentLengths', 'segmentEndpointDistances'] as const) {
    expect(() =>
      new GPUStreetStatistics({...emptyProps, [field]: endView(foreign)}).getCommandNodes(
        empty.graph
      )
    ).toThrow(/^street-statistics views must belong to the target graph/);
  }
});
