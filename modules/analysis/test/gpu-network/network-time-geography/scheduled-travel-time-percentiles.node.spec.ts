// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import * as temporalContext from '../../../src/analysis-core/contracts/temporal-context';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUNetworkTravelTimePercentiles,
  type GPUNetworkTravelTimePercentilesProps
} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles';
import {
  computeNetworkTravelTimePercentilesOnCPU,
  CPUNetworkTravelTimePercentilesOperation
} from '../../../src/gpu-network/network-time-geography/cpu-network-travel-time-percentiles-operation';
import {GPUNetworkTravelTimePercentilesOperation} from '../../../src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles-operation';
import {computeNetworkTimeRoutingOnCPU} from '../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  getPercentileOperationProps,
  getScheduledDepartureInput,
  makeMidnightTimetablePercentileInput,
  makeRoundedWindowPercentileInput,
  makeTimetablePercentileInput,
  rankDepartureElapsedTimes,
  rankScheduledDepartures,
  type ScheduledPercentileInput
} from './scheduled-travel-time-percentiles-oracle';

const CONTRIBUTOR_ID = 'scheduled-percentiles';

function createConstructionFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const input = makeTimetablePercentileInput();
  const {vertexCount, departureCount, percentiles} = input;
  const props = {
    id: CONTRIBUTOR_ID,
    schedule: {...input.schedule, temporalContext: {...input.schedule.temporalContext}},
    stateVertices: createTransientView(graph, 'vertices', 'uint32', input.stateVertices.length),
    transitions: createTransientView(
      graph,
      'transitions',
      'uint32x2',
      input.transitions.length / 2
    ),
    costs: createTransientView(graph, 'costs', 'float32x2', input.costs.length / 2),
    initialState: createTransientView(graph, 'initial', 'uint32', 1),
    window: createTransientView(graph, 'window', 'float32', 2),
    vertexCount,
    departureCount,
    percentiles,
    output: {
      travelTimes: createTransientView(graph, 'times', 'float32', vertexCount * percentiles.length),
      reachedCounts: createTransientView(graph, 'counts', 'uint32', vertexCount),
      status: createTransientView(graph, 'status', 'uint32', 2 * departureCount)
    }
  } satisfies GPUNetworkTravelTimePercentilesProps;
  return {device, graph, props};
}

it('independently ranks each timetable departure over multiple states and unreachable vertices', () => {
  const input = makeTimetablePercentileInput();
  const expected = rankScheduledDepartures(input);
  expect(Array.from(expected.travelTimes)).toEqual([
    0,
    0,
    0,
    0,
    4,
    6,
    8,
    Infinity,
    10,
    12,
    12,
    Infinity,
    11,
    13,
    15,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity
  ]);
  expect(expected.reachedCounts).toEqual(Uint32Array.of(4, 3, 3, 3, 0, 0));
  const actual = computeNetworkTravelTimePercentilesOnCPU(input);
  expect(actual.travelTimes).toEqual(expected.travelTimes);
  expect(actual.reachedCounts).toEqual(expected.reachedCounts);
  expect(actual.status).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1));
  expect(actual.unrepresentable).toEqual(new Uint32Array(expected.travelTimes.length));
});

it('retains float64 CPU interpolation at a transfer after preparing the departure', () => {
  const input = makeRoundedWindowPercentileInput();
  const actualCPU = computeNetworkTravelTimePercentilesOnCPU(input);
  expect(actualCPU.travelTimes).toEqual(Float32Array.of(0, 0, 2, 3, Infinity, Infinity));
  expect(actualCPU.reachedCounts).toEqual(Uint32Array.of(2, 2, 0));
  expect(actualCPU.status).toEqual(Uint32Array.of(1, 1, 1, 1));
});

it.each([1, 0.5 + 2 ** -24])('packs scheduled CPU departures for arrival %s', arrival => {
  const input: ScheduledPercentileInput = {
    ...makeTimetablePercentileInput(),
    stateVertices: Uint32Array.of(0, 1),
    transitions: Uint32Array.of(0, 1),
    costs: Float32Array.of(0.5, arrival),
    window: Float32Array.of(0, 0.1),
    departureCount: 6,
    vertexCount: 2,
    percentiles: [1, 100]
  };
  const runs = Array.from({length: input.departureCount}, (_, departureIndex) =>
    computeNetworkTimeRoutingOnCPU(getScheduledDepartureInput(input, departureIndex, 1))
  );
  const independent = rankDepartureElapsedTimes(
    input,
    runs.map(run => run.elapsedTimes!)
  );
  const actual = computeNetworkTravelTimePercentilesOnCPU(input);
  // Five steps of the stored 0.1f exceed 0.5 in binary64. Packing yields the exact boarding time.
  expect(getScheduledDepartureInput(input, 5).departure[0]).toBe(0.5);
  expect(independent.travelTimes).toEqual(Float32Array.of(0, 0, arrival - 0.5, arrival));
  expect(independent.reachedCounts).toEqual(Uint32Array.of(6, 6));
  expect(actual.travelTimes).toEqual(independent.travelTimes);
  expect(actual.reachedCounts).toEqual(independent.reachedCounts);
  const expectedStatus = Uint32Array.from(
    runs.flatMap(run => Array.from(run.summary.subarray(0, 2)))
  );
  expect(expectedStatus).toEqual(new Uint32Array(12).fill(1));
  expect(actual.status).toEqual(expectedStatus);
});

it('rounds ten backward steps to the midnight departure on the CPU', () => {
  const input = makeMidnightTimetablePercentileInput(11);
  // The exact product of ten and the stored -0.1f is slightly below -1. Rounding it before
  // adding 1 gives zero, the only departure that boards the midnight leg.
  const expectedTimes = Float32Array.of(0, 0, 1, Infinity);
  const expectedCounts = Uint32Array.of(11, 1);
  const oracle = rankScheduledDepartures(input);
  expect(oracle.travelTimes).toEqual(expectedTimes);
  expect(oracle.reachedCounts).toEqual(expectedCounts);
  const actual = computeNetworkTravelTimePercentilesOnCPU(input);
  expect(actual.travelTimes).toEqual(expectedTimes);
  expect(actual.reachedCounts).toEqual(expectedCounts);
  expect(actual.status).toEqual(new Uint32Array(22).fill(1));
});

it('validates the CPU schedule once and uses the operation ID for layout errors', async () => {
  const resolveContext = vi.spyOn(temporalContext, 'resolveGPUTemporalContext');
  try {
    const fixture = makeRoundedWindowPercentileInput();
    const operation = new CPUNetworkTravelTimePercentilesOperation({
      ...getPercentileOperationProps(fixture),
      id: 'rush-hour',
      stateCount: 2,
      transitionCount: 1,
      vertexCount: 2,
      departureCount: 3
    });
    expect(resolveContext).toHaveBeenCalledTimes(1);
    const vector = (
      format: GPUCPUVector['format'],
      values: Uint32Array | Float32Array
    ): GPUCPUVector => {
      const length = values.length / (format.endsWith('x2') ? 2 : 1);
      return {format, length, chunks: [{values, length}], pack: () => values};
    };
    const inputs = {
      stateVertices: vector('uint32', Uint32Array.of(0, 1)),
      transitions: vector('uint32x2', Uint32Array.of(0, 1)),
      costs: vector('float32x2', Float32Array.of(0, 1, 1, 2)),
      initialState: vector('uint32', Uint32Array.of(0)),
      window: vector('float32', Float32Array.of(0, 0.5))
    };
    const initial = await operation.execute({inputs});
    expect(initial['times']).toEqual(Float32Array.of(0, 0, 1, 1));
    expect(initial['status']).toEqual(Uint32Array.of(1, 1, 1, 1, 1, 1));
    await expect(async () =>
      operation.execute({
        inputs: {...inputs, costs: vector('float32x2', Float32Array.of(0, 1))}
      })
    ).rejects.toThrow(
      'rush-hour costs must hold 2 rows per transition for schedule.kind time-windows'
    );
    expect(await operation.execute({inputs})).toEqual(initial);
    expect(resolveContext).toHaveBeenCalledTimes(1);
  } finally {
    resolveContext.mockRestore();
  }
});

it('refuses invalid schedule settings and layouts at construction', () => {
  const {device, graph, props} = createConstructionFixture();
  try {
    const {schedule, output} = props;
    const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32x2', 6);
    const shortCosts = createTransientView(graph, 'short-costs', 'float32x2', 5);
    const shortWindow = createTransientView(graph, 'short-window', 'float32', 1);
    const shortStatus = createTransientView(graph, 'short-status', 'uint32', 4);
    const create = vi.spyOn(graph, 'createTransientBuffer');
    const conflicts =
      'schedule requires costModel, samplesPerTransition, waitingPolicy and maximumRelaxations to be omitted';
    const refusals: ReadonlyArray<[Partial<GPUNetworkTravelTimePercentilesProps>, string]> = [
      [{schedule: null as never}, 'schedule must declare a kind and temporalContext'],
      [
        {schedule: {...schedule, kind: 'unknown' as never}},
        'schedule.kind must be time-windows or transit-timetable'
      ],
      [
        {schedule: {...schedule, temporalContext: undefined as never}},
        'schedule.temporalContext must declare a float32-relative clock'
      ],
      [
        {
          schedule: {
            ...schedule,
            temporalContext: {...schedule.temporalContext, encoding: 'int64-words'}
          }
        },
        'schedule.temporalContext does not support int64-words times'
      ],
      [
        {
          schedule: {
            ...schedule,
            temporalContext: {...schedule.temporalContext, axis: {kind: 'regular', step: 1}}
          }
        },
        'schedule.temporalContext does not support a regular temporal axis'
      ],
      [{costModel: 'affine-duration'}, conflicts],
      [{samplesPerTransition: 2}, conflicts],
      [{waitingPolicy: 'wait-until-first-sample'}, conflicts],
      [{maximumRelaxations: 0}, conflicts],
      [
        {schedule: {...schedule, maximumIterations: 65537}},
        'schedule.maximumIterations must be an integer in [0, 65536]'
      ],
      [
        {schedule: {...schedule, kind: 'time-windows'}},
        'costs must hold 2 rows per transition for schedule.kind time-windows'
      ],
      [
        {costs: shortCosts},
        'costs must hold 1 row per transition for schedule.kind transit-timetable'
      ],
      [{costs: wrongFormat as never}, 'costs must be packed, uint32-aligned float32x2 GPU data'],
      [{window: shortWindow}, 'window must have 2 rows'],
      [{output: {...output, status: shortStatus}}, 'output.status must have 8 rows']
    ];
    for (const [override, message] of refusals) {
      expect(() => new GPUNetworkTravelTimePercentiles({...props, ...override})).toThrow(
        `${CONTRIBUTOR_ID} ${message}`
      );
    }
    expect(create).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('validates both named operations and snapshots the schedule before GPU lowering', () => {
  const {device, props} = createConstructionFixture();
  try {
    const input = makeTimetablePercentileInput();
    const declarations = {
      id: CONTRIBUTOR_ID,
      ...getPercentileOperationProps(input),
      schedule: input.schedule
    };
    for (const Operation of [
      GPUNetworkTravelTimePercentilesOperation,
      CPUNetworkTravelTimePercentilesOperation
    ]) {
      expect(() => new Operation({...declarations, maximumRelaxations: 1})).toThrow(
        `${CONTRIBUTOR_ID} schedule requires costModel`
      );
    }
    const operation = new GPUNetworkTravelTimePercentilesOperation(declarations);
    declarations.schedule.kind = 'time-windows';
    declarations.schedule.maximumIterations = 0;
    declarations.schedule.temporalContext.epoch = 1n;
    const views = {...props, ...props.output};
    const contributor = operation.createContributor(
      port => views[port as keyof typeof views] as never
    ) as GPUNetworkTravelTimePercentiles;
    expect(contributor.props.schedule).toEqual(makeTimetablePercentileInput().schedule);
    expect(contributor.props.costs).toBe(props.costs);
  } finally {
    device.destroy();
  }
});

it.each([
  [
    'maxStorageBuffersPerShaderStage',
    7,
    `kernel ${CONTRIBUTOR_ID}-routing-0 binds 8 storage buffers`
  ],
  ['maxComputeWorkgroupSizeX', 63, `${CONTRIBUTOR_ID}-routing-0 workgroupSize must be at most 63`]
] as const)('leaves the graph reusable after %s refuses the batch', (limit, value, diagnostic) => {
  const {device, graph, props} = createConstructionFixture();
  try {
    const originalLimit = device.limits[limit];
    const create = vi.spyOn(graph, 'createTransientBuffer');
    const contributor = new GPUNetworkTravelTimePercentiles(props);
    Object.defineProperty(device.limits, limit, {value, configurable: true});
    expect(() => contributor.getCommandNodes(graph)).toThrow(diagnostic);
    expect(create).not.toHaveBeenCalled();
    Object.defineProperty(device.limits, limit, {value: originalLimit});
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('checks physical routing STORAGE usage before declaring any batch scratch', () => {
  const {device, graph, props} = createConstructionFixture();
  const buffer = device.createBuffer({
    byteLength: props.stateVertices.length * 4,
    usage: Buffer.STORAGE
  });
  try {
    const stateVertices = importGraphBuffer(
      graph,
      'imported-vertices',
      buffer,
      'uint32',
      props.stateVertices.length
    );
    const create = vi.spyOn(graph, 'createTransientBuffer');
    const contributor = new GPUNetworkTravelTimePercentiles({...props, stateVertices});
    Object.defineProperty(buffer, 'usage', {value: Buffer.COPY_SRC, configurable: true});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${CONTRIBUTOR_ID}-routing-0 view 0 physical buffer usage must include Buffer.STORAGE`
    );
    expect(create).not.toHaveBeenCalled();
    Object.defineProperty(buffer, 'usage', {value: Buffer.STORAGE});
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('declares one cooperative schedule solve per departure and one finite-label conversion', () => {
  const {device, graph, props} = createConstructionFixture();
  try {
    const contributor = new GPUNetworkTravelTimePercentiles(props);
    props.schedule.kind = 'time-windows';
    props.schedule.maximumIterations = 0;
    props.schedule.temporalContext.epoch = 1n;
    expect(contributor.props.schedule?.temporalContext.epoch).toBe(0n);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(2 + props.departureCount);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const departureWindow = sources.get(`${CONTRIBUTOR_ID}-window`);
    expect(departureWindow).toContain('var<storage, read> window: array<u32>');
    expect(departureWindow).toContain('var<storage, read_write> departures: array<u32>');
    expect(departureWindow).toContain('getScheduledDepartureWord(window[windowOffset]');
    for (let departure = 0; departure < props.departureCount; departure++) {
      for (const {source: solve} of sources.getConfigurations(
        `${CONTRIBUTOR_ID}-routing-${departure}-scheduled`
      )) {
        expect(solve.match(/@binding\(/g)).toHaveLength(8);
        expect(solve).toContain('@workgroup_size(64)');
        expect(solve).toContain('labels[source] <= scheduleClosingTime(edge)');
        expect(solve).toContain('candidate < labels[targetState]');
        expect(solve).toContain('round < 6u');
      }
    }
    const publication = sources.get(`${CONTRIBUTOR_ID}-percentiles`);
    expect(publication).toContain('if (isFiniteValue(best)) { best = max(0.0, best - departures[');
    expect(publication).toContain('departure * 64u');
  } finally {
    device.destroy();
  }
});
