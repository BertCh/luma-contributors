// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {createTransientView, type GPUCPUVector} from '@luma.gl/graph/gpu-core';
import * as temporalContext from '../../../../src/analysis-core/contracts/temporal-context';
import {
  computeNetworkTimeRoutingOnCPU,
  CPUNetworkTimeRoutingOperation
} from '../../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  GPUNetworkTimeRouting,
  type GPUNetworkTimeRoutingProps
} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing';
import {
  GPUNetworkTimeRoutingOperation,
  type NetworkScheduledRoutingOperationProps
} from '../../../../src/gpu-network/network-optimization/gpu-network-time-routing-operation';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {createOracleContext} from '../../adjacency-matrix/network-output-oracle-test-utils';
import {
  enumerateScheduledItineraryArrivals,
  makeSeparatedClockInput,
  makeTimeWindowsInput,
  makeTimetableInput,
  makeWindowTransferInput,
  MISSING_TRANSITION,
  SCHEDULE_CLOCK,
  WINDOW_TRANSFER_CASES
} from './time-routing-schedule-oracle';

for (const {name, input, arrivals} of WINDOW_TRANSFER_CASES) {
  it(`checks the exact itinerary and CPU arrivals for ${name}`, () => {
    expect(Array.from(enumerateScheduledItineraryArrivals(input))).toEqual(arrivals);
    const result = computeNetworkTimeRoutingOnCPU(input);
    expect(Array.from(result.arrivals)).toEqual(arrivals);
    expect(result.status.converged).toEqual(Uint32Array.of(1));
  });
}

it('keeps sub-ULP lateness in the exact itinerary even when the CPU clock rounds it away', () => {
  const input = makeWindowTransferInput(1 + 2 ** -23, [1, 512, 257, 512 + 2 ** -14], [512, 513]);
  // The slope is 2^-14 / 256 = 2^-22, so the first label is 512 + 2^-45.
  // The destination is unreachable on the exact clock. The float64 clock rounds to 512.
  expect(Array.from(enumerateScheduledItineraryArrivals(input))).toEqual([
    1 + 2 ** -23,
    512,
    Infinity
  ]);
  expect(Array.from(computeNetworkTimeRoutingOnCPU(input).arrivals)).toEqual([
    1 + 2 ** -23,
    512,
    513
  ]);
});

function makeScheduledOperationProps(): NetworkScheduledRoutingOperationProps {
  return {
    id: 'scheduled-replay',
    schedule: {kind: 'time-windows', temporalContext: SCHEDULE_CLOCK},
    stateCount: 3,
    transitionCount: 2,
    stateVertices: 'stateVertices',
    transitions: 'transitions',
    costs: 'costs',
    endpoints: 'endpoints',
    departure: 'departure',
    output: {
      arrivals: 'arrivals',
      predecessorTransitions: 'predecessors',
      summary: 'summary',
      status: {converged: 'done'}
    }
  };
}

it('rejects an inherited status destination on both schedule operation constructors', () => {
  const props = makeScheduledOperationProps();
  const status = Object.assign(Object.create({complete: 'certificate'}), {converged: 'done'});
  for (const Operation of [GPUNetworkTimeRoutingOperation, CPUNetworkTimeRoutingOperation]) {
    expect(() => new Operation({...props, output: {...props.output, status}})).toThrow(
      'scheduled-replay output.status.complete has no writer; supported fields:'
    );
  }
});

it('validates the CPU schedule once and attributes malformed live rows to the operation', async () => {
  const resolveContext = vi.spyOn(temporalContext, 'resolveGPUTemporalContext');
  try {
    const operation = new CPUNetworkTimeRoutingOperation(makeScheduledOperationProps());
    expect(resolveContext).toHaveBeenCalledTimes(1);
    const fixture = makeWindowTransferInput(7, [0, 0, 25, 25], [7, 9]);
    const vector = (
      format: GPUCPUVector['format'],
      values: Uint32Array | Float32Array
    ): GPUCPUVector => {
      const length = values.length / (format.endsWith('x2') ? 2 : 1);
      return {format, length, chunks: [{values, length}], pack: () => values};
    };
    const inputs = {
      stateVertices: vector('uint32', fixture.stateVertices),
      transitions: vector('uint32x2', fixture.transitions),
      costs: vector('float32x2', fixture.costs),
      endpoints: vector('uint32', fixture.endpoints),
      departure: vector('float32', fixture.departure)
    };
    const first = await operation.execute({inputs});
    expect(first['arrivals']).toEqual(Float32Array.of(7, 7, 9));
    await expect(async () =>
      operation.execute({
        inputs: {...inputs, costs: vector('float32x2', fixture.costs.subarray(0, 6))}
      })
    ).rejects.toThrow('scheduled-replay costs must hold 2 rows per transition');
    const second = await operation.execute({
      inputs: {...inputs, departure: vector('float32', Float32Array.of(8))}
    });
    expect(second['arrivals']).toEqual(Float32Array.of(8, 8, Infinity));
    expect(resolveContext).toHaveBeenCalledTimes(1);
  } finally {
    resolveContext.mockRestore();
  }
});

for (const [limit, value, message] of [
  ['maxStorageBuffersPerShaderStage', 7, 'kernel scheduled-preflight binds 8 storage buffers'],
  ['maxComputeWorkgroupSizeX', 63, 'scheduled-preflight workgroupSize must be at most 63'],
  ['maxComputeInvocationsPerWorkgroup', 63, 'scheduled-preflight workgroupSize must be at most 63']
] as const) {
  it(`leaves the private summary name available after preflight refuses ${limit}`, () => {
    const device = createNullWebGPUDevice();
    const context = createOracleContext(device);
    const {graph, input, output} = context;
    try {
      Object.defineProperty(device.limits, limit, {value});
      const router = new GPUNetworkTimeRouting({
        id: 'scheduled-preflight',
        schedule: {kind: 'transit-timetable', temporalContext: SCHEDULE_CLOCK},
        stateVertices: input('vertices', 'uint32', [0, 1]),
        transitions: input('transitions', 'uint32x2', [0, 1]),
        costs: input('costs', 'float32x2', [1, 2]),
        endpoints: input('endpoints', 'uint32', [0, 1]),
        departure: input('departure', 'float32', [0]),
        output: {
          arrivals: output('arrivals', 'float32', 2),
          predecessorTransitions: output('parents', 'uint32', 2),
          summary: output('summary', 'uint32', 4),
          status: {iterationCount: output('iterations', 'uint32')}
        }
      });
      expect(() => router.getCommandNodes(graph)).toThrow(message);
      expect(() =>
        createTransientView(graph, 'scheduled-preflight-summary-with-iterations', 'uint32', 5)
      ).not.toThrow();
    } finally {
      context.destroy();
      device.destroy();
    }
  });
}

it('waits for a decreasing arrival window and interpolates the connecting window', () => {
  const input = makeTimeWindowsInput();
  const result = computeNetworkTimeRoutingOnCPU(input);
  expect(Array.from(result.arrivals)).toEqual([3, 9, 11, 11, 4, 11, 10, Infinity]);
  expect(result.arrivals).toEqual(enumerateScheduledItineraryArrivals(input));
  expect(Array.from(result.elapsedTimes!)).toEqual([0, 6, 8, 8, 1, 8, 7, Infinity]);
  expect(Array.from(result.predecessorTransitions)).toEqual([
    MISSING_TRANSITION,
    1,
    0,
    3,
    4,
    5,
    6,
    MISSING_TRANSITION
  ]);
  expect(Array.from(result.summary)).toEqual([1, 1, 2, 0x41300000]);
  expect(result.status.iterationCount).toEqual(Uint32Array.of(3));
});

it('boards the overtaking express, catches an exact transfer and skips a missed trip', () => {
  const input = makeTimetableInput();
  const result = computeNetworkTimeRoutingOnCPU(input);
  expect(Array.from(result.arrivals)).toEqual([3, 7, 9, 9, 9, Infinity, Infinity]);
  expect(result.arrivals).toEqual(enumerateScheduledItineraryArrivals(input));
  expect(Array.from(result.predecessorTransitions)).toEqual([
    MISSING_TRANSITION,
    2,
    0,
    4,
    5,
    MISSING_TRANSITION,
    MISSING_TRANSITION
  ]);
  expect(Array.from(result.summary)).toEqual([1, 1, 2, 0x41100000]);
  expect(result.status.iterationCount).toEqual(Uint32Array.of(3));
});

it('retains the timetable clock through boarding and summary publication', () => {
  const input = makeSeparatedClockInput();
  const result = computeNetworkTimeRoutingOnCPU(input);
  expect(Array.from(result.arrivals)).toEqual([2, 2 ** 25 + 4, Infinity, 2 ** 25 + 4]);
  expect(result.arrivals).toEqual(enumerateScheduledItineraryArrivals(input));
  expect(Array.from(result.elapsedTimes!)).toEqual([0, 2 ** 25, Infinity, 2 ** 25]);
  expect(Array.from(result.summary)).toEqual([1, 1, 1, 0x4c000001]);
});

it('keeps incumbents on exhaustion and rewrites every field for malformed schedules', () => {
  const input = makeTimeWindowsInput();
  const limited = computeNetworkTimeRoutingOnCPU({
    ...input,
    schedule: {...input.schedule, maximumIterations: 1}
  });
  expect(Array.from(limited.arrivals)).toEqual([3, 9, Infinity, 11, 4, Infinity, 10, Infinity]);
  expect(Array.from(limited.summary)).toEqual([1, 0, 3, 0x41300000]);
  expect(limited.status).toEqual({
    invalidCount: Uint32Array.of(0),
    converged: Uint32Array.of(0),
    iterationCount: Uint32Array.of(1),
    iterationLimitReached: Uint32Array.of(1)
  });
  const zero = computeNetworkTimeRoutingOnCPU({
    ...input,
    schedule: {...input.schedule, maximumIterations: 0}
  });
  expect(Array.from(zero.arrivals)).toEqual([3, ...Array(7).fill(Infinity)]);
  expect(Array.from(zero.summary)).toEqual([1, 0, MISSING_TRANSITION, 0x7f800000]);
  expect(zero.status.iterationCount).toEqual(Uint32Array.of(0));
  expect(zero.status.iterationLimitReached).toEqual(Uint32Array.of(1));
  const empty = computeNetworkTimeRoutingOnCPU({
    ...input,
    transitions: new Uint32Array(),
    costs: new Float32Array()
  });
  expect(Array.from(empty.arrivals)).toEqual(Array.from(zero.arrivals));
  expect(Array.from(empty.summary)).toEqual([1, 1, MISSING_TRANSITION, 0x7f800000]);
  expect(empty.status.iterationCount).toEqual(Uint32Array.of(1));

  for (const window of [
    [1, 2, 0, 2],
    [1, 2, 1, 3],
    [1, 2, 2, 1],
    [1, 2, 2, NaN]
  ]) {
    const costs = input.costs.slice();
    costs.set(window, costs.length - 4); // The malformed transition would otherwise be missed.
    const invalid = computeNetworkTimeRoutingOnCPU({...input, costs});
    expect(invalid.arrivals).toEqual(new Float32Array(8).fill(Infinity));
    expect(invalid.elapsedTimes).toEqual(new Float32Array(8).fill(Infinity));
    expect(invalid.predecessorTransitions).toEqual(new Uint32Array(8).fill(MISSING_TRANSITION));
    expect(Array.from(invalid.summary)).toEqual([0, 0, MISSING_TRANSITION, 0x7f800000]);
    expect(invalid.status).toEqual({
      invalidCount: Uint32Array.of(1),
      converged: Uint32Array.of(0),
      iterationCount: Uint32Array.of(0),
      iterationLimitReached: Uint32Array.of(0)
    });
  }
});

it('validates packed schedule shapes and controls, and snapshots the selected WGSL route', () => {
  const device = createNullWebGPUDevice();
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  try {
    const fixture = makeTimeWindowsInput();
    const props: GPUNetworkTimeRoutingProps = {
      id: 'scheduled-routing',
      schedule: {...fixture.schedule},
      stateVertices: input('vertices', 'uint32', Array.from(fixture.stateVertices)),
      transitions: input('transitions', 'uint32x2', Array.from(fixture.transitions)),
      costs: input('costs', 'float32x2', Array.from(fixture.costs)),
      endpoints: input('endpoints', 'uint32', Array.from(fixture.endpoints)),
      departure: input('departure', 'float32', Array.from(fixture.departure)),
      output: {
        arrivals: output('arrivals', 'float32', 8),
        elapsedTimes: output('elapsed', 'float32', 8),
        predecessorTransitions: output('parents', 'uint32', 8),
        summary: output('summary', 'uint32', 4),
        status: {iterationCount: output('iterations', 'uint32')}
      }
    };
    const schedule = fixture.schedule;
    const refusals: ReadonlyArray<[Partial<GPUNetworkTimeRoutingProps>, string]> = [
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
      [
        {schedule: {...schedule, maximumIterations: 65537}},
        'schedule.maximumIterations must be an integer in [0, 65536]'
      ],
      [
        {maximumRelaxations: 1},
        'schedule requires costModel, samplesPerTransition, waitingPolicy and maximumRelaxations to be omitted'
      ],
      [
        {costModel: 'affine-duration'},
        'schedule requires costModel, samplesPerTransition, waitingPolicy and maximumRelaxations to be omitted'
      ],
      [
        {schedule: {...schedule, kind: 'transit-timetable'}},
        'costs must hold 1 row per transition for schedule.kind transit-timetable'
      ],
      [
        {costs: output('short-costs', 'float32x2', 9)},
        'costs must hold 2 rows per transition for schedule.kind time-windows'
      ],
      [
        {costs: output('wrong-cost-format', 'uint32x2', 18) as never},
        'costs must be packed, uint32-aligned float32x2 GPU data'
      ],
      [
        {stateVertices: createTransientView(graph, 'large-states', 'uint32', 257)},
        'stateVertices rows must be an integer in [1, 256]'
      ],
      [
        {transitions: createTransientView(graph, 'large-transitions', 'uint32x2', 4097)},
        'transitions rows must be an integer in [0, 4096]'
      ],
      [{endpoints: props.output.summary}, 'endpoints must hold 2 rows'],
      [{departure: props.output.arrivals}, 'departure must hold one row'],
      [
        {output: {...props.output, elapsedTimes: props.departure}},
        'output.elapsedTimes must have one row per state'
      ],
      [
        {output: {...props.output, status: {iterationCount: props.output.summary}}},
        'output.status.iterationCount must hold one row'
      ],
      [
        {output: {...props.output, status: {complete: props.output.summary} as never}},
        'output.status.complete must be a supported field'
      ],
      [
        {output: {...props.output, elapsedTimes: props.output.arrivals}},
        'output views must use distinct buffers'
      ]
    ];
    for (const [override, message] of refusals)
      expect(() => new GPUNetworkTimeRouting({...props, ...override})).toThrow(
        `scheduled-routing ${message}`
      );

    const routing = new GPUNetworkTimeRouting(props);
    props.schedule!.kind = 'transit-timetable';
    props.schedule!.maximumIterations = 0;
    props.output.arrivals = output('redirected-arrivals', 'float32', 8);
    const nodes = routing.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    for (const {source} of sources.getConfigurations('scheduled-routing-scheduled')) {
      expect(() => new WgslParser().parse(source)).not.toThrow();
      expect(source.match(/@binding\(/g)).toHaveLength(8);
      expect(source).toContain('costsOffset + 4u * edge + 2u');
      expect(source).toContain('labels[source] <= scheduleClosingTime(edge)');
      expect(source).toContain('round < 8u');
      expect(source).toContain('workgroupUniformLoad(&running)');
    }
    expect(routing.props.output.arrivals).not.toBe(props.output.arrivals);
  } finally {
    context.destroy();
    device.destroy();
  }
});
