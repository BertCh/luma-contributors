// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  planRasterWindows,
  type RasterWindowPlanProps
} from '../../../src/raster-analysis/raster-window-planning/index';
import {
  planRasterWindowExecution,
  RasterWindowExecution,
  type RasterWindowExecutionInput,
  type RasterWindowExecutionProps
} from '../../../src/raster-analysis/windowed-execution/index';
import {
  computeResidentReference,
  decodeFixtureWindow,
  INTEGER_GRID,
  makeOutput,
  makeWindowPlan,
  NODATA
} from './windowed-execution-reference';

const ORDERED_VALUES = Float32Array.of(2 ** 60, -(2 ** 60), 1, 4);
const ROW_GRID = {...INTEGER_GRID, width: ORDERED_VALUES.length, height: 1};

function getFixtureProps(concurrentSlots = 3): RasterWindowExecutionProps {
  return {
    plan: makeWindowPlan(ROW_GRID, concurrentSlots, 1, 1),
    decodedBandCount: 1,
    format: 'float32',
    histogramEdges: [0, 1, 4],
    readWindow: ({window}) =>
      decodeFixtureWindow(ROW_GRID, window.availablePixelBounds, ORDERED_VALUES),
    executeWindow: summarizeOwnedFloatCell,
    output: makeOutput(2)
  };
}

function summarizeOwnedFloatCell(input: RasterWindowExecutionInput) {
  const [coreColumn, coreRow] = input.description.corePixelBounds!;
  const index = coreRow * input.description.grid.width + coreColumn;
  const samples = (input.raster.data as Float32Array).subarray(index, index + 1);
  const reference = computeResidentReference(samples, input.histogramEdges);
  // Scaling one finite binary32 sample by a power of two is exact in binary64.
  return {
    ...reference,
    sum: BigInt(Number(reference.sum) * 2 ** 149),
    histogram: Uint32Array.from(reference.histogram),
    status: {complete: 1}
  };
}

function makeGate() {
  let open!: () => void;
  const promise = new Promise<void>(resolve => {
    open = resolve;
  });
  return {promise, open};
}

it('rejects malformed execution props with named limits', () => {
  const props = getFixtureProps();
  const cases: [Partial<RasterWindowExecutionProps>, string][] = [
    [{plan: undefined}, 'plan must come from planRasterWindows'],
    [
      {plan: {...props.plan, concurrentSlots: 65}},
      'plan.concurrentSlots must be an integer in [1, 64]'
    ],
    [
      {plan: {...props.plan, windowCount: 0}},
      'plan.windowCount must be an integer in [1, 9007199254740991]'
    ],
    [
      {plan: {...props.plan, grid: {...props.plan.grid, width: 2 ** 30, height: 2 ** 30}}},
      'plan.grid cell count must be an integer in [1, 9007199254740991]'
    ],
    [{format: 'float64' as never}, 'format must be float32, sint32 or uint32'],
    [{histogramEdges: [1]}, 'histogramEdges must contain 2 to 257 values'],
    [{histogramEdges: [0, 1e50]}, 'histogramEdges[1] must be finite after float32 rounding'],
    [
      {histogramEdges: [1, 1 + 2 ** -25]},
      'histogramEdges must be strictly increasing in float32 representation'
    ],
    [
      {format: 'uint32', histogramEdges: [-1, 0]},
      'histogramEdges[0] must be an integer in [0, 4294967295]'
    ],
    [{readWindow: undefined}, 'readWindow must be a decoder callback'],
    [{executeWindow: undefined}, 'executeWindow must be an execution callback'],
    [{decodedBandCount: 257}, 'decodedBandCount must be an integer in [1, 256]'],
    [{windowOptions: [] as never}, 'windowOptions must be a band-selection object'],
    [
      {windowOptions: {bands: [1, 1]}},
      'windowOptions.bands must be distinct nonnegative safe integer payload positions'
    ],
    [
      {windowOptions: {alphaBand: -1}},
      'windowOptions.alphaBand must be null or a nonnegative safe integer payload position'
    ],
    [{windowOptions: {bands: [1]}}, 'windowOptions.bands must be less than decodedBandCount (1)'],
    [
      {windowOptions: {alphaBand: 1}},
      'windowOptions.alphaBand must be less than decodedBandCount (1)'
    ],
    [{output: undefined}, 'output must supply caller-owned statistics arrays'],
    [
      {output: {...props.output, maximum: undefined as never}},
      'output.maximum must be a Float64Array of length 1'
    ],
    [
      {output: {...props.output, histogram: new Float64Array(1)}},
      'output.histogram must be a Float64Array of length 2'
    ],
    [
      {output: {...props.output, status: {complete: new Uint32Array(2)}}},
      'output.status.complete must be a one-row Uint32Array'
    ],
    [
      {
        output: {
          ...props.output,
          status: Object.defineProperty({...props.output.status}, 'overflow', {
            value: new Uint32Array(1)
          })
        }
      },
      'output.status.overflow has no writer; supported fields: complete'
    ],
    [
      {output: {...props.output, minimum: props.output.sum}},
      'output.minimum must not overlap output.sum'
    ]
  ];
  for (const [patch, message] of cases) {
    expect(
      () => new RasterWindowExecution({...props, ...patch} as RasterWindowExecutionProps)
    ).toThrow(`raster-window-execution ${message}`);
  }
});

it.each([
  {width: 2048, height: 2048, maximumCoreWidth: 2048, halo: 0, bandCount: 4, limit: 4_194_303},
  {width: 4096, height: 4096, maximumCoreWidth: 4096, halo: 0, bandCount: 1, limit: 16_000_000},
  {width: 4096, height: 2048, maximumCoreWidth: 1536, halo: 256, bandCount: 4, limit: 4_194_303}
])('preflights clipped upload size before reading $width × $height with $bandCount bands', ({
  width,
  height,
  maximumCoreWidth,
  halo,
  bandCount,
  limit
}) => {
  const planProps: RasterWindowPlanProps = {
    grid: {...INTEGER_GRID, width, height},
    maximumByteLength: 1024 ** 3,
    maximumCoreWidth,
    halo: [halo, 0],
    input: {bandByteWidths: Array.from({length: bandCount}, () => 4), validity: 'per-band'}
  };
  const unrestricted = planRasterWindows(planProps);
  const inputCellCount = (plan: typeof unrestricted, index: number) => {
    const {inputGrid} = plan.getWindow(index);
    return inputGrid.width * inputGrid.height;
  };
  if (halo > 0) {
    expect(inputCellCount(unrestricted, 0)).toBeLessThanOrEqual(limit);
    expect(inputCellCount(unrestricted, 1)).toBe(2048 * 2048);
  } else {
    expect(unrestricted.windowCount).toBe(1);
    expect(inputCellCount(unrestricted, 0)).toBe(width * height);
  }
  let reads = 0;
  const props = {
    ...getFixtureProps(),
    plan: unrestricted,
    decodedBandCount: bandCount,
    readWindow() {
      reads++;
      throw new Error('preflight must run before reading');
    }
  };
  expect(() => new RasterWindowExecution(props)).toThrow(
    `raster-window-execution plan clipped input must fit ${limit} upload cells for ${bandCount} selected bands`
  );
  expect(reads).toBe(0);

  const plan = planRasterWindowExecution(planProps, bandCount);
  expect(plan.windowCount).toBeGreaterThan(unrestricted.windowCount);
  for (let index = 0; index < plan.windowCount; index++) {
    expect(inputCellCount(plan, index)).toBeLessThanOrEqual(16_000_000);
    expect(inputCellCount(plan, index) * 2 * bandCount * 4 + 4).toBeLessThanOrEqual(
      128 * 1024 ** 2
    );
  }
  expect(() => new RasterWindowExecution({...props, plan})).not.toThrow();
});

it('charges only clipped source cells and uses the declared band selection for uploads', () => {
  const planProps: RasterWindowPlanProps = {
    grid: {...INTEGER_GRID, width: 2048, height: 2047},
    maximumByteLength: 1024 ** 3,
    halo: 128,
    inputLayout: 'padded',
    input: {bandByteWidths: [4, 4, 4, 4], validity: 'per-band'}
  };
  const plan = planRasterWindowExecution(planProps, 4);
  expect(plan.windowCount).toBe(1);
  const {inputGrid, paddedInputGrid} = plan.getWindow(0);
  expect(inputGrid.width * inputGrid.height).toBeLessThan(4_194_303);
  expect(paddedInputGrid.width * paddedInputGrid.height).toBeGreaterThan(4_194_303);
  const props = {...getFixtureProps(), plan, decodedBandCount: 5};
  expect(() => new RasterWindowExecution(props)).toThrow('must fit 3355443 upload cells');
  expect(
    () => new RasterWindowExecution({...props, windowOptions: {bands: [0, 1, 2, 4]}})
  ).not.toThrow();
});

it('refuses a halo whose clipped footprint exceeds the upload cap even for one-cell cores', () => {
  expect(() =>
    planRasterWindowExecution(
      {
        grid: {...INTEGER_GRID, width: 2048, height: 2048},
        maximumByteLength: 1024 ** 3,
        halo: 2048,
        input: {bandByteWidths: [4, 4, 4, 4], validity: 'per-band'}
      },
      4
    )
  ).toThrow(
    'raster-window-execution-plan halo must fit a one-cell core within 4194303 clipped upload cells'
  );
});

it('counts integer edges and nodata in an independent hand-checkable resident oracle', () => {
  const expected = computeResidentReference(
    Uint32Array.of(1, 2, 3, 4, NODATA, 2, 5),
    [2, 3, 5],
    Uint8Array.of(1, 0, 2, 1, 1, 1, 1)
  );
  expect(expected).toEqual({sum: 15n, minimum: 1, maximum: 5, validCount: 5, histogram: [1, 3]});
});

it('folds out-of-order promises in plan order and retains slots through cleanup', async () => {
  const props = getFixtureProps();
  const events: string[] = [];
  const allowed = Array.from({length: ORDERED_VALUES.length}, makeGate);
  const executing = Array.from(allowed, makeGate);
  const released = Array.from(allowed, makeGate);
  const liveSlots = new Set<number>();
  const source = props.readWindow;
  props.readWindow = context => {
    const {
      window: {index},
      slot,
      deferRelease
    } = context;
    expect(liveSlots.has(slot)).toBe(false);
    liveSlots.add(slot);
    events.push(`read ${index}`);
    deferRelease(() => {
      expect(liveSlots.delete(slot)).toBe(true);
      events.push(`release ${index}`);
      released[index].open();
    });
    return source(context);
  };
  props.executeWindow = async input => {
    const {index} = input.window;
    executing[index].open();
    await allowed[index].promise;
    events.push(`finish ${index}`);
    return summarizeOwnedFloatCell(input);
  };
  const execution = new RasterWindowExecution(props);
  const run = execution.run();
  await Promise.all(executing.slice(0, 3).map(gate => gate.promise));
  await expect(execution.run()).rejects.toThrow('raster-window-execution run must be idle');
  allowed[2].open();
  await released[2].promise;
  expect(events).not.toContain('read 3');
  allowed[0].open();
  await executing[3].promise;
  allowed[3].open();
  await released[3].promise;
  allowed[1].open();
  await run;
  expect(events.filter(event => event.startsWith('finish'))).toEqual([
    'finish 2',
    'finish 0',
    'finish 3',
    'finish 1'
  ]);
  expect(events.indexOf('release 0')).toBeLessThan(events.indexOf('read 3'));
  expect(liveSlots.size).toBe(0);
  // The exact fold retains 1 and 4 alongside large cancelling values.
  expect(props.output.sum[0]).toBe(5);
  expect(props.output.minimum[0]).toBe(-(2 ** 60));
  expect(props.output.maximum[0]).toBe(2 ** 60);
  expect(props.output.validCount[0]).toBe(4);
  expect(Array.from(props.output.histogram)).toEqual([0, 2]);
  expect(props.output.status.complete[0]).toBe(1);
});

it('stops on a middle-window failure, drains late acquisitions and attempts every disposer', async () => {
  const props = getFixtureProps();
  const windows: number[] = [];
  const released: string[] = [];
  const firstMayFinishReading = makeGate();
  const lastMayFinishExecuting = makeGate();
  const lastIsExecuting = makeGate();
  const lastDisposerStarted = makeGate();
  const lastDisposerMayFinish = makeGate();
  const failed = makeGate();
  const middleFailure = new Error('middle execution failed');
  const cleanupFailure = new Error('middle release failed');
  let peerAbortReason: unknown;
  let peerIndex: number | undefined;
  const source = props.readWindow;
  props.readWindow = async context => {
    const {
      window: {index},
      deferRelease
    } = context;
    windows.push(index);
    deferRelease(async () => {
      if (index === 2) {
        lastDisposerStarted.open();
        await lastDisposerMayFinish.promise;
      }
      released.push(`read ${index}`);
    });
    if (index === 0) {
      await firstMayFinishReading.promise;
      deferRelease(() => {
        released.push('late read 0');
      });
    }
    return source(context);
  };
  props.executeWindow = async input => {
    const {
      window: {index},
      signal,
      deferRelease
    } = input;
    if (index === 1) {
      signal.addEventListener('abort', failed.open, {once: true});
      deferRelease(() => {
        released.push('failed execution 1');
        throw cleanupFailure;
      });
      await lastIsExecuting.promise;
      throw middleFailure;
    }
    peerIndex = index;
    deferRelease(() => {
      released.push('execution 2');
    });
    lastIsExecuting.open();
    await lastMayFinishExecuting.promise;
    peerAbortReason = signal.reason;
    return summarizeOwnedFloatCell(input);
  };
  const execution = new RasterWindowExecution(props);
  let settled = false;
  const run = execution.run().finally(() => {
    settled = true;
  });
  const rejection = expect(run).rejects.toMatchObject({errors: [middleFailure, cleanupFailure]});
  await failed.promise;
  firstMayFinishReading.open();
  lastMayFinishExecuting.open();
  await lastDisposerStarted.promise;
  try {
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(settled).toBe(false);
  } finally {
    lastDisposerMayFinish.open();
  }
  await rejection;
  expect(peerIndex).toBe(2);
  expect(peerAbortReason).toBe(middleFailure);
  expect(windows).toEqual([0, 1, 2]);
  expect(released.slice().sort()).toEqual([
    'execution 2',
    'failed execution 1',
    'late read 0',
    'read 0',
    'read 1',
    'read 2'
  ]);
  expect(released.indexOf('late read 0')).toBeLessThan(released.indexOf('read 0'));
  expect(released.indexOf('failed execution 1')).toBeLessThan(released.indexOf('read 1'));
  expect(props.output.status.complete[0]).toBe(0);
  expect(props.output.sum[0]).toBe(-123);
  expect(Array.from(props.output.histogram)).toEqual([-123, -123]);
});

it('supports pre-abort, cancellation during cleanup and replay after cancellation', async () => {
  const props = getFixtureProps(1);
  const controller = new AbortController();
  const cleanupStarted = makeGate();
  const mayFinish = makeGate();
  const source = props.readWindow;
  const reads: number[] = [];
  props.readWindow = context => {
    reads.push(context.window.index);
    if (reads.length === 1) {
      context.deferRelease(async () => {
        cleanupStarted.open();
        await mayFinish.promise;
      });
    }
    return source(context);
  };
  const execution = new RasterWindowExecution(props);
  const cancelled = new Error('cancelled by test');
  const aborted = new AbortController();
  aborted.abort(cancelled);
  await expect(execution.run(aborted.signal)).rejects.toBe(cancelled);
  expect(reads).toEqual([]);
  const run = execution.run(controller.signal);
  const rejection = expect(run).rejects.toBe(cancelled);
  await cleanupStarted.promise;
  controller.abort(cancelled);
  mayFinish.open();
  await rejection;
  expect(reads).toEqual([0]);
  expect(props.output.status.complete[0]).toBe(0);
  await execution.run();
  expect(reads).toEqual([0, 0, 1, 2, 3]);
  expect(props.output.status.complete[0]).toBe(1);
  expect(props.output.sum[0]).toBe(5);
});

it('refuses mismatched decoded geometry and an incomplete callback before publishing', async () => {
  const props = getFixtureProps(1);
  const shortRead = new RasterWindowExecution({
    ...props,
    readWindow: () => decodeFixtureWindow(ROW_GRID, [0, 0, 1, 1], ORDERED_VALUES)
  });
  await expect(shortRead.run()).rejects.toThrow(
    'raster-window-execution window 0 readWindow must return 3 × 1 clipped cells'
  );
  const wrongBandCount = new RasterWindowExecution({...props, decodedBandCount: 2});
  await expect(wrongBandCount.run()).rejects.toThrow(
    'raster-window-execution window 0 readWindow must return decodedBandCount (2) bands'
  );
  const incomplete = new RasterWindowExecution({
    ...props,
    executeWindow: input => ({...summarizeOwnedFloatCell(input), status: {complete: 0}})
  });
  await expect(incomplete.run()).rejects.toThrow(
    'raster-window-execution window 0 executeWindow status.complete must be 1'
  );
  expect(props.output.status.complete[0]).toBe(0);
});

it('copies partial counts before releasing the associated staging and publishes empty extrema as NaN', async () => {
  const props = getFixtureProps(2);
  const output = props.output;
  const execution = new RasterWindowExecution({
    ...props,
    executeWindow: input => {
      const partial = summarizeOwnedFloatCell(input);
      input.deferRelease(() => {
        partial.histogram.fill(999);
      });
      return partial;
    }
  });
  await execution.run();
  expect(Array.from(output.histogram)).toEqual([0, 2]);
  const empty = new RasterWindowExecution({
    ...props,
    executeWindow: () => ({
      sum: 0n,
      minimum: 0,
      maximum: 0,
      validCount: 0,
      histogram: new Uint32Array(2),
      status: {complete: 1}
    })
  });
  await empty.run();
  expect(output.sum[0]).toBe(0);
  expect(output.minimum[0]).toBeNaN();
  expect(output.maximum[0]).toBeNaN();
  expect(output.validCount[0]).toBe(0);
  expect(Array.from(output.histogram)).toEqual([0, 0]);
  expect(output.status.complete[0]).toBe(1);
});
