// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUWaveFunctionCollapseParameterValues,
  GPUWaveFunctionCollapse,
  GPUWaveFunctionCollapsePropagation
} from '../../../src/raster-analysis/wave-function-collapse/index';
import {ROUND_DISPATCH_WORDS} from '../../../src/raster-analysis/wave-function-collapse/wave-function-collapse-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  FULL_PRIORITY_TIE,
  NONCOMMUTING_SQUARE,
  RESTART_WITNESS_SEED,
  resolveArcConsistency,
  runWaveFunctionCollapseReference,
  runWaveFunctionCollapsePropagationReference,
  type WaveFunctionCollapseReferenceOptions
} from './wave-function-collapse-reference';

const PREFIX = [0xabcd1234, 0xfedc5678, 0x1234abcd];
const SUFFIX = 0xf000beef;
const UNWRITTEN = 0xdeadbeef;
const MISSING_TILE = 0xffffffff;

type ReplayOptions = Partial<
  Pick<WaveFunctionCollapseReferenceOptions, 'seed' | 'initialDomains' | 'east' | 'south'>
>;

function createFixture(
  device: Device,
  options: WaveFunctionCollapseReferenceOptions,
  mode: 'collapse' | 'propagate',
  inspectDispatch = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const {width, height, tileCount, maximumIterations, maximumRestarts} = options;

  const createView = (name: string, length: number) => {
    const buffer = createOutputBuffer(device, length + PREFIX.length + 1);
    buffers.push(buffer);
    buffer.write(Uint32Array.from([...PREFIX, ...Array<number>(length).fill(UNWRITTEN), SUFFIX]));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format: 'uint32', length, byteOffset: 4 * PREFIX.length})
    };
  };

  const destroy = () => {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  };
  try {
    const parameters = createView('parameters', 1 + 2 * tileCount);
    const initialDomains = options.initialDomains
      ? createView('initial-domains', width * height)
      : undefined;
    const resultValues = createView('result-values', width * height);
    const status = {
      complete: createView('complete', 1),
      converged: createView('converged', 1),
      contradiction: createView('contradiction', 1),
      iterationCount: createView('iteration-count', 1),
      iterationLimitReached: createView('iteration-limit-reached', 1)
    };
    const restartCount = mode === 'collapse' ? createView('restart-count', 1) : undefined;
    const props = {
      grid: {
        width,
        height,
        affine: [2, 0, 18, 0, -3, 45] as const,
        pixelInterpretation: 'area' as const
      },
      tileCount,
      maximumIterations,
      parameters: parameters.view,
      initialDomains: initialDomains?.view
    };
    const statusViews = {
      complete: status.complete.view,
      converged: status.converged.view,
      contradiction: status.contradiction.view,
      iterationCount: status.iterationCount.view,
      iterationLimitReached: status.iterationLimitReached.view
    };
    const contributor = restartCount
      ? new GPUWaveFunctionCollapse({
          ...props,
          maximumRestarts,
          output: {
            tileIds: resultValues.view,
            status: {...statusViews, restartCount: restartCount.view}
          }
        })
      : new GPUWaveFunctionCollapsePropagation({
          ...props,
          output: {domains: resultValues.view, status: statusViews}
        });
    const nodes = contributor.getCommandNodes(graph);
    graph.add(nodes);

    const dispatchTables = inspectDispatch
      ? [0, 1].map(parity => {
          const condition = nodes.find(
            node => node.id === `${contributor.id}-advance-${parity}`
          )?.condition;
          if (condition?.source !== 'gpu')
            throw new Error(`Missing GPU dispatch table for round ${parity}`);
          const length = condition.buffer.byteLength / 4;
          const table = graph.createDataView(condition.buffer, {format: 'uint32', length});
          const snapshot = createView(`dispatch-snapshot-${parity}`, length);
          graph.add(
            createWGSLKernelNode(graph, {
              id: `snapshot-dispatch-${parity}`,
              operation: 'TestWaveFunctionCollapse',
              invocationCount: length,
              // Force the capture after the last possible arm, and retain the allocated table until then.
              bindings: [
                getWGSLKernelBinding('table', table),
                getWGSLKernelBinding('snapshot', snapshot.view, 'read_write')
              ],
              body: 'snapshot[snapshotOffset + index] = table[tableOffset + index];'
            })
          );
          return snapshot.buffer;
        })
      : [];
    const executable = graph.compile();
    compiled = executable;

    async function readView(buffer: Buffer): Promise<number[]> {
      const values = await readUint32(buffer);
      expect(values.slice(0, PREFIX.length)).toEqual(PREFIX);
      expect(values.at(-1)).toBe(SUFFIX);
      return values.slice(PREFIX.length, -1);
    }

    return {
      async run(overrides: ReplayOptions = {}) {
        const runOptions = {...options, ...overrides};
        const packed = getGPUWaveFunctionCollapseParameterValues(runOptions);
        const initial = runOptions.initialDomains;
        parameters.buffer.write(packed, PREFIX.length * 4);
        if (initialDomains && initial)
          initialDomains.buffer.write(Uint32Array.from(initial), PREFIX.length * 4);
        submitGraph(device, executable);
        const [values, actualStatus, dispatch] = await Promise.all([
          readView(resultValues.buffer),
          Promise.all(
            Object.entries(restartCount ? {...status, restartCount} : status).map(
              async ([name, port]) => {
                const [value] = await readView(port.buffer);
                return [name, value] as const;
              }
            )
          ),
          Promise.all(dispatchTables.map(readView))
        ]);
        expect(await readView(parameters.buffer)).toEqual(Array.from(packed));
        if (initialDomains && initial)
          expect(await readView(initialDomains.buffer)).toEqual(Array.from(initial));
        return {values, status: Object.fromEntries(actualStatus), dispatch};
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function createSolver(device: Device, options: WaveFunctionCollapseReferenceOptions) {
  const fixture = createFixture(device, options, 'collapse');
  return {
    async run(overrides: ReplayOptions = {}) {
      const {values: tileIds, status} = await fixture.run(overrides);
      const result = {tileIds, status};
      expect(result).toEqual(runWaveFunctionCollapseReference({...options, ...overrides}));
      return result;
    },
    destroy: fixture.destroy
  };
}

it('propagates asymmetric cardinal rules and replays after an empty-domain contradiction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 2,
    height: 2,
    tileCount: 4,
    east: [2, 0, 8, 0],
    south: [4, 8, 0, 0],
    initialDomains: [1, 15, 15, 15],
    maximumIterations: 5,
    maximumRestarts: 1
  };
  const solver = createSolver(device, options);
  try {
    const solved = await solver.run();
    expect(solved.tileIds).toEqual([0, 1, 2, 3]);
    expect(solved.tileIds).toEqual(resolveArcConsistency(options).map(([tile]) => tile));
    expect(solved.status).toMatchObject({complete: 1, iterationCount: 2, restartCount: 0});
    const impossible = await solver.run({initialDomains: [0, 15, 15, 15]});
    expect(impossible.tileIds[0]).toBe(MISSING_TILE);
    expect(impossible.status).toMatchObject({
      complete: 0,
      contradiction: 1,
      iterationCount: 2,
      restartCount: 1
    });
    const changedRules = await solver.run({east: [0, 0, 0, 0]});
    expect(changedRules.tileIds).toEqual(Array<number>(4).fill(MISSING_TILE));
    expect(changedRules.status).toMatchObject({complete: 0, contradiction: 1, restartCount: 1});
    expect(await solver.run()).toEqual(solved);
  } finally {
    solver.destroy();
  }
});

it('applies the global sweep budget and publishes the last completed Jacobi plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 5,
    height: 1,
    tileCount: 2,
    east: [2, 1],
    south: [0, 0],
    initialDomains: [1, 3, 3, 3, 3]
  };
  for (const [maximumIterations, expected] of [
    [0, [0, MISSING_TILE, MISSING_TILE, MISSING_TILE, MISSING_TILE]],
    [1, [0, 1, MISSING_TILE, MISSING_TILE, MISSING_TILE]],
    [2, [0, 1, 0, MISSING_TILE, MISSING_TILE]],
    [4, [0, 1, 0, 1, 0]],
    [5, [0, 1, 0, 1, 0]]
  ] as const) {
    const solver = createSolver(device, {...options, maximumIterations});
    try {
      const result = await solver.run();
      expect(result.tileIds).toEqual(expected);
      expect(result.status).toMatchObject({
        complete: Number(maximumIterations === 5),
        iterationCount: maximumIterations,
        iterationLimitReached: Number(maximumIterations < 5)
      });
    } finally {
      solver.destroy();
    }
  }
});

it('selects a least-entropy cell beyond the first reduction group and preserves tile 31', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rules = Array<number>(32).fill(MISSING_TILE);
  const options = {
    width: 257,
    height: 1,
    tileCount: 32,
    east: rules,
    south: rules,
    initialDomains: [...Array<number>(255).fill(0x80000000), MISSING_TILE, 0x80000001],
    maximumIterations: 2
  };
  const solver = createSolver(device, options);
  try {
    const result = await solver.run();
    expect(result.tileIds.slice(0, 255)).toEqual(Array<number>(255).fill(31));
    expect(result.tileIds[255]).toBe(MISSING_TILE);
    expect([0, 31]).toContain(result.tileIds[256]);
    expect(result.status).toMatchObject({complete: 0, iterationCount: 2, iterationLimitReached: 1});
  } finally {
    solver.destroy();
  }
});

it('replays seeded equal-entropy choices and escapes a cycle contradiction with a restart', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tieOptions = {
    width: 4,
    height: 1,
    tileCount: 2,
    east: [3, 3],
    south: [3, 3],
    maximumIterations: 2
  };
  const ties = createSolver(device, tieOptions);
  try {
    const first = await ties.run();
    expect(first.tileIds).toEqual([MISSING_TILE, MISSING_TILE, 0, MISSING_TILE]);
    const other = await ties.run({seed: 1});
    expect(other.tileIds).toEqual([MISSING_TILE, MISSING_TILE, MISSING_TILE, 1]);
    expect(await ties.run()).toEqual(first);
  } finally {
    ties.destroy();
  }

  const seed = RESTART_WITNESS_SEED;
  for (const [maximumIterations, maximumRestarts, expectedTiles, expectedStatus] of [
    [
      2,
      1,
      [0, 1, 0, MISSING_TILE],
      {complete: 0, contradiction: 0, iterationCount: 2, iterationLimitReached: 1, restartCount: 0}
    ],
    [
      3,
      1,
      [0, 1, 0, MISSING_TILE],
      {complete: 0, contradiction: 1, iterationCount: 3, iterationLimitReached: 1, restartCount: 0}
    ],
    [
      10,
      0,
      [0, 1, 0, MISSING_TILE],
      {complete: 0, contradiction: 1, iterationCount: 3, iterationLimitReached: 0, restartCount: 0}
    ],
    [
      10,
      1,
      [3, 3, 3, 3],
      {complete: 1, contradiction: 0, iterationCount: 7, iterationLimitReached: 0, restartCount: 1}
    ]
  ] as const) {
    const solver = createSolver(device, {
      ...NONCOMMUTING_SQUARE,
      seed,
      maximumIterations,
      maximumRestarts
    });
    try {
      const result = await solver.run();
      expect(result.status).toMatchObject(expectedStatus);
      expect(result.tileIds).toEqual(expectedTiles);
    } finally {
      solver.destroy();
    }
  }
});

it('uses the low 16 random bits when the high 16 bits collide', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const solver = createSolver(device, FULL_PRIORITY_TIE);
  try {
    const result = await solver.run();
    expect(result.tileIds[190]).toBe(MISSING_TILE);
    expect(result.tileIds[237]).toBe(0);
  } finally {
    solver.destroy();
  }
});

it('publishes arc-consistent domain masks for caller observations and stops on contradiction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 1,
    height: 1,
    tileCount: 2,
    east: [0, 0],
    south: [0, 0],
    initialDomains: [3],
    maximumIterations: 4
  };
  const fixture = createFixture(device, options, 'propagate');
  try {
    for (const [initialDomains, expected, contradiction] of [
      [[3], 3, 0],
      [[1], 1, 0],
      [[0], 0, 1]
    ] as const) {
      const {values: domains, status} = await fixture.run({initialDomains});
      expect({domains, status}).toEqual(
        runWaveFunctionCollapsePropagationReference({...options, initialDomains})
      );
      expect(domains).toEqual([expected]);
      expect(status).toMatchObject({complete: 1 - contradiction, contradiction, iterationCount: 1});
    }
  } finally {
    fixture.destroy();
  }

  const line = {
    width: 3,
    height: 1,
    tileCount: 3,
    east: [1, 2, 4],
    south: [0, 0, 0],
    initialDomains: [3, 7, 7]
  };
  for (const [maximumIterations, expected, complete] of [
    [0, [3, 7, 7], 0],
    [1, [3, 3, 7], 0],
    [4, [3, 3, 3], 1]
  ] as const) {
    const lineOptions = {...line, maximumIterations};
    const propagation = createFixture(device, lineOptions, 'propagate');
    try {
      const {values: domains, status} = await propagation.run();
      expect({domains, status}).toEqual(runWaveFunctionCollapsePropagationReference(lineOptions));
      expect(domains).toEqual(expected);
      expect(status).toMatchObject({
        complete,
        iterationLimitReached: 1 - complete,
        iterationCount: Math.min(maximumIterations, 3)
      });
      if (complete)
        expect(resolveArcConsistency(lineOptions)).toEqual([
          [0, 1],
          [0, 1],
          [0, 1]
        ]);
    } finally {
      propagation.destroy();
    }
  }
});

it('keeps later dispatch records disarmed after convergence and resets them on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 1,
    height: 1,
    tileCount: 2,
    east: [3, 3],
    south: [3, 3],
    initialDomains: [1],
    maximumIterations: 5
  };
  const fixture = createFixture(device, options, 'collapse', true);
  const armPattern = (table: number[]) => table.filter((_, word) => word % 3 === 0);
  try {
    const ambiguous = await fixture.run({initialDomains: [3]});
    expect(ambiguous.status).toMatchObject({complete: 1, iterationCount: 2});
    expect(armPattern(ambiguous.dispatch[1])).toEqual([1, 1, 1, 0, 0, 0, 0, 0, 0]);
    const singleton = await fixture.run();
    expect(singleton.status).toMatchObject({complete: 1, iterationCount: 1});
    expect(singleton.dispatch.every(table => table.length === 3 * ROUND_DISPATCH_WORDS)).toBe(true);
    expect(armPattern(singleton.dispatch[0])).toEqual([1, 1, 1, 0, 0, 0, 0, 0, 0]);
    expect(armPattern(singleton.dispatch[1])).toEqual(Array<number>(9).fill(0));
  } finally {
    fixture.destroy();
  }
});
