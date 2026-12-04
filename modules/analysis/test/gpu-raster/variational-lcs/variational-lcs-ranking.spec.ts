// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUVariationalHyperbolicLCS,
  VARIATIONAL_LCS_STATUS_FIELDS,
  type GPUVariationalHyperbolicLCSStatus
} from '../../../src/raster-analysis/variational-lcs/gpu-variational-hyperbolic-lcs';
import {
  GPUVariationalHyperbolicLCSOperation,
  type GPUVariationalHyperbolicLCSOperationProps
} from '../../../src/raster-analysis/variational-lcs/gpu-variational-hyperbolic-lcs-operation';
import {
  RANKING_PAIR_BODY,
  RANKING_PAIR_WGSL
} from '../../../src/raster-analysis/variational-lcs/ranking/variational-lcs-ranking-kernels';
import {
  getGPUVariationalLCSRankingParameterValues,
  RANKING_STATUS_FIELDS,
  type GPUVariationalLCSRankingStatus
} from '../../../src/raster-analysis/variational-lcs/ranking/variational-lcs-ranking-parameters';
import {getGPUVariationalHyperbolicLCSParameterValues} from '../../../src/raster-analysis/variational-lcs/variational-lcs-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeLCSRankingReference,
  getCurveDistance,
  makeLCSParallelRankingFixture,
  makeLCSSaddleRankingFixture
} from './variational-lcs-ranking-reference';
import {makeLCSTinyStepFixture, type LCSFixture} from './variational-lcs-reference';

const SENTINEL = 0x4a999999;

function makeGraph(device: Device) {
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    rows = values.length
  ) => {
    const buffer = createInputBuffer(device, values.length ? values : new Uint32Array(2));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };
  const output = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const components = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const words = components * Math.max(1, rows);
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    buffer.write(new Uint32Array(words).fill(SENTINEL));
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };
  const destroy = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  return {graph, input, output, destroy};
}

async function readStatus<Names extends string>(ports: readonly {name: Names; buffer: Buffer}[]) {
  return Object.fromEntries(
    await Promise.all(ports.map(async ({name, buffer}) => [name, (await readUint32(buffer, 1))[0]]))
  ) as Record<Names, number>;
}

function makeRun(
  device: Device,
  fixture: LCSFixture,
  options: {
    distanceTolerance?: number;
    legacyLineCapacity?: number;
    lineCapacity?: number;
    vertexCapacity?: number;
    ranking?: boolean;
  } = {}
) {
  const {graph, input, output, destroy} = makeGraph(device);
  const {
    distanceTolerance = 0,
    legacyLineCapacity = 8,
    lineCapacity = 8,
    vertexCapacity = 64
  } = options;
  const cellCount = fixture.grid.width * fixture.grid.height;
  try {
    const rankingParameters = input(
      'ranking-parameters',
      'float32',
      getGPUVariationalLCSRankingParameterValues({distanceTolerance})
    );
    const eigenvalues = output('eigenvalues', 'float32x2', cellCount);
    const eigenvectors = output('eigenvectors', 'float32x4', cellCount);
    const conditionMask = output('condition-mask', 'uint32', cellCount);
    const conditionValidity = output('condition-validity', 'uint32', cellCount);
    const legacyPositions = output('legacy-positions', 'float32x2', 64);
    const legacyOffsets = output('legacy-offsets', 'uint32', legacyLineCapacity + 1);
    const legacyRows = output('legacy-rows', 'uint32', legacyLineCapacity);
    const legacyStatus = VARIATIONAL_LCS_STATUS_FIELDS.map(name => ({
      name,
      ...output(`legacy-${name}`, 'uint32', 1)
    }));
    const rankedPositions = output('ranked-positions', 'float32x2', vertexCapacity);
    const rankedOffsets = output('ranked-offsets', 'uint32', lineCapacity + 1);
    const rankedRows = output('ranked-rows', 'uint32', lineCapacity);
    const rankedScores = output('ranked-scores', 'float32', lineCapacity);
    const rankedStatus = RANKING_STATUS_FIELDS.map(name => ({
      name,
      ...output(`ranked-${name}`, 'uint32', 1)
    }));
    const parameters = input(
      'trace-parameters',
      'float32',
      getGPUVariationalHyperbolicLCSParameterValues(fixture.settings, fixture.grid)
    );
    const seeds = input('seeds', 'float32x2', fixture.seeds, fixture.seeds.length / 2);
    graph.add(
      new GPUVariationalHyperbolicLCS({
        grid: fixture.grid,
        positions: input('endpoint-map', 'float32x2', fixture.endpoints, cellCount).view,
        validity: input('map-validity', 'uint32', fixture.validity).view,
        seeds: seeds.view,
        maximumIterations: fixture.maximumIterations,
        parameters: parameters.view,
        output: {
          eigenvalues: eigenvalues.view,
          eigenvectors: eigenvectors.view,
          conditionMask: conditionMask.view,
          validity: conditionValidity.view,
          lines: {
            positions: legacyPositions.view,
            offsets: legacyOffsets.view,
            sourceFeatureRows: legacyRows.view
          },
          status: Object.fromEntries(
            legacyStatus.map(({name, view}) => [name, view])
          ) as GPUVariationalHyperbolicLCSStatus
        },
        ...(options.ranking === false
          ? {}
          : {
              ranking: {
                parameters: rankingParameters.view,
                output: {
                  positions: rankedPositions.view,
                  offsets: rankedOffsets.view,
                  sourceFeatureRows: rankedRows.view,
                  scores: rankedScores.view,
                  status: Object.fromEntries(
                    rankedStatus.map(({name, view}) => [name, view])
                  ) as GPUVariationalLCSRankingStatus
                }
              }
            })
      })
    );
    const compiled = graph.compile();
    return {
      submit: () => submitGraph(device, compiled),
      updateTolerance: (tolerance: number) =>
        rankingParameters.buffer.write(Float32Array.of(tolerance)),
      resetPositions: () =>
        rankedPositions.buffer.write(
          new Uint32Array(2 * Math.max(1, vertexCapacity)).fill(SENTINEL)
        ),
      async readRanked() {
        return {
          status: await readStatus(rankedStatus),
          scores: await readFloat32(rankedScores.buffer),
          rows: await readUint32(rankedRows.buffer),
          offsets: await readUint32(rankedOffsets.buffer),
          positions: await readFloat32(rankedPositions.buffer),
          positionWords: await readUint32(rankedPositions.buffer)
        };
      },
      async readLegacy() {
        return {
          status: await readStatus(legacyStatus),
          eigenvalues: await readUint32(eigenvalues.buffer),
          eigenvectors: await readUint32(eigenvectors.buffer),
          conditionMask: await readUint32(conditionMask.buffer),
          validity: await readUint32(conditionValidity.buffer),
          positions: await readUint32(legacyPositions.buffer),
          rows: await readUint32(legacyRows.buffer),
          offsets: await readUint32(legacyOffsets.buffer)
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroy();
        }
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

type Readback = Awaited<ReturnType<ReturnType<typeof makeRun>['readRanked']>>;

async function withLegacyAndRankingRuns(
  device: Device,
  fixture: LCSFixture,
  compare: (
    baseline: ReturnType<typeof makeRun>,
    ranked: ReturnType<typeof makeRun>
  ) => Promise<void>
): Promise<void> {
  const baseline = makeRun(device, fixture, {ranking: false});
  try {
    const ranked = makeRun(device, fixture);
    try {
      await compare(baseline, ranked);
    } finally {
      ranked.destroy();
    }
  } finally {
    baseline.destroy();
  }
}

function expectRanking(
  result: Readback,
  fixture: LCSFixture,
  tolerance: number,
  retainedCount: number
) {
  const reference = computeLCSRankingReference(fixture, tolerance);
  const {representatives, unresolvedCount, iterationLimitReached} = reference;
  const retained = representatives.slice(0, retainedCount);
  const offsets = [0];
  for (const curve of retained) offsets.push(offsets[offsets.length - 1] + curve.points.length);
  const overflow = Number(retained.length < representatives.length);
  expect(result.status).toEqual({
    count: retained.length,
    requiredCount: representatives.length,
    vertexCount: offsets[offsets.length - 1],
    requiredVertexCount: representatives.reduce((count, curve) => count + curve.points.length, 0),
    overflow,
    complete: Number(!overflow && !unresolvedCount && !iterationLimitReached),
    validity: 1,
    approximation: 1,
    unresolvedCount,
    iterationLimitReached
  });
  expect(result.rows.slice(0, retained.length)).toEqual(retained.map(curve => curve.seedRow));
  expect(result.offsets.slice(0, offsets.length)).toEqual(offsets);
  for (const [rank, curve] of retained.entries()) {
    expect(Number.isFinite(result.scores[rank])).toBe(true);
    expect(Math.abs(result.scores[rank] - curve.score)).toBeLessThan(2e-5);
    const vertices = curve.points.map((_, vertex) => {
      const coordinate = 2 * (offsets[rank] + vertex);
      return [result.positions[coordinate], result.positions[coordinate + 1]] as const;
    });
    expect(vertices.flat().every(Number.isFinite)).toBe(true);
    expect(getCurveDistance(vertices, curve.points)).toBeLessThan(2e-5);
  }
}

describe('GPU variational LCS ranking', () => {
  it('selects both parallel ridges even when the legacy line prefix lost the stronger ridge', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSParallelRankingFixture();
    const run = makeRun(device, fixture, {distanceTolerance: 0.125, legacyLineCapacity: 1});
    try {
      run.submit();
      expect((await run.readLegacy()).status.overflow).toBe(1);
      const result = await run.readRanked();
      expectRanking(result, fixture, 0.125, 2);
      expect(result.rows.slice(0, 2)).toEqual([3, 0]);
      expect(result.status.complete).toBe(1);
      expect(result.positionWords.slice(36).every(word => word === SENTINEL)).toBe(true);
      expect(result.rows[2]).toBe(SENTINEL);
      expect(result.offsets[3]).toBe(SENTINEL);
    } finally {
      run.destroy();
    }
  });

  it('ranks the saddle by full-curve stretch and preserves every legacy word', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSSaddleRankingFixture();
    await withLegacyAndRankingRuns(device, fixture, async (baseline, run) => {
      baseline.submit();
      run.submit();
      const legacy = await run.readLegacy();
      expect(legacy).toEqual(await baseline.readLegacy());
      const result = await run.readRanked();
      expectRanking(result, fixture, 0, 2);
      expect(result.rows.slice(0, 2)).toEqual([2, 0]);
      for (let rank = 0; rank < result.status.count; rank++) {
        const legacyRank = legacy.rows.indexOf(result.rows[rank]);
        expect(legacyRank).toBeGreaterThanOrEqual(0);
        expect(
          result.positionWords.slice(2 * result.offsets[rank], 2 * result.offsets[rank + 1])
        ).toEqual(
          legacy.positions.slice(2 * legacy.offsets[legacyRank], 2 * legacy.offsets[legacyRank + 1])
        );
      }
      run.updateTolerance(0.25);
      run.submit();
      expectRanking(await run.readRanked(), fixture, 0.25, 1);
      run.updateTolerance(NaN);
      run.resetPositions();
      run.submit();
      const invalid = await run.readRanked();
      expect(Object.values(invalid.status)).toEqual(
        new Array(RANKING_STATUS_FIELDS.length).fill(0)
      );
      expect(invalid.offsets[0]).toBe(0);
      expect(invalid.positionWords.every(word => word === SENTINEL)).toBe(true);
      run.updateTolerance(0);
      run.submit();
      expectRanking(await run.readRanked(), fixture, 0, 2);
    });
  });

  it('releases the baseline and a partial ranked run when its setup fails', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const allocate = device.createBuffer.bind(device);
    const released = new Set<Buffer>();
    const uploaded: Buffer[] = [];
    let failNextAllocation = false;
    let runCount = 0;
    const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(options => {
      if (failNextAllocation) throw new Error('injected LCS ranking allocation failure');
      const buffer = allocate(options);
      if (typeof options === 'object' && options !== null && 'data' in options) {
        uploaded.push(buffer);
        const destroy = buffer.destroy.bind(buffer);
        vi.spyOn(buffer, 'destroy').mockImplementation(() => {
          released.add(buffer);
          destroy();
        });
        // Each run starts with its one-word tolerance upload. Refuse the following allocation
        // in the second run, after that upload belongs to its cleanup scope.
        if (options.data instanceof Float32Array && options.data.length === 1) {
          runCount++;
          failNextAllocation = runCount === 2;
        }
      }
      return buffer;
    });
    try {
      const compare = vi.fn(async () => {});
      await expect(
        withLegacyAndRankingRuns(device, makeLCSSaddleRankingFixture(), compare)
      ).rejects.toThrow('injected LCS ranking allocation failure');
      expect(runCount).toBe(2);
      expect(compare).not.toHaveBeenCalled();
      expect(uploaded.length).toBeGreaterThan(1);
      expect(uploaded.every(buffer => released.has(buffer))).toBe(true);
    } finally {
      allocation.mockRestore();
      for (const buffer of uploaded) {
        vi.mocked(buffer.destroy).mockRestore();
        if (!released.has(buffer)) buffer.destroy();
      }
    }
  });

  it('publishes full requirements and a whole-curve prefix on vertex capacity loss', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSParallelRankingFixture();
    const run = makeRun(device, fixture, {
      distanceTolerance: 0.125,
      lineCapacity: 2,
      vertexCapacity: 10
    });
    try {
      run.submit();
      const result = await run.readRanked();
      expectRanking(result, fixture, 0.125, 1);
      expect(result.positionWords.slice(18)).toEqual([SENTINEL, SENTINEL]);
    } finally {
      run.destroy();
    }
  });

  it.each([
    0, 18
  ])('lowers named graph ports with ranked vertex capacity %s', async vertexCapacity => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSParallelRankingFixture();
    const status = Object.fromEntries(
      VARIATIONAL_LCS_STATUS_FIELDS.map(name => [name, `legacy-${name}`])
    ) as GPUVariationalHyperbolicLCSOperationProps['output']['status'];
    type Ranking = NonNullable<GPUVariationalHyperbolicLCSOperationProps['ranking']>;
    const rankedStatus = Object.fromEntries(
      RANKING_STATUS_FIELDS.map(name => [name, `ranked-${name}`])
    ) as Ranking['output']['status'];
    const operation = new GPUVariationalHyperbolicLCSOperation({
      grid: fixture.grid,
      maximumIterations: fixture.maximumIterations,
      lineCapacity: 0,
      vertexCapacity: 0,
      positions: 'flow',
      seeds: 'seeds',
      parameters: 'frame',
      output: {
        eigenvalues: 'eigenvalues',
        eigenvectors: 'eigenvectors',
        conditionMask: 'mask',
        validity: 'condition-validity',
        status,
        lines: {positions: 'positions', offsets: 'offsets', sourceFeatureRows: 'source-rows'}
      },
      ranking: {
        parameters: 'ranking-tolerance',
        lineCapacity: 2,
        vertexCapacity,
        output: {
          positions: 'ranked-positions',
          offsets: 'ranked-offsets',
          sourceFeatureRows: 'ranked-source-rows',
          scores: 'ranked-scores',
          status: rankedStatus
        }
      }
    });
    const result = await runOperationGraph(device, {
      inputs: {
        flow: {format: 'float32x2', values: fixture.endpoints},
        seeds: {format: 'float32x2', values: fixture.seeds},
        frame: {
          format: 'float32',
          values: getGPUVariationalHyperbolicLCSParameterValues(fixture.settings, fixture.grid)
        },
        'ranking-tolerance': {
          format: 'float32',
          values: getGPUVariationalLCSRankingParameterValues({distanceTolerance: 0.125})
        }
      },
      operations: [operation],
      outputs: [
        'ranked-offsets',
        ...Object.values(rankedStatus),
        ...(vertexCapacity > 0 ? ['ranked-positions', 'ranked-source-rows', 'ranked-scores'] : [])
      ]
    });
    expect(result[rankedStatus.requiredCount][0]).toBe(2);
    expect(result[rankedStatus.requiredVertexCount][0]).toBe(18);
    if (vertexCapacity === 0) {
      expect(result['ranked-offsets'][0]).toBe(0);
      expect(result[rankedStatus.count][0]).toBe(0);
      expect(result[rankedStatus.vertexCount][0]).toBe(0);
      expect(result[rankedStatus.overflow][0]).toBe(1);
      expect(result[rankedStatus.complete][0]).toBe(0);
    } else {
      expect([...result['ranked-offsets']]).toEqual([0, 9, 18]);
      expect([...result['ranked-source-rows']]).toEqual([3, 0]);
      expect([...result['ranked-scores']]).toEqual([16, 9]);
      expect([...result['ranked-positions']]).toEqual(
        [10, 4].flatMap(column =>
          Array.from({length: 9}, (_, vertex) => [column, 2 + vertex / 2]).flat()
        )
      );
      expect(result[rankedStatus.count][0]).toBe(2);
      expect(result[rankedStatus.vertexCount][0]).toBe(18);
      expect(result[rankedStatus.overflow][0]).toBe(0);
      expect(result[rankedStatus.complete][0]).toBe(1);
    }
  });

  it('suppresses an equal-score chain only against earlier GPU representatives', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const parallel = makeLCSParallelRankingFixture();
    // Three seeds on the same ridge have identical lambda2. Their half-cell integration phases
    // give vertical ranges [0, 3.5], [0.125, 3.625] and [0.25, 3.75].
    const fixture: LCSFixture = {
      ...parallel,
      grid: {...parallel.grid, affine: [1, 0, 0, 0, 1, -2.0625]},
      seeds: Float32Array.of(4, 2, 4, 2.125, 4, 2.25)
    };
    const run = makeRun(device, fixture, {distanceTolerance: 0.125});
    try {
      run.submit();
      const result = await run.readRanked();
      expectRanking(result, fixture, 0.125, 2);
      expect(result.rows.slice(0, 2)).toEqual([0, 2]);
      expect(result.scores.slice(0, 2)).toEqual([9, 9]);
    } finally {
      run.destroy();
    }
  });

  it('retains completed traces and reports budget, numerical and empty outcomes', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const limited = {...makeLCSParallelRankingFixture(), maximumIterations: 4};
    const stalled = makeLCSTinyStepFixture(2 ** 20);
    const empty = {...limited, seeds: new Float32Array(0)};
    for (const [fixture, retainedCount] of [
      [limited, 2],
      [stalled, 0],
      [empty, 0]
    ] as const) {
      const run = makeRun(device, fixture, {distanceTolerance: 0.125});
      try {
        run.submit();
        expectRanking(await run.readRanked(), fixture, 0.125, retainedCount);
      } finally {
        run.destroy();
      }
    }
  });

  it('certifies exact duplicates and checks both sets of arc-length breakpoints on the GPU', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {graph, input, output, destroy} = makeGraph(device);
    const curves = [
      [
        [0, 0],
        [0.5, 0],
        [2, 0]
      ],
      [
        [2, 0],
        [0, 0]
      ],
      [
        [0, 0],
        [1, 0.5],
        [2, 0]
      ],
      [
        [0, 0],
        [2, 0]
      ],
      [
        [-1, -1],
        [0, 2 ** -26],
        [1, 1]
      ],
      [
        [-1, -1],
        [1, 1]
      ],
      [
        [0, 0],
        [7, 0]
      ],
      Array.from({length: 8}, (_, column) => [column, 7] as const),
      [
        [0, 0],
        [1, 0],
        [0, 0]
      ],
      [
        [0, 0],
        [3, 4],
        [12, 16]
      ],
      [
        [12, 16],
        [0, 0]
      ],
      [
        [0, 0.125],
        [0.5, 0.125],
        [2, 0.125]
      ]
    ] as const;
    const maximumIterations = 4;
    const pointStride = 2 * maximumIterations + 1;
    const wordStride = 2 + 2 * pointStride;
    const trace = new Float32Array(curves.length * wordStride);
    for (const [seed, curve] of curves.entries()) {
      const base = seed * wordStride;
      const backwardSteps = Math.min(maximumIterations, curve.length - 1);
      trace[base] = backwardSteps;
      trace.set(curve.flat(), base + 2 + 2 * (maximumIterations - backwardSteps));
    }
    try {
      const tolerance = input('tolerance', 'float32', Float32Array.of(0));
      const equivalents = output('equivalents', 'uint32', curves.length ** 2);
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'test-lcs-pairs',
          operation: 'test-lcs-pairs',
          invocationCount: curves.length ** 2,
          bindings: [
            {name: 'rankingParameters', view: tolerance.view, type: 'f32', access: 'read'},
            {
              name: 'traceRows',
              view: input('trace', 'float32', trace).view,
              type: 'f32',
              access: 'read'
            },
            {
              name: 'pointCounts',
              view: input(
                'counts',
                'uint32',
                Uint32Array.from(curves, curve => curve.length)
              ).view,
              type: 'u32',
              access: 'read'
            },
            {
              name: 'scoreKeys',
              view: input('keys', 'uint32', new Uint32Array(curves.length).fill(1)).view,
              type: 'u32',
              access: 'read'
            },
            {name: 'equivalents', view: equivalents.view, type: 'u32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `
const SEED_COUNT = ${curves.length}u;
const MAXIMUM_ITERATIONS = ${maximumIterations}u;
const TRACE_POINT_STRIDE = ${pointStride}u;
const TRACE_WORD_STRIDE = ${wordStride}u;
${RANKING_PAIR_WGSL}`,
          body: RANKING_PAIR_BODY
        })
      );
      const compiled = graph.compile();
      try {
        const checks = [
          {
            value: 0,
            pairs: [
              [1, 0, 1],
              [3, 0, 1],
              [3, 2, 0],
              [5, 4, 0],
              [8, 3, 0],
              [10, 9, 1]
            ]
          },
          {
            value: 0.125,
            pairs: [
              [2, 0, 0],
              [3, 2, 0],
              [5, 4, 1],
              [11, 3, 1]
            ]
          },
          {value: 7 - 2 ** -21, pairs: [[7, 6, 0]]},
          {value: 7, pairs: [[7, 6, 1]]}
        ];
        for (const {value, pairs} of checks) {
          tolerance.buffer.write(Float32Array.of(value));
          submitGraph(device, compiled);
          const result = await readUint32(equivalents.buffer);
          for (const [first, second, expected] of pairs) {
            expect(Number(getCurveDistance(curves[first], curves[second]) <= value)).toBe(expected);
            expect(result[first * curves.length + second]).toBe(expected);
          }
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      destroy();
    }
  });
});
