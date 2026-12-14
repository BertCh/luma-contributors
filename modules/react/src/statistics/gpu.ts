// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {
  getGPUPermutationParameterValues,
  getGPUSpatialAutocorrelationParameterValues,
  GPUHotSpotAnalysis,
  GPULocalMoran,
  GPULocalPermutationTest,
  GPUMultipleTestingAdjustment,
  GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS,
  GPU_SPATIAL_AUTOCORRELATION_STATISTICS_LENGTH,
  MAXIMUM_PERMUTATION_COUNT
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  createLeases,
  destroyResources,
  type OwnedResource,
  rollbackResources
} from '../core/resources';
import {createColumnAcquirer} from './columns';
import {allocate, bind, submitMoranCommands, readScalars} from './commands';
import type {Criterion, MoranInput, MoranResult, MoranSession, PolygonDataset} from './types';
import {acquireContiguityWeights} from './weights';

export type HotSpotRow = {
  zScore: number;
  pValue: number;
  adjustedPValue: number;
  neighborCount: number;
};

/** Borrowed Gi* outputs. The index and count buffers are uint32, the measures are float32. */
export type HotSpotResult = {
  engine?: 'WebGPU';
  count: number;
  /** Number of rows with a defined p-value. */
  testedRowCount: number;
  values: Buffer;
  zScores: Buffer;
  pValues: Buffer;
  adjustedPValues: Buffer;
  neighborCounts: Buffer;
  offsets: Buffer;
  neighbors: Buffer;
  /** Pin the buffers until the renderer releases them. Another run may overwrite the outputs. */
  retain(): () => void;
  readRow(index: number): Promise<HotSpotRow>;
  readNeighbors(index: number): Promise<Uint32Array>;
};

export type HotSpotSession = {
  run(values: MoranInput): Promise<HotSpotResult>;
  destroy(): void;
};

/**
 * Prepare one WebGPU analysis on a borrowed device. Changing the value column reuses the
 * topology, compiled graph and every output allocation. Results are borrowed until the next
 * run or destroy. Use separate sessions for simultaneously visible columns.
 * Zero permutations uses analytic inference (four active neighbors minimum). Positive counts
 * use two-sided conditional randomization with seed 1, including rows with fewer neighbors.
 */
export function createMoranSession(
  device: Device,
  data: PolygonDataset,
  criterion: Criterion,
  permutations = 0
): Promise<MoranSession> {
  return createSession('localMoran', device, data, criterion, permutations);
}

/**
 * Getis-Ord Gi* with a focal weight of one and row-standardized neighbors. The focal value
 * and the mean of the active neighbors contribute equally. Permutations require nonnegative
 * inputs, use the same weights as the analytic score and fix the random seed at one.
 */
export function createHotSpotSession(
  device: Device,
  data: PolygonDataset,
  criterion: Criterion,
  permutations = 0
): Promise<HotSpotSession> {
  return createSession('localGStar', device, data, criterion, permutations);
}

type SessionArguments = [
  device: Device,
  data: PolygonDataset,
  criterion: Criterion,
  permutations: number
];

function createSession(
  statistic: 'localGStar',
  ...parameters: SessionArguments
): Promise<HotSpotSession>;
function createSession(
  statistic: 'localMoran',
  ...parameters: SessionArguments
): Promise<MoranSession>;
async function createSession(
  statistic: 'localMoran' | 'localGStar',
  device: Device,
  data: PolygonDataset,
  criterion: Criterion,
  permutations: number
): Promise<{run(input: MoranInput): Promise<MoranResult | HotSpotResult>; destroy(): void}> {
  const label = statistic === 'localMoran' ? 'Local Moran' : 'Getis-Ord Gi*';
  if (device.type !== 'webgpu') throw new Error(`${label} requires a WebGPU device`);
  const draws =
    permutations === 0
      ? undefined
      : getGPUPermutationParameterValues(
          {seed: 1, permutationCount: permutations},
          {maximumPermutations: MAXIMUM_PERMUTATION_COUNT}
        );
  const {count} = data;
  const topology = await acquireContiguityWeights(device, data, criterion);
  const acquire = createColumnAcquirer(device, count);
  const owned: Buffer[] = [];
  let destroyed = false;
  let revision = 0;
  let graphResource: OwnedResource | undefined;
  // The Deck layer manager may still draw the old layer after React unsubscribes.
  // Keep its bindings alive until Deck replaces or finalizes that layer.
  const outputLeases = createLeases(label, () => destroyResources(label, [topology, ...owned]));
  function bindColumn(input: MoranInput) {
    const lease = acquire(input);
    function retain() {
      const releaseOutputs = outputLeases.retain();
      let releaseColumn: () => void;
      try {
        releaseColumn = lease.retain();
      } catch (cause) {
        rollbackResources(label, [{destroy: releaseOutputs}], cause, 'retain');
      }
      let held = true;
      return () => {
        if (!held) return;
        held = false;
        destroyResources(label, [{destroy: releaseOutputs}, {destroy: releaseColumn}]);
      };
    }
    return {input, lease, retain};
  }

  // Keep at most one host upload across runs, including when a producer temporarily supplies
  // a GPU column. Creating a session exclusively for GPU columns never allocates a host slot.
  let host: ReturnType<typeof bindColumn> | undefined;
  let borrowed: ReturnType<typeof bindColumn> | undefined;
  function selectColumn(input: MoranInput) {
    if (input instanceof Float32Array) {
      const previousHost = host;
      if (host?.input === input) {
        host.lease.refresh();
      } else {
        host = bindColumn(input);
      }
      const retiredHost = previousHost === host ? undefined : previousHost;
      const previousBorrowed = borrowed;
      borrowed = undefined;
      if (previousBorrowed || retiredHost) {
        destroyResources(label, [
          {destroy: () => previousBorrowed?.lease.release()},
          {destroy: () => retiredHost?.lease.release()}
        ]);
      }
      return host;
    }
    if (borrowed?.input === input) {
      borrowed.lease.refresh();
    } else {
      const previous = borrowed;
      borrowed = bindColumn(input);
      previous?.lease.release();
    }
    return borrowed;
  }
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    const previousHost = host;
    const previousBorrowed = borrowed;
    host = undefined;
    borrowed = undefined;
    destroyResources(label, [
      {destroy: outputLeases.release},
      {destroy: () => previousBorrowed?.lease.release()},
      {destroy: () => previousHost?.lease.release()},
      ...(graphResource ? [graphResource] : [])
    ]);
  }

  try {
    const {offsets, neighbors, weights, information} = topology.run();
    const graph = new GPUCommandGraph(device, {id: `${statistic}-statistics`});
    graphResource = graph;
    const column = (name: string, length = count) => allocate(device, owned, name, length);
    const input = graph.importBuffer({
      id: `${statistic}-values`,
      byteLength: count * Float32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE
    });
    const pValues = column('p-values');
    const adjustedPValues = column('adjusted-p-values');
    const neighborCounts = column('neighbor-counts');
    const testedRows = column('tested-row-count', 1);
    const permutationStatus = draws
      ? {
          overflow: column('permutation-overflow', 1),
          complete: column('permutation-complete', 1),
          analysisCount: column('permutation-analysis-count', 1),
          invalidCount: statistic === 'localGStar' ? column('invalid-count', 1) : undefined
        }
      : undefined;
    const parameters = allocate(
      device,
      owned,
      'parameters',
      getGPUSpatialAutocorrelationParameterValues()
    );
    const probabilities = bind(graph, pValues, 'float32');
    const valueView = graph.createDataView(input, {format: 'float32', length: count});
    const rowWeights = {
      offsets: bind(graph, offsets, 'uint32'),
      neighbors: bind(graph, neighbors, 'uint32'),
      weights: bind(graph, weights, 'float32'),
      information
    };
    const settings = {
      weights: rowWeights,
      values: valueView,
      parameters: bind(graph, parameters, 'float32'),
      islands: 'exclude' as const,
      minimumNeighbors: draws ? 1 : 4
    };
    const inference = {
      neighborCounts: bind(graph, neighborCounts, 'uint32'),
      pValues: draws ? undefined : probabilities
    };
    const metric =
      statistic === 'localGStar'
        ? {statistic, zScores: column('z-scores')}
        : {
            statistic,
            localI: column('local-i'),
            spatialLag: column('spatial-lag'),
            quadrants: column('quadrants'),
            globalStatistics: column(
              'global-statistics',
              GPU_SPATIAL_AUTOCORRELATION_STATISTICS_LENGTH
            )
          };
    if (metric.statistic === 'localGStar') {
      graph.add(
        new GPUHotSpotAnalysis({
          ...settings,
          selfWeight: 1,
          output: {...inference, zScores: bind(graph, metric.zScores, 'float32')}
        })
      );
    } else {
      graph.add(
        new GPULocalMoran({
          ...settings,
          quadrantGating: 'none',
          output: {
            ...inference,
            localI: bind(graph, metric.localI, 'float32'),
            zScores: createTransientView(graph, 'moran-z-scores', 'float32', count),
            spatialLag: bind(graph, metric.spatialLag, 'float32'),
            quadrants: bind(graph, metric.quadrants, 'uint32'),
            globalStatistics: bind(graph, metric.globalStatistics, 'float32')
          }
        })
      );
    }
    const statusBuffers = [testedRows];
    if (draws && permutationStatus) {
      const {overflow, complete, analysisCount, invalidCount} = permutationStatus;
      const permutationParameters = allocate(device, owned, 'permutation-parameters', draws);
      graph.add(
        new GPULocalPermutationTest({
          values: valueView,
          weights: rowWeights,
          parameters: bind(graph, permutationParameters, 'uint32'),
          statistic,
          alternative: 'two-sided',
          islands: 'exclude',
          maximumPermutations: permutations,
          maximumNeighbors: Math.min(count, GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS),
          output: {
            analysisCount: bind(graph, analysisCount, 'uint32'),
            exceedances: createTransientView(graph, `${statistic}-exceedances`, 'uint32', count),
            pseudoPValues: probabilities,
            status: {
              overflow: bind(graph, overflow, 'uint32'),
              complete: bind(graph, complete, 'uint32'),
              invalidCount: invalidCount ? bind(graph, invalidCount, 'uint32') : undefined
            }
          }
        })
      );
      statusBuffers.push(overflow, complete, analysisCount);
      if (invalidCount) statusBuffers.push(invalidCount);
    }
    // Changing alpha or correction is presentation-only. NaN rows stay out of the BH family.
    graph.add(
      new GPUMultipleTestingAdjustment({
        pValues: probabilities,
        method: 'benjamini-hochberg',
        output: {
          adjustedPValues: bind(graph, adjustedPValues, 'float32'),
          finiteTestCount: bind(graph, testedRows, 'uint32')
        }
      })
    );
    const executable = await graph.compileAsync();
    graphResource = executable;
    const inaccessible = [offsets, neighbors, weights, ...owned];
    return {
      destroy,
      async run(nextValues) {
        if (destroyed || device.isLost) throw new Error(`${label} session is unavailable`);
        if (
          !(nextValues instanceof Float32Array) &&
          inaccessible.some(buffer => buffer.handle === nextValues.handle)
        ) {
          throw new Error(`${label} input cannot alias a buffer owned by this session`);
        }
        const {lease, retain} = selectColumn(nextValues);
        const values = lease.buffer;
        const current = ++revision;
        submitMoranCommands(device, encoder =>
          executable.encode(encoder, {
            parameters: undefined,
            buffers: {[input.id]: values}
          })
        );
        function checkCurrent() {
          if (destroyed || device.isLost || current !== revision) {
            throw new Error(`${label} result is no longer current`);
          }
        }
        const status = await readScalars(device, statusBuffers, 0);
        checkCurrent();
        const testedRowCount = status.getUint32(0, true);
        if (permutationStatus) {
          if (status.getUint32(4, true)) {
            throw new Error(
              `${label} permutation test supports up to ${GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS} active neighbors per row`
            );
          }
          if (permutationStatus.invalidCount && status.getUint32(16, true)) {
            throw new Error(`${label} permutations require nonnegative values`);
          }
          const complete = status.getUint32(8, true);
          const populationCount = status.getUint32(12, true);
          if (!complete && populationCount > 0) {
            throw new Error(
              `${label} permutation inference is incomplete for the included population`
            );
          }
        }
        function checkRow(index: number) {
          checkCurrent();
          if (!Number.isInteger(index) || index < 0 || index >= count) {
            throw new RangeError(`${label} row must be in [0, ${count})`);
          }
        }
        const result = {
          engine: 'WebGPU' as const,
          count,
          testedRowCount,
          retain,
          values,
          offsets,
          neighbors,
          pValues,
          adjustedPValues,
          neighborCounts,
          async readNeighbors(index: number) {
            checkRow(index);
            const range = await offsets.readAsync(index * 4, 8);
            checkRow(index);
            const [start, end] = new Uint32Array(range.buffer, range.byteOffset, 2);
            if (start === end) return new Uint32Array();
            const bytes = await neighbors.readAsync(start * 4, (end - start) * 4);
            checkRow(index);
            return new Uint32Array(bytes.buffer, bytes.byteOffset, end - start);
          }
        };
        if (metric.statistic === 'localGStar') {
          const {zScores} = metric;
          return {
            ...result,
            zScores,
            async readRow(index: number) {
              checkRow(index);
              const row = await readScalars(
                device,
                [zScores, pValues, adjustedPValues, neighborCounts],
                index
              );
              checkRow(index);
              return {
                zScore: row.getFloat32(0, true),
                pValue: row.getFloat32(4, true),
                adjustedPValue: row.getFloat32(8, true),
                neighborCount: row.getUint32(12, true)
              };
            }
          };
        }
        const {localI, spatialLag, quadrants, globalStatistics} = metric;
        return {
          ...result,
          localI,
          spatialLag,
          quadrants,
          globalStatistics,
          async readRow(index: number) {
            checkRow(index);
            const row = await readScalars(
              device,
              [localI, spatialLag, quadrants, pValues, adjustedPValues, neighborCounts],
              index
            );
            checkRow(index);
            return {
              localI: row.getFloat32(0, true),
              spatialLag: row.getFloat32(4, true),
              quadrant: row.getUint32(8, true),
              pValue: row.getFloat32(12, true),
              adjustedPValue: row.getFloat32(16, true),
              neighborCount: row.getUint32(20, true)
            };
          }
        };
      }
    };
  } catch (cause) {
    rollbackResources(label, [{destroy}], cause);
  }
}
