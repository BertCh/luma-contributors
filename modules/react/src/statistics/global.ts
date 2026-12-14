// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUGlobalSpatialStatistics,
  GPU_GLOBAL_SPATIAL_STATISTIC_FIELD as FIELD,
  GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT as LAYOUT,
  GPU_GLOBAL_SPATIAL_STATISTICS_SUMMARY as SUMMARY
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {definePipeline} from '../core/pipeline';
import {destroyResources, type OwnedResource, rollbackResources} from '../core/resources';
import {createColumnAcquirer} from './columns';
import {allocate, bind, submitMoranCommands} from './commands';
import type {ContiguitySetup} from './local-moran';
import type {Criterion, MoranInput, PolygonDataset} from './types';
import {acquireContiguityWeights} from './weights';

/** Two-sided analytic tests using the normality and randomization variances. */
export type GlobalSpatialMeasure = Readonly<{
  statistic: number;
  expected: number;
  varianceNormality: number;
  zNormality: number;
  pNormality: number;
  varianceRandomization: number;
  zRandomization: number;
  pRandomization: number;
}>;

export type GlobalSpatialSummary = Readonly<{
  engine?: 'WebGPU';
  /** Number of included features after dropping nonfinite values and islands. */
  count: number;
  islandCount: number;
  mean: number;
  /** Population variance of the included values. */
  variance: number;
  moran: GlobalSpatialMeasure;
  geary: GlobalSpatialMeasure;
}>;

export type GlobalSpatialResult = {
  engine?: 'WebGPU';
  /** Borrowed GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT storage until the next run or destroy. */
  summary: Buffer;
  /** Map just the summary, Moran and Geary blocks. Retry a failed read on the next call. */
  readSummary(): Promise<GlobalSpatialSummary>;
};

export type GlobalSpatialStatisticsSession = {
  run(column: MoranInput): Promise<GlobalSpatialResult>;
  destroy(): void;
};

async function readSummary(buffer: Buffer): Promise<GlobalSpatialSummary> {
  const length = LAYOUT.geary + FIELD.pRandomization + 1;
  const bytes = await buffer.readAsync(0, length * Float32Array.BYTES_PER_ELEMENT);
  const values = new Float32Array(bytes.buffer, bytes.byteOffset, length);
  function measure(offset: number): GlobalSpatialMeasure {
    return {
      statistic: values[offset + FIELD.statistic],
      expected: values[offset + FIELD.expected],
      varianceNormality: values[offset + FIELD.varianceNormality],
      zNormality: values[offset + FIELD.zNormality],
      pNormality: values[offset + FIELD.pNormality],
      varianceRandomization: values[offset + FIELD.varianceRandomization],
      zRandomization: values[offset + FIELD.zRandomization],
      pRandomization: values[offset + FIELD.pRandomization]
    };
  }
  return {
    engine: 'WebGPU',
    count: values[LAYOUT.summary + SUMMARY.count],
    islandCount: values[LAYOUT.summary + SUMMARY.islandCount],
    mean: values[LAYOUT.summary + SUMMARY.mean],
    variance: values[LAYOUT.summary + SUMMARY.variance],
    moran: measure(LAYOUT.moran),
    geary: measure(LAYOUT.geary)
  };
}

/** Compute both measures in a single tiled graph on the shared row-standardized weights. */
export async function createGlobalSpatialStatisticsSession(
  device: Device,
  data: PolygonDataset,
  criterion: Criterion = 'queen'
): Promise<GlobalSpatialStatisticsSession> {
  const {count} = data;
  const topology = await acquireContiguityWeights(device, data, criterion);
  const owned: Buffer[] = [];
  let graphResource: OwnedResource | undefined;
  let destroyed = false;
  let revision = 0;
  const acquire = createColumnAcquirer(device, count);
  let resident: {values: Float32Array; lease: ReturnType<typeof acquire>} | undefined;
  function destroy() {
    if (destroyed) return;
    destroyed = true;
    const previous = resident;
    resident = undefined;
    destroyResources('Global statistics', [
      topology,
      ...owned,
      {destroy: () => previous?.lease.release()},
      ...(graphResource ? [graphResource] : [])
    ]);
  }
  try {
    const {offsets, neighbors, weights, information} = topology.run();
    const graph = new GPUCommandGraph(device, {id: 'global-spatial-statistics'});
    graphResource = graph;
    const input = graph.importBuffer({
      id: 'global-values',
      byteLength: count * Float32Array.BYTES_PER_ELEMENT,
      usage: Buffer.STORAGE
    });
    const summary = allocate(device, owned, 'global-summary', LAYOUT.length);
    graph.add(
      new GPUGlobalSpatialStatistics({
        values: graph.createDataView(input, {format: 'float32', length: count}),
        weights: {
          offsets: bind(graph, offsets, 'uint32'),
          neighbors: bind(graph, neighbors, 'uint32'),
          weights: bind(graph, weights, 'float32'),
          information
        },
        statistics: ['moran', 'geary'],
        islands: 'exclude',
        analyticAlternative: 'two-sided',
        output: {summary: bind(graph, summary, 'float32')}
      })
    );
    const executable = await graph.compileAsync();
    graphResource = executable;
    return {
      destroy,
      async run(column) {
        if (destroyed || device.isLost) throw new Error('Global statistics session is unavailable');
        // Keep one host upload live for sibling analyses and explicit in-place refreshes.
        const lease = resident && column === resident.values ? resident.lease : acquire(column);
        let result: GlobalSpatialResult;
        try {
          if (
            [summary, offsets, neighbors, weights].some(
              buffer => buffer.handle === lease.buffer.handle
            )
          ) {
            throw new Error('Global statistics input cannot alias session storage');
          }
          if (lease === resident?.lease) lease.refresh();
          const current = ++revision;
          submitMoranCommands(device, encoder =>
            executable.encode(encoder, {
              parameters: undefined,
              buffers: {[input.id]: lease.buffer}
            })
          );
          if (lease !== resident?.lease) {
            const previous = resident;
            resident = column instanceof Float32Array ? {values: column, lease} : undefined;
            previous?.lease.release();
          }
          let pending: Promise<GlobalSpatialSummary> | undefined;
          function checkCurrent() {
            if (destroyed || device.isLost || current !== revision) {
              throw new Error('Global statistics result is no longer current');
            }
          }
          result = {
            engine: 'WebGPU',
            summary,
            async readSummary() {
              checkCurrent();
              pending ??= readSummary(summary);
              const attempt = pending;
              const result = await attempt.catch(error => {
                if (pending === attempt) pending = undefined;
                throw error;
              });
              checkCurrent();
              return result;
            }
          };
        } catch (cause) {
          if (lease !== resident?.lease) {
            rollbackResources('Global statistics', [{destroy: lease.release}], cause, 'run');
          }
          throw cause;
        }
        if (lease !== resident?.lease) lease.release();
        return result;
      }
    };
  } catch (cause) {
    rollbackResources('Global statistics', [{destroy}], cause);
  }
}

export const globalSpatialStatisticsPipeline = definePipeline<
  ContiguitySetup,
  MoranInput,
  GlobalSpatialResult
>({
  setupKey: ({data, criterion}) => [data, criterion],
  create: (device, {data, criterion}) =>
    createGlobalSpatialStatisticsSession(device, data, criterion)
});
