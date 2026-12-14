// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
import type {GPUDataFrameQueryParameters} from '@luma.gl/graph/gpu-dataframe';
import {addSelectionQuery} from './selection';
import {createTransientView} from '@luma.gl/graph/api';
import {
  GPUColumnProfile,
  GPUGroupStatistics,
  GPUTimeWindowFilter,
  GPU_COLUMN_PROFILE_STATISTIC_COUNT,
  GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT,
  GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH,
  getGPUColumnProfileParameterLength,
  getGPUColumnProfileParameterValues,
  getGPUGroupStatisticsMaximumGroupCount,
  getGPUTimeWindowFilterParameterValues,
  type GPUGroupStatistic,
  type GPUGroupStatisticsColumnOutput
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineCommandPipeline} from '../core/command-graph';
import {exposeDataframe} from './inspect';
import type {DataframeInput, DataframeOutputs, DataframeSetup} from './types';

const DEFAULT_STATISTICS = ['mean'] as const;
const DEFAULT_BINS = 32;

/** Round inward to preserve the inclusive predicate on single-lane timestamps. */
export function packDataframeTimeWindow([start, end]: NonNullable<DataframeInput['window']>) {
  const rounded = new Float32Array(1);
  const bits = new Uint32Array(rounded.buffer);
  function roundEndpoint(value: number, direction: 1 | -1) {
    rounded[0] = Math.fround(value);
    if (!Number.isFinite(rounded[0])) {
      throw new RangeError('Dataframe window endpoints must round to finite float32 values');
    }
    if (direction === 1 ? rounded[0] >= value : rounded[0] <= value) return rounded[0];
    if (rounded[0] === 0) {
      bits[0] = direction === 1 ? 1 : 0x80000001;
    } else {
      // IEEE 754 bit patterns increase with magnitude on either side of zero.
      bits[0] += rounded[0] > 0 ? direction : -direction;
    }
    return rounded[0];
  }
  const lower = roundEndpoint(start, 1);
  const upper = roundEndpoint(end, -1);
  return getGPUTimeWindowFilterParameterValues(
    lower <= upper ? {start: lower, end: upper} : {start: 1, end: 0}
  );
}

function checkCount(name: string, count: number, maximum: number) {
  if (!Number.isInteger(count) || count < 1 || count > maximum) {
    throw new RangeError(`Dataframe ${name} must be an integer in [1, ${maximum}]`);
  }
}

const commands = defineCommandPipeline<
  DataframeSetup,
  DataframeInput,
  DataframeOutputs,
  GPUDataFrameQueryParameters
>({
  id: 'dataframe',
  build({device, graph, own}, setup) {
    const {
      rowCount,
      columnCount,
      groupCount,
      variance,
      masked,
      timeWindow,
      selectionQuery,
      percentileCount = 0
    } = setup;
    const bins = setup.histogramBinCount ?? (groupCount === undefined ? DEFAULT_BINS : undefined);
    const statistics: readonly GPUGroupStatistic[] = setup.statistics ?? DEFAULT_STATISTICS;
    const maximumWords = Math.floor(
      Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize) / 4
    );
    checkCount('rowCount', rowCount, maximumWords);
    checkCount(
      'columnCount',
      columnCount,
      groupCount === undefined ? GPU_COLUMN_PROFILE_MAXIMUM_COLUMN_COUNT : 4
    );
    if (bins !== undefined)
      checkCount(
        'histogramBinCount',
        bins,
        Math.min(2 ** 20, Math.floor(maximumWords / columnCount))
      );
    if (groupCount !== undefined) {
      checkCount('groupCount', groupCount, getGPUGroupStatisticsMaximumGroupCount(device));
      if (new Set(statistics).size !== statistics.length)
        throw new Error('Dataframe statistics must be unique');
    } else if (setup.statistics || variance)
      throw new Error('Dataframe group statistics require groupCount');
    if (statistics.includes('percentiles')) {
      checkCount('percentileCount', percentileCount, Math.floor(maximumWords / groupCount!));
    } else if (percentileCount !== 0)
      throw new Error('Dataframe percentileCount requires percentiles');

    const outputs: DataframeOutputs = {};
    const allocated = new Set<Buffer['handle']>();
    function input<Format extends 'float32' | 'uint32'>(id: string, format: Format) {
      const slot = graph.importBuffer({id, byteLength: rowCount * 4, usage: Buffer.STORAGE});
      return graph.createDataView(slot, {format, length: rowCount});
    }
    function allocate<Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      length: number,
      control = false
    ) {
      const byteLength = 4 * length;
      const usage = Buffer.STORAGE | (control ? Buffer.COPY_DST : Buffer.COPY_SRC | Buffer.VERTEX);
      const buffer = own(device.createBuffer({id, usage, byteLength}));
      allocated.add(buffer.handle);
      const slot = graph.importBuffer({id, usage, byteLength}, buffer);
      return {buffer, view: graph.createDataView(slot, {format, length})};
    }
    function control(id: string, length: number) {
      const {buffer, view} = allocate(id, 'float32', length, true);
      const previous = new Float32Array(length);
      let uploaded = false;
      return {
        view,
        write(values: Float32Array) {
          if (uploaded && values.every((value, index) => Object.is(previous[index], value))) return;
          uploaded = false;
          buffer.write(values);
          previous.set(values);
          uploaded = true;
        }
      };
    }
    const columns = Array.from({length: columnCount}, (_, index) =>
      input(`column-${index}`, 'float32')
    );
    let mask = masked ? input('mask', 'uint32') : undefined;
    if (setup.selectionField !== undefined && !selectionQuery)
      throw new Error('A selectionField requires a selectionQuery.');
    if (selectionQuery) {
      const selected = addSelectionQuery(graph, selectionQuery, rowCount, setup.selectionField);
      const combined = timeWindow ? undefined : allocate('sql-selection', 'uint32', rowCount);
      const output = combined?.view ?? createTransientView(graph, 'sql-mask', 'uint32', rowCount);
      graph.add(
        new GPUMask({id: 'sql-filter', inputs: mask ? [...selected, mask] : selected, output})
      );
      mask = output;
      if (combined) outputs.selectionMask = combined.buffer;
    }
    const window = timeWindow
      ? control('time-window', GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH)
      : undefined;
    if (window) {
      const selected = allocate('selected', 'uint32', rowCount);
      const rows = allocate('selected-rows', 'uint32', rowCount);
      const count = allocate('selected-count', 'uint32', 1);
      graph.add(
        new GPUTimeWindowFilter({
          timestamps: input('timestamps', 'float32'),
          window: window.view,
          additionalPredicates: mask && [{kind: 'selection', mask}],
          output: {
            rows: rows.view,
            outputMask: selected.view,
            status: {
              count: count.view,
              overflow: createTransientView(graph, 'selected-overflow', 'uint32', 1)
            }
          }
        })
      );
      outputs.selection = {rows: rows.buffer, mask: selected.buffer, count: count.buffer};
      outputs.selectionMask = selected.buffer;
      mask = selected.view;
    }

    const domains = bins
      ? control('histogram-domains', getGPUColumnProfileParameterLength(columnCount))
      : undefined;
    if (bins && domains) {
      const summary = allocate(
        'profile',
        'float32',
        columnCount * GPU_COLUMN_PROFILE_STATISTIC_COUNT
      );
      const counts = allocate('profile-counts', 'uint32', columnCount * 2);
      const histograms = allocate('histograms', 'uint32', columnCount * bins);
      graph.add(
        new GPUColumnProfile({
          columns: columns.map(values => ({values})),
          mask,
          histogramBinCount: bins,
          parameters: domains.view,
          output: {statistics: summary.view, counts: counts.view, histograms: histograms.view}
        })
      );
      outputs.profile = {
        statistics: summary.buffer,
        counts: counts.buffer,
        histograms: histograms.buffer,
        histogramBinCount: bins
      };
    }

    const probabilities = percentileCount
      ? {...control('probabilities', percentileCount), packed: new Float32Array(percentileCount)}
      : undefined;
    const invalidProbabilities = `Dataframe probabilities require ${percentileCount} fractions in [0, 1]`;
    if (groupCount !== undefined) {
      const counts = allocate('group-rows', 'uint32', groupCount);
      const measures = columns.map((values, index) => {
        const buffers: Partial<Record<GPUGroupStatistic, Buffer>> = {};
        const output: GPUGroupStatisticsColumnOutput = {};
        for (const name of statistics) {
          const id = `group-${index}-${name}`;
          if (name === 'count' || name === 'uniqueCount') {
            const {buffer, view} = allocate(id, 'uint32', groupCount);
            output[name === 'count' ? 'validCount' : name] = view;
            buffers[name] = buffer;
          } else {
            const length =
              name === 'zScore'
                ? rowCount
                : name === 'percentiles'
                  ? groupCount * percentileCount
                  : groupCount;
            const {buffer, view} = allocate(id, 'float32', length);
            const field =
              name === 'zScore'
                ? 'zScores'
                : name === 'percentiles'
                  ? 'quantiles'
                  : name === 'mode'
                    ? 'modes'
                    : name;
            output[field] = view;
            buffers[name] = buffer;
          }
        }
        return {buffers, column: {values, statistics, output}};
      });
      graph.add(
        new GPUGroupStatistics({
          keys: input('group-keys', 'uint32'),
          keyCount: groupCount,
          mask,
          variance,
          columns: measures.map(measure => measure.column),
          probabilities: probabilities?.view,
          output: {
            keys: createTransientView(graph, 'dense-keys', 'uint32', groupCount),
            rowCount: counts.view,
            status: {
              count: createTransientView(graph, 'group-count', 'uint32', 1),
              overflow: createTransientView(graph, 'group-overflow', 'uint32', 1)
            }
          }
        })
      );
      outputs.groups = {
        groupCount,
        rowCount: counts.buffer,
        columns: measures.map(measure => measure.buffers),
        percentileCount
      };
    }

    return {
      outputs,
      bind(frame) {
        if (frame.parameters && !selectionQuery)
          throw new Error('Dataframe parameters require a selectionQuery');
        if (frame.columns.length !== columnCount)
          throw new Error('Dataframe columns must match columnCount');
        if (
          Boolean(frame.mask) !== Boolean(masked) ||
          Boolean(frame.groups) !== Boolean(groupCount) ||
          Boolean(frame.timestamps) !== Boolean(timeWindow) ||
          Boolean(frame.window) !== Boolean(timeWindow)
        ) {
          throw new Error('Dataframe mask, groups, timestamps and window must match setup');
        }
        const buffers: Record<string, Buffer> = {};
        function bind(id: string, buffer: Buffer) {
          if (
            buffer.device !== device ||
            buffer.destroyed ||
            !(buffer.usage & Buffer.STORAGE) ||
            buffer.byteLength < rowCount * 4 ||
            allocated.has(buffer.handle)
          )
            throw new Error(
              `Dataframe ${id} requires a live, non-aliasing STORAGE buffer on the same device with at least ${rowCount} rows`
            );
          buffers[id] = buffer;
        }
        frame.columns.forEach((buffer, index) => bind(`column-${index}`, buffer));
        if (frame.mask) bind('mask', frame.mask);
        if (frame.groups) bind('group-keys', frame.groups);
        if (frame.timestamps) bind('timestamps', frame.timestamps);
        if (frame.domains && (!domains || frame.domains.length !== columnCount))
          throw new Error('Dataframe domains require a profile and one entry per column');
        const inputProbabilities = frame.probabilities;
        if ((inputProbabilities?.length ?? 0) !== percentileCount)
          throw new Error(invalidProbabilities);
        if (probabilities && inputProbabilities) {
          for (let index = 0; index < percentileCount; index++) {
            const probability = inputProbabilities[index];
            if (
              !Object.hasOwn(inputProbabilities, index) ||
              !(probability >= 0 && probability <= 1)
            )
              throw new Error(invalidProbabilities);
            probabilities.packed[index] = probability;
          }
        }
        if (frame.window) window?.write(packDataframeTimeWindow(frame.window));
        domains?.write(getGPUColumnProfileParameterValues(frame.domains ?? [], columnCount));
        if (probabilities) probabilities.write(probabilities.packed);
        return {parameters: frame.parameters ?? {}, buffers};
      }
    };
  }
});

/** One device submission per table update. No automatic GPU readback. */
export async function createDataframeSession(device: Device, setup: DataframeSetup) {
  const {columnCount} = setup;
  const session = await commands.create(device, setup);
  return {
    run(input: DataframeInput) {
      return exposeDataframe(device, columnCount, session.run(input));
    },
    encode(encoder: CommandEncoder, input: DataframeInput) {
      return exposeDataframe(device, columnCount, session.encode(encoder, input));
    },
    destroy: session.destroy
  };
}
