// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {
  getGPUGroupStatisticsMaximumGroupCount,
  getInt64TimeWords,
  GPUGroupStatistics,
  GPUIntervalOverlapJoin
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic
} from '@luma-contributors/analysis/raster-analysis';
import type {MapDataset} from '../../session';
import {reportProgress} from '../motion-progress';
import {readDurationMilliseconds} from '../motion-time';
import type {ToolImplementation, ToolRun} from '../types';
import {preserveVectorSummary} from '../vector-common';
import {
  checkMotionCapacity,
  checkMotionOutput,
  MAXIMUM_MOTION_ROWS,
  type MotionGraph,
  requireMotionDevice,
  runMotionGraph
} from './gm-2-graph';
import {
  packMeasurements,
  packTimedGroups,
  prepareTimedGroups,
  type Series,
  type TimedSelection
} from './gm-2-series';
import {supportsSpatialLimits} from './gv-5-graph';
import {getFloat32Summary} from './gv-7-precision';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const OPERATION = 'Rolling time window';
const CONTRIBUTORS = [
  'GPUIntervalOverlapJoin',
  'GPUGather',
  'GPUGroupStatistics',
  'GPURasterArithmetic'
];
const MAXIMUM_WINDOW_PAIRS = 1_000_000;
const WINDOW_PAIR_ISSUE = `Rolling time window exceeds the ${MAXIMUM_WINDOW_PAIRS} window pairs limit. Filter the input or choose the CPU engine.`;
const MAXIMUM_SIGNED_TIME = (1n << 63n) - 1n;
const OUTPUT_FIELDS = [
  'windowCount',
  'windowValid',
  'windowSum',
  'windowMean',
  'differenceFromMean'
];
const FLOAT32_OUTPUT_FIELDS = ['windowSum', 'windowMean', 'differenceFromMean'];

/** Count whole tied groups together. Both ends of the millisecond window are inclusive. */
export function countWindowPairs(series: readonly Series[], milliseconds: number) {
  const duration = BigInt(milliseconds);
  let pairs = 0;
  for (const {rows} of series) {
    let first = 0;
    let end = 0;
    while (end < rows.length) {
      const startOfTie = end;
      const time = rows[startOfTie].time;
      while (end < rows.length && rows[end].time === time) end++;
      const lower = BigInt(time) - duration;
      while (BigInt(rows[first].time) < lower) first++;
      pairs += (end - first) * (end - startOfTie);
      if (pairs > MAXIMUM_WINDOW_PAIRS) return pairs;
    }
  }
  return pairs;
}

type PreparedWindow = {
  layer: TimedSelection['layer'];
  settings: string;
  milliseconds: number;
  series: Series[];
  pairs: number;
};

const preparedWindows = new WeakMap<TimedSelection['rows'], PreparedWindow>();

function getWindowSettings({values}: TimedSelection) {
  return JSON.stringify([values['time'], values['unit'], values['group']]);
}

function getPreparedWindow(input: TimedSelection, settings: string) {
  const prepared = preparedWindows.get(input.rows);
  return prepared?.layer === input.layer && prepared.settings === settings ? prepared : undefined;
}

function supportsRollingWindow(input: TimedSelection & Pick<ToolRun, 'engine'>) {
  const milliseconds = readDurationMilliseconds(input.values['minutes']);
  if (!Number.isFinite(milliseconds) || milliseconds < 0) return true;
  const settings = getWindowSettings(input);
  let prepared = getPreparedWindow(input, settings);
  if (!prepared || prepared.milliseconds !== milliseconds) {
    let series: Series[];
    try {
      series = prepared?.series ?? prepareTimedGroups(input, String(input.values['group'] || ''));
    } catch {
      // Preserve the timestamp or group validation error from normal execution.
      return true;
    }
    prepared = {
      layer: input.layer,
      settings,
      milliseconds,
      series,
      pairs: countWindowPairs(series, milliseconds)
    };
    preparedWindows.set(input.rows, prepared);
  }
  return supportsSpatialLimits(
    input,
    prepared.pairs > MAXIMUM_WINDOW_PAIRS ? WINDOW_PAIR_ISSUE : undefined
  );
}

/** Encode each series in its own disjoint time interval. A closed millisecond becomes [time, time + 1). */
export function packWindowIntervals(
  series: readonly Series[],
  rowCount: number,
  milliseconds: number
) {
  if (!Number.isFinite(milliseconds) || milliseconds < 0)
    throw new RangeError('Choose a finite nonnegative window length.');
  const duration = BigInt(milliseconds);
  const starts = new BigInt64Array(rowCount);
  const times = new BigInt64Array(rowCount);
  const ends = new BigInt64Array(rowCount);
  let offset = 0n;
  for (const {rows} of series) {
    const origin = BigInt(rows[0].time);
    const limit = offset + BigInt(rows[rows.length - 1].time) - origin + 1n;
    if (limit > MAXIMUM_SIGNED_TIME)
      throw new RangeError(
        'Packed series exceed the signed Int64 time range. Filter the input or choose the CPU engine.'
      );
    for (const {time, index} of rows) {
      const elapsed = BigInt(time) - origin;
      starts[index] = offset + (elapsed > duration ? elapsed - duration : 0n);
      times[index] = offset + elapsed;
      ends[index] = times[index] + 1n;
    }
    offset = limit;
  }
  return {
    starts: getInt64TimeWords(starts),
    times: getInt64TimeWords(times),
    ends: getInt64TimeWords(ends)
  };
}

function addWindowJoin(
  {graph, storage}: MotionGraph,
  intervals: ReturnType<typeof packWindowIntervals>,
  capacity: number
) {
  const leftRows = createTransientView(graph, 'window-rows', 'uint32', capacity);
  const rightRows = createTransientView(graph, 'sample-rows', 'uint32', capacity);
  const count = storage('pair-count', 'uint32', 1);
  const required = storage('pair-required', 'uint32', 1);
  const overflow = storage('pair-overflow', 'uint32', 1);
  const complete = storage('pair-complete', 'uint32', 1);
  const masked = storage('masked', 'uint32', 1);
  const empty = storage('empty', 'uint32', 1);
  const invalid = storage('invalid', 'uint32', 1);
  const ends = storage('exclusive-ends', 'uint32x2', intervals.ends).view;
  graph.add(
    new GPUIntervalOverlapJoin({
      leftStarts: storage('window-starts', 'uint32x2', intervals.starts).view,
      leftEnds: ends,
      rightStarts: storage('sample-starts', 'uint32x2', intervals.times).view,
      rightEnds: ends,
      output: {
        leftRows,
        rightRows,
        status: {
          count: count.view,
          requiredCount: required.view,
          overflow: overflow.view,
          complete: complete.view,
          maskedCount: masked.view,
          emptyCount: empty.view,
          invalidCount: invalid.view
        }
      }
    })
  );
  return {
    leftRows,
    rightRows,
    async readStatus(signal: AbortSignal, rows: number) {
      const [[written], [needed], [loss], [finished], [skipped], [emptyRows], [invalidRows]] =
        await Promise.all(
          [count, required, overflow, complete, masked, empty, invalid].map(({buffer}) =>
            readUint32Buffer(buffer, signal, 1)
          )
        );
      checkStatusWord(
        skipped + emptyRows + invalidRows,
        'GPUIntervalOverlapJoin invalid intervals'
      );
      if (
        needed < rows ||
        written !== Math.min(needed, capacity) ||
        finished !== Number(needed <= capacity) ||
        (!capacity && loss !== Number(needed > 0))
      )
        throw new Error('GPUIntervalOverlapJoin returned inconsistent window counts.');
      // A zero-capacity pass intentionally asks for a count and emits no pairs.
      if (capacity) checkStatusWord(loss, 'GPUIntervalOverlapJoin pair capacity');
      return needed;
    }
  };
}

export function assembleWindows(
  input: ToolRun,
  seriesCount: number,
  output: {
    counts: Uint32Array;
    valid: Uint32Array;
    sums: Float32Array;
    means: Float32Array;
    deviations: Float32Array;
  }
): MapDataset {
  if (!output.valid.some(count => count > 0))
    throw new Error('No valid measurements in these windows.');
  const features = input.rows.map((row, index) => {
    const feature = input.layer.features[row];
    const windowValid = output.valid[index];
    const windowSum = windowValid ? output.sums[index] : null;
    const windowMean = windowValid ? output.means[index] : null;
    if (windowValid && !(Number.isFinite(windowMean) && Number.isFinite(windowSum)))
      throw new RangeError('Window sum exceeds float32 range. Choose the CPU engine.');
    const deviation = output.deviations[index];
    return {
      ...feature,
      properties: {
        ...feature.properties,
        windowCount: output.counts[index],
        windowValid,
        windowSum,
        windowMean,
        differenceFromMean: Number.isFinite(deviation) ? deviation : null
      }
    };
  });
  const {measurement, time, minutes} = input.values;
  const {layer} = input;
  const result = preserveVectorSummary(
    layer,
    {
      name: 'Rolling means · ' + input.layer.name,
      source: `${input.layer.name} · ${measurement} by ${time} · trailing ${minutes} minutes · WebGPU (${CONTRIBUTORS.join(', ')})`,
      summary: [
        {label: 'Series', value: seriesCount},
        {label: 'Observations', value: input.rows.length}
      ],
      style: {field: 'windowMean', palette: 'Ocean'},
      features
    },
    OUTPUT_FIELDS
  );
  const precision = getFloat32Summary({...layer, summary: result.summary}, FLOAT32_OUTPUT_FIELDS);
  return {
    ...result,
    summary: [
      ...(result.summary ?? []).filter(({label}) => label !== 'float32Fields'),
      ...(precision ?? [])
    ]
  };
}

const rollingWindow: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'Window membership uses exact milliseconds. WebGPU rounds measurements, sums, means and deviations to float32, so small changes or totals near the numeric limit can differ.',
  supports: supportsRollingWindow,
  async run(input) {
    const device = requireMotionDevice(input, OPERATION);
    const {signal, rows, layer, outputLimits} = input;
    const count = rows.length;
    checkMotionCapacity(
      device.limits,
      OPERATION,
      'rows',
      count,
      Math.min(MAXIMUM_MOTION_ROWS, getGPUGroupStatisticsMaximumGroupCount(device)),
      count * 16,
      count * 256
    );
    if (outputLimits) {
      const keys = [...new Set([...layer.keys, ...OUTPUT_FIELDS])];
      checkMotionOutput(outputLimits, layer, count, keys, () => {
        const selectedKeys = new Set(OUTPUT_FIELDS);
        for (const row of rows) {
          for (const key of Object.keys(layer.features[row].properties)) selectedKeys.add(key);
        }
        return [...selectedKeys];
      });
    }
    const milliseconds = readDurationMilliseconds(input.values['minutes']);
    const prepared = getPreparedWindow(input, getWindowSettings(input));
    const admittedPairs = prepared?.milliseconds === milliseconds ? prepared.pairs : undefined;
    if (admittedPairs !== undefined && admittedPairs > MAXIMUM_WINDOW_PAIRS)
      throw new RangeError(WINDOW_PAIR_ISSUE);
    if (prepared) await reportProgress(input, 0, 'Preparing time series');
    const series =
      prepared?.series ?? (await packTimedGroups(input, String(input.values['group'] || '')));
    const measurements = packMeasurements(input);
    if (!count) throw new Error('No valid measurements in these windows.');
    const intervals = packWindowIntervals(series, count, milliseconds);
    await reportProgress(input, 0.25, 'Counting time-window pairs on WebGPU');
    const pairCount = await runMotionGraph(device, signal, 'window-pair-count', async context => {
      const join = addWindowJoin(context, intervals, 0);
      await context.submit();
      return await join.readStatus(signal, count);
    });
    if (admittedPairs !== undefined && pairCount !== admittedPairs)
      throw new Error(
        'GPUIntervalOverlapJoin returned a different match count from rolling-window admission.'
      );
    checkMotionCapacity(
      device.limits,
      OPERATION,
      'window pairs',
      pairCount,
      MAXIMUM_WINDOW_PAIRS,
      pairCount * 16,
      count * 256 + pairCount * 64
    );
    await reportProgress(input, 0.5, 'Summarizing matched windows on WebGPU');
    const output = await runMotionGraph(device, signal, 'window-statistics', async context => {
      const {graph, storage, submit} = context;
      const join = addWindowJoin(context, intervals, pairCount);
      const source = storage('measurements', 'float32', measurements).view;
      const samples = createTransientView(graph, 'paired-measurements', 'float32', pairCount);
      graph.add(new GPUGather({source, indices: join.rightRows, output: samples}));
      const counts = storage('window-rows-count', 'uint32', count);
      const valid = storage('window-valid-count', 'uint32', count);
      const sums = storage('window-sums', 'float32', count);
      const means = storage('window-means', 'float32', count);
      const overflow = storage('window-group-overflow', 'uint32', 1);
      const groups = storage('window-group-count', 'uint32', 1);
      graph.add(
        new GPUGroupStatistics({
          keys: join.leftRows,
          keyCount: count,
          scaleMode: 'per-group',
          columns: [
            {
              values: samples,
              statistics: ['count', 'sum', 'mean'],
              output: {validCount: valid.view, sum: sums.view, mean: means.view}
            }
          ],
          output: {
            keys: createTransientView(graph, 'window-keys', 'uint32', count),
            rowCount: counts.view,
            status: {count: groups.view, overflow: overflow.view}
          }
        })
      );
      const deviations = storage('window-deviations', 'float32', count);
      graph.add(
        new GPURasterArithmetic({
          cellCount: count,
          a: source,
          b: means.view,
          parameters: storage(
            'subtract',
            'float32',
            getGPURasterArithmeticParameterValues({operation: 'subtract'})
          ).view,
          output: {values: deviations.view}
        })
      );
      await submit();
      if ((await join.readStatus(signal, count)) !== pairCount)
        throw new Error('GPUIntervalOverlapJoin changed the required pair capacity.');
      const [
        [lost],
        [groupCount],
        windowCounts,
        validCounts,
        windowSums,
        windowMeans,
        windowDeviations
      ] = await Promise.all([
        readUint32Buffer(overflow.buffer, signal, 1),
        readUint32Buffer(groups.buffer, signal, 1),
        readUint32Buffer(counts.buffer, signal, count),
        readUint32Buffer(valid.buffer, signal, count),
        readFloat32Buffer(sums.buffer, signal, count),
        readFloat32Buffer(means.buffer, signal, count),
        readFloat32Buffer(deviations.buffer, signal, count)
      ]);
      checkStatusWord(lost, 'GPUGroupStatistics window capacity');
      if (
        groupCount !== count ||
        windowCounts.reduce((total, size) => total + size, 0) !== pairCount
      )
        throw new Error('GPUGroupStatistics returned an incomplete window table.');
      if (
        windowDeviations.some(
          (value, index) =>
            Number.isFinite(measurements[index]) &&
            validCounts[index] > 0 &&
            !Number.isFinite(value)
        )
      )
        throw new RangeError('Window deviation exceeds float32 range. Choose the CPU engine.');
      return {
        counts: windowCounts,
        valid: validCounts,
        sums: windowSums,
        means: windowMeans,
        deviations: windowDeviations
      };
    });
    signal.throwIfAborted();
    const result = assembleWindows(input, series.length, output);
    input.progress?.(1, 'Read WebGPU rolling windows');
    return result;
  }
};

export default rollingWindow;
