// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView} from '@luma.gl/graph/api';
import {
  getGPUTrajectorySplitParameterValues,
  GPUTrajectorySplit,
  type GPUTrajectorySplitProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Coordinate} from '../../../map/projection';
import {allocate, submitMoranCommands} from '../../../statistics/commands';
import {reportProgress} from '../motion-progress';
import {readDurationMilliseconds, readGroup, readTime} from '../motion-time';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {checkColumnCapacity} from './column-graph';
import {checkStatusWord, readUint32Buffer} from './pack';

const MAXIMUM_ROWS = 250_000;
const RADIANS_PER_DEGREE = Math.PI / 180;
export const GREAT_CIRCLE = {
  coordinateSpace: 'longitude-latitude',
  metric: 'great-circle'
} as const;
export const NO_PATHS = 'No connected tracks. Check the track ID, time field and maximum gap.';

type Format = 'float32' | 'float32x2' | 'uint32' | 'uint32x2';
type TrackFix = {row: number; selectionIndex: number; point: Coordinate; time: number};
export type TrackRows = {identifier: string | number; fixes: TrackFix[]};
export type TrackGraph = {
  graph: GPUCommandGraph;
  column: <Kind extends Format>(
    name: string,
    format: Kind,
    data: number | Float32Array | Uint32Array
  ) => {view: GPUGraphDataView<Kind>; buffer: Buffer};
  submit: () => Promise<void>;
};

export async function withTrackGraph<Result>(
  input: ToolRun,
  id: string,
  execute: (context: TrackGraph) => Promise<Result>
) {
  const {device, signal} = input;
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(id + ' requires a live, shared WebGPU device.');
  const graph = new GPUCommandGraph(device, {id});
  const owned: Buffer[] = [];
  let compiled: Awaited<ReturnType<typeof graph.compileAsync>> | undefined;
  try {
    const result = await execute({
      graph,
      column(name, format, data) {
        const wordsPerRow = format === 'float32x2' || format === 'uint32x2' ? 2 : 1;
        const buffer = allocate(
          device,
          owned,
          id + '-' + name,
          typeof data === 'number' ? data * wordsPerRow : data
        );
        const {id: bufferId, byteLength, usage} = buffer;
        const handle = graph.importBuffer({id: bufferId, byteLength, usage}, buffer);
        return {
          buffer,
          view: graph.createDataView(handle, {format, length: byteLength / (4 * wordsPerRow)})
        };
      },
      async submit() {
        signal.throwIfAborted();
        compiled = await graph.compileAsync();
        signal.throwIfAborted();
        const executable = compiled;
        if (device.isLost) throw new Error('The WebGPU device was lost during ' + id + '.');
        submitMoranCommands(device, encoder => executable.encode(encoder, {parameters: undefined}));
      }
    });
    signal.throwIfAborted();
    if (device.isLost) throw new Error('The WebGPU device was lost during ' + id + '.');
    return result;
  } finally {
    try {
      compiled?.destroy();
    } finally {
      try {
        graph.destroy();
      } finally {
        for (const buffer of owned) buffer.destroy();
      }
    }
  }
}

export function validateTrackCapacity(input: ToolRun, operation: string) {
  const {device, rows, signal} = input;
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(operation + ' requires a live, shared WebGPU device.');
  // Every fix is one vertex. Distance pairs and compacted rows each have at most one row
  // per fix, segments and stops at most one per two. Reserve space for scans and readbacks.
  checkColumnCapacity(
    device,
    operation,
    rows.length,
    MAXIMUM_ROWS,
    16 * (rows.length + 1),
    256 * rows.length,
    'observations'
  );
  return device;
}

type TrackOutput = {
  features: number;
  fields: number;
  report?: {rows: number; fields: number};
  getExactFields?: () => number;
};

/** Match the workflow's feature, indexed-column and report accounting before publication. */
export function checkTrackOutput(
  outputLimits: ToolRun['outputLimits'],
  {features, fields, report, getExactFields}: TrackOutput
) {
  if (!outputLimits) return;
  const reportRows = report?.rows ?? 0;
  const rows = features + reportRows;
  if (!rows) return;
  const reportCells = reportRows * (report?.fields ?? 0);
  const cells = (fieldCount: number) => rows + 2 * features * fieldCount + reportCells;
  createWorkflowBudget(outputLimits).check(
    rows,
    cells(fields),
    getExactFields && (() => cells(getExactFields()))
  );
}

export function readGap(input: ToolRun) {
  return readTrackThreshold(readDurationMilliseconds(input.values['gap']), 'Maximum gap');
}

export function readTrackThreshold(value: number, name: string) {
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded) || value < 0)
    throw new Error(
      name + ' must be nonnegative and fit in float32. Choose the CPU engine for a larger limit.'
    );
  return rounded;
}

export async function collectTrackRows(input: ToolRun): Promise<TrackRows[]> {
  const {rows, layer, values} = input;
  const readTimestamp = readTime(input);
  const trackField = String(values['track']);
  const tracks = new Map<TrackRows['identifier'], TrackRows>();
  for (const [selectionIndex, row] of rows.entries()) {
    if (!(selectionIndex % 8192))
      await reportProgress(
        input,
        (0.15 * selectionIndex) / rows.length,
        'Packing track observations'
      );
    const {geometry, properties} = layer.features[row];
    if (geometry.type !== 'Point')
      throw new Error('Tracks require one point per timestamp. Split multipart features first.');
    const identifier = readGroup(properties[trackField], row);
    const time = readTimestamp(row);
    const [longitude, latitude] = geometry.coordinates;
    if (
      !Number.isFinite(longitude) ||
      !Number.isFinite(latitude) ||
      Math.abs(longitude) > 180 ||
      Math.abs(latitude) > 90
    )
      throw new Error(
        'WebGPU requires finite longitude and latitude within ±180° and ±90°. Choose the CPU engine for coordinates outside that extent.'
      );
    const track = tracks.get(identifier) ?? {identifier, fixes: []};
    track.fixes.push({row, selectionIndex, point: [longitude, latitude], time});
    tracks.set(identifier, track);
  }
  for (const {fixes} of tracks.values()) fixes.sort((left, right) => left.time - right.time);
  return [...tracks.values()];
}

export function wrapTrackLongitude(longitude: number) {
  const wrapped = longitude % 360;
  return wrapped > 180 ? wrapped - 360 : wrapped < -180 ? wrapped + 360 : wrapped;
}

export function clampTrackLatitude(latitude: number) {
  return Math.max(-90, Math.min(90, latitude));
}

/** Rotate the sphere before rounding, so both angular offsets start near zero. */
export function packMetricPositions(tracks: TrackRows[], count: number) {
  const positions = new Float32Array(count * 2);
  let offset = 0;
  for (const {fixes} of tracks) {
    const [originLongitude, originLatitude] = fixes[0].point;
    const originSine = Math.sin(originLatitude * RADIANS_PER_DEGREE);
    const originCosine = Math.cos(originLatitude * RADIANS_PER_DEGREE);
    for (const {
      point: [longitude, latitude]
    } of fixes) {
      const longitudeDelta = wrapTrackLongitude(longitude - originLongitude);
      const longitudeRadians = longitudeDelta * RADIANS_PER_DEGREE;
      const latitudeRadians = (latitude - originLatitude) * RADIANS_PER_DEGREE;
      const latitudeCosine =
        Math.abs(latitude) === 90 ? 0 : Math.cos(latitude * RADIANS_PER_DEGREE);
      // Express the rotation using angular differences to avoid subtracting nearly equal
      // Cartesian components around the origin. The rotation preserves great-circle distances.
      const longitudeChange = 2 * Math.sin(longitudeRadians / 2) ** 2 * latitudeCosine;
      const horizontal = Math.cos(latitudeRadians) - originCosine * longitudeChange;
      const east = latitudeCosine * Math.sin(longitudeRadians);
      const north = Math.sin(latitudeRadians) + originSine * longitudeChange;
      positions[offset++] = Math.atan2(east, horizontal) / RADIANS_PER_DEGREE;
      positions[offset++] = Math.atan2(north, Math.hypot(horizontal, east)) / RADIANS_PER_DEGREE;
    }
  }
  return positions;
}

/** The split contributor receives strictly increasing runs. A tied arrival starts a new run. */
function packIncreasingRuns(tracks: TrackRows[]) {
  const runs: TrackRows[] = [];
  for (const {identifier, fixes} of tracks) {
    let start = 0;
    for (let index = 1; index < fixes.length; index++) {
      if (fixes[index].time === fixes[index - 1].time) {
        runs.push({identifier, fixes: fixes.slice(start, index)});
        start = index;
      }
    }
    runs.push({identifier, fixes: fixes.slice(start)});
  }
  return runs;
}

function writeTimeWords(words: Uint32Array, index: number, time: number) {
  // readTime has already returned an exact, signed integer in the ECMAScript Date range.
  words[index * 2] = time >>> 0;
  words[index * 2 + 1] = Math.floor(time / 2 ** 32);
}

export function packTrajectory(
  tracks: TrackRows[],
  coordinates: 'geographic' | 'metric' | 'local' = 'geographic',
  clockTick?: number
) {
  const fixes = tracks.flatMap(track => track.fixes);
  const positions =
    coordinates === 'metric'
      ? packMetricPositions(tracks, fixes.length)
      : new Float32Array(fixes.length * 2);
  const timestamps = new Uint32Array(fixes.length * 2);
  const offsets = new Uint32Array(tracks.length + 1);
  let row = 0;
  for (const [index, track] of tracks.entries()) {
    const first = track.fixes[0];
    let previousLongitude = first.point[0];
    let turns = 0;
    offsets[index] = row;
    for (const {
      point: [longitude, latitude],
      time
    } of track.fixes) {
      if (coordinates === 'local') {
        const delta = longitude - previousLongitude;
        if (delta > 180) turns--;
        if (delta < -180) turns++;
        previousLongitude = longitude;
        positions[row * 2] = longitude - first.point[0] + turns * 360;
        positions[row * 2 + 1] = latitude - first.point[1];
      } else if (coordinates === 'geographic') {
        positions[row * 2] = longitude;
        positions[row * 2 + 1] = latitude;
      }
      writeTimeWords(
        timestamps,
        row,
        clockTick === undefined ? time : (time - first.time) / clockTick
      );
      row++;
    }
  }
  offsets[tracks.length] = row;
  return {fixes, offsets, positions, timestamps};
}

export function bindTrajectory(
  context: TrackGraph,
  name: string,
  packed: ReturnType<typeof packTrajectory>
) {
  return {
    positions: context.column(name + '-positions', 'float32x2', packed.positions).view,
    timestamps: context.column(name + '-timestamps', 'uint32x2', packed.timestamps).view,
    trackOffsets: context.column(name + '-offsets', 'uint32', packed.offsets).view
  };
}

export function finiteTrackValue(value: number) {
  if (!Number.isFinite(value))
    throw new Error('WebGPU returned nonfinite trajectory results. Choose the CPU engine.');
  return value;
}

/** Bound every output before dispatch; a retained segment has at least two distinct rows. */
export async function splitTrackRows(input: ToolRun, tracks: TrackRows[], gap: number) {
  if (input.rows.length < 2 || gap === 0) return [];
  const runs = packIncreasingRuns(tracks);
  const packed = packTrajectory(runs);
  const capacity = Math.floor(packed.fixes.length / 2);
  await reportProgress(input, 0.25, 'Splitting tracks at gaps on WebGPU');
  return withTrackGraph(input, 'track-split', async context => {
    const {graph, column, submit} = context;
    const offsets = column('segment-offsets', 'uint32', capacity + 1);
    const segmentTracks = column('segment-tracks', 'uint32', capacity);
    const rowIds = column('row-ids', 'uint32', packed.fixes.length);
    const count = column('count', 'uint32', 1);
    const overflow = column('overflow', 'uint32', 1);
    const requiredCount = column('required-count', 'uint32', 1);
    const props: GPUTrajectorySplitProps = {
      ...bindTrajectory(context, 'split', packed),
      mode: 'gap',
      parameters: column('gap', 'float32', getGPUTrajectorySplitParameterValues({maximumGap: gap}))
        .view,
      output: {
        segmentOffsets: offsets.view,
        segmentTracks: segmentTracks.view,
        rowIds: rowIds.view,
        status: {count: count.view, overflow: overflow.view, requiredCount: requiredCount.view}
      }
    };
    graph.add(new GPUTrajectorySplit(props));
    await submit();
    const {signal} = input;
    const read = ({buffer}: {buffer: Buffer}, length: number) =>
      readUint32Buffer(buffer, signal, length);
    const [loss, [segmentCount], [required]] = await Promise.all([
      read(overflow, 1),
      read(count, 1),
      read(requiredCount, 1)
    ]);
    checkStatusWord(loss, 'GPUTrajectorySplit overflow');
    if (segmentCount > capacity || required !== segmentCount)
      throw new Error('GPUTrajectorySplit exceeded its segment capacity.');
    if (!segmentCount) return [];
    const [segmentOffsets, runIds] = await Promise.all([
      read(offsets, segmentCount + 1),
      read(segmentTracks, segmentCount)
    ]);
    const rowCount = segmentOffsets[segmentCount];
    if (segmentOffsets[0] !== 0 || rowCount > packed.fixes.length)
      throw new Error('GPUTrajectorySplit returned invalid row offsets.');
    const sourceRows = await read(rowIds, rowCount);
    return Array.from(runIds, (runIndex, segmentIndex) => {
      const start = segmentOffsets[segmentIndex];
      const end = segmentOffsets[segmentIndex + 1];
      const run = runs[runIndex];
      if (
        !run ||
        end - start < 2 ||
        end > rowCount ||
        sourceRows[start] < packed.offsets[runIndex] ||
        sourceRows[end - 1] >= packed.offsets[runIndex + 1] ||
        sourceRows[end - 1] - sourceRows[start] !== end - start - 1
      )
        throw new Error('GPUTrajectorySplit returned an invalid segment.');
      return {
        identifier: run.identifier,
        fixes: packed.fixes.slice(sourceRows[start], sourceRows[end - 1] + 1)
      };
    });
  });
}

export function stampTrackTime(milliseconds: number) {
  return new Date(milliseconds).toISOString();
}

export function describeTrackSource(
  input: ToolRun,
  tracks: TrackRows[],
  contributors: readonly string[]
) {
  return (
    input.layer.name +
    ' · ' +
    tracks.length +
    ' tracks · gap threshold ' +
    input.values['gap'] +
    ' min · WebGPU (' +
    contributors.join(', ') +
    ')'
  );
}
