// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {
  addTrackQualityRecipe,
  GPU_TRACK_QUALITY_FLAGS
} from '@luma-contributors/analysis/gpu-network';
import {GPUGeodesicPairs} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import type {MapDataset} from '../../session';
import {reportProgress} from '../motion-progress';
import type {ToolImplementation, ToolRun} from '../types';
import {preserveVectorSummary} from '../vector-common';
import {
  GREAT_CIRCLE,
  bindTrajectory,
  checkTrackOutput,
  collectTrackRows,
  describeTrackSource,
  finiteTrackValue,
  packTrajectory,
  readGap,
  readTrackThreshold,
  validateTrackCapacity,
  withTrackGraph,
  type TrackRows
} from './gm-1-tracks';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['addTrackQualityRecipe', 'GPUTrajectoryMetrics', 'GPUGeodesicPairs'];
const {invalidTime, excessiveSpeed, timeGap} = GPU_TRACK_QUALITY_FLAGS;
const KNOWN_FLAGS = invalidTime | excessiveSpeed | timeGap;
const FLOAT32_DISTANCES = ['stepMeters', 'trackMeters'];
const QUALITY_FIELDS = [
  'needsReview',
  'qualityFlags',
  'quality',
  'stepSeconds',
  'stepMeters',
  'speedMetersPerSecond',
  'trackObservations',
  'trackFlagged',
  'trackMeters',
  'trackSeconds',
  'trackMaximumSpeed'
];

function checkQualityOutput(input: ToolRun, trackCount: number) {
  if (!input.outputLimits) return;
  const {layer, rows} = input;
  checkTrackOutput(input.outputLimits, {
    features: rows.length,
    fields: new Set([...layer.keys, ...QUALITY_FIELDS]).size,
    report: {rows: trackCount, fields: 6},
    getExactFields: () => {
      const fields = new Set(QUALITY_FIELDS);
      for (const row of rows)
        for (const key of Object.keys(layer.features[row].properties)) fields.add(key);
      return fields.size;
    }
  });
}

type QualityColumns = {
  flags: Uint32Array;
  counts: Uint32Array;
  steps: Float32Array;
  speeds: Float32Array;
  lengths: Float32Array;
  durations: Float32Array;
  peaks: Float32Array;
};

export function publishTrackQuality(
  input: ToolRun,
  tracks: TrackRows[],
  columns: QualityColumns
): MapDataset {
  const features = new Array<MapFeature>(input.rows.length);
  let row = 0;
  let flagged = 0;
  const table = tracks.map(({identifier, fixes}, trackIndex) => {
    const count = columns.counts[trackIndex];
    if (count > fixes.length)
      throw new Error('addTrackQualityRecipe returned an invalid flag count.');
    const meters = finiteTrackValue(columns.lengths[trackIndex]);
    const seconds = finiteTrackValue(columns.durations[trackIndex]) / 1000;
    const peak = finiteTrackValue(columns.peaks[trackIndex]) * 1000;
    flagged += count;
    for (const [index, fix] of fixes.entries()) {
      const mask = columns.flags[row];
      if (mask & ~KNOWN_FLAGS)
        throw new Error('addTrackQualityRecipe returned invalid input flags or an unwritten row.');
      const feature = input.layer.features[fix.row];
      const stepSeconds = index ? (fix.time - fixes[index - 1].time) / 1000 : null;
      const reasons = [
        mask & invalidTime && 'Duplicate time',
        mask & excessiveSpeed && 'Excess speed',
        mask & timeGap && 'Long gap'
      ];
      features[fix.selectionIndex] = {
        ...feature,
        properties: {
          ...feature.properties,
          needsReview: Number(Boolean(mask)),
          qualityFlags: mask,
          quality: reasons.filter(Boolean).join(' · ') || 'OK',
          stepSeconds,
          stepMeters: index ? finiteTrackValue(columns.steps[row]) : null,
          speedMetersPerSecond: stepSeconds ? finiteTrackValue(columns.speeds[row]) * 1000 : null,
          trackObservations: fixes.length,
          trackFlagged: count,
          trackMeters: meters,
          trackSeconds: seconds,
          trackMaximumSpeed: peak
        }
      };
      row++;
    }
    return {
      Track: identifier,
      Observations: fixes.length,
      Flagged: count,
      Meters: meters,
      Seconds: seconds,
      'Peak (m/s)': peak
    };
  });
  const {layer, values} = input;
  const summary = [
    {label: 'Tracks', value: tracks.length},
    {label: 'Flagged fixes', value: flagged}
  ];
  const dataset = preserveVectorSummary(
    layer,
    {
      name: 'Track quality · ' + layer.name,
      source:
        describeTrackSource(input, tracks, CONTRIBUTORS) +
        ' · review above ' +
        values['maximumSpeed'] +
        ' m/s · ' +
        values['mode'],
      features,
      table,
      summary,
      style: {field: 'needsReview', palette: 'Diverging', method: 'equal', classes: 2}
    },
    QUALITY_FIELDS
  );
  // The copied fields retain their original precision. Only the new, unscaled
  // distance readbacks use float32 model units in the published attributes.
  return {
    ...dataset,
    summary: [
      ...summary,
      ...(getPreservedFieldSummary(
        {...layer, summary: dataset.summary},
        features.length ? FLOAT32_DISTANCES : []
      ) ?? [])
    ]
  };
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 in a coordinate frame centered on the first fix, so small movements far from that fix can still be lost. Flags can also change close to speed or gap cutoffs.',
  async run(input) {
    validateTrackCapacity(input, 'Track quality');
    const gap = readGap(input);
    const maximumSpeed = readTrackThreshold(
      Number(input.values['maximumSpeed']) / 1000,
      'Maximum speed'
    );
    const tracks = await collectTrackRows(input);
    checkQualityOutput(input, tracks.length);
    const packed = packTrajectory(tracks, 'metric');
    const count = packed.fixes.length;
    if (!count) {
      const empty = new Float32Array();
      input.progress?.(1, 'No track observations selected');
      return publishTrackQuality(input, tracks, {
        flags: new Uint32Array(),
        counts: new Uint32Array(),
        steps: empty,
        speeds: empty,
        lengths: empty,
        durations: empty,
        peaks: empty
      });
    }
    const origins = packed.positions.slice();
    for (let row = 1; row < count; row++) {
      origins[row * 2] = packed.positions[row * 2 - 2];
      origins[row * 2 + 1] = packed.positions[row * 2 - 1];
    }
    for (const row of packed.offsets.subarray(0, -1)) {
      origins[row * 2] = packed.positions[row * 2];
      origins[row * 2 + 1] = packed.positions[row * 2 + 1];
    }
    await reportProgress(input, 0.4, 'Measuring track quality on WebGPU');
    const results = await withTrackGraph(input, 'track-quality', async context => {
      const {graph, column, submit} = context;
      const trajectory = bindTrajectory(context, 'quality', packed);
      const {outputs} = addTrackQualityRecipe(graph, {
        trajectory: {...trajectory, spatialContext: GREAT_CIRCLE},
        thresholds: column('quality-thresholds', 'float32', Float32Array.of(maximumSpeed, gap))
          .view,
        speedOutlierMode: input.values['mode'] === 'step' ? 'step' : 'point-centred'
      });
      // Recipe outputs are graph-owned storage views. Gather them into readable buffers
      // with identity indices, keeping the data on the GPU until all passes complete.
      const indices = column(
        'readback-rows',
        'uint32',
        Uint32Array.from({length: count}, (_, index) => index)
      ).view;
      const copy = <Kind extends 'float32' | 'uint32'>(
        name: string,
        source: GPUGraphDataView<Kind>
      ) => {
        const {view, buffer} = column(name, source.format, source.length);
        graph.add(
          new GPUGather({
            id: 'read-' + name,
            source,
            indices: graph.createDataView(indices.buffer, {
              format: 'uint32',
              length: source.length
            }),
            output: view
          })
        );
        return buffer;
      };
      const flags = copy('flags', outputs.flags);
      const counts = copy('flagged-counts', outputs.flaggedCounts);
      const speeds = copy('step-speeds', outputs.metrics.stepSpeeds);
      const lengths = copy('lengths', outputs.metrics.trackLengths);
      const durations = copy('durations', outputs.metrics.trackDurations);
      const peaks = copy('peak-speeds', outputs.metrics.maximumSpeeds);
      const steps = column('step-meters', 'float32', count);
      graph.add(
        new GPUGeodesicPairs({
          id: 'quality-step-meters',
          origins: column('step-origins', 'float32x2', origins).view,
          targets: trajectory.positions,
          spatialContext: GREAT_CIRCLE,
          output: {distances: steps.view}
        })
      );
      await submit();
      const {signal} = input;
      const [flagRows, countRows, stepRows, speedRows, lengthRows, durationRows, peakRows] =
        await Promise.all([
          readUint32Buffer(flags, signal, count),
          readUint32Buffer(counts, signal, tracks.length),
          readFloat32Buffer(steps.buffer, signal, count),
          readFloat32Buffer(speeds, signal, count),
          readFloat32Buffer(lengths, signal, tracks.length),
          readFloat32Buffer(durations, signal, tracks.length),
          readFloat32Buffer(peaks, signal, tracks.length)
        ]);
      return {
        flags: flagRows,
        counts: countRows,
        steps: stepRows,
        speeds: speedRows,
        lengths: lengthRows,
        durations: durationRows,
        peaks: peakRows
      };
    });
    const dataset = publishTrackQuality(input, tracks, results);
    input.progress?.(1, 'Track quality complete');
    return dataset;
  }
};

export default implementation;
