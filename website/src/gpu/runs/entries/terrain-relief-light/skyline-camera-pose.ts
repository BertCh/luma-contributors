// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  getGPUSkylineCameraPoseParameterValues,
  GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH,
  GPUSkylineCameraPose,
  polishSkylineCameraPose,
  type SkylineCameraPose
} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, createLegend, getChartRectangle} from '../../text';
import {parameters} from './skyline-camera-pose.parameters';

const IMAGE_WIDTH = 129;
const IMAGE_HEIGHT = 87;
const AZIMUTH_COUNT = 720;
// The terrain horizon covers 38° on either side of north. Off-center poses can have partial coverage.
const FIRST_AZIMUTH_INDEX = 644;
const HORIZON_WINDOW_LENGTH = 153;
const MAXIMUM_CANDIDATES = 4;
const GRID = {yawCount: 51, pitchCount: 3, rollCount: 3, fieldOfViewCount: 3};
const YAW_START = -50;
const YAW_STEP = 2;
// Bars are centered in equal-width slots. Extend the axis half a step past each sample.
const YAW_AXIS_RANGE = [
  YAW_START - YAW_STEP / 2,
  YAW_START + (GRID.yawCount - 0.5) * YAW_STEP
] as const;
const COST_RANGE = [0, 14] as const;
const PLOT = [0.09, 0.23, 0.93, 0.58] as const;
const RADIANS_PER_DEGREE = Math.PI / 180;

function packSettings({truncationPixels, minimumOverlap}: Record<string, number>) {
  return getGPUSkylineCameraPoseParameterValues(
    GRID,
    {
      imageHeight: IMAGE_HEIGHT,
      yaw: {start: 360 + YAW_START, step: YAW_STEP},
      pitch: {start: 2, step: 2.5},
      roll: {start: -5, step: 3},
      horizontalFieldOfView: {start: 54, step: 6},
      truncationPixels,
      minimumOverlap,
      firstAzimuthIndex: FIRST_AZIMUTH_INDEX
    },
    AZIMUTH_COUNT
  );
}

// Adapt the GPU test's forward projection. Sample the piecewise-linear angular horizon
// and keep the topmost crossing at each image column center.
function projectSkyline(pose: SkylineCameraPose, horizon: Float32Array, firstAzimuthIndex: number) {
  const pitch = pose.pitch * RADIANS_PER_DEGREE;
  const roll = pose.roll * RADIANS_PER_DEGREE;
  const focalLength =
    IMAGE_WIDTH / (2 * Math.tan((pose.horizontalFieldOfView * RADIANS_PER_DEGREE) / 2));
  const rows = new Float32Array(IMAGE_WIDTH).fill(NaN);
  const subdivisions = 8;
  const intervals = horizon.length === AZIMUTH_COUNT ? horizon.length : horizon.length - 1;
  let previous: [number, number] | undefined;
  for (let sample = 0; sample <= intervals * subdivisions; sample++) {
    const index = sample / subdivisions;
    const lower = Math.floor(index);
    const fraction = index - lower;
    const elevation =
      (horizon[lower % horizon.length] * (1 - fraction) +
        horizon[(lower + 1) % horizon.length] * fraction) *
      RADIANS_PER_DEGREE;
    const relativeAzimuth =
      (((firstAzimuthIndex + index) * 360) / AZIMUTH_COUNT - pose.yaw) * RADIANS_PER_DEGREE;
    const right = Math.cos(elevation) * Math.sin(relativeAzimuth);
    const horizontalForward = Math.cos(elevation) * Math.cos(relativeAzimuth);
    const up = Math.sin(elevation);
    const down = horizontalForward * Math.sin(pitch) - up * Math.cos(pitch);
    const depth = horizontalForward * Math.cos(pitch) + up * Math.sin(pitch);
    if (depth <= 1e-6) {
      previous = undefined;
      continue;
    }
    const column =
      IMAGE_WIDTH / 2 + (focalLength * (right * Math.cos(roll) + down * Math.sin(roll))) / depth;
    const row =
      IMAGE_HEIGHT / 2 + (focalLength * (down * Math.cos(roll) - right * Math.sin(roll))) / depth;
    if (previous) {
      const [previousColumn, previousRow] = previous;
      const first = Math.max(0, Math.ceil(Math.min(previousColumn, column) - 0.5));
      const last = Math.min(IMAGE_WIDTH - 1, Math.floor(Math.max(previousColumn, column) - 0.5));
      for (let pixel = first; pixel <= last; pixel++) {
        const progress =
          column === previousColumn
            ? 0
            : (pixel + 0.5 - previousColumn) / (column - previousColumn);
        const crossing = previousRow + (row - previousRow) * progress;
        if (!Number.isFinite(rows[pixel]) || crossing < rows[pixel]) rows[pixel] = crossing;
      }
    }
    previous = [column, row];
  }
  return rows;
}

function makeSkylineSegments(rows: Float32Array, width: number) {
  const segments: number[] = [];
  const x = (column: number) => width * (0.09 + (0.84 * (column + 0.5)) / IMAGE_WIDTH);
  const y = (row: number) => 0.96 - (row * 0.31) / IMAGE_HEIGHT;
  const visible = (row: number) => row >= 0 && row < IMAGE_HEIGHT;
  for (let column = 1; column < rows.length; column++) {
    if (visible(rows[column - 1]) && visible(rows[column])) {
      segments.push(x(column - 1), y(rows[column - 1]), x(column), y(rows[column]));
    }
  }
  return Float32Array.from(segments);
}

export default defineOperationRun({
  parameters,
  caption:
    'Match a synthetic photo skyline to a cropped terrain horizon. The bars show the lowest GPU cost at each yaw. Gaps mark yaws with insufficient overlap.',
  createInputs({world}) {
    const fullHorizon = Float32Array.from({length: AZIMUTH_COUNT}, (_, index) => {
      const angle = (index * 2 * Math.PI) / AZIMUTH_COUNT;
      return (
        5 +
        4 * Math.sin(3 * angle + 0.2) +
        2.3 * Math.sin(13 * angle + 1) +
        1.1 * Math.cos(31 * angle - 0.5) +
        0.45 * Math.sin(47 * angle + 0.9)
      );
    });
    const skylineRows = projectSkyline(
      {yaw: 359.4, pitch: 4.7, roll: -2.3, horizontalFieldOfView: 61.5},
      fullHorizon,
      0
    );
    for (let column = 0; column < skylineRows.length; column++) {
      skylineRows[column] += 0.11 * Math.sin(column * 2.25) + 0.05 * Math.cos(column * 1.71);
      if (column >= 88 && column < 106) skylineRows[column] -= 18;
    }
    skylineRows[4] = NaN;
    skylineRows[124] = IMAGE_HEIGHT;
    const horizonAngles = Float32Array.from(
      {length: HORIZON_WINDOW_LENGTH},
      (_, index) => fullHorizon[(FIRST_AZIMUTH_INDEX + index) % AZIMUTH_COUNT]
    );
    return {skylineRows, horizonAngles, width: world.width};
  },
  build(builder, {skylineRows, horizonAngles, width}) {
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH
    );
    const yawCosts = builder.allocate('yaw-costs', 'float32', GRID.yawCount);
    const yawBestIds = builder.allocate('yaw-best-ids', 'uint32', GRID.yawCount);
    const candidateIds = builder.allocate('candidate-ids', 'uint32', MAXIMUM_CANDIDATES);
    const count = builder.allocate('candidate-count', 'uint32', 1);
    const overflow = builder.allocate('candidate-overflow', 'uint32', 1);
    builder.graph.add(
      new GPUSkylineCameraPose({
        device: builder.device,
        grid: GRID,
        skylineRows: builder.upload('photo-rows', 'float32', skylineRows).view,
        horizonAngles: builder.upload('dem-horizon', 'float32', horizonAngles).view,
        azimuthCount: AZIMUTH_COUNT,
        maximumCandidates: MAXIMUM_CANDIDATES,
        parameters: settings.view,
        output: {
          yawCosts: yawCosts.view,
          yawBestIds: yawBestIds.view,
          candidates: {
            ids: candidateIds.view,
            status: {
              count: count.view,
              requiredCount: builder.allocate('required-count', 'uint32', 1).view,
              overflow: overflow.view
            }
          }
        }
      })
    );
    const observed = builder.upload(
      'photo-skyline',
      'float32x4',
      makeSkylineSegments(skylineRows, width)
    );
    return {
      outputs: {yawCosts, yawBestIds, candidateIds, count, overflow, observed},
      update: values => settings.write(packSettings(values))
    };
  },
  async afterRun({inputs, outputs, values, upload}) {
    const [yawCosts, yawBestIds, ids, count, overflow] = await Promise.all([
      outputs.yawCosts.buffer.readAsync(),
      outputs.yawBestIds.buffer.readAsync(),
      outputs.candidateIds.buffer.readAsync(),
      outputs.count.buffer.readAsync(),
      outputs.overflow.buffer.readAsync()
    ]);
    const {pose} = polishSkylineCameraPose({
      grid: GRID,
      parameters: packSettings(values),
      skylineRows: inputs.skylineRows,
      horizonAngles: inputs.horizonAngles,
      azimuthCount: AZIMUTH_COUNT,
      yawCosts: new Float32Array(yawCosts.buffer, yawCosts.byteOffset, GRID.yawCount),
      yawBestIds: new Uint32Array(yawBestIds.buffer, yawBestIds.byteOffset, GRID.yawCount),
      candidates: {
        ids: new Uint32Array(ids.buffer, ids.byteOffset, MAXIMUM_CANDIDATES),
        count: new Uint32Array(count.buffer, count.byteOffset, 1)[0],
        overflow: new Uint32Array(overflow.buffer, overflow.byteOffset, 1)[0]
      }
    });
    if (!pose) return null;
    const rows = projectSkyline(pose, inputs.horizonAngles, FIRST_AZIMUTH_INDEX);
    const segments = makeSkylineSegments(rows, inputs.width);
    return segments.length ? upload('fitted-skyline', 'float32x4', segments) : null;
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust match tolerance',
    x: 'truncationPixels',
    y: 'minimumOverlap',
    decorate: ({truncationPixels, minimumOverlap}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${truncationPixels} px cutoff · ${Math.round(minimumOverlap * 100)}% overlap`
    })
  }),
  draw: ({outputs, extra, world, theme}) => {
    const axes = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {range: YAW_AXIS_RANGE, ticks: [-40, 0, 40], title: 'Yaw (°)'},
      y: {range: COST_RANGE, ticks: [0, 7, 14], title: 'Cost (px)'}
    });
    const legend = createLegend({
      corner: 'top-left',
      panel: false,
      entries: [
        {label: 'Photo skyline', swatch: theme.ink},
        ...(extra ? [{label: 'Terrain fit', swatch: 0}] : [])
      ]
    });
    return [
      {layer: 'lines', segments: outputs.observed, color: [...theme.ink, 0.8], context: true},
      ...(extra
        ? [{layer: 'lines' as const, segments: extra, color: [...theme.categories[0], 1] as const}]
        : []),
      {layer: 'text', ...legend},
      {layer: 'text', ...axes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.yawCosts,
        range: COST_RANGE,
        rectangle: PLOT,
        color: [...theme.categories[1], 1]
      },
      {layer: 'text', ...axes}
    ];
  }
});
