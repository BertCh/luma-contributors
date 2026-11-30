// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatContribution scores every splat from a movable perspective camera. The north-up map
// shows where those splats are: the GPU keep mask selects which centres to color by summed
// blending weight, over a muted layer of all centres.

import {
  getGPUSplatContributionParameterValues,
  GPUSplatContribution
} from '@luma-contributors/analysis/splat-analysis';
import type {Color} from '../../../demos/kit';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {createLegend} from '../../text';
import {addSplatMapPoints, addSplatMaskedRaster} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  getSplatOrbitDistance,
  SPLAT_DEFAULT_ORBIT,
  type SplatOrbit,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData, getWorldOfMap, type SplatSceneData} from './_lib/scene';
import {parameters} from './splat-contribution.parameters';

const CAMERA_IMAGE_ROWS = 112;
const BEARING_SPAN = 260;
const ELEVATION_SPAN = 44;
const COLOR_WEIGHT_SCALE = 4;
const MAXIMUM_COLOR_WEIGHT = 6;
// Leave space below zero weight on the ramp so a kept row with zero weight has a visible color.
const COLOR_RANGE = [-1.5, Math.log2(1 + COLOR_WEIGHT_SCALE * MAXIMUM_COLOR_WEIGHT)] as const;

export default defineOperationRun({
  parameters,
  caption: `North-up synthetic survey. Color shows the summed blending weight of kept splats in
pixel units on a logarithmic scale. Muted dots mark scene centres.
The arrow points along the camera view.`,
  createInputs: ({aspect}) => ({
    data: createSplatSceneData(aspect),
    size: getSplatImageSize(aspect, CAMERA_IMAGE_ROWS),
    orbit: {...SPLAT_DEFAULT_ORBIT} as SplatOrbit
  }),
  build(builder, inputs) {
    const {data, size} = inputs;
    const scene = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene: scene.scene,
      cameraKind: 'perspective',
      pairsPerRow: 8,
      ...size
    });
    const settings = builder.upload(
      'contribution-settings',
      'float32',
      getGPUSplatContributionParameterValues()
    );
    const weights = builder.allocate('weights', 'float32', data.count);
    const mask = builder.allocate('keep-mask', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'contribution', ['keptCount', 'candidateOverflow']);
    builder.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene: scene.scene,
        parameters: settings.view,
        output: {
          weights: weights.view,
          mask: mask.view,
          pixelCounts: builder.allocate('pixel-counts', 'uint32', data.count).view,
          maximumWeights: builder.allocate('maximum-weights', 'float32', data.count).view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        allPoints: addSplatMapPoints(builder, 'all-points', data, scene.positions),
        keptPoints: addSplatMapPoints(builder, 'kept-points', data, scene.positions, mask)
          .positions,
        // The dot renderer takes log2 of this input for its color ramp.
        colorValues: addSplatMaskedRaster(builder, 'weight-colors', weights, mask, {
          scale: COLOR_WEIGHT_SCALE,
          offset: 1
        }),
        ...status.buffers
      },
      update: ({minimumWeight, minimumMaximumWeight}) => {
        frame.writeCamera(getSplatOrbitCamera(data, size, inputs.orbit));
        settings.write(
          getGPUSplatContributionParameterValues({minimumWeight, minimumMaximumWeight})
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'fly the camera',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const bearing = Math.round(
        SPLAT_DEFAULT_ORBIT.bearing + (pointer.unitX - 0.5) * BEARING_SPAN
      );
      const elevation = Math.round(
        SPLAT_DEFAULT_ORBIT.elevation + (0.5 - pointer.unitY) * ELEVATION_SPAN
      );
      const rerun = bearing !== inputs.orbit.bearing || elevation !== inputs.orbit.elevation;
      if (rerun) inputs.orbit = {bearing, elevation};
      const keptCount = peek(outputs.keptCount)?.[0]?.toLocaleString('en-US') ?? '…';
      const overflow = peek(outputs.candidateOverflow)?.[0];
      const status = overflow ? ' (overflow)' : '';
      const sumThreshold = `minimumWeight ${values.minimumWeight.toFixed(2)} px`;
      const minimumMaximumWeight = values.minimumMaximumWeight;
      const peak =
        minimumMaximumWeight > 0
          ? ` · minimumMaximumWeight ${minimumMaximumWeight.toFixed(2)}`
          : '';
      const camera = `${bearing}°/${elevation}° bearing/elevation`;
      return {
        rerun,
        glyphs: getCameraGlyphs(inputs.data, inputs.orbit),
        readout: `kept ${keptCount}${status} · ${camera}${peak} · ${sumThreshold}`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.allPoints.positions,
      values: outputs.allPoints.elevations,
      range: [0, 450],
      radius: 1.8,
      alpha: 0.7
    },
    {
      layer: 'dots',
      positions: outputs.keptPoints,
      values: outputs.colorValues,
      range: COLOR_RANGE,
      logarithmic: true,
      radius: 2.5
    },
    {
      layer: 'text',
      ...createLegend({
        title: 'Summed weight (px)',
        entries: [0, 0.5, 2, MAXIMUM_COLOR_WEIGHT].map(weight => ({
          label: weight === MAXIMUM_COLOR_WEIGHT ? `${weight}+` : String(weight),
          swatch: getWeightSwatch(theme.ramp, weight)
        }))
      })
    }
  ]
});

/** Sample the same sequential ramp used by the dot renderer, in original weight units. */
function getWeightSwatch(ramp: readonly Color[], weight: number): Color {
  const [start, end] = COLOR_RANGE;
  const stops = ramp.length - 1;
  const position = (Math.log2(1 + COLOR_WEIGHT_SCALE * weight) - start) / (end - start);
  const stop = Math.min(Math.floor(position * stops), stops - 1);
  const fraction = position * stops - stop;
  const first = ramp[stop];
  const next = ramp[stop + 1];
  return [
    first[0] + (next[0] - first[0]) * fraction,
    first[1] + (next[1] - first[1]) * fraction,
    first[2] + (next[2] - first[2]) * fraction
  ];
}

/** Pin an off-map camera to the margin on its sight line, leaving room for the hover hint. */
function getCameraGlyphs(data: SplatSceneData, orbit: SplatOrbit): RunGlyph[] {
  const bearing = (orbit.bearing * Math.PI) / 180;
  const east = Math.sin(bearing);
  const north = Math.cos(bearing);
  const horizontal = getSplatOrbitDistance(data) * Math.cos((orbit.elevation * Math.PI) / 180);
  const distance = Math.min(
    horizontal,
    (data.extent.halfEast * 0.92) / Math.abs(east),
    (data.extent.halfNorth * (north < 0 ? 0.72 : 0.88)) / Math.abs(north)
  );
  const at = getWorldOfMap(data, east * distance, north * distance);
  const tipDistance = Math.max(0, distance - 145);
  const to = getWorldOfMap(data, east * tipDistance, north * tipDistance);
  return [
    {shape: 'dot', at},
    {shape: 'arrow', from: at, to}
  ];
}
