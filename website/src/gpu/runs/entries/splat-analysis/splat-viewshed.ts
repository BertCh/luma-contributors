// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Aim a perspective camera from the summit station. The north-up map colours terrain targets
// by the visibility codes GPUSplatViewshed writes for that camera.

import {
  getGPUSplatViewshedParameterValues,
  GPUSplatViewshed
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatFrame, allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {
  addViewshedReadout,
  createViewshedInputs,
  getViewshedAimPoint,
  getViewshedCamera,
  VIEWSHED_FRAME_SIZE,
  VIEWSHED_HALF_WEDGE,
  VIEWSHED_PAIRS_PER_ROW,
  VIEWSHED_READOUT,
  VIEWSHED_REST_BEARING,
  VIEWSHED_TILE_SIZE,
  VIEWSHED_WALK_CAP
} from './_lib/splat-viewshed-support';
import {parameters} from './splat-viewshed.parameters';

const VISIBLE_COLOR = [0.2, 0.76, 0.59] as const;
const OCCLUDED_COLOR = [0.55, 0.27, 0.47] as const;
const OUTSIDE_COLOR = [0.44, 0.49, 0.55] as const;
const TRUNCATED_COLOR = [0.94, 0.59, 0.19] as const;
const CLASSES = [
  [...VISIBLE_COLOR, 0.66],
  [...OCCLUDED_COLOR, 0.6],
  [...OUTSIDE_COLOR, 0],
  [0.38, 0.38, 0.38, 0.4], // Invalid
  [...TRUNCATED_COLOR, 0.8],
  [0.38, 0.38, 0.38, 0.4] // Inactive
] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic mountain survey. Aim the summit camera at targets 2 m above ground. ' +
    'The lines show the widest extent of the view on the map. Untinted relief is outside ' +
    'the frame. The 32 m near clip excludes the mast below the station. The visible share ' +
    'counts only targets in the frame. ' +
    'A provisional share means some occluders may be missing.',
  createInputs: ({aspect, world}) => createViewshedInputs(aspect, world),
  build(builder, inputs) {
    const {data, targetCount} = inputs;
    const {scene} = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'observer',
      scene,
      cameraKind: 'perspective',
      tileSize: VIEWSHED_TILE_SIZE,
      pairsPerRow: VIEWSHED_PAIRS_PER_ROW,
      ...VIEWSHED_FRAME_SIZE
    });
    // Query exact projected positions without widening splats by a pixel filter.
    frame.writeSettings({lowPassVariance: 0});
    const targets = builder.upload('viewshed-targets', 'float32x3', inputs.targets);
    const relief = builder.upload('ground-relief', 'float32', inputs.relief);
    const settings = builder.upload(
      'viewshed-settings',
      'float32',
      getGPUSplatViewshedParameterValues()
    );
    const transmittance = builder.allocate('transmittance', 'float32', targetCount);
    const targetStatus = builder.allocate('target-status', 'uint32', targetCount);
    const status = allocateSplatStatus(builder, 'viewshed', ['visibleCount', 'candidateOverflow']);
    const submission = builder.allocate('viewshed-submission', 'uint32', 1);
    const submitted = {tag: 0, bearing: -1, visibilityThreshold: 0, depthBias: 0};
    builder.graph.add(
      new GPUSplatViewshed({
        frame: frame.port,
        targets: targets.view,
        parameters: settings.view,
        maximumTileSplats: VIEWSHED_WALK_CAP,
        output: {
          transmittance: transmittance.view,
          targetStatus: targetStatus.view,
          status: status.views
        }
      })
    );
    const readout = addViewshedReadout(builder, frame, targetStatus, status.buffers, submission);
    return {
      outputs: {relief, targetStatus, readout, submitted},
      update: ({visibilityThreshold, depthBias}) => {
        frame.writeCamera(getViewshedCamera(data, inputs.bearing));
        settings.write(getGPUSplatViewshedParameterValues({visibilityThreshold, depthBias}));
        submitted.tag = (submitted.tag + 1) >>> 0;
        submitted.bearing = inputs.bearing;
        submitted.visibilityThreshold = visibilityThreshold;
        submitted.depthBias = depthBias;
        submission.write(Uint32Array.of(submitted.tag));
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the camera',
    rest: ({inputs, world, toUnit}) =>
      toUnit(getViewshedAimPoint(inputs, world, VIEWSHED_REST_BEARING, 0.5)),
    resolve(pointer, {inputs, outputs, peek, values, world, pixelSize}) {
      const {bearing, station, metresPerWorldX, metresPerWorldY} = inputs;
      const east = pointer.x - station[0];
      const north = pointer.y - station[1];
      const aimedBearing = Math.atan2(east * metresPerWorldX, north * metresPerWorldY);
      const next =
        Math.hypot(east, north) > 4 * pixelSize
          ? (Math.round((aimedBearing * 180) / Math.PI) + 360) % 360
          : bearing;
      inputs.bearing = next;
      const {submitted} = outputs;
      const snapshot = peek(outputs.readout);
      const words = VIEWSHED_READOUT;
      const current =
        snapshot?.[words.submission] === submitted.tag &&
        submitted.bearing === next &&
        submitted.visibilityThreshold === values.visibilityThreshold &&
        submitted.depthBias === values.depthBias
          ? snapshot
          : null;
      let result = 'Awaiting visibility';
      let provisional = '';
      let lossReason = '';
      if (current) {
        const inFrame = current[words.inFrame];
        result = inFrame
          ? `${((100 * current[words.visible]) / inFrame).toFixed(0)}% visible`
          : 'No targets in view';
        if (
          current[words.frameOverflow] ||
          current[words.precisionCullCount] ||
          current[words.candidateOverflow]
        ) {
          provisional = ' (provisional)';
          if (current[words.frameOverflow]) lossReason += ' · frame pair overflow';
          if (current[words.precisionCullCount]) lossReason += ' · projection precision loss';
          if (!lossReason) lossReason = ' · tile overflow';
        }
      }
      return {
        rerun: next !== bearing,
        glyphs: [
          {
            shape: 'line',
            from: station,
            to: getViewshedAimPoint(inputs, world, next - VIEWSHED_HALF_WEDGE)
          },
          {
            shape: 'line',
            from: station,
            to: getViewshedAimPoint(inputs, world, next + VIEWSHED_HALF_WEDGE)
          },
          {shape: 'dot', at: station}
        ],
        focus: current?.[words.truncated] ?? 0,
        readout: `${next}° · ${result}${provisional}${lossReason}`
      };
    }
  },
  draw: ({inputs: {grid, reliefSize, reliefCellSize}, outputs, interaction}) => [
    {
      layer: 'raster',
      values: outputs.relief,
      columns: reliefSize.width,
      rows: reliefSize.height,
      range: [0, 250],
      context: true,
      alpha: 1,
      smoothing: true,
      hillshade: 0.88,
      elevation: 1.5 / reliefCellSize
    },
    {
      layer: 'raster',
      values: outputs.targetStatus,
      columns: grid.width,
      rows: grid.height,
      categories: CLASSES,
      range: [0, 5]
    },
    {
      layer: 'text',
      ...createLegend({
        entries: [
          {label: 'Visible', swatch: VISIBLE_COLOR},
          {label: 'Occluded', swatch: OCCLUDED_COLOR},
          {label: 'Outside view', swatch: OUTSIDE_COLOR},
          ...(interaction.focus ? [{label: 'Truncated', swatch: TRUNCATED_COLOR}] : [])
        ]
      })
    }
  ]
});
