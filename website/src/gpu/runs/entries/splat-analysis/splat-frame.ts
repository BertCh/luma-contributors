// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatFrame on the synthetic mountain scene: every Gaussian is projected through a
// perspective camera and listed, front to back, in each image tile its support can reach. The
// picture is the frame's own output: the length of every tile list (from `port.tileOffsets`) and
// the projected centres (words 0 and 1 of `port.records`; a culled row has radius zero). The
// camera numbers are per-frame, so the pointer flies the camera without a rebuild.

import {
  GPU_SPLAT_FRAME_RECORD_RADIUS,
  GPU_SPLAT_FRAME_RECORD_STRIDE
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {clamp} from '../../interaction';
import {addSplatDisplayKernel, DISPLAY_NO_DATA, formatFloat, getSplatPixel} from './_lib/display';
import {
  addSplatFrame,
  getSplatImageSize,
  getSplatOrbitCamera,
  SPLAT_DEFAULT_ORBIT,
  uploadSplatScene,
  type SplatRunFrame
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {parameters} from './splat-frame.parameters';

const TILE_SIZES = [8, 16, 32] as const;
const BEARING_SPAN = 150;
const ELEVATION_SPAN = 36;

type Outputs = {
  tileCounts: RunBuffer<'float32'>;
  centres: RunBuffer<'float32x2'>;
  centreDepths: RunBuffer<'float32'>;
  frame: SplatRunFrame;
};

export default defineOperationRun({
  parameters,
  caption:
    'Splats a camera can see, as the frame lists them: the number of candidates in each image tile, and every projected centre. Synthetic mountain scene.',
  createInputs: ({aspect, world}) => ({
    data: createSplatSceneData(aspect),
    size: getSplatImageSize(aspect),
    world,
    orbit: {...SPLAT_DEFAULT_ORBIT} as {bearing: number; elevation: number}
  }),
  build(builder, inputs, values) {
    const {data, size, world} = inputs;
    const scene = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene: scene.scene,
      cameraKind: 'perspective',
      ...size,
      tileSize: TILE_SIZES[values.tileSize] ?? 8
    });
    const tileCount = frame.tileColumns * frame.tileRows;

    // Display: list length per tile, and each kept row's projected centre in drawing coordinates.
    const tileCounts = builder.allocate('tile-counts', 'float32', tileCount);
    addSplatDisplayKernel(builder, {
      id: 'tile-count-display',
      count: tileCount,
      bindings: {
        offsets: {buffer: frame.tileOffsets, type: 'u32', access: 'read'},
        counts: {buffer: tileCounts, type: 'f32', access: 'read_write'}
      },
      body: `counts[countsOffset + index] = f32(offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index]);`
    });
    const centres = builder.allocate('centres', 'float32x2', data.count);
    const centreDepths = builder.allocate('centre-depths', 'float32', data.count);
    addSplatDisplayKernel(builder, {
      id: 'centre-display',
      count: data.count,
      bindings: {
        records: {buffer: frame.records, type: 'f32', access: 'read'},
        centres: {buffer: centres, type: 'f32', access: 'read_write'},
        depths: {buffer: centreDepths, type: 'f32', access: 'read_write'}
      },
      body: `let record = recordsOffset + index * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u;
var place = vec2f(${DISPLAY_NO_DATA});
var depth = ${DISPLAY_NO_DATA};
if (records[record + ${GPU_SPLAT_FRAME_RECORD_RADIUS}u] > 0.0) {
  place = vec2f(
    records[record] / ${formatFloat(size.width)} * ${formatFloat(world.width)},
    (1.0 - records[record + 1u] / ${formatFloat(size.height)}) * ${formatFloat(world.height)}
  );
  depth = records[record + 2u];
}
centres[centresOffset + index * 2u] = place.x;
centres[centresOffset + index * 2u + 1u] = place.y;
depths[depthsOffset + index] = depth;`
    });

    const outputs: Outputs = {tileCounts, centres, centreDepths, frame};
    return {
      outputs,
      update: current => {
        frame.writeCamera(getSplatOrbitCamera(data, size, inputs.orbit));
        frame.writeSettings({
          supportSigma: current.supportSigma,
          lowPassVariance: current.lowPassVariance
        });
      }
    };
  },
  rebuildOn: ['tileSize'],
  // The pointer flies the camera: across for the bearing, up and down for the height above the
  // horizon. The readout is the frame's own status.
  interaction: {
    kind: 'aim',
    hint: 'fly the camera',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      inputs.orbit = {
        bearing: SPLAT_DEFAULT_ORBIT.bearing + (pointer.unitX - 0.5) * BEARING_SPAN,
        elevation: clamp(
          SPLAT_DEFAULT_ORBIT.elevation + (0.5 - pointer.unitY) * ELEVATION_SPAN,
          6,
          60
        )
      };
      const frame = outputs.frame;
      const count = peek(frame.status.count)?.[0];
      const overflow = peek(frame.status.overflow)?.[0];
      const precisionCullCount = peek(frame.status.precisionCullCount)?.[0];
      const tile = getSplatPixel(
        {width: frame.tileColumns, height: frame.tileRows},
        world,
        pointer.x,
        pointer.y
      );
      const candidates = peek(outputs.tileCounts)?.[tile.index];
      const bearing = ((Math.round(inputs.orbit.bearing) % 360) + 360) % 360;
      return {
        rerun: true,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `${candidates === undefined ? '…' : candidates} in this tile · ${
          count === undefined ? '…' : count.toLocaleString('en-US')
        } pairs${overflow ? ' (pair capacity exceeded)' : ''}${precisionCullCount ? ` · ${precisionCullCount} projection precision culls` : ''} · bearing ${bearing}°`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'raster',
      values: outputs.tileCounts,
      columns: outputs.frame.tileColumns,
      rows: outputs.frame.tileRows,
      range: [0, 640],
      alpha: 0.8
    },
    {
      layer: 'dots',
      positions: outputs.centres,
      radius: 1.2,
      color: [...theme.ink, 0.5]
    }
  ]
});
