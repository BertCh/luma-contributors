// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_CHANGE_CLASS_GAIN,
  GPU_SPLAT_CHANGE_CLASS_LOSS,
  GPUSplatDepthVariance,
  GPUSplatToDSM,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel, DISPLAY_NO_DATA} from './display';
import {addSplatFrame, allocateSplatStatus, getSplatMapCamera, uploadSplatScene} from './graph';
import type {SplatSceneData} from './scene';

/** A 32 m slump west of centre and a 26 m embankment to the north-east. */
export function createLaterSurvey(data: SplatSceneData): SplatSceneData {
  const positions = data.positions.slice();
  for (let row = 0; row < data.count; row++) {
    const east = positions[row * 3];
    const north = positions[row * 3 + 1];
    const slump = getPatchWeight(Math.hypot((east + 153) / 115, (north + 42) / 90));
    const bank = getPatchWeight(Math.hypot((east - 132) / 115, (north - 191) / 85));
    positions[row * 3 + 2] += 26 * bank - 32 * slump;
  }
  return {...data, positions};
}

function getPatchWeight(radius: number): number {
  // A flat interior with a smooth taper back to the original terrain.
  const taper = Math.max(0, Math.min(1, (1 - radius) / 0.6));
  return taper * taper * (3 - 2 * taper);
}

/** Render an epoch and its depth dispersion with matching vertical samples and walk settings. */
export function addChangeSurvey(
  builder: RunBuilder,
  id: string,
  data: SplatSceneData,
  grid: GPUSplatRasterGrid
) {
  const {scene} = uploadSplatScene(builder, data, id);
  const width = grid.width;
  const height = grid.height;
  const cellCount = width * height;
  // On the 10 m grid the support radius is at most three pixels, so at most four tiles.
  const frame = addSplatFrame(builder, {
    id: `${id}-frame`,
    scene,
    cameraKind: 'orthographic',
    width,
    height,
    pairsPerRow: 4
  });
  frame.writeCamera(getSplatMapCamera(data, grid));

  const elevations = builder.allocate(`${id}-elevations`, 'float32', cellCount);
  const validity = builder.allocate(`${id}-validity`, 'uint32', cellCount);
  const surfaceStatus = allocateSplatStatus(builder, `${id}-dsm`, [
    'validCount',
    'candidateOverflow'
  ]);
  const splatDepth = 'ray-maximum' as const;
  builder.graph.add(
    new GPUSplatToDSM({
      id: `${id}-dsm`,
      frame: frame.port,
      scene,
      splatDepth,
      output: {elevations: elevations.view, validity: validity.view, status: surfaceStatus.views}
    })
  );

  const variance = builder.allocate(`${id}-variance`, 'float32', cellCount);
  const varianceValidity = builder.allocate(`${id}-variance-validity`, 'uint32', cellCount);
  const varianceStatus = allocateSplatStatus(builder, `${id}-variance`, [
    'ambiguousCount',
    'candidateOverflow'
  ]);
  const dispersion = new GPUSplatDepthVariance({
    id: `${id}-variance`,
    frame: frame.port,
    scene,
    splatDepth,
    depthKind: 'z',
    output: {variance: variance.view, validity: varianceValidity.view, status: varianceStatus.views}
  });
  builder.graph.add(dispersion);

  return {
    elevations,
    validity,
    epoch: {
      surface: elevations.view,
      validity: validity.view,
      surfaceStatus: surfaceStatus.views,
      splatDepth,
      varianceRaster: dispersion.port
    }
  };
}

/** Keep the operation's numeric gains and losses, leaving all other classes transparent. */
export function addChangeDisplay(
  builder: RunBuilder,
  difference: RunBuffer<'float32'>,
  changeClass: RunBuffer<'uint32'>
) {
  const display = builder.allocate('change-display', 'float32', difference.length);
  addSplatDisplayKernel(builder, {
    id: 'change-display-mask',
    count: difference.length,
    bindings: {
      difference: {buffer: difference, type: 'f32', access: 'read'},
      classes: {buffer: changeClass, type: 'u32', access: 'read'},
      display: {buffer: display, type: 'f32', access: 'read_write'}
    },
    body: `let cellClass = classes[classesOffset + index];
var value = ${DISPLAY_NO_DATA};
if (cellClass == ${GPU_SPLAT_CHANGE_CLASS_GAIN}u || cellClass == ${GPU_SPLAT_CHANGE_CLASS_LOSS}u) {
  value = difference[differenceOffset + index];
}
display[displayOffset + index] = value;`
  });
  return display;
}
