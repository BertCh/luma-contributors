// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel} from './display';

/** Converts section RGB with occupancy in alpha to the image layer's premultiplied format. */
export function addSectionImage(
  builder: RunBuilder,
  colors: RunBuffer<'float32x4'>
): RunBuffer<'float32x4'> {
  const image = builder.allocate('section-image', 'float32x4', colors.length);
  addSplatDisplayKernel(builder, {
    id: 'section-premultiply',
    count: colors.length,
    bindings: {
      colors: {buffer: colors, type: 'f32', access: 'read'},
      image: {buffer: image, type: 'f32', access: 'read_write'}
    },
    body: `let source = colorsOffset + 4u * index;
let destination = imageOffset + 4u * index;
let opacity = colors[source + 3u];
image[destination] = colors[source] * opacity;
image[destination + 1u] = colors[source + 1u] * opacity;
image[destination + 2u] = colors[source + 2u] * opacity;
image[destination + 3u] = opacity;`
  });
  return image;
}

export const SECTION_PROBE_HEADER_LENGTH = 4;

/** Copies density and its source camera, thresholds and loss flag in the same readback buffer. */
export function addSectionProbe(
  builder: RunBuilder,
  density: RunBuffer<'float32'>,
  camera: RunBuffer<'float32'>,
  settings: RunBuffer<'float32'>,
  candidateOverflow: RunBuffer<'uint32'>
): RunBuffer<'float32'> {
  const probe = builder.allocate(
    'section-probe',
    'float32',
    SECTION_PROBE_HEADER_LENGTH + density.length
  );
  addSplatDisplayKernel(builder, {
    id: 'section-probe-copy',
    count: density.length,
    bindings: {
      density: {buffer: density, type: 'f32', access: 'read'},
      camera: {buffer: camera, type: 'f32', access: 'read'},
      settings: {buffer: settings, type: 'f32', access: 'read'},
      candidateOverflow: {buffer: candidateOverflow, type: 'u32', access: 'read'},
      probe: {buffer: probe, type: 'f32', access: 'read_write'}
    },
    body: `if (index == 0u) {
  // Eastward columns and downward rows give a north-facing normal.
  probe[probeOffset] = -camera[cameraOffset + 14u];
  probe[probeOffset + 1u] = settings[settingsOffset];
  probe[probeOffset + 2u] = settings[settingsOffset + 1u];
  probe[probeOffset + 3u] = f32(candidateOverflow[candidateOverflowOffset]);
}
probe[probeOffset + ${SECTION_PROBE_HEADER_LENGTH}u + index] = density[densityOffset + index];`
  });
  return probe;
}
