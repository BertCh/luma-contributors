// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MobileSAMProgram, MobileSAMTensor} from '../segment-anything/mobile-sam-program';

/** The first half of the channels encodes y, and the second half encodes x. */
export function getSAMVideoSpatialPosition(side: number, width: number) {
  return /* wgsl */ `
    fn sinePosition(row: u32, channel: u32) -> f32 {
      let axisPosition = select(row / ${side}u, row % ${side}u, channel >= ${width / 2}u);
      let frequency = channel % ${width / 2}u;
      let phase = f32(axisPosition + 1u) * 6.283185307179586 /
        (${side}.000001 * pow(10000.0, f32(frequency / 2u) * ${4 / width}));
      return select(sin(phase), cos(phase), frequency % 2u == 1u);
    }
  `;
}

/** Rotates interleaved x then y pairs, repeating over spatial planes and copying the pointer suffix. */
export function rotateSAMVideoSpatialRows(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  side: number,
  width: number,
  spatialRows: number
) {
  const destination = program.allocate(name, source.length, 'float32');
  program.kernel(
    name,
    {source},
    {destination},
    source.length,
    /* wgsl */ `
    let row = index / ${width}u;
    if (row >= ${spatialRows}u) {
      destination[destinationOffset + index] = source[sourceOffset + index];
      return;
    }
    let pixel = row % ${side ** 2}u;
    let channel = index % ${width}u;
    let pair = channel / 2u;
    let axis = select(pixel % ${side}u, pixel / ${side}u, pair >= ${width / 4}u);
    let phase = f32(axis) / pow(10000.0, f32(pair % ${width / 4}u) * ${4 / width});
    let first = sourceOffset + row * ${width}u + pair * 2u;
    let real = source[first];
    let imaginary = source[first + 1u];
    destination[destinationOffset + index] = select(
      real * cos(phase) - imaginary * sin(phase),
      imaginary * cos(phase) + real * sin(phase),
      channel % 2u == 1u
    );
  `
  );
  return destination;
}
