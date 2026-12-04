// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {decodeNeuralGlobeReference} from './neural-globe-reference';

type EncodedSlice = Parameters<typeof decodeNeuralGlobeReference>[0];

/** A bias-only wire fixture with independently chosen magnitudes and one optional missing cell. */
export function makeNeuralGlobeBiasSlice(west: number, east: number, missingCell?: number) {
  const packed = new DataView(new ArrayBuffer(24));
  for (const [tile, bias] of [west, east].entries()) {
    packed.setFloat32(tile * 12, Math.abs(bias), true);
    packed.setInt8(tile * 12 + 10, Math.sign(bias) * 127);
  }
  const validity = new Uint32Array(36).fill(0xffffffff);
  if (missingCell !== undefined) {
    validity[Math.floor(missingCell / 32)] &= ~(1 << (missingCell % 32));
  }
  return {models: new Uint32Array(packed.buffer), validity};
}

/** Independently evaluate each packed model and then apply the codec's time convention. */
export function decodeNeuralGlobePlaybackReference(
  lower: EncodedSlice,
  upper: EncodedSlice,
  upperShare: number,
  longitude: number,
  latitude: number
): number {
  if (upperShare === 0) return decodeNeuralGlobeReference(lower, longitude, latitude);
  if (upperShare === 1) return decodeNeuralGlobeReference(upper, longitude, latitude);
  const first = decodeNeuralGlobeReference(lower, longitude, latitude);
  const second = decodeNeuralGlobeReference(upper, longitude, latitude);
  return first + upperShare * (second - first);
}

export function getNeuralGlobePlaybackSourceReference(
  column: number,
  row: number,
  position: number
): number {
  const longitudeAngle = (Math.PI * (2 * column + 1)) / 48;
  const latitudeAngle = (Math.PI * (2 * row + 1)) / 24;
  return Math.fround(
    0.48 * Math.sin(longitudeAngle - (Math.PI * position) / 12) +
      0.3 * Math.cos(latitudeAngle) +
      0.14 * Math.cos(longitudeAngle + latitudeAngle - (Math.PI * position) / 24)
  );
}
