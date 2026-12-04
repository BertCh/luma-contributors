// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Direct float64 decode of the example's public wire representation at geographic cell centers.
 * Work in degrees: one cycle across a 168° tile, one across the 144° latitude span, and their sum.
 */
export function decodeNeuralGlobeReference(
  encoded: {models: Uint32Array; validity: Uint32Array},
  longitude: number,
  latitude: number
): number {
  const column = Math.floor((longitude + 168) / 7);
  const row = Math.floor((72 - latitude) / 6);
  const cell = row * 48 + column;
  if (!(encoded.validity[Math.floor(cell / 32)] & (1 << (cell % 32)))) return NaN;

  const bytes = new DataView(
    encoded.models.buffer,
    encoded.models.byteOffset,
    encoded.models.byteLength
  );
  const latitudePhase = Math.PI * ((72 - latitude) / 72 - 1);
  const evaluateTile = (tileIndex: number, west: number) => {
    // One four-byte magnitude and seven signed bytes, padded to twelve bytes per tile.
    const start = tileIndex * 12;
    const scale = bytes.getFloat32(start, true) / 127;
    const longitudePhase = Math.PI * ((longitude - west) / 84 - 1);
    const diagonalPhase = longitudePhase + latitudePhase;
    return (
      scale *
      (bytes.getInt8(start + 4) * Math.cos(longitudePhase) +
        bytes.getInt8(start + 5) * Math.sin(longitudePhase) +
        bytes.getInt8(start + 6) * Math.cos(latitudePhase) +
        bytes.getInt8(start + 7) * Math.sin(latitudePhase) +
        bytes.getInt8(start + 8) * Math.cos(diagonalPhase) +
        bytes.getInt8(start + 9) * Math.sin(diagonalPhase) +
        bytes.getInt8(start + 10))
    );
  };
  if (longitude <= -21) return evaluateTile(0, -168);
  if (longitude >= 21) return evaluateTile(1, 0);
  const easternShare = (longitude + 21) / 42;
  return (1 - easternShare) * evaluateTile(0, -168) + easternShare * evaluateTile(1, 0);
}
