// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export const NEURAL_GLOBE_FRAME_COUNT = 5;
export const NEURAL_GLOBE_PLAYBACK_STEP = 0.05;
export const NEURAL_GLOBE_TILE_SIZE = 24;
export const NEURAL_GLOBE_HALO_SIZE = 3;
export const NEURAL_GLOBE_BOUNDS = [-168, -72, 168, 72] as const;
export const NEURAL_GLOBE_GRID = {
  width: 48,
  height: 24,
  // Area grid. Row zero is on the northern edge, and each cell covers 7° × 6°.
  affine: [7, 0, -168, 0, -6, 72],
  pixelInterpretation: 'area'
} as const satisfies GPURasterMetadata;
export const NEURAL_GLOBE_CELL_COUNT = NEURAL_GLOBE_GRID.width * NEURAL_GLOBE_GRID.height;
export const NEURAL_GLOBE_FIELD_RANGE = [-1, 1] as const;
export const NEURAL_GLOBE_ERROR_RANGE = [0, 0.25] as const;

export type NeuralGlobeOptions = {
  display: 'source' | 'decoded' | 'absoluteError';
  frameIndex: number;
  play: boolean;
};

/** Use the same float32 position for scene selection and the codec's time parameters. */
export function normalizeNeuralGlobePosition(frameIndex: number): number {
  return Number.isFinite(frameIndex)
    ? Math.fround(Math.min(NEURAL_GLOBE_FRAME_COUNT - 1, Math.max(0, frameIndex)))
    : 0;
}

export function formatNeuralGlobePosition(frameIndex: number): string {
  return Number.isInteger(frameIndex) ? String(frameIndex + 1) : (frameIndex + 1).toFixed(2);
}

type NeuralGlobeSampleFields = {
  source: Float32Array;
  decoded: Float32Array;
  validity: Uint32Array;
  absoluteError: Float32Array;
};

/** Analytic source sampled at the geographic cell centers, north to south. */
export function createNeuralGlobeSource(frameIndex: number): Float32Array {
  const {width, affine} = NEURAL_GLOBE_GRID;
  const [columnSize, , west, , rowSize, north] = affine;
  const [, south, east] = NEURAL_GLOBE_BOUNDS;
  const phase = (Math.PI * frameIndex) / 12;
  return Float32Array.from({length: NEURAL_GLOBE_CELL_COUNT}, (_, cell) => {
    const longitude = west + ((cell % width) + 0.5) * columnSize;
    const latitude = north + (Math.floor(cell / width) + 0.5) * rowSize;
    const longitudeAngle = (2 * Math.PI * (longitude - west)) / (east - west);
    const latitudeAngle = (2 * Math.PI * (north - latitude)) / (north - south);
    return (
      0.48 * Math.sin(longitudeAngle - phase) +
      0.3 * Math.cos(latitudeAngle) +
      0.14 * Math.cos(longitudeAngle + latitudeAngle - phase / 2)
    );
  });
}

/** Read the same north-first, nearest-cell sample the raster layer uses. No edge wrapping. */
export function getNeuralGlobeSample(
  fields: NeuralGlobeSampleFields,
  coordinate: readonly [number, number]
) {
  const [longitude, latitude] = coordinate;
  const [west, south, east, north] = NEURAL_GLOBE_BOUNDS;
  if (!(longitude >= west && longitude < east && latitude >= south && latitude < north)) {
    return null;
  }
  const {width, height, affine} = NEURAL_GLOBE_GRID;
  // The subtraction can round a coordinate just inside the footprint onto its far edge.
  const column = Math.min(width - 1, Math.floor((longitude - west) / affine[0]));
  // The renderer indexes from the south edge first, then reverses the row index.
  const rowFromSouth = Math.min(height - 1, Math.floor((latitude - south) / -affine[4]));
  const row = height - 1 - rowFromSouth;
  const cell = row * width + column;
  return {
    center: [west + (column + 0.5) * affine[0], north + (row + 0.5) * affine[4]] as const,
    source: fields.source[cell],
    decoded: fields.validity[cell] ? fields.decoded[cell] : null,
    absoluteError: fields.validity[cell] ? fields.absoluteError[cell] : null
  };
}
