// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';

/** Packed longitude/latitude pairs and exclusive end offsets, one row per feature.
 * Keep geometry immutable and replace the dataset when its geometry changes.
 */
export type PolygonDataset = {
  count: number;
  vertices: Float32Array;
  ringOffsets: Uint32Array;
  polygonOffsets: Uint32Array;
  featureOffsets: Uint32Array;
  columns: Readonly<Record<string, Float32Array>>;
};

const validatedPolygonDatasets = new WeakSet<PolygonDataset>();

/** Check the bounds of every nested range once per geometry identity. */
export function validatePolygonDataset(data: PolygonDataset): void {
  if (validatedPolygonDatasets.has(data)) return;
  const {count, vertices, ringOffsets, polygonOffsets, featureOffsets} = data;
  if (!Number.isSafeInteger(count) || count < 0 || featureOffsets.length !== count + 1) {
    throw new Error('Polygon dataset count must be a nonnegative integer matching featureOffsets');
  }
  if (vertices.length % 2 !== 0) throw new Error('Polygon dataset requires packed vertex pairs');

  function validateOffsets(offsets: Uint32Array, end: number, name: string) {
    if (offsets[0] !== 0 || offsets.at(-1) !== end) {
      throw new Error(`Polygon dataset ${name} must start at 0 and end at ${end}`);
    }
    for (let index = 1; index < offsets.length; index++) {
      if (offsets[index] < offsets[index - 1] || offsets[index] > end) {
        throw new Error(`Polygon dataset ${name} must be nondecreasing and bounded by ${end}`);
      }
    }
  }

  validateOffsets(featureOffsets, polygonOffsets.length - 1, 'featureOffsets');
  validateOffsets(polygonOffsets, ringOffsets.length - 1, 'polygonOffsets');
  validateOffsets(ringOffsets, vertices.length / 2, 'ringOffsets');
  validatedPolygonDatasets.add(data);
}

export type Criterion = 'queen' | 'rook';
/**
 * One packed float32 per feature. A GPU column starts at byte zero, requires STORAGE usage and
 * stays owned by its producer. Keep it alive and unchanged while the result is displayed.
 */
export type MoranInput = Float32Array | Buffer;

export type MoranRow = {
  localI: number;
  spatialLag: number;
  quadrant: number;
  pValue: number;
  adjustedPValue: number;
  neighborCount: number;
};

/** Borrowed WebGPU buffers. Numeric columns use float32 except quadrants and neighborCounts. */
export type MoranResult = {
  engine?: 'WebGPU';
  count: number;
  /** Number of rows with a defined p-value. Local I can be defined for additional rows. */
  testedRowCount: number;
  values: Buffer;
  /** Corrected centered observations, when supplied by the producer. Covered by retain(). */
  centeredValues?: Buffer;
  localI: Buffer;
  spatialLag: Buffer;
  quadrants: Buffer;
  pValues: Buffer;
  adjustedPValues: Buffer;
  neighborCounts: Buffer;
  globalStatistics: Buffer;
  offsets: Buffer;
  neighbors: Buffer;
  /** Keep session storage alive until the returned release callback runs. Contents remain mutable. */
  retain(): () => void;
  readRow(index: number): Promise<MoranRow>;
  readNeighbors(index: number): Promise<Uint32Array>;
};

export type MoranSession = {
  run(values: MoranInput): Promise<MoranResult>;
  destroy(): void;
};

export type MoranViewProps = {
  result: MoranResult;
  significance?: number;
  correction?: 'none' | 'benjamini-hochberg';
  selected?: number | null;
  onSelect?: (index: number | null) => void;
};
