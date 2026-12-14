// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterMaskPolygonsOutput} from '../../../src/raster-analysis/mask-polygons/index';
import {computeContourBoxplot, type ContourScene} from './contour-boxplot-oracle';

type TestFormat = 'uint32' | 'float32' | 'float32x2';

export const SOURCE_BANDS = [
  'median',
  'centralLower',
  'centralUpper',
  'nonOutlierLower',
  'nonOutlierUpper'
] as const;

export const VECTOR_BANDS = [...SOURCE_BANDS, 'centralRegion', 'nonOutlierEnvelope'] as const;

export function createPolygonDestination(
  view: <Format extends TestFormat>(format: Format, length: number) => GraphDataView<Format>,
  polygonCapacity: number,
  ringCapacity: number,
  vertexCapacity: number
): GPURasterMaskPolygonsOutput {
  const scalar = () => view('uint32', 1);
  return {
    positions: view('float32x2', vertexCapacity),
    ringOffsets: view('uint32', ringCapacity + 1),
    polygonOffsets: view('uint32', polygonCapacity + 1),
    polygonClassValue: view('uint32', polygonCapacity),
    polygonArea: view('float32', polygonCapacity),
    sourceFeatureRows: view('uint32', polygonCapacity),
    status: {
      count: scalar(),
      requiredCount: scalar(),
      ringCount: scalar(),
      requiredRingCount: scalar(),
      vertexCount: scalar(),
      requiredVertexCount: scalar(),
      overflow: scalar(),
      complete: scalar()
    }
  };
}

export function vectorScene(): ContourScene {
  // A 3 × 3 ring and five cells added in order. The third and fourth additions touch diagonally.
  const ring = [10, 11, 12, 19, 21, 28, 29, 30];
  const additions = [22, 23, 8, 16, 24];
  return {
    width: 9,
    height: 6,
    members: Array.from({length: 6}, (_, member) => {
      const values = new Float32Array(54);
      for (const cell of [...ring, ...additions.slice(0, member)]) values[cell] = 1;
      const validity = member === 5 ? new Uint32Array(54).fill(7) : undefined;
      if (validity) validity[0] = 0;
      return {values, validity};
    })
  };
}

export function nonNestedVectorScene(): ContourScene {
  // The two incomparable regions are first, followed by their intersection and union.
  // Each member is contained by exactly one of its three pairs of other members.
  return {
    width: 3,
    height: 1,
    members: [
      {values: Float32Array.of(1, 1, 0)},
      {values: Float32Array.of(0, 1, 1)},
      {values: Float32Array.of(0, 1, 0)},
      {values: Float32Array.of(1, 1, 1)}
    ]
  };
}

export function computeVectorMasks(boxplot: ReturnType<typeof computeContourBoxplot>) {
  const difference = (lower: readonly number[], upper: readonly number[]) =>
    upper.map((value, cell) => Number(value === 1 && lower[cell] === 0));
  return {
    ...boxplot,
    centralRegion: difference(boxplot.centralLower, boxplot.centralUpper),
    nonOutlierEnvelope: difference(boxplot.nonOutlierLower, boxplot.nonOutlierUpper)
  };
}

export type PolygonPrefix = {
  positions: readonly number[];
  ringOffsets: readonly number[];
  polygonOffsets: readonly number[];
};

/** Independent point-in-polygon oracle. Offsets contain only the live prefix and its terminal. */
export function rasterizePolygonCenters(
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number],
  {positions, ringOffsets, polygonOffsets}: PolygonPrefix
): number[] {
  const [columnX, rowX, translationX, columnY, rowY, translationY] = grid.affine;
  const sampleOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  return Array.from({length: grid.width * grid.height}, (_, cell) => {
    const column = (cell % grid.width) + sampleOffset;
    const row = Math.floor(cell / grid.width) + sampleOffset;
    const x = translationX - localOrigin[0] + columnX * column + rowX * row;
    const y = translationY - localOrigin[1] + columnY * column + rowY * row;
    let covered = false;
    for (let polygon = 0; polygon < polygonOffsets.length - 1; polygon++) {
      let inside = false;
      for (let ring = polygonOffsets[polygon]; ring < polygonOffsets[polygon + 1]; ring++) {
        for (let vertex = ringOffsets[ring]; vertex + 1 < ringOffsets[ring + 1]; vertex++) {
          const firstX = positions[2 * vertex];
          const firstY = positions[2 * vertex + 1];
          const secondX = positions[2 * vertex + 2];
          const secondY = positions[2 * vertex + 3];
          if (firstY > y !== secondY > y) {
            const crossingX = firstX + ((y - firstY) * (secondX - firstX)) / (secondY - firstY);
            if (x < crossingX) inside = !inside;
          }
        }
      }
      covered ||= inside;
    }
    return Number(covered);
  });
}

/** Four-connected component cells from an independent queue traversal, in start-row order. */
export function getMaskComponents(grid: GPURasterMetadata, mask: readonly number[]): number[][] {
  const {width, height} = grid;
  const seen = new Set<number>();
  const components: number[][] = [];
  for (const [cell, occupied] of mask.entries()) {
    if (!occupied || seen.has(cell)) continue;
    const queue = [cell];
    components.push(queue);
    seen.add(cell);
    for (let cursor = 0; cursor < queue.length; cursor++) {
      const current = queue[cursor];
      const column = current % width;
      const row = Math.floor(current / width);
      for (const neighbor of [
        column > 0 ? current - 1 : -1,
        column + 1 < width ? current + 1 : -1,
        row > 0 ? current - width : -1,
        row + 1 < height ? current + width : -1
      ]) {
        if (!mask[neighbor] || seen.has(neighbor)) continue;
        seen.add(neighbor);
        queue.push(neighbor);
      }
    }
  }
  return components;
}
