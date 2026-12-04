// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type Position = readonly [number, number];

export function toWorld(grid: GPURasterMetadata, [column, row]: Position): Position {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  return [
    originX + columnX * (column + shift) + rowX * (row + shift),
    originY + columnY * (column + shift) + rowY * (row + shift)
  ];
}

function toPixel(grid: GPURasterMetadata, [x, y]: Position): Position {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const shift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
  return [
    ((x - originX) * rowY - (y - originY) * rowX) / determinant + shift,
    ((y - originY) * columnX - (x - originX) * columnY) / determinant + shift
  ];
}

function polygonArea(vertices: readonly Position[]): number {
  let doubleArea = 0;
  for (const [index, [x, y]] of vertices.entries()) {
    const following = vertices[(index + 1) % vertices.length];
    doubleArea += x * following[1] - y * following[0];
  }
  return Math.abs(doubleArea) / 2;
}

function clip(
  vertices: readonly Position[],
  axis: 0 | 1,
  boundary: number,
  direction: -1 | 1
): Position[] {
  const result: Position[] = [];
  for (const [index, end] of vertices.entries()) {
    const start = vertices[(index + vertices.length - 1) % vertices.length];
    const startInside = direction * (start[axis] - boundary) >= 0;
    const endInside = direction * (end[axis] - boundary) >= 0;
    if (startInside !== endInside) {
      const progress = (boundary - start[axis]) / (end[axis] - start[axis]);
      const crossing: [number, number] = [
        start[0] + progress * (end[0] - start[0]),
        start[1] + progress * (end[1] - start[1])
      ];
      crossing[axis] = boundary;
      result.push(crossing);
    }
    if (endInside) result.push(end);
  }
  return result;
}

/** Independent binary64 clipping of the whole polygon against each pixel rectangle. */
export function aggregatePolygon(
  grid: GPURasterMetadata,
  vertices: readonly Position[],
  values: ArrayLike<number>,
  validity: ArrayLike<number>
) {
  const polygon = vertices.map(vertex => toPixel(grid, vertex));
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const pixelArea = Math.abs(columnX * rowY - rowX * columnY);
  let coveredArea = 0;
  let validArea = 0;
  let weightedSum = 0;
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const columnClip = clip(clip(polygon, 0, column, 1), 0, column + 1, -1);
      const overlapArea =
        polygonArea(clip(clip(columnClip, 1, row, 1), 1, row + 1, -1)) * pixelArea;
      coveredArea += overlapArea;
      const index = row * grid.width + column;
      if (validity[index] && Number.isFinite(values[index])) {
        validArea += overlapArea;
        weightedSum += overlapArea * values[index];
      }
    }
  }
  return {
    cellArea: polygonArea(polygon) * pixelArea,
    coveredArea,
    validArea,
    mean: weightedSum / validArea
  };
}

export function sampleCenter(
  grid: GPURasterMetadata,
  center: Position,
  values: ArrayLike<number>,
  validity: ArrayLike<number>
): number {
  const [column, row] = toPixel(grid, center).map(Math.floor);
  if (!(column >= 0 && column < grid.width && row >= 0 && row < grid.height)) return NaN;
  const index = grid.width * row + column;
  return validity[index] && Number.isFinite(values[index]) ? values[index] : NaN;
}

/** Independent per-center ray crossing oracle, in pixel coordinates for the half-open tie rule. */
export function burnPolygonRows(
  grid: GPURasterMetadata,
  polygons: readonly (readonly Position[])[],
  values: readonly number[],
  mask: readonly number[]
) {
  const pixelPolygons = polygons.map(polygon => polygon.map(position => toPixel(grid, position)));
  const cellRows: number[] = [];
  const cellValues: number[] = [];
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const rowIndex = pixelPolygons.findIndex((polygon, polygonIndex) => {
        if (!mask[polygonIndex] || !Number.isFinite(values[polygonIndex])) return false;
        const centerY = row + 0.5;
        let crossingCount = 0;
        for (const [index, start] of polygon.entries()) {
          const end = polygon[(index + 1) % polygon.length];
          if (start[1] > centerY !== end[1] > centerY) {
            const crossing =
              start[0] + ((centerY - start[1]) * (end[0] - start[0])) / (end[1] - start[1]);
            crossingCount += Number(crossing > column + 0.5);
          }
        }
        return crossingCount % 2 === 1;
      });
      cellRows.push(rowIndex < 0 ? 0xffffffff : rowIndex);
      cellValues.push(rowIndex < 0 ? NaN : values[rowIndex]);
    }
  }
  return {
    cellRows,
    values: cellValues,
    validity: cellValues.map(value => Number(Number.isFinite(value)))
  };
}
