// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getContourDeterminants} from '../isolines/contour-placement';
import {GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT} from '../mask-polygons/index';
import {validateRasterGrid} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {MOBILE_SAM_MAXIMUM_IMAGE_SIZE, MOBILE_SAM_MAXIMUM_POINTS} from '../segment-anything/index';

export const PROMPT_EXTRACTION_ID = 'prompt-extraction';

type PixelPosition = readonly [column: number, row: number];

export type GPUPromptExtractionPrompt = {
  /** World XY in the raster CRS. Label 1 includes a click and label 0 excludes it. */
  points?: readonly {coordinates: readonly [number, number]; label: 0 | 1}[];
  /** World-axis-aligned bounds [minimumX, minimumY, maximumX, maximumY]. */
  box?: readonly [number, number, number, number];
  /** A finite logit threshold. Foreground is strictly greater than this value (default 0). */
  threshold?: number;
};

/** Shared packed layout for the host writer and the decoder views. */
export function getPromptExtractionParameterLayout(pointCount: number, hasBox: boolean) {
  const coordinateOffset = 1;
  const labelOffset = coordinateOffset + 2 * pointCount;
  const boxOffset = labelOffset + pointCount;
  const approximationOffset = boxOffset + (hasBox ? 4 : 0);
  return {
    coordinateOffset,
    labelOffset,
    boxOffset,
    approximationOffset,
    length: approximationOffset + 1
  };
}

export function validatePromptExtractionShape(id: string, pointCount: number, hasBox: boolean) {
  validateCapacity(id, 'pointCount', pointCount, 0, MOBILE_SAM_MAXIMUM_POINTS);
  validateRequirement(id, typeof hasBox === 'boolean', 'hasBox must be a boolean');
  validateRequirement(id, pointCount > 0 || hasBox, 'pointCount or hasBox must supply a prompt');
}

export function capturePromptExtractionGrid(id: string, input: GPURasterMetadata) {
  validateRequirement(id, Boolean(input), 'grid must be a raster metadata object');
  const fields = captureConstructionFields(input, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(fields.affine) && fields.affine.length === 6,
    'grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(fields);
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(id, 'grid.width', grid.width, 1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE);
  validateCapacity(id, 'grid.height', grid.height, 1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE);
  validateCapacity(
    id,
    'grid cell count',
    cellCount,
    1,
    GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const {determinant} = getContourDeterminants(id, grid);
  return {grid, cellCount, determinant};
}

/** Clips the four-corner prompt rectangle against one raster footprint boundary. */
function clipPromptBoxSide(
  vertices: readonly PixelPosition[],
  axis: 0 | 1,
  boundary: number,
  keepGreater: boolean
): PixelPosition[] {
  const clipped: PixelPosition[] = [];
  let previous = vertices[vertices.length - 1];
  for (const current of vertices) {
    const previousInside = keepGreater ? previous[axis] >= boundary : previous[axis] <= boundary;
    const currentInside = keepGreater ? current[axis] >= boundary : current[axis] <= boundary;
    if (currentInside !== previousInside) {
      const across = axis === 0 ? 1 : 0;
      // Halve each distance before adding so opposite finite coordinates can span the boundary.
      const previousDistance = 0.5 * Math.abs(previous[axis] - boundary);
      const currentDistance = 0.5 * Math.abs(current[axis] - boundary);
      const fraction = previousDistance / (previousDistance + currentDistance);
      const crossing = (1 - fraction) * previous[across] + fraction * current[across];
      clipped.push(axis === 0 ? [boundary, crossing] : [crossing, boundary]);
    }
    if (currentInside) clipped.push(current);
    previous = current;
  }
  return clipped;
}

function getClippedPromptBoxEnvelope(
  id: string,
  corners: readonly PixelPosition[],
  width: number,
  height: number
) {
  let vertices = clipPromptBoxSide(corners, 0, -0.5, true);
  vertices = clipPromptBoxSide(vertices, 0, width - 0.5, false);
  vertices = clipPromptBoxSide(vertices, 1, -0.5, true);
  vertices = clipPromptBoxSide(vertices, 1, height - 0.5, false);
  validateRequirement(
    id,
    vertices.length >= 3 &&
      vertices.every(([column, row]) => Number.isFinite(column) && Number.isFinite(row)),
    'box must intersect the raster footprint with positive area'
  );
  // A triangle fan about the first vertex avoids cancellation from translating a small box.
  const [originColumn, originRow] = vertices[0];
  let twiceArea = 0;
  for (let index = 1; index + 1 < vertices.length; index++) {
    const [firstColumn, firstRow] = vertices[index];
    const [secondColumn, secondRow] = vertices[index + 1];
    twiceArea +=
      (firstColumn - originColumn) * (secondRow - originRow) -
      (firstRow - originRow) * (secondColumn - originColumn);
  }
  validateRequirement(
    id,
    Math.abs(twiceArea) > 0,
    'box must intersect the raster footprint with positive area'
  );
  const columns = vertices.map(([column]) => column);
  const rows = vertices.map(([, row]) => row);
  return [
    Math.min(...columns),
    Math.min(...rows),
    Math.max(...columns),
    Math.max(...rows)
  ] as const;
}

/**
 * Packs world-space prompts for a GPUParameterBuffer with format uint32. Repack and write on a
 * prompt edit. Changing the point count or the presence of a box requires a new decode graph.
 *
 * The inverse affine is evaluated in float64 before coordinates are rounded to float32. Clicks
 * must fall within the half-open pixel footprint. A click between the first center and the
 * top or left edge is sent as coordinate zero on that axis and sets the approximation word. A
 * world-axis-aligned box maps to the envelope of its intersection with the image footprint.
 * Boxes must have positive area in the footprint and positive extent after decoder clipping
 * and rounding. Clamping a box envelope's top or left likewise sets the approximation word.
 * Coordinates are planar in the grid CRS. MobileSAM applies its own image resize and padding.
 */
export function getGPUPromptExtractionParameterValues(
  inputGrid: GPURasterMetadata,
  prompt: GPUPromptExtractionPrompt,
  spatialContext?: GPUSpatialContext
): Uint32Array {
  const id = PROMPT_EXTRACTION_ID;
  resolveGPUSpatialContext(id, spatialContext);
  const {grid, determinant} = capturePromptExtractionGrid(id, inputGrid);
  validateRequirement(id, Boolean(prompt), 'prompt must supply points or a box');
  const {points = [], box, threshold = 0} = prompt;
  validateRequirement(id, Array.isArray(points), 'points must be an array of labelled clicks');
  validatePromptExtractionShape(id, points.length, box !== undefined);
  validateFiniteNumber(id, 'threshold', threshold);
  const {coordinateOffset, labelOffset, boxOffset, approximationOffset, length} =
    getPromptExtractionParameterLayout(points.length, box !== undefined);
  const words = new Uint32Array(length);
  const floats = new Float32Array(words.buffer);
  floats[0] = threshold;

  const {width, height, affine, pixelInterpretation} = grid;
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const sampleShift = pixelInterpretation === 'area' ? 0.5 : 0;
  const toPixelCenter = (worldX: number, worldY: number): readonly [number, number] => {
    const relativeX = worldX - originX;
    const relativeY = worldY - originY;
    // Solve the two affine equations for column and row, then shift to zero-based centers.
    return [
      (rowY * relativeX - rowX * relativeY) / determinant - sampleShift,
      (columnX * relativeY - columnY * relativeX) / determinant - sampleShift
    ];
  };
  for (const [index, point] of points.entries()) {
    const coordinates = point?.coordinates;
    const label = point?.label;
    validateRequirement(
      id,
      coordinates?.length === 2 &&
        Number.isFinite(coordinates[0]) &&
        Number.isFinite(coordinates[1]),
      `points[${index}].coordinates must contain two finite world coordinates`
    );
    validateRequirement(id, label === 0 || label === 1, `points[${index}].label must be 0 or 1`);
    const [column, row] = toPixelCenter(coordinates[0], coordinates[1]);
    validateRequirement(
      id,
      column >= -0.5 && column < width - 0.5 && row >= -0.5 && row < height - 0.5,
      `points[${index}].coordinates must map inside the ${width} by ${height} pixel footprint`
    );
    floats[coordinateOffset + 2 * index] = Math.max(0, column);
    floats[coordinateOffset + 2 * index + 1] = Math.max(0, row);
    words[labelOffset + index] = label;
    if (column < 0 || row < 0) words[approximationOffset] = 1;
  }
  if (box !== undefined) {
    validateRequirement(
      id,
      Array.isArray(box) && box.length === 4 && Array.from(box).every(Number.isFinite),
      'box must contain four finite world bounds'
    );
    const [minimumX, minimumY, maximumX, maximumY] = box;
    validateRequirement(
      id,
      minimumX < maximumX && minimumY < maximumY,
      'box must have increasing world bounds on both axes'
    );
    const corners = [
      toPixelCenter(minimumX, minimumY),
      toPixelCenter(maximumX, minimumY),
      toPixelCenter(maximumX, maximumY),
      toPixelCenter(minimumX, maximumY)
    ];
    validateRequirement(
      id,
      corners.every(([column, row]) => Number.isFinite(column) && Number.isFinite(row)),
      'box must map to finite pixel coordinates'
    );
    const [minimumColumn, minimumRow, maximumColumn, maximumRow] = getClippedPromptBoxEnvelope(
      id,
      corners,
      width,
      height
    );
    const left = Math.fround(Math.max(0, minimumColumn));
    const top = Math.fround(Math.max(0, minimumRow));
    const right = Math.fround(maximumColumn);
    const bottom = Math.fround(maximumRow);
    validateRequirement(
      id,
      left < right && top < bottom,
      'box must cover a positive pixel extent on both axes after clipping and float32 rounding'
    );
    floats.set([left, top, right, bottom], boxOffset);
    if (minimumColumn < 0 || minimumRow < 0) words[approximationOffset] = 1;
  }
  return words;
}
