// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat
} from '../../../src/analysis-core/kernels/philox-random';
import {RADIOSITY_PHILOX_PURPOSE} from '../../../src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters';

type Vector = readonly [number, number, number];
type Axis = 0 | 1 | 2;

type Facet = {
  element: number;
  axis: Axis;
  sign: number;
  origin: Vector;
  extent: Vector;
  area: number;
};

export type ViewFactorScene = {
  width: number;
  height: number;
  elevation: readonly number[];
  cellSizes: readonly [number, number];
  seed: number;
  sampleCount: number;
};

/** Builds independent Cartesian rectangles for a finite, complete DSM. */
function getFacets(scene: ViewFactorScene): Facet[] {
  const [columnSize, rowSize] = scene.cellSizes;
  const facets: Facet[] = [];
  for (const [cell, elevation] of scene.elevation.entries()) {
    const column = cell % scene.width;
    const row = Math.floor(cell / scene.width);
    const horizontal = column * columnSize;
    const vertical = row * rowSize;
    facets.push({
      element: 3 * cell,
      axis: 2,
      sign: 1,
      origin: [horizontal, vertical, elevation],
      extent: [columnSize, rowSize, 0],
      area: columnSize * rowSize
    });
    const nextColumn = scene.elevation[cell + 1];
    if (column + 1 < scene.width && nextColumn !== elevation) {
      const rise = Math.abs(nextColumn - elevation);
      facets.push({
        element: 3 * cell + 1,
        axis: 0,
        sign: Math.sign(elevation - nextColumn),
        origin: [horizontal + columnSize, vertical, Math.min(elevation, nextColumn)],
        extent: [0, rowSize, rise],
        area: rowSize * rise
      });
    }
    const nextRow = scene.elevation[cell + scene.width];
    if (row + 1 < scene.height && nextRow !== elevation) {
      const rise = Math.abs(nextRow - elevation);
      facets.push({
        element: 3 * cell + 2,
        axis: 1,
        sign: Math.sign(elevation - nextRow),
        origin: [horizontal, vertical + rowSize, Math.min(elevation, nextRow)],
        extent: [columnSize, 0, rise],
        area: columnSize * rise
      });
    }
  }
  return facets;
}

function intersectFacet(source: Vector, direction: Vector, facet: Facet): number {
  if (direction[facet.axis] * facet.sign >= 0) return Infinity;
  const distance = (facet.origin[facet.axis] - source[facet.axis]) / direction[facet.axis];
  if (distance <= 0) return Infinity;
  for (const axis of [0, 1, 2] as const) {
    if (axis === facet.axis) continue;
    const coordinate = source[axis] + direction[axis] * distance;
    if (coordinate < facet.origin[axis] || coordinate > facet.origin[axis] + facet.extent[axis]) {
      return Infinity;
    }
  }
  return distance;
}

/** Float64 ray/rectangle intersections over all faces; no DSM traversal or sparse sort. */
export function traceViewFactorOracle(scene: ViewFactorScene, sourceIds?: readonly number[]) {
  const facets = getFacets(scene);
  const elementCount = 3 * scene.elevation.length;
  const areas = Array<number>(elementCount).fill(0);
  const sky = Array<number>(elementCount).fill(NaN);
  const belowHorizon = Array<number>(elementCount).fill(NaN);
  const hitCounts = Array.from({length: elementCount}, () => new Map<number, number>());
  for (const facet of facets) {
    const {element, axis, sign, origin, extent, area} = facet;
    areas[element] = area;
    if (sourceIds && !sourceIds.includes(element)) continue;
    let skyCount = 0;
    let belowHorizonCount = 0;
    for (let sampleIndex = 0; sampleIndex < scene.sampleCount; sampleIndex++) {
      const [positionFirst, positionSecond, inclination, angle] = getPhilox4x32(
        [element, sampleIndex, 0, 0],
        [scene.seed, RADIOSITY_PHILOX_PURPOSE]
      ).map(getPhiloxOpenUnitFloat);
      const radial = Math.sqrt(inclination);
      const normal = sign * Math.sqrt(1 - inclination);
      const first = radial * Math.cos(2 * Math.PI * angle);
      const second = radial * Math.sin(2 * Math.PI * angle);
      const direction: Vector =
        axis === 0
          ? [normal, first, second]
          : axis === 1
            ? [first, normal, second]
            : [first, second, normal];
      const position: Vector = [
        origin[0] + extent[0] * positionFirst,
        origin[1] + extent[1] * (axis === 0 ? positionFirst : positionSecond),
        origin[2] + extent[2] * positionSecond
      ];
      let nearest = Infinity;
      let hitElement = -1;
      for (const candidate of facets) {
        const distance = intersectFacet(position, direction, candidate);
        if (distance < nearest) {
          nearest = distance;
          hitElement = candidate.element;
        }
      }
      if (hitElement < 0) {
        if (direction[2] >= 0) skyCount++;
        else belowHorizonCount++;
      } else {
        const hits = hitCounts[element];
        hits.set(hitElement, (hits.get(hitElement) ?? 0) + 1);
      }
    }
    sky[element] = skyCount / scene.sampleCount;
    belowHorizon[element] = belowHorizonCount / scene.sampleCount;
  }
  const rows = hitCounts.map(
    row =>
      new Map(
        Array.from(row.entries())
          .sort(([first], [second]) => first - second)
          .map(([element, count]) => [element, count / scene.sampleCount] as const)
      )
  );
  return {areas, sky, belowHorizon, rows};
}

/** Crossed strings for congruent strips of width extent and infinite length, separated by gap. */
export function parallelStripFactor(extent: number, gap: number): number {
  return extent / (Math.hypot(extent, gap) + gap);
}

/** Factor from a coaxial disc to a facing disc; NASA/JPL TR 32-1396, Appendix A, Eq. A-4. */
export function coaxialDiscFactor(
  sourceRadius: number,
  destinationRadius: number,
  gap: number
): number {
  const sum = sourceRadius ** 2 + destinationRadius ** 2 + gap ** 2;
  const discriminant = sum ** 2 - 4 * (sourceRadius * destinationRadius) ** 2;
  return (2 * destinationRadius ** 2) / (sum + Math.sqrt(discriminant));
}

export function createCanyon(sampleCount: number) {
  const width = 3;
  const height = 33;
  const wallHeight = 2;
  const elevation = Array.from({length: width * height}, (_, cell) =>
    cell % width === 1 ? 0 : wallHeight
  );
  const middleCell = Math.floor(height / 2) * width + 1;
  return {
    scene: {
      width,
      height,
      elevation,
      cellSizes: [1, 1],
      seed: 196,
      sampleCount
    } satisfies ViewFactorScene,
    wallHeight,
    floorElement: middleCell * 3,
    westElement: (middleCell - 1) * 3 + 1,
    eastElements: Array.from({length: height}, (_, row) => (row * width + 1) * 3 + 1)
  };
}
