// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUVolumeGradientBoundary} from '../../../src/raster-analysis/voxelization/volume-gradient/gpu-volume-gradient';
import type {GPUVolumeGradientGrid} from '../../../src/raster-analysis/voxelization/volume-gradient/volume-gradient-parameters';

type GridCoordinate = [number, number, number];

type VolumeGradientReferenceInput = {
  grid: GPUVolumeGradientGrid;
  boundary: GPUVolumeGradientBoundary;
  values: Float32Array;
  validity?: Uint32Array;
};

export function* iterateVolumeCoordinates([
  width,
  height,
  depth
]: GPUVolumeGradientGrid['dimensions']): IterableIterator<GridCoordinate> {
  for (let depthIndex = 0; depthIndex < depth; depthIndex++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        yield [column, row, depthIndex];
      }
    }
  }
}

export function sampleVolumeGradientField(
  grid: GPUVolumeGradientGrid,
  field: (horizontal: number, vertical: number, depth: number) => number
): Float32Array {
  return Float32Array.from(iterateVolumeCoordinates(grid.dimensions), ([column, row, layer]) =>
    field(column * grid.spacing[0], row * grid.spacing[1], layer * grid.spacing[2])
  );
}

/** Differentiates a Lagrange interpolant at the center using double precision. */
function differentiateInterpolant(samples: readonly {distance: number; value: number}[]): number {
  let derivative = 0;
  for (const [sampleIndex, samplePoint] of samples.entries()) {
    for (const [factorIndex, differentiated] of samples.entries()) {
      if (factorIndex === sampleIndex) continue;
      let term = samplePoint.value / (samplePoint.distance - differentiated.distance);
      for (const [otherIndex, other] of samples.entries()) {
        if (otherIndex !== sampleIndex && otherIndex !== factorIndex) {
          term *= -other.distance / (samplePoint.distance - other.distance);
        }
      }
      derivative += term;
    }
  }
  return derivative;
}

/** Independent small-grid oracle. Periodic input positions wrap while interpolation abscissae do not. */
export function evaluateVolumeGradient({
  grid,
  boundary,
  values,
  validity
}: VolumeGradientReferenceInput) {
  const [width, height, depth] = grid.dimensions;
  const sampleCount = width * height * depth;
  const roundedSpacing = Float32Array.from(grid.spacing);
  const complete = Number(
    roundedSpacing.every(value => Number.isFinite(value) && value >= 2 ** -126)
  );
  const gradient = new Float32Array(3 * sampleCount).fill(NaN);
  const resultValidity = new Uint32Array(sampleCount);
  if (!complete) return {gradient, validity: resultValidity, complete};

  const indexOf = ([column, row, layer]: GridCoordinate) => (layer * height + row) * width + column;
  const usable = (index: number) => Number.isFinite(values[index]) && validity?.[index] !== 0;
  for (const coordinate of iterateVolumeCoordinates(grid.dimensions)) {
    const center = indexOf(coordinate);
    if (!usable(center)) continue;
    const components = grid.dimensions.map((extent, axis) => {
      if (extent === 1) return 0;
      const position = coordinate[axis];
      let nodes = [position - 1, position + 1];
      if (boundary === 'one-sided') {
        if (extent === 2) nodes = [0, 1];
        else if (position === 0) nodes = [0, 1, 2];
        else if (position === extent - 1) nodes = [extent - 3, extent - 2, extent - 1];
      }
      const samples = nodes.map(node => {
        const source: GridCoordinate = [...coordinate];
        source[axis] = (node + extent) % extent;
        const index = indexOf(source);
        return {
          distance: (node - position) * roundedSpacing[axis],
          // Subtracting a constant from the interpolant preserves its derivative.
          value: usable(index) ? values[index] - values[center] : NaN
        };
      });
      return Math.fround(differentiateInterpolant(samples));
    });
    if (components.every(Number.isFinite)) {
      gradient.set(components, 3 * center);
      resultValidity[center] = 1;
    }
  }
  return {gradient, validity: resultValidity, complete};
}
