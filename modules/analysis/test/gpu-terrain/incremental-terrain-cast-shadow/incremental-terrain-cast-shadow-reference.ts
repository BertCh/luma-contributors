// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

export type ReferenceShadowScene = {
  width: number;
  height: number;
  cellSize: readonly [number, number];
  majorAxis: 'column' | 'row';
  /** Fixture line slope in pixel coordinates, expressed as an exactly representable fraction. */
  slope: number;
  travelSign: 1 | -1;
  maximumRadius: number;
  maximumDistance: number;
  altitudeDegrees: number;
  elevation: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
  zFactor?: number;
  curvatureCoefficient?: number;
};

/**
 * Dense daylight oracle for small fixtures. Group valid cell centers by their digital line
 * intercept, then test every pair on that line using metric distances and angles in float64.
 * Round nodata and calibration to the raster's float32 representation before deriving angles.
 * It receives the hand-derived line geometry, uses no production packer, and never projects
 * an edit or simulates tiled dispatch.
 */
export function recomputeShadowReference(scene: ReferenceShadowScene) {
  const {width, height, cellSize, majorAxis, slope, travelSign} = scene;
  const columnMajor = majorAxis === 'column';
  const pixelStep = Math.hypot(1, slope);
  const groundStep = columnMajor
    ? Math.hypot(cellSize[0], slope * cellSize[1])
    : Math.hypot(slope * cellSize[0], cellSize[1]);
  const sunVisibility = new Float32Array(width * height).fill(NaN);
  const validity = new Uint32Array(sunVisibility.length);
  type Cell = {index: number; major: number; elevation: number};
  const lines = new Map<number, Cell[]>();
  const noDataValue = scene.noDataValue === undefined ? undefined : Math.fround(scene.noDataValue);
  const scale = Math.fround(scene.scale ?? 1);
  const offset = Math.fround(scene.offset ?? 0);

  for (const [index, raw] of scene.elevation.entries()) {
    const elevation = Math.fround(Math.fround(raw * scale) + offset);
    if (!Number.isFinite(elevation) || raw === noDataValue || scene.validity?.[index] === 0) {
      continue;
    }
    const column = index % width;
    const row = Math.floor(index / width);
    const major = columnMajor ? column : row;
    const minor = columnMajor ? row : column;
    const intercept = minor - Math.floor(major * slope + 0.5);
    const line = lines.get(intercept) ?? [];
    line.push({index, major, elevation});
    lines.set(intercept, line);
  }

  for (const line of lines.values()) {
    for (const center of line) {
      const obscured = line.some(candidate => {
        const majorSteps = (candidate.major - center.major) * travelSign;
        const distance = groundStep * majorSteps;
        if (
          majorSteps <= 0 ||
          majorSteps * pixelStep > scene.maximumRadius ||
          (scene.maximumDistance > 0 && distance > scene.maximumDistance)
        ) {
          return false;
        }
        const rise =
          (scene.zFactor ?? 1) * (candidate.elevation - center.elevation) -
          (scene.curvatureCoefficient ?? 0) * distance ** 2;
        return (Math.atan2(rise, distance) * 180) / Math.PI >= scene.altitudeDegrees;
      });
      sunVisibility[center.index] = scene.altitudeDegrees > 0 && !obscured ? 1 : 0;
      validity[center.index] = 1;
    }
  }
  return {sunVisibility, validity};
}
