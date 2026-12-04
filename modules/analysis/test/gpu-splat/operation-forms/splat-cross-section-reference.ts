// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const SECTION = {
  width: 3,
  height: 2,
  tileSize: 2,
  origin: [5, 10, 20],
  columnDirection: [0, 1, 0],
  rowDirection: [0, 0, -1],
  pixelSize: 1
} as const;
export const SECTION_SETTINGS = {minimumAlpha: 0.2, minimumOpacity: 0.2};
export const SECTION_OCCUPANCY_EXACT = 0.51;
export const MISSING_SECTION_ROW = 0xffffffff;

type SceneVector = readonly [number, number, number];
type SectionGaussian = {
  center: SceneVector;
  scales: SceneVector;
  opacity: number;
  rgb: SceneVector;
  semanticId: number;
};

export const SECTION_GAUSSIANS: readonly SectionGaussian[] = [
  {center: [5, 10.5, 19.5], scales: [1, 2, 1], opacity: 1, rgb: [1, 0, 0], semanticId: 17},
  {center: [6, 10.5, 19.5], scales: [1, 2, 1], opacity: 0.5, rgb: [0, 0, 1], semanticId: 92}
];
export const SECTION_THRESHOLD_GAUSSIANS = SECTION_GAUSSIANS.map(gaussian => ({
  ...gaussian,
  center: SECTION_GAUSSIANS[0].center,
  opacity: 0.3
}));
export const SECTION_PRECISION_GAUSSIANS: readonly SectionGaussian[] = [
  SECTION_GAUSSIANS[0],
  // A visible Gaussian whose horizontal support radius overflows float32 at four sigma.
  {...SECTION_GAUSSIANS[1], scales: [1, 2 ** 127, 1]}
];

// Both Gaussians cover both tiles at four sigma. The section normal points west, so the
// off-plane Gaussian sorts first (depth -1). Lists reflect that order before any walk limit.
export const FULL_SECTION_TILES = [
  [1, 0],
  [1, 0]
] as const;

/** Packs the analytic plane restriction of the two axis-aligned 3D Gaussians. */
export function projectSectionRecords(
  gaussians = SECTION_GAUSSIANS,
  precisionCulledRow?: number
): Float32Array {
  const [east, north, elevation] = SECTION.origin;
  return Float32Array.from(
    gaussians.flatMap((gaussian, row) => {
      if (row === precisionCulledRow) return [0, 0, 0, 0, 0, 0, 0, -0];
      const [centerEast, centerNorth, centerElevation] = gaussian.center;
      const [normalScale, horizontalScale, verticalScale] = gaussian.scales;
      const normalDistance = east - centerEast;
      return [
        centerNorth - north,
        elevation - centerElevation,
        normalDistance,
        1 / horizontalScale ** 2,
        0,
        1 / verticalScale ** 2,
        gaussian.opacity * Math.exp(-0.5 * (normalDistance / normalScale) ** 2),
        4 * Math.max(horizontalScale, verticalScale)
      ];
    })
  );
}

/** Evaluates the 3D Gaussian directly at pixel centres in scene coordinates, in float64. */
export function measureSectionOnCPU(
  tileRows: readonly (readonly number[])[],
  maximumTileSplats = 4096,
  gaussians = SECTION_GAUSSIANS,
  settings = SECTION_SETTINGS
) {
  const {width, height, tileSize, origin} = SECTION;
  const fieldDensity: number[] = [];
  const occupancy: number[] = [];
  const validity: number[] = [];
  const colors: number[] = [];
  const dominantFieldRows: number[] = [];
  const dominantFieldSemanticIds: number[] = [];
  const contributingCount: number[] = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const position = [origin[0], origin[1] + column + 0.5, origin[2] - row - 0.5];
      const tileColumns = Math.ceil(width / tileSize);
      const tile = Math.floor(row / tileSize) * tileColumns + Math.floor(column / tileSize);
      const candidates = tileRows[tile].slice(0, maximumTileSplats);
      let density = 0;
      let transparency = 1;
      let largestWeight = 0;
      let dominantRow = MISSING_SECTION_ROW;
      let count = 0;
      const weightedColor = [0, 0, 0];
      for (const candidate of candidates) {
        const gaussian = gaussians[candidate];
        const squaredDistance = position.reduce(
          (sum, coordinate, axis) =>
            sum + ((coordinate - gaussian.center[axis]) / gaussian.scales[axis]) ** 2,
          0
        );
        const weight = gaussian.opacity * Math.exp(-squaredDistance / 2);
        const alpha = Math.min(0.99, weight);
        if (alpha < settings.minimumAlpha) continue;
        density += weight;
        transparency *= 1 - alpha;
        count++;
        for (let channel = 0; channel < weightedColor.length; channel++) {
          weightedColor[channel] += gaussian.rgb[channel] * weight;
        }
        if (weight > largestWeight || (weight === largestWeight && candidate < dominantRow)) {
          largestWeight = weight;
          dominantRow = candidate;
        }
      }
      const occupied = 1 - transparency;
      const valid = density > 0 && occupied >= settings.minimumOpacity;
      fieldDensity.push(valid ? density : 0);
      occupancy.push(valid ? occupied : 0);
      validity.push(Number(valid));
      colors.push(
        ...(valid ? weightedColor.map(value => value / density) : [0, 0, 0]),
        valid ? occupied : 0
      );
      dominantFieldRows.push(valid ? dominantRow : MISSING_SECTION_ROW);
      dominantFieldSemanticIds.push(
        valid ? gaussians[dominantRow].semanticId : MISSING_SECTION_ROW
      );
      contributingCount.push(valid ? count : 0);
    }
  }
  return {
    fieldDensity,
    occupancy,
    validity,
    colors,
    dominantFieldRows,
    dominantFieldSemanticIds,
    contributingCount
  };
}
