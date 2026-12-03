// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Float64 reference for valid test shapes. Uses an arcsine identity for angular distances. */
export function computeEmbeddingTrajectoryReference(
  vectors: Float32Array,
  dimensions: number,
  yearCount: number,
  baseYearIndex: number,
  mask?: Uint32Array
) {
  const pixelCount = vectors.length / (yearCount * dimensions);
  const similarity = new Float64Array(pixelCount * yearCount).fill(NaN);
  const similarityValidity = new Uint32Array(pixelCount * yearCount);
  const netAngle = new Float64Array(pixelCount).fill(NaN);
  const largestStepYearIndex = new Uint32Array(pixelCount).fill(0xffffffff);
  const largestStepAngle = new Float64Array(pixelCount).fill(NaN);
  const cumulativeAngle = new Float64Array(pixelCount).fill(NaN);
  const validity = new Uint32Array(pixelCount);

  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const firstPixelYear = pixel * yearCount;
    const units = Array.from({length: yearCount}, (_, yearIndex) => {
      const pixelYear = firstPixelYear + yearIndex;
      const values = Array.from(
        vectors.subarray(pixelYear * dimensions, (pixelYear + 1) * dimensions)
      );
      const norm = Math.hypot(...values);
      return mask?.[pixelYear] === 0 || !Number.isFinite(norm) || norm === 0
        ? undefined
        : values.map(value => value / norm);
    });

    const base = units[baseYearIndex];
    if (base) {
      for (const [yearIndex, unit] of units.entries()) {
        if (!unit) continue;
        const pixelYear = firstPixelYear + yearIndex;
        similarityValidity[pixelYear] = 1;
        similarity[pixelYear] =
          yearIndex === baseYearIndex ? 1 : Math.max(-1, Math.min(1, dotProduct(base, unit)));
      }
      const last = units[yearCount - 1];
      if (last) netAngle[pixel] = getAngle(getAngleGeometry(base, last));
    }
    if (!units.every(unit => unit !== undefined)) continue;
    validity[pixel] = 1;
    cumulativeAngle[pixel] = 0;
    let largest: ReturnType<typeof getAngleGeometry> | undefined;
    for (let yearIndex = 1; yearIndex < yearCount; yearIndex++) {
      const geometry = getAngleGeometry(units[yearIndex - 1], units[yearIndex]);
      const angle = getAngle(geometry);
      cumulativeAngle[pixel] += angle;
      const isLarger =
        !largest ||
        (geometry.isObtuse !== largest.isObtuse
          ? geometry.isObtuse
          : geometry.isObtuse
            ? geometry.chord < largest.chord
            : geometry.chord > largest.chord);
      if (isLarger) {
        largest = geometry;
        largestStepYearIndex[pixel] = yearIndex;
        largestStepAngle[pixel] = angle;
      }
    }
  }
  return {
    similarity,
    similarityValidity,
    netAngle,
    largestStepYearIndex,
    largestStepAngle,
    cumulativeAngle,
    validity
  };
}

function dotProduct(left: number[], right: number[]): number {
  return left.reduce((sum, component, band) => sum + component * right[band], 0);
}

function getAngleGeometry(left: number[], right: number[]) {
  const isObtuse = dotProduct(left, right) < 0;
  const chord = Math.hypot(
    ...left.map((value, band) => value - (isObtuse ? -right[band] : right[band]))
  );
  return {isObtuse, chord};
}

function getAngle({isObtuse, chord}: ReturnType<typeof getAngleGeometry>): number {
  const acuteAngle = 2 * Math.asin(Math.min(1, chord / 2));
  return isObtuse ? Math.PI - acuteAngle : acuteAngle;
}

/** Eight deliberately different pixels, including a rotation that returns to its starting direction. */
export function getEmbeddingTrajectoryFixture() {
  const yearCount = 5;
  const dimensions = 3;
  const pixelCount = 8;
  const east = [1, 0, 0];
  const north = [0, 1, 0];
  const same = [3, 4, 0];
  const rotation = [0, 10, 35, 20, 0].map(degrees => {
    const angle = (degrees * Math.PI) / 180;
    return [Math.cos(angle), Math.sin(angle), 0];
  });
  const vectors = Float32Array.from(
    [
      [same, same, same, same, same],
      [east, [2, 0, 0], [-1, 0, 0], [-2, 0, 0], [-3, 0, 0]],
      rotation,
      [east, north, east, east, east],
      [east, east, [0, 0, 0], north, north],
      [east, east, north, north, north],
      [east, north, east, north, [1, 0, NaN]],
      [
        [1e-30, 0, 0],
        [1e30, 1e24, 0],
        [1e-30, 1e-36, 0],
        [1e30, 3e24, 0],
        [1e-30, 6e-36, 0]
      ]
    ].flat(2)
  );
  const mask = new Uint32Array(pixelCount * yearCount).fill(7);
  mask[5 * yearCount] = 0;
  return {yearCount, dimensions, pixelCount, vectors, mask};
}
