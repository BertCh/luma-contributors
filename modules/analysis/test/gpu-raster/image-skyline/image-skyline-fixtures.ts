// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function packPhotoPixel(red: number, green: number, blue: number, alpha = 255): number {
  return (red | (green << 8) | (blue << 16) | (alpha << 24)) >>> 0;
}

export function createRidgePhoto() {
  // Odd dimensions exercise convolution plane offsets, partial fit workgroups, and segment carry.
  const width = 83;
  const height = 79;
  const ridge = Int32Array.from({length: width}, (_, column) =>
    Math.round(49 + 5 * Math.sin(column / 10) + 2 * Math.cos(column / 19))
  );
  const pixels = Uint32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    const grain = ((Math.imul(index + 701, 0x45d9f3b) >>> 20) % 7) - 3;
    if (row >= ridge[column]) {
      return packPhotoPixel(35 + grain, 53 + grain + ((column + row) % 4), 34 + grain);
    }
    // Smooth grey cloud against a blue sky that brightens toward the horizon.
    const cloud = Math.round(72 * Math.exp(-(((column - 32) / 12) ** 2 + ((row - 11) / 4) ** 2)));
    const haze = Math.round(row / 2);
    return packPhotoPixel(
      83 + haze + cloud + grain,
      141 + haze + Math.round(cloud * 0.6) + grain,
      199 + Math.round(haze / 2) + Math.round(cloud * 0.2) + grain,
      index % 256
    );
  });
  return {width, height, pixels, ridge};
}

/** Hand-checkable Rigi run weighting and an upward excursion with a sparse local trend. */
export function createColumnConfidenceFixture() {
  const width = 100;
  const height = 100;
  const rows = new Float32Array(width).fill(50);
  const confidence = new Float32Array(width).fill(1);
  rows.fill(30, 30, 38);
  rows.fill(55, 12, 16);
  rows.fill(41, 60, 82);
  confidence.fill(0.02, 60, 82);
  confidence.fill(1, 69, 72);

  const expectedRows = rows.slice();
  const expectedConfidence = confidence.slice();
  expectedRows.fill(NaN, 30, 38);
  expectedConfidence.fill(0, 30, 38);
  // The four-column downward run is kept and weighted by smoothstep(1, 6, 4).
  expectedConfidence.fill(81 / 125, 12, 16);
  expectedRows.fill(NaN, 60, 69);
  expectedRows.fill(NaN, 72, 82);
  expectedConfidence.fill(0, 60, 69);
  expectedConfidence.fill(0, 72, 82);
  // Three locally confident samples fall back to the global median of 50.
  // Their confidence multiplier is 1 - smoothstep(0.05, 0.12, 0.09).
  expectedConfidence.fill(135 / 343, 69, 72);
  return {width, height, rows, confidence, expectedRows, expectedConfidence};
}

export function createSkylineFallbackPhoto() {
  const width = 1;
  const height = 38;
  const pixels = Uint32Array.from({length: height}, (_, row) =>
    row < 19 ? packPhotoPixel(97, 152, 212, 0) : packPhotoPixel(33, 43, 29)
  );
  return {width, height, pixels};
}

export function createEqualEdgeRewardPhoto() {
  const width = 8;
  const height = 60;
  const pixels = Uint32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return (column < 2 && row < 16) || (column >= 6 && row < 32)
      ? packPhotoPixel(255, 255, 255)
      : packPhotoPixel(0, 0, 0);
  });
  return {width, height, pixels};
}

export function createZeroConfidenceFixture() {
  const width = 100;
  const height = 100;
  const rows = new Float32Array(width).fill(60);
  const confidence = new Float32Array(width);
  rows.fill(30, 40, 44);
  rows.fill(40, 44, 50);
  confidence.fill(1, 44, 50);
  const expectedRows = new Float32Array(width).fill(NaN).fill(40, 44, 50);
  return {width, height, rows, confidence, expectedRows, expectedConfidence: confidence.slice()};
}

export function createSixRowEdgePhoto() {
  const width = 1;
  const height = 6;
  const pixels = Uint32Array.from({length: height}, (_, row) =>
    row < 3 ? packPhotoPixel(255, 255, 255) : packPhotoPixel(0, 0, 0)
  );
  return {width, height, pixels};
}
