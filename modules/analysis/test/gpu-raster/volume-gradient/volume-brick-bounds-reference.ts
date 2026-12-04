// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type VolumeShape = readonly [number, number, number];

/** Visit the source in storage order and accumulate each sample into its owning brick. */
export function evaluateVolumeBrickBounds(
  [width, height, depth]: VolumeShape,
  [brickWidth, brickHeight, brickDepth]: VolumeShape,
  values: Float32Array,
  sourceValidity?: Uint32Array
) {
  const brickColumns = Math.ceil(width / brickWidth);
  const brickRows = Math.ceil(height / brickHeight);
  const brickCount = brickColumns * brickRows * Math.ceil(depth / brickDepth);
  const minimum = new Float32Array(brickCount).fill(NaN);
  const maximum = new Float32Array(brickCount).fill(NaN);
  const validity = new Uint32Array(brickCount);
  let sourceRow = 0;
  for (let depthIndex = 0; depthIndex < depth; depthIndex++) {
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++, sourceRow++) {
        const value = values[sourceRow];
        if (!Number.isFinite(value) || sourceValidity?.[sourceRow] === 0) continue;
        const brickColumn = Math.floor(column / brickWidth);
        const brickRow = Math.floor(row / brickHeight);
        const brickLayer = Math.floor(depthIndex / brickDepth);
        const brick = brickColumn + brickColumns * (brickRow + brickRows * brickLayer);
        minimum[brick] = validity[brick] ? Math.min(minimum[brick], value) : value;
        maximum[brick] = validity[brick] ? Math.max(maximum[brick], value) : value;
        validity[brick] = 1;
      }
    }
  }
  return {minimum, maximum, validity};
}

export function makeClippedBrickFixture() {
  const dimensions = [5, 3, 3] as const;
  const brickSize = [3, 2, 2] as const;
  const values = Float32Array.from(
    {length: 45},
    (_, row) => (row % 5) + 10 * (Math.floor(row / 5) % 3) + 100 * Math.floor(row / 15) - 110
  );
  const sourceValidity = new Uint32Array(45).fill(7);
  values[0] = -1e20;
  values[22] = 1e20;
  sourceValidity[0] = sourceValidity[22] = sourceValidity[43] = 0;
  values[3] = NaN;
  values[24] = Infinity;
  values[44] = -Infinity;
  return {dimensions, brickSize, values, sourceValidity};
}
