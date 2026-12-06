// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const REFERENCE_WIDTH = 7;
const REFERENCE_HEIGHT = 4;

export function getSeededReplayDepthCases() {
  let seed = 0xa084cac9;
  function randomWord() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed >>> 16;
  }
  const depths = [0, NaN, Infinity, -1, 0.5, 1, 1.25, 1.75, 2.5, 3.25, 4, 8];
  const pixelCount = REFERENCE_WIDTH * REFERENCE_HEIGHT;
  return Array.from({length: 24}, (_, index) => {
    const advance = [-2, -1, 0, 1, 2, 3][index % 6];
    const depth = Array.from({length: pixelCount}, () => depths[randomWord() % depths.length]);
    const validity = Array.from({length: pixelCount}, () => Number(randomWord() % 5 > 0));
    return {
      width: REFERENCE_WIDTH,
      height: REFERENCE_HEIGHT,
      advance,
      depth,
      validity
    };
  });
}

/** Search each destination half-open pixel interval for its nearest available source. */
export function getReplayDepthByBruteForce({
  width,
  height,
  advance,
  depth,
  validity
}: ReturnType<typeof getSeededReplayDepthCases>[number]) {
  const depths = Array.from({length: width * height}, (_, destination) => {
    const row = Math.floor(destination / width);
    const column = destination % width;
    let nearest = Infinity;
    for (let sourceColumn = 0; sourceColumn < width; sourceColumn++) {
      const source = row * width + sourceColumn;
      const sourceDepth = depth[source];
      if (validity[source] !== 1 || !(sourceDepth >= 2 ** -32 && sourceDepth <= 2 ** 32)) continue;
      // Replay cameras have identical intrinsics, identity rotation and translation
      // -advance/64 along X. All other coordinates are unchanged.
      const destinationX = sourceColumn - advance / sourceDepth;
      if (destinationX >= column - 0.5 && destinationX < column + 0.5) {
        nearest = Math.min(nearest, sourceDepth);
      }
    }
    return nearest === Infinity ? NaN : nearest;
  });
  return {
    depths,
    usable: depths.map(depth => Number(Number.isFinite(depth)))
  };
}
