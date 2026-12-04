// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type RasterMaskWarpFrame = {
  grid: {width: number; height: number};
  source: Uint32Array | Float32Array;
  horizontal: Float32Array;
  vertical: Float32Array;
  visibility: Uint32Array;
  sourceValidity?: Uint32Array;
  flowValidity?: Uint32Array;
  inputComplete?: number;
  flowComplete?: number;
  sampling: 'nearest' | 'bilinear';
};

const MISSING_CATEGORY = 0xffffffff;

/** Float64 reference for small fixtures, using the supplied float32 displacement words. */
export function warpRasterMaskReference(frame: RasterMaskWarpFrame) {
  const {width, height} = frame.grid;
  const categorical = frame.source instanceof Uint32Array;
  const pixelCount = width * height;
  const values = Array<number>(pixelCount).fill(categorical ? MISSING_CATEGORY : NaN);
  const coverage = Array<number>(pixelCount).fill(0);
  const validity = Array<number>(pixelCount).fill(0);
  const sourceAt = (column: number, row: number) => {
    if (column < 0 || column >= width || row < 0 || row >= height) return NaN;
    const index = row * width + column;
    if (frame.sourceValidity?.[index] === 0) return NaN;
    const value = frame.source[index];
    if (categorical) return value === MISSING_CATEGORY ? NaN : value;
    return Number.isFinite(value) && value >= 0 && value <= 1 ? value : NaN;
  };

  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      if (frame.visibility[index] === 0) {
        coverage[index] = 2;
        continue;
      }
      if (
        (frame.inputComplete ?? 1) !== 1 ||
        (frame.flowComplete ?? 1) !== 1 ||
        frame.flowValidity?.[index] === 0
      )
        continue;
      const horizontal = frame.horizontal[index];
      const vertical = frame.vertical[index];
      if (!Number.isFinite(horizontal) || !Number.isFinite(vertical)) continue;

      let value = 0;
      if (frame.sampling === 'nearest') {
        value = sourceAt(column + Math.round(horizontal), row + Math.round(vertical));
      } else {
        // Check the closed center domain before computing weights. Even float64 can round
        // the weight of an off-grid tap to zero when the displacement is close to a center.
        if (
          horizontal < -column ||
          horizontal > width - 1 - column ||
          vertical < -row ||
          vertical > height - 1 - row
        )
          continue;
        const firstColumnOffset = Math.floor(horizontal);
        const firstRowOffset = Math.floor(vertical);
        // Accumulate the four tent weights directly as distances to the opposite endpoints.
        for (let rowOffset = 0; rowOffset < 2; rowOffset++) {
          const rowWeight =
            rowOffset === 0 ? firstRowOffset + 1 - vertical : vertical - firstRowOffset;
          for (let columnOffset = 0; columnOffset < 2; columnOffset++) {
            const tapColumn = column + firstColumnOffset + columnOffset;
            const tapRow = row + firstRowOffset + rowOffset;
            const columnWeight =
              columnOffset === 0
                ? firstColumnOffset + 1 - horizontal
                : horizontal - firstColumnOffset;
            const weight = columnWeight * rowWeight;
            if (weight > 0) value += weight * sourceAt(tapColumn, tapRow);
          }
        }
      }
      if (!Number.isFinite(value)) continue;
      values[index] = categorical ? value : Math.fround(value);
      coverage[index] = 1;
      validity[index] = 1;
    }
  }
  const unresolvedCount = validity.filter(word => word === 0).length;
  return {values, coverage, validity, unresolvedCount, complete: Number(unresolvedCount === 0)};
}

export function translatedMaskFrame() {
  // Two touching instances. The first ID cannot round-trip through float32.
  return {
    grid: {width: 4, height: 3},
    source: Uint32Array.of(0, 0xfe123457, 7, 0, 0, 0xfe123457, 7, 0, 0, 0, 0, 0),
    horizontal: new Float32Array(12).fill(-1),
    vertical: new Float32Array(12).fill(-1),
    visibility: Uint32Array.of(1, 1, 1, 1, 1, 3, 1, 0, 1, 1, 1, 1),
    sampling: 'nearest'
  } satisfies RasterMaskWarpFrame;
}

export function nearestBoundaryFrame() {
  return {
    grid: {width: 6, height: 1},
    source: Uint32Array.of(11, 22, 33, 44, 55, 66),
    horizontal: Float32Array.of(-0.5, -1.5009765625, -0.5, 2.5, 1.4990234375, -1.5),
    vertical: new Float32Array(6),
    visibility: new Uint32Array(6).fill(1),
    sampling: 'nearest'
  } satisfies RasterMaskWarpFrame;
}

export function fractionalProbabilityFrame() {
  return {
    grid: {width: 4, height: 3},
    source: Float32Array.of(0, 0.25, 0.75, 1, 0.25, 0.5, 1, 0.5, 0.5, 1.25, 1, 0),
    sourceValidity: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1),
    horizontal: Float32Array.of(0.25, -1.25, 1, 0.25, 1, 0.5, NaN, 0, 0, 0, 0, 0),
    vertical: Float32Array.of(0.5, 0, 0, 0, 0, 0, Infinity, 0.5, 0, 0, -Infinity, 0),
    visibility: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1),
    sampling: 'bilinear'
  } satisfies RasterMaskWarpFrame;
}

/** Hand-derived expectations shared by the CPU oracle checks and the GPU regressions. */
export function maskWarpSamplingChecks(): {
  name: string;
  frame: RasterMaskWarpFrame;
  expected: ReturnType<typeof warpRasterMaskReference>;
}[] {
  return [
    {
      name: 'nearest displacement just inside the upper half-pixel edge',
      frame: {
        grid: {width: 2, height: 1},
        source: Uint32Array.of(11, 22),
        horizontal: Float32Array.of(0, 0.5 - 2 ** -25),
        vertical: Float32Array.of(0, 0),
        visibility: Uint32Array.of(1, 1),
        sampling: 'nearest'
      },
      expected: {
        values: [11, 22],
        coverage: [1, 1],
        validity: [1, 1],
        complete: 1,
        unresolvedCount: 0
      }
    },
    {
      name: 'bilinear displacement just beyond the upper center',
      frame: {
        grid: {width: 2, height: 1},
        source: Float32Array.of(0.25, 1),
        horizontal: Float32Array.of(0, 2 ** -25),
        vertical: Float32Array.of(0, 0),
        visibility: Uint32Array.of(1, 1),
        sampling: 'bilinear'
      },
      expected: {
        values: [0.25, NaN],
        coverage: [1, 0],
        validity: [1, 0],
        complete: 0,
        unresolvedCount: 1
      }
    },
    {
      name: 'bilinear lower-right tap with weight one eighth',
      frame: {
        grid: {width: 2, height: 2},
        source: Float32Array.of(0, 0, 0, 1),
        horizontal: Float32Array.of(0.25, 0, 0, 0),
        vertical: Float32Array.of(0.5, 0, 0, 0),
        visibility: Uint32Array.of(1, 1, 1, 1),
        sampling: 'bilinear'
      },
      expected: {
        values: [0.125, 0, 0, 1],
        coverage: [1, 1, 1, 1],
        validity: [1, 1, 1, 1],
        complete: 1,
        unresolvedCount: 0
      }
    },
    {
      name: 'bilinear negative displacement too small for a subtracted complement',
      frame: {
        grid: {width: 1, height: 1},
        source: Float32Array.of(1),
        horizontal: Float32Array.of(-(2 ** -60)),
        vertical: Float32Array.of(0),
        visibility: Uint32Array.of(1),
        sampling: 'bilinear'
      },
      expected: {values: [NaN], coverage: [0], validity: [0], complete: 0, unresolvedCount: 1}
    }
  ];
}
