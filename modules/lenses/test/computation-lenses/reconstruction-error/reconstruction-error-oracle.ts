// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type RasterSamples = {values: ArrayLike<number>; validity: ArrayLike<number>};

type ErrorRow = {
  metrics: readonly [number, number, number, number];
  counts: readonly [number, number, number, number];
  diagnostics: readonly [number, number, number, number];
};

/** One full-batch Adam step from zero on nonempty halos, with unit learning rate and epsilon. */
export function fitSingleFourierAdamStep(
  grid: {width: number; height: number},
  tileSize: number,
  haloSize: number,
  source: RasterSamples,
  frequency: readonly [number, number]
): [number, number, number][] {
  const models: [number, number, number][] = [];
  for (let top = 0; top < grid.height; top += tileSize) {
    for (let left = 0; left < grid.width; left += tileSize) {
      let count = 0;
      let cosineProjection = 0;
      let sineProjection = 0;
      let total = 0;
      const haloBottom = Math.min(grid.height, top + tileSize + haloSize);
      const haloRight = Math.min(grid.width, left + tileSize + haloSize);
      for (let row = Math.max(0, top - haloSize); row < haloBottom; row++) {
        for (let column = Math.max(0, left - haloSize); column < haloRight; column++) {
          const cell = row * grid.width + column;
          const value = source.values[cell];
          if (!source.validity[cell] || !Number.isFinite(value)) continue;
          const horizontal = (2 * (column + 0.5 - left)) / tileSize - 1;
          const vertical = (2 * (row + 0.5 - top)) / tileSize - 1;
          const phase = 2 * Math.PI * (horizontal * frequency[0] + vertical * frequency[1]);
          cosineProjection += value * Math.cos(phase);
          sineProjection += value * Math.sin(phase);
          total += value;
          count++;
        }
      }
      // For each feature the gradient at zero is -2 * projection / count.
      const update = (projection: number) => (2 * projection) / (count + 2 * Math.abs(projection));
      models.push([update(cosineProjection), update(sineProjection), update(total)]);
    }
  }
  return models;
}

/** Direct float64 differences on the small, identity-calibrated lens field. */
export function measureReconstructionError(
  width: number,
  height: number,
  tileSize: number,
  source: RasterSamples,
  reconstruction: RasterSamples,
  dataRange: number,
  tolerance: number
): {tiles: ErrorRow[]; global: ErrorRow} {
  const cells = Array.from({length: width * height}, (_, cell) => cell);
  const summarize = (indices: number[]): ErrorRow => {
    const errors: number[] = [];
    let bothNoData = 0;
    let sourceOnly = 0;
    let reconstructionOnly = 0;
    for (const cell of indices) {
      const sourceValid = source.validity[cell] !== 0 && Number.isFinite(source.values[cell]);
      const reconstructionValid =
        reconstruction.validity[cell] !== 0 && Number.isFinite(reconstruction.values[cell]);
      if (sourceValid && reconstructionValid) {
        errors.push(reconstruction.values[cell] - source.values[cell]);
      } else if (sourceValid) {
        sourceOnly++;
      } else if (reconstructionValid) {
        reconstructionOnly++;
      } else {
        bothNoData++;
      }
    }
    const counts = [errors.length, bothNoData, sourceOnly, reconstructionOnly] as const;
    if (!errors.length) {
      return {metrics: [NaN, NaN, NaN, NaN], counts, diagnostics: [0, 0, 0, 0]};
    }
    const absoluteErrors = errors.map(Math.abs);
    const maximumError = Math.max(...absoluteErrors);
    const squareSum = errors.reduce((sum, error) => sum + error ** 2, 0);
    const rootMeanSquareError = Math.sqrt(squareSum / errors.length);
    const bias = errors.reduce((sum, error) => sum + error, 0) / errors.length;
    return {
      metrics: [
        maximumError,
        rootMeanSquareError,
        20 * Math.log10(dataRange / rootMeanSquareError),
        bias
      ],
      counts,
      diagnostics: [
        absoluteErrors.filter(error => error > tolerance).length,
        Number(maximumError === 0),
        1,
        0
      ]
    };
  };
  const tiles: ErrorRow[] = [];
  for (let top = 0; top < height; top += tileSize) {
    for (let left = 0; left < width; left += tileSize) {
      const tileCells = cells.filter(cell => {
        const row = Math.floor(cell / width);
        const column = cell % width;
        return row >= top && row < top + tileSize && column >= left && column < left + tileSize;
      });
      tiles.push(summarize(tileCells));
    }
  }
  return {tiles, global: summarize(cells)};
}
