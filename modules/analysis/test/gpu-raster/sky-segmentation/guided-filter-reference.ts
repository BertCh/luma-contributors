// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

type Grid = {width: number; height: number};

/** Explicit clipped windows, independent of the separable GPU window sums. */
export function windowPixels(grid: Grid, radius: number, index: number): number[] {
  const {width, height} = grid;
  const column = index % width;
  const row = Math.floor(index / width);
  const pixels: number[] = [];
  for (
    let sampleRow = Math.max(0, row - radius);
    sampleRow <= Math.min(height - 1, row + radius);
    sampleRow++
  ) {
    for (
      let sampleColumn = Math.max(0, column - radius);
      sampleColumn <= Math.min(width - 1, column + radius);
      sampleColumn++
    ) {
      pixels.push(sampleRow * width + sampleColumn);
    }
  }
  return pixels;
}

function eligibleGuideSamples(guide: Float64Array[], source: Float64Array, validity: Uint32Array) {
  return Uint8Array.from(source, (value, pixel) =>
    Number(
      Boolean(validity[pixel]) &&
        Number.isFinite(value) &&
        guide.every(band => Number.isFinite(band[pixel]) && band[pixel] >= 0 && band[pixel] <= 1)
    )
  );
}

/**
 * Rigi's RGB guided filter with float64 intermediates and clipped, valid-only windows.
 * Window-centered products and the cofactor inverse are independent of the GPU moment sums and Cholesky.
 */
function fitGuidedCoefficientsOnCPU(
  grid: Grid,
  guide: Float64Array[],
  source: Float64Array,
  radius: number,
  epsilon: number,
  eligible: Uint8Array
) {
  const normalizedGuide = [
    guide[0],
    guide[1] ?? new Float64Array(source.length),
    guide[2] ?? new Float64Array(source.length)
  ];
  const coefficients = Array.from({length: 4}, () => new Float64Array(source.length).fill(NaN));
  for (let pixel = 0; pixel < source.length; pixel++) {
    const pixels = windowPixels(grid, radius, pixel).filter(sample => eligible[sample]);
    if (!pixels.length) continue;
    const mean = (band: Float64Array) =>
      pixels.reduce((sum, sample) => sum + band[sample], 0) / pixels.length;
    const colourMean = normalizedGuide.map(mean);
    const sourceMean = mean(source);
    const covariance = (
      left: Float64Array,
      right: Float64Array,
      leftMean: number,
      rightMean: number
    ) =>
      pixels.reduce(
        (sum, sample) => sum + (left[sample] - leftMean) * (right[sample] - rightMean),
        0
      ) / pixels.length;
    const [red, green, blue] = normalizedGuide;
    const [meanRed, meanGreen, meanBlue] = colourMean;
    const redVariance = covariance(red, red, meanRed, meanRed) + epsilon;
    const greenVariance = covariance(green, green, meanGreen, meanGreen) + epsilon;
    const blueVariance = covariance(blue, blue, meanBlue, meanBlue) + epsilon;
    const redGreen = covariance(red, green, meanRed, meanGreen);
    const redBlue = covariance(red, blue, meanRed, meanBlue);
    const greenBlue = covariance(green, blue, meanGreen, meanBlue);
    const cofactorRed = greenVariance * blueVariance - greenBlue ** 2;
    const cofactorGreen = redVariance * blueVariance - redBlue ** 2;
    const cofactorBlue = redVariance * greenVariance - redGreen ** 2;
    const cofactorRedGreen = redBlue * greenBlue - redGreen * blueVariance;
    const cofactorRedBlue = redGreen * greenBlue - redBlue * greenVariance;
    const cofactorGreenBlue = redBlue * redGreen - redVariance * greenBlue;
    const determinant =
      redVariance * cofactorRed + redGreen * cofactorRedGreen + redBlue * cofactorRedBlue;
    const [redSource, greenSource, blueSource] = normalizedGuide.map((band, channel) =>
      covariance(band, source, colourMean[channel], sourceMean)
    );
    const redSlope =
      (cofactorRed * redSource + cofactorRedGreen * greenSource + cofactorRedBlue * blueSource) /
      determinant;
    const greenSlope =
      (cofactorRedGreen * redSource +
        cofactorGreen * greenSource +
        cofactorGreenBlue * blueSource) /
      determinant;
    const blueSlope =
      (cofactorRedBlue * redSource + cofactorGreenBlue * greenSource + cofactorBlue * blueSource) /
      determinant;
    coefficients[0][pixel] = redSlope;
    coefficients[1][pixel] = greenSlope;
    coefficients[2][pixel] = blueSlope;
    coefficients[3][pixel] =
      sourceMean - redSlope * meanRed - greenSlope * meanGreen - blueSlope * meanBlue;
  }
  return coefficients.map(band =>
    band.map((_, pixel) => {
      const pixels = windowPixels(grid, radius, pixel).filter(sample =>
        Number.isFinite(band[sample])
      );
      return pixels.reduce((sum, sample) => sum + band[sample], 0) / pixels.length;
    })
  );
}

export function guidedCoefficientsOnCPU(
  grid: Grid,
  guide: Float64Array[],
  source: Float64Array,
  radius: number,
  epsilon: number,
  valid = new Uint32Array(source.length).fill(1)
) {
  return fitGuidedCoefficientsOnCPU(
    grid,
    guide,
    source,
    radius,
    epsilon,
    eligibleGuideSamples(guide, source, valid)
  );
}

export function guidedFilterOnCPU(
  grid: Grid,
  guide: Float64Array[],
  source: Float64Array,
  radius: number,
  epsilon: number,
  valid = new Uint32Array(source.length).fill(1)
) {
  const eligible = eligibleGuideSamples(guide, source, valid);
  const coefficients = fitGuidedCoefficientsOnCPU(grid, guide, source, radius, epsilon, eligible);
  return source.map((_, pixel) => {
    if (!eligible[pixel]) return NaN;
    return guide.reduce(
      (sum, band, channel) => sum + band[pixel] * coefficients[channel][pixel],
      coefficients[3][pixel]
    );
  });
}
