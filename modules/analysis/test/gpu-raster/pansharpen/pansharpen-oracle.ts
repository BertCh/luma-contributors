// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import type {
  GPURasterPansharpenMethod,
  GPURasterPansharpenSettings
} from '../../../src/raster-analysis/pansharpen/pansharpen-parameters';

export type PansharpenOracleBand = {
  id: string;
  values: readonly number[];
  format?: GPURasterScalarFormat;
  validity?: readonly number[];
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

export type PansharpenOracleScene = {
  width: number;
  height: number;
  panchromatic: PansharpenOracleBand;
  multispectral: readonly PansharpenOracleBand[];
  reference?: readonly PansharpenOracleBand[];
  boxFilterSize?: number;
};

const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);
const mean = (values: readonly number[]) => sum(values) / values.length;
const dot = (first: readonly number[], second: readonly number[]) =>
  sum(first.map((value, index) => value * second[index]));

function calibrated(band: PansharpenOracleBand, cell: number): number {
  const rawValue = band.values[cell];
  if (band.validity?.[cell] === 0 || rawValue === band.noDataValue || !Number.isFinite(rawValue)) {
    return NaN;
  }
  return rawValue * (band.scale ?? 1) + (band.offset ?? 0);
}

/**
 * Float64 CPU formulation of Tu et al. (2001), doi:10.1117/1.1355956 (Brovey/fast IHS),
 * Laben and Brower, US6011875A (GS mode 1), and the HPF injection of Chavez et al. (1991),
 * https://pubs.usgs.gov/publication/70016614, using the stipulated box low pass and gain.
 * GS explicitly centers vectors and forms dot products, independent of the GPU's moment merges.
 */
export function fuseRasterOnCPU(
  scene: PansharpenOracleScene,
  method: GPURasterPansharpenMethod,
  settings: GPURasterPansharpenSettings = {}
): {bands: number[][]; validity: number[]; validCount: number} {
  const {width, height, panchromatic, multispectral} = scene;
  const cellCount = width * height;
  const pan = Array.from({length: cellCount}, (_, cell) => calibrated(panchromatic, cell));
  const spectra = pan.map((_, cell) => multispectral.map(band => calibrated(band, cell)));
  const supported = pan.flatMap((value, cell) =>
    Number.isFinite(value) && spectra[cell].every(Number.isFinite) ? [cell] : []
  );
  const bandWeights = settings.bandWeights;
  const weights = multispectral.map(band => bandWeights?.[band.id] ?? 1);
  const weightSum = sum(weights);
  const intensity = spectra.map(spectrum => dot(spectrum, weights) / weightSum);
  const result = pan.map(() => multispectral.map(() => NaN));

  if (method === 'gram-schmidt' && supported.length > 0) {
    const intensityMean = mean(supported.map(cell => intensity[cell]));
    const panMean = mean(supported.map(cell => pan[cell]));
    const centeredIntensity = supported.map(cell => intensity[cell] - intensityMean);
    const centeredPan = supported.map(cell => pan[cell] - panMean);
    const intensityNorm = Math.hypot(...centeredIntensity);
    const panNorm = Math.hypot(...centeredPan);
    if (intensityNorm === 0 || panNorm === 0) {
      for (const cell of supported) result[cell] = spectra[cell].slice();
    } else {
      const gains = multispectral.map((_, band) => {
        const values = supported.map(cell => spectra[cell][band]);
        const bandMean = mean(values);
        return (
          dot(
            values.map(value => value - bandMean),
            centeredIntensity
          ) /
          intensityNorm ** 2
        );
      });
      for (const cell of supported) {
        const matchedPan = intensityMean + ((pan[cell] - panMean) / panNorm) * intensityNorm;
        result[cell] = spectra[cell].map(
          (value, band) => value + gains[band] * (matchedPan - intensity[cell])
        );
      }
    }
  } else {
    for (const cell of supported) {
      const value = pan[cell];
      if (method === 'brovey') {
        const magnitude = dot(spectra[cell].map(Math.abs), weights) / weightSum;
        const ratio =
          Math.abs(intensity[cell]) <= 4 * 2 ** -23 * magnitude ? 1 : value / intensity[cell];
        result[cell] = spectra[cell].map(sampleValue => sampleValue * ratio);
      } else if (method === 'fast-ihs') {
        const detail = value - intensity[cell];
        result[cell] = spectra[cell].map(sampleValue => sampleValue + detail);
      } else if (method === 'hpf') {
        const column = cell % width;
        const row = Math.floor(cell / width);
        const radius = ((scene.boxFilterSize ?? 3) - 1) / 2;
        const neighbors: number[] = [];
        for (
          let neighborRow = Math.max(row - radius, 0);
          neighborRow <= Math.min(row + radius, height - 1);
          neighborRow++
        ) {
          for (
            let neighborColumn = Math.max(column - radius, 0);
            neighborColumn <= Math.min(column + radius, width - 1);
            neighborColumn++
          ) {
            const neighbor = pan[neighborRow * width + neighborColumn];
            if (Number.isFinite(neighbor)) neighbors.push(neighbor);
          }
        }
        const detail = (settings.injectionGain ?? 1) * (value - mean(neighbors));
        result[cell] = spectra[cell].map(sampleValue => sampleValue + detail);
      }
    }
  }
  // Evaluate the formulas in float64 and apply the float32 output contract before comparison.
  const stored = result.map(spectrum => {
    const rounded = spectrum.map(Math.fround);
    return rounded.every(Number.isFinite) ? rounded : rounded.fill(NaN);
  });
  const validity = stored.map(spectrum => Number(spectrum.every(Number.isFinite)));
  return {
    bands: multispectral.map((_, band) => stored.map(spectrum => spectrum[band])),
    validity,
    validCount: sum(validity)
  };
}

export type PansharpenOracleMetrics = {
  rmse: number[];
  uiqi: number[];
  meanUiqi: number;
  meanSpectralAngle: number;
  ergas: number;
  q4: number;
  validCount: number;
  spectralAngleValidCount: number;
};

type SpectralPair = {fused: number[]; reference: number[]};

/**
 * Float64 direct statistics. ERGAS follows Wald (2000), HAL hal-00395027.
 * UIQI follows Wang and Bovik (2002), doi:10.1109/97.995823, equations (2)–(3).
 * Q4 follows Alparone et al. (2004), doi:10.1109/LGRS.2004.836784, equation (13),
 * with the 32 by 32 blocks from their comparison experiment.
 */
export function measureRasterOnCPU(
  fused: ReturnType<typeof fuseRasterOnCPU>,
  scene: PansharpenOracleScene,
  resolutionRatio = 1
): PansharpenOracleMetrics {
  const {reference, width, height} = scene;
  if (!reference) throw new Error('quality oracle requires reference bands');
  const bandCount = reference.length;
  const indices = reference.map((_, index) => index);
  const pairsByCell = fused.validity.map((valid, cell): SpectralPair | undefined => {
    if (!valid) return undefined;
    const spectrum = reference.map(band => calibrated(band, cell));
    return spectrum.every(Number.isFinite)
      ? {fused: fused.bands.map(band => band[cell]), reference: spectrum}
      : undefined;
  });
  const pairs = pairsByCell.filter(pair => pair !== undefined);
  const rmse = indices.map(
    band =>
      Math.hypot(...pairs.map(pair => pair.fused[band] - pair.reference[band])) /
      Math.sqrt(pairs.length)
  );
  const ergas =
    100 *
    resolutionRatio *
    Math.sqrt(
      mean(
        rmse.map((error, band) => {
          const referenceMean = mean(pairs.map(pair => pair.reference[band]));
          if (referenceMean === 0) return error === 0 ? 0 : NaN;
          return (error / referenceMean) ** 2;
        })
      )
    );
  const angles = pairs.flatMap(pair => {
    const norms = Math.hypot(...pair.fused) * Math.hypot(...pair.reference);
    if (norms === 0) return [];
    return [
      Math.acos(Math.max(-1, Math.min(1, dot(pair.fused, pair.reference) / norms))) *
        (180 / Math.PI)
    ];
  });
  const pairsInWindow = (
    column: number,
    row: number,
    spanX: number,
    spanY: number
  ): SpectralPair[] =>
    Array.from({length: spanY}, (_, offset) => {
      const first = (row + offset) * width + column;
      return pairsByCell.slice(first, first + spanX);
    })
      .flat()
      .filter(pair => pair !== undefined);

  const windowWidth = Math.min(8, width);
  const windowHeight = Math.min(8, height);
  const localUiQi: number[][] = [];
  for (let row = 0; row <= height - windowHeight; row++) {
    for (let column = 0; column <= width - windowWidth; column++) {
      const window = pairsInWindow(column, row, windowWidth, windowHeight);
      if (window.length > 0) localUiQi.push(measureWindowQuality(window, bandCount, false).uiqi);
    }
  }
  const uiqi = indices.map(band => mean(localUiQi.map(qualities => qualities[band])));

  const localQ4: number[] = [];
  if (bandCount === 4) {
    for (let row = 0; row < height; row += 32) {
      for (let column = 0; column < width; column += 32) {
        const block = pairsInWindow(
          column,
          row,
          Math.min(32, width - column),
          Math.min(32, height - row)
        );
        if (block.length > 0) localQ4.push(measureWindowQuality(block, bandCount, true).q4);
      }
    }
  }
  return {
    rmse,
    uiqi,
    meanUiqi: mean(uiqi),
    meanSpectralAngle: mean(angles),
    ergas,
    q4: mean(localQ4),
    validCount: pairs.length,
    spectralAngleValidCount: angles.length
  };
}

/** Direct means and centered dot products, independent of the GPU's normalized Welford updates. */
function measureWindowQuality(
  pairs: SpectralPair[],
  bandCount: number,
  includeQ4: boolean
): {uiqi: number[]; q4: number} {
  const bandIndices = Array.from({length: bandCount}, (_, band) => band);
  const fusedMeans = bandIndices.map(band => mean(pairs.map(pair => pair.fused[band])));
  const referenceMeans = bandIndices.map(band => mean(pairs.map(pair => pair.reference[band])));
  const centered = pairs.map(pair => ({
    fused: pair.fused.map((value, band) => value - fusedMeans[band]),
    reference: pair.reference.map((value, band) => value - referenceMeans[band])
  }));
  const ratio = (numeratorHalf: number, denominator: number) =>
    denominator === 0 ? 1 : (2 * numeratorHalf) / denominator;
  const fusedVariances = bandIndices.map(band => mean(centered.map(pair => pair.fused[band] ** 2)));
  const referenceVariances = bandIndices.map(band =>
    mean(centered.map(pair => pair.reference[band] ** 2))
  );
  const uiqi = bandIndices.map(band => {
    const covariance = mean(centered.map(pair => pair.fused[band] * pair.reference[band]));
    return (
      ratio(
        fusedMeans[band] * referenceMeans[band],
        fusedMeans[band] ** 2 + referenceMeans[band] ** 2
      ) * ratio(covariance, fusedVariances[band] + referenceVariances[band])
    );
  });

  let q4 = NaN;
  if (includeQ4) {
    const products = centered.map(pair =>
      multiplyQuaternions(
        pair.fused,
        pair.reference.map((value, band) => (band === 0 ? value : -value))
      )
    );
    const covariance = bandIndices.map(band => mean(products.map(product => product[band])));
    const fusedMagnitude = Math.hypot(...fusedMeans);
    const referenceMagnitude = Math.hypot(...referenceMeans);
    q4 =
      ratio(fusedMagnitude * referenceMagnitude, fusedMagnitude ** 2 + referenceMagnitude ** 2) *
      ratio(Math.hypot(...covariance), sum(fusedVariances) + sum(referenceVariances));
  }
  return {uiqi, q4};
}

function multiplyQuaternions(first: readonly number[], second: readonly number[]): number[] {
  const [firstReal, firstX, firstY, firstZ] = first;
  const [secondReal, secondX, secondY, secondZ] = second;
  return [
    firstReal * secondReal - firstX * secondX - firstY * secondY - firstZ * secondZ,
    firstReal * secondX + firstX * secondReal + firstY * secondZ - firstZ * secondY,
    firstReal * secondY - firstX * secondZ + firstY * secondReal + firstZ * secondX,
    firstReal * secondZ + firstX * secondY - firstY * secondX + firstZ * secondReal
  ];
}
