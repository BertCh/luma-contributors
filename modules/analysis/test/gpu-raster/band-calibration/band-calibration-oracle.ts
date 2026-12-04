// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBandCalibrationEncoding} from '../../../src/raster-analysis/band-calibration/index';
import fixtures from './band-calibration-fixtures.json';

export type BandCalibrationCase = {
  name: string;
  format: 'float32' | 'uint32';
  encoding: GPURasterBandCalibrationEncoding;
  samples: readonly number[];
  sourceValidity: readonly number[];
  noDataValue?: number;
  scale?: number;
  offset?: number;
  expected: readonly (number | null)[];
};

export const BAND_CALIBRATION_CASES = fixtures.cases.map(fixture => ({
  ...fixture,
  samples: fixture.samples.map(Number)
})) as BandCalibrationCase[];
export const BAND_CALIBRATION_GRID = {
  width: fixtures.width,
  height: fixtures.height,
  affine: [10, 0, 500000, 0, -10, 4100000],
  pixelInterpretation: 'area'
} as const;

/** Binary64 oracle using the integer BOA correction before division, rounded once on publication. */
export function computeReflectanceOracle(fixture: BandCalibrationCase) {
  const {encoding, format, samples, sourceValidity} = fixture;
  const noDataValue = encoding.kind === 'sentinel-2-l2a-dn' ? 0 : fixture.noDataValue;
  const rawSentinel =
    format === 'float32' && noDataValue !== undefined ? Math.fround(noDataValue) : noDataValue;
  const baselineMajor =
    encoding.kind === 'sentinel-2-l2a-dn' ? Number(encoding.processingBaseline.split('.')[0]) : 0;
  const values = samples.map((sample, index) => {
    const raw = format === 'float32' ? Math.fround(sample) : sample;
    if (sourceValidity[index] === 0 || raw === rawSentinel || !Number.isFinite(raw)) return null;
    let reflectance = raw;
    if (encoding.kind === 'sentinel-2-l2a-dn') {
      reflectance = (raw - (baselineMajor >= 4 ? 1000 : 0)) / 10000;
    } else if (encoding.kind === 'asset-scale-offset') {
      reflectance = raw * (fixture.scale ?? 1) + (fixture.offset ?? 0);
    }
    const published = Math.fround(reflectance);
    return Number.isFinite(published) ? published : null;
  });
  return {values, validity: values.map(value => (value === null ? 0 : 1))};
}
