// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  SentinelL2AAcquisition,
  SentinelL2AAsset,
  SentinelL2AInputs,
  SentinelPixelBounds
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-input';
import tile from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/sentinel-l2a/sentinel-l2a-tile.json';

const MISSING = 0xffffffff;
const {width, height, west, north} = tile.grid;
type Asset = SentinelL2AAsset;
type Plane = {values: number[]; validity: number[]};

/** Independent binary64 oracle. World-space cell tests avoid the shader's flat index formulas. */
export function computeSentinelL2AOracle(inputs: SentinelL2AInputs) {
  const cohorts = inputs.cohorts.map(({acquisitions, pixelBounds}) => {
    const slices = acquisitions.map(acquisition => computeSlice(acquisition, pixelBounds));
    const vegetation: number[] = [];
    const burnRatio: number[] = [];
    const validity: number[] = [];
    const sliceIndex: number[] = [];
    const status: number[] = [];
    for (let cell = 0; cell < width * height; cell++) {
      const observations = slices
        .map((slice, index) => ({
          index,
          pair: [slice.vegetation.values[cell], slice.burnRatio.values[cell]]
        }))
        .filter(observation => observation.pair.every(Number.isFinite));
      let winner: (typeof observations)[number] | undefined;
      let bestDistance = Infinity;
      for (const observation of observations) {
        const distance = observations.reduce(
          (sum, other) =>
            sum +
            Math.hypot(other.pair[0] - observation.pair[0], other.pair[1] - observation.pair[1]),
          0
        );
        if (distance < bestDistance) {
          winner = observation;
          bestDistance = distance;
        }
      }
      vegetation.push(winner?.pair[0] ?? NaN);
      burnRatio.push(winner?.pair[1] ?? NaN);
      validity.push(Number(winner !== undefined));
      sliceIndex.push(winner?.index ?? MISSING);
      status.push(Number(winner === undefined));
    }
    return {acquisitions: slices, vegetation, burnRatio, validity, sliceIndex, status};
  });
  const sourceIndex = cohorts[0].validity.map((_, index) =>
    cohorts[0].validity[index] ? 0 : cohorts[1].validity[index] ? 1 : MISSING
  );
  return {
    cohorts,
    mosaic: {
      sourceIndex,
      validity: sourceIndex.map(source => Number(source !== MISSING)),
      vegetation: sourceIndex.map((source, index) => cohorts[source]?.vegetation[index] ?? NaN),
      burnRatio: sourceIndex.map((source, index) => cohorts[source]?.burnRatio[index] ?? NaN)
    }
  };
}

function computeSlice(acquisition: SentinelL2AAcquisition, bounds: SentinelPixelBounds) {
  const raw = acquisition.assets.map(({raster}) => {
    const values = Array.from(Array.isArray(raster.data) ? raster.data[0] : raster.data, Number);
    const band = raster.bands?.[0];
    const noData = band?.noData === undefined ? raster.noData : band.noData;
    const validity = values.map((value, index) => {
      if (!Number.isFinite(value) || value === noData) return 0;
      const row = Math.floor(index / raster.width);
      const column = index % raster.width;
      for (const mask of raster.validityMasks ?? []) {
        if (mask.band !== undefined && mask.band !== 0) continue;
        if (column >= mask.width || row >= mask.height) return 0;
        const maskIndex =
          (mask.offset ?? 0) +
          row * (mask.rowStride ?? mask.width) +
          column * (mask.pixelStride ?? 1);
        if (!mask.data[maskIndex]) return 0;
      }
      return 1;
    });
    return {values, validity};
  });
  const classification = acquisition.assets[4].raster;
  const labels = raw[4].values;
  const calibrated = acquisition.assets.slice(0, 4).map(({raster, encoding}, bandIndex) => {
    const {values, validity} = raw[bandIndex];
    const metadata = raster.bands?.[0];
    const calibratedValues = values.map((value, index) => {
      if (!validity[index] || value === 0) return NaN;
      if (encoding?.kind === 'sentinel-2-l2a-dn') {
        return (value - (encoding.processingBaseline >= '04.00' ? 1000 : 0)) / 10000;
      }
      if (acquisition.assets[bandIndex].calibrationReference) {
        const {scale, offset} = acquisition.assets[bandIndex].calibrationReference!;
        return value * scale + offset;
      }
      return (
        value * (metadata?.scale ?? 0.0001) +
        (acquisition.providerOffsetApplied ? 0 : (metadata?.offset ?? 0))
      );
    });
    const reflectanceValidity = calibratedValues.map(value => Number(Number.isFinite(value)));
    const clearValidity = values.map((_, index) => {
      const source = getCell(raster, index);
      const top = classification.transform![5];
      const left = classification.transform![2];
      const firstColumn = Math.floor((source.west - left) / 20);
      const lastColumn = Math.ceil((source.east - left) / 20);
      const firstRow = Math.floor((top - source.north) / 20);
      const lastRow = Math.ceil((top - source.south) / 20);
      for (let row = firstRow; row < lastRow; row++) {
        for (let column = firstColumn; column < lastColumn; column++) {
          const index = row * classification.width + column;
          if (!raw[4].validity[index] || ![4, 5, 6].includes(labels[index])) return 0;
        }
      }
      return reflectanceValidity[index];
    });
    return {
      values: calibratedValues,
      validity: reflectanceValidity,
      clearValidity,
      invalidCount: reflectanceValidity.filter(value => value === 0).length
    };
  });

  const aligned = acquisition.assets.map(({raster, name}, bandIndex) => {
    const missing = name === 'scl' ? MISSING : NaN;
    const values = Array.from({length: width * height}, (_, cell) => {
      const column = cell % width;
      const row = Math.floor(cell / width);
      if (column < bounds[0] || column >= bounds[2] || row < bounds[1] || row >= bounds[3]) {
        return missing;
      }
      const east = west + (column + 0.5) * 10;
      const northing = north - (row + 0.5) * 10;
      const [resolution, , sourceWest, , , sourceNorth] = raster.transform!;
      if (name === 'scl') {
        const index =
          Math.floor((sourceNorth - northing) / 20) * raster.width +
          Math.floor((east - sourceWest) / 20);
        return labels[index] === 0 || !raw[4].validity[index] ? MISSING : labels[index];
      }
      // Evaluate the separable triangular interpolation basis in metres.
      const plane = calibrated[bandIndex];
      let total = 0;
      for (let index = 0; index < plane.values.length; index++) {
        const {west, east: right, north, south} = getCell(raster, index);
        const weight =
          Math.max(0, 1 - Math.abs((west + right) / 2 - east) / resolution) *
          Math.max(0, 1 - Math.abs((north + south) / 2 - northing) / resolution);
        if (weight > 0) {
          if (!plane.clearValidity[index]) return NaN;
          total += weight * plane.values[index];
        }
      }
      return total;
    });
    const validity = values.map(value => Number(Number.isFinite(value) && value !== MISSING));
    return {values, validity, invalidCount: validity.filter(value => value === 0).length};
  });
  function indexAgainst(other: Plane): Plane {
    const values = aligned[1].values.map((nearInfrared, index) => {
      const denominator = nearInfrared + other.values[index];
      return Math.abs(denominator) > 1e-6
        ? (nearInfrared - other.values[index]) / denominator
        : NaN;
    });
    return {values, validity: values.map(value => Number(Number.isFinite(value)))};
  }
  return {
    raw,
    calibrated,
    aligned,
    vegetation: indexAgainst(aligned[0]),
    burnRatio: indexAgainst(aligned[2])
  };
}

function getCell(raster: Asset['raster'], index: number) {
  const [resolution, , originEast, , , originNorth] = raster.transform!;
  const west = originEast + (index % raster.width) * resolution;
  const north = originNorth - Math.floor(index / raster.width) * resolution;
  return {west, north, east: west + resolution, south: north - resolution};
}
