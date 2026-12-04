// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  SentinelL2AAcquisition,
  SentinelL2AAsset,
  SentinelL2AInputs
} from './sentinel-l2a-input';
import tile from './sentinel-l2a-tile.json';

const BAND_SPECS = [
  ['red', 10],
  ['nir', 10],
  ['swir22', 20],
  ['coastal', 60],
  ['scl', 20]
] as const;
const FIXTURE_CRS = 'EPSG:32610';
const {width, height, west, north} = tile.grid;
type Asset = SentinelL2AAsset;

export function makeSentinelL2ATile(): SentinelL2AInputs {
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: [10, 0, west, 0, -10, north],
    pixelInterpretation: 'area',
    coordinateReferenceSystem: {authority: FIXTURE_CRS}
  };
  return {
    dataset: {version: 'synthetic-tile-v2', attribution: 'Synthetic validation tile'},
    grid,
    cohorts: tile.cohorts.map(({pixelBounds, acquisitions}, cohortIndex) => ({
      pixelBounds: [pixelBounds[0], pixelBounds[1], pixelBounds[2], pixelBounds[3]],
      acquisitions: acquisitions.map((description, sliceIndex): SentinelL2AAcquisition => {
        const itemHref = `https://example.test/cohort-${cohortIndex}/slice-${sliceIndex}`;
        const raw = description.encoding === 'raw';
        const shifted = description.encoding === 'shifted-asset';
        const storedShift = description.baseline >= '04.00' && !shifted ? 1000 : 0;
        const processingBaseline = description.baseline;
        return {
          itemId: `synthetic-${cohortIndex}-${sliceIndex}`,
          itemHref,
          processingBaseline,
          datetime: `2025-01-0${sliceIndex + 1}T00:00:00Z`,
          providerOffsetApplied: shifted,
          assets: BAND_SPECS.map(([name, resolution]): Asset => {
            const firstEast = pixelBounds[0] * 10 - 60;
            const firstSouth = pixelBounds[1] * 10 - 60;
            const nativeWidth = ((pixelBounds[2] - pixelBounds[0]) * 10 + 120) / resolution;
            const nativeHeight = ((pixelBounds[3] - pixelBounds[1]) * 10 + 120) / resolution;
            const values = new Uint16Array(nativeWidth * nativeHeight);
            for (let index = 0; index < values.length; index++) {
              const east = firstEast + (index % nativeWidth) * resolution;
              const south = firstSouth + Math.floor(index / nativeWidth) * resolution;
              switch (name) {
                case 'scl':
                  values[index] =
                    cohortIndex === 1 && east >= 100 && south >= 40
                      ? 0
                      : east < description.cloudEast
                        ? description.clearClass
                        : description.cloudClass;
                  break;
                case 'red':
                  values[index] =
                    cohortIndex === 0 && sliceIndex === 0 && east === 0 && south === 0
                      ? 0
                      : description.red + storedShift;
                  break;
                case 'nir':
                  values[index] = description.nearInfrared + storedShift;
                  break;
                case 'swir22':
                  values[index] = 1000 + east * 10 + description.shortwaveShift + storedShift;
                  break;
                case 'coastal':
                  values[index] = 2500 + east * 15 + south * 5 + storedShift;
                  if (cohortIndex === 0 && sliceIndex === 1 && east === 0 && south === 0) {
                    values[index] = 500; // A nonzero raw DN calibrates to negative reflectance.
                  }
                  if (cohortIndex === 0 && sliceIndex === 1 && east === -60 && south === 0) {
                    values[index] = 1000; // A nonzero raw DN calibrates to exactly zero.
                  }
                  break;
              }
            }
            const encoding =
              name === 'scl'
                ? undefined
                : raw
                  ? {kind: 'sentinel-2-l2a-dn' as const, processingBaseline}
                  : {kind: 'asset-scale-offset' as const};
            const useCoastalMask = shifted && name === 'coastal';
            const coefficients =
              name !== 'scl' && !raw ? {scale: useCoastalMask ? 0.0002 : 0.0001, offset: -0.1} : {};
            const validityMasks = useCoastalMask
              ? (() => {
                  const rowStride = nativeWidth * 2 + 1;
                  const data = new Uint8Array(nativeHeight * rowStride + 1).fill(1);
                  // Native [1, 1] is a nonzero coastal sample at 60 m east and 0 m south.
                  data[1 + rowStride + 2] = 0;
                  return [
                    {
                      band: 0,
                      data,
                      width: nativeWidth,
                      height: nativeHeight,
                      offset: 1,
                      pixelStride: 2,
                      rowStride
                    }
                  ];
                })()
              : undefined;
            const flat = cohortIndex === 0 && sliceIndex === 0 && name === 'red';
            return {
              name,
              href: `${itemHref}/${name}.tif`,
              encoding,
              window: [
                2 + firstEast / resolution + 6,
                2 + firstSouth / resolution + 6,
                2 + firstEast / resolution + 6 + nativeWidth,
                2 + firstSouth / resolution + 6 + nativeHeight
              ],
              raster: {
                width: nativeWidth,
                height: nativeHeight,
                bandCount: 1,
                dtype: 'uint16',
                data: flat ? values : [values],
                noData: 0,
                validityMasks,
                crs: FIXTURE_CRS,
                pixelRegistration: 'area',
                transform: [resolution, 0, west + firstEast, 0, -resolution, north - firstSouth],
                bands: [{index: 0, dtype: 'uint16', ...coefficients}]
              }
            };
          })
        };
      })
    }))
  };
}
