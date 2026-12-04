// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {sampleRaster, type NumericRasterData} from '@loaders.gl/core/loader-utils';
import type {GPURasterBandCalibrationEncoding} from '@luma-contributors/analysis/raster-analysis';
import {EARTH_SEARCH} from '../../data/remote/providers';
import {
  fetchSentinelItem,
  getSentinelAsset,
  readSentinelWindow,
  SENTINEL_COLLECTION,
  type ProjectedGrid
} from '../../data/remote/sentinel';
import type {StacAsset, StacItem} from '../../data/remote/stac';

export const SENTINEL_L2A_ID = 'sentinel-l2a';
export const SENTINEL_L2A_CRS = 'EPSG:32610';
export const SENTINEL_L2A_TERMS = 'https://dataspace.copernicus.eu/terms-and-conditions';
const EARTH_SEARCH_DATASET_VERSION = 'dixie-earth-search-windows-v1';
export const SENTINEL_L2A_ATTRIBUTION =
  'Contains modified Copernicus Sentinel data (2021–2023), served by Element 84 Earth Search';
export const SENTINEL_L2A_GRID: GPURasterMetadata = {
  width: 120,
  height: 72,
  affine: [10, 0, 670020, 0, -10, 4450020],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: SENTINEL_L2A_CRS}
};
export const SENTINEL_L2A_BANDS = [
  {name: 'red', resolution: 10},
  {name: 'nir', resolution: 10},
  {name: 'swir22', resolution: 20},
  {name: 'coastal', resolution: 60},
  {name: 'scl', resolution: 20}
] as const;
type BandName = (typeof SENTINEL_L2A_BANDS)[number]['name'];
type SentinelL2AEncoding = Exclude<
  GPURasterBandCalibrationEncoding,
  {kind: 'harmonized-reflectance'}
>;
export type SentinelL2ACalibrationReference = {
  referenceHref: string;
  scale: number;
  offset: number;
  samples: readonly {
    column: number;
    row: number;
    storedValue: number;
    reflectance: number;
  }[];
};
export type SentinelPixelBounds = readonly [number, number, number, number];
export type SentinelL2AAsset = {
  name: BandName;
  href: string;
  window: SentinelPixelBounds;
  raster: NumericRasterData;
  encoding?: SentinelL2AEncoding;
  /** Independent comparison for this exact asset, at native full-image pixel positions. */
  calibrationReference?: SentinelL2ACalibrationReference;
};
export type SentinelL2AAcquisition = {
  itemId: string;
  itemHref: string;
  datetime: string;
  processingBaseline: string;
  providerOffsetApplied?: boolean;
  assets: readonly SentinelL2AAsset[];
};
export type SentinelL2AInputs = {
  dataset: {
    version: string;
    attribution: string;
    terms?: string;
    calibrationReferenceVersion?: string;
  };
  grid: GPURasterMetadata;
  cohorts: readonly {
    pixelBounds: SentinelPixelBounds;
    acquisitions: readonly SentinelL2AAcquisition[];
  }[];
};
type EffectiveCalibration = {
  encoding: SentinelL2AEncoding;
  scale: number;
  offset: number;
  source:
    | 'provider-shift-flag'
    | 'explicit-asset-coefficients'
    | 'safe-baseline'
    | 'independent-safe-samples';
  reportedScale?: number;
  reportedOffset?: number;
  reference?: SentinelL2ACalibrationReference;
};

// The showcase NDVI series already identifies these four Dixie Fire scenes. Use two overlapping
// crop windows with independent sets of dates, to expose both temporal and spatial decisions.
const COHORTS = [
  {
    pixelBounds: [0, 0, 84, 72],
    itemIds: ['S2B_10TFK_20210713_0_L2A', 'S2B_10TFK_20210921_0_L2A']
  },
  {
    pixelBounds: [48, 0, 120, 72],
    itemIds: ['S2A_10TFK_20220623_0_L2A', 'S2B_10TFK_20230713_0_L2A']
  }
] as const;
const NATIVE_HALO_METRES = 60;
const SENTINEL_QUANTIFICATION_GAIN = 0.0001;
const OFFSET_BASELINE = '04.00';
const BASELINE_PATTERN = /^[0-9]{2}\.[0-9]{2}$/;
const REFERENCE_REFLECTANCE_TOLERANCE = 1e-7;

export function getSentinelL2ANativeGrid(
  grid: GPURasterMetadata,
  [left, top, right, bottom]: SentinelPixelBounds,
  resolution: number
): ProjectedGrid {
  const [, , originEast, , , originNorth] = grid.affine;
  return {
    bounds: [
      originEast + left * 10 - NATIVE_HALO_METRES,
      originNorth - bottom * 10 - NATIVE_HALO_METRES,
      originEast + right * 10 + NATIVE_HALO_METRES,
      originNorth - top * 10 + NATIVE_HALO_METRES
    ],
    width: ((right - left) * 10 + 2 * NATIVE_HALO_METRES) / resolution,
    height: ((bottom - top) * 10 + 2 * NATIVE_HALO_METRES) / resolution,
    cellSize: resolution
  };
}

/** Declare how the stored samples arrived. The effective coefficients are resolved with the payload. */
export function resolveSentinelL2AEncoding(
  id: string,
  asset: StacAsset,
  processingBaseline: string,
  providerOffsetApplied: unknown
): SentinelL2AEncoding {
  const {scale, offset} = asset['raster:bands']?.[0] ?? {};
  if (providerOffsetApplied === true) {
    validateRequirement(
      id,
      scale === undefined ||
        (typeof scale === 'number' &&
          Number.isFinite(Math.fround(scale)) &&
          Math.fround(scale) > 0),
      'asset scale must be finite float32 and greater than zero for provider-shifted DN'
    );
    validateRequirement(
      id,
      offset === undefined || (typeof offset === 'number' && Number.isFinite(Math.fround(offset))),
      'asset offset must be finite float32 when reported for provider-shifted DN'
    );
    // Preserve the reported offset, including its absence. Pinned conflicts are resolved
    // against independent samples after reading the COG.
    return {kind: 'asset-scale-offset'};
  }
  if (scale !== undefined || offset !== undefined) {
    validateRequirement(
      id,
      typeof scale === 'number' &&
        Number.isFinite(Math.fround(scale)) &&
        Math.fround(scale) > 0 &&
        typeof offset === 'number' &&
        Number.isFinite(Math.fround(offset)),
      'asset scale and offset must both be supplied as finite float32 coefficients with scale > 0'
    );
    return {kind: 'asset-scale-offset'};
  }
  validateRequirement(
    id,
    providerOffsetApplied === false && BASELINE_PATTERN.test(processingBaseline),
    'asset without scale and offset requires an unshifted provider DN and a two-component processing baseline'
  );
  return {kind: 'sentinel-2-l2a-dn', processingBaseline};
}

/** Resolve one asset using independent sampled values when available, then explicit metadata. */
function resolveSentinelL2ACalibration(
  id: string,
  asset: SentinelL2AAsset,
  acquisition: SentinelL2AAcquisition,
  requireReferenceForUnconfirmedOffset: boolean
): EffectiveCalibration | undefined {
  const {encoding, raster, calibrationReference: reference, window} = asset;
  if (encoding === undefined) return undefined;
  const {scale: reportedScale, offset: reportedOffset} = raster.bands?.[0] ?? {};
  const reported = {reportedScale, reportedOffset};
  const {processingBaseline, providerOffsetApplied} = acquisition;
  if (encoding.kind === 'sentinel-2-l2a-dn') {
    validateRequirement(
      id,
      encoding.processingBaseline === processingBaseline,
      'encoding.processingBaseline must agree with the acquisition processingBaseline'
    );
    validateRequirement(
      id,
      providerOffsetApplied !== true,
      'encoding.kind must use asset coefficients for an acquisition explicitly marked provider-shifted'
    );
  }
  if (reference) {
    validateRequirement(
      id,
      Number.isFinite(Math.fround(reference.scale)) &&
        Math.fround(reference.scale) > 0 &&
        Number.isFinite(Math.fround(reference.offset)) &&
        typeof reference.referenceHref === 'string' &&
        reference.referenceHref.length > 0,
      'calibrationReference must provide a reference URL and finite float32 coefficients with scale > 0'
    );
    validateRequirement(
      id,
      reference.samples.length >= 2 &&
        reference.samples.length <= 16 &&
        new Set(reference.samples.map(sample => sample.storedValue)).size >= 2 &&
        reference.samples.every(({column, row, storedValue, reflectance}) => {
          const localColumn = column - window[0];
          const localRow = row - window[1];
          if (!Number.isInteger(localColumn) || !Number.isInteger(localRow)) return false;
          const sample = sampleRaster(raster, [localColumn, localRow], {bands: [0]});
          return (
            sample.valid[0] &&
            storedValue > 0 &&
            sample.values[0] === storedValue &&
            Number.isFinite(reflectance) &&
            Math.abs(storedValue * reference.scale + reference.offset - reflectance) <=
              REFERENCE_REFLECTANCE_TOLERANCE
          );
        }),
      'calibrationReference.samples must match 2–16 valid window samples with distinct DN values and their independent reflectance'
    );
    return {
      encoding: {kind: 'asset-scale-offset'},
      scale: reference.scale,
      offset: reference.offset,
      source: 'independent-safe-samples',
      reference,
      ...reported
    };
  }
  validateRequirement(
    id,
    !requireReferenceForUnconfirmedOffset ||
      processingBaseline < OFFSET_BASELINE ||
      (providerOffsetApplied === true && (reportedOffset === undefined || reportedOffset === 0)),
    'calibrationReference is required for a pinned 04.00+ Earth Search COG with ambiguous offset metadata'
  );
  if (encoding.kind === 'sentinel-2-l2a-dn') {
    return {
      encoding,
      scale: SENTINEL_QUANTIFICATION_GAIN,
      offset: processingBaseline >= OFFSET_BASELINE ? -0.1 : 0,
      source: 'safe-baseline',
      ...reported
    };
  }
  if (providerOffsetApplied === true) {
    const scale = reportedScale ?? SENTINEL_QUANTIFICATION_GAIN;
    validateRequirement(
      id,
      Number.isFinite(Math.fround(scale)) && Math.fround(scale) > 0,
      'asset scale must be finite float32 and greater than zero for provider-shifted DN'
    );
    return {encoding, scale, offset: 0, source: 'provider-shift-flag', ...reported};
  }
  validateRequirement(
    id,
    reportedScale !== undefined &&
      Number.isFinite(Math.fround(reportedScale)) &&
      Math.fround(reportedScale) > 0 &&
      reportedOffset !== undefined &&
      Number.isFinite(Math.fround(reportedOffset)),
    'asset scale and offset must both be supplied as finite float32 coefficients with scale > 0'
  );
  return {
    encoding,
    scale: reportedScale,
    offset: reportedOffset,
    source: 'explicit-asset-coefficients',
    ...reported
  };
}

export async function loadSentinelL2AInputs(
  signal?: AbortSignal,
  calibrationReferences: Readonly<Record<string, SentinelL2ACalibrationReference>> = {},
  calibrationReferenceVersion?: string
): Promise<SentinelL2AInputs> {
  const references = structuredClone(calibrationReferences);
  const cohorts: SentinelL2AInputs['cohorts'][number][] = [];
  for (const {pixelBounds, itemIds} of COHORTS) {
    const acquisitions: SentinelL2AAcquisition[] = [];
    for (const itemId of itemIds) {
      const item = await fetchSentinelItem(itemId, signal);
      acquisitions.push(await readAcquisition(item, pixelBounds, references, signal));
    }
    cohorts.push({pixelBounds, acquisitions});
  }
  return {
    dataset: {
      version: EARTH_SEARCH_DATASET_VERSION,
      attribution: SENTINEL_L2A_ATTRIBUTION,
      terms: SENTINEL_L2A_TERMS,
      calibrationReferenceVersion
    },
    grid: SENTINEL_L2A_GRID,
    cohorts
  };
}

async function readAcquisition(
  item: StacItem,
  pixelBounds: SentinelPixelBounds,
  calibrationReferences: Readonly<Record<string, SentinelL2ACalibrationReference>>,
  signal?: AbortSignal
): Promise<SentinelL2AAcquisition> {
  const id = `${SENTINEL_L2A_ID} ${item.id}`;
  const itemHref = `${EARTH_SEARCH.baseUrl}/collections/${SENTINEL_COLLECTION}/items/${encodeURIComponent(item.id)}`;
  const processingBaseline = item.properties['s2:processing_baseline'];
  const datetime = item.properties['datetime'];
  const providerOffsetApplied = item.properties['earthsearch:boa_offset_applied'];
  validateRequirement(
    id,
    typeof processingBaseline === 'string' && BASELINE_PATTERN.test(processingBaseline),
    'item s2:processing_baseline must be a two-component processing baseline'
  );
  validateRequirement(
    id,
    typeof datetime === 'string' && Number.isFinite(Date.parse(datetime)),
    'item datetime must be a valid acquisition timestamp'
  );
  const assets = await Promise.all(
    SENTINEL_L2A_BANDS.map(async ({name, resolution}) => {
      const asset = getSentinelAsset(item, name);
      const assetId = `${id} ${name}`;
      const assetReference =
        asset['proj:code'] ??
        asset['proj:epsg'] ??
        item.properties['proj:code'] ??
        item.properties['proj:epsg'];
      validateRequirement(
        assetId,
        assetReference === SENTINEL_L2A_CRS || assetReference === 32610,
        `asset CRS must be ${SENTINEL_L2A_CRS}`
      );
      const transform = asset['proj:transform'];
      validateRequirement(
        assetId,
        Array.isArray(transform) &&
          transform[0] === resolution &&
          transform[4] === -resolution &&
          transform[1] === 0 &&
          transform[3] === 0 &&
          Number.isFinite(transform[2]) &&
          Number.isFinite(transform[5]),
        `asset proj:transform must describe its native north-up ${resolution} m grid`
      );
      const native = getSentinelL2ANativeGrid(SENTINEL_L2A_GRID, pixelBounds, resolution);
      const [west, south, east, north] = native.bounds;
      const calibrationReference = name === 'scl' ? undefined : calibrationReferences[asset.href];
      const encoding =
        name === 'scl'
          ? undefined
          : calibrationReference
            ? {kind: 'asset-scale-offset' as const}
            : resolveSentinelL2AEncoding(assetId, asset, processingBaseline, providerOffsetApplied);
      const source = await readSentinelWindow(asset, native, signal);
      const raster: NumericRasterData = {...source.raster, noData: source.raster.noData ?? 0};
      const window: SentinelPixelBounds = [
        (west - transform[2]) / resolution,
        (transform[5] - north) / resolution,
        (east - transform[2]) / resolution,
        (transform[5] - south) / resolution
      ];
      return {name, href: asset.href, window, encoding, raster, calibrationReference};
    })
  );
  return {
    itemId: item.id,
    itemHref,
    datetime,
    processingBaseline,
    assets,
    providerOffsetApplied:
      typeof providerOffsetApplied === 'boolean' ? providerOffsetApplied : undefined
  };
}

/** Scene limits bound COG requests, resident stage outputs and the quadratic medoid work. */
export function validateSentinelL2AInputs({dataset, grid, cohorts}: SentinelL2AInputs) {
  const id = SENTINEL_L2A_ID;
  validateRequirement(
    id,
    typeof dataset?.version === 'string' &&
      dataset.version.trim().length > 0 &&
      typeof dataset.attribution === 'string' &&
      dataset.attribution.trim().length > 0,
    'dataset must supply a nonempty version and attribution'
  );
  validateCapacity(id, 'grid.width', grid.width, 6, 240);
  validateCapacity(id, 'grid.height', grid.height, 6, 240);
  const [width, eastRotation, east, northRotation, height, north] = grid.affine;
  validateRequirement(
    id,
    width === 10 &&
      height === -10 &&
      eastRotation === 0 &&
      northRotation === 0 &&
      Number.isSafeInteger(east) &&
      Number.isSafeInteger(north) &&
      grid.coordinateReferenceSystem?.authority === SENTINEL_L2A_CRS &&
      grid.pixelInterpretation === 'area',
    `grid must be a north-up 10 m area grid in ${SENTINEL_L2A_CRS} with an integer origin`
  );
  validateCapacity(id, 'cohorts.length', cohorts.length, 2, 2);
  const requireReferenceForUnconfirmedOffset = dataset.version === EARTH_SEARCH_DATASET_VERSION;
  const calibrations: (EffectiveCalibration | undefined)[][][] = [];
  for (const [cohortIndex, {pixelBounds, acquisitions}] of cohorts.entries()) {
    const cohortId = `${id} cohort[${cohortIndex}]`;
    const [left, top, right, bottom] = pixelBounds;
    validateRequirement(
      cohortId,
      pixelBounds.length === 4 &&
        pixelBounds.every(edge => Number.isSafeInteger(edge) && edge % 6 === 0) &&
        left >= 0 &&
        top >= 0 &&
        right > left &&
        bottom > top &&
        right <= grid.width &&
        bottom <= grid.height,
      'pixelBounds must be a nonempty rectangle inside grid with all edges on the 60 m lattice'
    );
    validateCapacity(cohortId, 'acquisitions.length', acquisitions.length, 2, 4);
    const cohortCalibrations: (EffectiveCalibration | undefined)[][] = [];
    for (const [acquisitionIndex, acquisition] of acquisitions.entries()) {
      const acquisitionId = `${cohortId} acquisition[${acquisitionIndex}]`;
      validateRequirement(
        acquisitionId,
        BASELINE_PATTERN.test(acquisition.processingBaseline),
        'processingBaseline must be a two-component processing baseline'
      );
      validateRequirement(
        acquisitionId,
        acquisitionIndex === 0 ||
          Date.parse(acquisition.datetime) >
            Date.parse(acquisitions[acquisitionIndex - 1].datetime),
        'acquisitions must be in strictly increasing datetime order'
      );
      validateCapacity(acquisitionId, 'assets.length', acquisition.assets.length, 5, 5);
      const acquisitionCalibrations: (EffectiveCalibration | undefined)[] = [];
      for (const [bandIndex, {name, resolution}] of SENTINEL_L2A_BANDS.entries()) {
        const asset = acquisition.assets[bandIndex];
        const bandId = `${acquisitionId} ${name}`;
        validateRequirement(
          bandId,
          asset.name === name,
          `assets[${bandIndex}].name must be ${name}`
        );
        validateRequirement(
          bandId,
          (name !== 'scl') === (asset.encoding !== undefined),
          'encoding must be supplied for reflectance and omitted for SCL'
        );
        const native = getSentinelL2ANativeGrid(grid, pixelBounds, resolution);
        const {raster, window} = asset;
        const [west, , , north] = native.bounds;
        const expected = [resolution, 0, west, 0, -resolution, north];
        validateRequirement(
          bandId,
          raster.width === native.width &&
            raster.height === native.height &&
            raster.bandCount === 1 &&
            raster.crs === SENTINEL_L2A_CRS &&
            raster.pixelRegistration !== 'point' &&
            raster.transform?.length === 6 &&
            raster.transform.every((coefficient, index) => coefficient === expected[index]),
          `raster must be one area band on the expected ${resolution} m window with its 60 m halo`
        );
        validateRequirement(
          bandId,
          window.length === 4 &&
            window.every(edge => Number.isSafeInteger(edge) && edge >= 0) &&
            window[2] - window[0] === native.width &&
            window[3] - window[1] === native.height,
          'window must be a nonnegative native pixel rectangle matching raster dimensions'
        );
        acquisitionCalibrations.push(
          resolveSentinelL2ACalibration(
            bandId,
            asset,
            acquisition,
            requireReferenceForUnconfirmedOffset
          )
        );
      }
      cohortCalibrations.push(acquisitionCalibrations);
    }
    calibrations.push(cohortCalibrations);
  }
  return calibrations;
}
