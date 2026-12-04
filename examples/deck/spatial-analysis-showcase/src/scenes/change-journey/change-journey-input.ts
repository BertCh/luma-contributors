// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NumericRasterData} from '@loaders.gl/core/loader-utils';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {readCogWindow, type CogWindow} from '../../data/remote/cog';

export const CHANGE_JOURNEY_ID = 'change-journey';
export const CHANGE_JOURNEY_NO_ZONE = 0xffffffff;
const MAXIMUM_CELL_COUNT = 65536; // Polygon geometry and stage readback for one showcase tile.
const MAXIMUM_ACQUISITION_COUNT = 64; // Bounds aggregate COG input staging and graph size.
const MAXIMUM_SLICE_COUNT = 32; // Bounds the cell-major stack and the monitoring fit.
const MAXIMUM_PERIOD_ACQUISITION_COUNT = 8; // Bounds the per-cell composite reduction.
const MAXIMUM_ZONE_COUNT = 65536;
const FLOAT32_MINIMUM_NORMAL = 2 ** -126;

export type ChangeJourneyAcquisition = {
  /** Stable provenance identity, independent of an asset URL or its credentials. */
  datasetId: string;
  /** COG URL or an in-memory COG. The reference implementation reads native tiled IFD 0. */
  source: string | Blob;
  window: CogWindow;
  /** Native band index, zero-based. */
  band: number;
  /** Acquisition instant as Unix milliseconds. */
  timeMilliseconds: number;
};

export type ChangeJourneyPeriod = {
  /** Strictly increasing composite end time in Unix milliseconds. */
  timeMilliseconds: number;
  /** Acquisitions after the prior period's end through this period's end, in time order. Ties retain input order. */
  acquisitions: readonly ChangeJourneyAcquisition[];
};

export type ChangeJourneyInput = {
  grid: GPURasterMetadata;
  periods: readonly ChangeJourneyPeriod[];
  /** Number of leading composites reserved for the fixed, intercept-only history. */
  historySliceCount: number;
  /** Fraction of usable history observations in the OLS-MOSUM window, in (0, 1]. */
  bandwidth?: number;
  /** Positive BFAST boundary multiplier, supplied for the monitoring design. */
  criticalValue: number;
  /** Defaults to one slot per cell. A smaller budget can withhold the vector export. */
  polygonCapacity?: number;
  zones: {
    datasetId: string;
    /** Administrative IDs in dense row order. Include zones with zero changed or assigned cells. */
    ids: readonly string[];
    /** Center-assigned zone row per cell on grid, or 0xffffffff for unassigned. */
    rows: Uint32Array;
  };
};

function isIdentity(value: string): boolean {
  return typeof value === 'string' && value.trim().length > 0;
}

/** Captures and validates the static journey plan before starting a read or allocating GPU resources. */
export function planChangeJourney(input: ChangeJourneyInput) {
  const {periods, zones, historySliceCount, criticalValue} = input;
  const grid = structuredClone(input.grid);
  const {width, height, affine, coordinateReferenceSystem} = grid;
  const cellCount = width * height;
  const bandwidth = Math.fround(input.bandwidth ?? 0.25);
  const polygonCapacity = input.polygonCapacity ?? cellCount;
  validateCapacity(CHANGE_JOURNEY_ID, 'grid.width', width, 1, MAXIMUM_CELL_COUNT);
  validateCapacity(CHANGE_JOURNEY_ID, 'grid.height', height, 1, MAXIMUM_CELL_COUNT);
  validateCapacity(CHANGE_JOURNEY_ID, 'grid cell count', cellCount, 1, MAXIMUM_CELL_COUNT);
  validateRequirement(
    CHANGE_JOURNEY_ID,
    affine.length === 6 && affine.every(Number.isFinite) && grid.pixelInterpretation === 'area',
    'grid must have a six-value finite affine and area registration'
  );
  const cellArea = Math.abs(affine[0] * affine[4] - affine[1] * affine[3]);
  validateRequirement(
    CHANGE_JOURNEY_ID,
    Math.fround(cellArea) >= FLOAT32_MINIMUM_NORMAL &&
      Number.isFinite(Math.fround(cellArea * cellCount)),
    'grid.affine must give a normal float32 cell area and finite total area'
  );
  const authority = coordinateReferenceSystem?.authority;
  validateRequirement(
    CHANGE_JOURNEY_ID,
    typeof authority === 'string' && authority.trim().length > 0,
    'grid.coordinateReferenceSystem.authority must name the shared COG CRS'
  );
  validateCapacity(CHANGE_JOURNEY_ID, 'periods.length', periods.length, 3, MAXIMUM_SLICE_COUNT);
  validateCapacity(
    CHANGE_JOURNEY_ID,
    'historySliceCount',
    historySliceCount,
    2,
    periods.length - 1
  );
  validateRequirement(
    CHANGE_JOURNEY_ID,
    bandwidth > 0 && bandwidth <= 1,
    'bandwidth must encode float32 in (0, 1]'
  );
  validateFiniteNumber(CHANGE_JOURNEY_ID, 'criticalValue', criticalValue, FLOAT32_MINIMUM_NORMAL);
  validateCapacity(CHANGE_JOURNEY_ID, 'polygonCapacity', polygonCapacity, 1, cellCount);

  const zoneIds = Array.from(zones.ids);
  validateCapacity(CHANGE_JOURNEY_ID, 'zones.ids.length', zoneIds.length, 1, MAXIMUM_ZONE_COUNT);
  validateRequirement(
    CHANGE_JOURNEY_ID,
    isIdentity(zones.datasetId) &&
      zoneIds.every(isIdentity) &&
      new Set(zoneIds).size === zoneIds.length,
    'zones must have a nonempty datasetId and unique nonempty IDs'
  );
  validateRequirement(
    CHANGE_JOURNEY_ID,
    zones.rows instanceof Uint32Array &&
      zones.rows.length === cellCount &&
      zones.rows.every(row => row < zoneIds.length || row === CHANGE_JOURNEY_NO_ZONE),
    'zones.rows must contain one supplied zone row or 0xffffffff per grid cell'
  );

  let previousPeriodTime = -Infinity;
  let acquisitionCount = 0;
  const capturedPeriods = periods.map(({timeMilliseconds, acquisitions}, periodRow) => {
    const periodStart = previousPeriodTime;
    validateRequirement(
      CHANGE_JOURNEY_ID,
      Number.isSafeInteger(timeMilliseconds) &&
        Math.abs(timeMilliseconds) <= 8.64e15 &&
        timeMilliseconds > previousPeriodTime,
      'periods must have strictly increasing Unix millisecond dates within the Date range'
    );
    previousPeriodTime = timeMilliseconds;
    validateCapacity(
      CHANGE_JOURNEY_ID,
      `periods[${periodRow}].acquisitions.length`,
      acquisitions.length,
      1,
      MAXIMUM_PERIOD_ACQUISITION_COUNT
    );
    acquisitionCount += acquisitions.length;
    let previousAcquisitionTime = periodStart;
    const capturedAcquisitions = acquisitions.map(acquisition => {
      const {datasetId, source, band, window} = acquisition;
      const [left, top, right, bottom] = window;
      validateRequirement(
        CHANGE_JOURNEY_ID,
        isIdentity(datasetId),
        'acquisitions.datasetId must be nonempty'
      );
      validateRequirement(
        CHANGE_JOURNEY_ID,
        (typeof source === 'string' && source.trim().length > 0) || source instanceof Blob,
        'acquisitions.source must be a nonempty COG URL or a Blob'
      );
      validateCapacity(CHANGE_JOURNEY_ID, 'acquisitions.band', band, 0, 0xffffffff);
      validateRequirement(
        CHANGE_JOURNEY_ID,
        window.length === 4 &&
          window.every(Number.isSafeInteger) &&
          left >= 0 &&
          top >= 0 &&
          right > left &&
          bottom > top &&
          (right - left) * (bottom - top) <= MAXIMUM_CELL_COUNT,
        `acquisitions.window must be a nonempty native pixel window of at most ${MAXIMUM_CELL_COUNT} cells`
      );
      validateRequirement(
        CHANGE_JOURNEY_ID,
        Number.isSafeInteger(acquisition.timeMilliseconds) &&
          Math.abs(acquisition.timeMilliseconds) <= 8.64e15,
        'acquisitions.timeMilliseconds must be an integer within the Date range'
      );
      validateRequirement(
        CHANGE_JOURNEY_ID,
        acquisition.timeMilliseconds > periodStart &&
          acquisition.timeMilliseconds <= timeMilliseconds,
        'acquisitions.timeMilliseconds must fall after the prior period end and at or before this period end'
      );
      validateRequirement(
        CHANGE_JOURNEY_ID,
        acquisition.timeMilliseconds >= previousAcquisitionTime,
        'acquisitions.timeMilliseconds must be in nondecreasing order within each period'
      );
      previousAcquisitionTime = acquisition.timeMilliseconds;
      return {...acquisition, window: [...window] as CogWindow};
    });
    return {timeMilliseconds, acquisitions: capturedAcquisitions};
  });
  validateCapacity(
    CHANGE_JOURNEY_ID,
    'acquisition count',
    acquisitionCount,
    3,
    MAXIMUM_ACQUISITION_COUNT
  );

  return {
    grid,
    cellArea,
    cellCount,
    authority,
    bandwidth,
    criticalValue,
    historySliceCount,
    polygonCapacity,
    periods: capturedPeriods,
    zones: {datasetId: zones.datasetId, ids: zoneIds, rows: new Uint32Array(zones.rows)}
  };
}

/** Use the same native tile and packed-pixel paths for URLs and in-memory COGs. */
export async function loadChangeJourneyWindows(
  plan: ReturnType<typeof planChangeJourney>,
  signal?: AbortSignal
): Promise<NumericRasterData[][]> {
  const periods: NumericRasterData[][] = [];
  for (const period of plan.periods) {
    const rasters: NumericRasterData[] = [];
    for (const {source, window, band} of period.acquisitions) {
      const {raster} = await readCogWindow(source, window, {
        provider: CHANGE_JOURNEY_ID,
        bands: [band],
        signal,
        validateSource(metadata) {
          validateRequirement(
            CHANGE_JOURNEY_ID,
            metadata.transform !== undefined && metadata.pixelRegistration !== 'point',
            'acquisitions.source must expose a georeferenced native area grid'
          );
          validateRequirement(
            CHANGE_JOURNEY_ID,
            window[2] <= metadata.width && window[3] <= metadata.height,
            'acquisitions.window must stay within the native grid'
          );
          validateCapacity(CHANGE_JOURNEY_ID, 'acquisitions.band', band, 0, metadata.bandCount - 1);
        }
      });
      rasters.push(raster);
    }
    periods.push(rasters);
  }
  return periods;
}
