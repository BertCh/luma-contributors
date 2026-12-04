// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  parseLASMetadata,
  type LASHeader,
  type LASLoaderOptions
} from '@loaders.gl/pointclouds/las/api';
import {LASColumnLoader} from '@loaders.gl/pointclouds/las/bundled';
import {
  LASPointCloud,
  type LASPointCloudFrame,
  type LASPointCloudOptions
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {LoadedDataset} from '../../data/catalog';

export const LIDAR_JOURNEY_ID = 'lidar-journey';
export const KING_COUNTY_ORIGIN = [-122.33976786609728, 47.595888866686835] as const;
export const KING_COUNTY_SOURCE_ID = 'USGS_LPC_WA_KingCounty_2021_B21_King_2282:lidar-ground-v1';
export const LIDAR_HEIGHT_THRESHOLD = 2;
export const LIDAR_PERCENTILES = [0.5, 0.95] as const;
export const MISSING_LIDAR_ROW = 0xffffffff;
// Covers the shipped 116,213-row sample. The scene is a bounded plot, not a full tile decoder.
const MAXIMUM_POINT_COUNT = 131_072;
const LAS_BATCH_ROWS = 8192;
// The crown chain uses the reference FIFO watershed.
const MAXIMUM_CELL_COUNT = 16_384;
// Bounds the number of command graphs and readbacks in the hosted roof stage.
const MAXIMUM_ROOF_WINDOWS = 4;

export type LidarJourneyGrid = {
  origin: readonly [number, number];
  cellSize: number;
  width: number;
  height: number;
};

export type LidarRoofWindow = {
  id: string;
  /** Half-open [west, south, east, north] in the same local metres as positions. */
  bounds: readonly [number, number, number, number];
  /** 6 uses ASPRS building returns. 1 permits unclassified candidates for a selected patch. */
  classification: 1 | 6;
};

export type LidarJourneyOptions = {
  sourceId: string;
  grid: LidarJourneyGrid;
  roofWindows: readonly LidarRoofWindow[];
  /** If supplied, maps local XY metres to longitude/latitude for drawing and vector export. */
  projectToLongitudeLatitude?: (east: number, north: number) => [number, number];
};

export type LidarJourneyColumns = {
  /** Packed local XYZ in metres. */
  positions: Float32Array;
  classifications: Uint32Array;
  /** Unique input-tile row IDs, before any classification filter. Defaults to row order. */
  sourceRows?: Uint32Array;
  returnNumber?: Uint32Array;
};

/** Prepared plot. Treat its packed columns as read-only while a journey runs. */
export type LidarJourneyInput = ReturnType<typeof prepareLidarJourneyInput> & {
  readonly lasFrame?: LASPointCloudFrame;
  readonly projectionOrigin?: readonly [number, number];
  readonly verticalDatum?: string;
};

function prepareRasterAxis(origin: number, cellSize: number, length: number, axis: string) {
  const faces = Array.from({length: length + 1}, (_, index) => origin + index * cellSize);
  const centres = Float32Array.from({length}, (_, index) => origin + (index + 0.5) * cellSize);
  // Ground and Height take an approximate quotient. Verify the float32 centre is safely inside
  // the same exact and approximate cell before sending any position through either contributor.
  validateRequirement(
    LIDAR_JOURNEY_ID,
    centres.every((centre, index) => {
      const approximateCell = Math.fround(Math.fround(centre - origin) / cellSize);
      return (
        centre > faces[index] &&
        centre < faces[index + 1] &&
        approximateCell >= index + 0.25 &&
        approximateCell <= index + 0.75
      );
    }),
    `grid.${axis} cell centres must lie inside the middle half of their float32 lookup cells`
  );
  return {faces, centres};
}

/** Find the cell from ordered faces without rounding a point-minus-origin difference. */
function findRasterCell(faces: readonly number[], coordinate: number): number {
  let lower = 0;
  let upper = faces.length - 1;
  while (upper - lower > 1) {
    const middle = (lower + upper) >>> 1;
    if (coordinate < faces[middle]) upper = middle;
    else lower = middle;
  }
  return lower;
}

/** Snapshot and filter a bounded plot prepared by the LAS adapter or the showcase dataset. */
export function prepareLidarJourneyInput(
  columns: LidarJourneyColumns,
  options: LidarJourneyOptions
) {
  const id = LIDAR_JOURNEY_ID;
  const {sourceId, roofWindows, projectToLongitudeLatitude} = options;
  validateRequirement(
    id,
    typeof sourceId === 'string' && sourceId.trim().length > 0,
    'sourceId must be a nonempty string'
  );
  const {positions, classifications, sourceRows, returnNumber} = columns;
  const sourcePointCount = positions.length / 3;
  validateCapacity(id, 'positions XYZ row count', sourcePointCount, 1, MAXIMUM_POINT_COUNT);
  for (const [name, column] of Object.entries({classifications, sourceRows, returnNumber})) {
    validateRequirement(
      id,
      column === undefined || column.length === sourcePointCount,
      `${name} length must equal positions XYZ row count (${sourcePointCount})`
    );
  }
  const {
    origin: [west, south],
    cellSize,
    width,
    height
  } = options.grid;
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'grid cell count', width * height, 1, MAXIMUM_CELL_COUNT);
  validateFiniteNumber(id, 'grid.cellSize', cellSize, 0.25, 8);
  for (const [name, value] of [
    ['origin[0]', west],
    ['origin[1]', south],
    ['cellSize', cellSize]
  ] as const) {
    validateRequirement(
      id,
      Number.isFinite(value) && Math.fround(value) === value,
      `grid.${name} must be exactly representable in float32`
    );
  }
  const east = west + width * cellSize;
  const north = south + height * cellSize;
  validateRequirement(
    id,
    east > west && north > south && Math.fround(east) === east && Math.fround(north) === north,
    'grid extent must be positive with terminal edges exactly representable in float32'
  );
  const eastAxis = prepareRasterAxis(west, cellSize, width, 'width');
  const northAxis = prepareRasterAxis(south, cellSize, height, 'height');
  const grid = Object.freeze({
    origin: Object.freeze([west, south] as const),
    cellSize,
    width,
    height,
    rowDirection: 'north' as const
  });
  validateCapacity(id, 'roofWindows.length', roofWindows.length, 0, MAXIMUM_ROOF_WINDOWS);
  const windows = roofWindows.map((window, index) => {
    const {
      id: windowId,
      bounds: [left, bottom, right, top],
      classification
    } = window;
    validateRequirement(
      id,
      typeof windowId === 'string' &&
        windowId.trim().length > 0 &&
        roofWindows.findIndex(other => other.id === windowId) === index,
      `roofWindows[${index}].id must be a unique nonempty string`
    );
    validateRequirement(
      id,
      classification === 1 || classification === 6,
      `roofWindows[${index}].classification must be 1 or 6`
    );
    validateRequirement(
      id,
      left >= west &&
        bottom >= south &&
        right <= east &&
        top <= north &&
        right > left &&
        top > bottom,
      `roofWindows[${index}].bounds must have positive area inside grid`
    );
    validateRequirement(
      id,
      roofWindows
        .slice(0, index)
        .every(
          ({bounds}) =>
            right <= bounds[0] || top <= bounds[1] || left >= bounds[2] || bottom >= bounds[3]
        ),
      `roofWindows[${index}].bounds must have disjoint interiors`
    );
    return Object.freeze({
      id: windowId,
      bounds: Object.freeze([left, bottom, right, top] as const),
      classification
    });
  });

  const admittedRows: number[] = [];
  const identities = new Set<number>();
  for (let row = 0; row < sourcePointCount; row++) {
    const sourceRow = sourceRows?.[row] ?? row;
    validateRequirement(
      id,
      sourceRow !== MISSING_LIDAR_ROW && !identities.has(sourceRow),
      'sourceRows must be unique and below 0xffffffff'
    );
    identities.add(sourceRow);
    const [eastward, northward, elevation] = positions.subarray(row * 3, row * 3 + 3);
    const classification = classifications[row];
    if (
      classification >= 1 &&
      classification <= 6 &&
      Number.isFinite(elevation) &&
      eastward >= west &&
      eastward < east &&
      northward >= south &&
      northward < north
    ) {
      admittedRows.push(row);
    }
  }
  validateRequirement(
    id,
    admittedRows.length > 0,
    'positions must contain at least one finite in-grid class 1–6 return'
  );
  const admittedPositions = new Float32Array(admittedRows.length * 3);
  const rasterPositions = new Float32Array(admittedPositions.length);
  const cellRows = Uint32Array.from(admittedRows, (row, index) => {
    const coordinates = positions.subarray(row * 3, row * 3 + 3);
    const column = findRasterCell(eastAxis.faces, coordinates[0]);
    const northRow = findRasterCell(northAxis.faces, coordinates[1]);
    admittedPositions.set(coordinates, index * 3);
    rasterPositions.set(
      [eastAxis.centres[column], northAxis.centres[northRow], coordinates[2]],
      index * 3
    );
    return northRow * width + column;
  });
  return Object.freeze({
    sourceId,
    sourcePointCount,
    grid,
    roofWindows: Object.freeze(windows),
    projectToLongitudeLatitude,
    positions: admittedPositions,
    rasterPositions,
    cellRows,
    classifications: Uint32Array.from(admittedRows, row => classifications[row]),
    sourceRows: Uint32Array.from(admittedRows, row => sourceRows?.[row] ?? row),
    returnNumber: returnNumber && Uint32Array.from(admittedRows, row => returnNumber[row])
  });
}

/** Decode LAS or LAZ through loaders.gl and bind the plot to a local metric frame. */
export async function loadLidarJourneyLAS(
  bytes: ArrayBuffer,
  options: LidarJourneyOptions & {las: LASPointCloudOptions}
) {
  const loaderOptions: LASLoaderOptions = {
    core: {batchSize: LAS_BATCH_ROWS},
    las: {shape: 'arrow', fp64: true, columns: ['classification', 'returnNumber']}
  };
  // The public metadata reader constructs a schema without decoding or allocating point rows.
  const header = parseLASMetadata(bytes, loaderOptions);
  const declaredCount = Number(header.schema.metadata.get('las_pointsCount'));
  validateCapacity(
    LIDAR_JOURNEY_ID,
    'LAS header point count',
    declaredCount,
    1,
    MAXIMUM_POINT_COUNT
  );
  const batches = [];
  let loaderData: LASHeader | undefined;
  let decodedCount = 0;
  for await (const batch of LASColumnLoader.parseInBatches(
    [new Uint8Array(bytes)],
    loaderOptions
  )) {
    validateRequirement(
      LIDAR_JOURNEY_ID,
      'data' in batch,
      'LAS batch must contain Arrow point columns'
    );
    loaderData = batch.loaderData;
    decodedCount += batch.data.numRows;
    validateCapacity(LIDAR_JOURNEY_ID, 'decoded LAS point count', decodedCount, 0, declaredCount);
    if (batch.data.numRows > 0) batches.push(batch.data);
  }
  const [firstBatch, ...laterBatches] = batches;
  validateRequirement(
    LIDAR_JOURNEY_ID,
    firstBatch !== undefined && decodedCount === declaredCount,
    'decoded LAS point count must equal the declared count'
  );
  const cloud = new LASPointCloud(
    {data: firstBatch.concat(...laterBatches), loaderData},
    {...options.las, id: LIDAR_JOURNEY_ID}
  );
  const {metersPerUnit} = cloud.frame;
  const {classifications, returnNumber, sourceRows} = cloud.data;
  validateRequirement(
    LIDAR_JOURNEY_ID,
    classifications !== undefined,
    'LAS classification column must be present'
  );
  const positions =
    metersPerUnit === 1
      ? cloud.data.positions
      : Float32Array.from(cloud.data.positions, coordinate => coordinate * metersPerUnit);
  return {
    ...prepareLidarJourneyInput({positions, classifications, sourceRows, returnNumber}, options),
    lasFrame: cloud.frame
  };
}

/** Compute on the already shipped sample of tile 2282. Source IDs index that published sample. */
export function createKingCountyLidarJourneyInput(dataset: LoadedDataset) {
  validateRequirement(
    LIDAR_JOURNEY_ID,
    dataset.manifest.id === 'lidar-ground' && dataset.manifest.version === 1,
    'King County dataset manifest must identify lidar-ground version 1'
  );
  const projection = dataset.getProjection(KING_COUNTY_ORIGIN);
  const positions2D = dataset.projectColumn('position', KING_COUNTY_ORIGIN);
  const elevation = dataset.column<Float32Array>('elevation');
  const positions = new Float32Array(elevation.length * 3);
  for (let row = 0; row < elevation.length; row++) {
    positions[row * 3] = positions2D[row * 2];
    positions[row * 3 + 1] = positions2D[row * 2 + 1];
    positions[row * 3 + 2] = elevation[row];
  }
  const prepared = prepareLidarJourneyInput(
    {positions, classifications: dataset.column<Uint32Array>('classification')},
    {
      sourceId: KING_COUNTY_SOURCE_ID,
      grid: {origin: [-96, -96], cellSize: 2, width: 96, height: 96},
      roofWindows: [
        {id: 'west', bounds: [-64, -32, -32, 0], classification: 1},
        {id: 'central', bounds: [-32, -32, 0, 0], classification: 1},
        {id: 'east', bounds: [0, -32, 32, 0], classification: 1},
        {id: 'north', bounds: [-32, 0, 0, 32], classification: 1}
      ],
      projectToLongitudeLatitude: (eastward, northward) => projection.unproject(eastward, northward)
    }
  );
  return {...prepared, projectionOrigin: KING_COUNTY_ORIGIN, verticalDatum: 'NAVD88 Geoid18'};
}
