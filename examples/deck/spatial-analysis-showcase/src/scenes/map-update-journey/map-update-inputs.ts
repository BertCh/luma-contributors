// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  isRasterSampleValid,
  type NumericRasterData,
  type RasterChannelDataType,
  type TypedArray
} from '@loaders.gl/core/loader-utils';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  prepareGeoArrowGeometryPort,
  resolveGeoArrowCRS
} from '@luma-contributors/analysis/geospatial-analysis';
import {type TileFeatureMergeResult} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {describeRasterWindow} from '@luma-contributors/analysis/raster-analysis';
import {normalizeCRSIdentifier} from '@math.gl/geospatial/crs';
import type * as arrow from 'apache-arrow';
import {readCogWindow, type CogWindow} from '../../data/remote/cog';

export const MAP_UPDATE_ID = 'map-update-journey';
// Bound the example to one window and the capacity-scaled polygonizer and sort scratch.
const MAXIMUM_CELL_COUNT = 65_536;
const MAXIMUM_FEATURE_COUNT = 16_384;
const MAXIMUM_CANDIDATE_CAPACITY = 262_144;
const MAXIMUM_REFERENCE_CROSSING_CAPACITY = 262_144;
const MAXIMUM_TILE_AXIS = 256;
// Every integer in this interval survives conversion to the float32 model input.
const MAXIMUM_EXACT_FLOAT32_INTEGER = 2 ** 24;
const RASTER_SAMPLE_ARRAYS = {
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  float32: Float32Array,
  float64: Float64Array
} as const;

export type MapUpdateAttribution = {id: string; attribution: string};

export type MapUpdateImagery = MapUpdateAttribution &
  (
    | {kind: 'decoded'; raster: NumericRasterData; band?: number}
    | {kind: 'cog'; url: string; provider: string; window: CogWindow; band: number}
  );

export type MapUpdateReference = MapUpdateAttribution &
  (
    | {
        kind: 'footprints';
        table: arrow.Table;
        /** Stable, unique IDs in Arrow row order. */
        featureIds: readonly string[];
        /** Native target for WKB/WKT when the geometry field is serialized. */
        encoding?: 'geoarrow.polygon' | 'geoarrow.multipolygon';
      }
    | {kind: 'tile-merge'; merge: TileFeatureMergeResult}
  );

export type MapUpdateJourneyOptions = {
  imagery: MapUpdateImagery;
  reference: MapUpdateReference;
  /** Class 1 if a valid float32-calibrated sample is strictly greater than this float32 threshold. */
  threshold: number;
  tileWidth?: number;
  tileHeight?: number;
  halo?: number;
  polygonCapacity?: number;
  ringCapacity?: number;
  vertexCapacity?: number;
  candidateCapacity?: number;
  crossingCapacity?: number;
  /** Bounding-box candidate budget per reference observation join. */
  coverageCandidateCapacity?: number;
  /** Native CRS units. Defaults to one twentieth of the smaller pixel dimension. */
  simplificationTolerance?: number;
  /** Required for a COG. Both inputs must already use this projected CRS and axis order. */
  projectedCRS?: {identifier: string; definition: Readonly<Record<string, unknown>>};
  /** Caller identity included in the exported file's provenance. */
  runId: string;
};

function nonempty(value: string): boolean {
  return typeof value === 'string' && value.trim().length > 0;
}

export function planMapUpdateJourney(options: MapUpdateJourneyOptions) {
  const {imagery, reference, projectedCRS, runId} = options;
  const id = MAP_UPDATE_ID;
  for (const [name, dataset] of [
    ['imagery', imagery],
    ['reference', reference]
  ] as const) {
    validateRequirement(id, nonempty(dataset.id), `${name}.id must be a nonempty dataset identity`);
    validateRequirement(id, nonempty(dataset.attribution), `${name}.attribution must be nonempty`);
  }
  validateRequirement(id, nonempty(runId), 'runId must be a nonempty computation identity');
  validateFiniteNumber(id, 'threshold', options.threshold);
  const threshold = Math.fround(options.threshold);
  const tileWidth = options.tileWidth ?? 128;
  const tileHeight = options.tileHeight ?? 128;
  const halo = options.halo ?? 1;
  validateCapacity(id, 'tileWidth', tileWidth, 1, MAXIMUM_TILE_AXIS);
  validateCapacity(id, 'tileHeight', tileHeight, 1, MAXIMUM_TILE_AXIS);
  validateCapacity(id, 'halo', halo, 0, Math.floor((Math.min(tileWidth, tileHeight) - 1) / 2));
  if (options.simplificationTolerance !== undefined) {
    validateFiniteNumber(id, 'simplificationTolerance', options.simplificationTolerance, 0);
  }
  if (projectedCRS) {
    validateRequirement(
      id,
      nonempty(projectedCRS.identifier) && projectedCRS.definition?.['type'] === 'ProjectedCRS',
      'projectedCRS must supply an identifier and a ProjectedCRS PROJJSON definition'
    );
  }

  let width: number;
  let height: number;
  if (imagery.kind === 'cog') {
    validateRequirement(id, Boolean(projectedCRS), 'projectedCRS is required for a COG window');
    validateCapacity(id, 'imagery.band', imagery.band, 0, 255);
    const [left, top, right, bottom] = imagery.window;
    validateRequirement(
      id,
      imagery.window.length === 4 && imagery.window.every(Number.isSafeInteger),
      'imagery.window must contain four integer pixel bounds'
    );
    width = right - left;
    height = bottom - top;
  } else {
    ({width, height} = imagery.raster);
    validateCapacity(id, 'imagery.band', imagery.band ?? 0, 0, imagery.raster.bandCount - 1);
  }
  validateCapacity(id, 'imagery width', width, 1, MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'imagery height', height, 1, MAXIMUM_CELL_COUNT);
  const cellCount = width * height;
  validateCapacity(id, 'imagery cell count', cellCount, 1, MAXIMUM_CELL_COUNT);

  const polygonCapacity = options.polygonCapacity ?? Math.min(cellCount, MAXIMUM_FEATURE_COUNT);
  const ringCapacity = options.ringCapacity ?? cellCount;
  const vertexCapacity = options.vertexCapacity ?? 5 * cellCount;
  const candidateCapacity =
    options.candidateCapacity ?? Math.min(MAXIMUM_CANDIDATE_CAPACITY, 16 * polygonCapacity);
  const crossingCapacity =
    options.crossingCapacity ?? Math.min(MAXIMUM_REFERENCE_CROSSING_CAPACITY, 4 * cellCount);
  const coverageCandidateCapacity =
    options.coverageCandidateCapacity ??
    Math.min(MAXIMUM_CANDIDATE_CAPACITY, Math.max(4096, 4 * cellCount));
  validateCapacity(
    id,
    'polygonCapacity',
    polygonCapacity,
    1,
    Math.min(cellCount, MAXIMUM_FEATURE_COUNT)
  );
  validateCapacity(id, 'ringCapacity', ringCapacity, 1, cellCount);
  validateCapacity(id, 'vertexCapacity', vertexCapacity, 1, 5 * cellCount);
  validateCapacity(id, 'candidateCapacity', candidateCapacity, 1, MAXIMUM_CANDIDATE_CAPACITY);
  validateCapacity(
    id,
    'crossingCapacity',
    crossingCapacity,
    2,
    MAXIMUM_REFERENCE_CROSSING_CAPACITY
  );
  validateCapacity(
    id,
    'coverageCandidateCapacity',
    coverageCandidateCapacity,
    1,
    MAXIMUM_CANDIDATE_CAPACITY
  );

  if (reference.kind === 'tile-merge') {
    const {status, table, features, spatialContext} = reference.merge;
    validateRequirement(
      id,
      status.complete === 1 &&
        status.overflow === 0 &&
        status.candidateOverflow === 0 &&
        status.unresolvedCount === 0 &&
        status.approximation === 0,
      'reference.merge.status must certify complete, exact tile merging with no loss'
    );
    validateRequirement(
      id,
      status.count === table.numRows && features.length === table.numRows,
      'reference.merge count and features must match its table row count'
    );
    validateRequirement(
      id,
      spatialContext.coordinateSpace === 'planar',
      'reference.merge.spatialContext must be planar'
    );
  }
  const table = reference.kind === 'tile-merge' ? reference.merge.table : reference.table;
  validateCapacity(id, 'reference table row count', table.numRows, 0, MAXIMUM_FEATURE_COUNT);
  validateReferenceCertificate(table);
  const referenceIds =
    reference.kind === 'tile-merge'
      ? reference.merge.features.map(({identity}) => {
          validateRequirement(
            id,
            identity !== null,
            'reference.merge features must have stable identities'
          );
          // Include provider, layer, and the typed ID so IDs from distinct sources cannot collide.
          return JSON.stringify([identity.provider, identity.layer, identity.featureId]);
        })
      : Array.from(reference.featureIds);
  validateRequirement(
    id,
    referenceIds.length === table.numRows &&
      referenceIds.every(nonempty) &&
      new Set(referenceIds).size === referenceIds.length,
    'reference feature IDs must be unique and nonempty, with one ID per table row'
  );

  return {
    width,
    height,
    cellCount,
    threshold,
    tileWidth,
    tileHeight,
    halo,
    polygonCapacity,
    ringCapacity,
    vertexCapacity,
    candidateCapacity,
    crossingCapacity,
    coverageCandidateCapacity,
    table,
    referenceIds
  };
}

export async function prepareMapUpdateInputs(
  options: MapUpdateJourneyOptions,
  signal?: AbortSignal
) {
  const {imagery, reference, projectedCRS, runId, simplificationTolerance} = options;
  const coordinateSystem = projectedCRS && structuredClone(projectedCRS);
  const attribution = [imagery, reference].map(({id, attribution}) => ({id, attribution}));
  const referenceEncoding = reference.kind === 'footprints' ? reference.encoding : undefined;
  const plan = planMapUpdateJourney(options);
  const mergeFrame =
    reference.kind === 'tile-merge' && reference.merge.spatialContext.frame
      ? structuredClone(reference.merge.spatialContext.frame)
      : undefined;
  const windowOptions = {
    bands: [imagery.kind === 'decoded' ? (imagery.band ?? 0) : 0],
    // The COG loader path already applies source alpha when preparing the selected band.
    ...(imagery.kind === 'cog' ? {alphaBand: null} : {})
  };
  const raster =
    imagery.kind === 'decoded'
      ? snapshotRasterWindow(imagery.raster)
      : (
          await readCogWindow(imagery.url, imagery.window, {
            provider: imagery.provider,
            bands: [imagery.band],
            signal
          })
        ).raster;
  signal?.throwIfAborted();

  const id = MAP_UPDATE_ID;
  const {grid, bands} = describeRasterWindow(raster, windowOptions, id);
  validateRequirement(
    id,
    grid.width === plan.width && grid.height === plan.height,
    'imagery dimensions must match the requested full-resolution window'
  );
  const [stepX, shearX, originX, shearY, stepY, originY] = grid.affine;
  validateRequirement(
    id,
    shearX === 0 &&
      shearY === 0 &&
      Math.fround(stepX) > 0 &&
      Math.fround(stepY) !== 0 &&
      Number.isFinite(Math.fround(stepX)) &&
      Number.isFinite(Math.fround(stepY)),
    'imagery affine must be axis-aligned with an eastward column axis and finite nonzero float32 steps'
  );

  const {authority, projectionJson, wellKnownText} = grid.coordinateReferenceSystem ?? {};
  validateRequirement(
    id,
    !grid.coordinateReferenceSystem || Boolean(coordinateSystem),
    'projectedCRS is required when imagery declares a CRS'
  );
  if (coordinateSystem) {
    validateProjectionIdentity(
      coordinateSystem.identifier,
      getProjectionIdentity(coordinateSystem.definition),
      'projectedCRS.definition'
    );
    for (const declaration of [authority, projectionJson, wellKnownText]) {
      if (declaration)
        validateCRSDeclaration(coordinateSystem.identifier, declaration, 'imagery CRS');
    }
    if (mergeFrame?.crs)
      validateCRSDeclaration(coordinateSystem.identifier, mergeFrame.crs, 'reference.merge CRS');
  }

  const localOrigin = [originX, originY] as const;
  const localGrid = {...grid, affine: [stepX, 0, 0, 0, stepY, 0] as const};
  const cellSize = Math.min(stepX, Math.abs(stepY));
  const relativeMerge =
    mergeFrame?.anchor === 'relative-origin' ||
    (mergeFrame?.anchor === undefined && mergeFrame?.precision === 'float32-origin-relative');
  validateRequirement(
    id,
    mergeFrame === undefined ||
      (mergeFrame.kind === 'crs' &&
        mergeFrame.anchor !== 'projection-center' &&
        (!relativeMerge ||
          (mergeFrame.origin?.length === 2 && mergeFrame.origin.every(Number.isFinite)))),
    'reference.merge frame must use a shared planar CRS with a finite XY relative origin when rebased'
  );
  if (mergeFrame?.crs)
    validateRequirement(
      id,
      coordinateSystem !== undefined,
      'projectedCRS is required when reference.merge declares a CRS'
    );
  const [mergeEast, mergeNorth] = relativeMerge ? mergeFrame!.origin! : [0, 0];
  const referenceOrigin = [originX - mergeEast, originY - mergeNorth] as const;
  const preparedReference = prepareGeoArrowGeometryPort(plan.table, {
    localOrigin: referenceOrigin,
    encoding: referenceEncoding,
    maximumAbsoluteError: cellSize / 64,
    ...(coordinateSystem
      ? {
          frame: {
            id,
            kind: 'crs' as const,
            crs: coordinateSystem.identifier,
            anchor: 'relative-origin' as const,
            origin: [...referenceOrigin] as [number, number]
          }
        }
      : {})
  });
  const {geometry, validity, frame, precision} = preparedReference;
  validateRequirement(
    id,
    geometry.kind === 'polygons',
    'reference table must contain polygon geometry'
  );
  validateRequirement(
    id,
    validity.every(
      (valid, row) => valid === 1 && geometry.featureOffsets[row] < geometry.featureOffsets[row + 1]
    ),
    'reference footprints must be nonnull and nonempty'
  );
  for (let polygon = 0; polygon + 1 < geometry.polygonOffsets.length; polygon++) {
    const shell = geometry.polygonOffsets[polygon];
    validateRequirement(
      id,
      shell < geometry.polygonOffsets[polygon + 1] &&
        geometry.ringOffsets[shell + 1] - geometry.ringOffsets[shell] >= 3,
      'reference polygons must have a nonempty exterior ring with at least three positions'
    );
  }
  validateRequirement(
    id,
    precision.collapsedPositionCount === 0,
    'reference footprints must retain distinct vertices in the local float32 frame'
  );
  const referenceCRS = frame.metadata?.['crs'];
  if (referenceCRS != null) {
    validateRequirement(
      id,
      coordinateSystem !== undefined,
      'projectedCRS is required when reference declares a CRS'
    );
    validateCRSDeclaration(coordinateSystem.identifier, referenceCRS, 'reference geometry CRS');
  }
  validateIntegerSource(raster, bands[0].payloadBandIndex);
  const pixelCorner = grid.pixelInterpretation === 'area' ? 0 : -0.5;
  const firstX = pixelCorner * stepX;
  const lastX = (grid.width + pixelCorner) * stepX;
  const firstY = pixelCorner * stepY;
  const lastY = (grid.height + pixelCorner) * stepY;
  const storedReferenceWithinWindow = validity.map((_, feature) => {
    const firstRing = geometry.polygonOffsets[geometry.featureOffsets[feature]];
    const endRing = geometry.polygonOffsets[geometry.featureOffsets[feature + 1]];
    for (
      let vertex = geometry.ringOffsets[firstRing];
      vertex < geometry.ringOffsets[endRing];
      vertex++
    ) {
      const east = geometry.positions[2 * vertex];
      const north = geometry.positions[2 * vertex + 1];
      if (
        east < firstX ||
        east > lastX ||
        north < Math.min(firstY, lastY) ||
        north > Math.max(firstY, lastY)
      )
        return 0;
    }
    return 1;
  });
  return {
    ...plan,
    raster,
    windowOptions,
    inputFormat: bands[0].format,
    grid,
    localGrid,
    localOrigin,
    preparedReference,
    storedReferenceWithinWindow,
    attribution,
    coordinateSystem,
    runId,
    simplificationTolerance: simplificationTolerance ?? cellSize / 20,
    cellSize
  };
}

function snapshotRasterWindow(raster: NumericRasterData): NumericRasterData {
  const {
    width,
    height,
    bandCount,
    interleaved,
    noData,
    crs,
    transform,
    pixelRegistration,
    bands,
    validityMasks,
    overview,
    nativeResolution,
    overzoom
  } = raster;
  const fields = {
    ...structuredClone({
      width,
      height,
      bandCount,
      interleaved,
      noData,
      crs,
      transform,
      pixelRegistration,
      bands,
      overview,
      nativeResolution,
      overzoom
    }),
    validityMasks: validityMasks?.map((mask, index) => {
      validateRequirement(
        MAP_UPDATE_ID,
        ArrayBuffer.isView(mask.data) &&
          Object.prototype.toString.call(mask.data) === '[object Uint8Array]',
        `imagery raster.validityMasks[${index}].data must be a Uint8Array`
      );
      return {...mask, data: new Uint8Array(mask.data)};
    })
  };
  // Typed array constructors copy samples from Buffer views and SharedArrayBuffer-backed planes.
  const data = raster.data;
  if (raster.dtype === 'mixed') {
    return {
      ...fields,
      dtype: 'mixed',
      interleaved: false,
      bands: fields.bands!,
      data: raster.data.map((plane, band) =>
        copyRasterPlane(plane, fields.bands?.[band]?.dtype, band)
      )
    };
  }
  const dtype = raster.dtype;
  return {
    ...fields,
    dtype,
    data: Array.isArray(data)
      ? data.map((plane, band) => copyRasterPlane(plane, dtype, band))
      : copyRasterPlane(data, dtype, 0)
  };
}

function copyRasterPlane(
  plane: TypedArray,
  dtype: RasterChannelDataType | undefined,
  band: number
): TypedArray {
  const name = `imagery raster.data for payload band ${band}`;
  validateRequirement(
    MAP_UPDATE_ID,
    dtype !== undefined && Object.hasOwn(RASTER_SAMPLE_ARRAYS, dtype),
    `${name} must declare a supported sample type`
  );
  const SampleArray = RASTER_SAMPLE_ARRAYS[dtype];
  const tag = Object.prototype.toString.call(plane);
  validateRequirement(
    MAP_UPDATE_ID,
    ArrayBuffer.isView(plane) &&
      (tag === `[object ${SampleArray.name}]` ||
        (dtype === 'uint8' && tag === '[object Uint8ClampedArray]')),
    `${name} must be a ${dtype} typed array`
  );
  return new SampleArray(plane);
}

function validateIntegerSource(raster: NumericRasterData, bandIndex: number): void {
  const dtype = raster.bands?.[bandIndex]?.dtype ?? raster.dtype;
  if (dtype !== 'uint32' && dtype !== 'int32') return;
  const data = raster.data;
  const planar = Array.isArray(data);
  const cellCount = raster.width * raster.height;
  const samples = planar ? data[bandIndex] : data;
  const stride = raster.interleaved ? raster.bandCount : 1;
  const start = planar ? 0 : raster.interleaved ? bandIndex : bandIndex * cellCount;
  for (let cell = 0; cell < cellCount; cell++) {
    const sample = samples[start + cell * stride];
    validateRequirement(
      MAP_UPDATE_ID,
      Math.abs(sample) <= MAXIMUM_EXACT_FLOAT32_INTEGER ||
        !isRasterSampleValid(
          raster,
          cell % raster.width,
          Math.floor(cell / raster.width),
          bandIndex
        ),
      `imagery 32-bit integer samples must lie within ±${MAXIMUM_EXACT_FLOAT32_INTEGER} where valid`
    );
  }
}

function validateReferenceCertificate(table: arrow.Table): void {
  const serialized = table.schema.metadata.get('luma-contributors:geometry-status');
  if (serialized === undefined) return;
  let value: unknown;
  try {
    value = JSON.parse(serialized);
  } catch {
    validateRequirement(MAP_UPDATE_ID, false, 'reference geometry-status must be a JSON object');
  }
  validateRequirement(
    MAP_UPDATE_ID,
    value !== null && typeof value === 'object' && !Array.isArray(value),
    'reference geometry-status must be a JSON object'
  );
  const status = value as Record<string, unknown>;
  const countMatches = (name: string, count: number | undefined) =>
    status[name] === undefined || (count !== undefined && status[name] === count);
  const validCount = (name: string) => {
    const count = status[name];
    validateRequirement(
      MAP_UPDATE_ID,
      count === undefined ||
        (typeof count === 'number' && Number.isInteger(count) && count >= 0 && count <= 0xffffffff),
      `reference geometry-status.${name} must be a uint32 count`
    );
    return count;
  };
  const lossFields = [
    'overflow',
    'candidateOverflow',
    'inputIncomplete',
    'unresolvedCount',
    'invalidCount',
    'iterationLimitReached'
  ];
  validateRequirement(
    MAP_UPDATE_ID,
    status['approximation'] === undefined || status['approximation'] === 0,
    'reference geometry-status.approximation must be zero when supplied'
  );
  validateRequirement(
    MAP_UPDATE_ID,
    status['complete'] === 1 &&
      (status['converged'] === undefined || status['converged'] === 1) &&
      lossFields.every(name => status[name] === undefined || status[name] === 0) &&
      countMatches('count', table.numRows) &&
      countMatches('requiredCount', table.numRows) &&
      countMatches('requiredRingCount', validCount('ringCount')) &&
      countMatches('requiredVertexCount', validCount('vertexCount')),
    'reference geometry-status must certify a complete table with no loss'
  );
}

function validateCRSDeclaration(expected: string, declaration: unknown, path: string): void {
  // The shared resolver reconciles root WKT ID/AUTHORITY, PROJJSON and authority strings.
  const {crs} = resolveGeoArrowCRS(
    `${MAP_UPDATE_ID} ${path}`,
    {crs: declaration},
    undefined,
    expected
  );
  const identifier =
    typeof crs === 'string' && /^[A-Za-z][A-Za-z0-9_-]*:[A-Za-z0-9_.-]+$/.test(crs)
      ? crs
      : getProjectionIdentity(crs);
  if (identifier) validateProjectionIdentity(expected, identifier, path);
}

function getProjectionIdentity(definition: unknown): string | undefined {
  const identity = (definition as {id?: {authority?: unknown; code?: unknown}} | undefined)?.id;
  return typeof identity?.authority === 'string' &&
    (typeof identity.code === 'number' || typeof identity.code === 'string')
    ? `${identity.authority}:${identity.code}`
    : undefined;
}

function validateProjectionIdentity(expected: string, supplied: string | undefined, path: string) {
  validateRequirement(
    MAP_UPDATE_ID,
    supplied !== undefined && normalizeCRSIdentifier(supplied) === normalizeCRSIdentifier(expected),
    `${path} must identify projectedCRS.identifier (${expected})`
  );
}
