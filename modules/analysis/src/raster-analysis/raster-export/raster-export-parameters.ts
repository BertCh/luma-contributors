// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  GPURaster,
  makeRasterOverviewMetadata,
  type GPURasterBufferBand,
  type GPURasterMetadata,
  type GPURasterOverviewCategoricalPolicy
} from '@luma.gl/graph/gpu-raster';
import {RASTER_GRID_MAXIMUM_CELL_COUNT} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  captureConstructionFields,
  isGPUStatusDestination
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterBand} from '../raster-band-utils';
import {planRasterWindows, type RasterWindowPlan} from '../raster-window-planning/index';

const RASTER_EXPORT_ID = 'raster-export-tiles';
/** A uint32 raster axis reaches one cell in at most 32 halvings. */
const MAXIMUM_OVERVIEW_LEVELS = 32;
/** Each published overview pass dispatches an 8 by 8 workgroup. */
const OVERVIEW_WORKGROUP_AXIS = 8;
/** Default output tile cap keeps ordinary serial readbacks sized for raster writers. */
const DEFAULT_CORE_AXIS = 256;
export const RASTER_EXPORT_WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
export const RASTER_EXPORT_STATUS_COMPLETE = 1;
export const RASTER_EXPORT_STATUS_OVERFLOW = 2;
/** A power-of-two sum ceiling with headroom below the largest float32. */
export const RASTER_EXPORT_SUM_MAGNITUDE_LIMIT = 2 ** 127;
// GPU status source, GPU staging tail and CPU snapshot tail.
const TILE_STATUS_BYTE_LENGTH = 3 * RASTER_EXPORT_WORD_BYTES;
const TILE_BYTES_PER_PIXEL = 2 * RASTER_EXPORT_WORD_BYTES;

export type GPURasterExportTilesProps = {
  readonly id?: string;
  /** The standalone export grid at level zero. Parent-relative origins are rebased locally. */
  readonly grid: GPURasterMetadata;
  readonly input: GPURasterBufferBand;
  /** Concrete buffers used for the result encoding. Both need Buffer.COPY_SRC. */
  readonly valuesBuffer: Buffer;
  /** Required exactly when input.validity is present. */
  readonly validityBuffer?: Buffer;
  /** Maximum combined bytes for one tile's owned buffers and its CPU snapshot. */
  readonly maximumByteLength: number;
  readonly maximumCoreWidth?: number;
  readonly maximumCoreHeight?: number;
  /** Additional dyadic levels to request, stopping at 1 by 1. Defaults to zero. */
  readonly maximumLevels?: number;
  /** Integer overview policy. Defaults to 'mode' for integer bands. */
  readonly policy?: GPURasterOverviewCategoricalPolicy;
};

export type RasterExportScale = readonly [horizontal: number, vertical: number];
export type RasterExportLevelPlan = {
  readonly windows: RasterWindowPlan;
  /** Source pixels per output pixel along each axis of the export grid. */
  readonly scaleFromBase: RasterExportScale;
  /** Scale of the pass from the previous level into this one, or identity for level zero. */
  readonly scaleFromPrevious: RasterExportScale;
};

export function planRasterExport(inputProps: GPURasterExportTilesProps) {
  const {
    id = RASTER_EXPORT_ID,
    grid: rawGrid,
    input: rawBand,
    valuesBuffer,
    validityBuffer,
    maximumByteLength,
    maximumCoreWidth = DEFAULT_CORE_AXIS,
    maximumCoreHeight = DEFAULT_CORE_AXIS,
    maximumLevels = 0,
    policy
  } = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'input',
    'valuesBuffer',
    'validityBuffer',
    'maximumByteLength',
    'maximumCoreWidth',
    'maximumCoreHeight',
    'maximumLevels',
    'policy'
  ]);
  validateRequirement(
    RASTER_EXPORT_ID,
    typeof id === 'string' && id.length > 0,
    'id must be a nonempty string'
  );
  validateCapacity(id, 'maximumByteLength', maximumByteLength, 1, Number.MAX_SAFE_INTEGER);
  validateCapacity(id, 'maximumLevels', maximumLevels, 0, MAXIMUM_OVERVIEW_LEVELS);
  validateCapacity(id, 'maximumCoreWidth', maximumCoreWidth, 1, RASTER_GRID_MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'maximumCoreHeight', maximumCoreHeight, 1, RASTER_GRID_MAXIMUM_CELL_COUNT);

  validateRequirement(id, rawBand != null, 'input must be a packed buffer band');
  let input: ReturnType<typeof snapshotRasterBand>;
  try {
    input = snapshotRasterBand(rawBand);
  } catch (cause) {
    // The shared snapshot reads the storage discriminator. Preserve the input diagnostic
    // if malformed storage fails that read, without evaluating the caller's getter twice.
    throw new Error(`${id} input must be a packed buffer band`, {cause});
  }
  validateRequirement(id, input.storage.kind === 'buffer', 'input must be a packed buffer band');
  const band = input as GPURasterBufferBand;
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    'input.id must be a nonempty band identifier'
  );
  validateRequirement(
    id,
    band.storage.values != null,
    'input.storage.values must provide a packed scalar view'
  );
  validateRequirement(id, rawGrid != null, 'grid must supply raster metadata');
  const capturedGrid = captureConstructionFields(rawGrid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level'
  ]);
  validateRequirement(
    id,
    capturedGrid.level === undefined || capturedGrid.level === 0,
    'grid.level must be zero or omitted'
  );
  const continuous = band.format === 'float32';
  const needsPackedValidity = continuous || Boolean(band.validity);
  // The shared window planner snapshots and validates the grid, including the affine and CRS.
  const base = planRasterWindows({
    id,
    grid: {...capturedGrid, level: 0, levelZeroOrigin: [0, 0]},
    maximumByteLength,
    maximumCoreWidth,
    maximumCoreHeight,
    input: {
      bandByteWidths: [RASTER_EXPORT_WORD_BYTES],
      validity: needsPackedValidity ? 'shared' : 'none'
    },
    output: {bandByteWidths: [RASTER_EXPORT_WORD_BYTES], validity: 'shared'},
    readback: {bandByteWidths: [RASTER_EXPORT_WORD_BYTES], validity: 'shared'},
    // The CPU snapshot coexists with mapped GPU staging. Float means also publish sums/counts.
    scratch: {
      fixedByteLength: TILE_STATUS_BYTE_LENGTH,
      bytesPerCoreCell: TILE_BYTES_PER_PIXEL + (continuous ? TILE_BYTES_PER_PIXEL : 0)
    }
  });
  const grid = base.grid;
  const cellCount = grid.width * grid.height;
  validateMaximumCount(id, 'grid cell count', cellCount, RASTER_GRID_MAXIMUM_CELL_COUNT);
  new GPURaster({id: `${id} input`, metadata: grid, bands: [band]});
  validateRequirement(
    id,
    (band.format === 'float32' && policy === undefined) ||
      (band.format !== 'float32' &&
        (policy === undefined || policy === 'mode' || policy === 'nearest')),
    'policy must be omitted for float32 or be mode or nearest for an integer input'
  );
  if (band.format === 'float32') {
    validateRequirement(
      id,
      Number.isFinite(Math.fround(band.scale ?? 1)),
      'input.scale must fit in finite float32'
    );
    validateRequirement(
      id,
      Number.isFinite(Math.fround(band.offset ?? 0)),
      'input.offset must fit in finite float32'
    );
  } else {
    validateRequirement(
      id,
      (band.scale ?? 1) === 1,
      'input.scale must be omitted or 1 for integer labels'
    );
    validateRequirement(
      id,
      (band.offset ?? 0) === 0,
      'input.offset must be omitted or 0 for integer labels'
    );
  }

  const sourceEnd = band.storage.values.byteOffset + cellCount * RASTER_EXPORT_WORD_BYTES;
  validateSourceBuffer(id, 'valuesBuffer', valuesBuffer, sourceEnd);
  const device = valuesBuffer.device;
  validateRequirement(id, device.type === 'webgpu', 'valuesBuffer.device must be a WebGPU device');
  validateRequirement(
    id,
    Boolean(band.validity) === (validityBuffer !== undefined),
    'validityBuffer must be supplied exactly when input.validity is present'
  );
  if (band.validity) {
    validateSourceBuffer(
      id,
      'validityBuffer',
      validityBuffer,
      band.validity.byteOffset + cellCount * RASTER_EXPORT_WORD_BYTES
    );
    validateRequirement(
      id,
      validityBuffer.device === device,
      'validityBuffer must belong to the valuesBuffer device'
    );
    validateRequirement(
      id,
      band.storage.values.buffer !== band.validity.buffer || valuesBuffer === validityBuffer,
      'input.storage.values and input.validity on one graph buffer must use the same concrete buffer'
    );
  }

  const passBytesPerPixel = continuous ? 2 * TILE_BYTES_PER_PIXEL : TILE_BYTES_PER_PIXEL;
  const inputBytesPerPixel = RASTER_EXPORT_WORD_BYTES * (needsPackedValidity ? 2 : 1);
  const levels: RasterExportLevelPlan[] = [
    {windows: base, scaleFromBase: [1, 1], scaleFromPrevious: [1, 1]}
  ];
  let previousGrid = grid;
  let horizontalScale = 1;
  let verticalScale = 1;
  for (let level = 1; level <= maximumLevels; level++) {
    if (previousGrid.width === 1 && previousGrid.height === 1) break;
    const scaleFromPrevious: RasterExportScale = [
      previousGrid.width > 1 ? 2 : 1,
      previousGrid.height > 1 ? 2 : 1
    ];
    horizontalScale *= scaleFromPrevious[0];
    verticalScale *= scaleFromPrevious[1];
    if (band.format === 'float32') {
      validateMaximumCount(
        id,
        'maximumLevels coverage per output pixel',
        horizontalScale * verticalScale,
        RASTER_GRID_MAXIMUM_CELL_COUNT
      );
    }
    const overviewGrid = makeRasterOverviewMetadata(previousGrid, scaleFromPrevious, {
      level,
      sourcePixelOrigin: [0, 0]
    });
    // An output pixel owns at most this many source/intermediate cells at each finer level.
    // Sum every allocation, even when a graph compiler could reuse equivalent scratch.
    let scratchBytesPerCoreCell =
      inputBytesPerPixel *
        Math.min(grid.width, horizontalScale) *
        Math.min(grid.height, verticalScale) +
      TILE_BYTES_PER_PIXEL;
    for (let stage = 1; stage < level; stage++) {
      const {scaleFromBase, windows} = levels[stage];
      scratchBytesPerCoreCell +=
        passBytesPerPixel *
        Math.min(windows.grid.width, horizontalScale / scaleFromBase[0]) *
        Math.min(windows.grid.height, verticalScale / scaleFromBase[1]);
    }
    // The planner counts one word for input per output pixel. All other source words,
    // intermediate planes, final sums/counts, and the CPU snapshot are charged as scratch.
    const windows = planRasterWindows({
      id,
      grid: overviewGrid,
      maximumByteLength,
      maximumCoreWidth,
      maximumCoreHeight,
      input: {bandByteWidths: [RASTER_EXPORT_WORD_BYTES]},
      output: {bandByteWidths: [RASTER_EXPORT_WORD_BYTES], validity: 'shared'},
      readback: {bandByteWidths: [RASTER_EXPORT_WORD_BYTES], validity: 'shared'},
      scratch: {
        fixedByteLength: TILE_STATUS_BYTE_LENGTH,
        bytesPerCoreCell:
          scratchBytesPerCoreCell +
          passBytesPerPixel -
          TILE_BYTES_PER_PIXEL -
          RASTER_EXPORT_WORD_BYTES
      }
    });
    levels.push({
      windows,
      scaleFromBase: [horizontalScale, verticalScale],
      scaleFromPrevious
    });
    previousGrid = overviewGrid;
  }

  const {limits} = device;
  validateRequirement(
    id,
    limits.maxComputeInvocationsPerWorkgroup >= OVERVIEW_WORKGROUP_AXIS ** 2 &&
      limits.maxComputeWorkgroupSizeX >= OVERVIEW_WORKGROUP_AXIS &&
      limits.maxComputeWorkgroupSizeY >= OVERVIEW_WORKGROUP_AXIS,
    'valuesBuffer.device must support 8 by 8 overview workgroups'
  );
  const hasIntermediate = levels.length > 2;
  const weighted = continuous && hasIntermediate;
  const largestInputBindingCount =
    1 + Number(needsPackedValidity || hasIntermediate) + (weighted ? 2 : 0);
  const outputBindingCount = continuous ? 4 : 2;
  validateMaximumCount(
    id,
    'input and overview storage binding count',
    largestInputBindingCount + outputBindingCount,
    limits.maxStorageBuffersPerShaderStage
  );
  const dispatchAxisLimit = OVERVIEW_WORKGROUP_AXIS * limits.maxComputeWorkgroupsPerDimension;
  for (const [level, {windows, scaleFromBase}] of levels.entries()) {
    const sourceWidth = Math.min(windows.coreWidth * scaleFromBase[0], grid.width);
    const sourceHeight = Math.min(windows.coreHeight * scaleFromBase[1], grid.height);
    const sourceByteLength = sourceWidth * sourceHeight * RASTER_EXPORT_WORD_BYTES;
    const firstScale = levels[level === 0 ? 0 : 1].scaleFromPrevious;
    validateGPUStorageBindingByteLength(
      device,
      id,
      'planned source tile',
      sourceByteLength,
      'reduce maximumCoreWidth, maximumCoreHeight, maximumByteLength or maximumLevels'
    );
    validateMaximumCount(
      id,
      'planned source tile buffer bytes',
      sourceByteLength,
      limits.maxBufferSize
    );
    validateMaximumCount(
      id,
      'planned readback buffer bytes',
      windows.coreWidth * windows.coreHeight * TILE_BYTES_PER_PIXEL + RASTER_EXPORT_WORD_BYTES,
      limits.maxBufferSize
    );
    validateMaximumCount(
      id,
      'planned first pass width',
      Math.ceil(sourceWidth / firstScale[0]),
      dispatchAxisLimit
    );
    validateMaximumCount(
      id,
      'planned first pass height',
      Math.ceil(sourceHeight / firstScale[1]),
      dispatchAxisLimit
    );
  }
  const estimatedCommandNodeCount = Math.max(1, levels.length - 1) + Number(continuous);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    device,
    grid,
    band,
    valuesBuffer,
    validityBuffer,
    policy: policy ?? 'mode',
    levels: Object.freeze(levels),
    estimatedCommandNodeCount
  } as const;
}

function validateSourceBuffer(
  id: string,
  name: string,
  buffer: Buffer | undefined,
  endByteOffset: number
): asserts buffer is Buffer {
  // The shared destination predicate handles foreign luma prototypes. Require the concrete
  // buffer API as well because that predicate also accepts graph views.
  validateRequirement(
    id,
    buffer != null &&
      typeof buffer.readAsync === 'function' &&
      isGPUStatusDestination(buffer) &&
      !buffer.destroyed &&
      (buffer.usage & Buffer.COPY_SRC) !== 0,
    `${name} must be a live Buffer with Buffer.COPY_SRC usage`
  );
  validateMaximumCount(id, `${name} required end byte offset`, endByteOffset, buffer.byteLength);
}
