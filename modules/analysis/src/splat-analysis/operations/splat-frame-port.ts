// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFieldSubset,
  isRootObjectPrototype
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import type {
  GPUCardinalityPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  isGraphDataView,
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSplatImageSize, type GPUSplatCameraKind} from './splat-camera';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_TILE_SIZE
} from './splat-limits';

/** Record word: 2D mean x in pixels. */
export const GPU_SPLAT_FRAME_RECORD_MEAN_X = 0;
/** Record word: 2D mean y in pixels. */
export const GPU_SPLAT_FRAME_RECORD_MEAN_Y = 1;
/** Record word: depth of the centre (camera z; signed plane distance for a slice). */
export const GPU_SPLAT_FRAME_RECORD_DEPTH = 2;
/** Record word: conic `A` of `Q = A dx^2 + 2 B dx dy + C dy^2`. */
export const GPU_SPLAT_FRAME_RECORD_CONIC_A = 3;
/** Record word: conic `B`. */
export const GPU_SPLAT_FRAME_RECORD_CONIC_B = 4;
/** Record word: conic `C`. */
export const GPU_SPLAT_FRAME_RECORD_CONIC_C = 5;
/** Record word: amplitude (opacity; times the off-plane factor for a slice). */
export const GPU_SPLAT_FRAME_RECORD_AMPLITUDE = 6;
/**
 * Record word: support radius in pixels. Zero means the row is culled, with negative zero
 * marking a projection precision cull.
 */
export const GPU_SPLAT_FRAME_RECORD_RADIUS = 7;

/** Status scalars a frame writes on every run. */
export type GPUSplatFrameStatus = GPUCardinalityPort &
  GPUOverflowStatusPort & {
    /** Splat-tile pairs needed, before clamping to `sceneRows.length`. */
    requiredCount: GPUStatusScalar;
    /** Unmasked rows culled because their projection could not be represented accurately. */
    precisionCullCount?: GPUStatusScalar;
    /** Unmasked rows that are invalid (see `GPUSplatScene`). */
    invalidCount?: GPUStatusScalar;
  };

const REQUIRED_FRAME_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const INPUT_LOSS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'precisionCullCount',
  'inputIncomplete',
  'approximation',
  'unresolvedCount',
  'iterationLimitReached',
  'complete',
  'converged'
] as const satisfies readonly (
  | keyof (GPUBoundedResultStatusPort & Pick<GPUSplatFrameStatus, 'precisionCullCount'>)
  | 'inputIncomplete'
)[];
// Probe shared scalars and the named producer tallies used by the reviewed handoffs.
// All other diagnostic views are discovered by enumeration and retain their shape.
const INPUT_SCALAR_FIELDS = [
  ...INPUT_LOSS_FIELDS,
  'count',
  'requiredCount',
  'invalidCount',
  'uncertainCount',
  'iterationCount',
  'validCount',
  'nonfiniteDepthCount',
  'clusterCount'
] as const;
type InputLossField = (typeof INPUT_LOSS_FIELDS)[number];
type SplatInputStatus<Field extends InputLossField> = Readonly<
  Partial<Record<Field, GPUStatusScalar>> & Partial<Record<string, GraphDataView>>
>;
const EMPTY_INPUT_STATUS = Object.freeze({});
const FRAME_INPUT_LOSS_FIELDS = ['overflow', 'precisionCullCount'] as const;
const FRAME_INPUT_LOSS_DETAILS =
  '; use frame.status.overflow for capacity and frame.status.precisionCullCount for projection precision';

function validateInputLossFields(
  id: string,
  path: string,
  supplied: ReadonlySet<string>,
  accepted: readonly InputLossField[],
  unsupportedDetails: string
): void {
  for (const field of INPUT_LOSS_FIELDS) {
    validateRequirement(
      id,
      !supplied.has(field) || accepted.includes(field),
      `${path}.${field} is unsupported${unsupportedDetails}`
    );
  }
}

function captureSplatInputStatusFields(
  id: string,
  path: string,
  status: object,
  acceptedLossFields: readonly InputLossField[],
  unsupportedDetails: string
) {
  const supplied = new Set<string>();
  for (
    let owner: object | null = status;
    owner && !isRootObjectPrototype(owner);
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const name of Object.getOwnPropertyNames(owner)) {
      // A class's inherited constructor is metadata. An own diagnostic named constructor is a port.
      if (
        owner !== status &&
        name === 'constructor' &&
        typeof Object.getOwnPropertyDescriptor(owner, name)?.value === 'function'
      ) {
        continue;
      }
      supplied.add(name);
    }
  }
  for (const field of INPUT_SCALAR_FIELDS) {
    validateRequirement(
      id,
      supplied.has(field) || !(field in status),
      `${path}.${field} must be enumerated; expose the producer keys`
    );
  }
  // Check the original map before any getter can remove a loss field.
  validateInputLossFields(id, path, supplied, acceptedLossFields, unsupportedDetails);
  const captured = captureConstructionFieldSubset(status as Record<string, unknown>, [
    ...new Set([...INPUT_SCALAR_FIELDS, ...supplied])
  ]);
  for (const field of supplied) {
    validateRequirement(
      id,
      Object.hasOwn(captured, field) && field in status,
      `${path}.${field} disappeared during capture`
    );
  }
  // A proxy's lookup can still supply a scalar that neither enumeration nor membership exposed.
  for (const field of INPUT_SCALAR_FIELDS) {
    validateRequirement(
      id,
      supplied.has(field) || !Object.hasOwn(captured, field),
      `${path}.${field} must be enumerated; expose the producer keys`
    );
  }
  return {captured, supplied};
}

/** Captures named frame status before graph views are available to validate. @internal */
export function captureSplatFrameStatusNames(id: string, status: unknown) {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'frame.status must be given as an object'
  );
  return captureSplatInputStatusFields(
    id,
    'frame.status',
    status,
    FRAME_INPUT_LOSS_FIELDS,
    FRAME_INPUT_LOSS_DETAILS
  ).captured;
}

/**
 * Creates one upstream status reader per consumer construction. Calls for the same original map
 * reuse the frozen snapshot and validate the loss allowlist for each input path separately.
 *
 * @internal
 */
export function createSplatInputStatusReader(id: string) {
  const snapshots = new WeakMap<
    object,
    {views: SplatInputStatus<InputLossField>; supplied: ReadonlySet<string>}
  >();
  return function readStatus<Field extends InputLossField>(
    path: string,
    status: unknown,
    acceptedLossFields: readonly Field[],
    unsupportedDetails = ''
  ): SplatInputStatus<Field> {
    if (status === undefined) return EMPTY_INPUT_STATUS;
    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      `${path} must be an object`
    );
    const cached = snapshots.get(status);
    if (cached) {
      validateInputLossFields(id, path, cached.supplied, acceptedLossFields, unsupportedDetails);
      return cached.views as SplatInputStatus<Field>;
    }

    const {captured, supplied} = captureSplatInputStatusFields(
      id,
      path,
      status,
      acceptedLossFields,
      unsupportedDetails
    );
    const entries: [string, GraphDataView][] = [];
    for (const [field, value] of Object.entries(captured)) {
      const fieldPath = `${path}.${field}`;
      if (acceptedLossFields.some(loss => loss === field) && value !== undefined) {
        validateSinglePackedView(value as GPUStatusScalar, ['uint32'], `${id} ${fieldPath}`);
      }
      if (isGraphDataView(value)) {
        if (INPUT_SCALAR_FIELDS.some(scalar => scalar === field)) {
          validateViewLength(id, fieldPath, value, 1);
        }
        entries.push([field, value]);
      }
    }
    const views = Object.freeze(Object.fromEntries(entries)) as SplatInputStatus<Field>;
    snapshots.set(status, {views, supplied});
    return views;
  };
}

/**
 * Reads each original upstream property at most once, including inherited and non-enumerable
 * properties. Use a construction-scoped reader when more than one input can share a map.
 * Zero complete or converged means loss. Other accepted loss fields are nonzero on loss.
 * Keep all returned views in ownership and alias checks, including inactive diagnostics.
 *
 * @internal
 */
export function snapshotSplatInputStatus<Field extends InputLossField>(
  id: string,
  path: string,
  status: unknown,
  acceptedLossFields: readonly Field[],
  unsupportedDetails = ''
): SplatInputStatus<Field> {
  return createSplatInputStatusReader(id)(path, status, acceptedLossFields, unsupportedDetails);
}

/** Validates the required loss views on an already captured typed depth status. @internal */
export function validateSplatDepthStatus(
  id: string,
  path: string,
  status: SplatInputStatus<'candidateOverflow' | 'precisionCullCount'>
): void {
  for (const field of ['candidateOverflow', 'precisionCullCount'] as const) {
    validateRequirement(id, status[field] !== undefined, `${path}.${field} must be given`);
  }
}

/**
 * Refuses unsupported status on the original frame map and snapshots the supported views.
 *
 * @internal
 */
export function snapshotSplatFrameStatus(id: string, status: SplatFramePortSnapshot['status']) {
  validateRequirement(id, status != null, 'frame.status must be given');
  const captured = snapshotSplatInputStatus(
    id,
    'frame.status',
    status,
    FRAME_INPUT_LOSS_FIELDS,
    FRAME_INPUT_LOSS_DETAILS
  );
  const invalidCount = captured['invalidCount'];
  if (invalidCount !== undefined) {
    validateSinglePackedView(invalidCount, ['uint32'], `${id} frame.status.invalidCount`);
  }
  return captured;
}

/** Caller-owned views a frame writes. */
export type GPUSplatFrameOutput = {
  /**
   * `rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE` float32 words, one record per scene row, in scene
   * row order (words named by the `GPU_SPLAT_FRAME_RECORD_*` constants).
   */
  records: GraphDataView<'float32'>;
  /**
   * `tileCount + 1` offsets into `sceneRows`: tile `t` lists rows
   * `sceneRows[tileOffsets[t] .. tileOffsets[t + 1])`. Tiles are row-major, tile 0 at the top left.
   */
  tileOffsets: GraphDataView<'uint32'>;
  /**
   * One value per candidate slot, indexing scene rows. Within a tile, depth sorts ascending
   * and ties sort by scene row. Its length is the pair capacity. Readable only on `[0, status.count)`.
   */
  sceneRows: GraphDataView<'uint32'>;
  /**
   * `count` pairs written, `requiredCount` pairs needed for representable projections, and
   * `overflow` one when pair capacity drops pairs. The optional `precisionCullCount` destination
   * tallies projection precision culls.
   */
  status: GPUSplatFrameStatus;
};

/**
 * Everything a consumer needs to read a frame: the written views and the compile-time shape they
 * were written with. `GPUSplatFrame` exposes one as `port`.
 */
export type GPUSplatFramePort = Omit<GPUSplatFrameOutput, 'status'> & {
  /** Readable frame status. The producer supplies a precision count on every submission. */
  status: GPUSplatFrameStatus & Required<Pick<GPUSplatFrameStatus, 'precisionCullCount'>>;
  /** Projection the records were computed with. */
  cameraKind: GPUSplatCameraKind;
  /** Pixel columns. */
  width: number;
  /** Pixel rows. */
  height: number;
  /** Tile edge in pixels. */
  tileSize: number;
  /** Scene rows: `records.length / GPU_SPLAT_FRAME_RECORD_STRIDE`. */
  rowCount: number;
  /** The packed camera the frame read (`getGPUSplatCameraParameterValues`). */
  cameraParameters: GraphDataView<'float32'>;
};

/** Allocates a one-word precision status on the graph of a validated output view. @internal */
export function createSplatPrecisionCullCountView(
  id: string,
  destination: GPUStatusScalar
): GPUStatusScalar {
  const graph = destination.buffer.graph as GPUCommandGraph;
  return createContributorTransientView(graph, `${id}-precision-cull-count`, 'uint32', 1);
}

/** A frame with captured status views that still require presence and format validation. @internal */
export type SplatFramePortSnapshot = Omit<GPUSplatFramePort, 'status'> & {
  readonly status: Readonly<Partial<Record<keyof GPUSplatFrameStatus, GraphDataView>>>;
};

/** Tile grid of an image. */
export type SplatTileLayout = {
  /** Tiles per row of tiles. */
  tileColumns: number;
  /** Rows of tiles. */
  tileRows: number;
  /** `tileColumns * tileRows`. */
  tileCount: number;
};

/**
 * Returns the tile grid that covers a `width` by `height` image with square tiles; edge tiles may
 * be partial.
 */
export function getSplatTileLayout(
  width: number,
  height: number,
  tileSize: number
): SplatTileLayout {
  const tileColumns = Math.ceil(width / tileSize);
  const tileRows = Math.ceil(height / tileSize);
  return {tileColumns, tileRows, tileCount: tileColumns * tileRows};
}

/** Validates the image and tile dimensions before deriving the tile grid. @internal */
export function validateSplatFrameTileLayout(
  id: string,
  width: number,
  height: number,
  tileSize: number
): SplatTileLayout {
  validateSplatImageSize(id, width, height);
  validateCapacity(
    id,
    'frame.tileSize',
    tileSize,
    1,
    GPU_SPLAT_MAXIMUM_TILE_SIZE,
    'GPU_SPLAT_MAXIMUM_TILE_SIZE'
  );
  return getSplatTileLayout(width, height, tileSize);
}

/**
 * Checks the shape of a frame port at a consumer's construction: formats, packing and the lengths
 * implied by the image size, tile size and row count. Pass the original port before narrowing
 * its status map so unsupported completeness evidence can be rejected. Returns the tile layout.
 *
 * @param id Contributor ID, for the message.
 * @param frame Frame port to check.
 */
export function validateSplatFramePort(id: string, frame: GPUSplatFramePort): SplatTileLayout {
  return validateSplatFramePortSnapshot(id, frame).layout;
}

/** Checks a snapshot and returns the same frame, with its validated status type. @internal */
export function validateSplatFramePortSnapshot<Frame extends SplatFramePortSnapshot>(
  id: string,
  frame: Frame
): {frame: Frame & GPUSplatFramePort; layout: SplatTileLayout} {
  validateRequirement(id, frame !== undefined && frame !== null, 'frame must be given');
  const layout = validateSplatFrameTileLayout(id, frame.width, frame.height, frame.tileSize);
  validateCapacity(id, 'frame.rowCount', frame.rowCount, 0);
  const status = validateSplatFrameOutputViews(id, frame, layout);
  validateRequirement(
    id,
    status.precisionCullCount !== undefined,
    'frame.status.precisionCullCount must be given'
  );
  return {frame: frame as Frame & GPUSplatFramePort, layout};
}

/** Checks frame views while allowing the producer to allocate its own precision count. @internal */
export function validateSplatFrameOutputViews(
  id: string,
  frame: SplatFramePortSnapshot,
  layout: SplatTileLayout
) {
  validateRequirement(
    id,
    frame.cameraKind === 'perspective' ||
      frame.cameraKind === 'orthographic' ||
      frame.cameraKind === 'slice',
    "frame.cameraKind must be 'perspective', 'orthographic' or 'slice'"
  );
  validateSinglePackedView(frame.records, ['float32'], `${id} frame.records`);
  validateViewLength(
    id,
    'frame.records',
    frame.records,
    frame.rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE
  );
  validateSinglePackedView(frame.tileOffsets, ['uint32'], `${id} frame.tileOffsets`);
  validateViewLength(id, 'frame.tileOffsets', frame.tileOffsets, layout.tileCount + 1);
  validateSinglePackedView(frame.sceneRows, ['uint32'], `${id} frame.sceneRows`);
  validateSinglePackedView(frame.cameraParameters, ['float32'], `${id} frame.cameraParameters`);
  validateViewLength(
    id,
    'frame.cameraParameters',
    frame.cameraParameters,
    GPU_SPLAT_CAMERA_PARAMETER_LENGTH
  );
  const status = snapshotSplatFrameStatus(id, frame.status);
  for (const name of REQUIRED_FRAME_STATUS_FIELDS) {
    const view = status[name];
    validateRequirement(id, view !== undefined, `frame.status.${name} must be given`);
    validateSinglePackedView(view, ['uint32'], `${id} frame.status.${name}`);
  }
  return status;
}
