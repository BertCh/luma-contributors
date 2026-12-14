// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUUncertaintyStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
  IMAGE_HEIGHT_SURFACE_ID
} from './image-height-surface-parameters';

/** Packed float32 values for minimum confidence and relative inverse camera depth tolerance. */
export const GPU_IMAGE_HEIGHT_SURFACE_CONTROL_PARAMETER_LENGTH = 2;

/** Caps the serial lattice crossings within a single ray, even for very oblique cameras. */
export const GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS = 4096;

/** Three controls are needed to check a two-parameter fit against independent observations. */
export const MINIMUM_HEIGHT_CONTROL_COUNT = 3;
export const HEIGHT_CONTROL_PIXEL_WORD_COUNT = 3;
export const HEIGHT_CONTROL_TILE_WORD_COUNT = 4;
/** Keep the two highest-confidence visible pixels per tile for consensus scoring. */
export const HEIGHT_CONTROL_CANDIDATES_PER_TILE = 2;

/** Keeps the last word of the packed per-pixel record representable by a uint32 index. */
const MAXIMUM_HEIGHT_CONTROL_PIXEL_COUNT = Math.floor(2 ** 32 / HEIGHT_CONTROL_PIXEL_WORD_COUNT);

const DEFAULT_MAXIMUM_CONTROL_STEPS = 512;
// Allow ordinary float32 projection and fit rounding. A 50% tolerance is the broadest inlier gate.
const MINIMUM_RELATIVE_DEPTH_TOLERANCE = 2 ** -16;
const MAXIMUM_RELATIVE_DEPTH_TOLERANCE = 0.5;

export type GPUImageHeightSurfaceGroundControlOutput = {
  /**
   * One [imagePixel, terrainCell] pair per terrain tile, ordered by tile row then column.
   * Both words are 0xffffffff for empty or rejected tiles. A failed fit clears every pair.
   */
  anchors: GraphDataView<'uint32x2'>;
  /**
   * Exact count of eligible rays whose terrain visibility could not be determined because of
   * the step budget, a DEM hole or ambiguous traversal arithmetic. A nonzero count clears the
   * height surface's completeness certificate.
   */
  status: Required<Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>>;
};

export type GPUImageHeightSurfaceGroundControlProps = {
  /** One uint32 per image pixel. Nonzero permits consideration as bare ground. */
  mask: GraphDataView<'uint32'>;
  /**
   * A finite confidence in [0, 1] per image pixel. Discovery scores the two highest-confidence
   * visible candidates in each tile and takes the highest-confidence inlier. Equal confidences
   * choose the lower row-major image index.
   */
  confidence: GraphDataView<'float32'>;
  /** Packed with getGPUImageHeightSurfaceControlParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Number of tile columns, at most the DEM width. */
  tileColumns: number;
  /** Number of tile rows, at most the DEM height. The tile product must be 3–32. */
  tileRows: number;
  /** Bounds interval visits per ray to 1–4096, plus one possible far-endpoint check. Default 512. */
  maximumSteps?: number;
  /** Caller-owned fixed-size destinations in distinct buffers disjoint from the inputs. */
  output: GPUImageHeightSurfaceGroundControlOutput;
};

/** Packs the live thresholds for oblique relative-depth ground control discovery. */
export function getGPUImageHeightSurfaceControlParameterValues({
  minimumConfidence = 0.5,
  relativeDepthTolerance = 0.02
}: {
  /** Minimum input confidence in [0, 1], inclusive. */
  minimumConfidence?: number;
  /** Threshold for abs(fitted inverse z / DEM inverse z - 1), in [2^-16, 0.5], inclusive. */
  relativeDepthTolerance?: number;
} = {}): Float32Array {
  validateFiniteNumber(
    IMAGE_HEIGHT_SURFACE_ID,
    'groundControls.minimumConfidence',
    minimumConfidence,
    0,
    1
  );
  validateFiniteNumber(
    IMAGE_HEIGHT_SURFACE_ID,
    'groundControls.relativeDepthTolerance',
    relativeDepthTolerance,
    MINIMUM_RELATIVE_DEPTH_TOLERANCE,
    MAXIMUM_RELATIVE_DEPTH_TOLERANCE
  );
  return Float32Array.of(minimumConfidence, relativeDepthTolerance);
}

export const HEIGHT_CONTROL_PARAMETER_CHECK_WGSL = /* wgsl */ `
let minimumConfidence = controlParameters[controlParametersOffset];
let relativeDepthTolerance = controlParameters[controlParametersOffset + 1u];
if (!isFiniteValue(minimumConfidence) || minimumConfidence < 0.0 || minimumConfidence > 1.0 ||
    !isFiniteValue(relativeDepthTolerance) ||
    relativeDepthTolerance < ${MINIMUM_RELATIVE_DEPTH_TOLERANCE} ||
    relativeDepthTolerance > ${MAXIMUM_RELATIVE_DEPTH_TOLERANCE}) { return; }
`;

export function resolveHeightControlProps(
  id: string,
  props: GPUImageHeightSurfaceGroundControlProps,
  grid: GPURasterMetadata,
  pixelCount: number
): Required<GPUImageHeightSurfaceGroundControlProps> {
  validateMaximumCount(
    id,
    'groundControls imageGrid pixel count',
    pixelCount,
    MAXIMUM_HEIGHT_CONTROL_PIXEL_COUNT
  );
  validateRequirement(
    id,
    typeof props === 'object' && props !== null,
    'groundControls must supply mask, confidence, parameters, tiles and output in an object'
  );
  const fields = captureConstructionFields(props, [
    'mask',
    'confidence',
    'parameters',
    'tileColumns',
    'tileRows',
    'maximumSteps',
    'output'
  ]);
  const {mask, confidence, parameters, tileColumns, tileRows} = fields;
  const maximumSteps =
    fields.maximumSteps === undefined ? DEFAULT_MAXIMUM_CONTROL_STEPS : fields.maximumSteps;
  validateCapacity(id, 'groundControls.tileColumns', tileColumns, 1, grid.width, 'grid.width');
  validateCapacity(id, 'groundControls.tileRows', tileRows, 1, grid.height, 'grid.height');
  const tileCount = tileColumns * tileRows;
  validateCapacity(
    id,
    'groundControls.tileColumns * tileRows',
    tileCount,
    MINIMUM_HEIGHT_CONTROL_COUNT,
    GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
    'GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT'
  );
  validateCapacity(
    id,
    'groundControls.maximumSteps',
    maximumSteps,
    1,
    GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS,
    'GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS'
  );
  validateSinglePackedView(mask, ['uint32'], `${id} groundControls.mask`);
  validateViewLength(id, 'groundControls.mask', mask, pixelCount);
  validateSinglePackedView(confidence, ['float32'], `${id} groundControls.confidence`);
  validateViewLength(id, 'groundControls.confidence', confidence, pixelCount);
  validateSinglePackedView(parameters, ['float32'], `${id} groundControls.parameters`);
  validateViewLength(
    id,
    'groundControls.parameters',
    parameters,
    GPU_IMAGE_HEIGHT_SURFACE_CONTROL_PARAMETER_LENGTH
  );
  validateRequirement(
    id,
    typeof fields.output === 'object' && fields.output !== null,
    'groundControls.output must supply anchors and status in an object'
  );
  const {anchors, status: suppliedStatus} = captureConstructionFields(fields.output, [
    'anchors',
    'status'
  ]);
  validateSinglePackedView(anchors, ['uint32x2'], `${id} groundControls.output.anchors`);
  validateViewLength(id, 'groundControls.output.anchors', anchors, tileCount);
  validateRequirement(
    id,
    typeof suppliedStatus === 'object' && suppliedStatus !== null,
    'groundControls.output.status must supply unresolvedCount in an object'
  );
  const status = captureWritableStatusFields(
    id,
    suppliedStatus,
    ['unresolvedCount'],
    'groundControls.output.status'
  );
  const {unresolvedCount} = status;
  validateSinglePackedView(
    unresolvedCount,
    ['uint32'],
    `${id} groundControls.output.status.unresolvedCount`
  );
  validateViewLength(id, 'groundControls.output.status.unresolvedCount', unresolvedCount, 1);
  return {
    mask,
    confidence,
    parameters,
    tileColumns,
    tileRows,
    maximumSteps,
    output: {anchors, status}
  };
}
