// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_POSE_RECORD_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createCrossViewPointQueryNodes} from './cross-view-point-query-nodes';
import {
  CROSS_VIEW_POINT_QUERY_ID,
  CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH,
  CROSS_VIEW_STATUS_FIELDS,
  MAXIMUM_CROSS_VIEW_IMAGE_AXIS,
  MAXIMUM_CROSS_VIEW_QUERY_COUNT
} from './cross-view-point-query-parameters';

export type GPUCrossViewPointQueryOutput = {
  /** Fractional B pixels, including finite projections outside the image. Missing pairs are NaN. */
  pixels: GraphDataView<'float32x2'>;
  /** One GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS code per input query. */
  rowStatus: GraphDataView<'uint32'>;
  /**
   * Required only without secondDepth. Per-query (a, b, c) for a*x + b*y + c = 0 in B,
   * with hypot(a,b) = 1. Three NaNs indicate that no finite line was determined.
   * A line can be available without A depth or an in-image projection in B.
   */
  epipolarLines?: GraphDataView<'float32x3'>;
  /**
   * complete certifies accepted frame calibration and a classification for every input query.
   * Classified rows can still lack a pixel, line or visibility evidence.
   * approximation is one on an accepted frame because depth lookup uses nearest texels.
   */
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

type ImageGrid = Pick<GPURasterMetadata, 'width' | 'height'>;

export type GPUCrossViewPointQueryProps = {
  id?: string;
  firstGrid: ImageGrid;
  secondGrid: ImageGrid;
  /** Packed (column, row) coordinates in view A with zero-based integer pixel centres. */
  queryPixels: GraphDataView<'float32x2'>;
  /** Positive axial camera Z in metres, with optional validity and identity calibration. */
  firstDepth: GPURasterBufferBand<'float32'>;
  /** Omit to return a prediction and epipolar line without a depth test. */
  secondDepth?: GPURasterBufferBand<'float32'>;
  /**
   * Optional packed B-grid provenance, such as GPUDepthReprojection.output.propagatedFraction.
   * Requires secondDepth.validity. Only valid texels with zero propagated fraction count as
   * observed for visibility. A rejected texel preserves the projected pixel with unavailable.
   */
  secondDepthPropagatedFraction?: GraphDataView<'float32'>;
  /** Packed row-major 3×4 [R | t] mapping A camera coordinates into B. Translation is in metres. */
  viewAToViewB: GraphDataView<'float32'>;
  /** Optional scalar evidence from the pose producer. A nonzero value accepts the pose. */
  viewAToViewBValidity?: GPUStatusScalar;
  /** Two shared pinhole records in A, B order followed by relativeDepthTolerance. */
  parameters: GraphDataView<'float32'>;
  /** Local native planar camera coordinates in metres. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned packed destinations, one row per query except the named scalar status. */
  output: GPUCrossViewPointQueryOutput;
};

/**
 * Reprojects sparse queries between calibrated, undistorted pinhole cameras (+X right,
 * +Y down, +Z forward). Depth reads round to the nearest texel, with half ties toward
 * increasing indices and image bounds [-0.5, size - 0.5). Rays use the original fractional
 * coordinates. A closer B depth occludes when the excess Z exceeds the relative tolerance
 * times observed B depth. Visibility at depth discontinuities is limited by raster sampling.
 * With identity rotation and zero axial translation, each axis with matching intrinsics and
 * zero translation along that axis preserves its input pixel coordinate exactly.
 * Other projections require normal positive B depth (at least 2^-126) and focal-scaled
 * offsets from the B principal point of magnitude at most 2^127 per axis.
 *
 * Compile-time: both image shapes, view lengths, optional ports, band metadata and spatial context.
 * Per-frame: query and depth data, depth validity and provenance, pose and its validity,
 * and calibration/tolerance.
 */
export class GPUCrossViewPointQuery implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: CrossViewPointQueryPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUCrossViewPointQueryProps) {
    this.plan = resolveCrossViewPointQueryProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.observationMask ? 3 : 2;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = createCrossViewPointQueryNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

/** @internal Snapshots and checks an image's local pixel lattice. */
export function captureCrossViewGrid(id: string, name: string, grid: ImageGrid): ImageGrid {
  validateRequirement(
    id,
    typeof grid === 'object' && grid !== null,
    `${name} must supply width and height in an object`
  );
  const dimensions = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, `${name}.width`, dimensions.width, 1, MAXIMUM_CROSS_VIEW_IMAGE_AXIS);
  validateCapacity(id, `${name}.height`, dimensions.height, 1, MAXIMUM_CROSS_VIEW_IMAGE_AXIS);
  return dimensions;
}

/** @internal The two modes have different writable ports. */
export function validateCrossViewLinePort(id: string, hasSecondDepth: boolean, hasLines: boolean) {
  validateRequirement(
    id,
    hasLines !== hasSecondDepth,
    'output.epipolarLines must be supplied exactly when secondDepth is absent'
  );
}

/** @internal Provenance alone cannot distinguish fresh observations from invalid texels. */
export function validateCrossViewProvenancePort(
  id: string,
  hasProvenance: boolean,
  hasSecondValidity: boolean
) {
  validateRequirement(
    id,
    !hasProvenance || hasSecondValidity,
    'secondDepthPropagatedFraction requires secondDepth.validity'
  );
}

function validateCrossViewView<Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], {id, contributor: 'GPUCrossViewPointQuery'}, name);
}

function captureCrossViewDepth(
  id: string,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  grid: ImageGrid
) {
  validateRequirement(
    id,
    typeof band === 'object' && band !== null,
    `${name} must be a float32 buffer band object`
  );
  const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    format === 'float32' && typeof storage === 'object' && storage?.kind === 'buffer',
    `${name} must be a float32 buffer band`
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    `${name}.scale and offset must be identity (1 and 0)`
  );
  validateRequirement(
    id,
    noDataValue === undefined,
    `${name}.noDataValue must be undefined; use band validity for missing depth`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  const pixelCount = grid.width * grid.height;
  validateCrossViewView(id, `${name}.storage.values`, values, 'float32', pixelCount);
  if (validity !== undefined) {
    validateCrossViewView(id, `${name}.validity`, validity, 'uint32', pixelCount);
  }
  return {values, validity};
}

function resolveCrossViewPointQueryProps(props: GPUCrossViewPointQueryProps) {
  validateRequirement(
    CROSS_VIEW_POINT_QUERY_ID,
    typeof props === 'object' && props !== null,
    'props must be an object'
  );
  const fields = captureConstructionFields(props, [
    'id',
    'firstGrid',
    'secondGrid',
    'queryPixels',
    'firstDepth',
    'secondDepth',
    'secondDepthPropagatedFraction',
    'viewAToViewB',
    'viewAToViewBValidity',
    'parameters',
    'spatialContext',
    'output'
  ]);
  const id = fields.id ?? CROSS_VIEW_POINT_QUERY_ID;
  const context = resolveGPUSpatialContext(
    `${id} spatialContext`,
    fields.spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters']}
  );
  validateRequirement(
    id,
    context.units === 'meters' && !context.frame && !context.datum,
    'spatialContext must describe local native camera coordinates in meters without a frame or datum'
  );

  const firstGrid = captureCrossViewGrid(id, 'firstGrid', fields.firstGrid);
  const secondGrid = captureCrossViewGrid(id, 'secondGrid', fields.secondGrid);
  const {queryPixels, parameters, viewAToViewB, viewAToViewBValidity} = fields;
  const queryCount = queryPixels?.length ?? 0;
  validateCapacity(id, 'queryPixels length', queryCount, 1, MAXIMUM_CROSS_VIEW_QUERY_COUNT);
  validateCrossViewView(id, 'queryPixels', queryPixels, 'float32x2', queryCount);
  const firstDepth = captureCrossViewDepth(id, 'firstDepth', fields.firstDepth, firstGrid);
  const secondDepth =
    fields.secondDepth === undefined
      ? undefined
      : captureCrossViewDepth(id, 'secondDepth', fields.secondDepth, secondGrid);
  const {secondDepthPropagatedFraction} = fields;
  const secondValidity = secondDepth?.validity;
  validateCrossViewProvenancePort(
    id,
    secondDepthPropagatedFraction !== undefined,
    secondValidity !== undefined
  );
  let observationMask:
    | {validity: GraphDataView<'uint32'>; propagatedFraction: GraphDataView<'float32'>}
    | undefined;
  if (secondDepthPropagatedFraction !== undefined && secondValidity !== undefined) {
    validateCrossViewView(
      id,
      'secondDepthPropagatedFraction',
      secondDepthPropagatedFraction,
      'float32',
      secondGrid.width * secondGrid.height
    );
    observationMask = {validity: secondValidity, propagatedFraction: secondDepthPropagatedFraction};
  }
  validateCrossViewView(
    id,
    'parameters',
    parameters,
    'float32',
    CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH
  );
  validateCrossViewView(
    id,
    'viewAToViewB',
    viewAToViewB,
    'float32',
    GPU_POSE_RECORD_LAYOUT.wordCount
  );
  if (viewAToViewBValidity !== undefined) {
    validateCrossViewView(id, 'viewAToViewBValidity', viewAToViewBValidity, 'uint32', 1);
  }

  validateRequirement(
    id,
    typeof fields.output === 'object' && fields.output !== null,
    'output must supply pixels, rowStatus and status in an object'
  );
  const destination = captureConstructionFields(fields.output, [
    'pixels',
    'rowStatus',
    'epipolarLines',
    'status'
  ]);
  const {pixels, rowStatus, epipolarLines} = destination;
  validateCrossViewLinePort(id, secondDepth !== undefined, epipolarLines !== undefined);
  validateCrossViewView(id, 'output.pixels', pixels, 'float32x2', queryCount);
  validateCrossViewView(id, 'output.rowStatus', rowStatus, 'uint32', queryCount);
  if (epipolarLines !== undefined) {
    validateCrossViewView(id, 'output.epipolarLines', epipolarLines, 'float32x3', queryCount);
  }
  validateRequirement(
    id,
    typeof destination.status === 'object' && destination.status !== null,
    'output.status must supply complete and approximation in an object'
  );
  const status = captureWritableStatusFields(id, destination.status, CROSS_VIEW_STATUS_FIELDS);
  for (const field of CROSS_VIEW_STATUS_FIELDS) {
    validateCrossViewView(id, `output.status.${field}`, status[field], 'uint32', 1);
  }

  const inputs = {
    queryPixels,
    parameters,
    viewAToViewB,
    viewAToViewBValidity,
    'firstDepth.storage.values': firstDepth.values,
    'firstDepth.validity': firstDepth.validity,
    'secondDepth.storage.values': secondDepth?.values,
    'secondDepth.validity': secondValidity,
    secondDepthPropagatedFraction
  };
  const statusOutputs = {
    'output.status.complete': status.complete,
    'output.status.approximation': status.approximation
  };
  const rowOutputs = {
    'output.pixels': pixels,
    'output.rowStatus': rowStatus,
    'output.epipolarLines': epipolarLines
  };
  const outputs = {...statusOutputs, ...rowOutputs};
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  validateDisjointWritableViews(id, statusOutputs);
  validateDisjointWritableViews(id, rowOutputs);
  return {
    id,
    firstGrid,
    secondGrid,
    queryCount,
    queryPixels,
    parameters,
    viewAToViewB,
    viewAToViewBValidity,
    firstDepth,
    secondDepth,
    observationMask,
    output: {pixels, rowStatus, epipolarLines, status},
    namedViews: {...inputs, ...outputs}
  };
}

/** @internal Construction-validated views and topology for graph declaration. */
export type CrossViewPointQueryPlan = ReturnType<typeof resolveCrossViewPointQueryProps>;
