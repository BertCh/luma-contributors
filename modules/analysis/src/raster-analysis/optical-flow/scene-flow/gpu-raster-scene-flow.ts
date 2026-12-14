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
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterOpticalFlowComponents} from '../gpu-raster-optical-flow';
import {createRasterSceneFlowNodes} from './scene-flow-nodes';
import {
  GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH,
  GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH,
  RASTER_SCENE_FLOW_ID,
  resolveRasterSceneFlowShape
} from './scene-flow-parameters';
import {validateSceneFlowVisibilityPorts} from './scene-flow-visibility';

export type GPURasterSceneFlowOutput = {
  /** Scene-frame XYZ displacement in metres, one packed row per first-image pixel. */
  displacement: GraphDataView<'float32x3'>;
  /** One for a usable vector (including zero), zero for unknown (three NaNs). */
  validity: GraphDataView<'uint32'>;
  /** Required with predictedSecondDepth. One GPU_RASTER_SCENE_FLOW_ROW_STATUS code per source pixel. */
  rowStatus?: GraphDataView<'uint32'>;
  /**
   * complete certifies that calibration and any input certificate were accepted and every pixel
   * was classified. It allows unknown rows. approximation identifies the inverse-depth
   * resampling model on accepted frames, including frames with only exact-centre matches.
   */
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

export type GPURasterSceneFlowProps = {
  id?: string;
  /** Shared dimensions of the two aligned image lattices. Intrinsics define the camera rays. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Forward displacement from first to second image, positive right and down in pixels. */
  flow: GPURasterOpticalFlowComponents;
  /** Positive metric camera-axis Z on the first image, with optional band validity. */
  firstDepth: GPURasterBufferBand<'float32'>;
  /** Positive metric camera-axis Z on the second image, with optional band validity. */
  secondDepth: GPURasterBufferBand<'float32'>;
  /**
   * Independently predicted positive camera-axis Z in the second camera, in metres, indexed
   * by first-image pixel. Supply with output.rowStatus and the visibility calibration words.
   */
  predictedSecondDepth?: GPURasterBufferBand<'float32'>;
  /**
   * Optional first-image mask. Zero excludes unknown flow or a correspondence that is occluded
   * in the second image, even when that second-image depth belongs to a valid nearer surface.
   */
  mask?: GraphDataView<'uint32'>;
  /** Optional upstream completeness certificate. Only one permits publication of usable motion. */
  inputComplete?: GPUStatusScalar;
  /** Per-frame calibration from getGPURasterSceneFlowParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Scene frame. Defaults to a local native planar frame in metres. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned packed destinations. Writable binding ranges must be disjoint. */
  output: GPURasterSceneFlowOutput;
};

/**
 * Lifts supplied forward correspondences to metric displacements. The cameras are undistorted
 * pinholes with x right, y down, and z forward. The packed intrinsics use integer (column, row)
 * pixel centres. Axial depth is already calibrated in metres (identity band scale and offset).
 *
 * A subpixel destination uses bilinear inverse depth, considering only taps with positive
 * weights inside the centre-to-centre image bounds. A supplied mask always excludes zero rows.
 * With predictedSecondDepth, the sampled second depth must agree within visibilityDepthTolerance.
 * A nearer observation indicates occlusion. A farther observation beyond tolerance leaves the
 * predicted surface unobserved. Admitted rows still lift the sampled second depth.
 * Nonfinite flow and rays outside the float32 unprojection envelope produce unknown motion.
 * The envelope caps principal coordinates, pixel offsets, normalized ray components and
 * camera-space endpoints at magnitude 2^124. For depth above one metre the allowable
 * normalized ray magnitude is reduced by the depth before the endpoint is evaluated.
 *
 * Compile-time: grid dimensions, spatial context, band metadata and view topology.
 * Per-frame: forward flow, observed and predicted depths, masks, calibration words (including
 * visibility tolerance if enabled) and upstream certificate.
 */
export class GPURasterSceneFlow implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly plan: RasterSceneFlowPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPURasterSceneFlowProps) {
    this.plan = resolveSceneFlowProps(props);
    this.id = this.plan.id;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = createRasterSceneFlowNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export const SCENE_FLOW_STATUS_FIELDS = ['complete', 'approximation'] as const;

/** Validated and captured views supplied to the graph builder. @internal */
export type RasterSceneFlowPlan = ReturnType<typeof resolveSceneFlowProps>;

function resolveSceneFlowProps(props: GPURasterSceneFlowProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'grid',
    'flow',
    'firstDepth',
    'secondDepth',
    'predictedSecondDepth',
    'mask',
    'inputComplete',
    'parameters',
    'spatialContext',
    'output'
  ]);
  const id = fields.id ?? RASTER_SCENE_FLOW_ID;
  const {width, height, pixelCount} = resolveRasterSceneFlowShape(id, fields.grid);
  const spatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    fields.spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters']}
  );
  validateRequirement(
    id,
    spatialContext.units === 'meters',
    "spatialContext.units must be 'meters'"
  );

  validateRequirement(id, fields.flow != null, 'flow must supply packed float32 u and v views');
  const flow = captureConstructionFields(fields.flow, ['u', 'v']);
  validateSceneFlowView(id, 'flow.u', flow.u, 'float32', pixelCount);
  validateSceneFlowView(id, 'flow.v', flow.v, 'float32', pixelCount);
  const firstDepth = captureDepthBand(id, 'firstDepth', fields.firstDepth, pixelCount);
  const secondDepth = captureDepthBand(id, 'secondDepth', fields.secondDepth, pixelCount);
  const predictedSecondDepth =
    fields.predictedSecondDepth === undefined
      ? undefined
      : captureDepthBand(id, 'predictedSecondDepth', fields.predictedSecondDepth, pixelCount);
  const {mask, inputComplete, parameters} = fields;
  if (mask !== undefined) validateSceneFlowView(id, 'mask', mask, 'uint32', pixelCount);
  if (inputComplete !== undefined) {
    validateSceneFlowView(id, 'inputComplete', inputComplete, 'uint32', 1);
  }
  validateSceneFlowView(
    id,
    'parameters',
    parameters,
    'float32',
    predictedSecondDepth === undefined
      ? GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
      : GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH
  );

  validateRequirement(
    id,
    fields.output != null,
    'output must supply displacement, validity and status'
  );
  const destination = captureConstructionFields(fields.output, [
    'displacement',
    'validity',
    'rowStatus',
    'status'
  ]);
  validateRequirement(
    id,
    destination.status != null,
    'output.status must supply complete and approximation'
  );
  const status = captureWritableStatusFields(id, destination.status, SCENE_FLOW_STATUS_FIELDS);
  const {displacement, validity, rowStatus} = destination;
  const output = {displacement, validity, rowStatus, status};
  validateSceneFlowView(id, 'output.displacement', output.displacement, 'float32x3', pixelCount);
  validateSceneFlowView(id, 'output.validity', output.validity, 'uint32', pixelCount);
  validateSceneFlowVisibilityPorts(id, predictedSecondDepth !== undefined, rowStatus !== undefined);
  if (rowStatus !== undefined) {
    validateSceneFlowView(id, 'output.rowStatus', rowStatus, 'uint32', pixelCount);
  }
  for (const field of SCENE_FLOW_STATUS_FIELDS) {
    validateSceneFlowView(id, `output.status.${field}`, status[field], 'uint32', 1);
  }
  const namedInputs = {
    'flow.u': flow.u,
    'flow.v': flow.v,
    'firstDepth.storage.values': firstDepth.values,
    'firstDepth.validity': firstDepth.validity,
    'secondDepth.storage.values': secondDepth.values,
    'secondDepth.validity': secondDepth.validity,
    'predictedSecondDepth.storage.values': predictedSecondDepth?.values,
    'predictedSecondDepth.validity': predictedSecondDepth?.validity,
    mask,
    inputComplete,
    parameters
  };
  const namedOutputs = {
    'output.displacement': output.displacement,
    'output.validity': output.validity,
    'output.rowStatus': rowStatus,
    'output.status.complete': status.complete,
    'output.status.approximation': status.approximation
  };
  validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);
  return {
    id,
    width,
    height,
    pixelCount,
    flow,
    firstDepth,
    secondDepth,
    predictedSecondDepth,
    mask,
    inputComplete,
    parameters,
    output,
    namedViews: {...namedInputs, ...namedOutputs}
  };
}

function captureDepthBand(
  id: string,
  name: 'firstDepth' | 'secondDepth' | 'predictedSecondDepth',
  band: GPURasterBufferBand<'float32'>,
  pixelCount: number
) {
  validateRequirement(
    id,
    typeof band === 'object' && band !== null,
    `${name} must be a packed float32 buffer band`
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
    format === 'float32' && storage?.kind === 'buffer',
    `${name} must be a packed float32 buffer band`
  );
  validateRequirement(
    id,
    (scale ?? 1) === 1 && (offset ?? 0) === 0,
    `${name}.scale and offset must be identity (1 and 0) for metric camera depth`
  );
  validateRequirement(
    id,
    noDataValue === undefined || Number.isNaN(noDataValue),
    `${name}.noDataValue must be NaN or omitted. Supply a validity view for other nodata values`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateSceneFlowView(id, `${name}.storage.values`, values, 'float32', pixelCount);
  if (validity !== undefined) {
    validateSceneFlowView(id, `${name}.validity`, validity, 'uint32', pixelCount);
  }
  return {values, validity};
}

function validateSceneFlowView<Format extends 'float32' | 'float32x3' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: RASTER_SCENE_FLOW_ID}, name);
  validateViewLength(id, name, view, length);
}
