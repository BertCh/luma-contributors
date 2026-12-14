// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createDepthReprojectionNodes} from './depth-reprojection-nodes';
import {
  DEPTH_REPROJECTION_APPROXIMATION_FIELDS,
  DEPTH_REPROJECTION_ID,
  DEPTH_REPROJECTION_PARAMETER_COUNT,
  DEPTH_REPROJECTION_TRANSFORM_LENGTH,
  resolveDepthReprojectionFillRadius,
  resolveDepthReprojectionGrid,
  resolveDepthReprojectionSpatialContext,
  type DepthReprojectionGrid
} from './depth-reprojection-parameters';

export type GPUDepthReprojectionOutput = {
  /** Current camera axial Z in metres. Missing pixels contain NaN. */
  depth: GraphDataView<'float32'>;
  /** One for a usable depth, including a filled hole or a fresh observation. Zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Frames since inference. Zero for fresh, saturates at 0xfffffffe, 0xffffffff for missing. */
  age: GraphDataView<'uint32'>;
  /** 0 valid, 1 hole (including filled holes), 2 disocclusion, 3 outside the source frustum. */
  pixelStatus: GraphDataView<'uint32'>;
  /** One for propagated or hole-filled depth. Zero for fresh or missing depth. */
  propagatedFraction: GraphDataView<'float32'>;
  /** Optional scalar. One because disocclusion evidence is sampled and coverage is conservative. */
  status?: GPUApproximationStatusPort;
};

export type GPUDepthReprojectionProps = {
  id?: string;
  /** Previous image dimensions. Integer columns and rows denote pixel centers. */
  grid: DepthReprojectionGrid;
  /** Current image dimensions. Defaults to grid. */
  outputGrid?: DepthReprojectionGrid;
  /** Calibrated float32 axial Z in [2^-32, 2^32] metres. Use band validity for no-data. */
  input: GPURasterBufferBand<'float32'>;
  /** Previous ages in grid order. Omit to treat every usable input depth as fresh. */
  previousAge?: GraphDataView<'uint32'>;
  /** One uint32 frame-index delta per submission, at least one. Zero suppresses propagation. */
  frameGap: GraphDataView<'uint32'>;
  /** Rigid row-major float32 3×4 [R | translation], from previous camera to current camera. */
  previousToCurrent: GraphDataView<'float32'>;
  /** Optional per-frame pose availability. Only one authorizes propagation. */
  previousToCurrentValidity?: GraphDataView<'uint32'>;
  /** Two shared integer-centre pinhole records followed by the depth edge threshold. */
  parameters: GraphDataView<'float32'>;
  /** Valid depth within the supported range on the current grid overrides propagation. */
  freshDepth?: GPURasterBufferBand<'float32'>;
  /** Euclidean radius in pixels for one-pass filling of ordinary holes. Defaults to zero. */
  fillRadius?: number;
  /** Local camera coordinates in metres. Omit for the native camera convention. */
  spatialContext?: GPUSpatialContext;
  output: GPUDepthReprojectionOutput;
};

/**
 * Forward-splats a previous pinhole depth image through a caller-supplied rigid transform.
 * Cameras use +X right, +Y down, +Z forward and zero-based pixel centers. Nearest-pixel rounding
 * compares in camera numerator units and takes half ties toward increasing indices.
 * The smallest positive current Z wins each pixel.
 * Equal float32 depth keys select the smallest previous row-major pixel index.
 *
 * At a source depth edge, both depths project along the same boundary ray. Translation that
 * separates the projected sides marks the visible gap as disoccluded. An empty pixel is outside
 * when its current ray cannot overlap the previous image frustum in the supported depth range.
 * Other empty pixels are holes. Only holes can copy a direct splat from the fill disk.
 * For equally close donors the smallest current row-major pixel index wins.
 * Focals are in [2^-16, 2^16] pixels, principal points within ±2^16 pixels, and source and
 * current depths in [2^-32, 2^32] metres. Translation components are within ±2^32 metres.
 *
 * Compile-time: both grids, fill radius, spatial context and view shapes/identities.
 * Per-frame: view contents, including calibration, pose, validity, previous age, frame gap and
 * fresh depth. The GPU checks the pose rotation's row and column Gram matrices and determinant
 * once per submission.
 */
export class GPUDepthReprojection implements GPUCommandNodeProducer {
  readonly id: string;
  // Eight local nodes plus at most eight normalization, scan and scatter nodes for one source view.
  readonly estimatedCommandNodeCount = 16;
  private readonly plan: DepthReprojectionPlan;

  constructor(props: GPUDepthReprojectionProps) {
    this.plan = resolveDepthReprojectionProps(props);
    this.id = this.plan.id;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createDepthReprojectionNodes(graph, this.plan);
  }
}

export type DepthReprojectionPlan = ReturnType<typeof resolveDepthReprojectionProps>;

function checkView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: 'GPUDepthReprojection'}, name);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}

function captureDepthBand(
  id: string,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  length: number
) {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must be a depth band`
  );
  const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(id, format === 'float32', `${name}.format must be float32 axial depth`);
  validateRequirement(id, storage?.kind === 'buffer', `${name}.storage must be a buffer`);
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    `${name}.scale and ${name}.offset must be identity (1 and 0)`
  );
  validateRequirement(
    id,
    noDataValue === undefined || Number.isNaN(noDataValue),
    `${name}.noDataValue must be undefined or NaN. Use ${name}.validity for missing depth`
  );
  const values = storage.values;
  checkView(id, `${name}.storage.values`, values, 'float32', length);
  if (validity !== undefined) checkView(id, `${name}.validity`, validity, 'uint32', length);
  return {values, validity};
}

function resolveDepthReprojectionProps(props: GPUDepthReprojectionProps) {
  validateRequirement(
    DEPTH_REPROJECTION_ID,
    props !== null && typeof props === 'object',
    'props must supply grid, input, frameGap, previousToCurrent, parameters and output'
  );
  const fields = captureConstructionFields(props, [
    'id',
    'grid',
    'outputGrid',
    'input',
    'previousAge',
    'frameGap',
    'previousToCurrent',
    'previousToCurrentValidity',
    'parameters',
    'freshDepth',
    'fillRadius',
    'spatialContext',
    'output'
  ]);
  const id = fields.id ?? DEPTH_REPROJECTION_ID;
  resolveDepthReprojectionSpatialContext(id, fields.spatialContext);
  const grid = resolveDepthReprojectionGrid(id, 'grid', fields.grid);
  const outputGrid =
    fields.outputGrid === undefined
      ? grid
      : resolveDepthReprojectionGrid(id, 'outputGrid', fields.outputGrid);
  const fillRadius = resolveDepthReprojectionFillRadius(id, fields.fillRadius);
  const {parameters, previousAge, frameGap, previousToCurrent, previousToCurrentValidity} = fields;
  const input = captureDepthBand(id, 'input', fields.input, grid.pixelCount);
  const freshDepth =
    fields.freshDepth === undefined
      ? undefined
      : captureDepthBand(id, 'freshDepth', fields.freshDepth, outputGrid.pixelCount);
  if (previousAge !== undefined)
    checkView(id, 'previousAge', previousAge, 'uint32', grid.pixelCount);
  checkView(id, 'frameGap', frameGap, 'uint32', 1);
  checkView(id, 'parameters', parameters, 'float32', DEPTH_REPROJECTION_PARAMETER_COUNT);
  checkView(
    id,
    'previousToCurrent',
    previousToCurrent,
    'float32',
    DEPTH_REPROJECTION_TRANSFORM_LENGTH
  );
  if (previousToCurrentValidity !== undefined) {
    checkView(id, 'previousToCurrentValidity', previousToCurrentValidity, 'uint32', 1);
  }
  validateRequirement(
    id,
    fields.output !== null && typeof fields.output === 'object',
    'output must supply depth, validity, age, pixelStatus and propagatedFraction'
  );
  const outputFields = captureConstructionFields(fields.output, [
    'depth',
    'validity',
    'age',
    'pixelStatus',
    'propagatedFraction',
    'status'
  ]);
  validateRequirement(
    id,
    outputFields.status === undefined ||
      (outputFields.status !== null && typeof outputFields.status === 'object'),
    'output.status must map approximation to a scalar view'
  );
  const output = {
    ...outputFields,
    status:
      outputFields.status &&
      captureWritableStatusFields(id, outputFields.status, DEPTH_REPROJECTION_APPROXIMATION_FIELDS)
  };
  const {pixelCount} = outputGrid;
  checkView(id, 'output.depth', output.depth, 'float32', pixelCount);
  checkView(id, 'output.validity', output.validity, 'uint32', pixelCount);
  checkView(id, 'output.age', output.age, 'uint32', pixelCount);
  checkView(id, 'output.pixelStatus', output.pixelStatus, 'uint32', pixelCount);
  checkView(id, 'output.propagatedFraction', output.propagatedFraction, 'float32', pixelCount);
  if (output.status?.approximation !== undefined) {
    checkView(id, 'output.status.approximation', output.status.approximation, 'uint32', 1);
  }
  const namedInputs = {
    'input.storage.values': input.values,
    'input.validity': input.validity,
    previousAge,
    frameGap,
    previousToCurrent,
    previousToCurrentValidity,
    parameters,
    'freshDepth.storage.values': freshDepth?.values,
    'freshDepth.validity': freshDepth?.validity
  };
  const namedOutputs = {
    'output.depth': output.depth,
    'output.validity': output.validity,
    'output.age': output.age,
    'output.pixelStatus': output.pixelStatus,
    'output.propagatedFraction': output.propagatedFraction,
    'output.status.approximation': output.status?.approximation
  };
  validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);
  return {
    id,
    grid,
    outputGrid,
    fillRadius,
    input,
    freshDepth,
    previousAge,
    frameGap,
    previousToCurrent,
    previousToCurrentValidity,
    parameters,
    output,
    namedInputs,
    namedOutputs
  };
}
