// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {
  GraphDataView,
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer
} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPUCompletenessStatusPort,
  type GPUUncertaintyStatusPort,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSinglePackedView} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterOpticalFlowComponents} from '../gpu-raster-optical-flow';
import {
  createRasterMaskWarpNodes,
  getRasterMaskWarpReductionLevelCount
} from './raster-mask-warp-nodes';
import {
  RASTER_MASK_WARP_ID,
  RASTER_MASK_WARP_STATUS_FIELDS,
  resolveRasterMaskWarpGrid,
  validateRasterMaskWarpSampling,
  type RasterMaskWarpFormat,
  type RasterMaskWarpSampling
} from './raster-mask-warp-parameters';

export type GPURasterMaskWarpOutput<Format extends RasterMaskWarpFormat = RasterMaskWarpFormat> = {
  /** Warped samples. Unavailable cells contain 0xffffffff for IDs and NaN for probabilities. */
  values: GraphDataView<Format>;
  /** One for a usable sample, including genuine background. Zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** One word per pixel: 0 uncovered, 1 covered, 2 marked occluded by the supplied visibility. */
  coverage: GraphDataView<'uint32'>;
  /** `complete` certifies full target coverage. `unresolvedCount` counts invalid target pixels. */
  status?: GPUCompletenessStatusPort & Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>;
};

export type GPURasterMaskWarpProps<Format extends RasterMaskWarpFormat = RasterMaskWarpFormat> = {
  id?: string;
  /** The common, caller-aligned grid. Pixel centers are indexed by integer columns and rows. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Previous-frame IDs or probabilities. ID 0 is background. ID 0xffffffff is reserved for no-data. */
  input: GPURasterBufferBand<Format>;
  /** Target-aligned pixel displacements pointing into the previous frame. */
  flow: GPURasterOpticalFlowComponents;
  /** Optional target-aligned mask where zero indicates unusable flow. */
  flowValidity?: GraphDataView<'uint32'>;
  /** Target-aligned visibility: zero marks occlusion, nonzero requests sampling. */
  visibility: GraphDataView<'uint32'>;
  /** Optional upstream certificates. Each supplied scalar must equal one to allow sampling. */
  inputComplete?: GraphDataView<'uint32'>;
  flowComplete?: GraphDataView<'uint32'>;
  /** Nearest uses half ties toward increasing index. Bilinear needs every positive-weight tap. */
  sampling: RasterMaskWarpSampling;
  output: GPURasterMaskWarpOutput<Format>;
};

/**
 * Inverse mask propagation on one shared pixel grid. For target center (column, row), gather at
 * (column + flow.u, row + flow.v) in the previous frame. For RAFT, supply the target as its first
 * image and the previous frame as its second. Pass model validity and certificates when available.
 * Visible destinations without usable samples are uncovered; visibility zero takes precedence and
 * marks occlusion. Probability inputs must be finite and in [0, 1].
 * Devices may treat subnormal float32 flow components as zero.
 *
 * Compile-time: grid dimensions, sampling convention, format and view topology.
 * Per-frame: contents of the previous band, flow, visibility, validity and certificates.
 */
export class GPURasterMaskWarp implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: RasterMaskWarpPlan;

  constructor(props: GPURasterMaskWarpProps) {
    this.plan = resolveRasterMaskWarpProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createRasterMaskWarpNodes(graph, this.plan);
  }
}

export type RasterMaskWarpPlan = ReturnType<typeof resolveRasterMaskWarpProps>;

function resolveRasterMaskWarpProps(props: GPURasterMaskWarpProps) {
  validateRequirement(
    RASTER_MASK_WARP_ID,
    props !== null && typeof props === 'object',
    'props must supply grid, input, flow, visibility, sampling and output'
  );
  const fields = captureConstructionFields(props, [
    'id',
    'grid',
    'input',
    'flow',
    'flowValidity',
    'visibility',
    'inputComplete',
    'flowComplete',
    'sampling',
    'output'
  ]);
  const id = fields.id ?? RASTER_MASK_WARP_ID;
  const {width, height, pixelCount} = resolveRasterMaskWarpGrid(id, fields.grid);
  validateRequirement(
    id,
    fields.input !== null && typeof fields.input === 'object',
    'input must be a uint32 or float32 buffer band'
  );
  const {format, storage, validity, noDataValue, scale, offset} = captureConstructionFields(
    fields.input,
    ['format', 'storage', 'validity', 'noDataValue', 'scale', 'offset']
  );
  validateRasterMaskWarpSampling(id, format, fields.sampling);
  validateRequirement(id, storage?.kind === 'buffer', 'input.storage must be a buffer');
  validateRequirement(
    id,
    noDataValue === undefined || (format === 'uint32' && noDataValue === 0xffffffff),
    'input.noDataValue must be undefined or 0xffffffff for uint32. Use input.validity for other missing samples'
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    'input.scale and input.offset must be identity (1 and 0). Supply calibrated values'
  );
  const inputValues = storage.values;
  checkView(id, 'input.storage.values', inputValues, format, pixelCount);
  validateRequirement(
    id,
    fields.flow !== null && typeof fields.flow === 'object',
    'flow must supply u and v views'
  );
  const flow = captureConstructionFields(fields.flow, ['u', 'v']);
  checkView(id, 'flow.u', flow.u, 'float32', pixelCount);
  checkView(id, 'flow.v', flow.v, 'float32', pixelCount);
  const {flowValidity, visibility, inputComplete, flowComplete} = fields;
  checkView(id, 'visibility', visibility, 'uint32', pixelCount);
  const optionalInputs = {
    'input.validity': validity,
    flowValidity,
    inputComplete,
    flowComplete
  };
  for (const [name, view] of Object.entries(optionalInputs)) {
    if (view !== undefined) {
      const length = name === 'inputComplete' || name === 'flowComplete' ? 1 : pixelCount;
      checkView(id, name, view, 'uint32', length);
    }
  }
  validateRequirement(
    id,
    fields.output !== null && typeof fields.output === 'object',
    'output must supply values, validity and coverage'
  );
  const outputFields = captureConstructionFields(fields.output, [
    'values',
    'validity',
    'coverage',
    'status'
  ]);
  const status = outputFields.status;
  validateRequirement(
    id,
    status === undefined || (status !== null && typeof status === 'object'),
    'output.status must map complete and unresolvedCount to views'
  );
  const output = {
    ...outputFields,
    status: status && captureWritableStatusFields(id, status, RASTER_MASK_WARP_STATUS_FIELDS)
  };
  checkView(id, 'output.values', output.values, format, pixelCount);
  checkView(id, 'output.validity', output.validity, 'uint32', pixelCount);
  checkView(id, 'output.coverage', output.coverage, 'uint32', pixelCount);
  for (const name of RASTER_MASK_WARP_STATUS_FIELDS) {
    const view = output.status?.[name];
    if (view !== undefined) checkView(id, `output.status.${name}`, view, 'uint32', 1);
  }
  const namedInputs = {
    'input.storage.values': inputValues,
    'flow.u': flow.u,
    'flow.v': flow.v,
    visibility,
    ...optionalInputs
  };
  const namedOutputs = {
    'output.values': output.values,
    'output.validity': output.validity,
    'output.coverage': output.coverage,
    'output.status.complete': output.status?.complete,
    'output.status.unresolvedCount': output.status?.unresolvedCount
  };
  validateDisjointWritableViews(id, namedOutputs);
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);

  const hasStatus = Boolean(output.status?.complete || output.status?.unresolvedCount);
  // Classify visibility, warp, and optionally sum validity and publish the requested scalars.
  const estimatedCommandNodeCount =
    2 + (hasStatus ? getRasterMaskWarpReductionLevelCount(pixelCount) + 2 : 0);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    width,
    height,
    pixelCount,
    format,
    sampling: fields.sampling,
    inputValues,
    inputValidity: validity,
    flow,
    flowValidity,
    visibility,
    inputComplete,
    flowComplete,
    output,
    namedInputs,
    namedOutputs,
    estimatedCommandNodeCount
  };
}

function checkView(
  id: string,
  name: string,
  view: GraphDataView,
  format: RasterMaskWarpFormat,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}
