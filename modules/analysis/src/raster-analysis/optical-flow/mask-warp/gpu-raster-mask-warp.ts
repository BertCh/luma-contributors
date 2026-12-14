// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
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
import type {
  GPURasterMaskWarpAssociation,
  GPURasterMaskWarpAssociationOutput
} from '../mask-association/index';
import {
  captureRasterMaskAssociation,
  RASTER_MASK_ASSOCIATION_NODE_COUNT
} from '../mask-association/raster-mask-association-parameters';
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
  /** Optional fixed-capacity, bidirectional instance correspondence on jointly observed pixels. */
  association?: GPURasterMaskWarpAssociationOutput;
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
  /** Optional current-frame association for uint32 input. Requires `output.association`. */
  association?: GPURasterMaskWarpAssociation;
  output: GPURasterMaskWarpOutput<Format>;
};

/**
 * Inverse mask propagation on one shared pixel grid. For target center (column, row), gather at
 * (column + flow.u, row + flow.v) in the previous frame. For RAFT, supply the target as its first
 * image and the previous frame as its second. Pass model validity and certificates when available.
 * Visible destinations without usable samples are uncovered; visibility zero takes precedence and
 * marks occlusion. Probability inputs must be finite and in [0, 1].
 * Devices may treat subnormal float32 flow components as zero.
 * Optional instance association selects only unique reciprocal maxima of exact intersection over
 * union on jointly observed target pixels. Observed background contributes to instance areas.
 *
 * Compile-time: grid dimensions, sampling convention, format, instance capacities and view topology.
 * Per-frame: contents of both bands, ID tables, flow, visibility, validity and certificates.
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
    'association',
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
    'status',
    'association'
  ]);
  const status = outputFields.status;
  validateRequirement(
    id,
    status === undefined || (status !== null && typeof status === 'object'),
    'output.status must map complete and unresolvedCount to views'
  );
  const output = {
    values: outputFields.values,
    validity: outputFields.validity,
    coverage: outputFields.coverage,
    status: status && captureWritableStatusFields(id, status, RASTER_MASK_WARP_STATUS_FIELDS)
  };
  checkView(id, 'output.values', output.values, format, pixelCount);
  checkView(id, 'output.validity', output.validity, 'uint32', pixelCount);
  checkView(id, 'output.coverage', output.coverage, 'uint32', pixelCount);
  for (const name of RASTER_MASK_WARP_STATUS_FIELDS) {
    const view = output.status?.[name];
    if (view !== undefined) checkView(id, `output.status.${name}`, view, 'uint32', 1);
  }
  const association = resolveRasterMaskAssociation(
    id,
    format,
    pixelCount,
    fields.association,
    outputFields.association
  );
  const namedInputs = {
    'input.storage.values': inputValues,
    'flow.u': flow.u,
    'flow.v': flow.v,
    visibility,
    ...optionalInputs,
    ...association?.namedInputs
  };
  const namedWarpOutputs = {
    'output.values': output.values,
    'output.validity': output.validity,
    'output.coverage': output.coverage,
    'output.status.complete': output.status?.complete,
    'output.status.unresolvedCount': output.status?.unresolvedCount
  };
  const namedOutputs = {...namedWarpOutputs, ...association?.namedOutputs};
  validateDisjointWritableViews(id, namedWarpOutputs);
  if (association) {
    // The two association publications and the scalar status each bind different output groups.
    validateDisjointWritableViews(id, namedOutputs, {separateDispatches: true});
    for (const group of Object.values(association.writableGroups)) {
      validateDisjointWritableViews(id, group, {strictAlignedBindings: true});
    }
  }
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);

  const hasStatus = Boolean(output.status?.complete || output.status?.unresolvedCount);
  // Classify visibility, warp, and optionally sum validity and publish the requested scalars.
  const estimatedCommandNodeCount =
    2 +
    (hasStatus ? getRasterMaskWarpReductionLevelCount(pixelCount) + 2 : 0) +
    (association ? RASTER_MASK_ASSOCIATION_NODE_COUNT : 0);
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
    association,
    namedInputs,
    namedOutputs,
    estimatedCommandNodeCount
  };
}

function resolveRasterMaskAssociation(
  id: string,
  format: RasterMaskWarpFormat,
  pixelCount: number,
  inputs: GPURasterMaskWarpAssociation | undefined,
  output: GPURasterMaskWarpAssociationOutput | undefined
) {
  const association = captureRasterMaskAssociation(id, format, inputs, output, 'views');
  if (!association) return undefined;
  const {previousInstanceCapacity, currentInstanceCapacity} = association;
  const {
    format: currentFormat,
    storage,
    validity,
    noDataValue,
    scale,
    offset
  } = captureConstructionFields(association.currentInstances, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    currentFormat === 'uint32' && storage?.kind === 'buffer',
    'association.currentInstances must use uint32 buffer storage'
  );
  validateRequirement(
    id,
    noDataValue === undefined || noDataValue === 0xffffffff,
    'association.currentInstances.noDataValue must be undefined or 0xffffffff'
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    'association.currentInstances.scale and offset must be identity (1 and 0)'
  );
  const currentValues = storage.values;
  const namedInputs = {
    'association.previousInstanceIds': association.previousInstanceIds,
    'association.currentInstanceIds': association.currentInstanceIds,
    'association.currentInstances.storage.values': currentValues,
    'association.currentInstances.validity': validity,
    'association.currentComplete': association.currentComplete
  };
  checkView(
    id,
    'association.previousInstanceIds',
    association.previousInstanceIds,
    'uint32',
    previousInstanceCapacity
  );
  checkView(
    id,
    'association.currentInstanceIds',
    association.currentInstanceIds,
    'uint32',
    currentInstanceCapacity
  );
  checkView(id, 'association.currentInstances.storage.values', currentValues, 'uint32', pixelCount);
  if (validity !== undefined) {
    checkView(id, 'association.currentInstances.validity', validity, 'uint32', pixelCount);
  }
  if (association.currentComplete !== undefined) {
    checkView(id, 'association.currentComplete', association.currentComplete, 'uint32', 1);
  }
  const writableGroups: Record<'previous' | 'current' | 'status', Record<string, GraphDataView>> = {
    previous: {},
    current: {},
    status: {}
  };
  for (const side of ['previous', 'current'] as const) {
    const length = side === 'previous' ? previousInstanceCapacity : currentInstanceCapacity;
    const rows = association.output[side];
    for (const name of [
      'matchedInstanceIds',
      'intersectionOverUnion',
      'associationStatus'
    ] as const) {
      const path = `output.association.${side}.${name}`;
      const view = rows[name];
      checkView(id, path, view, name === 'intersectionOverUnion' ? 'float32' : 'uint32', length);
      writableGroups[side][path] = view;
    }
  }
  for (const name of ['complete', 'invalidCount'] as const) {
    const path = `output.association.status.${name}`;
    const view = association.output.status[name];
    checkView(id, path, view, 'uint32', 1);
    writableGroups.status[path] = view;
  }
  return {
    previousInstanceCapacity,
    currentInstanceCapacity,
    previousInstanceIds: association.previousInstanceIds,
    currentInstanceIds: association.currentInstanceIds,
    currentValues,
    currentValidity: validity,
    currentComplete: association.currentComplete,
    output: association.output,
    namedInputs,
    namedOutputs: {...writableGroups.previous, ...writableGroups.current, ...writableGroups.status},
    writableGroups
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
