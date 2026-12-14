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
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_BACKGROUND_LABEL} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUUncertaintyStatusPort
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
import type {GPURasterOpticalFlowComponents} from '../optical-flow/gpu-raster-optical-flow';
import type {GPURasterMaskWarpOutput} from '../optical-flow/mask-warp/index';
import {RASTER_MASK_WARP_STATUS_FIELDS} from '../optical-flow/mask-warp/raster-mask-warp-parameters';
import {createObjectPropagationNodes} from './object-propagation-nodes';
import {
  getObjectPropagationCommandNodeCount,
  GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH,
  MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT,
  OBJECT_PROPAGATION_ID,
  OBJECT_PROPAGATION_STATUS_FIELDS,
  resolveObjectPropagationGrid
} from './object-propagation-parameters';

export type GPUObjectPropagationObjects = {
  /** Reference [left, top, right, bottom] in integer-centre pixels. Right and bottom bounds are open. */
  boxes: GraphDataView<'float32x4'>;
  /** Strictly increasing IDs, including zero. Pad an unused suffix with 0xffffffff. */
  objectIds: GraphDataView<'uint32'>;
  /** Frames since fresh inference. Seed fresh rows with zero. */
  age: GraphDataView<'uint32'>;
};

export type GPUObjectPropagationOutput = GPUObjectPropagationObjects & {
  /** Current [left, top, right, bottom] in integer-centre pixels, clipped to the image edges. */
  boxes: GraphDataView<'float32x4'>;
  /** Distinct recovered source pixels divided by valid same-ID source pixels inside the box. */
  propagatedFraction: GraphDataView<'float32'>;
  /** One when a nonempty translated box was produced, including rows flagged for drift. */
  validity: GraphDataView<'uint32'>;
  /** One when either float32 component range exceeds driftThreshold. Zero without evaluated flow. */
  drift: GraphDataView<'uint32'>;
  /** Current-frame label values, validity and coverage, independent of the box dictionary. */
  mask: Omit<GPURasterMaskWarpOutput<'uint32'>, 'association'>;
  /** Optional current-to-reference backward field for the next step. Invalid paths hold NaNs. */
  currentToReference?: GPURasterOpticalFlowComponents;
  /**
   * complete certifies the listed objects: all are usable, retain all valid in-box support,
   * have no flagged drift, and supplied certificates and parameters were accepted. It does
   * not certify the entire label raster. unresolvedCount counts live rows without a usable box.
   */
  status: Required<GPUCompletenessStatusPort & Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>>;
};

export type GPUObjectPropagationProps = {
  id?: string;
  /** Dimensions of the common reference, previous, and current image lattice. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Native planar pixel coordinates, with no projected frame or datum. */
  spatialContext?: GPUSpatialContext;
  /** Fixed row count, including padded rows. */
  objectCount: number;
  objects: GPUObjectPropagationObjects;
  /** Reference-frame packed instance labels. Zero is a live ID and 0xffffffff is background. */
  input: GPURasterBufferBand<'uint32'>;
  /** RAFT layout, first image current and second image previous (backward flow). */
  flow: GPURasterOpticalFlowComponents;
  /** Previous-to-reference backward field. Omit on the first step after fresh inference. */
  previousToReference?: GPURasterOpticalFlowComponents;
  /** Optional nonzero current-frame flow-validity mask. */
  flowValidity?: GraphDataView<'uint32'>;
  /** Current-frame visibility. Zero marks occlusion. */
  visibility: GraphDataView<'uint32'>;
  /** Optional reference and step-flow certificates. Each supplied word must equal one. */
  inputComplete?: GraphDataView<'uint32'>;
  flowComplete?: GraphDataView<'uint32'>;
  /** Optional one-word uint32 source-frame gap. Omission uses one; zero withholds propagation. */
  frameGap?: GraphDataView<'uint32'>;
  /** Packed float32 threshold from getGPUObjectPropagationParameterValues, writable on replay. */
  parameters: GraphDataView<'float32'>;
  output: GPUObjectPropagationOutput;
};

/**
 * Propagates reference 2D boxes and labels entirely on the GPU. Every visible, valid destination
 * gathering a reference label inside its box votes with the negated backward displacement. The
 * componentwise median translates the box, then clips it to the current image. The float32
 * component ranges include competing matches. Coverage counts each reference source pixel once.
 *
 * For repeated steps keep the fresh labels and boxes fixed. Carry output.currentToReference into
 * previousToReference and advance the ages. Compose backward flow at subpixel positions before
 * gathering the reference labels. When the history ports are omitted the reference is the previous
 * frame and the contributor performs a single step.
 *
 * Pixel centres are at (column, row) for both boxes and mask warp. Box clipping uses the outer
 * image edges, from (-0.5, -0.5) to (width - 0.5, height - 0.5). A valid source box with no usable
 * update is copied with validity zero. Invalid boxes and padded rows publish a zero box. A malformed
 * ID dictionary withholds all box updates. Non-padding ages advance by frameGap with uint32
 * saturation even if propagation fails; padding ages are zero. Supply distinct input and output
 * buffers.
 *
 * Compile-time: grid, spatial context, object count, band metadata and view topology.
 * Per-frame: all view contents, including IDs, ages, masks, flow, certificates, frameGap and threshold.
 */
export class GPUObjectPropagation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ObjectPropagationPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUObjectPropagationProps) {
    this.plan = resolveObjectPropagationProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = createObjectPropagationNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export type ObjectPropagationPlan = ReturnType<typeof resolveObjectPropagationProps>;

type ObjectPropagationViewCheck = readonly [
  name: string,
  view: GraphDataView | undefined,
  format: 'float32' | 'float32x4' | 'uint32',
  length: number,
  optional?: boolean
];

function resolveObjectPropagationProps(props: GPUObjectPropagationProps) {
  validateRequirement(
    OBJECT_PROPAGATION_ID,
    props !== null && typeof props === 'object',
    'props must supply grid, objects, input, flow, visibility, parameters and output'
  );
  const fields = captureConstructionFields(props, [
    'id',
    'grid',
    'spatialContext',
    'objectCount',
    'objects',
    'input',
    'flow',
    'previousToReference',
    'flowValidity',
    'visibility',
    'inputComplete',
    'flowComplete',
    'frameGap',
    'parameters',
    'output'
  ]);
  const id = fields.id ?? OBJECT_PROPAGATION_ID;
  const {width, height, pixelCount} = resolveObjectPropagationGrid(id, fields.grid);
  const grid = {width, height};
  const spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, fields.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native']
  });
  validateRequirement(
    id,
    spatialContext.frame === undefined && spatialContext.datum === undefined,
    'spatialContext must use native planar image pixels without a frame or datum'
  );

  const {objectCount, flowValidity, visibility, inputComplete, flowComplete, frameGap, parameters} =
    fields;
  validateCapacity(id, 'objectCount', objectCount, 1, MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT);
  validateRequirement(
    id,
    fields.objects !== null && typeof fields.objects === 'object',
    'objects must supply boxes, objectIds and age'
  );
  const objects = captureConstructionFields(fields.objects, ['boxes', 'objectIds', 'age']);
  validateRequirement(
    id,
    fields.input !== null && typeof fields.input === 'object',
    'input must be a uint32 buffer band'
  );
  const band = captureConstructionFields(fields.input, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(id, band.format === 'uint32', 'input.format must be uint32');
  validateRequirement(id, band.storage?.kind === 'buffer', 'input.storage must be a buffer');
  const input = {...band, storage: captureConstructionFields(band.storage, ['kind', 'values'])};
  validateRequirement(
    id,
    fields.flow !== null && typeof fields.flow === 'object',
    'flow must supply u and v views'
  );
  const flow = captureConstructionFields(fields.flow, ['u', 'v']);
  validateRequirement(
    id,
    fields.output !== null && typeof fields.output === 'object',
    'output must supply boxes, objectIds, age, propagatedFraction, validity, drift, mask and status'
  );
  const outputFields = captureConstructionFields(fields.output, [
    'boxes',
    'objectIds',
    'age',
    'propagatedFraction',
    'validity',
    'drift',
    'mask',
    'currentToReference',
    'status'
  ]);
  validateRequirement(
    id,
    outputFields.mask !== null && typeof outputFields.mask === 'object',
    'output.mask must supply values, validity and coverage'
  );
  validateRequirement(
    id,
    outputFields.status !== null && typeof outputFields.status === 'object',
    'output.status must supply complete and unresolvedCount'
  );
  const maskFields = captureConstructionFields(outputFields.mask, [
    'values',
    'validity',
    'coverage',
    'status'
  ]);
  validateRequirement(
    id,
    !('association' in outputFields.mask) || outputFields.mask.association === undefined,
    'output.mask.association has no writer; supported fields are values, validity, coverage and status'
  );
  validateRequirement(
    id,
    maskFields.status === undefined ||
      (maskFields.status !== null && typeof maskFields.status === 'object'),
    'output.mask.status must map complete and unresolvedCount to packed uint32 views'
  );
  const maskStatus =
    maskFields.status &&
    captureWritableStatusFields(
      id,
      maskFields.status,
      RASTER_MASK_WARP_STATUS_FIELDS,
      'output.mask.status'
    );
  const previousToReference = captureOptionalFlow(
    id,
    'previousToReference',
    fields.previousToReference
  );
  const currentToReference = captureOptionalFlow(
    id,
    'output.currentToReference',
    outputFields.currentToReference
  );
  validateRequirement(
    id,
    !previousToReference || Boolean(currentToReference),
    'output.currentToReference must supply u and v when previousToReference is present'
  );
  const output = {
    ...outputFields,
    mask: {...maskFields, status: maskStatus},
    currentToReference,
    status: captureWritableStatusFields(id, outputFields.status, OBJECT_PROPAGATION_STATUS_FIELDS)
  };

  const viewChecks: readonly ObjectPropagationViewCheck[] = [
    ['objects.boxes', objects.boxes, 'float32x4', objectCount],
    ['objects.objectIds', objects.objectIds, 'uint32', objectCount],
    ['objects.age', objects.age, 'uint32', objectCount],
    ['parameters', parameters, 'float32', GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH],
    ['output.boxes', output.boxes, 'float32x4', objectCount],
    ['output.objectIds', output.objectIds, 'uint32', objectCount],
    ['output.age', output.age, 'uint32', objectCount],
    ['output.propagatedFraction', output.propagatedFraction, 'float32', objectCount],
    ['output.validity', output.validity, 'uint32', objectCount],
    ['output.drift', output.drift, 'uint32', objectCount],
    ['output.status.complete', output.status.complete, 'uint32', 1],
    ['output.status.unresolvedCount', output.status.unresolvedCount, 'uint32', 1],
    ['input.storage.values', input.storage.values, 'uint32', pixelCount],
    ['flow.u', flow.u, 'float32', pixelCount],
    ['flow.v', flow.v, 'float32', pixelCount],
    ['visibility', visibility, 'uint32', pixelCount],
    ['output.mask.values', output.mask.values, 'uint32', pixelCount],
    ['output.mask.validity', output.mask.validity, 'uint32', pixelCount],
    ['output.mask.coverage', output.mask.coverage, 'uint32', pixelCount],
    ['input.validity', input.validity, 'uint32', pixelCount, true],
    ['flowValidity', flowValidity, 'uint32', pixelCount, true],
    ['inputComplete', inputComplete, 'uint32', 1, true],
    ['flowComplete', flowComplete, 'uint32', 1, true],
    ['frameGap', frameGap, 'uint32', 1, true],
    ['output.mask.status.complete', maskStatus?.complete, 'uint32', 1, true],
    ['output.mask.status.unresolvedCount', maskStatus?.unresolvedCount, 'uint32', 1, true],
    ...(previousToReference
      ? ([
          ['previousToReference.u', previousToReference.u, 'float32', pixelCount],
          ['previousToReference.v', previousToReference.v, 'float32', pixelCount]
        ] as const)
      : []),
    ...(currentToReference
      ? ([
          ['output.currentToReference.u', currentToReference.u, 'float32', pixelCount],
          ['output.currentToReference.v', currentToReference.v, 'float32', pixelCount]
        ] as const)
      : [])
  ];
  for (const [name, view, format, length, optional] of viewChecks) {
    if (view === undefined && optional) continue;
    validateRequirement(id, view !== undefined, `${name} must be one packed view`);
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} buffer usage must include Buffer.STORAGE`
    );
  }

  validateRequirement(
    id,
    input.noDataValue === undefined || input.noDataValue === GPU_BACKGROUND_LABEL,
    `input.noDataValue must be undefined or 0x${GPU_BACKGROUND_LABEL.toString(16)} for uint32`
  );
  validateRequirement(
    id,
    (input.scale === undefined || input.scale === 1) &&
      (input.offset === undefined || input.offset === 0),
    'input.scale and input.offset must be identity (1 and 0)'
  );
  const warpProps = {
    grid,
    flow: currentToReference ?? flow,
    flowValidity,
    visibility,
    inputComplete,
    flowComplete,
    sampling: 'nearest'
  } as const;
  const namedInputs = {
    'objects.boxes': objects.boxes,
    'objects.objectIds': objects.objectIds,
    'objects.age': objects.age,
    parameters,
    'input.storage.values': input.storage.values,
    'input.validity': input.validity,
    'flow.u': flow.u,
    'flow.v': flow.v,
    'previousToReference.u': previousToReference?.u,
    'previousToReference.v': previousToReference?.v,
    flowValidity,
    visibility,
    inputComplete,
    flowComplete,
    frameGap
  };
  const namedOutputs = {
    'output.boxes': output.boxes,
    'output.objectIds': output.objectIds,
    'output.age': output.age,
    'output.propagatedFraction': output.propagatedFraction,
    'output.validity': output.validity,
    'output.drift': output.drift,
    'output.status.complete': output.status.complete,
    'output.status.unresolvedCount': output.status.unresolvedCount,
    'output.mask.values': output.mask.values,
    'output.mask.validity': output.mask.validity,
    'output.mask.coverage': output.mask.coverage,
    'output.mask.status.complete': maskStatus?.complete,
    'output.mask.status.unresolvedCount': maskStatus?.unresolvedCount
  };
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, namedInputs);
  const historyOutputs = {
    'output.currentToReference.u': currentToReference?.u,
    'output.currentToReference.v': currentToReference?.v
  };
  validateGraphOutputsDisjointFromInputs(id, historyOutputs, {...namedInputs, ...namedOutputs});
  // The mask values are rebound read-only only alongside private scratch, not other outputs.
  const allOutputs = {...namedOutputs, ...historyOutputs};
  validateDisjointWritableViews(id, allOutputs);

  const estimatedCommandNodeCount = getObjectPropagationCommandNodeCount(pixelCount, objectCount);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    width,
    height,
    pixelCount,
    objectCount,
    objects,
    input,
    flow,
    previousToReference,
    flowValidity,
    visibility,
    inputComplete,
    flowComplete,
    frameGap,
    parameters,
    output,
    warpProps,
    namedInputs,
    namedOutputs: allOutputs,
    estimatedCommandNodeCount
  };
}

function captureOptionalFlow(id: string, name: string, flow?: GPURasterOpticalFlowComponents) {
  if (flow === undefined) return undefined;
  validateRequirement(
    id,
    flow !== null && typeof flow === 'object',
    `${name} must supply u and v views`
  );
  return captureConstructionFields(flow, ['u', 'v']);
}
