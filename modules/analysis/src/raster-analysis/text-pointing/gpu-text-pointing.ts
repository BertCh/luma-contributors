// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {getRecipeDestinationKeys} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUImageDenseFeaturesOutput} from '../image-dense-features/index';
import {TINYCLIP_LIMITS, type GPUTinyCLIPEncoderOutput} from '../prompt-extraction/tinyclip/index';
import {createTextPointingNodes} from './text-pointing-kernels';
import {
  GPU_TEXT_POINTING_LIMITS,
  GPU_TEXT_POINTING_PARAMETER_LENGTH,
  GPU_TEXT_POINTING_PATCH_TRANSFORM_LENGTH,
  TEXT_POINTING_ID
} from './text-pointing-parameters';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;

const DETECTOR_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete',
  'invalidCount'
] as const;
const OUTPUT_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount'
] as const;
const DETECTOR_STATUS_FIELD_NAMES = new Set<string>(DETECTOR_STATUS_FIELDS);

/** An RF-DETR or D-FINE result with its pixelBoxes destination supplied, or equivalent inputs. */
export type GPUTextPointingDetections = {
  /**
   * Original-image [left, top, right, bottom] in pixel edges, as in RF-DETR and D-FINE.
   * After clipping, nonzero coordinates, both spans and the area must be normal float32 values.
   */
  pixelBoxes: GraphDataView<'float32x4'>;
  /** Live rows are [0, count) when supplied, otherwise all rows are live. */
  status?: Partial<Pick<GPUBoundedResultStatusPort, (typeof DETECTOR_STATUS_FIELDS)[number]>>;
};

/** Original-image, row-major foreground plane of one detector row. */
export type GPUTextPointingMask = {
  /** Binary uint32 (nonzero is foreground) or SAM float32 logits (strictly positive is foreground). */
  mask: FloatView | UintView;
  /** Optional SAM decode certificate. A value other than 1 excludes this candidate. */
  complete?: UintView;
};

export type GPUTextPointingQuery =
  | {
      kind: 'tinyclip';
      embeddingWidth: number;
      /** A certified, L2-normalized TinyCLIP text embedding for one query. */
      text: Pick<GPUTinyCLIPEncoderOutput, 'embedding' | 'status'>;
      /** Normalized TinyCLIP image embeddings, one row per detector slot and channels contiguous. */
      imageEmbeddings: FloatView;
      /** One encoder completion word per detector slot. */
      imageComplete: UintView;
    }
  | {
      kind: 'dinov2';
      embeddingWidth: number;
      patchColumns: number;
      patchRows: number;
      /** DINOv2 patches on an evenly tiled image grid, in row-major order. */
      features: Pick<GPUImageDenseFeaturesOutput, 'patchEmbeddings' | 'patchValidity'> & {
        status?: GPUImageDenseFeaturesOutput['status'];
      };
      /** One caller-chosen exemplar vector in the same DINOv2 feature space. */
      exemplarEmbedding: FloatView;
      exemplarComplete?: UintView;
      /** Optional tensor grid and per-frame transform packed from the video crop metadata. */
      patchTransform?: {
        tensorSize: readonly [width: number, height: number];
        parameters: FloatView;
      };
    }
  | {
      kind: 'phrase-selected';
      /** Original proposal row for each packed slot. The missing sentinel is 0xffffffff. */
      sourceRows: UintView;
      /** Optional per-row confidence in [0, 1], with NaN denoting an absent score. */
      confidence?: FloatView;
    };

/** Caller-owned packed output. The point records, identities and confidence write the live prefix. */
export type GPUTextPointingOutput = {
  /** Native integer-center XY followed by edge-origin normalized XY. */
  points: GraphDataView<'float32x4'>;
  /** Optional packed geometry handoff. Rows beyond status.count are filled with NaN. */
  pixelPoints?: GraphDataView<'float32x2'>;
  /** Calibrated or supplied confidence in [0, 1]. Missing phrase confidence is NaN. */
  confidence: FloatView;
  /** Original phrase proposal row, or zero-based detector row on embedding routes. */
  instance: UintView;
  /**
   * requiredCount counts retained instances before output truncation.
   * invalidCount counts locally unusable live rows with an otherwise usable query and parameters,
   * including threshold-passing rows whose supplied mask is unusable.
   * count, invalidCount and overflow describe processing of the supplied rows. complete also
   * requires a detector certificate and, for DINOv2, a patch encoder certificate.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof OUTPUT_STATUS_FIELDS)[number]>>;
};

/** Published views and their native XY convention, directly usable as a compact point prediction. */
export type GPUTextPointingResult = Readonly<GPUTextPointingOutput> & {
  readonly coordinateConvention: 'pixel-centre';
};

export type GPUTextPointingProps = {
  id?: string;
  /** Original image size in pixels. */
  width: number;
  height: number;
  /** Supports native planar image-pixel coordinates. */
  spatialContext?: GPUSpatialContext;
  detections: GPUTextPointingDetections;
  query: GPUTextPointingQuery;
  /** Sparse list indexed by input box slot, including after phrase packing. Unspecified slots use clipped box centres. */
  masks?: readonly (GPUTextPointingMask | undefined)[];
  /** Packed by getGPUTextPointingParameterValues. */
  parameters: FloatView;
  output: GPUTextPointingOutput;
};

type TextPointingViewFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32';

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  formats: readonly TextPointingViewFormat[],
  length?: number
): void {
  validateSinglePackedView(view, formats, {id, contributor: 'GPUTextPointing'}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

function captureQuery(
  id: string,
  query: GPUTextPointingQuery,
  capacity: number,
  inputs: Record<string, GraphDataView>
) {
  validateRequirement(
    id,
    query !== null && typeof query === 'object',
    'query must supply TinyCLIP, DINOv2, or phrase-selected input'
  );
  const {kind} = captureConstructionFields(query, ['kind']);
  validateRequirement(
    id,
    kind === 'tinyclip' || kind === 'dinov2' || kind === 'phrase-selected',
    "query.kind must be 'tinyclip', 'dinov2', or 'phrase-selected'"
  );
  if (kind === 'phrase-selected') {
    const {sourceRows, confidence} = captureConstructionFields(
      query as Extract<GPUTextPointingQuery, {kind: 'phrase-selected'}>,
      ['sourceRows', 'confidence']
    );
    validateView(id, 'query.sourceRows', sourceRows, ['uint32'], capacity);
    inputs['query.sourceRows'] = sourceRows;
    if (confidence !== undefined) {
      validateView(id, 'query.confidence', confidence, ['float32'], capacity);
      inputs['query.confidence'] = confidence;
    }
    return {kind, sourceRows, confidence} as const;
  }
  const {embeddingWidth} = captureConstructionFields(
    query as Exclude<GPUTextPointingQuery, {kind: 'phrase-selected'}>,
    ['embeddingWidth']
  );
  const limit =
    kind === 'tinyclip'
      ? TINYCLIP_LIMITS.maximumEmbeddingWidth
      : GPU_TEXT_POINTING_LIMITS.maximumExemplarWidth;
  validateCapacity(id, 'query.embeddingWidth', embeddingWidth, 1, limit);
  if (kind === 'tinyclip') {
    const {text, imageEmbeddings, imageComplete} = captureConstructionFields(
      query as Extract<GPUTextPointingQuery, {kind: 'tinyclip'}>,
      ['text', 'imageEmbeddings', 'imageComplete']
    );
    validateRequirement(
      id,
      text !== null && typeof text === 'object',
      'query.text must supply embedding and status.complete'
    );
    const {embedding, status} = captureConstructionFields(text, ['embedding', 'status']);
    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      'query.text.status must supply complete'
    );
    const {complete} = captureConstructionFields(status, ['complete']);
    validateView(id, 'query.text.embedding', embedding, ['float32'], embeddingWidth);
    validateView(id, 'query.text.status.complete', complete, ['uint32'], 1);
    validateView(
      id,
      'query.imageEmbeddings',
      imageEmbeddings,
      ['float32'],
      capacity * embeddingWidth
    );
    validateView(id, 'query.imageComplete', imageComplete, ['uint32'], capacity);
    Object.assign(inputs, {
      'query.text.embedding': embedding,
      'query.text.status.complete': complete,
      'query.imageEmbeddings': imageEmbeddings,
      'query.imageComplete': imageComplete
    });
    return {kind, embeddingWidth, embedding, complete, imageEmbeddings, imageComplete} as const;
  }

  const {patchColumns, patchRows, features, exemplarEmbedding, exemplarComplete, patchTransform} =
    captureConstructionFields(query as Extract<GPUTextPointingQuery, {kind: 'dinov2'}>, [
      'patchColumns',
      'patchRows',
      'features',
      'exemplarEmbedding',
      'exemplarComplete',
      'patchTransform'
    ]);
  const {maximumPatchCount} = GPU_TEXT_POINTING_LIMITS;
  validateCapacity(id, 'query.patchColumns', patchColumns, 1, maximumPatchCount);
  validateCapacity(
    id,
    'query.patchRows',
    patchRows,
    1,
    Math.floor(maximumPatchCount / patchColumns)
  );
  const patchCount = patchColumns * patchRows;
  validateRequirement(
    id,
    features !== null && typeof features === 'object',
    'query.features must supply patchEmbeddings'
  );
  const {patchEmbeddings, patchValidity, status} = captureConstructionFields(features, [
    'patchEmbeddings',
    'patchValidity',
    'status'
  ]);
  validateRequirement(
    id,
    status === undefined || (status !== null && typeof status === 'object'),
    'query.features.status must supply complete'
  );
  const featureComplete = status && captureConstructionFields(status, ['complete']).complete;
  validateView(
    id,
    'query.features.patchEmbeddings',
    patchEmbeddings,
    ['float32'],
    patchCount * embeddingWidth
  );
  validateView(id, 'query.exemplarEmbedding', exemplarEmbedding, ['float32'], embeddingWidth);
  inputs['query.features.patchEmbeddings'] = patchEmbeddings;
  inputs['query.exemplarEmbedding'] = exemplarEmbedding;
  if (patchValidity !== undefined) {
    validateView(id, 'query.features.patchValidity', patchValidity, ['uint32'], patchCount);
    inputs['query.features.patchValidity'] = patchValidity;
  }
  if (status !== undefined) {
    validateRequirement(
      id,
      featureComplete !== undefined,
      'query.features.status.complete must be a packed uint32 scalar'
    );
    validateView(id, 'query.features.status.complete', featureComplete, ['uint32'], 1);
    inputs['query.features.status.complete'] = featureComplete;
  }
  if (exemplarComplete !== undefined) {
    validateView(id, 'query.exemplarComplete', exemplarComplete, ['uint32'], 1);
    inputs['query.exemplarComplete'] = exemplarComplete;
  }
  let mappedTensor: {width: number; height: number; parameters: FloatView} | undefined;
  if (patchTransform !== undefined) {
    validateRequirement(
      id,
      patchTransform !== null && typeof patchTransform === 'object',
      'query.patchTransform must supply tensorSize and parameters'
    );
    const {tensorSize, parameters} = captureConstructionFields(patchTransform, [
      'tensorSize',
      'parameters'
    ]);
    validateRequirement(
      id,
      Array.isArray(tensorSize) && tensorSize.length === 2,
      'query.patchTransform.tensorSize must contain two dimensions'
    );
    const [width, height] = tensorSize;
    const limit = GPU_TEXT_POINTING_LIMITS.maximumImageDimension;
    validateCapacity(id, 'query.patchTransform.tensorSize.width', width, 1, limit);
    validateCapacity(id, 'query.patchTransform.tensorSize.height', height, 1, limit);
    validateView(
      id,
      'query.patchTransform.parameters',
      parameters,
      ['float32'],
      GPU_TEXT_POINTING_PATCH_TRANSFORM_LENGTH
    );
    inputs['query.patchTransform.parameters'] = parameters;
    mappedTensor = {width, height, parameters};
  }
  return {
    kind,
    embeddingWidth,
    patchColumns,
    patchRows,
    patchCount,
    patchEmbeddings,
    patchValidity,
    exemplarEmbedding,
    exemplarComplete,
    featureComplete,
    mappedTensor
  } as const;
}

function capturePlan(props: GPUTextPointingProps) {
  const {
    id = TEXT_POINTING_ID,
    width,
    height,
    spatialContext,
    detections,
    query,
    masks,
    parameters,
    output
  } = captureConstructionFields(props, [
    'id',
    'width',
    'height',
    'spatialContext',
    'detections',
    'query',
    'masks',
    'parameters',
    'output'
  ]);
  const context = resolveGPUSpatialContext(id, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native', 'none'],
    units: ['native']
  });
  validateRequirement(
    id,
    context.frame === undefined && context.datum === undefined,
    'spatialContext must use an unprojected image-pixel frame'
  );
  const limits = GPU_TEXT_POINTING_LIMITS;
  validateCapacity(id, 'width', width, 1, limits.maximumImageDimension);
  validateCapacity(id, 'height', height, 1, limits.maximumImageDimension);
  validateRequirement(
    id,
    detections !== null && typeof detections === 'object',
    'detections must supply pixelBoxes'
  );
  const {pixelBoxes, status} = captureConstructionFields(detections, ['pixelBoxes', 'status']);
  validateView(id, 'detections.pixelBoxes', pixelBoxes, ['float32x4']);
  const capacity = pixelBoxes.length;
  validateCapacity(id, 'detections.pixelBoxes.length', capacity, 0, limits.maximumObjectCount);
  validateView(id, 'parameters', parameters, ['float32'], GPU_TEXT_POINTING_PARAMETER_LENGTH);
  const inputs: Record<string, GraphDataView> = {'detections.pixelBoxes': pixelBoxes, parameters};
  validateRequirement(
    id,
    status === undefined || (status !== null && typeof status === 'object'),
    'detections.status must supply named uint32 scalar views'
  );
  const detectorStatus = status && captureConstructionFields(status, DETECTOR_STATUS_FIELDS);
  if (status && detectorStatus) {
    for (const name of getRecipeDestinationKeys(status)) {
      validateRequirement(
        id,
        DETECTOR_STATUS_FIELD_NAMES.has(name) ||
          (status as Record<string, unknown>)[name] === undefined,
        `detections.status.${name} must be one of ${DETECTOR_STATUS_FIELDS.join(', ')}`
      );
    }
    for (const name of DETECTOR_STATUS_FIELDS) {
      const view = detectorStatus[name];
      if (view === undefined) continue;
      const path = `detections.status.${name}`;
      validateView(id, path, view, ['uint32'], 1);
      inputs[path] = view;
    }
  }
  const queryPlan = captureQuery(id, query, capacity, inputs);
  validateRequirement(
    id,
    masks === undefined || Array.isArray(masks),
    'masks must be an array indexed by detector row'
  );
  validateCapacity(id, 'masks.length', masks?.length ?? 0, 0, capacity);
  const maskPlans: {row: number; mask: FloatView | UintView; complete?: UintView}[] = [];
  for (const [row, entry] of (masks ?? []).entries()) {
    if (entry === undefined) continue;
    validateRequirement(
      id,
      entry !== null && typeof entry === 'object',
      `masks[${row}] must supply a foreground plane`
    );
    const {mask, complete} = captureConstructionFields(entry, ['mask', 'complete']);
    const name = `masks[${row}]`;
    validateView(id, `${name}.mask`, mask, ['uint32', 'float32'], width * height);
    inputs[`${name}.mask`] = mask;
    if (complete !== undefined) {
      validateView(id, `${name}.complete`, complete, ['uint32'], 1);
      inputs[`${name}.complete`] = complete;
    }
    maskPlans.push({row, mask, complete});
  }
  if (maskPlans.length > 0) {
    validateCapacity(id, 'width with masks', width, 1, limits.maximumMaskDimension);
    validateCapacity(id, 'height with masks', height, 1, limits.maximumMaskDimension);
    validateCapacity(id, 'masks supplied count', maskPlans.length, 1, limits.maximumMaskCount);
    validateCapacity(
      id,
      'masks padded cell count',
      (width + 2) * (height + 2) * maskPlans.length,
      1,
      limits.maximumPaddedMaskCellCount
    );
  }

  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output must supply points, confidence, instance and status'
  );
  const destinations = captureConstructionFields(output, [
    'points',
    'pixelPoints',
    'confidence',
    'instance',
    'status'
  ]);
  validateView(id, 'output.points', destinations.points, ['float32x4']);
  const outputCapacity = destinations.points.length;
  validateCapacity(id, 'output.points.length', outputCapacity, 0, limits.maximumObjectCount);
  validateView(id, 'output.confidence', destinations.confidence, ['float32'], outputCapacity);
  validateView(id, 'output.instance', destinations.instance, ['uint32'], outputCapacity);
  validateRequirement(
    id,
    destinations.status !== null && typeof destinations.status === 'object',
    'output.status must supply named uint32 scalar destinations'
  );
  const outputStatus = captureWritableStatusFields(id, destinations.status, OUTPUT_STATUS_FIELDS);
  const pointOutputs: Record<string, GraphDataView> = {
    'output.points': destinations.points,
    'output.confidence': destinations.confidence,
    'output.instance': destinations.instance
  };
  if (destinations.pixelPoints !== undefined) {
    validateView(id, 'output.pixelPoints', destinations.pixelPoints, ['float32x2'], outputCapacity);
    pointOutputs['output.pixelPoints'] = destinations.pixelPoints;
  }
  const statusOutputs: Record<string, GraphDataView> = {};
  for (const name of OUTPUT_STATUS_FIELDS) {
    const path = `output.status.${name}`;
    validateView(id, path, outputStatus[name], ['uint32'], 1);
    statusOutputs[path] = outputStatus[name];
  }
  const outputs = {...pointOutputs, ...statusOutputs};
  const boundOutputs =
    capacity > 0 && outputCapacity > 0
      ? outputs
      : {
          ...statusOutputs,
          ...(outputCapacity > 0 && destinations.pixelPoints
            ? {'output.pixelPoints': destinations.pixelPoints}
            : {})
        };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateDisjointWritableViews(id, boundOutputs, {strictAlignedBindings: true});

  const boundInputs = {...inputs};
  if (capacity === 0) {
    delete boundInputs['detections.pixelBoxes'];
    if (queryPlan.kind === 'tinyclip') {
      delete boundInputs['query.text.embedding'];
      delete boundInputs['query.imageEmbeddings'];
      delete boundInputs['query.imageComplete'];
    }
    if (queryPlan.kind === 'phrase-selected') {
      delete boundInputs['query.sourceRows'];
      delete boundInputs['query.confidence'];
    }
  }
  return {
    id,
    width,
    height,
    capacity,
    outputCapacity,
    inputs,
    outputs,
    boundInputs,
    boundOutputs,
    pixelBoxes,
    detectorStatus,
    query: queryPlan,
    masks: maskPlans,
    parameters,
    output: Object.freeze({
      ...destinations,
      status: outputStatus,
      coordinateConvention: 'pixel-centre' as const
    })
  };
}

export type TextPointingPlan = ReturnType<typeof capturePlan>;

/**
 * Bounded, reference-tier pointing to detector instances in the integer-center pixel frame.
 * Uses TinyCLIP cosine or the best DINOv2 patch cosine inside each box, followed by class-agnostic
 * greedy box NMS. Finite positive SAM logits select the deepest foreground pixel with a row-major
 * tie break.
 *
 * Compile-time: image size, input and output capacities/layouts, query kind, embedding width,
 * patch shape, mask slots and optional port topology. Per-frame: contents of all bound views,
 * including thresholds, confidence calibration, detector count, embeddings and masks.
 */
export class GPUTextPointing implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUTextPointingResult;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: TextPointingPlan;

  constructor(props: GPUTextPointingProps) {
    this.plan = capturePlan(props);
    this.id = this.plan.id;
    this.output = this.plan.output;
    // Includes box NMS (at most 64), dot or patch stages, reductions and writes.
    // Each mask adds at most 64 nodes for the banded transform, argmax reductions and adapter.
    // Phrase proposals also require a sort by original source-row IDs.
    this.estimatedCommandNodeCount =
      96 + 64 * this.plan.masks.length + (this.plan.query.kind === 'phrase-selected' ? 64 : 0);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      inputs,
      outputs,
      boundInputs,
      boundOutputs,
      masks,
      width,
      height,
      capacity,
      query,
      outputCapacity
    } = this.plan;
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    validateGraphChunkBindingRanges(graph, id, {...boundInputs, ...boundOutputs});
    const scratchSizes: Record<string, number> = {
      'clipped boxes': capacity * 16,
      'NMS pair matrix': capacity * Math.ceil(capacity / 32) * 4,
      'NMS selected rows': outputCapacity * 4,
      'patch cosine scores': query.kind === 'dinov2' ? query.patchCount * 4 : 0
    };
    if (masks.length) {
      const paddedWidth = width + 2;
      const paddedHeight = height + 2;
      scratchSizes['padded mask planes'] = paddedWidth * paddedHeight * 4;
      scratchSizes['distance field column bands'] = 16 * Math.ceil(paddedHeight / 32) * paddedWidth;
      scratchSizes['distance field row bands'] = 8 * Math.ceil(paddedWidth / 32) * paddedHeight;
    }
    for (const [name, bytes] of Object.entries(scratchSizes)) {
      if (bytes > 0)
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          bytes,
          'reduce the relevant capacity'
        );
    }
    return createTextPointingNodes(graph, this.plan);
  }
}
