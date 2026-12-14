// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getRecipeDestinationKeys} from '../../../analysis-core/graph-support/recipe-builder';
import type {GPUInstanceSegmentationDetections} from '../../instance-segmentation/index';
import {MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT} from '../../instance-segmentation/instance-segmentation-parameters';
import {createTinyCLIPSelectionNodes} from './tinyclip-selection-kernels';
import {TINYCLIP_LIMITS, TINYCLIP_SELECTION_ID, validateTinyCLIPView} from './tinyclip-parameters';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;
/** @internal Fields read from the detector by the selector and recipe preflight. */
export const TINYCLIP_DETECTOR_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete',
  'invalidCount'
] as const;
const OUTPUT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;

export type GPUTinyCLIPDetections = {
  /** Compact detector boxes. Must be tile-local pixels when pixelBoxes is absent. */
  boxes: GraphDataView<'float32x4'>;
  /**
   * Tile-local [left, top, right, bottom] in original image pixels, with the same compact rows
   * as boxes. Required when boxes are world envelopes from an object detector.
   */
  pixelBoxes?: GraphDataView<'float32x4'>;
  /** Present on RF-DETR and D-FINE outputs, whose boxes carry world envelopes. */
  queryIds?: UintView;
  /** A nonzero invalidCount clears selection completeness. The available prefix can still match. */
  status?: NonNullable<GPUInstanceSegmentationDetections['status']> & {invalidCount?: UintView};
};

export type GPUTinyCLIPDetectionSelectionOutput = {
  /** Dense rounded float32 unit-vector dot products, clamped to [-1, 1]. Invalid and inactive rows are NaN. */
  scores: FloatView;
  /** Selected tile-local detector boxes, in ascending source row order. */
  boxes: GraphDataView<'float32x4'>;
  /** Selected row indices into the original detector box array. */
  objectRows: UintView;
  /** Selected caller object IDs in the same order as boxes. */
  objectIds: UintView;
  status: {
    /** Read the selected boxes, rows and IDs in [0, count). */
    count: UintView;
    /** Matches count. Capacity is reserved for every detector box. */
    requiredCount: UintView;
    /** Always zero. Inherited detector loss is reflected in complete. */
    overflow: UintView;
    /** Certifies all live rows were scored and selection accounts for supplied detector status. */
    complete: UintView;
  };
};

export type GPUTinyCLIPDetectionSelectionProps = {
  id?: string;
  embeddingWidth: number;
  /** One normalized text embedding, with its encoder certificate. */
  text: Pick<import('./gpu-tinyclip-encoder').GPUTinyCLIPEncoderOutput, 'embedding' | 'status'>;
  /** Normalized crop embeddings in [detector box capacity, embeddingWidth] order. */
  imageEmbeddings: FloatView;
  /** One encoder certificate per detector row. */
  imageComplete: UintView;
  detections: GPUTinyCLIPDetections;
  /** One caller identity per detector row. 0xffffffff marks a missing identity. */
  objectIds: UintView;
  /** Inclusive cutoff on the published scores, packed by getGPUTinyCLIPSelectionParameterValues. */
  parameters: FloatView;
  output: GPUTinyCLIPDetectionSelectionOutput;
};

export type TinyCLIPSelectionPlan = ReturnType<typeof captureTinyCLIPSelection>;

function captureTinyCLIPSelection(props: GPUTinyCLIPDetectionSelectionProps) {
  const {
    id = TINYCLIP_SELECTION_ID,
    embeddingWidth,
    text,
    imageEmbeddings,
    imageComplete,
    detections,
    objectIds,
    parameters,
    output
  } = captureConstructionFields(props, [
    'id',
    'embeddingWidth',
    'text',
    'imageEmbeddings',
    'imageComplete',
    'detections',
    'objectIds',
    'parameters',
    'output'
  ]);
  validateCapacity(id, 'embeddingWidth', embeddingWidth, 1, TINYCLIP_LIMITS.maximumEmbeddingWidth);
  validateRequirement(id, Boolean(text), 'text must supply embedding and status.complete');
  const {embedding, status: textStatus} = captureConstructionFields(text, ['embedding', 'status']);
  validateRequirement(id, Boolean(textStatus), 'text.status must supply complete');
  const {complete: textComplete} = captureConstructionFields(textStatus, ['complete']);
  validateRequirement(id, Boolean(detections), 'detections must supply boxes');
  const {
    boxes: detectorBoxes,
    pixelBoxes,
    queryIds,
    status: detectorStatus
  } = captureConstructionFields(detections, ['boxes', 'pixelBoxes', 'queryIds', 'status']);
  const capacity = detectorBoxes?.length ?? 0;
  validateCapacity(
    id,
    'detections.boxes.length',
    capacity,
    1,
    MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT
  );
  validateTinyCLIPView(id, 'detections.boxes', detectorBoxes, 'float32x4', capacity);
  validateRequirement(
    id,
    queryIds === undefined || pixelBoxes !== undefined,
    'detections.pixelBoxes must supply original tile pixels when detections has queryIds'
  );
  if (pixelBoxes !== undefined) {
    validateTinyCLIPView(id, 'detections.pixelBoxes', pixelBoxes, 'float32x4', capacity);
  }
  const boxes = pixelBoxes ?? detectorBoxes;
  validateRequirement(
    id,
    detectorStatus === undefined || Boolean(detectorStatus && typeof detectorStatus === 'object'),
    'detections.status must supply named scalar views'
  );
  const status =
    detectorStatus && captureConstructionFields(detectorStatus, TINYCLIP_DETECTOR_STATUS_FIELDS);
  const inputs: Record<string, GraphDataView> = {
    'text.embedding': embedding,
    'text.status.complete': textComplete,
    'detections.boxes': detectorBoxes,
    imageEmbeddings,
    imageComplete,
    objectIds,
    parameters
  };
  if (pixelBoxes !== undefined) inputs['detections.pixelBoxes'] = pixelBoxes;
  if (detectorStatus && status) {
    for (const name of getRecipeDestinationKeys(detectorStatus)) {
      validateRequirement(
        id,
        TINYCLIP_DETECTOR_STATUS_FIELDS.some(field => field === name) ||
          (detectorStatus as Record<string, unknown>)[name] === undefined,
        `detections.status.${name} is unsupported. Accepted fields are ${TINYCLIP_DETECTOR_STATUS_FIELDS.join(', ')}`
      );
    }
    for (const name of TINYCLIP_DETECTOR_STATUS_FIELDS) {
      const view = status[name];
      if (view === undefined) continue;
      const path = `detections.status.${name}`;
      validateTinyCLIPView(id, path, view, 'uint32', 1);
      inputs[path] = view;
    }
  }
  validateTinyCLIPView(id, 'text.embedding', embedding, 'float32', embeddingWidth);
  validateTinyCLIPView(id, 'text.status.complete', textComplete, 'uint32', 1);
  validateTinyCLIPView(
    id,
    'imageEmbeddings',
    imageEmbeddings,
    'float32',
    embeddingWidth * capacity
  );
  validateTinyCLIPView(id, 'imageComplete', imageComplete, 'uint32', capacity);
  validateTinyCLIPView(id, 'objectIds', objectIds, 'uint32', capacity);
  validateTinyCLIPView(id, 'parameters', parameters, 'float32', 1);
  validateRequirement(
    id,
    Boolean(output),
    'output must supply scores, boxes, objectRows, objectIds and status'
  );
  const destinations = captureConstructionFields(output, [
    'scores',
    'boxes',
    'objectRows',
    'objectIds',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(destinations.status && typeof destinations.status === 'object'),
    'output.status must supply count, requiredCount, overflow and complete scalar views'
  );
  const outputStatus = captureWritableStatusFields(id, destinations.status, OUTPUT_STATUS_FIELDS);
  validateTinyCLIPView(id, 'output.scores', destinations.scores, 'float32', capacity);
  validateTinyCLIPView(id, 'output.boxes', destinations.boxes, 'float32x4', capacity);
  validateTinyCLIPView(id, 'output.objectRows', destinations.objectRows, 'uint32', capacity);
  validateTinyCLIPView(id, 'output.objectIds', destinations.objectIds, 'uint32', capacity);
  for (const name of OUTPUT_STATUS_FIELDS) {
    validateTinyCLIPView(id, `output.status.${name}`, outputStatus[name], 'uint32', 1);
  }
  const outputs: Record<string, GraphDataView> = {
    'output.scores': destinations.scores,
    'output.boxes': destinations.boxes,
    'output.objectRows': destinations.objectRows,
    'output.objectIds': destinations.objectIds,
    'output.status.count': outputStatus.count,
    'output.status.requiredCount': outputStatus.requiredCount,
    'output.status.overflow': outputStatus.overflow,
    'output.status.complete': outputStatus.complete
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const earlierOutputs: Record<string, GraphDataView> = {};
  for (const [path, view] of Object.entries(outputs)) {
    validateGraphOutputsDisjointFromInputs(id, {[path]: view}, earlierOutputs);
    earlierOutputs[path] = view;
  }
  return {
    id,
    capacity,
    embeddingWidth,
    embedding,
    textComplete,
    imageEmbeddings,
    imageComplete,
    boxes,
    objectIds,
    parameters,
    detectorStatus: status,
    output: Object.freeze({...destinations, status: outputStatus}),
    inputs,
    outputs
  };
}

/**
 * Scores detector rows against a text embedding and publishes a stable compact box prefix.
 * Compile-time: embedding width, detector capacity, view layouts and optional status fields.
 * Per-frame: all embeddings, certificates, detector boxes and IDs, and similarity cutoff.
 */
export class GPUTinyCLIPDetectionSelection implements GPUCommandNodeProducer {
  static readonly maximumObjectCount = MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT;
  readonly id: string;
  // This capacity fits one published scan block. Allow for compaction's scan, scatter
  // and count publication, plus the two packed gathers and the cosine stage.
  readonly estimatedCommandNodeCount = 16;
  readonly output: GPUTinyCLIPDetectionSelectionOutput;
  private readonly plan: TinyCLIPSelectionPlan;

  constructor(props: GPUTinyCLIPDetectionSelectionProps) {
    this.plan = captureTinyCLIPSelection(props);
    this.id = this.plan.id;
    this.output = this.plan.output;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, capacity, inputs, outputs} = this.plan;
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...outputs});
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'selection scratch',
      capacity * Uint32Array.BYTES_PER_ELEMENT,
      'reduce detector box capacity'
    );
    return createTinyCLIPSelectionNodes(graph, this.plan);
  }
}
