// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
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
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  type GPUPointCloudPlaneSegmentationOutput
} from '../plane-segmentation/index';
import {createRuleClassificationNodes} from './rule-classification-kernels';
import {
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH,
  RULE_CLASSIFICATION_ID,
  RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT
} from './rule-classification-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete'] as const;
// A packed uint32 GPUReduction level reduces 256 values per workgroup.
const REDUCTION_WORKGROUP_SIZE = 256;
const REDUCTION_WORKGROUP_BYTES = 3 * REDUCTION_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
// At most three reduction levels and one reduction publication, plus six classifier passes.
const COMMAND_NODE_BUDGET = 10;

type PointCloudRows<Format extends 'float32' | 'float32x3' | 'uint32'> =
  | GraphDataView<Format>
  | GraphVectorView<Format>;

const classificationViews = new WeakMap<
  GPUPointCloudRuleClassification,
  {
    inputViews: Readonly<Record<string, GraphDataView | undefined>>;
    outputViews: Readonly<Record<string, GraphDataView>>;
  }
>();

/** Borrow the corresponding ground filter's source-aligned result views. Packed views only. */
export type GPUPointCloudRuleClassificationGround =
  | {
      /** GPUPointCloudGround or GPUPointCloudSMRF. Only clean status (zero) is admitted. */
      kind: 'ground' | 'smrf';
      groundMask: PointCloudRows<'uint32'>;
      status: PointCloudRows<'uint32'>;
    }
  | {
      /** GPUPointCloudClothGround, including its whole-cloud certificate. */
      kind: 'cloth';
      groundMask: GraphDataView<'uint32'>;
      validity: GraphDataView<'uint32'>;
      status: Required<GPUCompletenessStatusPort>;
    };

/** The winning plane's first source rows in ascending order from GPUPointCloudPlaneSegmentation. */
export type GPUPointCloudRuleClassificationPlane = Pick<
  GPUPointCloudPlaneSegmentationOutput,
  'sourceRows' | 'validity' | 'status'
>;

export type GPUPointCloudRuleClassificationStatus = Required<
  GPUCompletenessStatusPort & GPUInvalidStatusPort
> & {
  /** One when the plane payload is incomplete or malformed, or the cloth lacks its certificate. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUPointCloudRuleClassificationOutput = {
  /** Predictions in source order, using 5 for all vegetation. Missing rows are 0xffffffff. */
  classifications: GraphDataView<'uint32'>;
  /** One for labeled or rule-unknown rows, zero for missing and excluded rows. */
  validity: GraphDataView<'uint32'>;
  /**
   * invalidCount counts selected rows with no usable prediction. complete certifies all selected
   * rows evaluated with usable supplied evidence and parameters, including rule-unknown rows.
   * This certificate is scoped to the supplied plane search result.
   */
  status: GPUPointCloudRuleClassificationStatus;
};

export type GPUPointCloudRuleClassificationProps = {
  id?: string;
  /** One unsigned LAS Return Number in source order. Non-ground rows require values in [1, 15]. */
  returnNumber: GraphDataView<'uint32'>;
  /** Nonzero admits the source row. */
  mask?: GraphDataView<'uint32'>;
  /** Source-aligned GPUPointCloudFeatures output. The middle shapes component is planarity. */
  features: {shapes: PointCloudRows<'float32x3'>; status: PointCloudRows<'uint32'>};
  /** Source-aligned GPUPointCloudHeight output. */
  height: {heights: PointCloudRows<'float32'>; status: PointCloudRows<'uint32'>};
  ground: GPUPointCloudRuleClassificationGround;
  plane: GPUPointCloudRuleClassificationPlane;
  /** Seven packed float32 words from getGPUPointCloudRuleClassificationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUPointCloudRuleClassificationOutput;
};

type PackedRuleClassificationGround = {
  kind: 'ground' | 'smrf' | 'cloth';
  groundMask: GraphDataView<'uint32'>;
  evidence: GraphDataView<'uint32'>;
  complete?: GPUStatusScalar;
};

export type RuleClassificationBindings = {
  returnNumber: GraphDataView<'uint32'>;
  mask?: GraphDataView<'uint32'>;
  features: {shapes: GraphDataView<'float32x3'>; status: GraphDataView<'uint32'>};
  height: {heights: GraphDataView<'float32'>; status: GraphDataView<'uint32'>};
  ground: PackedRuleClassificationGround;
  plane: GPUPointCloudRuleClassificationPlane;
  parameters: GraphDataView<'float32'>;
  output: GPUPointCloudRuleClassificationOutput;
};

/**
 * Applies inclusive rules to source-aligned evidence. Certified ground takes priority. A building
 * needs a qualifying plane membership, sufficient planarity and height, and an early enough
 * return. Vegetation needs low enough planarity, sufficient height and a late enough return.
 * Building wins overlaps. Unmatched rows with usable evidence receive LAS class 1 (unknown).
 *
 * Per-frame: all view contents, including thresholds, evidence and live plane counts.
 * Compile-time: view layouts and lengths, presence of mask, ground kind and graph ID.
 * Height thresholds use the units of the supplied relative heights. No coordinates are read.
 */
export class GPUPointCloudRuleClassification implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: Readonly<GPUPointCloudRuleClassificationOutput>;
  /** Borrowed diagnostics for the upstream plane search, independent of classification completeness. */
  readonly planeStatus: Readonly<GPUPointCloudRuleClassificationPlane['status']>;
  readonly estimatedCommandNodeCount = COMMAND_NODE_BUDGET;
  private readonly bindings: RuleClassificationBindings;
  private readonly frameViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly rowViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPUPointCloudRuleClassificationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'returnNumber',
      'mask',
      'features',
      'height',
      'ground',
      'plane',
      'parameters',
      'output'
    ]);
    const identifier = captured.id ?? RULE_CLASSIFICATION_ID;
    const identity = {id: identifier, contributor: RULE_CLASSIFICATION_ID};
    this.id = identifier;
    const {returnNumber, mask, parameters} = captured;
    validateSinglePackedView(returnNumber, ['uint32'], identity, 'returnNumber');
    const pointCount = returnNumber.length;
    validateCapacity(
      identifier,
      'returnNumber.length',
      pointCount,
      0,
      GPU_POINT_CLOUD_RULE_CLASSIFICATION_MAXIMUM_POINT_COUNT
    );
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(
      identifier,
      'parameters',
      parameters,
      GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH
    );
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(identifier, 'mask', mask, pointCount);
    }

    validateRequirement(
      identifier,
      captured.features != null && typeof captured.features === 'object',
      'features must supply shapes and status'
    );
    const {shapes, status: featureStatus} = captureConstructionFields(captured.features, [
      'shapes',
      'status'
    ]);
    validateSinglePackedView(shapes, ['float32x3'], identity, 'features.shapes');
    validateViewLength(identifier, 'features.shapes', shapes, pointCount);
    validateRequirement(
      identifier,
      captured.height != null && typeof captured.height === 'object',
      'height must supply heights and status'
    );
    const {heights, status: heightStatus} = captureConstructionFields(captured.height, [
      'heights',
      'status'
    ]);
    validateSinglePackedView(heights, ['float32'], identity, 'height.heights');
    validateViewLength(identifier, 'height.heights', heights, pointCount);

    validateRequirement(
      identifier,
      captured.ground != null && typeof captured.ground === 'object',
      'ground must supply groundMask and evidence'
    );
    const {
      kind,
      groundMask,
      status: groundStatus
    } = captureConstructionFields(captured.ground, ['kind', 'groundMask', 'status']);
    validateRequirement(
      identifier,
      kind === 'ground' || kind === 'smrf' || kind === 'cloth',
      'ground.kind must be ground, smrf or cloth'
    );
    validateSinglePackedView(groundMask, ['uint32'], identity, 'ground.groundMask');
    validateViewLength(identifier, 'ground.groundMask', groundMask, pointCount);
    let groundEvidence: PointCloudRows<'uint32'>;
    let groundComplete: GPUStatusScalar | undefined;
    if (kind === 'cloth') {
      // kind above is captured once, including when it is supplied by a getter.
      const cloth = captured.ground as Extract<
        GPUPointCloudRuleClassificationGround,
        {kind: 'cloth'}
      >;
      ({validity: groundEvidence} = captureConstructionFields(cloth, ['validity']));
      const status = groundStatus as Required<GPUCompletenessStatusPort>;
      validateRequirement(
        identifier,
        status != null && typeof status === 'object',
        'ground.status must supply complete'
      );
      ({complete: groundComplete} = captureConstructionFields(status, ['complete']));
      validateSinglePackedView(groundComplete, ['uint32'], identity, 'ground.status.complete');
      validateViewLength(identifier, 'ground.status.complete', groundComplete, 1);
    } else {
      groundEvidence = groundStatus as PointCloudRows<'uint32'>;
    }
    const groundEvidencePath = kind === 'cloth' ? 'ground.validity' : 'ground.status';

    validateRequirement(
      identifier,
      captured.plane != null && typeof captured.plane === 'object',
      'plane must supply compact source rows and status'
    );
    const {
      sourceRows,
      validity: planeValidity,
      status: suppliedPlaneStatus
    } = captureConstructionFields(captured.plane, ['sourceRows', 'validity', 'status']);
    validateRequirement(
      identifier,
      suppliedPlaneStatus != null && typeof suppliedPlaneStatus === 'object',
      'plane.status must supply count, requiredCount, overflow, code and iteration diagnostics'
    );
    const planeStatus = captureConstructionFields(suppliedPlaneStatus, [
      'count',
      'requiredCount',
      'overflow',
      'code',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'approximation'
    ]);
    this.planeStatus = planeStatus;
    validateSinglePackedView(sourceRows, ['uint32'], identity, 'plane.sourceRows');
    validateCapacity(
      identifier,
      'plane.sourceRows.length',
      sourceRows.length,
      0,
      GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS
    );

    validateRequirement(
      identifier,
      captured.output != null && typeof captured.output === 'object',
      'output must supply caller-owned views'
    );
    const {
      classifications,
      validity,
      status: suppliedStatus
    } = captureConstructionFields(captured.output, ['classifications', 'validity', 'status']);
    validateRequirement(
      identifier,
      suppliedStatus != null && typeof suppliedStatus === 'object',
      'output.status must supply scalar views'
    );
    const status = captureWritableStatusFields(identifier, suppliedStatus, STATUS_FIELDS);
    const output = Object.freeze({classifications, validity, status});
    validateSinglePackedView(featureStatus, ['uint32'], identity, 'features.status');
    validateSinglePackedView(heightStatus, ['uint32'], identity, 'height.status');
    validateSinglePackedView(groundEvidence, ['uint32'], identity, groundEvidencePath);
    validateSinglePackedView(classifications, ['uint32'], identity, 'output.classifications');
    validateSinglePackedView(validity, ['uint32'], identity, 'output.validity');
    const rowWords = {
      'features.status': featureStatus,
      'height.status': heightStatus,
      [groundEvidencePath]: groundEvidence,
      'output.classifications': classifications,
      'output.validity': validity
    };
    for (const [path, view] of Object.entries(rowWords)) {
      validateViewLength(identifier, path, view, pointCount);
    }
    const scalarWords = {
      'plane.validity': planeValidity,
      'plane.status.count': planeStatus.count,
      'plane.status.requiredCount': planeStatus.requiredCount,
      'plane.status.overflow': planeStatus.overflow,
      'plane.status.code': planeStatus.code
    };
    const statusViews = {
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    const planeDiagnosticViews = {
      'plane.status.iterationCount': planeStatus.iterationCount,
      'plane.status.converged': planeStatus.converged,
      'plane.status.iterationLimitReached': planeStatus.iterationLimitReached,
      'plane.status.approximation': planeStatus.approximation
    };
    for (const [path, view] of Object.entries({
      ...scalarWords,
      ...planeDiagnosticViews,
      ...statusViews
    })) {
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(identifier, path, view, 1);
    }
    const rowInputs = {
      returnNumber,
      mask,
      'features.shapes': shapes,
      'features.status': featureStatus,
      'height.heights': heights,
      'height.status': heightStatus,
      'ground.groundMask': groundMask,
      [groundEvidencePath]: groundEvidence
    };
    const frameInputs = {parameters, 'ground.status.complete': groundComplete, ...scalarWords};
    const inputViews = {
      ...rowInputs,
      ...frameInputs,
      ...planeDiagnosticViews,
      'plane.sourceRows': sourceRows
    };
    const rowOutputs = {'output.classifications': classifications, 'output.validity': validity};
    const completionOutputs = {
      'output.status.complete': status.complete,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    const outputViews = {...rowOutputs, ...statusViews};
    this.frameViews = {...frameInputs, ...statusViews};
    this.rowViews = {...rowInputs, ...rowOutputs};
    validateGraphOutputsDisjointFromInputs(identifier, outputViews, inputViews);
    validateDisjointWritableViews(identifier, outputViews, {separateDispatches: true});
    if (pointCount > 0) validateDisjointWritableViews(identifier, rowOutputs);
    validateDisjointWritableViews(identifier, completionOutputs);
    validateWritableBuffersDisjointFromReadOnly(identifier, completionOutputs, {
      'output.status.invalidCount': status.invalidCount
    });
    this.output = output;
    this.bindings = {
      returnNumber,
      mask,
      parameters,
      output,
      features: {shapes, status: featureStatus},
      height: {heights, status: heightStatus},
      ground: {kind, groundMask, evidence: groundEvidence, complete: groundComplete},
      plane: {sourceRows, validity: planeValidity, status: planeStatus}
    };
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
    classificationViews.set(this, {inputViews, outputViews});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, bindings} = this;
    const {limits} = graph.device;
    const pointCount = bindings.returnNumber.length;
    const {inputViews, outputViews} = classificationViews.get(this)!;
    const views = {...inputViews, ...outputViews};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(
      graph,
      id,
      pointCount > 0
        ? {
            ...this.frameViews,
            ...this.rowViews,
            'plane.sourceRows':
              bindings.plane.sourceRows.length > 0 ? bindings.plane.sourceRows : undefined
          }
        : this.frameViews
    );
    // The certificate check and rule pass each bind seven views plus an optional input.
    const bindingCount = bindings.ground.complete || (pointCount > 0 && bindings.mask) ? 8 : 7;
    validateMaximumCount(
      id,
      'kernel storage bindings',
      bindingCount,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const stateBytes =
      (pointCount + RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT) * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'plane membership scratch',
      stateBytes,
      'reduce the point count'
    );
    validateMaximumCount(
      id,
      'plane membership scratch byteLength',
      stateBytes,
      limits.maxBufferSize,
      'maxBufferSize'
    );
    if (pointCount > 0) {
      validateMaximumCount(
        id,
        'reduction workgroup size',
        REDUCTION_WORKGROUP_SIZE,
        limits.maxComputeWorkgroupSizeX,
        'maxComputeWorkgroupSizeX'
      );
      validateMaximumCount(
        id,
        'reduction workgroup size',
        REDUCTION_WORKGROUP_SIZE,
        limits.maxComputeInvocationsPerWorkgroup,
        'maxComputeInvocationsPerWorkgroup'
      );
      validateMaximumCount(
        id,
        'reduction workgroup storage bytes',
        REDUCTION_WORKGROUP_BYTES,
        limits.maxComputeWorkgroupStorageSize,
        'maxComputeWorkgroupStorageSize'
      );
    }
    return createRuleClassificationNodes(graph, id, bindings);
  }
}

/** @internal Preflights the agreement stage against the classifier's validated views. */
export function validateRuleClassificationAgreementAliases(
  classifier: GPUPointCloudRuleClassification,
  referenceViews: Readonly<Record<string, GraphDataView | undefined>>,
  agreementViews: Readonly<Record<string, GraphDataView>>
): void {
  const {inputViews, outputViews} = classificationViews.get(classifier)!;
  validateGraphOutputsDisjointFromInputs(classifier.id, outputViews, referenceViews);
  validateGraphOutputsDisjointFromInputs(classifier.id, agreementViews, {
    ...inputViews,
    ...outputViews,
    ...referenceViews
  });
}
