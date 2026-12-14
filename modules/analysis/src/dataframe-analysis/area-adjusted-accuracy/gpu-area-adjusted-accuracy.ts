// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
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
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT,
  type GPUClassificationAgreement,
  type GPUClassificationAgreementStatus
} from '../classification-agreement/index';
import {createAreaAdjustedAccuracyNodes} from './area-adjusted-accuracy-kernels';
import {
  AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT,
  AREA_ACCURACY_FIXED_NODE_COUNT,
  AREA_ACCURACY_MAXIMUM_KERNEL_BINDING_COUNT,
  AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT,
  AREA_ACCURACY_SURVEY_STATE_COMPONENT_COUNT,
  AREA_ACCURACY_WORKGROUP_SIZE,
  GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT
} from './area-adjusted-accuracy-parameters';

const COUNT_FORMATS = ['float32', 'uint32'] as const;
const MINIMUM_CLASS_LABEL = -0x80000000;
const MAXIMUM_CLASS_LABEL = 0xfffffffe;
const STRATUM_FIELDS = ['classOrder', 'confusionMatrix', 'status'] as const;
const INPUT_STATUS_FIELDS = ['complete', 'invalidCount', 'validCount'] as const;
const STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete', 'approximation'] as const;
const OUTPUT_FIELDS = [
  'areaProportions',
  'classProportions',
  'classAreas',
  'overallAccuracy',
  'validity',
  'status'
] as const;

export type GPUAreaAdjustedAccuracyStratum = Pick<GPUClassificationAgreement, 'classOrder'> & {
  /** Unweighted counts, reference rows × mapped columns in classOrder. */
  confusionMatrix: GraphDataView<'float32' | 'uint32'>;
  /** Agreement evidence. When supplied, validCount must equal the sum of the cells. */
  status?: Partial<Pick<GPUClassificationAgreementStatus, (typeof INPUT_STATUS_FIELDS)[number]>>;
};

export type GPUAreaAdjustedAccuracyStatus = Required<
  GPUCompletenessStatusPort & GPUInvalidStatusPort & GPUApproximationStatusPort
> & {
  /** One if any supplied complete word differs from 1 or any supplied invalidCount is nonzero. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUAreaAdjustedAccuracyOutput = {
  /** Joint area proportions, reference rows × mapped columns in classOrder. */
  areaProportions: GraphDataView<'float32'>;
  /** Per reference class: estimate, standard error, 95% lower bound, 95% upper bound. */
  classProportions: GraphDataView<'float32x4'>;
  /** Same layout as classProportions, in mapped-area units. */
  classAreas: GraphDataView<'float32x4'>;
  /** One vector with estimate, standard error, 95% lower bound, 95% upper bound. */
  overallAccuracy: GraphDataView<'float32x4'>;
  /** One word, with the bits from GPU_AREA_ADJUSTED_ACCURACY_VALIDITY. */
  validity: GPUStatusScalar;
  /**
   * complete certifies point estimates and uncertainty. invalidCount counts unusable strata
   * once each. approximation identifies the available normal-approximation intervals.
   */
  status: GPUAreaAdjustedAccuracyStatus;
};

export type GPUAreaAdjustedAccuracyProps = {
  id?: string;
  /** Independent strata, all with the same ordered class dictionary. */
  strata: readonly GPUAreaAdjustedAccuracyStratum[];
  /** One externally measured area per stratum, in a common unit. Their sum is the study area. */
  mappedAreas: GraphDataView<'float32'>;
  output: GPUAreaAdjustedAccuracyOutput;
};

/**
 * Estimates area and overall agreement under stratified simple random sampling of equal-area
 * units, independent across strata, with negligible sampling fractions. See Olofsson et al.
 * (2014), https://doi.org/10.1016/j.rse.2014.02.015, Eqs. 4–5 and 9–11.
 *
 * Compile-time: stratum count, class order, view formats, shapes and presence of input evidence.
 * Per-frame: counts, mapped areas and agreement status words. The caller owns every output.
 * A zero-area stratum must have zero counts. A positive-area stratum needs one count for
 * point estimates and two for uncertainty. Invalid data withholds the entire result. Undefined
 * components are NaN. Normal-approximation intervals are unclipped.
 */
export class GPUAreaAdjustedAccuracy implements GPUCommandNodeProducer {
  readonly id: string;
  readonly classOrder: readonly number[];
  readonly output: Readonly<GPUAreaAdjustedAccuracyOutput>;
  readonly estimatedCommandNodeCount: number;
  private readonly strata: readonly GPUAreaAdjustedAccuracyStratum[];
  private readonly mappedAreas: GraphDataView<'float32'>;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUAreaAdjustedAccuracyProps) {
    const props = captureConstructionFields(inputProps, ['id', 'strata', 'mappedAreas', 'output']);
    const id = props.id ?? 'area-adjusted-accuracy';
    this.id = id;

    validateRequirement(id, Array.isArray(props.strata), 'strata must be an array');
    const stratumCount = props.strata.length;
    validateCapacity(
      id,
      'strata.length',
      stratumCount,
      1,
      GPU_AREA_ADJUSTED_ACCURACY_MAXIMUM_STRATUM_COUNT
    );
    const inputViews: Record<string, GraphDataView | undefined> = {mappedAreas: props.mappedAreas};
    const strata = Array.from({length: stratumCount}, (_, stratumIndex) => {
      const path = `strata[${stratumIndex}]`;
      const source: GPUAreaAdjustedAccuracyStratum = props.strata[stratumIndex];
      validateRequirement(
        id,
        source !== null && typeof source === 'object',
        `${path} must supply one stratum object`
      );
      const {classOrder, confusionMatrix, status} = captureConstructionFields(
        source,
        STRATUM_FIELDS
      );
      validateRequirement(id, Array.isArray(classOrder), `${path}.classOrder must be an array`);
      const classCount = classOrder.length;
      validateCapacity(
        id,
        `${path}.classOrder.length`,
        classCount,
        1,
        GPU_CLASSIFICATION_AGREEMENT_MAXIMUM_CLASS_COUNT
      );
      const labels = Array.from({length: classCount}, (_, classIndex) => {
        const label = classOrder[classIndex];
        return label === 0 ? 0 : label;
      });
      validateSinglePackedView(confusionMatrix, COUNT_FORMATS, `${id} ${path}.confusionMatrix`, id);
      validateViewLength(id, `${path}.confusionMatrix`, confusionMatrix, classCount ** 2);
      inputViews[`${path}.confusionMatrix`] = confusionMatrix;
      validateRequirement(
        id,
        status === undefined || (status !== null && typeof status === 'object'),
        `${path}.status must be an object of agreement evidence views`
      );
      const evidence =
        status === undefined ? undefined : captureConstructionFields(status, INPUT_STATUS_FIELDS);
      for (const name of INPUT_STATUS_FIELDS) {
        const view = evidence?.[name];
        if (view !== undefined) {
          validatePackedRows(id, `${path}.status.${name}`, view, 'uint32', 1);
          inputViews[`${path}.status.${name}`] = view;
        }
      }
      return {classOrder: labels, confusionMatrix, status: evidence};
    });

    const classOrder = strata[0].classOrder;
    const seenLabels = new Set<number>();
    for (const [classIndex, label] of classOrder.entries()) {
      const path = `strata[0].classOrder[${classIndex}]`;
      validateCapacity(id, path, label, MINIMUM_CLASS_LABEL, MAXIMUM_CLASS_LABEL);
      validateRequirement(id, !seenLabels.has(label), `${path} must be a unique class label`);
      seenLabels.add(label);
    }
    for (let stratumIndex = 1; stratumIndex < strata.length; stratumIndex++) {
      const labels = strata[stratumIndex].classOrder;
      validateRequirement(
        id,
        labels.length === classOrder.length &&
          labels.every((label, index) => label === classOrder[index]),
        `strata[${stratumIndex}].classOrder must match strata[0].classOrder exactly`
      );
    }
    validatePackedRows(id, 'mappedAreas', props.mappedAreas, 'float32', stratumCount);
    this.classOrder = Object.freeze(classOrder);
    this.strata = strata;
    this.mappedAreas = props.mappedAreas;
    this.inputViews = inputViews;

    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must supply the caller-owned result views as an object'
    );
    const {status, ...output} = captureConstructionFields(props.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      'output.status must supply the caller-owned status views as an object'
    );
    const capturedStatus = captureWritableStatusFields(id, status, STATUS_FIELDS);
    const outputViews: Record<string, GraphDataView> = {};
    const classCount = classOrder.length;
    for (const [name, format, length] of [
      ['areaProportions', 'float32', classCount ** 2],
      ['classProportions', 'float32x4', classCount],
      ['classAreas', 'float32x4', classCount],
      ['overallAccuracy', 'float32x4', 1],
      ['validity', 'uint32', 1]
    ] as const) {
      const path = `output.${name}`;
      validatePackedRows(id, path, output[name], format, length);
      outputViews[path] = output[name];
    }
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validatePackedRows(id, path, capturedStatus[name], 'uint32', 1);
      outputViews[path] = capturedStatus[name];
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.classProportions': output.classProportions,
        'output.classAreas': output.classAreas,
        'output.overallAccuracy': output.overallAccuracy
      },
      {strictAlignedBindings: true}
    );
    validateDisjointWritableViews(
      id,
      {
        'output.validity': output.validity,
        'output.status.complete': capturedStatus.complete,
        'output.status.invalidCount': capturedStatus.invalidCount,
        'output.status.inputIncomplete': capturedStatus.inputIncomplete,
        'output.status.approximation': capturedStatus.approximation
      },
      {strictAlignedBindings: true}
    );
    this.output = Object.freeze({...output, status: capturedStatus});
    this.outputViews = outputViews;

    this.estimatedCommandNodeCount = stratumCount + AREA_ACCURACY_FIXED_NODE_COUNT;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, classOrder, strata, mappedAreas, output} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.inputViews));
    validateGraphChunkBindingRanges(graph, id, {...this.inputViews, ...this.outputViews});
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'kernel storage bindings',
      AREA_ACCURACY_MAXIMUM_KERNEL_BINDING_COUNT,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      AREA_ACCURACY_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupSizeX,
      'maxComputeWorkgroupSizeX'
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      AREA_ACCURACY_WORKGROUP_SIZE,
      limits.maxComputeInvocationsPerWorkgroup,
      'maxComputeInvocationsPerWorkgroup'
    );
    for (const [name, elementCount] of [
      ['stratumCells', strata.length * classOrder.length ** 2],
      ['rowTotals', strata.length * (classOrder.length + 1)],
      ['inputEvidence', strata.length * AREA_ACCURACY_EVIDENCE_COMPONENT_COUNT],
      ['stratumState', strata.length * AREA_ACCURACY_STRATUM_STATE_COMPONENT_COUNT],
      ['surveyState', AREA_ACCURACY_SURVEY_STATE_COMPONENT_COUNT]
    ] as const) {
      const byteLength = elementCount * 4;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce strata.length or classOrder.length'
      );
      validateMaximumCount(
        id,
        `${name} byteLength`,
        byteLength,
        limits.maxBufferSize,
        'maxBufferSize'
      );
    }
    return createAreaAdjustedAccuracyNodes(
      graph,
      id,
      classOrder.length,
      strata,
      mappedAreas,
      output
    );
  }
}

function validatePackedRows(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'float32x4' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}
