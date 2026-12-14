// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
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
  validateMaximumCount,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSensitivityReductionLevels,
  GPU_SENSITIVITY_MAXIMUM_CONTRIBUTION_COUNT,
  GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT,
  GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT,
  GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT,
  GPU_SENSITIVITY_MAXIMUM_RESAMPLE_COUNT,
  GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT,
  SENSITIVITY_INDICES_ID,
  SENSITIVITY_SUMMARY_WORD_COUNT,
  SENSITIVITY_WORKGROUP_SIZE,
  validateSensitivityView
} from './sensitivity-indices-parameters';
import {getSensitivityIndicesNodes} from './sensitivity-indices-nodes';

type SensitivityOutput = {
  /** One flag per parameter and column. Zero indicates unusable point estimates (NaN). */
  validity: GraphDataView<'uint32'>;
  status: {
    /** One when every requested statistic, including enabled intervals, is usable. */
    complete: GPUStatusScalar;
  };
};

export type GPUSensitivitySobolOutput = SensitivityOutput & {
  firstOrder: GraphDataView<'float32'>;
  totalOrder: GraphDataView<'float32'>;
  /** Half-width of the normal 95% confidence interval around firstOrder. */
  firstOrderConfidence: GraphDataView<'float32'>;
  /** Half-width of the normal 95% confidence interval around totalOrder. */
  totalOrderConfidence: GraphDataView<'float32'>;
  /** One for usable intervals, zero when disabled or undefined (both half-widths are NaN). */
  confidenceValidity: GraphDataView<'uint32'>;
};

export type GPUSensitivityMorrisOutput = SensitivityOutput & {
  /** Mean of signed elementary effects. */
  mu: GraphDataView<'float32'>;
  /** Mean of absolute elementary effects. */
  muStar: GraphDataView<'float32'>;
  /** Sample standard deviation of elementary effects, divisor trajectoryCount - 1. */
  sigma: GraphDataView<'float32'>;
};

export type GPUSensitivityIndicesOutput = GPUSensitivitySobolOutput | GPUSensitivityMorrisOutput;

type SensitivityInputs = {
  id?: string;
  parameterCount: number;
  columnCount: number;
  /** Packed sample-major scalar outputs: sampleIndex * columnCount + columnIndex. */
  modelOutputs: GraphDataView<'float32'>;
};

export type GPUSensitivitySobolProps = SensitivityInputs & {
  method: 'sobol';
  baseSampleCount: number;
  /** Zero disables intervals, otherwise draw this many bootstrap replicates. */
  resampleCount: number;
  /** Two uint32 seed words from getGPUSensitivitySobolParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPUSensitivitySobolOutput;
};

export type GPUSensitivityMorrisProps = SensitivityInputs & {
  method: 'morris';
  trajectoryCount: number;
  /** Packed signed trajectory steps from createGPUSensitivityMorrisDesign. */
  steps: GraphDataView<'sint32'>;
  /** One float32 normalized lattice step delta from getGPUSensitivityMorrisParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUSensitivityMorrisOutput;
};

export type GPUSensitivityIndicesProps = GPUSensitivitySobolProps | GPUSensitivityMorrisProps;

const INPUT_FIELDS = ['id', 'parameterCount', 'columnCount', 'modelOutputs'] as const;
const SOBOL_OUTPUT_FIELDS = [
  'firstOrder',
  'totalOrder',
  'firstOrderConfidence',
  'totalOrderConfidence',
  'confidenceValidity',
  'validity',
  'status'
] as const;
const MORRIS_OUTPUT_FIELDS = ['mu', 'muStar', 'sigma', 'validity', 'status'] as const;
// GPUReduction reduces 256 uint32 rows per level. At the result cap it needs at most three levels plus publication.
const STATUS_NODE_ALLOWANCE = 4;
const STATUS_REDUCTION_WORKGROUP_SIZE = 256;

type ReductionShape = readonly [rowCount: number, seriesCount: number];

function getReductionShapes(props: GPUSensitivityIndicesProps): ReductionShape[] {
  const {parameterCount, columnCount} = props;
  const resultCount = parameterCount * columnCount;
  if (props.method === 'morris') return [[props.trajectoryCount, resultCount]];
  const {baseSampleCount, resampleCount} = props;
  const shapes: ReductionShape[] = [
    [baseSampleCount * (parameterCount + 2), columnCount],
    [baseSampleCount, resultCount * (resampleCount + 1)]
  ];
  if (resampleCount) shapes.push([resampleCount, resultCount]);
  return shapes;
}

/**
 * Estimates Sobol or Morris indices from model outputs in the order emitted by the matching
 * sensitivity design. Each result view is parameter-major, at parameterIndex * columnCount +
 * columnIndex. Each column can be a model response or a cell of a fixed model grid.
 *
 * Compile-time: method, counts, and view identities. Per-frame: modelOutputs, Sobol seed, or
 * Morris steps and delta. Nonfinite input invalidates a Sobol column or the Morris effects that
 * reference it. An invalid permutation of Morris step positions invalidates all results.
 * Bootstrap draws preserve A/B/AB alignment and are shared across parameters and columns.
 * Following SALib, each estimate is zero when its pooled A/B variance after full-column
 * normalization is at most 2^-52. This includes constant A/B bootstrap draws. Finite estimates
 * can fall outside [0, 1].
 *
 * Sobol publishes NaNs and clears validity if the full-column population variance is zero,
 * subnormal or nonfinite in float32, or if a varying A/B pool has zero, subnormal or nonfinite
 * variance in float32. Rescale extreme responses before upload to keep moments representable.
 */
export class GPUSensitivityIndices implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUSensitivityIndicesProps;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(input: GPUSensitivityIndicesProps) {
    const fields = captureConstructionFields(input, INPUT_FIELDS);
    const id = fields.id ?? SENSITIVITY_INDICES_ID;
    this.id = id;
    const method = input.method;
    const {parameterCount, columnCount, modelOutputs} = fields;
    validateRequirement(
      id,
      method === 'sobol' || method === 'morris',
      'method must be sobol or morris'
    );
    validateCapacity(
      id,
      'parameterCount',
      parameterCount,
      1,
      GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT
    );
    validateCapacity(id, 'columnCount', columnCount, 1, GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT);
    const resultCount = parameterCount * columnCount;
    validateMaximumCount(
      id,
      'parameterCount * columnCount',
      resultCount,
      GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT
    );

    let sampleCount: number;
    if (method === 'sobol') {
      const {
        baseSampleCount,
        resampleCount,
        output: declaredOutput,
        parameters
      } = captureConstructionFields(input, [
        'baseSampleCount',
        'resampleCount',
        'parameters',
        'output'
      ]);
      validateCapacity(
        id,
        'baseSampleCount',
        baseSampleCount,
        2,
        GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT
      );
      validateCapacity(
        id,
        'resampleCount',
        resampleCount,
        0,
        GPU_SENSITIVITY_MAXIMUM_RESAMPLE_COUNT
      );
      validateRequirement(id, resampleCount !== 1, 'resampleCount must be zero or at least two');
      sampleCount = baseSampleCount * (parameterCount + 2);
      validateRequirement(id, declaredOutput != null, 'output must contain Sobol destinations');
      const {status: declaredStatus, ...destinations} = captureConstructionFields(
        declaredOutput,
        SOBOL_OUTPUT_FIELDS
      );
      validateRequirement(id, declaredStatus != null, 'output.status must contain complete');
      const status = captureWritableStatusFields(id, declaredStatus, ['complete']);
      this.props = Object.freeze({
        ...fields,
        method: 'sobol',
        baseSampleCount,
        resampleCount,
        parameters,
        output: Object.freeze({...destinations, status})
      });
      validateSensitivityView(id, 'parameters', parameters, 'uint32', 2);
    } else {
      const {
        trajectoryCount,
        output: declaredOutput,
        parameters,
        steps
      } = captureConstructionFields(input, ['trajectoryCount', 'parameters', 'steps', 'output']);
      validateCapacity(
        id,
        'trajectoryCount',
        trajectoryCount,
        2,
        GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT
      );
      sampleCount = trajectoryCount * (parameterCount + 1);
      validateRequirement(id, declaredOutput != null, 'output must contain Morris destinations');
      const {status: declaredStatus, ...destinations} = captureConstructionFields(
        declaredOutput,
        MORRIS_OUTPUT_FIELDS
      );
      validateRequirement(id, declaredStatus != null, 'output.status must contain complete');
      const status = captureWritableStatusFields(id, declaredStatus, ['complete']);
      this.props = Object.freeze({
        ...fields,
        method: 'morris',
        trajectoryCount,
        parameters,
        steps,
        output: Object.freeze({...destinations, status})
      });
      validateSensitivityView(id, 'parameters', parameters, 'float32', 1);
      validateSensitivityView(id, 'steps', steps, 'sint32', trajectoryCount * parameterCount);
    }
    const {output, parameters} = this.props;
    const shapes = getReductionShapes(this.props);
    validateMaximumCount(
      id,
      'sampleCount * columnCount',
      sampleCount * columnCount,
      GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT
    );
    validateMaximumCount(
      id,
      'reduction contribution count',
      shapes.reduce((total, [rows, series]) => total + rows * series, 0),
      GPU_SENSITIVITY_MAXIMUM_CONTRIBUTION_COUNT
    );
    validateSensitivityView(id, 'modelOutputs', modelOutputs, 'float32', sampleCount * columnCount);

    const {status, ...destinations} = output;
    const outputViews = Object.fromEntries(
      Object.entries(destinations).map(([name, view]) => {
        const format = name === 'validity' || name === 'confidenceValidity' ? 'uint32' : 'float32';
        validateSensitivityView(id, `output.${name}`, view, format, resultCount);
        return [`output.${name}`, view];
      })
    );
    // An absent destination can be omitted from the capture. Check that every field exists.
    const requiredFields =
      this.props.method === 'sobol' ? SOBOL_OUTPUT_FIELDS : MORRIS_OUTPUT_FIELDS;
    for (const name of requiredFields) {
      if (name !== 'status')
        validateRequirement(
          id,
          outputViews[`output.${name}`] != null,
          `output.${name} must be a view`
        );
    }
    validateSensitivityView(id, 'output.status.complete', status.complete, 'uint32', 1);
    outputViews['output.status.complete'] = status.complete;
    const inputViews: Record<string, GraphDataView> =
      this.props.method === 'morris'
        ? {modelOutputs, parameters, steps: this.props.steps}
        : {modelOutputs, parameters};
    validateDisjointWritableViews(id, outputViews);
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    validateWritableImportHandles(id, outputViews, inputViews);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.status.complete': status.complete},
      this.props.method === 'sobol' && this.props.resampleCount > 0
        ? {'output.confidenceValidity': this.props.output.confidenceValidity}
        : {'output.validity': output.validity}
    );
    this.views = Object.freeze({...inputViews, ...outputViews});

    const sobol = this.props.method === 'sobol';
    const bootstrap = sobol && this.props.resampleCount > 0;
    this.estimatedCommandNodeCount =
      shapes.reduce((count, [rows]) => count + getSensitivityReductionLevels(rows).length, 0) +
      2 +
      (bootstrap ? 1 : 0) +
      STATUS_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphChunkBindingRanges(graph, id, this.views);
    const {limits} = graph.device;
    const bootstrap = props.method === 'sobol' && props.resampleCount > 0;
    validateMaximumCount(
      id,
      'storage bindings',
      props.method === 'sobol' ? (bootstrap ? 8 : 7) : 5,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'workgroupSize',
      STATUS_REDUCTION_WORKGROUP_SIZE,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    validateMaximumCount(
      id,
      'workgroup summary bytes',
      Math.max(
        SENSITIVITY_WORKGROUP_SIZE * SENSITIVITY_SUMMARY_WORD_COUNT,
        STATUS_REDUCTION_WORKGROUP_SIZE
      ) * 4,
      limits.maxComputeWorkgroupStorageSize
    );

    const shapes = getReductionShapes(props);
    const scratchWords = Math.max(
      ...shapes.map(
        ([rows, series]) =>
          Math.ceil(rows / SENSITIVITY_WORKGROUP_SIZE) * series * SENSITIVITY_SUMMARY_WORD_COUNT
      ),
      ...(props.method === 'morris' ? [props.trajectoryCount] : []),
      ...(bootstrap ? [props.baseSampleCount * props.resampleCount] : [])
    );
    const scratchBytes = scratchWords * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'sensitivity scratch',
      scratchBytes,
      'reduce sample, column or resample counts'
    );
    validateMaximumCount(id, 'sensitivity scratch bytes', scratchBytes, limits.maxBufferSize);
    return getSensitivityIndicesNodes(graph, id, props);
  }
}
