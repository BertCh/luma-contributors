// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {maskWGSLComments} from '@luma.gl/shaders/wgsl';
import type {GPUBoundedResultStatusPort, GPUInvalidStatusPort} from '../contracts/status';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {getMultilevelMonteCarloNodes} from './multilevel-monte-carlo-nodes';
import {
  getMultilevelMonteCarloControlFitCount,
  getMultilevelMonteCarloPassCount,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT,
  MONTE_CARLO_PARAMETER_WORD,
  MULTILEVEL_MONTE_CARLO_ID
} from './multilevel-monte-carlo-parameters';

export type GPUMultilevelMonteCarloMethod = 'multilevel' | 'control-variate';

export type GPUMultilevelMonteCarloOutput = {
  /** Production mean of each telescoping term, or one control-adjusted fine mean. */
  readonly mean: GraphDataView<'float32'>;
  /** Production variance of each term, with divisor N - 1. */
  readonly variance: GraphDataView<'float32'>;
  /** Pilot sample variance used for each term's allocation. */
  readonly pilotVariance: GraphDataView<'float32'>;
  /** Attempted production paths per term. Adjacent evaluations together count as one path. */
  readonly sampleCount: GraphDataView<'uint32'>;
  /** Sum of the independent production term means before their individual float32 output rounding. */
  readonly estimate: GraphDataView<'float32'>;
  /** Sum of production variance / N. One row, in squared model units. */
  readonly estimatedMSE: GraphDataView<'float32'>;
  /** Model-evaluation cost of pilot and production paths. One row, in the supplied cost units. */
  readonly estimatedCost: GraphDataView<'float32'>;
  /** Coefficient fitted from paired pilot paths. One row; zero for multilevel. */
  readonly controlCoefficient: GraphDataView<'float32'>;
  /** One for a usable estimate, including a usable estimate limited by the sample cap. */
  readonly validity: GraphDataView<'uint32'>;
  readonly status: Required<
    Pick<GPUInvalidStatusPort, 'invalidCount'> & Pick<GPUBoundedResultStatusPort, 'approximation'>
  >;
};

export type GPUMultilevelMonteCarloProps = {
  readonly id?: string;
  readonly method?: GPUMultilevelMonteCarloMethod;
  readonly levelCount: number;
  /** Pilot paths per term. Control variates split this budget when it contains at least four paths. */
  readonly pilotSampleCount: number;
  /** Maximum fresh production paths per term. Each usable term receives at least two. */
  readonly maximumSampleCount: number;
  /** WGSL defining `evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32`. */
  readonly modelWGSL: string;
  /** Packed uint32 words from getGPUMultilevelMonteCarloParameterValues. */
  readonly parameters: GraphDataView<'uint32'>;
  /** Optional read-only packed model scalars, via readMultilevelMonteCarloModelParameter in WGSL. */
  readonly modelParameters?: GraphDataView<'float32'>;
  readonly output: GPUMultilevelMonteCarloOutput;
};

const TERM_OUTPUT_FIELDS = ['mean', 'variance', 'pilotVariance', 'sampleCount'] as const;
const FLOAT_OUTPUT_FIELDS = [
  'estimate',
  'estimatedMSE',
  'estimatedCost',
  'controlCoefficient'
] as const;
const STATUS_FIELDS = ['invalidCount', 'approximation'] as const;

/**
 * Estimates the expectation of the finest supplied scalar forward model. Adjacent evaluations
 * share a counter key. Production uses its own stream. A fitted control uses disjoint pilot
 * indices for coefficient fitting and allocation variance.
 *
 * Compile-time: method, level count, sample budgets, model WGSL, and all view shapes/identities.
 * Per-frame: parameter and modelParameter buffer contents. Replay redraws from the supplied seed
 * and scenario offset. The caller owns the inputs and outputs; all partials are graph scratch.
 */
export class GPUMultilevelMonteCarlo implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: GPUMultilevelMonteCarloProps & {
    method: GPUMultilevelMonteCarloMethod;
  };
  private readonly termCount: number;

  constructor(props: GPUMultilevelMonteCarloProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'method',
      'levelCount',
      'pilotSampleCount',
      'maximumSampleCount',
      'modelWGSL',
      'parameters',
      'modelParameters',
      'output'
    ]);
    const id = fields.id ?? MULTILEVEL_MONTE_CARLO_ID;
    const identity = {id, contributor: 'GPUMultilevelMonteCarlo'};
    this.id = id;
    const method = fields.method ?? 'multilevel';
    validateOption(id, 'method', method, ['multilevel', 'control-variate']);
    validateCapacity(
      id,
      'levelCount',
      fields.levelCount,
      1,
      MAXIMUM_MULTILEVEL_MONTE_CARLO_LEVEL_COUNT
    );
    if (method === 'control-variate') {
      validateCapacity(id, 'levelCount for control-variate', fields.levelCount, 2, 2);
    }
    this.termCount = method === 'control-variate' ? 1 : fields.levelCount;
    validateCapacity(
      id,
      'pilotSampleCount',
      fields.pilotSampleCount,
      2,
      MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT
    );
    validateCapacity(
      id,
      'maximumSampleCount',
      fields.maximumSampleCount,
      2,
      MAXIMUM_MULTILEVEL_MONTE_CARLO_SAMPLE_COUNT
    );
    validateRequirement(
      id,
      typeof fields.modelWGSL === 'string' &&
        /\bfn\s+evaluateMonteCarloModel\s*\(/.test(maskWGSLComments(fields.modelWGSL)),
      'modelWGSL must define evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32'
    );
    validateRequirement(id, Boolean(fields.output), 'output must provide the named result views');
    const outputFields = captureConstructionFields(fields.output, [
      'mean',
      'variance',
      'pilotVariance',
      'sampleCount',
      'estimate',
      'estimatedMSE',
      'estimatedCost',
      'controlCoefficient',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must provide invalidCount and approximation views'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const configuration = Object.freeze({...fields, method, output});
    validateSinglePackedView(configuration.parameters, ['uint32'], identity, 'parameters');
    validateViewLength(
      id,
      'parameters',
      configuration.parameters,
      MONTE_CARLO_PARAMETER_WORD.costs + fields.levelCount
    );
    if (configuration.modelParameters !== undefined) {
      validateSinglePackedView(
        configuration.modelParameters,
        ['float32'],
        identity,
        'modelParameters'
      );
      validateCapacity(id, 'modelParameters.length', configuration.modelParameters.length);
    }
    for (const field of TERM_OUTPUT_FIELDS) {
      const path = `output.${field}`;
      validateSinglePackedView(
        output[field],
        [field === 'sampleCount' ? 'uint32' : 'float32'],
        identity,
        path
      );
      validateViewLength(id, path, output[field], this.termCount);
    }
    for (const field of FLOAT_OUTPUT_FIELDS) {
      validateSinglePackedView(output[field], ['float32'], identity, `output.${field}`);
      validateViewLength(id, `output.${field}`, output[field], 1);
    }
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);
    for (const field of STATUS_FIELDS) {
      validateSinglePackedView(status[field], ['uint32'], identity, `output.status.${field}`);
      validateViewLength(id, `output.status.${field}`, status[field], 1);
    }
    const {inputs, outputs, termOutputs, summaryOutputs} = getPortViews(configuration);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      validateRequirement(
        id,
        !view || Boolean(view.buffer.usage & Buffer.STORAGE),
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, termOutputs, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, summaryOutputs, {strictAlignedBindings: true});
    validateWritableImportHandles(id, outputs, inputs);
    const fitCount =
      method === 'control-variate'
        ? getMultilevelMonteCarloControlFitCount(fields.pilotSampleCount)
        : 0;
    this.estimatedCommandNodeCount =
      5 +
      this.termCount *
        (1 +
          getMultilevelMonteCarloPassCount(fields.pilotSampleCount - fitCount) +
          getMultilevelMonteCarloPassCount(fields.maximumSampleCount)) +
      (fitCount > 0 ? getMultilevelMonteCarloPassCount(fitCount) + 1 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.configuration = configuration;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration, termCount} = this;
    const {inputs, outputs} = getPortViews(configuration);
    const ports = {...inputs, ...outputs};
    validateGraphViewsBelongToGraph(id, graph, Object.values(ports));
    validateGraphChunkBindingRanges(graph, id, ports);
    return getMultilevelMonteCarloNodes(graph, id, configuration, termCount);
  }
}

function getPortViews({parameters, modelParameters, output}: GPUMultilevelMonteCarloProps) {
  const termOutputs = {
    'output.mean': output.mean,
    'output.variance': output.variance,
    'output.pilotVariance': output.pilotVariance,
    'output.sampleCount': output.sampleCount
  };
  const summaryOutputs = {
    'output.estimate': output.estimate,
    'output.estimatedMSE': output.estimatedMSE,
    'output.estimatedCost': output.estimatedCost,
    'output.controlCoefficient': output.controlCoefficient,
    'output.validity': output.validity,
    'output.status.invalidCount': output.status.invalidCount,
    'output.status.approximation': output.status.approximation
  };
  return {
    inputs: {parameters, modelParameters},
    outputs: {...termOutputs, ...summaryOutputs},
    termOutputs,
    summaryOutputs
  };
}
