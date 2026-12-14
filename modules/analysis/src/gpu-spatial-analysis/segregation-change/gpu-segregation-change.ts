// luma.gl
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
import {validateOption} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SEGREGATION_MAXIMUM_GROUPS,
  type GPUSegregationProps
} from '../segregation/gpu-segregation';
import {getGPUSegregationLayout} from '../segregation/segregation-layout';
import {
  getGPUSegregationParameterValues,
  GPU_SEGREGATION_PARAMETER_LENGTH
} from '../segregation/segregation-parameters';
import {validateSpatialStatisticsBindings} from '../spatial-weights/spatial-statistics-bindings';
import {
  type GPUSpatialWeights,
  validateGPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';
import {
  getPersonAllocationScratchLength,
  PERSON_ALLOCATION_MAXIMUM_UNITS
} from './person-allocation-parameters';
import {getSegregationChangeNodes} from './segregation-change-kernels';
import {
  getGPUSegregationChangeValueCount,
  type GPUSegregationChangeScope
} from './segregation-change-layout';

/** Bounds the size of each population table for repeated index evaluation. */
export const GPU_SEGREGATION_CHANGE_MAXIMUM_UNITS = 65536;
/** Bounds repeated work and graph compilation for multiscale results. */
export const GPU_SEGREGATION_CHANGE_MAXIMUM_SCALES = 16;
/** Each draw reruns both endpoint index graphs. The aggregate command budget also applies. */
export const GPU_SEGREGATION_CHANGE_MAXIMUM_REPLICATES = 128;
/** Covers status reduction, publication, parameter validation and default uploads. */
const FIXED_NODE_ALLOWANCE = 17;
/** Bounds one GPUSegregation evaluation, including diagnostics, local results and loss suppression. */
const INDEX_FIXED_NODE_ALLOWANCE = 18;
/** Bound for each scale of one GPUSegregation evaluation. */
const INDEX_NODE_ALLOWANCE_PER_SCALE = 13;
/** GPUSegregation uses 256 lanes for its fixed-order column reductions. */
const INDEX_REDUCTION_LANES = 256;

/** One seed word, as a construction default or a live caller-owned uint32 view. */
type SegregationChangeSeed = number | GraphDataView<'uint32'>;

/** Select the exchangeability assumption for the two observed periods. */
export type GPUSegregationChangeRandomization = {replicates: number} & (
  | {
      /** Baseline/final labels are independently exchangeable inside each matched unit. */
      model: 'paired-support-label-exchange';
      seed: SegregationChangeSeed;
      swaps?: undefined;
    }
  | {
      model: 'paired-support-label-exchange';
      /**
       * Replicate-major 0/1 swap masks, one word per unit per draw. For Monte Carlo p-values,
       * supply a replay of independent uniform draws with replacement under the paired null.
       * A nonbinary word invalidates its draw.
       */
      swaps: GraphDataView<'uint32'>;
      seed?: undefined;
    }
  | {
      /**
       * The pooled 2N population vectors are exchangeable over both periods' labelled unit slots.
       * Each draw assigns all vectors without replacement, exactly N to each period.
       */
      model: 'pooled-row-permutation';
      seed: SegregationChangeSeed;
      swaps?: undefined;
    }
  | {
      /** Independently reallocate people within each period, fixing its unit sizes and group totals. */
      model: 'person-allocation';
      seed: SegregationChangeSeed;
      swaps?: undefined;
    }
);

export type GPUSegregationChangePersonAllocationOutput = {
  /** The uint32 seed used for this submission, including the value read from a live seed view. */
  seed: GPUStatusScalar;
  /** The number of requested replicate pairs, including unusable draws. */
  drawCount: GPUStatusScalar;
  /**
   * Two uint32 words in baseline, final order. Bit 0 signals a nonfinite, negative or fractional
   * count. Bit 1 signals an integer count or sum of accepted counts above the population limit.
   * Zero means the margins are usable. An empty population is a usable allocation margin.
   */
  marginIssues: GraphDataView<'uint32'>;
  /**
   * Two uint32 flags per replicate, baseline then final. A zero flags an unusable margin or
   * exhausted integer sampling attempts. A one certifies allocation only. See validCount for
   * finite statistic differences and distribution for the affected cells.
   */
  validity: GraphDataView<'uint32'>;
};

export type GPUSegregationChangeRandomizationOutput = {
  /** Replicate-major final-minus-baseline differences, with valueCount elements per draw. */
  distribution: GraphDataView<'float32'>;
  /**
   * Two-sided Monte Carlo plus-one p-values. NaN when an endpoint or any draw is invalid.
   * For exhaustive equally probable assignments, use extremeCount / validCount after confirming
   * the observed change and all assignments are valid.
   */
  pValue: GraphDataView<'float32'>;
  /** Number of finite differences across the requested draws, per value. */
  validCount: GraphDataView<'uint32'>;
  /** Finite draws at least as extreme in magnitude as the observed change, or zero if undefined. */
  extremeCount: GraphDataView<'uint32'>;
  /** Required exactly for the person-allocation model. */
  personAllocation?: GPUSegregationChangePersonAllocationOutput;
};

export type GPUSegregationChangeOutput = {
  /** Four scenario blocks of valueCount floats, in the input order. Undefined cells are NaN. */
  indices: GraphDataView<'float32'>;
  /** Same layout as indices. One for a defined scenario value, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /**
   * One row per selected value: [change, composition, spatial, residual]. Change requires both
   * endpoints. The other three components require all four scenarios and finite arithmetic.
   */
  decomposition: GraphDataView<'float32x4'>;
  /** Required exactly when the randomization option is present. */
  randomization?: GPUSegregationChangeRandomizationOutput;
  status: {
    /** One if all selected values have a full decomposition and, if requested, a finite p-value. */
    complete: GPUStatusScalar;
    /** One when randomization requests Monte Carlo p-values, zero otherwise. */
    approximation?: GPUStatusScalar;
  };
};

export type GPUSegregationChangeProps = Pick<
  GPUSegregationProps,
  | 'id'
  | 'groupCount'
  | 'scales'
  | 'spatialForm'
  | 'parameters'
  | 'selfWeight'
  | 'atkinsonInequalityAversion'
> & {
  /** Baseline, composition-only, spatial-only and final. Each is a packed unit-by-group table. */
  populations: readonly [
    GraphDataView<'float32'>,
    GraphDataView<'float32'>,
    GraphDataView<'float32'>,
    GraphDataView<'float32'>
  ];
  /** Identifies the common support, with all tables and scale rows aligned by the caller. */
  supportId: string;
  /** Identifies how the caller constructed the two counterfactuals. */
  counterfactualMethod: string;
  /** GPUSegregation table to compare. Defaults to 'global'. */
  scope?: GPUSegregationChangeScope;
  randomization?: GPUSegregationChangeRandomization;
  output: GPUSegregationChangeOutput;
};

function validateChangeView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32' | 'float32x4',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

/**
 * Two-factor Shapley decomposition and optional permutation inference for any result table of
 * GPUSegregation. Every scenario and draw uses the same scales, spatial form and parameters.
 * Negative or nonfinite counts invalidate the entire scenario; defined cells in other scenarios
 * are retained. Undefined cells and weights loss follow the underlying segregation index.
 * Counts, weighted counts and totals must stay finite in float32. Local environment rows with
 * all-zero shares or shares outside [0, 1] are withheld.
 *
 * Per-frame: population, CSR, loss status, parameter, optional seed-view and swap-mask contents.
 * Compile-time: scope, group/unit/scale counts, spatial form, null model, replicate count, views
 * and their layouts. Numeric settings and seed are uploaded defaults. The support and
 * counterfactual method are caller provenance.
 * Runtime parameters must have finite, nonnegative selfWeight and finite Atkinson aversion
 * in (0, 1). Invalid parameters withhold the values that depend on them.
 *
 * The paired null conditions on unit identity. The pooled null conditions on the multiset of
 * complete rows and uses the shared Philox swap-or-not permutation. Its exchangeability
 * assumption includes locations, even for spatial scales. The person-allocation reference route
 * uses the observed baseline and final tables to declare separate fixed margins. It assigns
 * each period's people uniformly to labelled slots in that period, with as many slots in each
 * unit as its observed total. This route allows at most 1024 units and 1024 people per period.
 * The two-sided tail includes ties in the computed float32 magnitudes.
 */
export class GPUSegregationChange implements GPUCommandNodeProducer {
  readonly id: string;
  readonly unitCount: number;
  readonly valueCount: number;
  readonly estimatedCommandNodeCount: number;
  readonly scope: GPUSegregationChangeScope;
  readonly props;
  private readonly parameterValues: Float32Array;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(inputProps: GPUSegregationChangeProps) {
    const construction = captureConstructionFields(inputProps, [
      'id',
      'groupCount',
      'scales',
      'spatialForm',
      'parameters',
      'selfWeight',
      'atkinsonInequalityAversion',
      'populations',
      'supportId',
      'counterfactualMethod',
      'scope',
      'randomization',
      'output'
    ]);
    const id = construction.id ?? 'GPUSegregationChange';
    this.id = id;
    const {groupCount, parameters, spatialForm, supportId, counterfactualMethod} = construction;
    const scope = construction.scope === undefined ? 'global' : construction.scope;
    validateCapacity(id, 'groupCount', groupCount, 2, GPU_SEGREGATION_MAXIMUM_GROUPS);
    validateOption(id, 'scope', scope, [
      'global',
      'localEnvironment',
      'localEntropy',
      'localDissimilarity',
      'localTheil'
    ]);
    this.scope = scope;
    validateRequirement(
      id,
      spatialForm === undefined ||
        spatialForm === 'environment' ||
        spatialForm === 'smoothed-population',
      'spatialForm must be environment or smoothed-population'
    );
    validateRequirement(
      id,
      typeof supportId === 'string' && supportId.trim().length > 0,
      'supportId must be a nonempty string'
    );
    validateRequirement(
      id,
      typeof counterfactualMethod === 'string' && counterfactualMethod.trim().length > 0,
      'counterfactualMethod must be a nonempty string'
    );
    this.parameterValues = getGPUSegregationParameterValues(construction, id);
    if (parameters !== undefined) {
      validateChangeView(id, 'parameters', parameters, 'float32', GPU_SEGREGATION_PARAMETER_LENGTH);
    }

    validateRequirement(
      id,
      Array.isArray(construction.populations) && construction.populations.length === 4,
      'populations must have four entries'
    );
    const [baseline, compositionOnly, spatialOnly, finalPopulation] = construction.populations;
    const populations = Object.freeze([
      baseline,
      compositionOnly,
      spatialOnly,
      finalPopulation
    ] as const);
    validateSinglePackedView(populations[0], ['float32'], `${id} populations[0]`);
    const unitCount = populations[0].length / groupCount;
    validateCapacity(
      id,
      'populations[0].length / groupCount',
      unitCount,
      1,
      GPU_SEGREGATION_CHANGE_MAXIMUM_UNITS
    );
    this.unitCount = unitCount;
    for (let scenario = 1; scenario < populations.length; scenario++) {
      validateChangeView(
        id,
        `populations[${scenario}]`,
        populations[scenario],
        'float32',
        unitCount * groupCount
      );
    }

    const inputScales: readonly (GPUSpatialWeights | null)[] =
      construction.scales === undefined ? [null] : construction.scales;
    validateRequirement(
      id,
      Array.isArray(inputScales),
      'scales must be an array of CSR weights or null'
    );
    validateCapacity(
      id,
      'scales.length',
      inputScales.length,
      1,
      GPU_SEGREGATION_CHANGE_MAXIMUM_SCALES
    );
    const scales = Object.freeze(
      Array.from(inputScales, (weights: GPUSpatialWeights | null, scaleIndex) => {
        if (weights === null) return null;
        const name = `scales[${scaleIndex}]`;
        validateRequirement(id, typeof weights === 'object', `${name} must be CSR weights or null`);
        const snapshot = snapshotWeightsPort(weights);
        validateRequirement(
          id,
          validateGPUSpatialWeights(id, snapshot, name) === unitCount,
          `${name} must have exactly ${unitCount} rows`
        );
        for (const field of [
          'complete',
          'converged',
          'iterationLimitReached',
          'requiredCount',
          'unresolvedCount'
        ] as const) {
          validateRequirement(
            id,
            snapshot.status?.[field] === undefined,
            `${name}.status.${field} is unsupported; supply CSR with only overflow and candidateOverflow loss flags`
          );
        }
        return snapshot;
      })
    );
    const valueCount = getGPUSegregationChangeValueCount(
      scope,
      unitCount,
      groupCount,
      scales.length
    );
    this.valueCount = valueCount;

    const inputRandomization = construction.randomization;
    validateRequirement(
      id,
      inputRandomization === undefined ||
        (inputRandomization !== null && typeof inputRandomization === 'object'),
      'randomization must be an options object when supplied'
    );
    const randomization =
      inputRandomization &&
      captureConstructionFields(inputRandomization, ['model', 'replicates', 'seed', 'swaps']);
    const replicateCount = randomization?.replicates ?? 0;
    if (randomization) {
      const {model, seed, swaps} = randomization;
      validateCapacity(
        id,
        'randomization.replicates',
        randomization.replicates,
        1,
        GPU_SEGREGATION_CHANGE_MAXIMUM_REPLICATES
      );
      validateOption(id, 'randomization.model', model, [
        'paired-support-label-exchange',
        'pooled-row-permutation',
        'person-allocation'
      ]);
      if (model === 'person-allocation') {
        validateMaximumCount(
          id,
          'unitCount for randomization.model person-allocation',
          unitCount,
          PERSON_ALLOCATION_MAXIMUM_UNITS
        );
      }
      if (swaps !== undefined) {
        validateRequirement(
          id,
          model === 'paired-support-label-exchange',
          'randomization.swaps requires the paired-support-label-exchange model'
        );
        validateRequirement(
          id,
          seed === undefined,
          'randomization.swaps and randomization.seed are mutually exclusive'
        );
        validateChangeView(id, 'randomization.swaps', swaps, 'uint32', unitCount * replicateCount);
      } else {
        validateRequirement(
          id,
          seed !== undefined,
          'randomization.seed is required when swaps are absent'
        );
        if (typeof seed === 'number') {
          validateCapacity(id, 'randomization.seed', seed, 0, 0xffffffff);
        } else {
          validateChangeView(id, 'randomization.seed', seed, 'uint32', 1);
        }
      }
    }
    this.estimatedCommandNodeCount =
      FIXED_NODE_ALLOWANCE +
      (4 + 2 * replicateCount) *
        (INDEX_FIXED_NODE_ALLOWANCE + INDEX_NODE_ALLOWANCE_PER_SCALE * scales.length) +
      2 * replicateCount +
      Number(randomization?.model === 'person-allocation');
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(
      id,
      construction.output !== null && typeof construction.output === 'object',
      'output must contain caller-owned result views'
    );
    const outputFields = captureConstructionFields(construction.output, [
      'indices',
      'validity',
      'decomposition',
      'randomization',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must contain complete'
    );
    const status = captureWritableStatusFields(id, outputFields.status, [
      'complete',
      'approximation'
    ]);
    const inference = outputFields.randomization;
    validateRequirement(
      id,
      randomization ? inference !== null && typeof inference === 'object' : inference === undefined,
      'output.randomization must be supplied exactly when randomization is supplied'
    );
    const inferenceFields =
      inference &&
      captureConstructionFields(inference, [
        'distribution',
        'pValue',
        'validCount',
        'extremeCount',
        'personAllocation'
      ]);
    const personAllocationFields = inferenceFields?.personAllocation;
    const allocationPath = 'output.randomization.personAllocation';
    validateRequirement(
      id,
      randomization?.model === 'person-allocation'
        ? personAllocationFields !== null && typeof personAllocationFields === 'object'
        : personAllocationFields === undefined,
      `${allocationPath} must be supplied exactly for randomization.model person-allocation`
    );
    const personAllocation =
      personAllocationFields &&
      captureWritableStatusFields(
        id,
        personAllocationFields,
        ['seed', 'drawCount', 'marginIssues', 'validity'],
        allocationPath
      );
    const inferenceOutput =
      inferenceFields &&
      (personAllocation ? Object.freeze({...inferenceFields, personAllocation}) : inferenceFields);
    const output = Object.freeze({...outputFields, randomization: inferenceOutput, status});
    validateChangeView(id, 'output.indices', output.indices, 'float32', 4 * valueCount);
    validateChangeView(id, 'output.validity', output.validity, 'uint32', 4 * valueCount);
    validateChangeView(id, 'output.decomposition', output.decomposition, 'float32x4', valueCount);
    validateChangeView(id, 'output.status.complete', status.complete, 'uint32', 1);
    if (status.approximation !== undefined) {
      validateChangeView(id, 'output.status.approximation', status.approximation, 'uint32', 1);
    }
    if (inferenceOutput) {
      validateChangeView(
        id,
        'output.randomization.distribution',
        inferenceOutput.distribution,
        'float32',
        replicateCount * valueCount
      );
      validateChangeView(
        id,
        'output.randomization.pValue',
        inferenceOutput.pValue,
        'float32',
        valueCount
      );
      validateChangeView(
        id,
        'output.randomization.validCount',
        inferenceOutput.validCount,
        'uint32',
        valueCount
      );
      validateChangeView(
        id,
        'output.randomization.extremeCount',
        inferenceOutput.extremeCount,
        'uint32',
        valueCount
      );
    }
    if (personAllocation) {
      validateChangeView(id, `${allocationPath}.seed`, personAllocation.seed, 'uint32', 1);
      validateChangeView(
        id,
        `${allocationPath}.drawCount`,
        personAllocation.drawCount,
        'uint32',
        1
      );
      validateChangeView(
        id,
        `${allocationPath}.marginIssues`,
        personAllocation.marginIssues,
        'uint32',
        2
      );
      validateChangeView(
        id,
        `${allocationPath}.validity`,
        personAllocation.validity,
        'uint32',
        2 * replicateCount
      );
    }

    const seed = randomization?.seed;
    const inputViews = {
      'populations[0]': populations[0],
      'populations[1]': populations[1],
      'populations[2]': populations[2],
      'populations[3]': populations[3],
      parameters,
      'randomization.seed': typeof seed === 'number' ? undefined : seed,
      'randomization.swaps': randomization?.swaps,
      ...Object.fromEntries<GraphDataView | undefined>(
        scales.flatMap((weights, scaleIndex) =>
          weights
            ? ([
                [`scales[${scaleIndex}].offsets`, weights.offsets],
                [`scales[${scaleIndex}].neighbors`, weights.neighbors],
                [`scales[${scaleIndex}].weights`, weights.weights],
                [`scales[${scaleIndex}].status.overflow`, weights.status?.overflow],
                [
                  `scales[${scaleIndex}].status.candidateOverflow`,
                  weights.status?.candidateOverflow
                ]
              ] as const)
            : []
        )
      )
    };
    const outputViews = {
      'output.indices': output.indices,
      'output.validity': output.validity,
      'output.decomposition': output.decomposition,
      'output.randomization.distribution': inferenceOutput?.distribution,
      'output.randomization.pValue': inferenceOutput?.pValue,
      'output.randomization.validCount': inferenceOutput?.validCount,
      'output.randomization.extremeCount': inferenceOutput?.extremeCount,
      [`${allocationPath}.seed`]: personAllocation?.seed,
      [`${allocationPath}.drawCount`]: personAllocation?.drawCount,
      [`${allocationPath}.marginIssues`]: personAllocation?.marginIssues,
      [`${allocationPath}.validity`]: personAllocation?.validity,
      'output.status.complete': status.complete,
      'output.status.approximation': status.approximation
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    validateWritableImportHandles(id, outputViews, inputViews);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.indices': output.indices,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.randomization.pValue': inferenceOutput?.pValue,
      'output.randomization.validCount': inferenceOutput?.validCount,
      'output.randomization.extremeCount': inferenceOutput?.extremeCount
    });
    if (personAllocation) {
      validateDisjointWritableViews(id, {
        [`${allocationPath}.seed`]: personAllocation.seed,
        [`${allocationPath}.drawCount`]: personAllocation.drawCount,
        [`${allocationPath}.marginIssues`]: personAllocation.marginIssues
      });
    }
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.decomposition': output.decomposition,
        'output.randomization.distribution': inferenceOutput?.distribution,
        'output.randomization.pValue': inferenceOutput?.pValue,
        'output.randomization.validCount': inferenceOutput?.validCount,
        'output.randomization.extremeCount': inferenceOutput?.extremeCount
      },
      {'output.indices': output.indices}
    );
    this.views = [...Object.values(inputViews), ...Object.values(outputViews)];
    this.props = Object.freeze({...construction, populations, scales, output, randomization});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, unitCount, valueCount} = this;
    const {groupCount, scales} = props;
    const termCount = 3 + 2 * groupCount + groupCount * groupCount;
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'index workgroup size',
      INDEX_REDUCTION_LANES,
      limits.maxComputeWorkgroupSizeX,
      'maxComputeWorkgroupSizeX'
    );
    validateMaximumCount(
      id,
      'index workgroup size',
      INDEX_REDUCTION_LANES,
      limits.maxComputeInvocationsPerWorkgroup,
      'maxComputeInvocationsPerWorkgroup'
    );
    // The child environment kernel binds one more buffer when it must publish a scale ordinal
    // for loss suppression. The draw collector binds eight buffers.
    const bindingCount = Math.max(
      props.randomization ? 8 : 5,
      ...scales.map(weights =>
        weights
          ? 7 + Number(Boolean(weights.status?.overflow || weights.status?.candidateOverflow))
          : 0
      )
    );
    validateMaximumCount(
      id,
      'storage bindings',
      bindingCount,
      limits.maxStorageBuffersPerShaderStage
    );
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateSpatialStatisticsBindings(graph, id, props, {
      'population scratch': unitCount * groupCount * 4,
      'index scratch': scales.length * getGPUSegregationLayout(groupCount).stride * 4,
      'index environment scratch': (unitCount * (groupCount + 1) + 1) * 4,
      'index term partials': termCount * Math.ceil(unitCount / INDEX_REDUCTION_LANES) * 4,
      'index sums': scales.length * termCount * 4,
      'index totals': scales.length * (groupCount + 1) * 4,
      'completeness scratch': valueCount * 4,
      ...(props.randomization ? {'randomization count scratch': valueCount * 8} : {}),
      ...(props.randomization?.model === 'person-allocation'
        ? {
            'person-allocation margin scratch':
              getPersonAllocationScratchLength(unitCount, groupCount) *
              Uint32Array.BYTES_PER_ELEMENT
          }
        : {})
    });
    return getSegregationChangeNodes(graph, this, props.parameters ?? this.parameterValues);
  }
}
