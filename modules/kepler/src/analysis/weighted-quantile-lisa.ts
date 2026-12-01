// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {KeplerAllocationError} from '../runtime/dataset-registry';
import {
  createTransientView,
  GPUMask,
  validatePackedView,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPUParameterBuffer,
  validateDisjointWritableViews,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUQuantileLISA,
  isGPUChunkedSpatialWeights,
  getGPUPermutationParameterValues,
  getGPUSpatialWeightsOrChunksViews,
  GPU_PERMUTATION_PARAMETER_LENGTH,
  type GPUQuantileLISAOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  MAXIMUM_KEPLER_QUANTILE_LISA_PERMUTATIONS,
  resolveKeplerQuantileLISAAlternative,
  type KeplerQuantileLISASettings
} from '../recipes/analysis-recipe';
import type {KeplerAnalysisProvenance} from './analysis-bindings';
import {copyPointStatus} from './point-hotspots';
import {
  getKeplerPointWeightsRowCount,
  type KeplerPointWeightsStorage
} from './point-weights-chunked';

export type WeightedQuantileLISAOutputs = Partial<Omit<GPUQuantileLISAOutput, 'status'>> & {
  status?: {
    /** Active degree exceeded the permutation neighbor limit. */
    overflow?: GraphDataView<'uint32'>;
    weightsOverflow?: GraphDataView<'uint32'>;
    candidateOverflow?: GraphDataView<'uint32'>;
    invalidInput?: GraphDataView<'uint32'>;
    /** One when every row of the nonempty conditional-permutation analysis was tested. */
    complete?: GraphDataView<'uint32'>;
    weightsRequiredCount?: GraphDataView<'uint32'>;
    weightsInvalidCount?: GraphDataView<'uint32'>;
  };
};

export type WeightedQuantileLISAProps = KeplerAnalysisProvenance & {
  id?: string;
  settings: KeplerQuantileLISASettings;
  values: GraphDataView<'float32'>;
  /** Declared population intersected with numeric validity; topology validity is added here. */
  mask: GraphDataView<'uint32'>;
  /** Source-specific wrappers validate producer provenance and bind immutable source-wide topology. */
  topology: {
    source: KeplerAnalysisProvenance['source'];
    /** One CSR, or consecutive row chunks that are dispatched one at a time. */
    weights: KeplerPointWeightsStorage;
    mask: GraphDataView<'uint32'>;
    status: {
      overflow: GraphDataView<'uint32'>;
      requiredCount: GraphDataView<'uint32'>;
      invalidCount: GraphDataView<'uint32'>;
    };
    /** Scratch limit only: excess active degree reports overflow; it never truncates the CSR. */
    maximumNeighbors: number;
  };
  outputs?: WeightedQuantileLISAOutputs;
};

/**
 * Internal shared selected-quantile local join-count computation on original rows and binary CSR.
 * The contributor uses type-5 boundaries and lower-inclusive, upper-exclusive membership.
 * Missing rows are omitted before quantiling; islands remain in the quantile distribution but
 * are excluded from inference. Selection filters existing neighbors without replacing them.
 *
 * The legacy directed pseudo p-value is (min(upper, P-upper)+1)/(P+1). It is anti-conservative,
 * including the all-ties value 1/(P+1), and has no two-sided error-control guarantee. No
 * multiple-testing correction is applied. Uniform Philox sampling does not reproduce GeoDa's
 * random stream or biased endpoint sampling; this adapter does not claim GeoDa parity.
 * The greater and two-sided alternatives include ties and return 1 when all draws tie.
 * The resolved alternative is forwarded unchanged and retained in settings and inference provenance.
 *
 * Require invalidQuantile === 0 and conditional-permutation status.complete === 1 to publish
 * inference for the full analysis population. To publish individual rows, supply output.tested
 * and select the rows where tested === 1. Caller owns submission, input/output lifetimes, and
 * destruction of the two parameter buffers after GPU completion. Omitted outputs and scratch
 * belong to the compiled graph.
 */
export function addWeightedQuantileLISA<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WeightedQuantileLISAProps
) {
  validateInputs(graph, props);
  const id = props.id ?? 'kepler-weighted-quantile-lisa';
  const alternative = resolveKeplerQuantileLISAAlternative(props.settings, id);
  const settings = Object.freeze({...props.settings, alternative});
  const source = Object.freeze({...props.source});
  const {values, topology} = props;
  const rowCount = values.length;
  const provided = props.outputs ?? {};
  const membership =
    provided.membership ??
    createTransientView(graph, `${id}-membership-output`, 'uint32', rowCount);
  const observed =
    provided.observed ?? createTransientView(graph, `${id}-observed-output`, 'float32', rowCount);
  const exceedances =
    provided.exceedances ??
    createTransientView(graph, `${id}-exceedances-output`, 'uint32', rowCount);
  const pseudoPValues =
    provided.pseudoPValues ??
    createTransientView(graph, `${id}-pseudo-p-output`, 'float32', rowCount);
  const significant =
    provided.significant ??
    createTransientView(graph, `${id}-significant-output`, 'uint32', rowCount);
  const classes =
    provided.classes ?? createTransientView(graph, `${id}-classes-output`, 'uint32', rowCount);
  const boundaries =
    provided.boundaries ?? createTransientView(graph, `${id}-boundaries-output`, 'float32', 2);
  const validCount =
    provided.validCount ?? createTransientView(graph, `${id}-valid-count-output`, 'uint32', 1);
  const islandCount =
    provided.islandCount ?? createTransientView(graph, `${id}-island-count-output`, 'uint32', 1);
  const invalidQuantile =
    provided.invalidQuantile ??
    createTransientView(graph, `${id}-invalid-quantile-output`, 'uint32', 1);
  const overflow =
    provided.status?.overflow ?? createTransientView(graph, `${id}-overflow-output`, 'uint32', 1);
  const weightsOverflow =
    provided.status?.weightsOverflow ??
    createTransientView(graph, `${id}-weights-overflow-output`, 'uint32', 1);
  const candidateOverflow =
    provided.status?.candidateOverflow ??
    createTransientView(graph, `${id}-candidate-overflow-output`, 'uint32', 1);
  const invalidInput =
    provided.status?.invalidInput ??
    createTransientView(graph, `${id}-invalid-input-output`, 'uint32', 1);
  const complete =
    provided.status?.complete ?? createTransientView(graph, `${id}-complete-output`, 'uint32', 1);
  const weightsRequiredCount =
    provided.status?.weightsRequiredCount ??
    createTransientView(graph, `${id}-weights-required-output`, 'uint32', 1);
  const weightsInvalidCount =
    provided.status?.weightsInvalidCount ??
    createTransientView(graph, `${id}-weights-invalid-output`, 'uint32', 1);
  const effectiveMask = createTransientView(graph, `${id}-effective-mask`, 'uint32', rowCount);
  const quantileParameters = new GPUParameterBuffer(graph.device, {
    id: `${id}-quantile-parameters`,
    format: 'uint32',
    length: 2,
    values: new Uint32Array([settings.quantileCount, settings.selectedQuantile])
  });
  let parameters: GPUParameterBuffer<'uint32'> | undefined;
  try {
    parameters = new GPUParameterBuffer(graph.device, {
      id: `${id}-permutation-parameters`,
      format: 'uint32',
      length: GPU_PERMUTATION_PARAMETER_LENGTH,
      values: getGPUPermutationParameterValues(settings, {
        maximumPermutations: settings.permutationCount
      })
    });
    const outputs = {
      membership,
      observed,
      exceedances,
      pseudoPValues,
      significant,
      classes,
      boundaries,
      validCount,
      islandCount,
      invalidQuantile,
      ...(provided.tested ? {tested: provided.tested} : {}),
      ...(provided.analysisCount ? {analysisCount: provided.analysisCount} : {})
    };
    const weights = {...topology.weights, status: {...topology.weights.status, ...topology.status}};
    const permutationWeightsOverflow = createTransientView(
      graph,
      `${id}-permutation-weights-overflow`,
      'uint32',
      1
    );
    const permutationStatus = {
      overflow,
      weightsOverflow: permutationWeightsOverflow,
      candidateOverflow,
      invalidInput,
      complete
    };
    const contributor = new GPUQuantileLISA({
      id,
      alternative,
      values,
      mask: effectiveMask,
      weights,
      quantileParameters: quantileParameters.importToGraph(graph),
      parameters: parameters.importToGraph(graph),
      maximumPermutations: settings.permutationCount,
      maximumNeighbors: topology.maximumNeighbors,
      output: {...outputs, status: permutationStatus}
    });
    graph.add(
      new GPUMask({
        id: `${id}-topology-validity`,
        inputs: [props.mask, topology.mask],
        output: effectiveMask
      })
    );
    graph.add(contributor);
    // Both views are one-row uint32 scalars, so they share storage exactly when they start at
    // the same byte of the same graph buffer.
    const borrowsRootOverflow =
      weightsOverflow.buffer === topology.status.overflow.buffer &&
      weightsOverflow.byteOffset === topology.status.overflow.byteOffset;
    if (!borrowsRootOverflow)
      copyPointStatus(
        graph,
        `${id}-copy-weights-overflow`,
        permutationWeightsOverflow,
        weightsOverflow
      );
    copyPointStatus(
      graph,
      `${id}-copy-weights-required`,
      topology.status.requiredCount,
      weightsRequiredCount
    );
    copyPointStatus(
      graph,
      `${id}-copy-weights-invalid`,
      topology.status.invalidCount,
      weightsInvalidCount
    );
    const ownedParameters = parameters;
    return {
      operation: 'quantile-lisa' as const,
      source,
      population: props.population,
      ...(props.selectionRevision === undefined
        ? {}
        : {selectionRevision: props.selectionRevision}),
      settings,
      numericalPolicy: 'float32' as const,
      weightTransform: 'binary' as const,
      inference: {
        method: alternative === 'geoda-legacy' ? 'legacy-directed-pseudo' : alternative,
        alternative,
        seed: settings.seed,
        permutationCount: settings.permutationCount,
        significanceLevel: settings.significanceLevel,
        multipleTesting: settings.multipleTesting,
        randomStream: 'philox' as const,
        sampling: 'uniform-without-replacement' as const,
        tail:
          alternative === 'geoda-legacy'
            ? 'minimum-upper-strict-complement'
            : alternative === 'greater'
              ? 'inclusive-upper'
              : 'inclusive-two-sided',
        twoSidedErrorControl: alternative === 'two-sided',
        testedRowsDefinition:
          'included non-island rows with a positive observed selected-quantile join count'
      },
      rowCount,
      values,
      effectiveMask,
      ...outputs,
      outputs,
      status: {
        ...permutationStatus,
        weightsOverflow,
        weightsRequiredCount,
        weightsInvalidCount,
        stages: [
          {stage: 'weights', status: weights.status},
          {stage: 'quantile-membership', status: {invalidQuantile}},
          {
            stage: 'conditional-permutation',
            status: {
              ...permutationStatus,
              weightsOverflow: borrowsRootOverflow ? permutationWeightsOverflow : weightsOverflow
            }
          }
        ]
      },
      parameterByteLength: parameters.buffer.byteLength + quantileParameters.buffer.byteLength,
      destroyParameters() {
        ownedParameters.destroy();
        quantileParameters.destroy();
      }
    };
  } catch (error) {
    parameters?.destroy();
    quantileParameters.destroy();
    throw error;
  }
}

function validateInputs<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WeightedQuantileLISAProps
): void {
  const {source, values, mask, topology, settings} = props;
  const id = props.id ?? 'kepler-weighted-quantile-lisa';
  for (const [name, view] of Object.entries(topology.weights.status ?? {})) {
    const destination = Object.entries(topology.status).find(([field]) => field === name)?.[1];
    const sameDestination =
      view === destination ||
      (view !== undefined &&
        destination !== undefined &&
        view.buffer === destination.buffer &&
        view.byteOffset === destination.byteOffset &&
        view.byteStride === destination.byteStride &&
        view.length === destination.length &&
        view.format === destination.format);
    validateRequirement(
      id,
      view === undefined || destination === undefined || sameDestination,
      `weights.status.${name} and topology.status.${name} must share the same view; received ${view?.buffer.id} and ${destination?.buffer.id}`
    );
  }
  const rowCount = values.length;
  if (
    !source.datasetId ||
    !Number.isSafeInteger(source.revision) ||
    source.revision < 1 ||
    (props.population === 'selected'
      ? !Number.isSafeInteger(props.selectionRevision) || props.selectionRevision! < 1
      : props.population !== 'all' || props.selectionRevision !== undefined)
  )
    throw new Error('Quantile LISA requires current source and population provenance');
  if (
    topology.source.datasetId !== source.datasetId ||
    topology.source.revision !== source.revision
  )
    throw new Error('Weights source revision is stale');
  if (
    rowCount < 3 ||
    rowCount >= 2 ** 24 ||
    mask.length !== rowCount ||
    topology.mask.length !== rowCount ||
    getKeplerPointWeightsRowCount(topology.weights) !== rowCount
  )
    throw new KeplerAllocationError('capacity', {
      message: 'Quantile LISA requires matching source rows within capacity'
    });
  if (
    !Number.isSafeInteger(topology.maximumNeighbors) ||
    topology.maximumNeighbors < 1 ||
    topology.maximumNeighbors > 64
  )
    throw new Error('Quantile LISA maximum neighbors must be within 1 to 64');
  const information = topology.weights.information;
  if (
    information?.rowCount !== rowCount ||
    information.transform !== 'binary' ||
    // Streamed (chunked) weights keep one self slot per row; the kernels skip self slots.
    information.hasSelfWeights !== isGPUChunkedSpatialWeights(topology.weights)
  )
    throw new Error('Quantile LISA requires source-aligned binary weights without self edges');
  if (
    !Number.isSafeInteger(settings.quantileCount) ||
    settings.quantileCount < 2 ||
    settings.quantileCount >= rowCount ||
    !Number.isSafeInteger(settings.selectedQuantile) ||
    settings.selectedQuantile < 1 ||
    settings.selectedQuantile > settings.quantileCount ||
    !Number.isSafeInteger(settings.seed) ||
    settings.seed < 0 ||
    !Number.isSafeInteger(settings.permutationCount) ||
    settings.permutationCount < 1 ||
    settings.permutationCount > MAXIMUM_KEPLER_QUANTILE_LISA_PERMUTATIONS ||
    settings.multipleTesting !== 'none' ||
    settings.islands !== 'exclude' ||
    settings.quantileMethod !== 'type-5' ||
    !(
      settings.significanceLevel > 0 &&
      settings.significanceLevel < 1 &&
      Math.fround(settings.significanceLevel) > 0 &&
      Math.fround(settings.significanceLevel) < 1
    )
  )
    throw new Error('Invalid Quantile LISA settings');
  validatePackedView(values, ['float32'], 'Quantile LISA values');
  for (const view of [mask, topology.mask])
    validatePackedView(view, ['uint32'], 'Quantile LISA mask');
  for (const view of Object.values(topology.status)) {
    validatePackedView(view, ['uint32'], 'Weights status');
    if (view.length !== 1) throw new Error('Weights status must be scalar');
  }
  const provided = props.outputs ?? {};
  const status = provided.status;
  const diagnostics = {
    ...status,
    overflow: status?.overflow,
    weightsOverflow: status?.weightsOverflow,
    candidateOverflow: status?.candidateOverflow,
    invalidInput: status?.invalidInput,
    complete: status?.complete,
    weightsRequiredCount: status?.weightsRequiredCount,
    weightsInvalidCount: status?.weightsInvalidCount
  };
  const outputViews = {
    membership: provided.membership,
    observed: provided.observed,
    exceedances: provided.exceedances,
    pseudoPValues: provided.pseudoPValues,
    significant: provided.significant,
    classes: provided.classes,
    boundaries: provided.boundaries,
    validCount: provided.validCount,
    islandCount: provided.islandCount,
    invalidQuantile: provided.invalidQuantile,
    tested: provided.tested,
    analysisCount: provided.analysisCount,
    ...Object.fromEntries(
      Object.entries(diagnostics).map(([name, view]) => [`status.${name}`, view])
    )
  };
  for (const view of [
    values,
    mask,
    topology.mask,
    ...getGPUSpatialWeightsOrChunksViews(topology.weights, true),
    ...Object.values(topology.status),
    ...Object.values(outputViews)
  ])
    if (view && view.buffer.graph !== graph)
      throw new Error('Quantile LISA views must belong to the consumer graph');
  for (const view of Object.values(diagnostics)) {
    if (!view) continue;
    validatePackedView(view, ['uint32'], 'Quantile LISA status');
    if (view.length !== 1) throw new Error('Quantile LISA status must be scalar');
  }
  validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
}
