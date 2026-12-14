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
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUSpatialLag} from '../spatial-weights/gpu-spatial-lag';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import {validateWeightsOverflowEvidence} from '../spatial-weights/spatial-weights-loss';
import {snapshotWeightsDescription} from '../spatial-weights/weights-construction-snapshot';
import {getSyntheticControlNodes} from './synthetic-control-kernels';
import {getDifferenceInDifferencesNodes} from './difference-in-differences-kernels';
import {
  GPU_SPATIAL_CAUSAL_LIMITS,
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE,
  SPATIAL_SYNTHETIC_CONTROL_INFERENCE,
  validateSpatialCausalPanel,
  validateSpatialSyntheticControlOptions,
  type SpatialCausalPanelOptions,
  type SpatialSyntheticControlOptions
} from './spatial-causal-parameters';

export type GPUSpatialSyntheticControlOutput = {
  /** Observed fit's weights in unit order, including zero at treatedUnitRow. */
  weights: GraphDataView<'float32'>;
  counterfactual: GraphDataView<'float32'>;
  effects: GraphDataView<'float32'>;
  /** Unit order, two components [pre-treatment RMSPE, post-treatment RMSPE]. */
  fitErrors: GraphDataView<'float32x2'>;
  /** Unit order, bounded score postRMSPE / (preRMSPE + postRMSPE). Both zero gives zero. */
  placeboStatistics: GraphDataView<'float32'>;
  /** One inclusive tail probability, NaN while any assignment is unresolved. */
  pValue: GraphDataView<'float32'>;
  /** Unit order, 1 for a finite fit (including provisional fits), 0 for an invalid fit. */
  validity: GraphDataView<'uint32'>;
  /** Iteration status describes the observed fit. Complete certifies the full placebo ranking. */
  status: Required<GPUCompletenessStatusPort & GPUIterationStatusPort> &
    Required<Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>>;
};

export type GPUSpatialDifferenceInDifferencesOutput = {
  /** Exposure in unit order, using the weights as supplied. */
  exposure: GraphDataView<'float32'>;
  /** Three rows [baseline trend, direct effect, spillover slope]. */
  coefficients: GraphDataView<'float32'>;
  /** CR1 standard errors in coefficient order. NaN when uncertainty cannot be estimated. */
  standardErrors: GraphDataView<'float32'>;
  /** One scalar, 1 when coefficients are usable. */
  validity: GraphDataView<'uint32'>;
  /** Number of occupied clusters. Reference degrees of freedom are clusterCount - 1. */
  clusterCount: GraphDataView<'uint32'>;
  /** Complete certifies both finite coefficients and finite CR1 standard errors. */
  status: Required<GPUCompletenessStatusPort & GPUInvalidStatusPort> & {
    inputIncomplete: GraphDataView<'uint32'>;
  };
};

type PanelViews = {
  id?: string;
  /** Unit-major complete panel, with equally weighted periods within each window. */
  outcomes: GraphDataView<'float32'>;
  /** One float32 row written with the parameter packer for the selected method. */
  parameters: GraphDataView<'float32'>;
};

export type GPUSpatialSyntheticControlFitProps = PanelViews &
  SpatialSyntheticControlOptions & {
    method?: 'synthetic-control';
    output: GPUSpatialSyntheticControlOutput;
  };

export type GPUSpatialDifferenceInDifferencesProps = PanelViews &
  SpatialCausalPanelOptions & {
    method: 'difference-in-differences';
    /** One 0 or 1 per unit. Treatment switches on at the intervention for units labelled 1. */
    treatment: GraphDataView<'uint32'>;
    /** One cluster label per unit in [0, unitCount). Labels may be sparse. */
    clusterIds: GraphDataView<'uint32'>;
    /** Complete square CSR, with no self edges and finite nonnegative weights. */
    spatialWeights: GPUSpatialWeights & {
      status?: NonNullable<GPUSpatialWeights['status']> & {
        inputIncomplete?: GraphDataView<'uint32'>;
      };
    };
    output: GPUSpatialDifferenceInDifferencesOutput;
  };

export type GPUSpatialSyntheticControlProps =
  | GPUSpatialSyntheticControlFitProps
  | GPUSpatialDifferenceInDifferencesProps;

export const SYNTHETIC_STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'unresolvedCount'
] as const;

export const DIFFERENCE_STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete'] as const;

/**
 * Reference-tier spatial causal estimation for a small complete panel with a common intervention.
 * The method, panel shape, boundary, observed assignment, iteration budget and views are compile-time.
 * Outcomes, parameters and the DiD treatment, cluster IDs and weights are per-frame contents.
 * The `inference` metadata describes identification and how to interpret the uncertainty outputs.
 */
export class GPUSpatialSyntheticControl implements GPUCommandNodeProducer {
  static readonly limits = GPU_SPATIAL_CAUSAL_LIMITS;
  readonly id: string;
  readonly props: GPUSpatialSyntheticControlProps;
  readonly inference:
    | typeof SPATIAL_SYNTHETIC_CONTROL_INFERENCE
    | typeof SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly lag?: GPUSpatialLag;
  private readonly inputs: Record<string, GraphDataView | undefined>;
  private readonly outputs: Record<string, GraphDataView>;

  constructor(input: GPUSpatialSyntheticControlProps) {
    const method = input.method;
    this.id =
      input.id ??
      (method === 'difference-in-differences'
        ? 'spatial-difference-in-differences'
        : 'spatial-synthetic-control');
    const {id} = this;
    validateRequirement(
      id,
      method === undefined ||
        method === 'synthetic-control' ||
        method === 'difference-in-differences',
      "method must be 'synthetic-control' or 'difference-in-differences'"
    );

    if (method === 'difference-in-differences') {
      const captured = captureConstructionFields(input, [
        'unitCount',
        'periodCount',
        'preTreatmentPeriodCount',
        'outcomes',
        'parameters',
        'treatment',
        'clusterIds',
        'spatialWeights',
        'output'
      ]);
      validateRequirement(id, captured.output != null, 'output must be a caller-owned view map');
      validateRequirement(
        id,
        captured.spatialWeights != null,
        'spatialWeights must be a packed square CSR port'
      );
      const output = captureConstructionFields(captured.output, [
        'exposure',
        'coefficients',
        'standardErrors',
        'validity',
        'clusterCount',
        'status'
      ]);
      validateRequirement(
        id,
        output.status != null,
        'output.status must be a map of uint32 scalar views'
      );
      const status = captureWritableStatusFields(id, output.status, DIFFERENCE_STATUS_FIELDS);
      const spatialWeights = snapshotWeightsDescription(captured.spatialWeights);
      validateRequirement(
        id,
        !('chunks' in spatialWeights),
        'spatialWeights must be a single packed square CSR port'
      );
      const props = Object.freeze({
        ...captured,
        id,
        method: 'difference-in-differences' as const,
        spatialWeights,
        output: Object.freeze({...output, status})
      });
      this.props = props;
      this.inference = SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE;
      this.maximumIterations = 0;
      // The whole, unnormalized lag emits a uint32 conversion and a two-node segmented sum.
      // Allow the status check, fit, publish and optional exposure suppression in addition.
      this.estimatedCommandNodeCount = 7;
      validateSpatialCausalPanel(id, props, false);
      validateRequirement(
        id,
        spatialWeights.neighbors != null,
        'spatialWeights.neighbors must be a packed uint32 view'
      );
      validateCapacity(
        id,
        'spatialWeights.neighbors length',
        spatialWeights.neighbors.length,
        1,
        props.unitCount * (props.unitCount - 1)
      );
      validatePort(
        id,
        'spatialWeights.offsets',
        spatialWeights.offsets,
        'uint32',
        props.unitCount + 1
      );
      validatePort(id, 'treatment', props.treatment, 'uint32', props.unitCount);
      validatePort(id, 'clusterIds', props.clusterIds, 'uint32', props.unitCount);
      validatePort(id, 'output.exposure', output.exposure, 'float32', props.unitCount);
      validatePort(id, 'output.coefficients', output.coefficients, 'float32', 3);
      validatePort(id, 'output.standardErrors', output.standardErrors, 'float32', 3);
      validatePort(id, 'output.validity', output.validity, 'uint32', 1);
      validatePort(id, 'output.clusterCount', output.clusterCount, 'uint32', 1);
      for (const name of DIFFERENCE_STATUS_FIELDS) {
        validatePort(id, `output.status.${name}`, status[name], 'uint32', 1);
      }
      for (const [name, view] of Object.entries(spatialWeights.status ?? {})) {
        if (view) validatePort(id, `spatialWeights.status.${name}`, view, 'uint32', 1);
      }
      validateWeightsOverflowEvidence(id, spatialWeights);
      this.lag = new GPUSpatialLag({
        id: `${id}-exposure`,
        values: props.treatment,
        weights: {...spatialWeights, status: undefined},
        output: output.exposure
      });
      this.inputs = {
        outcomes: props.outcomes,
        parameters: props.parameters,
        treatment: props.treatment,
        clusterIds: props.clusterIds,
        offsets: spatialWeights.offsets,
        neighbors: spatialWeights.neighbors,
        spatialWeights: spatialWeights.weights,
        distances: spatialWeights.distances,
        ...Object.fromEntries(
          Object.entries(spatialWeights.status ?? {}).map(([name, view]) => [
            `spatialWeights.status.${name}`,
            view
          ])
        )
      };
      const {status: nestedStatus, ...views} = props.output;
      this.outputs = {...views, ...nestedStatus};
    } else {
      const captured = captureConstructionFields(input, [
        'unitCount',
        'periodCount',
        'preTreatmentPeriodCount',
        'treatedUnitRow',
        'maximumIterations',
        'outcomes',
        'parameters',
        'output'
      ]);
      validateRequirement(id, captured.output != null, 'output must be a caller-owned view map');
      const output = captureConstructionFields(captured.output, [
        'weights',
        'counterfactual',
        'effects',
        'fitErrors',
        'placeboStatistics',
        'pValue',
        'validity',
        'status'
      ]);
      validateRequirement(
        id,
        output.status != null,
        'output.status must be a map of uint32 scalar views'
      );
      const status = captureWritableStatusFields(id, output.status, SYNTHETIC_STATUS_FIELDS);
      const props = Object.freeze({
        ...captured,
        id,
        method: 'synthetic-control' as const,
        output: Object.freeze({...output, status})
      });
      this.props = props;
      this.inference = SPATIAL_SYNTHETIC_CONTROL_INFERENCE;
      this.maximumIterations = validateSpatialSyntheticControlOptions(id, props);
      this.estimatedCommandNodeCount = 2 * this.maximumIterations + 4;
      validatePort(id, 'output.weights', output.weights, 'float32', props.unitCount);
      validatePort(
        id,
        'output.counterfactual',
        output.counterfactual,
        'float32',
        props.periodCount
      );
      validatePort(id, 'output.effects', output.effects, 'float32', props.periodCount);
      validatePort(id, 'output.fitErrors', output.fitErrors, 'float32x2', props.unitCount);
      validatePort(
        id,
        'output.placeboStatistics',
        output.placeboStatistics,
        'float32',
        props.unitCount
      );
      validatePort(id, 'output.pValue', output.pValue, 'float32', 1);
      validatePort(id, 'output.validity', output.validity, 'uint32', props.unitCount);
      for (const name of SYNTHETIC_STATUS_FIELDS) {
        validatePort(id, `output.status.${name}`, status[name], 'uint32', 1);
      }
      this.inputs = {outcomes: props.outcomes, parameters: props.parameters};
      const {status: nestedStatus, ...views} = props.output;
      this.outputs = {...views, ...nestedStatus};
    }
    const props = this.props;
    validatePort(id, 'outcomes', props.outcomes, 'float32', props.unitCount * props.periodCount);
    validatePort(id, 'parameters', props.parameters, 'float32', 1);
    const destinations = Object.values(this.outputs);
    validateRequirement(
      id,
      new Set(destinations.map(getGraphViewBufferIdentity)).size === destinations.length,
      'output views must use distinct buffers'
    );
    validateGraphOutputsDisjointFromInputs(id, this.outputs, this.inputs);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.inputs),
      ...Object.values(this.outputs)
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {...this.inputs, ...this.outputs});
    const {props} = this;
    if (props.method === 'difference-in-differences') {
      return getDifferenceInDifferencesNodes(graph, this.id, props, this.lag!);
    }
    return getSyntheticControlNodes(graph, this.id, props, this.maximumIterations);
  }
}

function validatePort<Format extends 'float32' | 'float32x2' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView,
  format: Format,
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
}
