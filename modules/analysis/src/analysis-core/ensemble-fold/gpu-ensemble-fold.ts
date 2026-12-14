// luma.gl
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
  GPUIterationStatusPort
} from '../contracts/status';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../kernels/gpu-contributor-utils';
import {getEnsembleFoldNodes} from './ensemble-fold-kernels';
import {
  MAXIMUM_PACKED_WORD_COUNT,
  MAXIMUM_PERCENTILE_COUNT,
  resolveEnsembleFoldConfiguration,
  type GPUEnsembleFoldConfiguration
} from './ensemble-fold-parameters';

/** Imported caller-owned persistent state. All views are packed uint32. */
export type GPUEnsembleFoldState = {
  /** Seven words per cell. Pass through unchanged between the three phases. */
  readonly moments: GraphDataView<'uint32'>;
  /** Bin counts at cell * binCount + bin. */
  readonly histogram: GraphDataView<'uint32'>;
  /** Counts at cell * thresholdCount + threshold. Present exactly when thresholds are configured. */
  readonly exceedanceCounts?: GraphDataView<'uint32'>;
  /** Three control words. Pass through unchanged between the three phases. */
  readonly control: GraphDataView<'uint32'>;
  /** Reset-owned snapshot. Uses a different buffer from the state written by fold. */
  readonly parameters: GraphDataView<'uint32'>;
};

/** Every status is one uint32 row and is overwritten by finalize. */
export type GPUEnsembleFoldStatus = Required<
  Pick<GPUIterationStatusPort, 'iterationCount' | 'iterationLimitReached'> &
    GPUCompletenessStatusPort &
    GPUApproximationStatusPort
>;

/** Caller-owned finalize destinations. Missing float results are quiet NaNs. */
export type GPUEnsembleFoldOutput = {
  /** Finite, unmasked observations, regardless of histogram or moment coverage. */
  readonly validCount: GraphDataView<'uint32'>;
  /** One wherever validCount is nonzero. Moment and percentile coverage are independent. */
  readonly validity: GraphDataView<'uint32'>;
  readonly minimum: GraphDataView<'float32'>;
  readonly maximum: GraphDataView<'float32'>;
  /** Mean of the valid observations. NaN when any observation lies outside moment coverage. */
  readonly mean: GraphDataView<'float32'>;
  /** Population variance with divisor validCount and the same coverage as mean. */
  readonly variance: GraphDataView<'float32'>;
  readonly standardDeviation: GraphDataView<'float32'>;
  /** Threshold-major maps. Required when thresholdCount is positive and absent when zero. */
  readonly exceedanceProbability?: GraphDataView<'float32'>;
  /** Query-major maps. Cells with incomplete histogram coverage publish NaN. */
  readonly percentiles?: GraphDataView<'float32'>;
  /**
   * iterationCount counts accepted scenarios, including all-nodata scenarios. iterationLimitReached
   * marks an attempted fold past the budget. complete requires full moment and histogram coverage
   * and decodable percentile words. approximation records the fixed-point and histogram error.
   */
  readonly status: GPUEnsembleFoldStatus;
};

type CommonProps = {
  readonly id?: string;
  readonly configuration: GPUEnsembleFoldConfiguration;
  readonly state: GPUEnsembleFoldState;
};

export type EnsembleFoldPhase =
  | {
      readonly phase: 'reset';
      /** Same-shape settings from getGPUEnsembleFoldParameterValues, snapshotted by reset. */
      readonly parameters: GraphDataView<'uint32'>;
    }
  | {
      readonly phase: 'fold';
      /** Aligned physical values. For rasters, apply scale and offset after testing raw nodata. */
      readonly values: GraphDataView<'float32'>;
      /** Nonzero keeps the cell. For rasters, keep only valid cells that pass the raw nodata check. */
      readonly mask?: GraphDataView<'uint32'>;
    }
  | {
      readonly phase: 'finalize';
      /** Replayable uint32 percentile parameters from getGPUEnsembleFoldPercentileValues. */
      readonly percentileParameters?: GraphDataView<'uint32'>;
      readonly output: GPUEnsembleFoldOutput;
    };

/** One reset, one replayable scenario fold, or one read-only finalize of a persistent ensemble. */
export type GPUEnsembleFoldProps = CommonProps & EnsembleFoldPhase;

type PortFormat = 'uint32' | 'float32';

const STATUS_FIELDS = [
  'iterationCount',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;
const STATE_FIELDS = ['moments', 'histogram', 'exceedanceCounts', 'control', 'parameters'] as const;
const OUTPUT_FIELDS = [
  'validCount',
  'validity',
  'minimum',
  'maximum',
  'mean',
  'variance',
  'standardDeviation',
  'exceedanceProbability',
  'percentiles',
  'status'
] as const;

/**
 * Accumulates one aligned scenario column or raster at a time with O(cells × (bins + thresholds))
 * persistent storage. Use graph.add() once per phase. Submit reset before the first fold, replay
 * fold once per scenario, and run or replay finalize whenever results are needed. The caller
 * imports the same physical state into the phase graphs and orders submissions on one queue.
 * Reuse the same shape across phases. Update the numeric settings buffer and submit reset to
 * start a different ensemble on the same graphs. Raster views keep their input affine and order.
 *
 * Compile-time: phase, configuration, view layouts, mask presence and percentile query count.
 * Per-frame: fold values/mask, reset settings, percentile parameter words and state contents.
 *
 * All finite, unmasked values contribute to counts, extrema and strict exceedances. Probability
 * divides by the accepted scenario count. A value outside the histogram or the independent moment
 * range clears complete and makes the affected cell's respective percentile or moment results NaN.
 * All-missing cells have validity zero and NaN float outputs.
 *
 * Signed integer sums and squared sums of rounded, origin-centered samples are exact and
 * order-independent. Mean and population standard deviation have quantization error at most
 * 0.51 moment units, plus float32 publication error. If σ is the exact population standard
 * deviation and δ is 0.51 moment units, variance error is at most 2σδ + δ² plus float32 output
 * rounding. Percentiles interpolate adjacent order-statistic estimates and are within one
 * nominal bin width of the linear sample percentile when the histogram covers every observation.
 */
export class GPUEnsembleFold implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: ReturnType<typeof resolveEnsembleFoldConfiguration>;
  private readonly state: GPUEnsembleFoldState;
  private readonly phase: EnsembleFoldPhase;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUEnsembleFoldProps) {
    const {id, configuration, state} = captureConstructionFields(props, [
      'id',
      'configuration',
      'state'
    ]);
    this.id = id ?? 'ensemble-fold';
    this.configuration = resolveEnsembleFoldConfiguration(this.id, configuration);
    validateRequirement(this.id, Boolean(state), 'state must supply the imported state views');
    this.state = captureConstructionFields(state, STATE_FIELDS);
    const {lengths, cellCount, thresholdCount} = this.configuration;
    const hasThresholds = thresholdCount > 0;
    const stateViews = {
      'state.moments': this.state.moments,
      'state.histogram': this.state.histogram,
      'state.exceedanceCounts': this.state.exceedanceCounts,
      'state.control': this.state.control,
      'state.parameters': this.state.parameters
    };
    validateRequirement(
      this.id,
      Boolean(this.state.exceedanceCounts) === hasThresholds,
      'state.exceedanceCounts must be present exactly when configuration.thresholdCount is positive'
    );
    for (const key of STATE_FIELDS) {
      const view = this.state[key];
      if (key === 'exceedanceCounts' && !view) continue;
      this.validateView(`state.${key}`, view, 'uint32', lengths[key]);
      validateRequirement(this.id, !view.buffer.transient, `state.${key} must be an imported view`);
    }
    validateDisjointWritableViews(this.id, stateViews, {strictAlignedBindings: true});

    let views: Record<string, GraphDataView | undefined> = stateViews;
    switch (props.phase) {
      case 'fold': {
        const input = captureConstructionFields(props, ['values', 'mask']);
        this.validateView('values', input.values, 'float32', cellCount);
        if (input.mask) this.validateView('mask', input.mask, 'uint32', cellCount);
        const inputViews = {values: input.values, mask: input.mask};
        validateGraphOutputsDisjointFromInputs(this.id, stateViews, inputViews);
        const {'state.parameters': stateParameters, ...writableStateViews} = stateViews;
        validateWritableBuffersDisjointFromReadOnly(this.id, writableStateViews, {
          'state.parameters': stateParameters
        });
        views = {...views, ...inputViews};
        this.phase = {phase: 'fold', ...input};
        this.estimatedCommandNodeCount = 2;
        break;
      }
      case 'finalize': {
        const {percentileParameters, output} = captureConstructionFields(props, [
          'percentileParameters',
          'output'
        ]);
        validateRequirement(
          this.id,
          Boolean(output),
          'output must supply the finalize destinations'
        );
        const selected = captureConstructionFields(output, OUTPUT_FIELDS);
        validateRequirement(
          this.id,
          Boolean(selected.status),
          'output.status must supply all four status views'
        );
        validateStatusFields(
          this.id,
          selected.status,
          STATUS_FIELDS,
          key =>
            `output.status.${String(key)} has no writer; expected one of ${STATUS_FIELDS.join(', ')}`
        );
        const status = captureConstructionFields(selected.status, STATUS_FIELDS);
        validateRequirement(
          this.id,
          Boolean(selected.exceedanceProbability) === hasThresholds,
          'output.exceedanceProbability must be present exactly when configuration.thresholdCount is positive'
        );
        validateRequirement(
          this.id,
          Boolean(selected.percentiles) === Boolean(percentileParameters),
          'output.percentiles and percentileParameters must be supplied together'
        );
        if (percentileParameters) {
          validateSinglePackedView(
            percentileParameters,
            ['uint32'],
            `${this.id} percentileParameters`
          );
          validateCapacity(
            this.id,
            'percentileParameters.length',
            percentileParameters.length,
            1,
            MAXIMUM_PERCENTILE_COUNT
          );
          validateMaximumCount(
            this.id,
            'output.percentiles.length',
            cellCount * percentileParameters.length,
            MAXIMUM_PACKED_WORD_COUNT
          );
        }
        const outputViews: Record<string, GraphDataView | undefined> = {};
        for (const key of OUTPUT_FIELDS) {
          if (key === 'status') continue;
          const view = selected[key];
          if (key === 'exceedanceProbability' && !view) continue;
          if (key === 'percentiles' && !view) continue;
          const format = key === 'validCount' || key === 'validity' ? 'uint32' : 'float32';
          const length =
            key === 'exceedanceProbability'
              ? lengths.exceedanceCounts
              : key === 'percentiles'
                ? cellCount * (percentileParameters?.length ?? 0)
                : cellCount;
          this.validateView(`output.${key}`, view, format, length);
          outputViews[`output.${key}`] = view;
        }
        for (const key of STATUS_FIELDS) {
          this.validateView(`output.status.${key}`, status[key], 'uint32', 1);
          outputViews[`output.status.${key}`] = status[key];
        }
        validateDisjointWritableViews(this.id, outputViews, {strictAlignedBindings: true});
        validateGraphOutputsDisjointFromInputs(this.id, outputViews, {
          ...stateViews,
          percentileParameters
        });
        views = {...views, ...outputViews, percentileParameters};
        this.phase = {
          phase: 'finalize',
          percentileParameters,
          output: Object.freeze({...selected, status})
        };
        this.estimatedCommandNodeCount =
          3 +
          Number(Boolean(selected.exceedanceProbability)) +
          Number(Boolean(selected.percentiles));
        break;
      }
      case 'reset': {
        const {parameters} = captureConstructionFields(props, ['parameters']);
        this.validateView('parameters', parameters, 'uint32', lengths.parameters);
        validateGraphOutputsDisjointFromInputs(this.id, stateViews, {parameters});
        views = {...views, parameters};
        this.phase = {phase: 'reset', parameters};
        this.estimatedCommandNodeCount = 1;
        break;
      }
      default:
        validateRequirement(this.id, false, 'phase must be one of reset, fold, finalize');
    }
    this.views = views;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return getEnsembleFoldNodes(graph, this.id, this.configuration, this.state, this.phase);
  }

  private validateView(
    name: string,
    view: GraphDataView | undefined,
    format: PortFormat,
    length: number
  ): asserts view is GraphDataView<PortFormat> {
    // Check presence separately because validateSinglePackedView expects a typed graph view.
    validateRequirement(this.id, view !== undefined, `${name} must be one packed ${format} view`);
    validateSinglePackedView(view, [format], `${this.id} ${name}`);
    validateViewLength(this.id, name, view, length);
  }
}
