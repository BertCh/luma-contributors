// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFloat32ValuesNodes,
  validateFloat32OrUint32Values,
  type GPUFloat32OrUint32Values
} from '../spatial-weights/float32-values';
import {validateSpatialStatisticsBindings} from '../spatial-weights/spatial-statistics-bindings';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createSpatialStatisticsRowNode} from '../spatial-weights/spatial-statistics-row-dispatch';
import {SPATIAL_AUTOCORRELATION_FLOAT_WGSL} from '../spatial-autocorrelation/spatial-autocorrelation-kernels';
import {
  type GPUSpatialWeights,
  getGPUSpatialWeightsNeighborLoopWGSL
} from '../spatial-weights/spatial-weights';
import {
  getGPUSpatialWeightsChunkDispatches,
  getGPUSpatialWeightsLossViews,
  getGPUSpatialWeightsOrChunksViews,
  validateGPUSpatialWeightsOrChunks,
  type GPUChunkedSpatialWeights
} from '../spatial-weights/gpu-chunked-spatial-weights';

const OPERATION = 'GPUSpatialEmpiricalBayesRates';
/** WebGPU core limit of storage buffers per shader stage. */
const MAXIMUM_STORAGE_BUFFERS = 8;

/** Caller-owned outputs of {@link GPUSpatialEmpiricalBayesRates}; at least one must be given. */
export type GPUSpatialEmpiricalBayesRatesOutput = {
  /** Optional caller-owned spatial rate per row (esda `Spatial_Rate.r`), NaN for excluded rows. */
  spatialRates?: GraphDataView<'float32'>;
  /** Optional caller-owned spatial empirical-Bayes rate per row (esda `Spatial_Empirical_Bayes.r`), NaN if excluded. */
  smoothedRates?: GraphDataView<'float32'>;
  /** Optional caller-owned local prior mean per row (the neighborhood pooled rate), NaN if excluded. */
  priorMeans?: GraphDataView<'float32'>;
  /** Optional caller-owned local prior variance per row, after clamping at zero, NaN if excluded. */
  priorVariances?: GraphDataView<'float32'>;
};

/**
 * Properties for {@link GPUSpatialEmpiricalBayesRates}.
 *
 * Per-frame (no rebuild or recompile): the contents of `events`, `populations`, `mask` and
 * `weights`. Compile-time: the row count, the input formats and which outputs exist.
 */
export type GPUSpatialEmpiricalBayesRatesProps = {
  /** Prefix for generated node IDs. Defaults to `'spatial-empirical-bayes-rates'`. */
  id?: string;
  /**
   * Event counts `e`, one per row, `float32` or `uint32` (converted to f32, exact below 2^24).
   */
  events: GPUFloat32OrUint32Values;
  /**
   * Populations at risk `b`, one per row, `float32` or `uint32`. Rows with `b <= 0` or a non-finite
   * value are excluded.
   */
  populations: GPUFloat32OrUint32Values;
  /**
   * Square self-join spatial weights. Only the neighbor structure is used (esda's binary
   * transform): every active slot (positive weight, another row: the neighbor rule shared by the
   * spatial statistics) counts once whatever the size of its weight. A zero-weight slot is not a
   * neighbor. Chunked weights run one dispatch per row chunk into the same output order.
   */
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  /** Optional row selection: nonzero includes the row, both as a focus row and as a neighbor. */
  mask?: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUSpatialEmpiricalBayesRatesOutput;
};

/**
 * Spatial (neighborhood-pooled) rate smoothing, matching PySAL esda 2.10 `smoothing.Spatial_Rate`
 * and `smoothing.Spatial_Empirical_Bayes`.
 *
 * For each included focus row `i`, the neighborhood is `i` itself plus its active neighbors (slots
 * with positive weight to another row, the shared neighbor rule) that are included (mask nonzero,
 * finite nonnegative `e`, finite `b > 0`). Weights are used as binary structure (esda sets
 * `w.transform = 'b'`). With `E = sum e`, `B = sum b` and `n` members:
 * - Spatial rate: `r_i = E / B`, exactly `Spatial_Rate.r` (`(e_i + lag e) / (b_i + lag b)`).
 * - Local prior mean `m = E / B`, local variance `s2 = sum b_j (e_j / b_j - m)^2 / B`,
 *   `a = s2 - m / (B / n)`, clamped at zero.
 * - Smoothed rate: `w = a / (a + m / b_i)`, `r_i = w e_i / b_i + (1 - w) m`.
 *
 * Clamping differs from the global estimator by design of esda: esda 2.10.0
 * `Spatial_Empirical_Bayes` itself sets `r_var[r_var < 0] = 0` (verified in its source), so the
 * clamp here is esda parity and needs no option, whereas esda's global `Empirical_Bayes` does not
 * clamp (see `GPUEmpiricalBayesRates` `clampPriorVariance`). A neighborhood with `a = 0`
 * and `m = 0` yields `w = 0` here where esda divides 0 by 0.
 *
 * Verified against esda 2.10.0 source and values (lat2W 6x6 queen fixture, max relative error
 * under 2e-4 in float32). Deviations from esda: rows excluded by the mask or by a non-positive
 * population are skipped as neighbors instead of raising; a neighborhood with all-zero events gives
 * `0 / 0 = NaN` in esda and gives `r_i = 0` here (`w = 0`); a neighbor ID equal to the focus row is
 * skipped, whereas esda would count it twice; a slot stored with weight 0 is not a neighbor,
 * whereas esda's binary transform would set it to 1. Isolates smooth to their own raw rate.
 *
 * Each row is reduced by one invocation over its ascending neighbor slots, so results are bitwise
 * reproducible. Neighbor IDs equal to the focus row are skipped (self is always included once).
 */
export class GPUSpatialEmpiricalBayesRates implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props;

  constructor(inputProps: GPUSpatialEmpiricalBayesRatesProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'events',
      'populations',
      'weights',
      'mask',
      'output'
    ]);
    const props = Object.freeze({
      ...captured,
      weights: snapshotWeightsPort(captured.weights),
      output: captureConstructionFields(captured.output, [
        'spatialRates',
        'smoothedRates',
        'priorMeans',
        'priorVariances'
      ])
    });
    const id = props.id ?? 'spatial-empirical-bayes-rates';
    this.id = id;
    this.props = props;
    const rows = validateFloat32OrUint32Values(props.events, `${id} events`);
    if (rows < 1) {
      throw new Error(`${id} events must hold at least one row`);
    }
    if (validateFloat32OrUint32Values(props.populations, `${id} populations`) !== rows) {
      throw new Error(`${id} populations length must equal the events length`);
    }
    if (validateGPUSpatialWeightsOrChunks(id, props.weights) !== rows) {
      throw new Error(`${id} weights row count must equal the events length`);
    }
    if (props.mask) {
      validateAnalysisIndexView(props.mask, `${id} mask`);
      if (props.mask.length !== rows) {
        throw new Error(`${id} mask length must equal the events length`);
      }
    }
    validateDisjointWritableViews(id, props.output);
    const outputs = this._getOutputs();
    for (const [name, view] of outputs) {
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      if (view.length !== rows) {
        throw new Error(`${id} output.${name} length must equal the events length`);
      }
    }
    if (outputs.length === 0) {
      throw new Error(`${id} requests no output`);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      outputs.map(([, view]) => view),
      [
        props.events,
        props.populations,
        props.mask,
        ...getGPUSpatialWeightsOrChunksViews(props.weights)
      ]
    );
  }

  /** Returns the smoothing node. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateSpatialStatisticsBindings(graph, id, props, {
      'row conversions': props.events.length * 4
    });
    const {weights, mask} = props;
    const outputs = this._getOutputs();
    validateGraphViewsBelongToGraph(id, graph, [
      props.events,
      props.populations,
      mask,
      ...getGPUSpatialWeightsOrChunksViews(weights),
      ...outputs.map(([, view]) => view)
    ]);
    const eventValues = createFloat32ValuesNodes(graph, `${id}-events`, props.events);
    const populationValues = createFloat32ValuesNodes(
      graph,
      `${id}-populations`,
      props.populations
    );
    const events = eventValues.view;
    const populations = populationValues.view;
    const rows = events.length;
    const maskBinding: WGSLKernelBinding[] = mask
      ? [{name: 'mask', view: mask, type: 'u32', access: 'read'}]
      : [];
    const includedWGSL = (row: string) =>
      `(${mask ? `mask[maskOffset + ${row}] != 0u && ` : ''}isFiniteFloat(events[eventsOffset + ${row}]) && events[eventsOffset + ${row}] >= 0.0 && isFiniteFloat(populations[populationsOffset + ${row}]) && populations[populationsOffset + ${row}] > 0.0)`;
    const outputBindings: WGSLKernelBinding[] = outputs.map(([name, view]) => ({
      name,
      view,
      type: 'f32',
      access: 'read_write'
    }));
    const expressions: Record<string, string> = {
      spatialRates: 'spatialRate',
      smoothedRates: 'smoothed',
      priorMeans: 'priorMean',
      priorVariances: 'priorVariance'
    };
    const writeOutputs = (
      chunk: readonly WGSLKernelBinding[],
      valueFor: (name: string) => string
    ) => chunk.map(({name}) => `${name}[${name}Offset + index] = ${valueFor(name)};`).join('\n  ');
    // Five inputs, an optional mask and the outputs must fit the 8 storage buffers per stage of
    // core WebGPU devices. Requesting all four outputs takes two kernels that each recompute the
    // neighborhood sums and write a share of the outputs.
    const outputsPerKernel = MAXIMUM_STORAGE_BUFFERS - 5 - maskBinding.length;
    const outputChunks: WGSLKernelBinding[][] = [];
    for (let first = 0; first < outputBindings.length; first += outputsPerKernel) {
      outputChunks.push(outputBindings.slice(first, first + outputsPerKernel));
    }
    if (outputChunks.length === 0) {
      outputChunks.push([]);
    }
    const dispatches = getGPUSpatialWeightsChunkDispatches(weights);
    const smoothNodes = dispatches.flatMap(dispatch => {
      // The shared active-slot loop: positive weight, another row, included.
      const getNeighborLoopWGSL = (action: string) =>
        getGPUSpatialWeightsNeighborLoopWGSL(
          includedWGSL('neighbor'),
          action,
          'index',
          'WEIGHTS_ROW_START'
        );
      return outputChunks.map((chunk, chunkIndex) =>
        createSpatialStatisticsRowNode<Parameters>(graph, {
          rowBase: dispatch.rowStart,
          id: `${outputChunks.length > 1 ? `${id}-smooth-${chunkIndex}` : `${id}-smooth`}${dispatch.idSuffix}`,
          operation: OPERATION,
          variant: 'smooth',
          bindings: [
            {name: 'offsets', view: dispatch.weights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: dispatch.weights.neighbors, type: 'u32', access: 'read'},
            {name: 'weights', view: dispatch.weights.weights, type: 'f32', access: 'read'},
            {name: 'events', view: events, type: 'f32', access: 'read'},
            {name: 'populations', view: populations, type: 'f32', access: 'read'},
            ...maskBinding,
            ...chunk
          ],
          invocationCount: dispatch.rowCount,
          declarations: `const ROWS: u32 = ${rows}u;
${SPATIAL_AUTOCORRELATION_FLOAT_WGSL}`,
          body: `let nan = getQuietNaN(index);
  if (!${includedWGSL('index')}) {
    ${writeOutputs(chunk, () => 'nan')}
    return;
  }
  var eventSum = events[eventsOffset + index];
  var populationSum = populations[populationsOffset + index];
  var count = 1u;
  ${getNeighborLoopWGSL(`eventSum += events[eventsOffset + neighbor];
      populationSum += populations[populationsOffset + neighbor];
      count++;`)}
  let priorMean = eventSum / populationSum;
  let ownDeviation = events[eventsOffset + index] / populations[populationsOffset + index] - priorMean;
  var deviationSum = populations[populationsOffset + index] * ownDeviation * ownDeviation;
  ${getNeighborLoopWGSL(`let b = populations[populationsOffset + neighbor];
      let deviation = events[eventsOffset + neighbor] / b - priorMean;
      deviationSum += b * deviation * deviation;`)}
  let spatialRate = priorMean;
  let priorVariance = max(deviationSum / populationSum - priorMean / (divideBySpatialCount(populationSum, count)), 0.0);
  let ownPopulation = populations[populationsOffset + index];
  let ownRate = events[eventsOffset + index] / ownPopulation;
  let denominator = priorVariance + priorMean / ownPopulation;
  let weight = select(0.0, priorVariance / denominator, denominator > 0.0);
  let smoothed = weight * ownRate + (1.0 - weight) * priorMean;
  ${writeOutputs(chunk, name => expressions[name])}`
        })
      );
    });
    // A truncated neighborhood cannot support either pooled moments or smoothed rates.
    // Suppress all dependent outputs for outer and chunk-local loss flags alike.
    const incompleteNodes = getGPUSpatialWeightsLossViews(weights).map((loss, lossIndex) =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-incomplete-${lossIndex}`,
        operation: OPERATION,
        variant: 'incomplete-input',
        bindings: [{name: 'loss', view: loss, type: 'u32', access: 'read'}, ...outputBindings],
        invocationCount: rows,
        declarations: SPATIAL_AUTOCORRELATION_FLOAT_WGSL,
        body: `if (loss[lossOffset] != 0u) {
  ${writeOutputs(outputBindings, () => 'getQuietNaN(index)')}
}`
      })
    );
    return [...eventValues.nodes, ...populationValues.nodes, ...smoothNodes, ...incompleteNodes];
  }

  private _getOutputs(): [string, GraphDataView<'float32'>][] {
    const {output} = this.props;
    const outputs: [string, GraphDataView<'float32'> | undefined][] = [
      ['spatialRates', output.spatialRates],
      ['smoothedRates', output.smoothedRates],
      ['priorMeans', output.priorMeans],
      ['priorVariances', output.priorVariances]
    ];
    return outputs.filter(
      (entry): entry is [string, GraphDataView<'float32'>] => entry[1] !== undefined
    );
  }
}
