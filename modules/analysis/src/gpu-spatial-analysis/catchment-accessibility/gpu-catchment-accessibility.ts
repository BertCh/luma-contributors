// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSpatialAnalysisPackedKernelNodes,
  validateSpatialAnalysisPackedOutputAllocations
} from '../geographic-distribution/spatial-analysis-packed-kernel';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  createWeightsDescriptionSnapshots,
  snapshotWeightsDescription
} from '../spatial-weights/weights-construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getAccessibilityWeightsLossChecks,
  validateCatchmentViews,
  validateCatchmentStorage
} from './catchment-accessibility-validation';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  GET_NAN_WGSL,
  IS_FINITE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {SPATIAL_ANALYSIS_QUOTIENT_WGSL} from '../geographic-distribution/spatial-analysis-quotient';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type GPUSpatialWeights,
  validateGPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {assertCompatibleGPUSpatialContexts} from '../../analysis-core/contracts/spatial-context';
import {
  CATCHMENT_MAGNITUDE_WGSL,
  CATCHMENT_RATIO_WGSL,
  CATCHMENT_SELECTION_WGSL
} from './catchment-magnitude-wgsl';

const OPERATION = 'GPUCatchmentAccessibility';

/** Floating catchment method of {@link GPUCatchmentAccessibility}. */
export type GPUCatchmentMethod = '2sfca' | '3sfca';

/** Caller-owned outputs of {@link GPUCatchmentAccessibility}. */
export type GPUCatchmentAccessibilityOutput = {
  /** Accessibility `A_i` per demand location; NaN throughout after supplied loss on either weights table. */
  accessibility: GraphDataView<'float32'>;
  /**
   * Optional supply-to-demand ratio per facility: `R_j = S_j / sum_i (P_i w_ji)` for `'2sfca'`
   * and `R_j = S_j / sum_i (P_i w_ji^2 / T_i)` for `'3sfca'`. 0 when no demand is in range.
   * Float32 publication can yield signed infinity for a finite overflowing ratio. The score pass
   * retains its mantissa and exponent independently of this output.
   * NaN after facility-weights loss, or after demand-weights loss for 3SFCA.
   */
  ratios?: GraphDataView<'float32'>;
  /**
   * Optional count of facilities each demand location reaches: the slots of its demand-weights row
   * whose neighbor is a facility, whatever their weight. 0xffffffff means unknown after supplied
   * demand-weights loss; facility-weights loss alone does not invalidate this forward count.
   */
  reachableFacilities?: GraphDataView<'uint32'>;
  /**
   * Optional flag per demand location: 1 when its `demand` is finite, 0 when it is NaN or infinite
   * and was left out of every facility's ratio. The accessibility of a flagged row does not read
   * its own demand and remains valid. The same output as `GPUHuffTradeAreas`.
   */
  demandValidity?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUCatchmentAccessibility}.
 *
 * Compile-time: `method`, view lengths and which optional outputs exist. Per-frame: the contents of
 * `supply`, `demand` and both weights.
 */
export type GPUCatchmentAccessibilityProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'catchment-accessibility'`. */
  id?: string;
  /**
   * `'2sfca'` (Luo and Wang 2003) or `'3sfca'` (Wan, Zou and Sternberg 2012, which splits each
   * demand location's population over the facilities it can reach by selection weights).
   */
  method: GPUCatchmentMethod;
  /** Supply (beds, doctors, capacity) per facility, one row per facility. */
  supply: GraphDataView<'float32'>;
  /** Demand (population) per demand location, one row per demand location. */
  demand: GraphDataView<'float32'>;
  /**
   * Facility-to-demand weights: row `j` lists the demand locations `i` inside facility `j`'s
   * catchment, and `w_ji` is the distance-decay value `f(c_ji)` (1 for the classic binary
   * catchment, a kernel value otherwise). Producers such as `GPUNeighborSearch` write it. Its row
   * count is the facility count and its neighbor IDs index `demand`.
   */
  facilityWeights: GPUSpatialWeights;
  /**
   * Demand-to-facility weights: row `i` lists the facilities `j` that demand location `i` can
   * reach, with weight `w_ij`. Defaults to `facilityWeights`, which is correct when facilities and
   * demand locations are the same set of places and the weights are symmetric (a self-join
   * distance band or kernel, `w_ij = w_ji`). Supply a separate cross weights otherwise, for example
   * the transpose or a second `GPUNeighborSearch` from demand to facilities.
   */
  demandWeights?: GPUSpatialWeights;
  /**
   * Optional one-row completeness word of the costs behind both weights tables, for example the
   * `output.status.complete` of `GPUNetworkCostWeights` (fed by the cost matrix
   * `status.converged` and `costLimit`). A finite weights table cannot show a route the matrix
   * did not finish or a horizon below the catchment cutoff, so when this word is 0 the dependent
   * results are suppressed exactly like supplied weights loss: `accessibility` and `ratios` become
   * NaN and `reachableFacilities` 0xffffffff. `demandValidity` is unaffected (NET-101).
   */
  costsComplete?: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUCatchmentAccessibilityOutput;
};

/**
 * Two-step and three-step floating catchment area accessibility on any {@link GPUSpatialWeights}
 * (Euclidean kernel, network-cost kernel, binary band). This is the library's one floating
 * catchment kernel.
 *
 * With `w` the decay weights, facility supply `S_j` and demand `P_i`:
 * - `'2sfca'`: `R_j = S_j / sum_i P_i w_ji` over the demand in facility `j`'s row (0 when the sum is
 *   0), then `A_i = sum_j w_ij R_j` over the facilities in demand row `i`.
 * - `'3sfca'` (Wan, Zou and Sternberg 2012; PySAL `access` `three_stage_fca`): selection weights
 *   `G_ij = w_ij / T_i` with `T_i = sum_k w_ik` over demand row `i` (the demand weights), applied
 *   together with the decay. The ratio step reads facility row `j` (the facility weights):
 *   `R_j = S_j / sum_i P_i w_ji^2 / T_i`. The score step reads demand row `i`:
 *   `A_i = sum_j (w_ij^2 / T_i) R_j`. Both are `G_ij W_ij` only when the demand weights are the
 *   transpose of the facility weights. Demand locations with `T_i = 0` are skipped.
 *
 * Both methods conserve supply, `sum_i P_i A_i = sum_j S_j` over facilities with demand in range,
 * whenever the demand weights are the transpose of the facility weights, for any decay function.
 *
 * Each output row accumulates its neighbors in slot order in one invocation, so results are
 * deterministic and match a sequential CPU sum within f32 rounding. Neighbor IDs outside the
 * partner row space are skipped, and a non-finite demand or ratio (from a non-finite supply) is
 * missing: it adds nothing to a sum. The optional `demandValidity` output flags finite demand.
 *
 * Network costs: `GPUNetworkCostWeights` turns a network cost matrix into the facility weights and
 * their transpose, which is how the `catchment` option of `GPUNetworkAccessibility` runs.
 *
 * When both weights declare spatial contexts, they must be compatible.
 * Pass each producer's described outputWeights to retain its loss flags. Supplied nonzero
 * overflow/candidateOverflow, or zero status.complete, suppresses dependent float results with
 * NaN and forward counts with 0xffffffff. Completeness is read independently of candidate loss.
 * Demand validity still describes finite demand only. Clear negative loss flags and write nonzero
 * completeness once the input is whole to restore results on the next graph submission.
 *
 * Spatial context: this operator reads no positions, only the weights, so it has no
 * `spatialContext` prop. Distance units and the coordinate space (planar, or great-circle meters)
 * are those of the weights' producer (`GPUNeighborSearch`, a network cost kernel); the operator is
 * unit-free.
 */
export class GPUCatchmentAccessibility implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUCatchmentAccessibilityProps;
  /** Number of facilities. */
  readonly facilityCount: number;
  /** Number of demand locations. */
  readonly demandCount: number;

  constructor(props: GPUCatchmentAccessibilityProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'method',
      'supply',
      'demand',
      'facilityWeights',
      'demandWeights',
      'costsComplete',
      'output'
    ]);
    const weightSnapshots = createWeightsDescriptionSnapshots();
    const id = captured.id ?? 'catchment-accessibility';
    props = {
      ...captured,
      facilityWeights: snapshotWeightsDescription(captured.facilityWeights, weightSnapshots),
      demandWeights: captured.demandWeights
        ? snapshotWeightsDescription(captured.demandWeights, weightSnapshots)
        : undefined,
      output: captureConstructionFields(captured.output, [
        'accessibility',
        'ratios',
        'reachableFacilities',
        'demandValidity'
      ])
    };
    this.id = id;
    this.props = props;
    if (props.method !== '2sfca' && props.method !== '3sfca') {
      throw new Error(`${id} method must be '2sfca' or '3sfca'`);
    }
    this.facilityCount = validateGPUSpatialWeights(id, props.facilityWeights, 'facilityWeights');
    this.demandCount = props.demandWeights
      ? validateGPUSpatialWeights(id, props.demandWeights, 'demandWeights')
      : this.facilityCount;
    if (!props.demandWeights && props.supply.length !== props.demand.length) {
      throw new Error(`${id} needs demandWeights unless supply and demand have equal length`);
    }
    if (props.demandWeights?.spatialContext && props.facilityWeights?.spatialContext) {
      assertCompatibleGPUSpatialContexts(
        id,
        props.demandWeights.spatialContext,
        props.facilityWeights.spatialContext
      );
    }
    const {output} = props;
    for (const [name, view] of [
      ['supply', props.supply],
      ['demand', props.demand],
      ['output.accessibility', output.accessibility],
      ['output.ratios', output.ratios]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} ${name}`);
      }
    }
    if (output.reachableFacilities) {
      validateSinglePackedView(
        output.reachableFacilities,
        ['uint32'],
        `${id} output.reachableFacilities`
      );
    }
    if (props.supply.length !== this.facilityCount) {
      throw new Error(`${id} supply length must equal the facilityWeights row count`);
    }
    if (props.demand.length !== this.demandCount) {
      throw new Error(`${id} demand length must equal the demandWeights row count`);
    }
    if (output.accessibility.length !== this.demandCount) {
      throw new Error(`${id} output.accessibility length must equal the demand count`);
    }
    if (output.ratios && output.ratios.length !== this.facilityCount) {
      throw new Error(`${id} output.ratios length must equal the facility count`);
    }
    if (output.reachableFacilities && output.reachableFacilities.length !== this.demandCount) {
      throw new Error(`${id} output.reachableFacilities length must equal the demand count`);
    }
    if (props.costsComplete) {
      validateSinglePackedView(props.costsComplete, ['uint32'], `${id} costsComplete`);
      validateRequirement(
        id,
        props.costsComplete.length === 1,
        'costsComplete must contain exactly one row'
      );
    }
    if (output.demandValidity) {
      validateSinglePackedView(output.demandValidity, ['uint32'], `${id} output.demandValidity`);
      validateRequirement(
        id,
        output.demandValidity.length === this.demandCount,
        'output.demandValidity must have one row per demand location'
      );
    }
    const weightViews = getWeightViews(props);
    const inputs = {
      supply: props.supply,
      demand: props.demand,
      ...Object.fromEntries(weightViews.map((view, index) => [`weights.${index}`, view]))
    };
    const outputViews = {...output};
    const demandWeights = props.demandWeights ?? props.facilityWeights;
    const demandInputs = {
      offsets: demandWeights.offsets,
      neighbors: demandWeights.neighbors,
      weights: demandWeights.weights
    };
    validateCatchmentViews(id, inputs, outputViews, [
      {
        reads: {supply: props.supply},
        writes: {ratios: output.ratios}
      },
      {
        reads: demandInputs,
        writes: {accessibility: output.accessibility}
      },
      {
        reads: {offsets: demandWeights.offsets, neighbors: demandWeights.neighbors},
        writes: {reachableFacilities: output.reachableFacilities}
      },
      {reads: {demand: props.demand}, writes: {demandValidity: output.demandValidity}}
    ]);
  }

  /**
   * Returns selection (3SFCA only), captured demand, ratios, scores, optional reachable and
   * demand-validity outputs, then incomplete-input suppression.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, facilityCount, demandCount} = this;
    const {supply, demand, facilityWeights} = props;
    const {output} = props;
    const {accessibility} = output;
    const demandWeights = props.demandWeights ?? facilityWeights;
    validateSpatialAnalysisPackedOutputAllocations(graph, id, output);
    validateGraphViewsBelongToGraph(id, graph, [
      supply,
      demand,
      accessibility,
      output.ratios,
      output.reachableFacilities,
      output.demandValidity,
      ...getWeightViews(props)
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      supply,
      demand,
      ...output,
      ...Object.fromEntries(getWeightViews(props).map((view, index) => [`weights.${index}`, view]))
    });
    validateCatchmentStorage(
      graph.device,
      id,
      'ratio values and exponents scratch',
      facilityCount * 4
    );
    const isThreeStep = props.method === '3sfca';
    if (isThreeStep)
      validateCatchmentStorage(graph.device, id, 'selection scratch', demandCount * 4);
    // Separate views preserve the one-word-per-facility storage binding limit. Reuse the
    // captured-demand slots for the ratios once the facility denominator is known.
    // Scratch names must not collide with the caller's `output.ratios` resource id.
    const ratios = createTransientView(
      graph,
      `${id}-scaled-ratio-mantissas`,
      'float32',
      facilityCount
    );
    const ratioExponents = createTransientView(
      graph,
      `${id}-scaled-ratio-exponents`,
      'sint32',
      facilityCount
    );
    const selection = isThreeStep
      ? createTransientView(graph, `${id}-selection`, 'float32', demandCount)
      : undefined;
    const selectionExponents = isThreeStep
      ? createTransientView(graph, `${id}-selection-exponents`, 'sint32', demandCount)
      : undefined;
    const nodes: (GPUCommandNode<Parameters> | GPUCommandNode<Parameters>[])[] = [];
    if (selection && selectionExponents) {
      nodes.push(
        getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
          id: `${id}-selection`,
          operation: OPERATION,
          variant: 'selection',
          bindings: [
            {name: 'offsets', view: demandWeights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: demandWeights.neighbors, type: 'u32', access: 'read'},
            {name: 'weights', view: demandWeights.weights, type: 'f32', access: 'read'},
            {name: 'selection', view: selection, type: 'f32', access: 'read_write'},
            {
              name: 'selectionExponents',
              view: selectionExponents,
              type: 'i32',
              access: 'read_write'
            }
          ],
          invocationCount: demandCount,
          declarations: `const PARTNERS: u32 = ${facilityCount}u;
${IS_FINITE_BITS_WGSL}
${IS_FINITE_VALUE_WGSL}
${SPATIAL_ANALYSIS_QUOTIENT_WGSL}
${CATCHMENT_MAGNITUDE_WGSL}`,
          body: `var total = 0.0;
  var scaled = false;
  var scaledTotal = CatchmentValue(0.0, 0);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (neighbors[neighborsOffset + slot] >= PARTNERS) { continue; }
    let weight = weights[weightsOffset + slot];
    if (!scaled) {
      if (canAddCatchmentTerm(total, weight)) {
        total += weight;
        continue;
      }
      scaledTotal = getCatchmentValue(total, 0);
      scaled = true;
    }
    scaledTotal = addCatchmentValues(scaledTotal, getCatchmentValue(weight, 0));
  }
  selection[selectionOffset + index] = select(total, scaledTotal.mantissa, scaled);
  selectionExponents[selectionExponentsOffset + index] = scaledTotal.exponent;`
        })
      );
    }
    const selectionBindings =
      selection && selectionExponents
        ? ([
            {name: 'selection', view: selection, type: 'f32', access: 'read'},
            {name: 'selectionExponents', view: selectionExponents, type: 'i32', access: 'read'}
          ] as const)
        : [];
    nodes.push(
      getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
        id: `${id}-captured-demand`,
        operation: OPERATION,
        variant: 'captured-demand',
        bindings: [
          {name: 'offsets', view: facilityWeights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: facilityWeights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: facilityWeights.weights, type: 'f32', access: 'read'},
          {name: 'demand', view: demand, type: 'f32', access: 'read'},
          ...selectionBindings,
          {name: 'ratios', view: ratios, type: 'f32', access: 'read_write'},
          {name: 'ratioExponents', view: ratioExponents, type: 'i32', access: 'read_write'}
        ],
        invocationCount: facilityCount,
        declarations: `const PARTNERS: u32 = ${demandCount}u;
${IS_FINITE_BITS_WGSL}
${IS_FINITE_VALUE_WGSL}
${SPATIAL_ANALYSIS_QUOTIENT_WGSL}
${CATCHMENT_MAGNITUDE_WGSL}
${isThreeStep ? CATCHMENT_SELECTION_WGSL : ''}`,
        body: `var captured = 0.0;
  var scaled = false;
  var scaledCaptured = CatchmentValue(0.0, 0);
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner >= PARTNERS) { continue; }
    let partnerDemand = demand[demandOffset + partner];
    if (!isFiniteBits(partnerDemand)) { continue; }
    let weight = weights[weightsOffset + slot];
    ${
      isThreeStep
        ? `let total = readCatchmentSelection(partner);
    if (!(total.mantissa > 0.0)) { continue; }`
        : ''
    }
    if (!scaled) {
      if (${isThreeStep ? 'total.exponent == 0 && ' : ''}canFormCatchmentTerm(
          partnerDemand, weight, ${isThreeStep}, ${isThreeStep ? 'total.mantissa' : '1.0'})) {
        let contribution = ${
          isThreeStep
            ? 'getSpatialAnalysisQuotient(partnerDemand * weight * weight,total.mantissa)'
            : 'partnerDemand * weight'
        };
        if (canAddCatchmentTerm(captured, contribution)) {
          captured += contribution;
          continue;
        }
      }
      scaledCaptured = getCatchmentValue(captured, 0);
      scaled = true;
    }
    let demandParts = getCatchmentValue(partnerDemand, 0);
    let weightParts = getCatchmentValue(weight, 0);
    ${
      isThreeStep
        ? `let totalParts = getCatchmentValue(total.mantissa, total.exponent);
    let contribution = getCatchmentValue(
      demandParts.mantissa * weightParts.mantissa * weightParts.mantissa / totalParts.mantissa,
      demandParts.exponent + 2 * weightParts.exponent - totalParts.exponent
    );`
        : `let contribution = getCatchmentValue(demandParts.mantissa * weightParts.mantissa,
      demandParts.exponent + weightParts.exponent);`
    }
    scaledCaptured = addCatchmentValues(scaledCaptured, contribution);
  }
  ratios[ratiosOffset + index] = select(captured, scaledCaptured.mantissa, scaled);
  ratioExponents[ratioExponentsOffset + index] = scaledCaptured.exponent;`
      }),
      getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
        id: `${id}-ratios`,
        operation: OPERATION,
        variant: 'ratios',
        bindings: [
          {name: 'supply', view: supply, type: 'f32', access: 'read'},
          {name: 'ratios', view: ratios, type: 'f32', access: 'read_write'},
          {name: 'ratioExponents', view: ratioExponents, type: 'i32', access: 'read_write'},
          ...(output.ratios
            ? [{name: 'ratiosOut', view: output.ratios, type: 'f32', access: 'read_write'} as const]
            : [])
        ],
        invocationCount: facilityCount,
        declarations: `${IS_FINITE_BITS_WGSL}
${IS_FINITE_VALUE_WGSL}
${SPATIAL_ANALYSIS_QUOTIENT_WGSL}
${CATCHMENT_MAGNITUDE_WGSL}
${CATCHMENT_RATIO_WGSL}`,
        body: `let denominator = CatchmentValue(ratios[ratiosOffset + index],
    ratioExponents[ratioExponentsOffset + index]);
  let ratio = getCatchmentRatio(supply[supplyOffset + index], denominator);
  ratios[ratiosOffset + index] = ratio.mantissa;
  ratioExponents[ratioExponentsOffset + index] = ratio.exponent;
  ${output.ratios ? 'ratiosOut[ratiosOutOffset + index] = publishCatchmentRatio(ratio);' : ''}`
      }),
      getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
        id: `${id}-scores`,
        operation: OPERATION,
        variant: 'scores',
        bindings: [
          {name: 'offsets', view: demandWeights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: demandWeights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: demandWeights.weights, type: 'f32', access: 'read'},
          {name: 'ratios', view: ratios, type: 'f32', access: 'read'},
          {name: 'ratioExponents', view: ratioExponents, type: 'i32', access: 'read'},
          ...selectionBindings,
          {name: 'accessibility', view: accessibility, type: 'f32', access: 'read_write'}
        ],
        invocationCount: demandCount,
        declarations: `const PARTNERS: u32 = ${facilityCount}u;
${IS_FINITE_BITS_WGSL}
${IS_FINITE_VALUE_WGSL}
${SPATIAL_ANALYSIS_QUOTIENT_WGSL}
${CATCHMENT_MAGNITUDE_WGSL}
${isThreeStep ? CATCHMENT_SELECTION_WGSL : ''}`,
        body: `var score = 0.0;
  var scaledScore = CatchmentValue(0.0, 0);
  ${
    isThreeStep
      ? `let total = readCatchmentSelection(index);
  if (!(total.mantissa > 0.0)) {
    accessibility[accessibilityOffset + index] = 0.0;
    return;
  }
  var scaled = total.exponent != 0;`
      : 'var scaled = false;'
  }
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner >= PARTNERS) { continue; }
    let ratio = CatchmentValue(ratios[ratiosOffset + partner],
      ratioExponents[ratioExponentsOffset + partner]);
    // Non-finite supply is missing. A finite supply can have a ratio outside float32 range.
    if (!isFiniteBits(ratio.mantissa)) { continue; }
    let weight = weights[weightsOffset + slot];
    if (!scaled) {
      if (ratio.exponent == 0 && canFormCatchmentTerm(ratio.mantissa, weight, ${isThreeStep}, 1.0)) {
        let contribution = ${isThreeStep ? 'weight * weight' : 'weight'} * ratio.mantissa;
        if (canAddCatchmentTerm(score, contribution)) {
          score += contribution;
          continue;
        }
      }
      scaledScore = getCatchmentValue(score, 0);
      scaled = true;
    }
    let ratioParts = getCatchmentValue(ratio.mantissa, ratio.exponent);
    let weightParts = getCatchmentValue(weight, 0);
    let contribution = getCatchmentValue(
      ${isThreeStep ? 'weightParts.mantissa * weightParts.mantissa' : 'weightParts.mantissa'} * ratioParts.mantissa,
      ${isThreeStep ? '2 * weightParts.exponent' : 'weightParts.exponent'} + ratioParts.exponent
    );
    scaledScore = addCatchmentValues(scaledScore, contribution);
  }
  ${
    isThreeStep
      ? `if (scaled) {
    score = getCatchmentQuotient(scaledScore, total);
  } else {
    score = getSpatialAnalysisQuotient(score, total.mantissa);
  }`
      : `if (scaled) {
    score = getCatchmentQuotient(scaledScore, CatchmentValue(1.0, 0));
  }`
  }
  accessibility[accessibilityOffset + index] = score;`
      })
    );
    if (output.reachableFacilities) {
      nodes.push(
        getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
          id: `${id}-reachable`,
          operation: OPERATION,
          variant: 'reachable',
          bindings: [
            {name: 'offsets', view: demandWeights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: demandWeights.neighbors, type: 'u32', access: 'read'},
            {name: 'reachable', view: output.reachableFacilities, type: 'u32', access: 'read_write'}
          ],
          invocationCount: demandCount,
          declarations: `const PARTNERS: u32 = ${facilityCount}u;`,
          body: `var count = 0u;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (neighbors[neighborsOffset + slot] < PARTNERS) {
      count++;
    }
  }
  reachable[reachableOffset + index] = count;`
        })
      );
    }
    if (output.demandValidity) {
      nodes.push(
        getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
          id: `${id}-validity`,
          operation: OPERATION,
          variant: 'validity',
          bindings: [
            {name: 'demand', view: demand, type: 'f32', access: 'read'},
            {name: 'validity', view: output.demandValidity, type: 'u32', access: 'read_write'}
          ],
          invocationCount: demandCount,
          declarations: IS_FINITE_BITS_WGSL,
          body: 'validity[validityOffset + index] = u32(isFiniteBits(demand[demandOffset + index]));'
        })
      );
    }
    // Supplied loss flags suppress when nonzero; the costs completeness word when zero.
    const forwardLoss = getAccessibilityWeightsLossChecks(id, demandWeights);
    const reverseLoss = getAccessibilityWeightsLossChecks(id, facilityWeights);
    const incompleteCosts = props.costsComplete ? [{flag: props.costsComplete, test: '== 0u'}] : [];
    for (const [name, view, flags, type, value] of [
      [
        'accessibility',
        output.accessibility,
        [...forwardLoss, ...reverseLoss, ...incompleteCosts],
        'f32',
        'getNaN()'
      ],
      [
        'ratios',
        output.ratios,
        [...reverseLoss, ...(isThreeStep ? forwardLoss : []), ...incompleteCosts],
        'f32',
        'getNaN()'
      ],
      [
        'reachableFacilities',
        output.reachableFacilities,
        [...forwardLoss, ...incompleteCosts],
        'u32',
        '0xffffffffu'
      ]
    ] as const) {
      if (!view || flags.length === 0) continue;
      nodes.push(
        getSpatialAnalysisPackedKernelNodes<Parameters>(graph, {
          id: `${id}-suppress-${name}`,
          operation: OPERATION,
          variant: 'incomplete-input',
          bindings: [
            ...flags.map(({flag}, index) => ({
              name: `loss${index}`,
              view: flag,
              type: 'u32' as const,
              access: 'read' as const
            })),
            {name: 'result', view, type, access: 'read_write'}
          ],
          invocationCount: view.length,
          declarations: type === 'f32' ? GET_NAN_WGSL : undefined,
          body: `if (${flags.map(({test}, index) => `loss${index}[loss${index}Offset] ${test}`).join(' || ')}) {
  result[resultOffset + index] = ${value};
}`
        })
      );
    }
    return nodes.flat();
  }
}

/** Returns every weights view read by a catchment contributor. */
function getWeightViews(props: GPUCatchmentAccessibilityProps): GraphDataView[] {
  const views: GraphDataView[] = [];
  for (const weights of [props.facilityWeights, props.demandWeights]) {
    if (weights) {
      views.push(
        weights.offsets,
        weights.neighbors,
        weights.weights,
        ...getAccessibilityWeightsLossChecks(props.id ?? 'catchment-accessibility', weights).map(
          check => check.flag
        )
      );
    }
  }
  if (props.costsComplete) views.push(props.costsComplete);
  return views;
}
