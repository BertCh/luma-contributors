// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotSpatialLagImpactsProps} from './spatial-lag-impacts-snapshot';
import {getSpatialLagImpactsExtremeWGSL} from './spatial-lag-impacts-arithmetic-wgsl';
import {
  GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH,
  resolveSpatialLagImpactsBound
} from './spatial-lag-impacts-parameters';

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER,
  SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE,
  getSpatialMultiplierTotalWGSL,
  getSpatialMultiplierTraceWGSL
} from './spatial-weights-traces-parameters';

const NORM = 'infinityNorm[infinityNormOffset]';
const OPERATION = 'GPUSpatialLagImpacts';

const IMPACTS_SHADER_FLOAT_EPSILON = 2 ** -23;
const IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT = 2 ** -126;
/** Coefficient address arithmetic is uint32 in WGSL. */
const IMPACTS_MAXIMUM_COEFFICIENT_ELEMENT_COUNT = 0xffffffff;

/** Number of float32 values per predictor in `output.impacts`: direct, indirect, total. */
export const GPU_SPATIAL_LAG_IMPACTS_STRIDE = 3;

/** Caller-owned outputs of {@link GPUSpatialLagImpacts}. */
export type GPUSpatialLagImpactsOutput = {
  /**
   * `predictorCount * 3` float32 values: `[direct, indirect, total]` per predictor in coefficient
   * order. NaN for every predictor when the fit failed or `rho` is outside the series range.
   */
  impacts: GraphDataView<'float32'>;
};

/** Properties for {@link GPUSpatialLagImpacts}. */
export type GPUSpatialLagImpactsProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'spatial-lag-impacts'`. */
  id?: string;
  /**
   * Fit coefficients, one row per coefficient with the estimate in the first column of each
   * `coefficientStride` values. The `table` of `GPUSpatialTwoStageLeastSquares` (stride 4, rows
   * `[intercept, predictors..., rho]`) can be passed directly.
   */
  coefficients: GraphDataView<'float32'>;
  /** Float32 values per coefficient row; 4 for the 2SLS `table`. */
  coefficientStride: number;
  /** Row of the spatial autoregressive parameter `rho`; `predictorCount + 1` for the 2SLS table. */
  rhoIndex: number;
  /** Row of the first predictor (the intercept is excluded). Defaults to 1. */
  firstPredictorIndex?: number;
  /** Number of predictors whose impacts are written, compile-time. */
  predictorCount: number;
  /** Number of rows `n` of the weights the traces describe. */
  rowCount: number;
  /** Series length `Q` used, at most the length of each traces view. */
  maximumPower: number;
  /**
   * Traces of the weights, the `powerTraces`, `powerSums` and `infinityNorm` outputs of
   * `GPUSpatialWeightsTraces` (the series run in the scaled parameter `rho * infinityNorm`).
   */
  traces: {
    powerTraces: GraphDataView<'float32'>;
    powerSums: GraphDataView<'float32'>;
    infinityNorm: GraphDataView<'float32'>;
  };
  /**
   * Optional packed fit status with at least one uint32 row. A nonzero first
   * word turns every impact into NaN.
   */
  status?: GraphDataView<'uint32'>;
  /**
   * Exclusive bound on `|rho| * ||W||_inf`, default 1. Retained for construction-time callers.
   * The geometric tail guarantee requires `|rho| * ||W||_inf < 1`.
   */
  rhoBound?: number;
  /**
   * Per-submission float32 view `[rhoBound]`, packed with
   * `getGPUSpatialLagImpactsParameterValues`. Omit the scalar `rhoBound` when supplying this view.
   */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned outputs. */
  output: GPUSpatialLagImpactsOutput;
};

/**
 * Average direct, indirect and total impacts of the predictors of a spatial lag model
 * `y = rho W y + X beta + e` (LeSage and Pace 2009), from a fit table and the power traces of `W`.
 *
 * In a lag model `beta_k` is not the marginal effect of `x_k`: the effect of `x_k` on `y` is
 * `S_k = beta_k (I - rho W)^-1`. The scalar summaries are
 * - direct: `beta_k tr((I - rho W)^-1) / n` (mean diagonal of `S_k`),
 * - total: `beta_k 1'(I - rho W)^-1 1 / n` (mean row sum of `S_k`),
 * - indirect: total minus direct (the effect of neighbors),
 *
 * with `tr((I - rho W)^-1) = n + sum_{q=1}^{Q} rho^q tr(W^q)` and
 * `1'(I - rho W)^-1 1 = n + sum_{q=1}^{Q} rho^q 1'W^q 1` truncated at `Q = maximumPower` (Horner
 * evaluation). The truncation error is below `n |rho|^(Q+1) / (1 - |rho|)` for a row-standardized
 * `W` (see `getSpatialMultiplierTruncationBound`); choose `Q` so that `|rho|^Q` is negligible.
 * Impacts are NaN when the fit `status` is nonzero, `rho` or the uploaded bound is invalid,
 * or `|rho| * ||W||_inf >= rhoBound`. For extreme products or cancellation, the independent
 * indirect series provides an error check on the ordinary subtraction.
 * When the full Horner multipliers are finite and both impacts overflow with the same sign, the
 * GPU subtracts the aligned signed significands. On this route the independent series can
 * replace that difference with exact zero when its Horner steps certify exact cancellation, or
 * with signed infinity when a carried error bound certifies overflow. An inconclusive check
 * retains the difference of the rounded full impacts. If the Horner multipliers overflow before
 * exponent carrying, the indirect impact can be NaN. Subnormal indirect impacts may round to zero.
 * At zero dependence, the overflow-protected row average returns the coefficient word
 * exactly. The ordinary path retains the legacy multiply then divide, with its rounding.
 *
 * Per-frame: coefficients, traces, fit status and the bound in `parameters`.
 * Compile-time: row and predictor counts, coefficient stride and indices, maximum power,
 * optional view presence, and the compatibility scalar `rhoBound` when provided.
 *
 * Reference: spreg 1.9.1 `GM_Lag(..., spat_impacts='full')` uses the same direct definition
 * (`tr((I - rho W)^-1) / n`) and, for a row-standardized `W`, the same total `1 / (1 - rho)`. For a
 * `W` that is not row-standardized, spreg's total is wrong (it still uses `1 / (1 - rho)`) while
 * the total here uses the exact `1' W^q 1` sums. spreg's `'simple'` method sets the direct
 * multiplier to 1 and is not reproduced; its `'power'` method stops when the first omitted term
 * is below tolerance, which is wrong when odd traces vanish (bipartite lattices), so it is not
 * reproduced either.
 *
 * Standard errors of the impacts (simulation of `(rho, beta)` from the coefficient covariance)
 * are deferred: the 2SLS contributor does not output the covariance matrix today.
 */
export class GPUSpatialLagImpacts implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUSpatialLagImpactsProps;
  private readonly rhoBound: number;

  constructor(props: GPUSpatialLagImpactsProps) {
    props = snapshotSpatialLagImpactsProps(props);
    const id = props.id ?? 'spatial-lag-impacts';
    this.id = id;
    this.props = props;
    const {predictorCount, maximumPower, coefficientStride, rhoIndex, rowCount} = props;
    const firstPredictorIndex = props.firstPredictorIndex ?? 1;
    validateCapacity(id, 'predictorCount', predictorCount);
    validateCapacity(id, 'rowCount', rowCount);
    validateCapacity(id, 'maximumPower', maximumPower, 1, GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER);
    validateCapacity(id, 'coefficientStride', coefficientStride);
    validateCapacity(id, 'rhoIndex', rhoIndex, 0, IMPACTS_MAXIMUM_COEFFICIENT_ELEMENT_COUNT);
    validateCapacity(
      id,
      'firstPredictorIndex',
      firstPredictorIndex,
      0,
      IMPACTS_MAXIMUM_COEFFICIENT_ELEMENT_COUNT
    );
    if (rhoIndex >= firstPredictorIndex && rhoIndex < firstPredictorIndex + predictorCount) {
      throw new Error(`${id} rhoIndex must not be a predictor row`);
    }
    this.rhoBound = resolveSpatialLagImpactsBound(
      id,
      props.rhoBound,
      props.parameters !== undefined
    );
    validateSinglePackedView(props.coefficients, ['float32'], `${id} coefficients`);
    const lastRow = Math.max(rhoIndex, firstPredictorIndex + predictorCount - 1);
    validateCapacity(
      id,
      'coefficient element count',
      lastRow * coefficientStride + 1,
      1,
      IMPACTS_MAXIMUM_COEFFICIENT_ELEMENT_COUNT
    );
    if (props.coefficients.length < lastRow * coefficientStride + 1) {
      throw new Error(`${id} coefficients must hold every predictor row and the rho row`);
    }
    validateSinglePackedView(props.traces.powerTraces, ['float32'], `${id} traces.powerTraces`);
    validateSinglePackedView(props.traces.powerSums, ['float32'], `${id} traces.powerSums`);
    if (
      props.traces.powerTraces.length < maximumPower ||
      props.traces.powerSums.length < maximumPower
    ) {
      throw new Error(`${id} traces must hold maximumPower float32 values each`);
    }
    validateSinglePackedView(props.traces.infinityNorm, ['float32'], `${id} traces.infinityNorm`);
    if (props.traces.infinityNorm.length < 1) {
      throw new Error(`${id} traces.infinityNorm must hold one float32 value`);
    }
    if (props.status) {
      validateSinglePackedView(props.status, ['uint32'], `${id} status`);
      validateCapacity(id, 'status.length', props.status.length);
    }
    if (props.parameters !== undefined) {
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      validateCapacity(
        id,
        'parameters.length',
        props.parameters.length,
        GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH,
        GPU_SPATIAL_LAG_IMPACTS_PARAMETER_LENGTH
      );
    }
    validateSinglePackedView(props.output.impacts, ['float32'], `${id} output.impacts`);
    if (props.output.impacts.length < predictorCount * GPU_SPATIAL_LAG_IMPACTS_STRIDE) {
      throw new Error(`${id} output.impacts must hold predictorCount * 3 float32 values`);
    }
    validateGraphOutputsDisjointFromInputs(id, props.output, {
      coefficients: props.coefficients,
      ...props.traces,
      status: props.status,
      parameters: props.parameters
    });
  }

  /** Returns the single impacts node. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphChunkBindingRanges(graph, id, {
      coefficients: props.coefficients,
      ...props.traces,
      status: props.status,
      parameters: props.parameters,
      impacts: props.output.impacts
    });
    const {predictorCount, maximumPower, rowCount, coefficientStride, rhoIndex} = props;
    const firstPredictorIndex = props.firstPredictorIndex ?? 1;
    const boundBits = new Uint32Array(Float32Array.of(this.rhoBound).buffer)[0];
    validateGraphViewsBelongToGraph(id, graph, [
      props.coefficients,
      props.traces.powerTraces,
      props.traces.powerSums,
      props.traces.infinityNorm,
      props.status,
      props.parameters,
      props.output.impacts
    ]);
    const bindings: WGSLKernelBinding[] = [
      {name: 'coefficients', view: props.coefficients, type: 'f32', access: 'read'},
      {name: 'powerTraces', view: props.traces.powerTraces, type: 'f32', access: 'read'},
      {name: 'powerSums', view: props.traces.powerSums, type: 'f32', access: 'read'},
      {name: 'infinityNorm', view: props.traces.infinityNorm, type: 'f32', access: 'read'},
      ...(props.status
        ? [{name: 'status', view: props.status, type: 'u32', access: 'read'} as WGSLKernelBinding]
        : []),
      ...(props.parameters
        ? [{name: 'parameters', view: props.parameters, type: 'f32', access: 'read'} as const]
        : []),
      {name: 'impacts', view: props.output.impacts, type: 'f32', access: 'read_write'}
    ];
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-impacts`,
        operation: OPERATION,
        variant: 'impacts',
        bindings,
        invocationCount: predictorCount,
        declarations: `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const ROWS: f32 = ${rowCount}.0;
const STRIDE: u32 = ${coefficientStride}u;
const RHO_ROW: u32 = ${rhoIndex}u;
const FIRST_ROW: u32 = ${firstPredictorIndex}u;
${props.parameters ? '' : `const RHO_BOUND_BITS: u32 = ${boundBits}u;`}
${getSpatialMultiplierTraceWGSL(maximumPower, 'powerTraces', rowCount, NORM)}
${getSpatialMultiplierTotalWGSL(maximumPower, 'powerSums', rowCount, NORM)}
${getSpatialLagImpactsExtremeWGSL(maximumPower)}
fn averageImpact(beta: f32, multiplier: f32) -> f32 {
  if (impactProductMayOverflow(beta, multiplier)) {
    return averageWideImpact(beta, multiplier);
  }
  return beta * multiplier / ROWS;
}

fn recoverIndirectImpact(rho: f32, beta: f32, indirect: f32) -> f32 {
  let norm = ${NORM};
  let scaledRho = rho * norm;
  let ratio = max(abs(scaledRho), ${getWGSLFloatLiteral(IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT)});
  var accumulator = 0.0;
  var propagatedMagnitude = 0.0;
  var magnitude = 0.0;
  var roundingMagnitude = 0.0;
  for (var power = ${maximumPower}u; power > 0u; power--) {
    let difference = powerSums[powerSumsOffset + power - 1u] - powerTraces[powerTracesOffset + power - 1u];
    accumulator = accumulator * scaledRho + difference;
    propagatedMagnitude = magnitude * ratio;
    magnitude = propagatedMagnitude + abs(difference);
    roundingMagnitude = roundingMagnitude * ratio + magnitude;
  }
  // Weight the roundoff of each Horner step by its remaining powers of |rho * norm|.
  // Also allow flush-to-zero in the Horner steps and the leading product used in them.
  let rhoUnderflowBound = select(0.0, propagatedMagnitude,
    abs(scaledRho) < ${getWGSLFloatLiteral(IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT)});
  let errorBound = ${getWGSLFloatLiteral(IMPACTS_SHADER_FLOAT_EPSILON)} *
    (2.0 * roundingMagnitude + 4.0 * magnitude) + rhoUnderflowBound +
    ${getWGSLFloatLiteral(4 * maximumPower * IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT)};
  // Leave half the tolerance for each side of the comparison with total - direct.
  if (!isFiniteValue(errorBound) || !isFiniteValue(accumulator) || accumulator == 0.0 ||
      errorBound > ${getWGSLFloatLiteral(SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE / 2)} * abs(accumulator)) {
    return indirect;
  }
  let recovered = evaluateIndirectImpact(rho, norm, beta, scaledRho, accumulator);
  if (isFiniteValue(recovered) && abs(recovered) >= ${getWGSLFloatLiteral(IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT)} &&
      (!isFiniteValue(indirect) ||
      abs(indirect - recovered) > ${getWGSLFloatLiteral(SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE)} * abs(recovered))) {
    return recovered;
  }
  return indirect;
}

fn evaluateIndirectImpact(rho: f32, norm: f32, beta: f32, scaledRho: f32, accumulator: f32) -> f32 {
  let multiplier = scaledRho * accumulator;
  if (min(abs(scaledRho), abs(multiplier)) >= ${getWGSLFloatLiteral(IMPACTS_MINIMUM_NORMAL_SHADER_FLOAT)}) {
    return averageImpact(beta, multiplier);
  }
  // Keep the leading rho * norm exponent until beta and the row average are included.
  let rhoParts = frexp(rho);
  let normParts = frexp(norm);
  let betaParts = frexp(beta);
  let accumulatorParts = frexp(accumulator);
  let resultParts = frexp(rhoParts.fract * normParts.fract * betaParts.fract * accumulatorParts.fract / ROWS);
  let exponent = rhoParts.exp + normParts.exp + betaParts.exp + accumulatorParts.exp + resultParts.exp;
  if (exponent > 128) {
    return bitcast<f32>((bitcast<u32>(resultParts.fract) & 0x80000000u) | 0x7f800000u);
  }
  return ldexp(resultParts.fract, exponent);
}`,
        body: `let rho = coefficients[coefficientsOffset + RHO_ROW * STRIDE];
  let beta = coefficients[coefficientsOffset + (FIRST_ROW + index) * STRIDE];
  var usable = isImpactBoundSatisfied(rho, ${NORM}, ${
    props.parameters ? 'bitcast<u32>(parameters[parametersOffset])' : 'RHO_BOUND_BITS'
  });
${props.status ? '  usable = usable && status[statusOffset] == 0u;\n' : ''}  var direct = getNaN();
  var indirect = getNaN();
  var total = getNaN();
  if (usable) {
    let trace = getSpatialMultiplierTrace(rho);
    let sum = getSpatialMultiplierTotal(rho);
    let directProductMayOverflow = impactProductMayOverflow(beta, trace);
    let totalProductMayOverflow = impactProductMayOverflow(beta, sum);
    // A multiplier equal to ROWS returns the finite coefficient on the wide path.
    if (directProductMayOverflow && totalProductMayOverflow && trace != ROWS && sum != ROWS) {
      let directParts = getAverageWideImpactParts(beta, trace);
      let totalParts = getAverageWideImpactParts(beta, sum);
      let signDifference = bitcast<u32>(totalParts.fraction) ^ bitcast<u32>(directParts.fraction);
      if (directParts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT &&
          totalParts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT && (signDifference >> 31u) == 0u) {
        let roundingMask = bitcast<u32>(${NORM}) & 0x80000000u;
        indirect = subtractWideImpacts(totalParts, directParts, roundingMask);
      }
      direct = publishImpact(directParts);
      total = publishImpact(totalParts);
    } else {
      direct = averageImpact(beta, trace);
      total = averageImpact(beta, sum);
    }
    // The indirect series can be finite even if a full impact overflows at publication.
    let directBits = bitcast<u32>(direct);
    let totalBits = bitcast<u32>(total);
    let directOverflow = (directBits & 0x7fffffffu) == 0x7f800000u;
    let totalOverflow = (totalBits & 0x7fffffffu) == 0x7f800000u;
    let fullImpactsOverflow = directOverflow || totalOverflow;
    let sameSignFullOverflow = directOverflow && totalOverflow && ((totalBits ^ directBits) >> 31u) == 0u;
    let canRecover = rho != 0.0 && ${NORM} != 0.0 && beta != 0.0 && isFiniteValue(beta) &&
      isFiniteValue(trace) && isFiniteValue(sum);
    if (!fullImpactsOverflow) {
      indirect = total - direct;
    } else if (totalOverflow && !sameSignFullOverflow) {
      indirect = total;
    } else if (!totalOverflow && directOverflow) {
      indirect = bitcast<f32>(directBits ^ 0x80000000u);
    }
    // Compare rounding in the full impacts with the accuracy needed by their difference.
    let subtractiveCancellation = isFiniteValue(indirect) &&
      abs(indirect) * ${getWGSLFloatLiteral(SPATIAL_LAG_INDIRECT_RELATIVE_TOLERANCE)} <=
        ${getWGSLFloatLiteral(2 * IMPACTS_SHADER_FLOAT_EPSILON)} * max(abs(total), abs(direct));
    if (canRecover && (fullImpactsOverflow || subtractiveCancellation)) {
      indirect = recoverIndirectImpact(rho, beta, indirect);
    }
    // Near the unit boundary, Horner's longer effective memory can also make the
    // two full polynomials inaccurate. Include this case even when subtraction
    // of their rounded values does not by itself appear dangerous.
    let nearUnitBoundary = abs(rho * ${NORM}) >= 0.875;
    if (canRecover && (subtractiveCancellation || nearUnitBoundary || !isFiniteValue(indirect) ||
        directProductMayOverflow || totalProductMayOverflow)) {
      indirect = refineLagImpact(rho, ${NORM}, beta, indirect, INDIRECT_IMPACT_SERIES, sameSignFullOverflow);
    }
    // Small full multipliers can lose relative accuracy in the constant term too.
    // Keep the ordinary full-impact arithmetic until that cancellation is plausible.
    if (canRecover && nearUnitBoundary) {
      if (abs(sum) < 0.125 * ROWS) {
        total = refineLagImpact(rho, ${NORM}, beta, total, TOTAL_IMPACT_SERIES, false);
      }
      if (abs(trace) < 0.125 * ROWS) {
        direct = refineLagImpact(rho, ${NORM}, beta, direct, DIRECT_IMPACT_SERIES, false);
      }
    }
  }
  impacts[impactsOffset + index * 3u] = direct;
  impacts[impactsOffset + index * 3u + 1u] = indirect;
  impacts[impactsOffset + index * 3u + 2u] = total;`
      })
    ];
  }
}
