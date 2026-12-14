// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUAdaptiveSpMV, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_GLOBAL_KRIGING_STATUS} from './global-kriging-kernels';
import type {GlobalKrigingSolveAudit} from './global-kriging-solve';
import {ORDINARY_REFERENCE_WGSL} from './ordinary-kriging-centering';
import {
  appendOrdinaryNumeratorCheck,
  ORDINARY_NUMERATOR_CERTIFICATE_WGSL
} from './ordinary-kriging-numerator';

const OPERATION = 'GPUGlobalKriging';
const {breakdown, unusableMeanDenominator, incompleteOrdinarySolve, ordinaryPrecisionLoss} =
  GPU_GLOBAL_KRIGING_STATUS;

export function appendOrdinaryKrigingFit<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  settings: {
    id: string;
    observations: GraphDataView<'float32'>;
    indicator: GraphDataView<'float32'>;
    referenceKey: GraphDataView<'uint32'>;
    centeringCodes: GraphDataView<'uint32'>;
    observationSolution: GraphDataView<'float32'>;
    indicatorSolution: GraphDataView<'float32'>;
    observationAudit: GlobalKrigingSolveAudit;
    indicatorAudit: GlobalKrigingSolveAudit;
    sparseSystem: {
      rowOffsets: GraphDataView<'uint32'>;
      columnIndices: GraphDataView<'uint32'>;
      matrix: GraphDataView<'float32'>;
      maxNonZerosPerRow: number;
    };
    toleranceSquared: number;
  }
) {
  const {
    id,
    observations,
    indicator,
    referenceKey,
    centeringCodes,
    observationSolution,
    indicatorSolution,
    observationAudit,
    indicatorAudit,
    sparseSystem
  } = settings;
  const {rowOffsets, columnIndices, matrix, maxNonZerosPerRow} = sparseSystem;
  const tolerance = getWGSLFloatLiteral(settings.toleranceSquared);
  const numerator = createTransientView(graph, `${id}-numerator`, 'float32', 1);
  const denominator = createTransientView(graph, `${id}-denominator`, 'float32', 1);
  const magnitudes = createTransientView(
    graph,
    `${id}-observation-solution-magnitudes`,
    'float32',
    indicator.length
  );
  const magnitudeSum = createTransientView(graph, `${id}-magnitude-sum`, 'float32', 1);
  // [code, fitted mean bits, mean correction bits, denominator bits]
  const estimate = createTransientView(graph, `${id}-estimate`, 'uint32', 4);
  // [code, recursive budget exhausted, maximum individual verified squared residual bits]
  const audit = createTransientView(graph, `${id}-audit`, 'uint32', 3);
  const coefficients = createTransientView(
    graph,
    `${id}-coefficients`,
    'float32',
    indicator.length
  );
  const coefficientCodes = createTransientView(
    graph,
    `${id}-coefficient-codes`,
    'uint32',
    indicator.length
  );
  const coefficientCode = createTransientView(graph, `${id}-coefficient-code`, 'uint32', 1);
  const trainingValues = createTransientView(
    graph,
    `${id}-constrained-training-values`,
    'float32',
    indicator.length
  );
  const squaredErrors = createTransientView(
    graph,
    `${id}-constrained-errors`,
    'float32',
    indicator.length
  );
  const coefficientSum = createTransientView(graph, `${id}-coefficient-sum`, 'float32', 1);
  const trainingResidual = createTransientView(graph, `${id}-training-residual`, 'float32', 1);
  const constrainedResidual = createTransientView(
    graph,
    `${id}-constrained-residual`,
    'float32',
    1
  );

  // Excluded rows are separate identity equations with zero RHS and zero initial solution in
  // both solves. They stay zero, so sums of the solution vectors are indicator dot products.
  nodes.push(
    ...new GPUReduction({
      id: `${id}-sum-observation-solution`,
      input: observationSolution,
      operation: 'sum',
      output: numerator
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-sum-indicator-solution`,
      input: indicatorSolution,
      operation: 'sum',
      output: denominator
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-measure-solution-magnitudes`,
      operation: OPERATION,
      variant: 'measure-ordinary-solution-magnitudes',
      invocationCount: indicator.length,
      bindings: [
        {name: 'solution', view: observationSolution, type: 'f32', access: 'read'},
        {name: 'magnitudes', view: magnitudes, type: 'f32', access: 'read_write'}
      ],
      body: 'magnitudes[magnitudesOffset + index] = abs(solution[solutionOffset + index]);'
    }),
    ...new GPUReduction({
      id: `${id}-sum-solution-magnitudes`,
      input: magnitudes,
      operation: 'sum',
      output: magnitudeSum
    }).getCommandNodes(graph)
  );
  const zeroCertificate = appendOrdinaryNumeratorCheck(graph, nodes, {
    id,
    solution: observationSolution,
    numerator,
    denominator,
    magnitudeSum,
    toleranceSquared: settings.toleranceSquared
  });
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-estimate-mean`,
      operation: OPERATION,
      variant: 'estimate-ordinary-mean',
      invocationCount: 1,
      bindings: [
        {name: 'numerator', view: numerator, type: 'f32', access: 'read'},
        {name: 'denominator', view: denominator, type: 'f32', access: 'read'},
        {name: 'magnitudeSum', view: magnitudeSum, type: 'f32', access: 'read'},
        {name: 'referenceKey', view: referenceKey, type: 'u32', access: 'read'},
        {name: 'zeroCertificate', view: zeroCertificate, type: 'u32', access: 'read'},
        {name: 'estimate', view: estimate, type: 'u32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}\n${ORDINARY_REFERENCE_WGSL}\n${ORDINARY_NUMERATOR_CERTIFICATE_WGSL}`,
      body: /* wgsl */ `
let total = numerator[numeratorOffset];
let divisor = denominator[denominatorOffset];
let absoluteSum = magnitudeSum[magnitudeSumOffset];
let needsCheck = requiresExactZero();
var code = 0u;
var correction = 0.0;
var mean = 0.0;
if (!isFiniteValue(divisor) || divisor <= 0.0) {
  code = ${unusableMeanDenominator}u;
} else if (!isFiniteValue(absoluteSum) || !isFiniteValue(total) ||
    (needsCheck && !hasExactZero())) {
  code = ${ordinaryPrecisionLoss}u;
} else {
  correction = select(total, 0.0, needsCheck) / divisor;
  mean = readReference() + correction;
  if (!isFiniteValue(correction) || !isFiniteValue(mean)) { code = ${breakdown}u; }
}
estimate[estimateOffset] = code;
estimate[estimateOffset + 1u] = bitcast<u32>(mean);
estimate[estimateOffset + 2u] = bitcast<u32>(correction);
estimate[estimateOffset + 3u] = bitcast<u32>(divisor);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-assess`,
      operation: OPERATION,
      variant: 'assess-ordinary-fit',
      invocationCount: 1,
      bindings: [
        {
          name: 'observationDiagnostics',
          view: observationAudit.diagnostics,
          type: 'u32',
          access: 'read'
        },
        {
          name: 'observationResidual',
          view: observationAudit.verifiedResidual,
          type: 'f32',
          access: 'read'
        },
        {
          name: 'indicatorDiagnostics',
          view: indicatorAudit.diagnostics,
          type: 'u32',
          access: 'read'
        },
        {
          name: 'indicatorResidual',
          view: indicatorAudit.verifiedResidual,
          type: 'f32',
          access: 'read'
        },
        {name: 'estimate', view: estimate, type: 'u32', access: 'read'},
        {name: 'audit', view: audit, type: 'u32', access: 'read_write'}
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}
fn isResidualUsable(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}`,
      body: /* wgsl */ `
let observationRecursive = bitcast<f32>(observationDiagnostics[observationDiagnosticsOffset]);
let indicatorRecursive = bitcast<f32>(indicatorDiagnostics[indicatorDiagnosticsOffset]);
let observationVerified = observationResidual[observationResidualOffset];
let indicatorVerified = indicatorResidual[indicatorResidualOffset];
let failed = observationDiagnostics[observationDiagnosticsOffset + 1u] != 0u ||
  indicatorDiagnostics[indicatorDiagnosticsOffset + 1u] != 0u ||
  !isResidualUsable(observationRecursive) || !isResidualUsable(indicatorRecursive) ||
  !isResidualUsable(observationVerified) || !isResidualUsable(indicatorVerified);
let exhausted = !failed && (observationRecursive > ${tolerance} || indicatorRecursive > ${tolerance});
let verified = max(observationVerified, indicatorVerified);
var code = estimate[estimateOffset];
if (failed) {
  code = ${breakdown}u;
} else if (code == 0u && (exhausted || verified > ${tolerance})) {
  code = ${incompleteOrdinarySolve}u;
}
audit[auditOffset] = code;
audit[auditOffset + 1u] = select(0u, 1u, exhausted);
audit[auditOffset + 2u] = bitcast<u32>(verified);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-adjust-coefficients`,
      operation: OPERATION,
      variant: 'adjust-ordinary-coefficients',
      invocationCount: indicator.length,
      bindings: [
        {name: 'indicator', view: indicator, type: 'f32', access: 'read'},
        {name: 'observationSolution', view: observationSolution, type: 'f32', access: 'read'},
        {name: 'indicatorSolution', view: indicatorSolution, type: 'f32', access: 'read'},
        {name: 'centeringCodes', view: centeringCodes, type: 'u32', access: 'read'},
        {name: 'audit', view: audit, type: 'u32', access: 'read'},
        {name: 'estimate', view: estimate, type: 'u32', access: 'read'},
        {name: 'coefficients', view: coefficients, type: 'f32', access: 'read_write'},
        {name: 'coefficientCodes', view: coefficientCodes, type: 'u32', access: 'read_write'}
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      // A alpha = z - reference, A beta = indicator. The correction gives
      // alpha - correction beta a zero sum over admitted rows in exact arithmetic.
      body: /* wgsl */ `
let code = audit[auditOffset];
var coefficient = 0.0;
if ((code == 0u || code == ${incompleteOrdinarySolve}u) && indicator[indicatorOffset + index] != 0.0) {
  let correction = bitcast<f32>(estimate[estimateOffset + 2u]);
  coefficient = observationSolution[observationSolutionOffset + index] -
    correction * indicatorSolution[indicatorSolutionOffset + index];
}
let finite = isFiniteValue(coefficient);
coefficients[coefficientsOffset + index] = select(0.0, coefficient, finite);
coefficientCodes[coefficientCodesOffset + index] =
  max(centeringCodes[centeringCodesOffset + index], select(${breakdown}u, 0u, finite));`
    }),
    ...new GPUReduction({
      id: `${id}-reduce-coefficient-codes`,
      input: coefficientCodes,
      operation: 'max',
      output: coefficientCode
    }).getCommandNodes(graph),
    ...new GPUAdaptiveSpMV({
      id: `${id}-verify-constrained-product`,
      rowOffsets,
      columnIndices,
      values: matrix,
      vector: coefficients,
      output: trainingValues,
      columns: indicator.length,
      statistics: {maxNonZerosPerRow}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-restore-training-mean`,
      operation: OPERATION,
      variant: 'restore-ordinary-training-mean',
      invocationCount: indicator.length,
      bindings: [
        {name: 'trainingValues', view: trainingValues, type: 'f32', access: 'read_write'},
        {name: 'estimate', view: estimate, type: 'u32', access: 'read'}
      ],
      // Materialize the same rounded addition as query publication. Combining it with the
      // residual subtraction would permit reassociation and could hide lost low-order values.
      body: /* wgsl */ `
let mean = bitcast<f32>(estimate[estimateOffset + 1u]);
let row = trainingValuesOffset + index;
trainingValues[row] = mean + trainingValues[row];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-verify-constrained-errors`,
      operation: OPERATION,
      variant: 'verify-ordinary-constrained-errors',
      invocationCount: indicator.length,
      bindings: [
        {name: 'indicator', view: indicator, type: 'f32', access: 'read'},
        {name: 'observations', view: observations, type: 'f32', access: 'read'},
        {name: 'trainingValues', view: trainingValues, type: 'f32', access: 'read'},
        {name: 'audit', view: audit, type: 'u32', access: 'read'},
        {name: 'squaredErrors', view: squaredErrors, type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let code = audit[auditOffset];
var squaredError = 0.0;
if ((code == 0u || code == ${incompleteOrdinarySolve}u) && indicator[indicatorOffset + index] != 0.0) {
  let error = observations[observationsOffset + index] - trainingValues[trainingValuesOffset + index];
  squaredError = error * error;
}
squaredErrors[squaredErrorsOffset + index] = squaredError;`
    }),
    ...new GPUReduction({
      id: `${id}-sum-constrained-errors`,
      input: squaredErrors,
      operation: 'sum',
      output: trainingResidual
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-sum-adjusted-coefficients`,
      input: coefficients,
      operation: 'sum',
      output: coefficientSum
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-combine-constrained-residual`,
      operation: OPERATION,
      variant: 'combine-ordinary-constrained-residual',
      invocationCount: 1,
      bindings: [
        {name: 'coefficientSum', view: coefficientSum, type: 'f32', access: 'read'},
        {name: 'trainingResidual', view: trainingResidual, type: 'f32', access: 'read'},
        {name: 'estimate', view: estimate, type: 'u32', access: 'read'},
        {name: 'audit', view: audit, type: 'u32', access: 'read'},
        {name: 'constrainedResidual', view: constrainedResidual, type: 'f32', access: 'read_write'}
      ],
      // Convert the zero-sum violation to observation units using the mean correction
      // that would remove it along the indicator solution.
      body: /* wgsl */ `
let code = audit[auditOffset];
var residual = 0.0;
if (code == 0u || code == ${incompleteOrdinarySolve}u) {
  let divisor = bitcast<f32>(estimate[estimateOffset + 3u]);
  let constraintError = coefficientSum[coefficientSumOffset] / divisor;
  residual = trainingResidual[trainingResidualOffset] + constraintError * constraintError;
}
constrainedResidual[constrainedResidualOffset] = residual;`
    })
  );
  return {audit, estimate, coefficients, coefficientCode, constrainedResidual};
}

export function getClassifyOrdinaryKrigingWGSL(hasQueries: boolean, tolerance: string): string {
  return /* wgsl */ `
var code = fitCode[fitCodeOffset];
let overflow = sampleOverflow[sampleOverflowOffset] != 0u${hasQueries ? ' || queryOverflow[queryOverflowOffset] != 0u' : ''};
let coefficientStatus = coefficientCode[coefficientCodeOffset];
let individual = bitcast<f32>(ordinaryAudit[ordinaryAuditOffset + 2u]);
let constrained = constrainedResidual[constrainedResidualOffset];
if (code == 0u) {
  if (overflow) { code = ${GPU_GLOBAL_KRIGING_STATUS.candidateOverflow}u; }
  else if (coefficientStatus != 0u) { code = coefficientStatus; }
  else { code = ordinaryAudit[ordinaryAuditOffset]; }
}
if (code == 0u || code == ${incompleteOrdinarySolve}u) {
  if (!isFiniteValue(constrained) || constrained < 0.0) { code = ${breakdown}u; }
  else if (constrained > ${tolerance}) {
    // A nonzero assembled error when both audited systems were exact is fit precision loss.
    code = select(${incompleteOrdinarySolve}u, ${ordinaryPrecisionLoss}u, code == 0u && individual == 0.0);
  }
}
let publish = code == 0u || code == ${incompleteOrdinarySolve}u;
let exhausted = (publish || code == ${unusableMeanDenominator}u) && ordinaryAudit[ordinaryAuditOffset + 1u] != 0u;
let missing = bitcast<u32>(getNaN());
resultState[resultStateOffset] = code;
resultState[resultStateOffset + 1u] = select(0u, 1u, code == 0u);
resultState[resultStateOffset + 2u] = select(0u, 1u, exhausted);
resultState[resultStateOffset + 3u] = select(0u, 1u, overflow);
resultState[resultStateOffset + 4u] = select(missing, bitcast<u32>(max(constrained, individual)), publish);
resultState[resultStateOffset + 5u] = select(missing, estimate[estimateOffset + 1u], publish);`;
}
