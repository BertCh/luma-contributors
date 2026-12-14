// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateGPUStorageBindingByteLength} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRegressionTileLayout,
  getRowTileSumDispatchShapes,
  getRowTileSumNodes
} from '../../spatial-regression/regression-row-tiles';
import type {GPUPointCloudSinkhornProps} from './gpu-point-cloud-sinkhorn';
import {POINT_CLOUD_SINKHORN_OPERATION} from './point-cloud-sinkhorn-parameters';
import {
  POINT_CLOUD_SINKHORN_DIAGNOSTIC_COUNT,
  POINT_CLOUD_SINKHORN_EMPTY_LOG_COST_WGSL,
  POINT_CLOUD_SINKHORN_LOG_COST_RANGE_WGSL,
  POINT_CLOUD_SINKHORN_MASS_RATIO_WGSL,
  POINT_CLOUD_SINKHORN_MAXIMUM_PARTITIONS,
  POINT_CLOUD_SINKHORN_MEASURE_BODY,
  POINT_CLOUD_SINKHORN_MEASURE_TARGET_BODY,
  POINT_CLOUD_SINKHORN_MEASURE_WGSL,
  POINT_CLOUD_SINKHORN_NORMALIZE_WGSL,
  POINT_CLOUD_SINKHORN_PARTIAL_STRIDE,
  POINT_CLOUD_SINKHORN_ROW_DIAGNOSTIC_STRIDE,
  POINT_CLOUD_SINKHORN_STATE_LENGTH,
  POINT_CLOUD_SINKHORN_STATE_WGSL,
  POINT_CLOUD_SINKHORN_TILE_SIZE,
  POINT_CLOUD_SINKHORN_TILES_BODY,
  POINT_CLOUD_SINKHORN_TILES_WGSL,
  POINT_CLOUD_SINKHORN_UPDATE_BODY,
  POINT_CLOUD_SINKHORN_UPDATE_WGSL,
  POINT_CLOUD_SINKHORN_VALIDATE_ROWS_WGSL,
  POINT_CLOUD_SINKHORN_VALID_PARAMETERS_WGSL
} from './point-cloud-sinkhorn-wgsl';

// A packed reduction of <= 16,384 elements uses at most two levels and a publication, with one
// spare node for the primitive. There are three reductions per cloud (max, invalid count, sum).
const REDUCTION_NODE_ALLOWANCE = 4;
// Final cost uses a maximum reduction, a two-node shifted sum, and one scalar conversion.
const FINAL_COST_NODE_BOUND = REDUCTION_NODE_ALLOWANCE + 3;
export const POINT_CLOUD_SINKHORN_FIXED_NODE_BOUND =
  2 * (3 + 3 * REDUCTION_NODE_ALLOWANCE) + FINAL_COST_NODE_BOUND + 5;
// Four tile/merge pairs, the shared two-node diagnostic reduction, and the gate update.
export const POINT_CLOUD_SINKHORN_ITERATION_NODE_COUNT = 11;

function read(name: string, view: GraphDataView, type: 'f32' | 'u32' = 'f32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(name: string, view: GraphDataView, type: 'f32' | 'u32' = 'f32'): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

function getPartitionLayout(ownCount: number, otherCount: number) {
  const tileCount = Math.ceil(otherCount / POINT_CLOUD_SINKHORN_TILE_SIZE);
  const partitionCount = Math.min(tileCount, POINT_CLOUD_SINKHORN_MAXIMUM_PARTITIONS);
  return {
    partitionCount,
    tilesPerPartition: Math.ceil(tileCount / partitionCount),
    workgroupCount: ownCount * partitionCount
  };
}

export function getPointCloudSinkhornNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUPointCloudSinkhornProps>,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {sourcePositions, targetPositions, sourceMass, targetMass, parameters, output} = props;
  const {status, ...values} = output;
  validateGraphChunkBindingRanges(graph, id, {
    sourcePositions,
    targetPositions,
    sourceMass,
    targetMass,
    parameters,
    ...Object.fromEntries(Object.entries(values).map(([name, view]) => [`output.${name}`, view])),
    ...Object.fromEntries(
      Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
    )
  });
  const sourceCount = sourcePositions.length;
  const targetCount = targetPositions.length;
  const sourceLayout = getPartitionLayout(sourceCount, targetCount);
  const targetLayout = getPartitionLayout(targetCount, sourceCount);
  const sourceTileInvocations = sourceLayout.workgroupCount * POINT_CLOUD_SINKHORN_TILE_SIZE;
  const targetTileInvocations = targetLayout.workgroupCount * POINT_CLOUD_SINKHORN_TILE_SIZE;
  const partialLength =
    Math.max(sourceLayout.workgroupCount, targetLayout.workgroupCount) *
    POINT_CLOUD_SINKHORN_PARTIAL_STRIDE;
  const diagnosticCount = POINT_CLOUD_SINKHORN_DIAGNOSTIC_COUNT;
  const rowDiagnosticLength = sourceCount * POINT_CLOUD_SINKHORN_ROW_DIAGNOSTIC_STRIDE;
  const diagnosticRows = Math.max(sourceCount, targetCount);
  const reductionLayout = getRegressionTileLayout(diagnosticRows);
  const diagnosticPartialLength = reductionLayout.tileCount * diagnosticCount;
  const [diagnosticTileShape, diagnosticMergeShape] = getRowTileSumDispatchShapes(
    reductionLayout,
    diagnosticCount
  );
  const dispatchShapes = [
    [sourceTileInvocations, POINT_CLOUD_SINKHORN_TILE_SIZE],
    [sourceCount],
    [targetTileInvocations, POINT_CLOUD_SINKHORN_TILE_SIZE],
    [targetCount],
    diagnosticTileShape,
    diagnosticMergeShape
  ] as const;
  for (const [name, length] of Object.entries({
    partials: partialLength,
    sourceMassScratch: sourceCount,
    targetMassScratch: targetCount,
    rowDiagnostics: rowDiagnosticLength,
    rowLogCosts: sourceCount,
    diagnosticPartials: diagnosticPartialLength,
    diagnostics: diagnosticCount,
    state: POINT_CLOUD_SINKHORN_STATE_LENGTH,
    dispatch: 3 * dispatchShapes.length
  })) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      length * 4,
      'reduce sourcePositions.length or targetPositions.length'
    );
  }

  const nodes: GPUCommandNode<Parameters>[] = [];
  const floatView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const unsignedView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: POINT_CLOUD_SINKHORN_OPERATION,
    shapes: dispatchShapes
  });
  const addKernel = (
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${name}`,
        operation: POINT_CLOUD_SINKHORN_OPERATION,
        ...description
      })
    );

  const prepareCloud = (
    name: string,
    positions: GraphDataView<'float32x2'>,
    mass: GraphDataView<'float32'>
  ) => {
    const count = positions.length;
    const massBits = unsignedView(`${name}-mass-bits`, count);
    const invalidRows = unsignedView(`${name}-invalid-rows`, count);
    const maximum = unsignedView(`${name}-maximum-mass-bits`, 1);
    const invalidCount = unsignedView(`${name}-invalid-count`, 1);
    const relativeLogs = floatView(`${name}-relative-logs`, count);
    const relativeMass = floatView(`${name}-relative-mass`, count);
    const relativeTotal = floatView(`${name}-relative-total`, 1);
    const logMass = floatView(`${name}-log-mass`, count);
    const potential = floatView(`${name}-potential`, count);
    addKernel(`${name}-validate`, {
      variant: 'validate-rows',
      invocationCount: count,
      bindings: [
        read('positions', positions, 'u32'),
        read('inputMass', mass, 'u32'),
        write('massBits', massBits, 'u32'),
        write('invalidRows', invalidRows, 'u32')
      ],
      declarations: POINT_CLOUD_SINKHORN_VALIDATE_ROWS_WGSL,
      body: /* wgsl */ `
  let bits = inputMass[inputMassOffset + index];
  let magnitude = bits & 0x7fffffffu;
  var valid = magnitude == 0u;
  if (bits == magnitude && magnitude != 0u && magnitude < 0x7f800000u) {
    let positionOffset = positionsOffset + 2u * index;
    valid = validCoordinate(positions[positionOffset]) && validCoordinate(positions[positionOffset + 1u]);
  }
  massBits[massBitsOffset + index] = select(0u, magnitude, valid);
  invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);`
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}-maximum`,
        input: massBits,
        output: maximum,
        operation: 'max'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-${name}-invalid`,
        input: invalidRows,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    addKernel(`${name}-scale`, {
      variant: 'scale-masses',
      invocationCount: count,
      bindings: [
        read('massBits', massBits, 'u32'),
        read('maximumBits', maximum, 'u32'),
        write('relativeLogs', relativeLogs),
        write('relativeMass', relativeMass)
      ],
      declarations: POINT_CLOUD_SINKHORN_MASS_RATIO_WGSL,
      body: /* wgsl */ `
  let bits = massBits[massBitsOffset + index];
  var relativeLog = MASKED_LOG_MASS;
  var massRatio = 0.0;
  if (bits != 0u) {
    relativeLog = logMassRatio(bits, maximumBits[maximumBitsOffset]);
    massRatio = exp(relativeLog);
  }
  relativeLogs[relativeLogsOffset + index] = relativeLog;
  relativeMass[relativeMassOffset + index] = massRatio;`
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}-total`,
        input: relativeMass,
        output: relativeTotal,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    addKernel(`${name}-normalize`, {
      variant: 'normalize-masses',
      invocationCount: count,
      bindings: [
        read('relativeLogs', relativeLogs),
        read('relativeTotal', relativeTotal),
        write('logMass', logMass),
        write('potential', potential)
      ],
      declarations: POINT_CLOUD_SINKHORN_NORMALIZE_WGSL,
      body: /* wgsl */ `
  var value = relativeLogs[relativeLogsOffset + index];
  if (value != MASKED_LOG_MASS) {
    value -= log(relativeTotal[relativeTotalOffset]);
  }
  logMass[logMassOffset + index] = value;
  potential[potentialOffset + index] = 0.0;`
    });
    return {positions, maximum, invalidCount, logMass, potential};
  };

  const sourceCloud = prepareCloud('source', sourcePositions, sourceMass);
  const targetCloud = prepareCloud('target', targetPositions, targetMass);
  const state = unsignedView('state', POINT_CLOUD_SINKHORN_STATE_LENGTH);
  const partials = floatView('partials', partialLength);
  const rowDiagnostics = floatView('row-diagnostics', rowDiagnosticLength);
  const diagnosticPartials = floatView('diagnostic-partials', diagnosticPartialLength);
  const diagnostics = floatView('diagnostics', diagnosticCount);
  const sourceMarginal = floatView('source-marginal', sourceCount);
  const targetMarginal = floatView('target-marginal', targetCount);
  const targetError = floatView('target-error', targetCount);
  const rowLogCosts = floatView('row-log-costs', sourceCount);

  addKernel('initialize', {
    invocationCount: 1,
    bindings: [
      read('sourceMaximum', sourceCloud.maximum, 'u32'),
      read('targetMaximum', targetCloud.maximum, 'u32'),
      read('sourceInvalid', sourceCloud.invalidCount, 'u32'),
      read('targetInvalid', targetCloud.invalidCount, 'u32'),
      read('parameters', parameters),
      write('state', state, 'u32'),
      gate.binding
    ],
    declarations: POINT_CLOUD_SINKHORN_STATE_WGSL + POINT_CLOUD_SINKHORN_VALID_PARAMETERS_WGSL,
    body: /* wgsl */ `
  let invalidCount = sourceInvalid[sourceInvalidOffset] + targetInvalid[targetInvalidOffset];
  let valid = invalidCount == 0u && sourceMaximum[sourceMaximumOffset] != 0u &&
    targetMaximum[targetMaximumOffset] != 0u &&
    validParameters(
      parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u], bitcast<u32>(parameters[parametersOffset + 3u])
    );
  state[stateOffset + VALIDITY] = select(0u, 1u, valid);
  state[stateOffset + INVALID_COUNT] = invalidCount;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + CONVERGED] = 0u;
  if (valid) {
    ${gate.armWGSL}
  } else {
    ${gate.disarmWGSL}
  }`
  });

  const addPairPass = (
    name: string,
    own: typeof sourceCloud,
    other: typeof targetCloud,
    layout: ReturnType<typeof getPartitionLayout>,
    tileSlot: number,
    mergeSlot: number,
    pass: 'update' | 'measure-source' | 'measure-target'
  ) => {
    const measureCost = pass === 'measure-source';
    addKernel(`${name}-tiles`, {
      variant: 'log-sum-exp-tiles',
      invocationCount: layout.workgroupCount * POINT_CLOUD_SINKHORN_TILE_SIZE,
      workgroupSize: POINT_CLOUD_SINKHORN_TILE_SIZE,
      guardIndex: false,
      ...gate.getGate(tileSlot),
      bindings: [
        read('ownPositions', own.positions),
        read('otherPositions', other.positions),
        read('ownLogMass', own.logMass),
        read('otherLogMass', other.logMass),
        read('ownPotential', own.potential),
        read('otherPotential', other.potential),
        read('parameters', parameters),
        write('partials', partials)
      ],
      constants: {
        PARTITION_COUNT: layout.partitionCount,
        TILES_PER_PARTITION: layout.tilesPerPartition,
        OPPOSITE_COUNT: other.positions.length,
        MEASURE_COUPLING: Number(pass !== 'update'),
        MEASURE_COST: Number(measureCost)
      },
      declarations: POINT_CLOUD_SINKHORN_TILES_WGSL,
      body: POINT_CLOUD_SINKHORN_TILES_BODY
    });
    const mergeBindings = [read('partials', partials)];
    let declarations: string = POINT_CLOUD_SINKHORN_UPDATE_WGSL;
    let body: string = POINT_CLOUD_SINKHORN_UPDATE_BODY;
    switch (pass) {
      case 'update':
        mergeBindings.push(write('ownPotential', own.potential));
        break;
      case 'measure-target':
        mergeBindings.push(
          read('ownLogMass', own.logMass),
          write('targetMarginal', targetMarginal),
          write('targetError', targetError)
        );
        body = POINT_CLOUD_SINKHORN_MEASURE_TARGET_BODY;
        break;
      case 'measure-source':
        mergeBindings.push(
          read('ownLogMass', own.logMass),
          write('sourceMarginal', sourceMarginal),
          write('rowLogCosts', rowLogCosts),
          write('rowDiagnostics', rowDiagnostics)
        );
        declarations = POINT_CLOUD_SINKHORN_MEASURE_WGSL;
        body = POINT_CLOUD_SINKHORN_MEASURE_BODY;
        break;
    }
    addKernel(`${name}-merge`, {
      variant: pass,
      invocationCount: own.positions.length,
      ...gate.getGate(mergeSlot),
      constants: {PARTITION_COUNT: layout.partitionCount},
      bindings: mergeBindings,
      declarations,
      body
    });
  };

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const prefix = `iteration-${iteration}`;
    addPairPass(`${prefix}-rows`, sourceCloud, targetCloud, sourceLayout, 0, 1, 'update');
    addPairPass(`${prefix}-columns`, targetCloud, sourceCloud, targetLayout, 2, 3, 'update');
    addPairPass(
      `${prefix}-measure-source`,
      sourceCloud,
      targetCloud,
      sourceLayout,
      0,
      1,
      'measure-source'
    );
    addPairPass(
      `${prefix}-measure-target`,
      targetCloud,
      sourceCloud,
      targetLayout,
      2,
      3,
      'measure-target'
    );
    nodes.push(
      ...getRowTileSumNodes(graph, {
        id: `${id}-${prefix}-diagnostics`,
        operation: POINT_CLOUD_SINKHORN_OPERATION,
        variant: 'diagnostics',
        rowCount: diagnosticRows,
        layout: reductionLayout,
        sumCount: diagnosticCount,
        bindings: [read('rowDiagnostics', rowDiagnostics), read('targetError', targetError)],
        declarations: /* wgsl */ `
const SOURCE_COUNT: u32 = ${sourceCount}u;
const TARGET_COUNT: u32 = ${targetCount}u;
const ROW_DIAGNOSTIC_STRIDE: u32 = ${POINT_CLOUD_SINKHORN_ROW_DIAGNOSTIC_STRIDE}u;
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (row < SOURCE_COUNT) {
    let base = rowDiagnosticsOffset + row * ROW_DIAGNOSTIC_STRIDE;
    (*terms)[0] += rowDiagnostics[base];
    (*terms)[1] += rowDiagnostics[base + 1u];
  }
  if (row < TARGET_COUNT) {
    (*terms)[2] += targetError[targetErrorOffset + row];
  }
}`,
        partial: diagnosticPartials,
        output: diagnostics,
        tileGate: gate.getGate(4),
        mergeGate: gate.getGate(5)
      })
    );
    // The gate writer itself cannot also use the gate as an indirect argument.
    addKernel(`${prefix}-check`, {
      variant: 'check-convergence',
      invocationCount: 1,
      bindings: [
        read('parameters', parameters),
        read('diagnostics', diagnostics),
        write('state', state, 'u32'),
        gate.binding
      ],
      declarations: POINT_CLOUD_SINKHORN_STATE_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  if (state[stateOffset + VALIDITY] == 0u || state[stateOffset + CONVERGED] != 0u) {
    return;
  }
  state[stateOffset + ITERATION_COUNT] += 1u;
  let sourceError = diagnostics[diagnosticsOffset];
  let badRows = diagnostics[diagnosticsOffset + 1u];
  let targetError = diagnostics[diagnosticsOffset + 2u];
  if (badRows != 0.0 || !isFiniteValue(sourceError) || !isFiniteValue(targetError)) {
    state[stateOffset + VALIDITY] = 0u;
    ${gate.disarmWGSL}
  } else if (max(sourceError, targetError) <= parameters[parametersOffset + 1u]) {
    state[stateOffset + CONVERGED] = 1u;
    ${gate.disarmWGSL}
  }`
    });
  }

  // Retain row costs in log space through the last sweep, then sum on an independent
  // global cost scale. Several individually subnormal row costs can make a normal total.
  const maximumLogCost = floatView('maximum-log-cost', 1);
  const shiftedCostSum = floatView('shifted-cost-sum', 1);
  const finalCost = floatView('final-cost', 1);
  nodes.push(
    ...new GPUReduction({
      id: `${id}-find-maximum-log-cost`,
      input: rowLogCosts,
      output: maximumLogCost,
      operation: 'max'
    }).getCommandNodes(graph),
    ...getRowTileSumNodes(graph, {
      id: `${id}-sum-shifted-costs`,
      operation: POINT_CLOUD_SINKHORN_OPERATION,
      variant: 'sum-shifted-costs',
      rowCount: sourceCount,
      layout: getRegressionTileLayout(sourceCount),
      sumCount: 1,
      bindings: [
        read('state', state, 'u32'),
        read('rowLogCosts', rowLogCosts),
        read('maximumLogCost', maximumLogCost)
      ],
      declarations: /* wgsl */ `
${POINT_CLOUD_SINKHORN_STATE_WGSL}
${POINT_CLOUD_SINKHORN_EMPTY_LOG_COST_WGSL}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (state[stateOffset + VALIDITY] != 0u) {
    let logCost = rowLogCosts[rowLogCostsOffset + row];
    if (logCost != EMPTY_LOG_COST) {
      (*terms)[0] += exp(logCost - maximumLogCost[maximumLogCostOffset]);
    }
  }
}`,
      // The residual reduction has at least as many tiles and uses three words per tile.
      partial: diagnosticPartials,
      output: shiftedCostSum
    })
  );
  addKernel('finalize-cost', {
    invocationCount: 1,
    bindings: [
      write('state', state, 'u32'),
      read('maximumLogCost', maximumLogCost),
      read('shiftedCostSum', shiftedCostSum),
      write('finalCost', finalCost)
    ],
    declarations:
      POINT_CLOUD_SINKHORN_STATE_WGSL +
      POINT_CLOUD_SINKHORN_LOG_COST_RANGE_WGSL +
      IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
  finalCost[finalCostOffset] = 0.0;
  if (state[stateOffset + VALIDITY] == 0u || shiftedCostSum[shiftedCostSumOffset] == 0.0) {
    return;
  }
  let logCost = maximumLogCost[maximumLogCostOffset] + log(shiftedCostSum[shiftedCostSumOffset]);
  if (!isFiniteValue(logCost) || logCost > LOG_MAXIMUM_FINITE_COST) {
    state[stateOffset + VALIDITY] = 0u;
    state[stateOffset + CONVERGED] = 0u;
    return;
  }
  if (logCost >= LOG_MINIMUM_NORMAL_COST) {
    var cost = 0.0;
    if (logCost < LOG_MINIMUM_NORMAL_COST + 1.0) {
      // The rounded log of the smallest normal can exponentiate to a subnormal.
      // Exponentiate the offset from that threshold and apply the power of two separately.
      cost = ldexp(max(1.0, exp(logCost - LOG_MINIMUM_NORMAL_COST)), -126);
    } else {
      cost = exp(logCost);
    }
    if (!isFiniteValue(cost)) {
      state[stateOffset + VALIDITY] = 0u;
      state[stateOffset + CONVERGED] = 0u;
      return;
    }
    finalCost[finalCostOffset] = cost;
  }`
  });

  for (const side of ['source', 'target'] as const) {
    const isSource = side === 'source';
    const cloud = isSource ? sourceCloud : targetCloud;
    addKernel(`publish-${side}`, {
      variant: `publish-${side}`,
      invocationCount: cloud.positions.length,
      bindings: [
        read('state', state, 'u32'),
        read('logMass', cloud.logMass),
        read('potential', cloud.potential),
        read('marginal', isSource ? sourceMarginal : targetMarginal),
        write('outputLogMass', output[`${side}LogMass`]),
        write('outputPotential', output[`${side}Potential`]),
        write('outputMarginal', output[`${side}Marginal`])
      ],
      declarations: POINT_CLOUD_SINKHORN_STATE_WGSL + GET_QUIET_NAN_SEEDED_WGSL,
      body: /* wgsl */ `
  let valid = state[stateOffset + VALIDITY];
  var rowLogMass = getQuietNaN(valid);
  var rowPotential = rowLogMass;
  var rowMarginal = rowLogMass;
  if (valid != 0u) {
    rowLogMass = logMass[logMassOffset + index];
    rowPotential = potential[potentialOffset + index];
    rowMarginal = marginal[marginalOffset + index];
  }
  outputLogMass[outputLogMassOffset + index] = rowLogMass;
  outputPotential[outputPotentialOffset + index] = rowPotential;
  outputMarginal[outputMarginalOffset + index] = rowMarginal;`
    });
  }

  addKernel('publish-values', {
    invocationCount: 1,
    bindings: [
      read('state', state, 'u32'),
      read('diagnostics', diagnostics),
      read('finalCost', finalCost),
      write('validity', output.validity, 'u32'),
      write('marginalError', output.marginalError),
      write('transportCost', output.transportCost)
    ],
    declarations: POINT_CLOUD_SINKHORN_STATE_WGSL + GET_QUIET_NAN_SEEDED_WGSL,
    body: /* wgsl */ `
  let valid = state[stateOffset + VALIDITY];
  validity[validityOffset] = valid;
  var error = getQuietNaN(valid);
  var cost = error;
  if (valid != 0u) {
    error = max(diagnostics[diagnosticsOffset], diagnostics[diagnosticsOffset + 2u]);
    cost = finalCost[finalCostOffset];
  }
  marginalError[marginalErrorOffset] = error;
  transportCost[transportCostOffset] = cost;`
  });

  addKernel('publish-status', {
    invocationCount: 1,
    bindings: [
      read('state', state, 'u32'),
      write('converged', status.converged, 'u32'),
      write('iterationCount', status.iterationCount, 'u32'),
      write('iterationLimitReached', status.iterationLimitReached, 'u32'),
      write('invalidCount', status.invalidCount, 'u32')
    ],
    declarations: POINT_CLOUD_SINKHORN_STATE_WGSL,
    body: /* wgsl */ `
  let valid = state[stateOffset + VALIDITY];
  let solved = state[stateOffset + CONVERGED];
  converged[convergedOffset] = solved;
  iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid != 0u && solved == 0u);
  invalidCount[invalidCountOffset] = state[stateOffset + INVALID_COUNT];`
  });
  return nodes;
}
