// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getStopTourArcWGSL,
  STOP_TOUR_LAYOUT_WGSL,
  STOP_TOUR_RECORDS_WGSL,
  STOP_TOUR_REDUCE_BODY,
  STOP_TOUR_SCORE_WGSL
} from '../stop-tour/stop-tour-kernels';
import {STOP_TOUR_RECORD_WORD_COUNT} from '../stop-tour/stop-tour-parameters';
import type {GPUVehicleRelocation} from './gpu-vehicle-relocation';
import {
  RELOCATION_LAYOUT_WGSL,
  RELOCATION_MOVE_WGSL,
  RELOCATION_PREPARE_BODY,
  RELOCATION_PUBLISH_COST_WGSL,
  RELOCATION_ROUND_WGSL,
  RELOCATION_SCORE_WGSL
} from './vehicle-relocation-kernels';
import {
  GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
  RELOCATION_OPERATION,
  type getRelocationShape
} from './vehicle-relocation-parameters';

function readBinding(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function writeBinding(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}

/** Declares one scoring pass and publishes its result without a CPU readback. @internal */
export function getVehicleRelocationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  relocation: GPUVehicleRelocation,
  shape: ReturnType<typeof getRelocationShape>
): GPUCommandNode<Parameters>[] {
  const {id, props, vehicleCount} = relocation;
  const {matrix, customerRows, routeOffsets, vehicleCapacities, customerDemands, output} = props;
  const {customerCount, gapCount, levels} = shape;
  const makeScratch = (role: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${role}`, 'uint32', length);
  const seed = makeScratch('seed', shape.seedWordCount);
  const records = makeScratch('records', shape.recordCount * STOP_TOUR_RECORD_WORD_COUNT);
  const seedRead = readBinding('seedData', seed);
  const seedWrite = writeBinding('seedData', seed);
  const recordsRead = readBinding('records', records);
  const recordsWrite = writeBinding('records', records);
  const arcs = readBinding('arcCosts', matrix.values);
  const customers = readBinding('customerRows', customerRows);
  const offsets = readBinding('routeOffsets', routeOffsets);
  const capacities = readBinding('vehicleCapacities', vehicleCapacities);
  const arcsWGSL = getStopTourArcWGSL(matrix.rowCount, matrix.direction === 'target-to-start');
  const shapeWGSL = /* wgsl */ `
${RELOCATION_LAYOUT_WGSL}
const CUSTOMER_COUNT: u32 = ${customerCount}u;
const VEHICLE_COUNT: u32 = ${vehicleCount}u;
const GAP_COUNT: u32 = ${gapCount}u;
const SOURCE_VEHICLE_WORD: u32 = ${shape.sourceVehicleWord}u;
const SOURCE_DEMAND_WORD: u32 = ${shape.sourceDemandWord}u;
const GAP_VEHICLE_WORD: u32 = ${shape.gapVehicleWord}u;
`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: RELOCATION_OPERATION,
        variant: name,
        ...kernel
      })
    );

  add('validate-matrix', {
    bindings: [
      seedWrite,
      readBinding('startNodes', matrix.startNodes),
      readBinding('targetNodes', matrix.targetNodes!),
      ...(matrix.converged ? [readBinding('matrixConverged', matrix.converged)] : []),
      ...(matrix.sourceComplete ? [readBinding('sourceComplete', matrix.sourceComplete)] : [])
    ],
    invocationCount: 1,
    declarations:
      STOP_TOUR_LAYOUT_WGSL + RELOCATION_LAYOUT_WGSL + `const STOP_COUNT = ${matrix.rowCount}u;`,
    body: /* wgsl */ `
  seedData[seedDataOffset + CODE_WORD] = MATRIX_INCOMPLETE;
  ${matrix.converged ? 'if (matrixConverged[matrixConvergedOffset] != 1u) { return; }' : ''}
  ${matrix.sourceComplete ? 'if (sourceComplete[sourceCompleteOffset] != 1u) { return; }' : ''}
  // contract-allow: checks the fixed compact axes of at most ${GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT} stops.
  for (var stop = 0u; stop < STOP_COUNT; stop++) {
    let node = startNodes[startNodesOffset + stop];
    if (node == NONE || node != targetNodes[targetNodesOffset + stop]) {
      seedData[seedDataOffset + CODE_WORD] = INVALID_MATRIX_AXES;
      return;
    }
  }
  seedData[seedDataOffset + CODE_WORD] = SUCCESS;
`
  });

  add('prepare-tours', {
    bindings: [
      seedWrite,
      arcs,
      customers,
      offsets,
      capacities,
      readBinding('customerDemands', customerDemands)
    ],
    invocationCount: 1,
    declarations: STOP_TOUR_SCORE_WGSL + shapeWGSL + arcsWGSL,
    body: RELOCATION_PREPARE_BODY
  });

  add('score-relocations', {
    bindings: [
      seedRead,
      arcs,
      customers,
      offsets,
      capacities,
      recordsWrite,
      writeBinding('candidateDelta', output.candidateDelta),
      writeBinding('candidateValidity', output.candidateValidity)
    ],
    invocationCount: levels[0],
    declarations:
      STOP_TOUR_SCORE_WGSL +
      STOP_TOUR_RECORDS_WGSL +
      shapeWGSL +
      arcsWGSL +
      RELOCATION_MOVE_WGSL +
      RELOCATION_ROUND_WGSL +
      RELOCATION_SCORE_WGSL,
    body: /* wgsl */ `
  var score = getRelocationDelta(index);
  let valid = score.key != NONE;
  var rounded = INFINITY_BITS;
  if (valid) { rounded = getRelocationFloatBits(score.sum); }
  candidateDelta[candidateDeltaOffset + index] = rounded;
  candidateValidity[candidateValidityOffset + index] = u32(valid);
  if ((score.sum[SUM_WORDS - 1u] & DELTA_SIGN) == 0u) {
    // Only negative deltas enter selection. Diagnostics above include every feasible candidate.
    score.key = NONE;
  }
  // Flip the sign bit to order two's-complement costs by the shared unsigned comparator.
  score.sum[SUM_WORDS - 1u] ^= DELTA_SIGN;
  storeTourScore(index, score);
`
  });

  let inputBase = 0;
  for (let level = 1; level < levels.length; level++) {
    const inputCount = levels[level - 1];
    const outputBase = inputBase + inputCount;
    add(`reduce-relocations-${level}`, {
      bindings: [recordsWrite],
      invocationCount: levels[level],
      declarations: /* wgsl */ `
${STOP_TOUR_SCORE_WGSL}
${STOP_TOUR_RECORDS_WGSL}
override INPUT_BASE: u32;
override INPUT_COUNT: u32;
override OUTPUT_BASE: u32;
`,
      constants: {INPUT_BASE: inputBase, INPUT_COUNT: inputCount, OUTPUT_BASE: outputBase},
      body: STOP_TOUR_REDUCE_BODY
    });
    inputBase = outputBase;
  }
  const winningRecordWGSL = /* wgsl */ `
const WINNING_RECORD: u32 = ${inputBase}u;
fn getWinningKey() -> u32 {
  return records[recordsOffset + WINNING_RECORD * SCORE_WORDS + SUM_WORDS];
}
`;

  add('publish-customers', {
    bindings: [seedRead, recordsRead, customers, writeBinding('outCustomers', output.customerRows)],
    invocationCount: customerCount,
    declarations: STOP_TOUR_LAYOUT_WGSL + shapeWGSL + RELOCATION_MOVE_WGSL + winningRecordWGSL,
    body: /* wgsl */ `
  outCustomers[outCustomersOffset + index] = NONE;
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return; }
  let key = getWinningKey();
  var inputPosition = index;
  if (key != NONE) {
    let decodedRelocation = decodeRelocation(key);
    let insertion = decodedRelocation.gapPosition -
      u32(decodedRelocation.sourcePosition < decodedRelocation.gapPosition);
    if (index == insertion) {
      inputPosition = decodedRelocation.sourcePosition;
    } else {
      let remainingPosition = index - u32(index > insertion);
      inputPosition = remainingPosition + u32(remainingPosition >= decodedRelocation.sourcePosition);
    }
  }
  outCustomers[outCustomersOffset + index] = customerRows[customerRowsOffset + inputPosition];
`
  });

  add('publish-routes', {
    bindings: [
      seedRead,
      recordsRead,
      offsets,
      writeBinding('outOffsets', output.routeOffsets),
      writeBinding('outLoads', output.routeLoads)
    ],
    invocationCount: vehicleCount + 1,
    declarations: STOP_TOUR_LAYOUT_WGSL + shapeWGSL + RELOCATION_MOVE_WGSL + winningRecordWGSL,
    body: /* wgsl */ `
  var offset = NONE;
  var load = NONE;
  if (seedData[seedDataOffset + CODE_WORD] == SUCCESS) {
    offset = routeOffsets[routeOffsetsOffset + index];
    if (index < VEHICLE_COUNT) { load = seedData[seedDataOffset + SEED_LOAD_WORD + index]; }
    let key = getWinningKey();
    if (key != NONE) {
      let decodedRelocation = decodeRelocation(key);
      offset = offset + u32(decodedRelocation.destinationVehicle < index) -
        u32(decodedRelocation.sourceVehicle < index);
      let demand = seedData[seedDataOffset + SOURCE_DEMAND_WORD + decodedRelocation.sourcePosition];
      if (index == decodedRelocation.destinationVehicle) { load += demand; }
      if (index == decodedRelocation.sourceVehicle) { load -= demand; }
    }
  }
  outOffsets[outOffsetsOffset + index] = offset;
  if (index < VEHICLE_COUNT) { outLoads[outLoadsOffset + index] = load; }
`
  });

  add('publish-summary', {
    bindings: [
      seedRead,
      recordsRead,
      writeBinding('outCost', output.cost),
      writeBinding('outMove', output.selectedMove),
      writeBinding('outValidity', output.validity),
      writeBinding('outComplete', output.status.complete),
      writeBinding('outCode', output.status.code)
    ],
    invocationCount: 1,
    declarations:
      STOP_TOUR_SCORE_WGSL +
      RELOCATION_LAYOUT_WGSL +
      winningRecordWGSL +
      RELOCATION_ROUND_WGSL +
      RELOCATION_PUBLISH_COST_WGSL,
    body: /* wgsl */ `
  let code = seedData[seedDataOffset + CODE_WORD];
  let valid = code == SUCCESS;
  var cost = INFINITY_BITS;
  var key = NONE;
  if (valid) {
    key = getWinningKey();
    cost = getRelocationCost(key);
  }
  outCost[outCostOffset] = cost;
  outMove[outMoveOffset] = key;
  outValidity[outValidityOffset] = u32(valid);
  outComplete[outCompleteOffset] = u32(valid);
  outCode[outCodeOffset] = code;
`
  });
  return nodes;
}
