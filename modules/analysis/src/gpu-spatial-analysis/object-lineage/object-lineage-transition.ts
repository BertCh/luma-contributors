// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {CONFLATION_GROUP_MEMBERSHIP_WGSL} from '../feature-conflation/feature-conflation-components';
import {CONFLATION_PARAMETER_CHECK_WGSL} from '../feature-conflation/feature-conflation-parameters';
import {
  LINEAGE_WGSL,
  STORE_EVENT_WGSL,
  STRUCTURAL_FEATURE_WGSL,
  TRANSITION_WGSL,
  type AddLineageKernel,
  read,
  write
} from './object-lineage-kernels';
import type {GPUObjectLineageTransition} from './object-lineage-types';

export function addObjectLineageTransition<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  addKernel: AddLineageKernel<Parameters>,
  {
    id,
    epoch,
    transition,
    leftCount,
    rightCount,
    leftOffset,
    rightOffset,
    eventOffset,
    lineageIds,
    state,
    eventCounts,
    eventRecords
  }: {
    id: string;
    epoch: number;
    transition: GPUObjectLineageTransition;
    leftCount: number;
    rightCount: number;
    leftOffset: number;
    rightOffset: number;
    eventOffset: number;
    lineageIds: GraphDataView<'uint32'>;
    state: GraphDataView<'uint32'>;
    eventCounts: GraphDataView<'uint32'>;
    eventRecords: GraphDataView<'uint32'>;
  }
): void {
  const {conflation, parameters} = transition;
  const {status} = conflation;
  const pairCapacity = conflation.leftRows.length;
  const vertexCount = leftCount + rightCount;
  const name = `epoch-${epoch}`;
  const add: AddLineageKernel<Parameters> = (variant, options) =>
    addKernel(`${name}-${variant}`, options);
  const readParameters = read('parameters', parameters, 'f32');
  const writeState = write('state', state, 'atomic<u32>');
  const eventWrites = [write('eventCounts', eventCounts), write('eventRecords', eventRecords)];
  const words = (suffix: string, length: number) =>
    createTransientView(graph, `${id}-${name}-${suffix}`, 'uint32', Math.max(1, length));
  const featureEvidence = words('feature-evidence', vertexCount * 3);
  const componentCounts = words('component-counts', leftCount * 2);
  const featureWork = words('feature-work', vertexCount * 3);
  const pairEvidence = words('pair-evidence', pairCapacity * 4);
  const sizes = /* wgsl */ `
const LEFT_COUNT: u32 = ${leftCount}u;
const RIGHT_COUNT: u32 = ${rightCount}u;
const LEFT_OBSERVATION: u32 = ${leftOffset}u;
const RIGHT_OBSERVATION: u32 = ${rightOffset}u;
const EVENT_OFFSET: u32 = ${eventOffset}u;
const EPOCH: u32 = ${epoch}u;
`;
  const common = LINEAGE_WGSL + TRANSITION_WGSL + sizes;

  add('check-input', {
    invocationCount: 1,
    bindings: [
      read('pairCount', status.count),
      read('requiredPairs', status.requiredCount),
      read('pairOverflow', status.overflow),
      read('inputComplete', status.complete),
      read('inputApproximation', status.approximation),
      readParameters,
      writeState
    ],
    declarations: LINEAGE_WGSL + CONFLATION_GROUP_MEMBERSHIP_WGSL,
    body: `let count = pairCount[pairCountOffset];
  if (count > ${pairCapacity}u || requiredPairs[requiredPairsOffset] != count ||
      pairOverflow[pairOverflowOffset] != 0u || inputComplete[inputCompleteOffset] != 1u ||
      !(${CONFLATION_PARAMETER_CHECK_WGSL})) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  }
  atomicOr(&state[stateOffset + APPROXIMATION], u32(inputApproximation[inputApproximationOffset] != 0u));`
  });

  add('initialize', {
    invocationCount: Math.max(1, vertexCount),
    bindings: [write('componentCounts', componentCounts), write('featureWork', featureWork)],
    declarations: common,
    body: `if (index < LEFT_COUNT) {
    componentCounts[componentCountsOffset + index * 2u] = 0u;
    componentCounts[componentCountsOffset + index * 2u + 1u] = 0u;
  }
  if (index < LEFT_COUNT + RIGHT_COUNT) {
    let address = featureWorkOffset + index * 3u;
    featureWork[address + DEGREE_WORD] = 0u;
    featureWork[address + PREFERRED_WORD] = NO_ROW;
    featureWork[address + INHERITED_WORD] = NO_ROW;
  }`
  });

  for (const side of ['left', 'right'] as const) {
    const isLeft = side === 'left';
    const rowCount = isLeft ? leftCount : rightCount;
    if (rowCount === 0) continue;
    const features = conflation[side];
    add(`read-${side}-features`, {
      invocationCount: rowCount,
      bindings: [
        read('matches', features.matchRows),
        read('components', features.componentRows),
        read('classes', features.changeClasses),
        read('validity', features.validity),
        write('featureEvidence', featureEvidence),
        write('componentCounts', componentCounts, 'atomic<u32>'),
        writeState
      ],
      declarations: common,
      body: `let node = index + ${isLeft ? '0u' : 'LEFT_COUNT'};
  let address = featureEvidenceOffset + node * 3u;
  let matchRow = matches[matchesOffset + index];
  let component = components[componentsOffset + index];
  let changeClass = classes[classesOffset + index];
  if (validity[validityOffset + index] == 0u ||
      (matchRow != NO_ROW && matchRow >= ${isLeft ? 'RIGHT_COUNT' : 'LEFT_COUNT'}) ||
      (component != NO_ROW && component >= LEFT_COUNT) || changeClass > CONFLATION_MAXIMUM_CLASS) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
    featureEvidence[address] = NO_ROW;
    featureEvidence[address + 1u] = NO_ROW;
    featureEvidence[address + 2u] = CONFLATION_UNCHANGED;
    return;
  }
  featureEvidence[address] = matchRow;
  featureEvidence[address + 1u] = component;
  featureEvidence[address + 2u] = changeClass;
  if (component != NO_ROW) {
    atomicAdd(&componentCounts[componentCountsOffset + component * 2u + ${isLeft ? 0 : 1}u], 1u);
  }`
    });
  }

  if (pairCapacity > 0) {
    add('select-pairs', {
      invocationCount: pairCapacity,
      bindings: [
        read('pairCount', status.count),
        read('leftRows', conflation.leftRows),
        read('rightRows', conflation.rightRows),
        read('scores', conflation.scores),
        readParameters,
        read('featureEvidence', featureEvidence),
        read('componentCounts', componentCounts),
        write('pairEvidence', pairEvidence)
      ],
      declarations:
        common +
        CONFLATION_GROUP_MEMBERSHIP_WGSL +
        STRUCTURAL_FEATURE_WGSL +
        /* wgsl */ `
fn isUnitIntervalEvidence(bits: u32) -> bool {
  // Nonnegative f32 values are ordered by their bits. Either sign of zero is accepted.
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`,
      body: `let address = pairEvidenceOffset + index * 4u;
  pairEvidence[address] = NO_PAIR;
  if (index >= pairCount[pairCountOffset]) { return; }
  let leftRow = leftRows[leftRowsOffset + index];
  let rightRow = rightRows[rightRowsOffset + index];
  if (leftRow >= LEFT_COUNT || rightRow >= RIGHT_COUNT) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }
  // Conflation publishes a unique lexicographically ordered candidate prefix.
  if (index > 0u) {
    let previousLeft = leftRows[leftRowsOffset + index - 1u];
    let previousRight = rightRows[rightRowsOffset + index - 1u];
    if (previousLeft > leftRow || (previousLeft == leftRow && previousRight >= rightRow)) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
  }
  let leftComponent = getComponent(leftRow);
  let rightNode = LEFT_COUNT + rightRow;
  let rightComponent = getComponent(rightNode);
  let scoreAddress = scoresOffset + index * 3u;
  let overlapBits = scores[scoreAddress];
  let similarityBits = scores[scoreAddress + 2u];
  if (!isUnitIntervalEvidence(overlapBits) || !isUnitIntervalEvidence(similarityBits)) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }

  let overlap = bitcast<f32>(overlapBits);
  var pairKind = NO_PAIR;
  var confidenceBits = similarityBits;
  if (isConflationGroupEdge(overlap)) {
    if (leftComponent == NO_ROW || leftComponent != rightComponent) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    if (isStructural(leftComponent)) {
      pairKind = STRUCTURAL_PAIR;
      confidenceBits = overlapBits;
    }
  }
  let leftAddress = featureEvidenceOffset + leftRow * 3u;
  let rightAddress = featureEvidenceOffset + rightNode * 3u;
  let leftClaims = featureEvidence[leftAddress] == rightRow;
  let rightClaims = featureEvidence[rightAddress] == leftRow;
  if (leftClaims != rightClaims) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }
  if (leftClaims && pairKind != STRUCTURAL_PAIR) {
    // This reciprocal correspondence conflicts with the overlap graph.
    // Withhold the lineage, including the absence claims.
    if (isStructural(leftComponent) || isStructural(rightComponent)) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    let changeClass = featureEvidence[rightAddress + 2u];
    if (changeClass != featureEvidence[leftAddress + 2u] || changeClass > CONFLATION_RESHAPED) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    pairKind = select(
      select(UNCHANGED_PAIR, MOVE_PAIR, changeClass == CONFLATION_MOVED),
      MODIFY_PAIR,
      changeClass == CONFLATION_RESHAPED
    );
  }
  pairEvidence[address] = pairKind;
  pairEvidence[address + 1u] = leftRow;
  pairEvidence[address + 2u] = rightRow;
  pairEvidence[address + 3u] = confidenceBits;`
    });

    add('count-links', {
      invocationCount: pairCapacity,
      bindings: [
        read('pairEvidence', pairEvidence),
        write('featureWork', featureWork, 'atomic<u32>'),
        writeState
      ],
      declarations: common,
      body: `let address = pairEvidenceOffset + index * 4u;
  let pairKind = pairEvidence[address];
  if (pairKind == BAD_PAIR) { atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u); }
  if (pairKind < STRUCTURAL_PAIR) { return; }
  let leftRow = pairEvidence[address + 1u];
  let rightRow = pairEvidence[address + 2u];
  let leftAddress = featureWorkOffset + leftRow * 3u;
  let rightAddress = featureWorkOffset + (LEFT_COUNT + rightRow) * 3u;
  atomicAdd(&featureWork[leftAddress + DEGREE_WORD], 1u);
  atomicAdd(&featureWork[rightAddress + DEGREE_WORD], 1u);
  atomicMin(&featureWork[leftAddress + PREFERRED_WORD], rightRow);`
    });
  }

  if (leftCount > 0 && rightCount > 0) {
    add('offer-identities', {
      invocationCount: leftCount,
      bindings: [read('lineageIds', lineageIds), write('featureWork', featureWork, 'atomic<u32>')],
      declarations: common,
      body: `let leftAddress = featureWorkOffset + index * 3u;
  let successor = atomicLoad(&featureWork[leftAddress + PREFERRED_WORD]);
  if (successor != NO_ROW) {
    let rightAddress = featureWorkOffset + (LEFT_COUNT + successor) * 3u;
    atomicMin(&featureWork[rightAddress + INHERITED_WORD], lineageIds[lineageIdsOffset + LEFT_OBSERVATION + index]);
  }`
    });
  }

  for (const side of ['left', 'right'] as const) {
    const isLeft = side === 'left';
    const rowCount = isLeft ? leftCount : rightCount;
    if (rowCount === 0) continue;
    add(`publish-${side}-features`, {
      invocationCount: rowCount,
      bindings: [
        read('featureWork', featureWork),
        read('featureEvidence', featureEvidence),
        read('componentCounts', componentCounts),
        writeState,
        ...eventWrites,
        ...(isLeft ? [] : [write('lineageIds', lineageIds)])
      ],
      declarations: common + STORE_EVENT_WGSL + STRUCTURAL_FEATURE_WGSL,
      body: `let node = index + ${isLeft ? '0u' : 'LEFT_COUNT'};
  let address = featureWorkOffset + node * 3u;
  let isolated = featureWork[address + DEGREE_WORD] == 0u;
  let observation = index + ${isLeft ? 'LEFT_OBSERVATION' : 'RIGHT_OBSERVATION'};
  ${
    isLeft
      ? ''
      : `let inherited = featureWork[address + INHERITED_WORD];
  lineageIds[lineageIdsOffset + observation] = select(inherited, observation, inherited == NO_ROW);`
  }
  let hasMatch = featureEvidence[featureEvidenceOffset + node * 3u] != NO_ROW;
  if (isolated && (hasMatch || isStructural(getComponent(node)))) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  }
  let eventMask = select(0u, 1u << EVENT_${isLeft ? 'DISAPPEAR' : 'APPEAR'}, isolated);
  storeEvents(EVENT_OFFSET + node, EPOCH, eventMask,
    ${isLeft ? 'observation, NO_ROW' : 'NO_ROW, observation'}, 1.0);`
    });
  }

  if (pairCapacity > 0) {
    add('pair-events', {
      invocationCount: pairCapacity,
      bindings: [
        read('pairEvidence', pairEvidence),
        read('featureWork', featureWork),
        ...eventWrites
      ],
      declarations: common + STORE_EVENT_WGSL,
      body: `let slot = EVENT_OFFSET + LEFT_COUNT + RIGHT_COUNT + index;
  let address = pairEvidenceOffset + index * 4u;
  let pairKind = pairEvidence[address];
  if (pairKind < STRUCTURAL_PAIR || pairKind == UNCHANGED_PAIR) {
    eventCounts[eventCountsOffset + slot] = 0u;
    return;
  }
  let leftRow = pairEvidence[address + 1u];
  let rightRow = pairEvidence[address + 2u];
  var eventMask = 0u;
  if (pairKind == STRUCTURAL_PAIR) {
    let outgoing = featureWork[featureWorkOffset + leftRow * 3u + DEGREE_WORD];
    let incoming = featureWork[featureWorkOffset + (LEFT_COUNT + rightRow) * 3u + DEGREE_WORD];
    eventMask = select(0u, 1u << EVENT_SPLIT, outgoing > 1u) |
      select(0u, 1u << EVENT_MERGE, incoming > 1u);
  } else {
    eventMask = 1u << select(EVENT_MODIFY, EVENT_MOVE, pairKind == MOVE_PAIR);
  }
  storeEvents(slot, EPOCH, eventMask, LEFT_OBSERVATION + leftRow, RIGHT_OBSERVATION + rightRow,
    bitcast<f32>(pairEvidence[address + 3u]));`
    });
  }
}
