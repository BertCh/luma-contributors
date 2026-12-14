// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  MINIMUM_NORMAL_SURVEY_PROBABILITY,
  SURVEY_RESPONSE_STATUS_FIELDS
} from './continuous-survey-response-layout';
import type {GPUContinuousSurveyResponseProps} from './gpu-continuous-survey-response';

const OPERATION = 'GPUContinuousSurveyResponse';
const STATUS_COUNT = SURVEY_RESPONSE_STATUS_FIELDS.length;

export function createContinuousSurveyResponseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUContinuousSurveyResponseProps
): readonly GPUCommandNode<Parameters>[] {
  const {output} = props;
  const outputCapacity = output.sourceRows.length;
  const selectionStatus = createTransientView(
    graph,
    `${id}-selection-status`,
    'uint32',
    STATUS_COUNT
  );
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-select`,
      operation: OPERATION,
      variant: 'ordered-same-stratum-reserve',
      // The dispatch planner requires at least two lanes. The index guard leaves one active.
      workgroupSize: 2,
      // Reference tier: waves * capacity <= 1024, including the bounded identity scans.
      // contract-allow: single-invocation
      invocationCount: 1,
      bindings: [
        {name: 'waveStatus', view: props.waveStatus, type: 'u32', access: 'read'},
        {name: 'provenance', view: props.provenance, type: 'u32', access: 'read'},
        {name: 'strata', view: props.strata, type: 'u32', access: 'read'},
        {name: 'mask', view: props.mask, type: 'u32', access: 'read'},
        ...(props.frameIds
          ? [
              {
                name: 'frameIds',
                view: props.frameIds,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'sourceRows', view: output.sourceRows, type: 'u32', access: 'read_write'},
        {name: 'selectionStatus', view: selectionStatus, type: 'u32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
const WAVE_COUNT = ${props.waves}u;
const WAVE_CAPACITY = ${props.capacity}u;
const OUTPUT_CAPACITY = ${outputCapacity}u;
const STRATUM_COUNT = ${props.stratumCount}u;
const MISSING_ROW = 0xffffffffu;
fn roleOf(row: u32) -> u32 { return provenance[provenanceOffset + 4u * row + 3u]; }
fn stratumOf(row: u32) -> u32 { return strata[strataOffset + row]; }
${
  props.frameIds
    ? `fn sameUnit(first: u32, second: u32) -> bool {
  return stratumOf(first) == stratumOf(second) &&
    frameIds[frameIdsOffset + first] == frameIds[frameIdsOffset + second];
}`
    : ''
}
fn writeStatus(requiredCount: u32, unresolvedCount: u32, inputIncomplete: u32) {
  let count = min(requiredCount, OUTPUT_CAPACITY);
  let overflow = select(0u, 1u, requiredCount > OUTPUT_CAPACITY);
  let complete = select(0u, 1u, (overflow | unresolvedCount | inputIncomplete) == 0u);
  ${SURVEY_RESPONSE_STATUS_FIELDS.map(
    (field, word) => `selectionStatus[selectionStatusOffset + ${word}u] = ${field};`
  ).join('\n  ')}
}
fn isUsableWave(wave: u32) -> bool {
  let statusWord = waveStatusOffset + 4u * wave;
  let written = waveStatus[statusWord];
  let required = waveStatus[statusWord + 1u];
  let expectedRandomCount = waveStatus[statusWord + 2u];
  if (waveStatus[statusWord + 3u] != 0u || written != required ||
      written > WAVE_CAPACITY || expectedRandomCount > written) {
    return false;
  }
  var randomCount = 0u;
  for (var slot = 0u; slot < written; slot++) {
    let row = wave * WAVE_CAPACITY + slot;
    let role = roleOf(row);
    if (role == 2u) { continue; }
    if (role != select(1u, 0u, wave == 0u) || stratumOf(row) >= STRATUM_COUNT
        ${props.frameIds ? '|| frameIds[frameIdsOffset + row] == MISSING_ROW' : ''}) {
      return false;
    }
    randomCount++;
    ${
      props.frameIds
        ? `if (wave == 0u) {
      for (var previous = 0u; previous < slot; previous++) {
        if (roleOf(previous) == 0u && sameUnit(previous, row)) { return false; }
      }
    }`
        : ''
    }
  }
  return randomCount == expectedRandomCount;
}`,
      body: /* wgsl */ `
  for (var slot = 0u; slot < OUTPUT_CAPACITY; slot++) {
    sourceRows[sourceRowsOffset + slot] = MISSING_ROW;
  }
  var usableWaveCount = 0u;
  // Later reserves cannot be substituted ahead of an unreadable earlier reserve.
  for (var wave = 0u; wave < WAVE_COUNT; wave++) {
    if (!isUsableWave(wave)) { break; }
    usableWaveCount++;
  }
  if (usableWaveCount == 0u) {
    writeStatus(0u, 0u, 1u);
    return;
  }
  var quota: array<u32, ${props.stratumCount}>;
  let primaryWritten = waveStatus[waveStatusOffset];
  for (var slot = 0u; slot < primaryWritten; slot++) {
    if (roleOf(slot) == 0u) { quota[stratumOf(slot)]++; }
  }

  // The final accepted count is bounded by primary legacy rows plus all primary quotas.
  // This also bounds the chosenRows prefix when output storage is smaller.
  var requiredCount = 0u;
  var filled: array<u32, ${props.stratumCount}>;
  ${props.frameIds ? `var chosenRows: array<u32, ${props.capacity}>;` : ''}
  for (var wave = 0u; wave < usableWaveCount; wave++) {
    let written = waveStatus[waveStatusOffset + 4u * wave];
    for (var slot = 0u; slot < written; slot++) {
      let row = wave * WAVE_CAPACITY + slot;
      if (roleOf(row) == 2u) {
        if (wave == 0u) {
          if (requiredCount < OUTPUT_CAPACITY) {
            sourceRows[sourceRowsOffset + requiredCount] = row;
          }
          ${props.frameIds ? 'chosenRows[requiredCount] = row;' : ''}
          requiredCount++;
        }
        continue;
      }
      let stratum = stratumOf(row);
      if (mask[maskOffset + row] == 0u || filled[stratum] >= quota[stratum]) { continue; }
      ${
        props.frameIds
          ? `if (wave != 0u) {
        var duplicate = false;
        for (var previous = 0u; previous < requiredCount; previous++) {
          let chosen = chosenRows[previous];
          if (roleOf(chosen) != 2u && sameUnit(chosen, row)) {
            duplicate = true;
            break;
          }
        }
        if (duplicate) { continue; }
      }
      chosenRows[requiredCount] = row;`
          : ''
      }
      if (requiredCount < OUTPUT_CAPACITY) {
        sourceRows[sourceRowsOffset + requiredCount] = row;
      }
      requiredCount++;
      filled[stratum]++;
    }
  }

  var unresolvedCount = 0u;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    unresolvedCount += quota[stratum] - filled[stratum];
  }
  writeStatus(requiredCount, unresolvedCount, select(0u, 1u, usableWaveCount != WAVE_COUNT));`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-provenance`,
      operation: OPERATION,
      variant: 'selected-stratum-and-probability',
      invocationCount: outputCapacity,
      bindings: [
        {name: 'provenance', view: props.provenance, type: 'u32', access: 'read'},
        {name: 'strata', view: props.strata, type: 'u32', access: 'read'},
        ...(props.inclusionProbabilities
          ? [
              {
                name: 'probabilities',
                view: props.inclusionProbabilities,
                type: 'f32' as const,
                access: 'read' as const
              },
              {
                name: 'selectionStatus',
                view: selectionStatus,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'sourceRows', view: output.sourceRows, type: 'u32', access: 'read'},
        {name: 'selectedStrata', view: output.strata, type: 'u32', access: 'read_write'},
        {
          name: 'selectedProbabilities',
          view: output.inclusionProbabilities,
          type: 'f32',
          access: 'read_write'
        }
      ],
      declarations: props.inclusionProbabilities ? IS_FINITE_VALUE_WGSL : undefined,
      body: /* wgsl */ `
  let row = sourceRows[sourceRowsOffset + index];
  selectedStrata[selectedStrataOffset + index] = 0xffffffffu;
  selectedProbabilities[selectedProbabilitiesOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (row == 0xffffffffu) { return; }
  if (provenance[provenanceOffset + 4u * row + 3u] == 2u) { return; }
  selectedStrata[selectedStrataOffset + index] = strata[strataOffset + row];
  ${
    props.inclusionProbabilities
      ? `
  let overflow = selectionStatus[selectionStatusOffset + ${SURVEY_RESPONSE_STATUS_FIELDS.indexOf('overflow')}u];
  let unresolvedCount = selectionStatus[selectionStatusOffset + ${SURVEY_RESPONSE_STATUS_FIELDS.indexOf('unresolvedCount')}u];
  let inputIncomplete = selectionStatus[selectionStatusOffset + ${SURVEY_RESPONSE_STATUS_FIELDS.indexOf('inputIncomplete')}u];
  if (overflow != 0u || (inputIncomplete != 0u && unresolvedCount != 0u)) { return; }
  let probability = probabilities[probabilitiesOffset + row];
  if (isFiniteValue(probability) &&
      probability >= ${getWGSLFloatLiteral(MINIMUM_NORMAL_SURVEY_PROBABILITY)} &&
      probability <= 1.0) {
    selectedProbabilities[selectedProbabilitiesOffset + index] = probability;
  }`
      : ''
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        {name: 'selectionStatus', view: selectionStatus, type: 'u32', access: 'read'},
        ...SURVEY_RESPONSE_STATUS_FIELDS.map(field => ({
          name: `${field}Out`,
          view: output.status[field],
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      body: SURVEY_RESPONSE_STATUS_FIELDS.map(
        (field, word) =>
          `${field}Out[${field}OutOffset] = selectionStatus[selectionStatusOffset + ${word}u];`
      ).join('\n')
    })
  ];
}
