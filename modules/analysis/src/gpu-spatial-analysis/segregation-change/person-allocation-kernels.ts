// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/index';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SEGREGATION_MAXIMUM_GROUPS} from '../segregation/gpu-segregation';
import type {
  GPUSegregationChange,
  GPUSegregationChangePersonAllocationOutput
} from './gpu-segregation-change';
import {
  getPersonAllocationScratchLength,
  PERSON_ALLOCATION_FIRST_SCENARIO,
  PERSON_ALLOCATION_MAXIMUM_POPULATION,
  PERSON_ALLOCATION_MAXIMUM_RANDOM_ATTEMPTS
} from './person-allocation-parameters';

const OPERATION = 'GPUSegregationChange';
const PERSON_ALLOCATION_RANDOM_WORD_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
fn getPersonAllocationWord(seedWord: u32, endpoint: u32, slot: u32, replicate: u32, attempt: u32) -> u32 {
  return counterRandomUint32(CounterRandomKey(
    seedWord, ${PERSON_ALLOCATION_FIRST_SCENARIO}u + endpoint, slot, replicate, attempt
  ));
}
`;
const MARGIN_LAYOUT_WGSL = /* wgsl */ `
override UNIT_COUNT: u32;
override GROUP_COUNT: u32;
const UNUSABLE: u32 = 0xffffffffu;

fn getMarginStart(endpoint: u32) -> u32 {
  return marginsOffset + 1u + endpoint * (1u + UNIT_COUNT + GROUP_COUNT);
}
`;

/**
 * Prepares margins once per submission. Internal fixtures can supply `getPersonAllocationWord`
 * to drive the same rejection and allocation kernels through specific paths.
 * @internal
 */
export function createPersonAllocationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  change: GPUSegregationChange,
  seed: GraphDataView<'uint32'>,
  replicateCount: number,
  output: GPUSegregationChangePersonAllocationOutput,
  randomWordWGSL = PERSON_ALLOCATION_RANDOM_WORD_WGSL
): {
  prepare: GPUCommandNode<Parameters>;
  createDraw: (
    replicate: number,
    firstPopulation: GraphDataView<'float32'>,
    lastPopulation: GraphDataView<'float32'>
  ) => GPUCommandNode<Parameters>;
} {
  const {id, props, unitCount} = change;
  const {groupCount, populations} = props;
  const margins = createTransientView(
    graph,
    `${id}-person-allocation-margins`,
    'uint32',
    getPersonAllocationScratchLength(unitCount, groupCount)
  );
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-person-allocation-prepare`,
    operation: OPERATION,
    variant: 'person-allocation-prepare',
    bindings: [
      // Bind the count bytes as integers so even a device that flushes float32 subnormals sees
      // their stored bits. Both views have one 32-bit word per element.
      {name: 'baseline', view: populations[0], type: 'u32', access: 'read'},
      {name: 'finalPopulation', view: populations[3], type: 'u32', access: 'read'},
      getWGSLKernelBinding('seed', seed),
      getWGSLKernelBinding('margins', margins, 'read_write'),
      getWGSLKernelBinding('usedSeed', output.seed, 'read_write'),
      getWGSLKernelBinding('drawCount', output.drawCount, 'read_write'),
      getWGSLKernelBinding('marginIssues', output.marginIssues, 'read_write')
    ],
    // PERSON_ALLOCATION_MAXIMUM_UNITS = 1024.
    // contract-allow: single-invocation bounded person-allocation margin walk
    invocationCount: 2,
    workgroupSize: 2,
    constants: {UNIT_COUNT: unitCount, GROUP_COUNT: groupCount, REPLICATES: replicateCount},
    declarations: /* wgsl */ `${MARGIN_LAYOUT_WGSL}
override REPLICATES: u32;

fn getObservedCountBits(endpoint: u32, tableIndex: u32) -> u32 {
  if (endpoint == 0u) {
    return baseline[baselineOffset + tableIndex];
  }
  return finalPopulation[finalPopulationOffset + tableIndex];
}
`,
    body: /* wgsl */ `
  if (index == 0u) {
    let seedWord = seed[seedOffset];
    margins[marginsOffset] = seedWord;
    usedSeed[usedSeedOffset] = seedWord;
    drawCount[drawCountOffset] = REPLICATES;
  }
  let marginStart = getMarginStart(index);
  var issues = 0u;
  // Each term is at most 1024. Even 1024 units with 16 terms each sum safely in u32.
  var populationCount = 0u;
  var groupSizes: array<u32, ${GPU_SEGREGATION_MAXIMUM_GROUPS}>;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    var unitSize = 0u;
    for (var group = 0u; group < GROUP_COUNT; group++) {
      let observedBits = getObservedCountBits(index, unit * GROUP_COUNT + group);
      let magnitude = observedBits & 0x7fffffffu;
      if (magnitude == 0u) { continue; } // Both signed zeros contribute no people.
      if (magnitude < 0x00800000u || magnitude >= 0x7f800000u || observedBits != magnitude) {
        issues |= 1u;
        continue;
      }
      let observedCount = bitcast<f32>(observedBits);
      if (observedCount != floor(observedCount)) {
        issues |= 1u;
        continue;
      }
      if (observedCount > ${PERSON_ALLOCATION_MAXIMUM_POPULATION}.0) {
        issues |= 2u;
        continue;
      }
      let personCount = u32(observedCount);
      unitSize += personCount;
      groupSizes[group] += personCount;
    }
    margins[marginStart + 1u + unit] = unitSize;
    populationCount += unitSize;
  }
  for (var group = 0u; group < GROUP_COUNT; group++) {
    margins[marginStart + 1u + UNIT_COUNT + group] = groupSizes[group];
  }
  if (populationCount > ${PERSON_ALLOCATION_MAXIMUM_POPULATION}u) {
    issues |= 2u;
  }
  margins[marginStart] = select(populationCount, UNUSABLE, issues != 0u);
  marginIssues[marginIssuesOffset + index] = issues;
`
  });
  const createDraw = (
    replicate: number,
    firstPopulation: GraphDataView<'float32'>,
    lastPopulation: GraphDataView<'float32'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-draw-${replicate}-person-allocation`,
      operation: OPERATION,
      variant: 'person-allocation',
      bindings: [
        getWGSLKernelBinding('margins', margins),
        getWGSLKernelBinding('firstPopulation', firstPopulation, 'read_write'),
        getWGSLKernelBinding('lastPopulation', lastPopulation, 'read_write'),
        getWGSLKernelBinding('allocationValidity', output.validity, 'read_write')
      ],
      // PERSON_ALLOCATION_MAXIMUM_UNITS = 1024 and PERSON_ALLOCATION_MAXIMUM_POPULATION = 1024.
      // contract-allow: single-invocation bounded person-allocation unit and occupied slot walks
      invocationCount: 2,
      workgroupSize: 2,
      constants: {UNIT_COUNT: unitCount, GROUP_COUNT: groupCount, REPLICATE: replicate},
      declarations: /* wgsl */ `${randomWordWGSL}
${GET_NAN_WGSL}
${MARGIN_LAYOUT_WGSL}
override REPLICATE: u32;

fn getUniformTicket(seedWord: u32, endpoint: u32, slot: u32, remaining: u32) -> u32 {
  if (remaining == 1u) { return 0u; }
  // Drop the short prefix so each residue has exactly floor(2^32 / remaining) preimages.
  let rejectBelow = (0u - remaining) % remaining;
  for (var attempt = 0u; attempt < ${PERSON_ALLOCATION_MAXIMUM_RANDOM_ATTEMPTS}u; attempt++) {
    let word = getPersonAllocationWord(seedWord, endpoint, slot, REPLICATE, attempt);
    if (word >= rejectBelow) { return word % remaining; }
  }
  return UNUSABLE;
}

fn writePopulationCount(endpoint: u32, tableIndex: u32, value: f32) {
  if (endpoint == 0u) {
    firstPopulation[firstPopulationOffset + tableIndex] = value;
  } else {
    lastPopulation[lastPopulationOffset + tableIndex] = value;
  }
}
`,
      body: /* wgsl */ `
  let seedWord = margins[marginsOffset];
  let marginStart = getMarginStart(index);
  let populationCount = margins[marginStart];
  var usable = populationCount != UNUSABLE;
  var remainingGroups: array<u32, ${GPU_SEGREGATION_MAXIMUM_GROUPS}>;
  for (var group = 0u; group < GROUP_COUNT; group++) {
    remainingGroups[group] = margins[marginStart + 1u + UNIT_COUNT + group];
  }
  var slot = 0u;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    var groupCounts: array<u32, ${GPU_SEGREGATION_MAXIMUM_GROUPS}>;
    if (usable) {
      let unitSize = margins[marginStart + 1u + unit];
      for (var person = 0u; person < unitSize; person++) {
        var ticket = getUniformTicket(seedWord, index, slot, populationCount - slot);
        if (ticket == UNUSABLE) {
          usable = false;
          break;
        }
        // The group intervals partition [0, populationCount - slot). Remove the chosen person.
        for (var group = 0u; group < GROUP_COUNT; group++) {
          let groupSize = remainingGroups[group];
          if (ticket < groupSize) {
            remainingGroups[group] -= 1u;
            groupCounts[group] += 1u;
            break;
          }
          ticket -= groupSize;
        }
        slot += 1u;
      }
    }
    for (var group = 0u; group < GROUP_COUNT; group++) {
      writePopulationCount(index, unit * GROUP_COUNT + group, f32(groupCounts[group]));
    }
  }
  // GPUSegregation's existing invalid-unit diagnostic withholds the entire failed endpoint.
  if (!usable) { writePopulationCount(index, 0u, getNaN()); }
  allocationValidity[allocationValidityOffset + 2u * REPLICATE + index] = u32(usable);
`
    });
  return {prepare, createDraw};
}
