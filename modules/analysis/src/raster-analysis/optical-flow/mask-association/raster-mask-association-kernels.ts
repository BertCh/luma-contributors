// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_WGSL} from '../../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  RASTER_MASK_ASSOCIATION_CHOICE_STRIDE,
  RASTER_MASK_ASSOCIATION_STATUS,
  RASTER_MASK_ASSOCIATION_TALLY_HEADER_LENGTH
} from './raster-mask-association-parameters';

const DIAGNOSTIC_WGSL = /* wgsl */ `
const INVALID_DICTIONARY_WORD: u32 = 0u;
const INVALID_PIXEL_WORD: u32 = 1u;
const INCOMPLETE_INPUT_WORD: u32 = 2u;
const MISSING: u32 = 0xffffffffu;
`;

const CAPACITY_WGSL = /* wgsl */ `
override PREVIOUS_INSTANCE_CAPACITY: u32;
override CURRENT_INSTANCE_CAPACITY: u32;
`;

const TALLY_LAYOUT_WGSL = /* wgsl */ `
${DIAGNOSTIC_WGSL}
${CAPACITY_WGSL}
const TALLY_HEADER_LENGTH: u32 = ${RASTER_MASK_ASSOCIATION_TALLY_HEADER_LENGTH}u;
fn previousAreaAddress(row: u32) -> u32 {
  return talliesOffset + TALLY_HEADER_LENGTH + row;
}
fn currentAreaAddress(row: u32) -> u32 {
  return previousAreaAddress(PREVIOUS_INSTANCE_CAPACITY) + row;
}
fn intersectionAddress(previousRow: u32, currentRow: u32) -> u32 {
  return currentAreaAddress(CURRENT_INSTANCE_CAPACITY) +
    previousRow * CURRENT_INSTANCE_CAPACITY + currentRow;
}
`;

const CHOICE_LAYOUT_WGSL = /* wgsl */ `
// Choice rows for the previous dictionary precede choice rows for the current dictionary.
// Each row contains the chosen opposite row (or a sentinel), intersection and union.
const CHOICE_STRIDE: u32 = ${RASTER_MASK_ASSOCIATION_CHOICE_STRIDE}u;
const TIED_CHOICE: u32 = 0xfffffffeu;
`;

export function getRasterMaskAssociationValidationWGSL(certificates: readonly string[]) {
  const certificateCheck =
    certificates.length > 0
      ? /* wgsl */ `
if (index == 0u && (${certificates.map(name => `${name}[${name}Offset] != 1u`).join(' || ')})) {
  atomicStore(&tallies[talliesOffset + INCOMPLETE_INPUT_WORD], 1u);
}`
      : '';
  function checkDictionary(name: string, capacity: string) {
    return /* wgsl */ `
if (index < ${capacity}) {
  let address = ${name}Offset + index;
  let instanceId = ${name}[address];
  if (instanceId != MISSING) {
    var invalid = instanceId == 0u;
    if (index > 0u) {
      invalid = invalid || ${name}[address - 1u] >= instanceId;
    }
    // The dictionary capacity caps the prefix walk at 255 entries. Count every live row
    // after padding, even if the immediately preceding row was live and ordered.
    for (var earlierRow = 0u; earlierRow < index && !invalid; earlierRow++) {
      invalid = ${name}[${name}Offset + earlierRow] == MISSING;
    }
    if (invalid) { atomicAdd(&tallies[talliesOffset + INVALID_DICTIONARY_WORD], 1u); }
  }
}`;
  }
  return {
    declarations: DIAGNOSTIC_WGSL + CAPACITY_WGSL,
    body:
      certificateCheck +
      checkDictionary('previousInstanceIds', 'PREVIOUS_INSTANCE_CAPACITY') +
      checkDictionary('currentInstanceIds', 'CURRENT_INSTANCE_CAPACITY')
  };
}

export function getRasterMaskAssociationAccumulationWGSL(hasCurrentValidity: boolean) {
  return {
    declarations:
      TALLY_LAYOUT_WGSL +
      getBinarySearchWGSL('previousInstanceIds') +
      getBinarySearchWGSL('currentInstanceIds'),
    body: /* wgsl */ `
if (atomicLoad(&tallies[talliesOffset + INVALID_DICTIONARY_WORD]) != 0u ||
    atomicLoad(&tallies[talliesOffset + INCOMPLETE_INPUT_WORD]) != 0u ||
    warpedValidity[warpedValidityOffset + index] == 0u) { return; }
${hasCurrentValidity ? 'if (currentValidity[currentValidityOffset + index] == 0u) { return; }' : ''}
let currentId = currentInstances[currentInstancesOffset + index];
if (currentId == MISSING) { return; }
let previousId = warpedInstances[warpedInstancesOffset + index];
if (previousId == 0u && currentId == 0u) { return; }
var previousRow = MISSING;
var currentRow = MISSING;
if (previousId != 0u) {
  previousRow = lowerBoundPreviousInstanceIds(0u, PREVIOUS_INSTANCE_CAPACITY, previousId);
  if (previousRow == PREVIOUS_INSTANCE_CAPACITY ||
      previousInstanceIds[previousInstanceIdsOffset + previousRow] != previousId) {
    atomicAdd(&tallies[talliesOffset + INVALID_PIXEL_WORD], 1u);
    return;
  }
}
if (currentId != 0u) {
  currentRow = lowerBoundCurrentInstanceIds(0u, CURRENT_INSTANCE_CAPACITY, currentId);
  if (currentRow == CURRENT_INSTANCE_CAPACITY ||
      currentInstanceIds[currentInstanceIdsOffset + currentRow] != currentId) {
    atomicAdd(&tallies[talliesOffset + INVALID_PIXEL_WORD], 1u);
    return;
  }
}
if (previousRow != MISSING) { atomicAdd(&tallies[previousAreaAddress(previousRow)], 1u); }
if (currentRow != MISSING) { atomicAdd(&tallies[currentAreaAddress(currentRow)], 1u); }
if (previousRow != MISSING && currentRow != MISSING) {
  atomicAdd(&tallies[intersectionAddress(previousRow, currentRow)], 1u);
}
`
  };
}

export const RASTER_MASK_ASSOCIATION_SELECTION_WGSL = {
  declarations: TALLY_LAYOUT_WGSL + CHOICE_LAYOUT_WGSL + UINT64_WGSL,
  body: /* wgsl */ `
let isPrevious = index < PREVIOUS_INSTANCE_CAPACITY;
let row = index - select(PREVIOUS_INSTANCE_CAPACITY, 0u, isPrevious);
let oppositeCapacity = select(PREVIOUS_INSTANCE_CAPACITY, CURRENT_INSTANCE_CAPACITY, isPrevious);
var chosenRow = MISSING;
var bestIntersection = 0u;
var bestUnion = 1u;
var tied = false;
// Both capacities are construction-validated against the dense association limit.
for (var oppositeRow = 0u; oppositeRow < oppositeCapacity; oppositeRow++) {
  let previousRow = select(oppositeRow, row, isPrevious);
  let currentRow = select(row, oppositeRow, isPrevious);
  let intersection = tallies[intersectionAddress(previousRow, currentRow)];
  if (intersection == 0u) { continue; }
  let unionCount = tallies[previousAreaAddress(previousRow)] +
    tallies[currentAreaAddress(currentRow)] - intersection;
  // Exact cross-products distinguish equal ratios from unequal ratios rounded to the same f32.
  let comparison = compareUint64(
    multiplyUint32Wide(intersection, bestUnion), multiplyUint32Wide(bestIntersection, unionCount)
  );
  if (comparison > 0i) {
    bestIntersection = intersection;
    bestUnion = unionCount;
    chosenRow = oppositeRow;
    tied = false;
  } else if (comparison == 0i) {
    tied = true;
  }
}
let address = choicesOffset + index * CHOICE_STRIDE;
choices[address] = select(chosenRow, TIED_CHOICE, tied);
choices[address + 1u] = bestIntersection;
choices[address + 2u] = bestUnion;
`
};

const IS_COMPLETE_WGSL =
  DIAGNOSTIC_WGSL +
  /* wgsl */ `
fn countInvalid() -> u32 {
  return tallies[talliesOffset + INVALID_DICTIONARY_WORD] + tallies[talliesOffset + INVALID_PIXEL_WORD];
}
fn isComplete() -> bool {
  return countInvalid() == 0u && tallies[talliesOffset + INCOMPLETE_INPUT_WORD] == 0u;
}
`;

export function getRasterMaskAssociationPublicationWGSL(side: 'previous' | 'current') {
  const previous = side === 'previous';
  const ownRow = previous ? 'index' : 'PREVIOUS_INSTANCE_CAPACITY + index';
  const oppositeRow = previous ? 'PREVIOUS_INSTANCE_CAPACITY + chosenRow' : 'chosenRow';
  const codes = RASTER_MASK_ASSOCIATION_STATUS;
  return {
    declarations:
      IS_COMPLETE_WGSL +
      CHOICE_LAYOUT_WGSL +
      GET_NAN_WGSL +
      'override PREVIOUS_INSTANCE_CAPACITY: u32;',
    body: /* wgsl */ `
let statusAddress = associationStatusOffset + index;
matchedInstanceIds[matchedInstanceIdsOffset + index] = MISSING;
intersectionOverUnion[intersectionOverUnionOffset + index] = getNaN();
if (!isComplete()) {
  associationStatus[statusAddress] = ${codes.unavailable}u;
  return;
}
if (ownInstanceIds[ownInstanceIdsOffset + index] == MISSING) {
  associationStatus[statusAddress] = ${codes.unused}u;
  return;
}
let address = choicesOffset + (${ownRow}) * CHOICE_STRIDE;
let chosenRow = choices[address];
if (chosenRow == MISSING) {
  associationStatus[statusAddress] = ${codes.unmatched}u;
  return;
}
associationStatus[statusAddress] = ${codes.ambiguous}u;
if (chosenRow == TIED_CHOICE) { return; }
let reciprocalAddress = choicesOffset + (${oppositeRow}) * CHOICE_STRIDE;
if (choices[reciprocalAddress] != index) { return; }
matchedInstanceIds[matchedInstanceIdsOffset + index] = oppositeInstanceIds[oppositeInstanceIdsOffset + chosenRow];
intersectionOverUnion[intersectionOverUnionOffset + index] =
  f32(choices[address + 1u]) / f32(choices[address + 2u]);
associationStatus[statusAddress] = ${codes.matched}u;
`
  };
}

export const RASTER_MASK_ASSOCIATION_STATUS_WGSL = {
  declarations: IS_COMPLETE_WGSL,
  body: /* wgsl */ `
complete[completeOffset] = select(0u, 1u, isComplete());
invalidCount[invalidCountOffset] = countInvalid();
`
};
