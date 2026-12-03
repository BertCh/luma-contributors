// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSegmentationTopologyAdjacency} from './segmentation-topology-cleanup-parameters';

export const MISSING_CLEANUP_VALUE_WGSL = 'const MISSING: u32 = 0xffffffffu;';

export function getCleanupGridWGSL(width: number, height: number): string {
  return /* wgsl */ `
${MISSING_CLEANUP_VALUE_WGSL}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const PADDED_WIDTH: u32 = WIDTH + 2u;
const FOUR_OFFSETS = array<vec2<i32>, 4>(
  vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
);
const EIGHT_OFFSETS = array<vec2<i32>, 8>(
  vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
  vec2<i32>(-1, -1), vec2<i32>(-1, 1), vec2<i32>(1, -1), vec2<i32>(1, 1)
);

fn toPaddedCell(cell: u32) -> u32 {
  return (cell / WIDTH + 1u) * PADDED_WIDTH + cell % WIDTH + 1u;
}

fn getNeighbor(cell: u32, delta: vec2<i32>) -> u32 {
  let position = vec2<i32>(i32(cell % WIDTH), i32(cell / WIDTH)) + delta;
  if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(WIDTH), i32(HEIGHT)))) {
    return MISSING;
  }
  return u32(position.y) * WIDTH + u32(position.x);
}`;
}

export function getForbiddenAdjacencyWGSL(
  rules: readonly GPUSegmentationTopologyAdjacency[]
): string {
  const conditions = rules.map(({firstClass, secondClass}) => {
    const minimum = Math.min(firstClass, secondClass);
    const maximum = Math.max(firstClass, secondClass);
    return `(lowerClass == ${minimum}u && upperClass == ${maximum}u)`;
  });
  return /* wgsl */ `
fn isForbidden(firstClass: u32, secondClass: u32) -> bool {
  let lowerClass = min(firstClass, secondClass);
  let upperClass = max(firstClass, secondClass);
  return ${conditions.join(' || ') || 'false'};
}`;
}

/** A contact mask records which side of each unordered forbidden pair appears on a boundary. */
export function getHoleDonorRuleWGSL(rules: readonly GPUSegmentationTopologyAdjacency[]): string {
  const side = (field: 'firstClass' | 'secondClass') =>
    rules
      .map(
        (rule, index) =>
          `select(0u, 0x${(2 ** index).toString(16)}u, classValue == ${rule[field]}u)`
      )
      .join(' | ') || '0u';
  return /* wgsl */ `
fn getFirstClassRules(classValue: u32) -> u32 { return ${side('firstClass')}; }
fn getSecondClassRules(classValue: u32) -> u32 { return ${side('secondClass')}; }`;
}

export const PREPARE_PADDED_BACKGROUND_WGSL = /* wgsl */ `
  let column = index % PADDED_WIDTH;
  let row = index / PADDED_WIDTH;
  var value = -1.0;
  var isValid = parameterValidity[parameterValidityOffset];
  var isBackground = isValid;
  if (column > 0u && column <= WIDTH && row > 0u && row <= HEIGHT) {
    let cell = (row - 1u) * WIDTH + (column - 1u);
    value = probabilities[probabilitiesOffset + cell];
    isValid = observations[observationsOffset + cell];
    isBackground = isValid * u32(survivorInstances[survivorInstancesOffset + cell] == 0u);
    let cut = settings[settingsOffset];
    if (isBackground != 0u && value >= cut) {
      // Place demoted foreground immediately below the cut in the supported float32 domain.
      let cutBits = bitcast<u32>(cut);
      if (cut == 0.0) {
        value = -1.1754943508222875e-38;
      } else if (cutBits == 0x00800000u) {
        value = 0.0;
      } else {
        value = bitcast<f32>(cutBits - 1u);
      }
    }
  }
  paddedValues[paddedValuesOffset + index] = value;
  paddedValidity[paddedValidityOffset + index] = isValid;
  background[backgroundOffset + index] = isBackground;`;

export const MARK_RETAINED_COMPONENTS_WGSL = /* wgsl */ `
  if (index >= count[countOffset]) { return; }
  // A retained birth may lie outside the probability cut.
  let birth = births[birthsOffset + index];
  let root = roots[rootsOffset + birth];
  if (root != MISSING) {
    atomicStore(&retained[retainedOffset + root], 1u);
  }`;

export const SELECT_FOREGROUND_OWNERS_WGSL = /* wgsl */ `
  var owner = MISSING;
  if (foreground[foregroundOffset + index] != 0u) {
    let root = roots[rootsOffset + index];
    if (foregroundComplete[foregroundCompleteOffset] == 0u ||
        foregroundConverged[foregroundConvergedOffset] == 0u ||
        (root != MISSING && retained[retainedOffset + root] != 0u)) {
      owner = index;
    }
  }
  owners[ownersOffset + index] = owner;`;

export const RESOLVE_ADJACENCIES_WGSL = /* wgsl */ `
  let owner = owners[ownersOffset + index];
  var classValue = 0u;
  var instance = MISSING;
  if (owner != MISSING) {
    classValue = proposedClasses[proposedClassesOffset + owner];
    instance = proposedInstances[proposedInstancesOffset + owner];
    let probability = probabilities[probabilitiesOffset + index];
    for (var direction = 0u; direction < 4u; direction++) {
      let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
      if (neighbor == MISSING) { continue; }
      let otherOwner = owners[ownersOffset + neighbor];
      if (otherOwner == MISSING) { continue; }
      let otherClass = proposedClasses[proposedClassesOffset + otherOwner];
      let otherProbability = probabilities[probabilitiesOffset + neighbor];
      let loses = probability < otherProbability || (probability == otherProbability && index > neighbor);
      if (loses && isForbidden(classValue, otherClass)) {
        classValue = 0u;
        instance = MISSING;
        break;
      }
    }
  }
  candidateClasses[candidateClassesOffset + index] = classValue;
  candidateInstances[candidateInstancesOffset + index] = instance;`;

export const PRUNE_INSTANCES_WGSL = /* wgsl */ `
  var classValue = MISSING;
  var instance = MISSING;
  if (observations[observationsOffset + index] != 0u) {
    classValue = 0u;
    instance = 0u;
    let candidate = candidateInstances[candidateInstancesOffset + index];
    if (candidate != MISSING) {
      let root = instanceRoots[instanceRootsOffset + index];
      if (instanceConverged[instanceConvergedOffset] == 0u ||
          root == winningRoots[winningRootsOffset + candidate - 1u]) {
        classValue = candidateClasses[candidateClassesOffset + index];
        instance = candidate;
      }
    }
  }
  classes[classesOffset + index] = classValue;
  instances[instancesOffset + index] = instance;`;

export const PROTECT_MISSING_CONTACTS_WGSL = /* wgsl */ `
  let root = backgroundRoots[backgroundRootsOffset + toPaddedCell(index)];
  if (root == MISSING) { return; }
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getNeighbor(index, EIGHT_OFFSETS[direction]);
    if (neighbor != MISSING && observations[observationsOffset + neighbor] == 0u) {
      atomicStore(&backgroundKeep[backgroundKeepOffset + root], 1u);
      break;
    }
  }`;

export const COLLECT_HOLE_BOUNDARIES_WGSL = /* wgsl */ `
  let root = repairRoots[repairRootsOffset + index];
  if (root == MISSING || repairConverged[repairConvergedOffset] == 0u) { return; }
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
    if (neighbor == MISSING) { continue; }
    let classValue = survivorClasses[survivorClassesOffset + neighbor];
    if (classValue == 0u || classValue == MISSING) { continue; }
    atomicOr(&firstContacts[firstContactsOffset + root], getFirstClassRules(classValue));
    atomicOr(&secondContacts[secondContactsOffset + root], getSecondClassRules(classValue));
  }`;

export const SELECT_HOLE_DONORS_WGSL = /* wgsl */ `
  let root = repairRoots[repairRootsOffset + index];
  if (root == MISSING || repairConverged[repairConvergedOffset] == 0u) { return; }
  let first = firstContacts[firstContactsOffset + root];
  let second = secondContacts[secondContactsOffset + root];
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
    if (neighbor == MISSING) { continue; }
    let classValue = survivorClasses[survivorClassesOffset + neighbor];
    if (classValue == 0u || classValue == MISSING) { continue; }
    let conflicts = (first & getSecondClassRules(classValue)) | (second & getFirstClassRules(classValue));
    if (conflicts == 0u) {
      atomicMin(&holeOwners[holeOwnersOffset + root], neighbor);
    }
  }`;

export const FINISH_HOLE_REPAIR_WGSL = /* wgsl */ `
  var donor = MISSING;
  if (repairConverged[repairConvergedOffset] != 0u && eligibleHoles[eligibleHolesOffset + index] != 0u) {
    let root = repairRoots[repairRootsOffset + index];
    if (root != MISSING) { donor = holeOwners[holeOwnersOffset + root]; }
    if (donor == MISSING) { atomicStore(&repairComplete[repairCompleteOffset], 0u); }
  }
  donors[donorsOffset + index] = donor;`;

export const PUBLISH_CLEANUP_LABELS_WGSL = /* wgsl */ `
  let donor = donors[donorsOffset + index];
  let sourceCell = select(index, donor, donor != MISSING);
  classes[classesOffset + index] = survivorClasses[survivorClassesOffset + sourceCell];
  instances[instancesOffset + index] = survivorInstances[survivorInstancesOffset + sourceCell];`;
