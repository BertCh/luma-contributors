// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_RASTER_SUPERPIXEL_CLASS_DIAGNOSTICS as DIAGNOSTICS,
  SUPERPIXEL_REFINEMENT_INVALID_ROWS_WORD,
  SUPERPIXEL_REFINEMENT_UNRESOLVED_REGIONS_WORD
} from './superpixel-refinement-parameters';
import {NO_LABEL} from './superpixels-kernels';

export const REFINEMENT_STATE_WGSL = /* wgsl */ `
const SOURCE_USABLE: u32 = 0u;
const SOURCE_COMPLETE: u32 = 1u;
const PROPAGATION_ROUNDS: u32 = 2u;
const PROPAGATION_CONVERGED: u32 = 3u;
const PROPAGATION_CHANGED: u32 = 4u;
const INVALID_ROWS: u32 = ${SUPERPIXEL_REFINEMENT_INVALID_ROWS_WORD}u;
const UNRESOLVED_REGIONS: u32 = ${SUPERPIXEL_REFINEMENT_UNRESOLVED_REGIONS_WORD}u;
`;

export function getRefinementShapeWGSL(width: number, classCount: number): string {
  return /* wgsl */ `
const RASTER_WIDTH: u32 = ${width}u;
const CLASS_COUNT: u32 = ${classCount}u;
const NO_REGION: u32 = ${NO_LABEL};
// The positive infinity bit pattern is greater than every accepted finite face strength.
const SEED_STRENGTH: u32 = 0x7f800000u;
`;
}

export const REFINEMENT_FACES_WGSL = /* wgsl */ `
fn getFaceNeighbor(cell: u32, face: u32) -> u32 {
  if (face == 0u) {
    if (cell % RASTER_WIDTH + 1u < RASTER_WIDTH) { return cell + 1u; }
  } else if (cell + RASTER_WIDTH < INVOCATION_COUNT) {
    return cell + RASTER_WIDTH;
  }
  return NO_REGION;
}

fn isRegionBoundary(region: u32, neighbor: u32) -> bool {
  return neighbor != NO_REGION && neighbor != region;
}

fn isInvalidWeight(weightBits: u32) -> bool {
  // Unsigned bit order agrees with numeric order on the positive finite float32 domain.
  // Treat both signed zeros as disabled faces.
  return weightBits >= SEED_STRENGTH && weightBits != 0x80000000u;
}
`;

export const GATHER_REFINEMENT_INPUTS_BODY = /* wgsl */ `
  let region = regions[regionsOffset + index];
  if (region == NO_REGION) {
    rowFlags[rowFlagsOffset + index] = 0u;
    return;
  }
  let seed = seeds[seedsOffset + index];
  var invalidRow = false;
  if (seed != NO_REGION) {
    let seedWord = regionSeedsOffset + region * 2u;
    atomicMin(&regionSeeds[seedWord], seed);
    atomicMax(&regionSeeds[seedWord + 1u], seed);
    invalidRow = seed >= CLASS_COUNT;
  }
  for (var face = 0u; face < 2u; face++) {
    let neighborCell = getFaceNeighbor(index, face);
    if (neighborCell == NO_REGION) { continue; }
    let neighbor = regions[regionsOffset + neighborCell];
    if (isRegionBoundary(region, neighbor)) {
      invalidRow = invalidRow || isInvalidWeight(weights[weightsOffset + 2u * index + face]);
    }
  }
  rowFlags[rowFlagsOffset + index] = u32(invalidRow);
`;

export const INITIALIZE_REFINEMENT_SCORES_BODY = /* wgsl */ `
  let region = index / CLASS_COUNT;
  let classIndex = index % CLASS_COUNT;
  let seedWord = regionSeedsOffset + region * 2u;
  let minimumSeed = regionSeeds[seedWord];
  let maximumSeed = regionSeeds[seedWord + 1u];
  let strength = select(0u, SEED_STRENGTH, minimumSeed == classIndex && maximumSeed == classIndex);
  scores[scoresOffset + index] = strength;
  proposals[proposalsOffset + index] = strength;
`;

export const PROPAGATE_REFINEMENT_WGSL = /* wgsl */ `
// An incoming influence cannot alter a clamped region or pass through a blocked seed region.
fn offerStrength(sourceRegion: u32, destinationRegion: u32, weight: u32) {
  if (regionSeeds[regionSeedsOffset + destinationRegion * 2u] != NO_REGION) { return; }
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let strength = min(weight, scores[scoresOffset + sourceRegion * CLASS_COUNT + classIndex]);
    if (strength != 0u) {
      atomicMax(&proposals[proposalsOffset + destinationRegion * CLASS_COUNT + classIndex], strength);
    }
  }
}
`;

export const PROPAGATE_REFINEMENT_BODY = /* wgsl */ `
  let region = regions[regionsOffset + index];
  if (region == NO_REGION) { return; }
  for (var face = 0u; face < 2u; face++) {
    let neighborCell = getFaceNeighbor(index, face);
    if (neighborCell == NO_REGION) { continue; }
    let neighbor = regions[regionsOffset + neighborCell];
    if (!isRegionBoundary(region, neighbor)) { continue; }
    let weight = weights[weightsOffset + 2u * index + face];
    if (weight == 0u || weight >= SEED_STRENGTH) { continue; }
    offerStrength(region, neighbor, weight);
    offerStrength(neighbor, region, weight);
  }
`;

export const COMMIT_REFINEMENT_BODY = /* wgsl */ `
  let proposed = proposals[proposalsOffset + index];
  let previous = scores[scoresOffset + index];
  if (proposed > previous) {
    scores[scoresOffset + index] = proposed;
    atomicOr(&control[controlOffset + PROPAGATION_CHANGED], 1u);
  }
`;

export const RESOLVE_REFINEMENT_REGIONS_BODY = /* wgsl */ `
  // One writer and one unresolved-count contribution per live region root.
  if (regions[regionsOffset + index] != index) {
    rowFlags[rowFlagsOffset + index] = 0u;
    return;
  }
  let seedWord = regionSeedsOffset + index * 2u;
  let minimumSeed = regionSeeds[seedWord];
  let maximumSeed = regionSeeds[seedWord + 1u];
  var chosen = NO_REGION;
  var reason = ${DIAGNOSTICS.noSeedPath}u;
  if (minimumSeed != NO_REGION && maximumSeed >= CLASS_COUNT) {
    reason = ${DIAGNOSTICS.invalidSeed}u;
  } else if (minimumSeed != NO_REGION && minimumSeed != maximumSeed) {
    reason = ${DIAGNOSTICS.conflictingSeeds}u;
  } else {
    var strongest = 0u;
    var tied = false;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
      let strength = scores[scoresOffset + index * CLASS_COUNT + classIndex];
      if (strength > strongest) {
        strongest = strength;
        chosen = classIndex;
        tied = false;
      } else if (strength != 0u && strength == strongest) {
        tied = true;
      }
    }
    if (tied) {
      chosen = NO_REGION;
      reason = ${DIAGNOSTICS.tied}u;
    } else if (chosen != NO_REGION) {
      reason = ${DIAGNOSTICS.classified}u;
    }
  }
  let resultWord = regionResultsOffset + index * 2u;
  regionResults[resultWord] = chosen;
  regionResults[resultWord + 1u] = reason;
  rowFlags[rowFlagsOffset + index] = u32(chosen == NO_REGION);
`;

export const PUBLISH_REFINEMENT_RASTER_BODY = /* wgsl */ `
  let region = regions[regionsOffset + index];
  var chosen = NO_REGION;
  var reason = ${DIAGNOSTICS.missing}u;
  if (region != NO_REGION) {
    let resultWord = regionResultsOffset + region * 2u;
    chosen = regionResults[resultWord];
    reason = regionResults[resultWord + 1u];
  }
  classLabels[classLabelsOffset + index] = chosen;
  classValidity[classValidityOffset + index] = u32(chosen != NO_REGION);
  classDiagnostics[classDiagnosticsOffset + index] = reason;
`;
