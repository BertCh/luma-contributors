// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getShapeReaders,
  SPLAT_COLLISION_CONTACT_WGSL,
  SPLAT_COLLISION_SHAPE_LAYOUT_WGSL
} from './splat-collision-query-kernels';
import {
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  SPLAT_COLLISION_INDEX_SUBTREE_LEAVES
} from './splat-collision-query-parameters';

/** One record per walk: score word, hit count, unresolved count, and winning scene row. @internal */
export const SPLAT_COLLISION_INDEX_RESULT_WORDS = 4;

const SPLAT_COLLISION_INDEX_RANGES_WGSL = /* wgsl */ `
const INDEX_COORDINATE_LIMIT: f32 = 0x1p30f;
const INDEX_RADIUS_FLOOR: f32 = 0x1p-20f;
const INDEX_RADIUS_CEILING: f32 = 0x1p30f;

fn isIndexCentreSupported(words: vec3u) -> bool {
  return all((words & vec3u(0x7fffffffu)) <= vec3u(bitcast<u32>(INDEX_COORDINATE_LIMIT)));
}

fn isIndexRadiusRangeSupported(lower: f32, upper: f32) -> bool {
  return lower >= INDEX_RADIUS_FLOOR && upper <= INDEX_RADIUS_CEILING;
}
`;

export const SPLAT_COLLISION_INDEX_BOUNDS_WGSL = /* wgsl */ `
${SPLAT_COLLISION_SHAPE_LAYOUT_WGSL}
${SPLAT_COLLISION_INDEX_RANGES_WGSL}
${getShapeReaders('Splat', 'preparedScene')}
`;

export const SPLAT_COLLISION_INDEX_BOUNDS_BODY = /* wgsl */ `
let base = preparedSceneOffset + index * COLLISION_SHAPE_WORD_COUNT;
let centreWords = readSplatGroup(base);
let centreBase = index * 3u;
let radiusBase = index * 2u;
// An inverted box leaves no leaf in the published BVH. A zero radius lower bound instead
// marks eligible geometry that must be checked by the original narrow phase.
var centreMinimum = vec3f(INDEX_COORDINATE_LIMIT);
var centreMaximum = -centreMinimum;
var radiusMinimum = vec2f(1.0);
var radiusMaximum = vec2f(0.0);
if (centreWords.w != 0u) {
  let centre = clamp(bitcast<vec3f>(centreWords.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  centreMinimum = centre;
  centreMaximum = centre;
  radiusMinimum = vec2f(0.0);
  radiusMaximum = vec2f(INDEX_RADIUS_CEILING, 0.0);
  let sigmaWord = parameters[parametersOffset];
  let radiusWords = readSplatShape(base).radiusWords;
  // Each normal significand is in [1, 2). The exponent sum bounds the product exponent
  // to within one, so the following f32 multiplication cannot overflow or underflow.
  let exponentSums = vec3i(radiusWords >> vec3u(23u)) + vec3i(i32(sigmaWord >> 23u) - 254);
  if (isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u]) &&
      isIndexCentreSupported(centreWords.xyz) && all(radiusWords >= vec3u(0x00800000u)) &&
      all(exponentSums >= vec3i(-21)) && all(exponentSums <= vec3i(30))) {
    // Products from two normal inputs bound the exact dyadic products used by contact.
    // The guard is much larger than a multiplication and endpoint rounding, and the
    // certification below admits only padded values far from overflow and underflow.
    let radii = bitcast<vec3f>(radiusWords) * bitcast<f32>(sigmaWord);
    let lower = min(radii.x, min(radii.y, radii.z)) * (1.0 - 0x1p-10f);
    let upper = max(radii.x, max(radii.y, radii.z)) * (1.0 + 0x1p-10f);
    if (isIndexRadiusRangeSupported(lower, upper)) {
      radiusMinimum.x = lower;
      radiusMaximum.x = upper;
    }
  }
}
for (var axis = 0u; axis < 3u; axis++) {
  centreMinima[centreMinimaOffset + centreBase + axis] = centreMinimum[axis];
  centreMaxima[centreMaximaOffset + centreBase + axis] = centreMaximum[axis];
}
radiusMinima[radiusMinimaOffset + radiusBase] = radiusMinimum.x;
radiusMinima[radiusMinimaOffset + radiusBase + 1u] = radiusMinimum.y;
radiusMaxima[radiusMaximaOffset + radiusBase] = radiusMaximum.x;
radiusMaxima[radiusMaximaOffset + radiusBase + 1u] = radiusMaximum.y;
`;

export const SPLAT_COLLISION_INDEX_WALK_WGSL = /* wgsl */ `
${SPLAT_COLLISION_CONTACT_WGSL}
${SPLAT_COLLISION_INDEX_RANGES_WGSL}
${getShapeReaders('Splat', 'preparedScene')}
${getShapeReaders('Query', 'preparedQueries')}
override SCENE_COUNT: u32;
override INTERNAL_NODE_COUNT: u32;
override SUBTREE_COUNT: u32;
override QUERY_COUNT: u32;

const MAXIMUM_SEED_DEPTH: u32 = ${Math.log2(GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS)}u;
const MAXIMUM_SUBTREE_VISITS: u32 = ${2 * SPLAT_COLLISION_INDEX_SUBTREE_LEAVES - 1}u;
const WALK_WORDS: u32 = ${SPLAT_COLLISION_INDEX_RESULT_WORDS}u;

fn readIndexMinimum(node: u32) -> vec3f {
  let base = centreMinimaOffset + node * 3u;
  return vec3f(centreMinima[base], centreMinima[base + 1u], centreMinima[base + 2u]);
}

fn readIndexMaximum(node: u32) -> vec3f {
  let base = centreMaximaOffset + node * 3u;
  return vec3f(centreMaxima[base], centreMaxima[base + 1u], centreMaxima[base + 2u]);
}

fn getIndexCentreGap(node: u32, centre: vec3f) -> f32 {
  // L-infinity distance from the centre to the box is a lower bound on Euclidean separation.
  let gap = max(readIndexMinimum(node) - centre, centre - readIndexMaximum(node));
  return max(0.0, largestCollisionComponent(gap));
}

fn canPruneCollisionBranch(
  node: u32, centre: vec3f, queryRadii: vec2f, sceneRadii: vec2f, best: u32
) -> bool {
  let minimumRadius = min(queryRadii.x, sceneRadii.x);
  let maximumRadius = max(queryRadii.y, sceneRadii.y);
  if (best == NO_CONTACT_SCORE || !isIndexRadiusRangeSupported(minimumRadius, maximumRadius) ||
      maximumRadius > 4.0 * minimumRadius) {
    return false;
  }
  // With this radius ratio, the narrow phase has finite nonzero polynomial coefficients for
  // nonzero separation and passes its coefficient guards. Its initial sample at s≈0.382
  // is > distance²/(8*maximumRadius²) after rounding, and each round retains the best sample.
  // Use a looser floor to cover centre subtraction, rounding and the sphere special case.
  // At floor > 2, the narrow phase's lower error bound is also above the contact threshold.
  let separation = getIndexCentreGap(node, centre) / (8.0 * maximumRadius);
  let scoreFloor = separation * separation;
  return scoreFloor > 2.0 && bitcast<u32>(scoreFloor) > best;
}
`;

export const SPLAT_COLLISION_INDEX_SEED_BODY = /* wgsl */ `
_ = SUBTREE_COUNT;
_ = QUERY_COUNT;
let queryBase = preparedQueriesOffset + index * COLLISION_SHAPE_WORD_COUNT;
let queryCentre = readQueryGroup(queryBase);
let sigmaWord = parameters[parametersOffset];
var score = NO_CONTACT_SCORE;
if (queryCentre.w != 0u && isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u])) {
  let centre = clamp(bitcast<vec3f>(queryCentre.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  var node = 0u;
  for (var depth = 0u; depth < MAXIMUM_SEED_DEPTH && node < INTERNAL_NODE_COUNT; depth++) {
    let left = 2u * node + 1u;
    let right = left + 1u;
    node = select(left, right, getIndexCentreGap(right, centre) < getIndexCentreGap(left, centre));
  }
  let sceneRow = node - INTERNAL_NODE_COUNT;
  if (sceneRow < SCENE_COUNT) {
    let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
    let sceneCentre = readSplatGroup(sceneBase);
    if (sceneCentre.w != 0u) {
      score = getCollisionContactScore(readQueryShape(queryBase), readSplatShape(sceneBase),
        queryCentre.xyz, sceneCentre.xyz, sigmaWord);
    }
  }
}
walkResults[walkResultsOffset + index] = score;
`;

export function getSplatCollisionWalkBody(seeded: boolean): string {
  return /* wgsl */ `
let queryRow = index / SUBTREE_COUNT;
let queryBase = preparedQueriesOffset + queryRow * COLLISION_SHAPE_WORD_COUNT;
let queryCentre = readQueryGroup(queryBase);
let sigmaWord = parameters[parametersOffset];
let parametersValid = isCollisionParametersValid(sigmaWord, parameters[parametersOffset + 1u]);
var score = NO_CONTACT_SCORE;
var sourceRow = 0xffffffffu;
var hits = 0u;
var unresolved = 0u;
if (queryCentre.w != 0u) {
  let query = readQueryShape(queryBase);
  let radii = bitcast<vec3f>(query.radiusWords);
  let queryRadii = vec2f(smallestCollisionComponent(radii), largestCollisionComponent(radii));
  let centre = clamp(bitcast<vec3f>(queryCentre.xyz),
    vec3f(-INDEX_COORDINATE_LIMIT), vec3f(INDEX_COORDINATE_LIMIT));
  let canPrune = parametersValid && isIndexCentreSupported(queryCentre.xyz);
  let seed = ${seeded ? 'walkResults[walkResultsOffset + queryRow]' : 'NO_CONTACT_SCORE'};
  // A 32-leaf complete subtree has 63 nodes and needs at most six pending entries.
  var pending: array<u32, ${Math.log2(SPLAT_COLLISION_INDEX_SUBTREE_LEAVES) + 1}>;
  pending[0] = SUBTREE_COUNT - 1u + index % SUBTREE_COUNT;
  var pendingCount = 1u;
  for (var visit = 0u; visit < MAXIMUM_SUBTREE_VISITS; visit++) {
    if (pendingCount == 0u) { break; }
    pendingCount--;
    let node = pending[pendingCount];
    let sceneRadii = vec2f(radiusMinima[radiusMinimaOffset + node * 2u],
      radiusMaxima[radiusMaximaOffset + node * 2u]);
    if (sceneRadii.x > sceneRadii.y) { continue; }
    if (canPrune && canPruneCollisionBranch(node, centre, queryRadii, sceneRadii, min(seed, score))) {
      continue;
    }
    if (node < INTERNAL_NODE_COUNT) {
      let left = 2u * node + 1u;
      let right = left + 1u;
      let rightFirst = getIndexCentreGap(right, centre) < getIndexCentreGap(left, centre);
      pending[pendingCount] = select(right, left, rightFirst);
      pending[pendingCount + 1u] = select(left, right, rightFirst);
      pendingCount += 2u;
      continue;
    }
    let sceneRow = node - INTERNAL_NODE_COUNT;
    if (sceneRow >= SCENE_COUNT) { continue; }
    let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
    let sceneCentre = readSplatGroup(sceneBase);
    var pairScore = NO_CONTACT_SCORE;
    if (parametersValid) {
      pairScore = getCollisionContactScore(query, readSplatShape(sceneBase), queryCentre.xyz,
        sceneCentre.xyz, sigmaWord);
    }
    if (pairScore == NO_CONTACT_SCORE) {
      unresolved++;
      continue;
    }
    if (bitcast<f32>(pairScore) - 1.0 <= ${GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE}) {
      hits++;
    }
    if (pairScore < score || (pairScore == score && sceneRow < sourceRow)) {
      score = pairScore;
      sourceRow = sceneRow;
    }
  }
}
let base = walkResultsOffset + QUERY_COUNT + index * WALK_WORDS;
walkResults[base] = score;
walkResults[base + 1u] = hits;
walkResults[base + 2u] = unresolved;
walkResults[base + 3u] = sourceRow;
`;
}
