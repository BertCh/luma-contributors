// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getShapeReaders,
  SPLAT_COLLISION_CONTACT_WGSL,
  SPLAT_COLLISION_SHAPE_LAYOUT_WGSL
} from '../../collision-query/splat-collision-query-kernels';
import {GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE} from '../../collision-query/splat-collision-query-parameters';
import {SPLAT_COVARIANCE_WGSL} from '../../operations/splat-covariance-wgsl';
import {
  MAXIMUM_LOCAL_METERS,
  MAXIMUM_SUPPORT_SIGMA,
  MINIMUM_RADIUS_METERS,
  MINIMUM_SUPPORT_SIGMA
} from '../splat-walkable-surface-parameters';
import {GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT} from './splat-clearance-corridor-parameters';

/** Codes for output.rowStatus, evaluated independently for every section along the path. */
export const GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS = Object.freeze({
  /** Certified through the maximum clearance. */
  clear: 1,
  /** Contact at the minimum clearance. */
  blocked: 2,
  /** Minimum clearance unresolved, including invalid path coordinates or parameters. */
  unresolved: 3,
  /** Minimum clearance certified, with contact at the first rejected higher level. */
  clearLimitedByContact: 4,
  /** Minimum clearance certified, with the first rejected higher level unresolved. */
  clearLimitedByUnresolved: 5
} as const);

/** Flat storage words per candidate: center XYZ, tested radius, certified clearance. */
export const CORRIDOR_CANDIDATE_WORDS = 5;
/** Flat storage words per section: selected candidate, witness row, section code. */
export const CORRIDOR_CHOICE_WORDS = 3;

const ROW_STATUS = GPU_SPLAT_CLEARANCE_CORRIDOR_ROW_STATUS;
const SCENE_STATE_WGSL = /* wgsl */ `
const SCENE_SKIPPED: u32 = 0u;
const SCENE_READY: u32 = 1u;
const SCENE_INVALID: u32 = 2u;
`;

export const CORRIDOR_CANDIDATE_LAYOUT_WGSL = /* wgsl */ `
const CANDIDATE_WORDS: u32 = ${CORRIDOR_CANDIDATE_WORDS}u;
const CANDIDATE_RADIUS: u32 = 3u;
const CANDIDATE_CLEARANCE: u32 = 4u;
const CLEARANCE_LEVEL_COUNT: u32 = ${GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT}u;
const CLEARANCE_LEVEL_STEP: f32 = 1.0 / f32(CLEARANCE_LEVEL_COUNT - 1u);
`;

// Unsigned minimum orders confirmed contacts before unresolved rows and breaks ties by source row.
// The construction pair cap ensures that source rows fit well below the reserved high bit.
export const CORRIDOR_EVIDENCE_WGSL = /* wgsl */ `
const NO_CORRIDOR_WITNESS: u32 = 0xffffffffu;
const UNRESOLVED_WITNESS_BIT: u32 = 0x80000000u;
const CORRIDOR_CHOICE_WORDS: u32 = ${CORRIDOR_CHOICE_WORDS}u;
`;

export const CORRIDOR_PATH_WGSL = /* wgsl */ `
const MAXIMUM_LOCAL_DISTANCE: f32 = ${getWGSLFloatLiteral(MAXIMUM_LOCAL_METERS)};
fn readCorridorWaypoint(row: u32) -> vec3u {
  let base = pathOffset + 3u * row;
  return vec3u(path[base], path[base + 1u], path[base + 2u]);
}
`;

export const CORRIDOR_PREPARE_SCENE_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_COLLISION_SHAPE_LAYOUT_WGSL}
${SCENE_STATE_WGSL}

fn storeCorridorAxis(base: u32, axis: vec3f, radiusWord: u32) {
  let words = bitcast<vec3u>(axis);
  preparedScene[base] = words.x;
  preparedScene[base + 1u] = words.y;
  preparedScene[base + 2u] = words.z;
  preparedScene[base + 3u] = radiusWord;
}
`;

export const CORRIDOR_PREPARE_CANDIDATES_WGSL = /* wgsl */ `
${CORRIDOR_CANDIDATE_LAYOUT_WGSL}
${CORRIDOR_PATH_WGSL}
${IS_FINITE_VALUE_WGSL}

fn isCorridorParameterRange(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}

fn isCorridorFrameValid(sigma: f32, minimum: f32, maximum: f32) -> bool {
  return isCorridorParameterRange(sigma, ${getWGSLFloatLiteral(MINIMUM_SUPPORT_SIGMA)},
    ${getWGSLFloatLiteral(MAXIMUM_SUPPORT_SIGMA)}) &&
    isCorridorParameterRange(minimum, ${getWGSLFloatLiteral(MINIMUM_RADIUS_METERS)},
      MAXIMUM_LOCAL_DISTANCE) && isCorridorParameterRange(maximum, minimum, MAXIMUM_LOCAL_DISTANCE);
}

fn getCorridorEndpointExtent(endpoint: vec3f, center: vec3f) -> f32 {
  let delta = endpoint - center;
  // Keep the sqrt input normal. The distance floor is 2^-32 meters, well below any tested clearance.
  return sqrt(max(dot(delta, delta), 0x1p-64f));
}
`;

export const CORRIDOR_PREPARE_CANDIDATES_BODY = /* wgsl */ `
  let section = index / CLEARANCE_LEVEL_COUNT;
  let level = index % CLEARANCE_LEVEL_COUNT;
  let base = candidatesOffset + index * CANDIDATE_WORDS;
  let pathFlag = invalidFlagsOffset + section;
  let sigma = parameters[parametersOffset];
  let minimum = parameters[parametersOffset + 1u];
  let maximum = parameters[parametersOffset + 2u];
  if ((invalidFlags[pathFlag] | invalidFlags[pathFlag + 1u]) != 0u ||
      !isCorridorFrameValid(sigma, minimum, maximum)) {
    candidates[base + CANDIDATE_RADIUS] = 0u;
    return;
  }
  let start = bitcast<vec3f>(readCorridorWaypoint(section));
  let finish = bitcast<vec3f>(readCorridorWaypoint(section + 1u));
  let center = 0.5 * (start + finish);
  let fraction = f32(level) * CLEARANCE_LEVEL_STEP;
  let nominal = clamp(minimum + (maximum - minimum) * fraction, minimum, maximum);
  let clearance = select(nominal, maximum, level == CLEARANCE_LEVEL_COUNT - 1u);
  // Measure from the actual rounded center. By convexity the maximum centreline distance
  // occurs at one of the endpoints. The 2^-18 relative pad covers endpoint differences,
  // dot, sqrt and both radius operations. The distance floor covers flushed tiny products.
  let extent = max(getCorridorEndpointExtent(start, center), getCorridorEndpointExtent(finish, center));
  let radius = (extent + clearance) * (1.0 + 0x1p-18f);
  let centerWords = bitcast<vec3u>(center);
  candidates[base] = centerWords.x;
  candidates[base + 1u] = centerWords.y;
  candidates[base + 2u] = centerWords.z;
  candidates[base + CANDIDATE_RADIUS] = bitcast<u32>(radius);
  candidates[base + CANDIDATE_CLEARANCE] = bitcast<u32>(clearance);
`;

export const CORRIDOR_CONTACT_WGSL = /* wgsl */ `
${SPLAT_COLLISION_CONTACT_WGSL}
${CORRIDOR_CANDIDATE_LAYOUT_WGSL}
${CORRIDOR_EVIDENCE_WGSL}
${SCENE_STATE_WGSL}
${getShapeReaders('Splat', 'preparedScene')}

override SCENE_COUNT: u32;

fn testCorridorContact(candidateBase: u32, sceneRow: u32) -> u32 {
  let radiusWord = candidates[candidateBase + CANDIDATE_RADIUS];
  let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
  let sceneState = preparedScene[sceneBase + 3u];
  if (radiusWord == 0u || sceneState == SCENE_SKIPPED) { return NO_CORRIDOR_WITNESS; }
  if (sceneState == SCENE_INVALID) { return UNRESOLVED_WITNESS_BIT | sceneRow; }
  let sceneCenter = readSplatGroup(sceneBase);
  let ellipsoid = readSplatShape(sceneBase);
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  let sphere = CollisionShape(identity, vec3u(radiusWord));
  let sphereCenter = vec3u(candidates[candidateBase], candidates[candidateBase + 1u], candidates[candidateBase + 2u]);
  let score = getCollisionContactScore(sphere, ellipsoid, sphereCenter, sceneCenter.xyz,
    bitcast<u32>(parameters[parametersOffset]));
  if (score == NO_CONTACT_SCORE) { return UNRESOLVED_WITNESS_BIT | sceneRow; }
  return select(NO_CORRIDOR_WITNESS, sceneRow,
    bitcast<f32>(score) - 1.0 <= ${GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE});
}
`;

export const CORRIDOR_CLASSIFICATION_BODY = /* wgsl */ `
  let firstCandidate = index * CLEARANCE_LEVEL_COUNT;
  let radiusWord = candidates[candidatesOffset + firstCandidate * CANDIDATE_WORDS + CANDIDATE_RADIUS];
  var chosen = NO_CORRIDOR_WITNESS;
  var witness = NO_CORRIDOR_WITNESS;
  var code = ${ROW_STATUS.unresolved}u;
  if (radiusWord != 0u) {
    code = ${ROW_STATUS.clear}u;
    for (var level = 0u; level < CLEARANCE_LEVEL_COUNT; level++) {
      let candidateIndex = firstCandidate + level;
      let failure = readCorridorFailure(candidateIndex);
      if (failure != NO_CORRIDOR_WITNESS) {
        witness = failure & ~UNRESOLVED_WITNESS_BIT;
        let unresolved = (failure & UNRESOLVED_WITNESS_BIT) != 0u;
        if (level == 0u) {
          code = select(${ROW_STATUS.blocked}u, ${ROW_STATUS.unresolved}u, unresolved);
        } else {
          code = select(${ROW_STATUS.clearLimitedByContact}u, ${ROW_STATUS.clearLimitedByUnresolved}u, unresolved);
        }
        break;
      }
      chosen = candidateIndex;
    }
  }
  let choiceBase = choicesOffset + index * CORRIDOR_CHOICE_WORDS;
  choices[choiceBase] = chosen;
  choices[choiceBase + 1u] = witness;
  choices[choiceBase + 2u] = code;
  sectionStops[sectionStopsOffset + index] = select(NO_CORRIDOR_WITNESS, index, chosen == NO_CORRIDOR_WITNESS);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(code == ${ROW_STATUS.unresolved}u);
`;
