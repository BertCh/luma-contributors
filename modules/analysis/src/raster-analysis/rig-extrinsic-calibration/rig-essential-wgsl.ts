// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_PINHOLE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {COUNTER_RANDOM_STREAM_WGSL} from '../../analysis-core/counter-random-stream/counter-random-stream-kernels';
import {DENSE_SOLVE_STATUS_WGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  MAXIMUM_RIG_MATCH_COUNT,
  RIG_HYPOTHESIS_WORDS
} from './rig-extrinsic-calibration-parameters';

export const RIG_MATCH_WORDS = 5;

export const RIG_INTRINSICS_WGSL = /* wgsl */ `
${getGPUCameraRecordLoadWGSL('intrinsics', 'pinhole', 'readRigPinholeRecord')}
alias RigPinhole = array<f32, ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}>;

fn loadRigIntrinsics(camera: u32) -> RigPinhole {
  return readRigPinholeRecord(intrinsicsOffset + ${GPU_PINHOLE_RECORD_LAYOUT.wordCount}u * camera);
}

fn rigFocalLength(camera: RigPinhole) -> vec2f {
  return vec2f(camera[${GPU_PINHOLE_RECORD_LAYOUT.fx}], camera[${GPU_PINHOLE_RECORD_LAYOUT.fy}]);
}

fn rigIntrinsicsAreValid(camera: RigPinhole) -> bool {
  let focal = rigFocalLength(camera);
  let centre = vec2f(camera[${GPU_PINHOLE_RECORD_LAYOUT.cx}], camera[${GPU_PINHOLE_RECORD_LAYOUT.cy}]);
  return isFiniteValue(focal.x) && isFiniteValue(focal.y) &&
    isFiniteValue(centre.x) && isFiniteValue(centre.y) &&
    all(focal >= vec2f(0.001)) && all(focal <= vec2f(1000000.0)) &&
    all(abs(centre) <= vec2f(1000000.0));
}
`;

export function getGatherRigMatchesBody(withDepth: boolean): string {
  return /* wgsl */ `
let offset = pointsOffset + ${RIG_MATCH_WORDS}u * index;
points[offset] = getNaN();
if (index >= header[headerOffset]) { return; }
let leftRow = leftRows[leftRowsOffset + index];
let rightRow = rightRows[rightRowsOffset + index];
if (leftRow >= LEFT_COUNT || rightRow >= RIGHT_COUNT) { return; }
let leftCamera = loadRigIntrinsics(LEFT_CAMERA);
let rightCamera = loadRigIntrinsics(RIGHT_CAMERA);
if (!rigIntrinsicsAreValid(leftCamera) || !rigIntrinsicsAreValid(rightCamera)) { return; }
let leftPixel = leftCoordinatesOffset + 2u * leftRow;
let rightPixel = rightCoordinatesOffset + 2u * rightRow;
let left = unprojectPinhole(vec2f(leftCoordinates[leftPixel], leftCoordinates[leftPixel + 1u]), 1.0, leftCamera).xy;
let right = unprojectPinhole(vec2f(rightCoordinates[rightPixel], rightCoordinates[rightPixel + 1u]), 1.0, rightCamera).xy;
if (!isFiniteValue(left.x) || !isFiniteValue(left.y) ||
    !isFiniteValue(right.x) || !isFiniteValue(right.y) ||
    any(abs(left) > vec2f(16.0)) || any(abs(right) > vec2f(16.0))) { return; }
points[offset] = left.x;
points[offset + 1u] = left.y;
points[offset + 2u] = right.x;
points[offset + 3u] = right.y;
points[offset + 4u] = ${withDepth ? 'depth[depthOffset + leftRow]' : 'getNaN()'};
`;
}

export const RIG_COMPACT_MATCHES_BODY = /* wgsl */ `
var eligibleCount = 0u;
for (var slot = 0u; slot < MATCH_CAPACITY; slot++) {
  if (isFiniteValue(points[pointsOffset + ${RIG_MATCH_WORDS}u * slot])) {
    eligibleRows[eligibleRowsOffset + 1u + eligibleCount] = slot;
    eligibleCount++;
  }
}
eligibleRows[eligibleRowsOffset] = eligibleCount;
`;

export const RIG_ESSENTIAL_RANK_WGSL = /* wgsl */ `
struct RigEssentialRank {
  usable: bool,
  deficient: bool,
}

fn classifyRigEssentialRank(smallest: f32, second: f32, largest: f32) -> RigEssentialRank {
  let rankFloor = 2e-7 * largest;
  let gap = second - max(0.0, smallest);
  // A near-zero pair in the noise band without a separated null direction is unobservable.
  // A pair deep in the spectrum can instead come from mutually inconsistent matches.
  let deficient = second <= rankFloor || (second <= 2.0 * rankFloor && gap <= rankFloor);
  let usable = !deficient && gap > max(rankFloor, 0.5 * max(0.0, smallest));
  return RigEssentialRank(usable, deficient);
}
`;

// Hartley normalization and essential decomposition. For a left ray x and right ray y the
// row of A is vec_row(y x^T). The first eigenvector of A^T A minimizes ||A e|| at unit norm.
export const RIG_ESSENTIAL_WGSL = /* wgsl */ `
${DENSE_SOLVE_STATUS_WGSL}
${getSymmetricEigenWGSL(9)}
${getSymmetricEigenWGSL(3)}
${RIG_ESSENTIAL_RANK_WGSL}

const HYPOTHESIS_WORDS = ${RIG_HYPOTHESIS_WORDS}u;
const MAXIMUM_MATCHES = ${MAXIMUM_RIG_MATCH_COUNT}u;

struct RigRays {
  left: vec3f,
  right: vec3f,
}

struct RigLensPair {
  leftInverseFocal: vec2f,
  rightInverseFocal: vec2f,
  thresholdSquared: f32,
  minimumParallaxSquared: f32,
}

struct RigEssential {
  matrix: mat3x3f,
  valid: bool,
  rankDeficient: bool,
}

struct RigHypothesis {
  epipolarSupport: u32,
  support: u32,
  cost: f32,
  rotation: vec4f,
  direction: vec3f,
}

fn emptyRigHypothesis() -> RigHypothesis {
  return RigHypothesis(0u, 0u, 0.0, vec4f(0.0, 0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0));
}

fn readRigRays(row: u32) -> RigRays {
  let slot = eligibleRows[eligibleRowsOffset + 1u + row];
  let offset = pointsOffset + ${RIG_MATCH_WORDS}u * slot;
  return RigRays(
    vec3f(points[offset], points[offset + 1u], 1.0),
    vec3f(points[offset + 2u], points[offset + 3u], 1.0)
  );
}

fn getRigLensPair(left: RigPinhole, right: RigPinhole) -> RigLensPair {
  let threshold = rigParameter(2u);
  let parallax = rigParameter(3u);
  return RigLensPair(1.0 / rigFocalLength(left), 1.0 / rigFocalLength(right), threshold * threshold, parallax * parallax);
}

fn rigEssentialFromPose(rotation: mat3x3f, direction: vec3f) -> mat3x3f {
  return mat3x3f(cross(direction, rotation[0]), cross(direction, rotation[1]), cross(direction, rotation[2]));
}

fn rigSampsonCost(essential: mat3x3f, pair: RigRays, lens: RigLensPair) -> f32 {
  let rightLine = essential * pair.left;
  let leftLine = transpose(essential) * pair.right;
  let first = leftLine.xy * lens.leftInverseFocal;
  let second = rightLine.xy * lens.rightInverseFocal;
  let denominator = dot(first, first) + dot(second, second);
  let constraint = dot(pair.right, rightLine);
  if (!(denominator > 1e-22)) { return 2.0 * lens.thresholdSquared; }
  return constraint * constraint / denominator;
}

// For unit rays a = R x and b = y, solve rightRange*b - leftRange*a = direction.
fn rigRayRanges(rotated: vec3f, right: vec3f, direction: vec3f, minimumSquared: f32) -> vec2f {
  let perpendicular = cross(rotated, right);
  let denominator = dot(perpendicular, perpendicular);
  if (!(denominator >= minimumSquared)) { return vec2f(0.0); }
  return vec2f(
    dot(cross(right, direction), perpendicular),
    dot(cross(rotated, direction), perpendicular)
  ) / denominator;
}

fn rigRayIsInlier(
  pair: RigRays, lens: RigLensPair, rotation: mat3x3f, direction: vec3f, essential: mat3x3f
) -> bool {
  return rigSampsonCost(essential, pair, lens) <= lens.thresholdSquared &&
    all(rigRayRanges(normalize(rotation * pair.left), normalize(pair.right),
      direction, lens.minimumParallaxSquared) > vec2f(0.0));
}

fn fitRigEssential(
  rows: ptr<function, array<u32, MAXIMUM_MATCHES>>, rowCount: u32
) -> RigEssential {
  let invalid = RigEssential(mat3x3f(), false, false);
  let deficient = RigEssential(mat3x3f(), false, true);
  if (rowCount < 8u) { return invalid; }
  var leftCenter = vec2f(0.0);
  var rightCenter = vec2f(0.0);
  for (var row = 0u; row < rowCount; row++) {
    let pair = readRigRays((*rows)[row]);
    leftCenter += pair.left.xy;
    rightCenter += pair.right.xy;
  }
  leftCenter /= f32(rowCount);
  rightCenter /= f32(rowCount);
  var leftSpread = 0.0;
  var rightSpread = 0.0;
  for (var row = 0u; row < rowCount; row++) {
    let pair = readRigRays((*rows)[row]);
    leftSpread += length(pair.left.xy - leftCenter);
    rightSpread += length(pair.right.xy - rightCenter);
  }
  if (!(min(leftSpread, rightSpread) > 1e-5 * f32(rowCount))) { return deficient; }
  let leftScale = sqrt(2.0) * f32(rowCount) / leftSpread;
  let rightScale = sqrt(2.0) * f32(rowCount) / rightSpread;
  var gram: array<f32, 81>;
  for (var row = 0u; row < rowCount; row++) {
    let pair = readRigRays((*rows)[row]);
    let left = vec3f((pair.left.xy - leftCenter) * leftScale, 1.0);
    let right = vec3f((pair.right.xy - rightCenter) * rightScale, 1.0);
    var coefficients = array<f32, 9>(
      right.x * left.x, right.x * left.y, right.x,
      right.y * left.x, right.y * left.y, right.y,
      left.x, left.y, 1.0
    );
    for (var first = 0u; first < 9u; first++) {
      for (var second = 0u; second <= first; second++) {
        gram[9u * first + second] += coefficients[first] * coefficients[second];
      }
    }
  }
  var vectors: array<f32, 81>;
  let eigen = getSymmetricEigen_9(&gram, &vectors, 9u, 24u, 1e-8);
  if (eigen.status != DENSE_SOLVE_OK) { return invalid; }
  let rank = classifyRigEssentialRank(eigen.values[0], eigen.values[1], eigen.values[8]);
  if (rank.deficient) { return deficient; }
  if (!rank.usable) { return invalid; }
  let normalized = mat3x3f(
    vec3f(vectors[0], vectors[27], vectors[54]),
    vec3f(vectors[9], vectors[36], vectors[63]),
    vec3f(vectors[18], vectors[45], vectors[72])
  );
  let leftNormalization = mat3x3f(
    vec3f(leftScale, 0.0, 0.0), vec3f(0.0, leftScale, 0.0), vec3f(-leftScale * leftCenter, 1.0)
  );
  let rightNormalization = mat3x3f(
    vec3f(rightScale, 0.0, 0.0), vec3f(0.0, rightScale, 0.0), vec3f(-rightScale * rightCenter, 1.0)
  );
  return RigEssential(transpose(rightNormalization) * normalized * leftNormalization, true, false);
}

fn scoreRigEssential(
  estimate: RigEssential, lens: RigLensPair, eligibleCount: u32, minimumInliers: u32
) -> RigHypothesis {
  var result = emptyRigHypothesis();
  if (!estimate.valid) { return result; }
  let essential = estimate.matrix;
  let normal = transpose(essential) * essential;
  var gram = array<f32, 9>(
    normal[0].x, normal[1].x, normal[2].x, normal[0].y, normal[1].y, normal[2].y,
    normal[0].z, normal[1].z, normal[2].z
  );
  var vectors: array<f32, 9>;
  let eigen = getSymmetricEigen_3(&gram, &vectors, 3u, 16u, 1e-7);
  if (eigen.status != DENSE_SOLVE_OK || !(eigen.values[2] > 0.0) ||
      !(eigen.values[1] > 0.25 * eigen.values[2])) { return result; }
  let rightFirst = normalize(vec3f(vectors[2], vectors[5], vectors[8]));
  let rightSecond = normalize(vec3f(vectors[1], vectors[4], vectors[7]));
  let rightThird = normalize(cross(rightFirst, rightSecond));
  let leftFirst = normalize(essential * rightFirst);
  let secondRaw = essential * rightSecond;
  let leftSecond = normalize(secondRaw - leftFirst * dot(leftFirst, secondRaw));
  let direction = normalize(cross(leftFirst, leftSecond));
  let leftBasis = mat3x3f(leftFirst, leftSecond, direction);
  let rightBasis = mat3x3f(rightFirst, cross(rightThird, rightFirst), rightThird);
  let quarterTurn = mat3x3f(vec3f(0.0, 1.0, 0.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0));
  let firstRotation = leftBasis * quarterTurn * transpose(rightBasis);
  let secondRotation = leftBasis * transpose(quarterTurn) * transpose(rightBasis);
  if (!rigRotationIsProper(firstRotation) || !rigRotationIsProper(secondRotation)) { return result; }
  // Replacing both nonzero singular values by one gives the same epipolar constraint,
  // up to sign, for all four (rotation, signed translation) candidates.
  let projected = rigEssentialFromPose(firstRotation, direction);
  var votes: array<u32, 4>;
  for (var row = 0u; row < eligibleCount; row++) {
    let pair = readRigRays(row);
    let cost = rigSampsonCost(projected, pair, lens);
    result.cost += min(cost, lens.thresholdSquared);
    if (cost <= lens.thresholdSquared) {
      result.epipolarSupport++;
      let right = normalize(pair.right);
      let firstRanges = rigRayRanges(normalize(firstRotation * pair.left), right, direction, lens.minimumParallaxSquared);
      let secondRanges = rigRayRanges(normalize(secondRotation * pair.left), right, direction, lens.minimumParallaxSquared);
      votes[0] += u32(all(firstRanges > vec2f(0.0)));
      votes[1] += u32(all(firstRanges < vec2f(0.0)));
      votes[2] += u32(all(secondRanges > vec2f(0.0)));
      votes[3] += u32(all(secondRanges < vec2f(0.0)));
    }
  }
  var best = 0u;
  var second = 0u;
  for (var poseIndex = 1u; poseIndex < 4u; poseIndex++) {
    if (votes[poseIndex] > votes[best]) {
      second = votes[best];
      best = poseIndex;
    } else {
      second = max(second, votes[poseIndex]);
    }
  }
  let bestSupport = votes[best];
  if (bestSupport >= minimumInliers && 5u * bestSupport >= 3u * result.epipolarSupport &&
      4u * second < 3u * bestSupport) {
    result.support = bestSupport;
    var rotation = firstRotation;
    if (best >= 2u) { rotation = secondRotation; }
    result.rotation = rotationToQuaternion(rotation);
    result.direction = select(direction, -direction, best % 2u == 1u);
  }
  return result;
}

fn preferRigHypothesis(first: RigHypothesis, second: RigHypothesis) -> bool {
  return first.support > second.support ||
    (first.support == second.support && first.support > 0u && first.cost < second.cost);
}
`;

export const RIG_HYPOTHESIS_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}

fn writeRigHypothesis(hypothesis: u32, model: RigHypothesis) {
  let offset = hypothesesOffset + hypothesis * HYPOTHESIS_WORDS;
  hypotheses[offset] = model.epipolarSupport;
  hypotheses[offset + 1u] = model.support;
  hypotheses[offset + 2u] = bitcast<u32>(model.cost);
  hypotheses[offset + 3u] = bitcast<u32>(model.rotation.x);
  hypotheses[offset + 4u] = bitcast<u32>(model.rotation.y);
  hypotheses[offset + 5u] = bitcast<u32>(model.rotation.z);
  hypotheses[offset + 6u] = bitcast<u32>(model.rotation.w);
  hypotheses[offset + 7u] = bitcast<u32>(model.direction.x);
  hypotheses[offset + 8u] = bitcast<u32>(model.direction.y);
  hypotheses[offset + 9u] = bitcast<u32>(model.direction.z);
}
`;

export const RIG_SAMPLE_BODY = /* wgsl */ `
var candidate = emptyRigHypothesis();
let eligibleCount = eligibleRows[eligibleRowsOffset];
let minimumInliers = parameters[parametersOffset + 4u];
if (rigParametersAreValid() && eligibleCount >= minimumInliers) {
  var rows: array<u32, MAXIMUM_MATCHES>;
  // Floyd's sampling without replacement. At draw k, previous draws cannot contain limit.
  for (var draw = 0u; draw < 8u; draw++) {
    let limit = eligibleCount - 8u + draw;
    let bound = limit + 1u;
    var chosen = bound;
    for (var retry = 0u; retry < 4u; retry++) {
      let word = counterRandomUint32(CounterRandomKey(
        parameters[parametersOffset], parameters[parametersOffset + 1u], EDGE_INDEX, index, 4u * draw + retry
      ));
      chosen = philoxBelow(word, bound);
      if (chosen < bound) { break; }
    }
    if (chosen == bound) {
      writeRigHypothesis(index, candidate);
      return;
    }
    var repeated = false;
    for (var earlier = 0u; earlier < draw; earlier++) {
      repeated = repeated || rows[earlier] == chosen;
    }
    rows[draw] = select(chosen, limit, repeated);
  }
  let lens = getRigLensPair(loadRigIntrinsics(LEFT_CAMERA), loadRigIntrinsics(RIGHT_CAMERA));
  candidate = scoreRigEssential(fitRigEssential(&rows, 8u), lens, eligibleCount, minimumInliers);
}
writeRigHypothesis(index, candidate);
`;

export const RIG_REFIT_WGSL = /* wgsl */ `
fn readRigHypothesis(hypothesis: u32) -> RigHypothesis {
  let offset = hypothesesOffset + hypothesis * HYPOTHESIS_WORDS;
  return RigHypothesis(
    hypotheses[offset], hypotheses[offset + 1u], bitcast<f32>(hypotheses[offset + 2u]),
    vec4f(bitcast<f32>(hypotheses[offset + 3u]), bitcast<f32>(hypotheses[offset + 4u]),
      bitcast<f32>(hypotheses[offset + 5u]), bitcast<f32>(hypotheses[offset + 6u])),
    vec3f(bitcast<f32>(hypotheses[offset + 7u]), bitcast<f32>(hypotheses[offset + 8u]),
      bitcast<f32>(hypotheses[offset + 9u]))
  );
}

struct RigSupportFit {
  estimate: RigEssential,
  count: u32,
}

fn fitRigSupport(winner: RigHypothesis, lens: RigLensPair, eligibleCount: u32) -> RigSupportFit {
  var rows: array<u32, MAXIMUM_MATCHES>;
  var support = 0u;
  let rotation = quaternionToRotation(winner.rotation);
  let essential = rigEssentialFromPose(rotation, winner.direction);
  for (var row = 0u; row < eligibleCount; row++) {
    if (rigRayIsInlier(readRigRays(row), lens, rotation, winner.direction, essential)) {
      rows[support] = row;
      support++;
    }
  }
  return RigSupportFit(fitRigEssential(&rows, support), support);
}

fn rigObservationIsRankDeficient(eligibleCount: u32) -> bool {
  var rows: array<u32, MAXIMUM_MATCHES>;
  for (var row = 0u; row < eligibleCount; row++) { rows[row] = row; }
  return fitRigEssential(&rows, eligibleCount).rankDeficient;
}
`;

export const RIG_DEPTH_SCALE_WGSL = /* wgsl */ `
fn depthRigScale(winner: RigHypothesis, lens: RigLensPair, eligibleCount: u32) -> f32 {
  var estimates: array<f32, MAXIMUM_MATCHES>;
  var count = 0u;
  let rotation = quaternionToRotation(winner.rotation);
  let essential = rigEssentialFromPose(rotation, winner.direction);
  for (var row = 0u; row < eligibleCount; row++) {
    let pair = readRigRays(row);
    let slot = eligibleRows[eligibleRowsOffset + 1u + row];
    let depth = points[pointsOffset + ${RIG_MATCH_WORDS}u * slot + 4u];
    if (inRigRange(depth, 1e-5, 100000.0) &&
        rigSampsonCost(essential, pair, lens) <= lens.thresholdSquared) {
      let ranges = rigRayRanges(normalize(rotation * pair.left), normalize(pair.right),
        winner.direction, lens.minimumParallaxSquared);
      if (all(ranges > vec2f(0.0))) {
        // The triangulation uses unit rays and a unit baseline. Convert range to axial Z.
        let estimate = depth * length(pair.left) / ranges.x;
        if (inRigRange(estimate, 1e-5, 100000.0)) {
          // Fixed-capacity insertion sort, once for the winning hypothesis.
          var insertion = count;
          while (insertion > 0u) {
            if (estimates[insertion - 1u] <= estimate) { break; }
            estimates[insertion] = estimates[insertion - 1u];
            insertion--;
          }
          estimates[insertion] = estimate;
          count++;
        }
      }
    }
  }
  if (count < 3u) { return 0.0; }
  return 0.5 * (estimates[(count - 1u) / 2u] + estimates[count / 2u]);
}
`;

export function getRigResolveBody(withDepth: boolean): string {
  return /* wgsl */ `
var code = header[headerOffset + 1u];
var winner = emptyRigHypothesis();
var measurement = rigIdentityPose();
let left = loadRigIntrinsics(LEFT_CAMERA);
let right = loadRigIntrinsics(RIGHT_CAMERA);
let eligibleCount = eligibleRows[eligibleRowsOffset];
let minimumInliers = parameters[parametersOffset + 4u];
if (code == EDGE_OK) {
  if (!rigParametersAreValid() || !rigIntrinsicsAreValid(left) || !rigIntrinsicsAreValid(right)) {
    code = EDGE_INVALID_INPUT;
  } else if (eligibleCount < minimumInliers) {
    code = EDGE_INSUFFICIENT_OVERLAP;
  } else {
    var epipolarSupport = 0u;
    for (var hypothesis = 0u; hypothesis < HYPOTHESIS_COUNT; hypothesis++) {
      let candidate = readRigHypothesis(hypothesis);
      epipolarSupport = max(epipolarSupport, candidate.epipolarSupport);
      if (preferRigHypothesis(candidate, winner)) { winner = candidate; }
    }
    if (winner.support == 0u) {
      code = EDGE_NO_CONSENSUS;
      // A failed set of draws alone says nothing about the geometry of the complete observation.
      if (epipolarSupport >= minimumInliers || rigObservationIsRankDeficient(eligibleCount)) {
        code = EDGE_DEGENERATE_GEOMETRY;
      }
    } else {
      let lens = getRigLensPair(left, right);
      let support = fitRigSupport(winner, lens, eligibleCount);
      winner.support = support.count;
      if (support.count < minimumInliers || !support.estimate.valid) {
        // A minimal sample can have a unique nullspace even when its cheirality support does not.
        code = select(EDGE_NO_CONSENSUS, EDGE_DEGENERATE_GEOMETRY, support.estimate.rankDeficient);
      } else {
        var proposal = scoreRigEssential(support.estimate, lens, eligibleCount, minimumInliers);
        if (preferRigHypothesis(proposal, winner)) {
          let proposalSupport = fitRigSupport(proposal, lens, eligibleCount);
          proposal.support = proposalSupport.count;
          if (proposalSupport.estimate.valid && proposal.support >= minimumInliers &&
              preferRigHypothesis(proposal, winner)) {
            winner = proposal;
          }
        }
        let scale = ${withDepth ? 'depthRigScale(winner, lens, eligibleCount)' : 'baseline[baselineOffset]'};
        if (!inRigRange(scale, 1e-5, 100000.0)) {
          code = EDGE_MISSING_METRIC_SCALE;
        } else {
          // Essential R and t map left into right. Pose-graph edges measure left^-1 * right.
          measurement = inverseRigPose(RigidPose(winner.rotation, winner.direction * scale));
        }
      }
    }
  }
}
writeRigEdge(EDGE_INDEX, LEFT_CAMERA, RIGHT_CAMERA, code, winner.support, measurement);
`;
}
