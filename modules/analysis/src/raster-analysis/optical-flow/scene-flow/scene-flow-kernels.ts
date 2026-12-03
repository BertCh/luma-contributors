// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  SCENE_FLOW_MAXIMUM_DEPTH,
  SCENE_FLOW_MAXIMUM_RAY_COMPONENT,
  SCENE_FLOW_MINIMUM_NORMAL,
  SCENE_FLOW_PARAMETER_LAYOUT
} from './scene-flow-parameters';

const layout = SCENE_FLOW_PARAMETER_LAYOUT;

const CAMERA_WORDS_WGSL = /* wgsl */ `
const FIRST_CAMERA = ${layout.firstCamera}u;
const SECOND_CAMERA = ${layout.secondCamera}u;
const FOCAL_LENGTH = ${layout.focalLength}u;
const PRINCIPAL_POINT = ${layout.principalPoint}u;
const NEAR_DEPTH = ${layout.near}u;
const FAR_DEPTH = ${layout.far}u;
const ORIGIN_DIFFERENCE = ${layout.originDifference}u;
const MAXIMUM_DEPTH_DIFFERENCE = ${layout.maximumDepthDifference}u;

fn parameterWord(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}

fn parameterPair(word: u32) -> vec2f {
  return vec2f(parameterWord(word), parameterWord(word + 1u));
}

fn parameterTriple(word: u32) -> vec3f {
  return vec3f(parameterPair(word), parameterWord(word + 2u));
}

fn finiteTriple(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn sceneBasis(camera: u32) -> mat3x3f {
  return mat3x3f(
    parameterTriple(camera + ${layout.right}u),
    parameterTriple(camera + ${layout.down}u),
    parameterTriple(camera + ${layout.forward}u)
  );
}
`;

export const SCENE_FLOW_PREPARE_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${CAMERA_WORDS_WGSL}

fn validCamera(camera: u32) -> bool {
  let focal = parameterPair(camera + FOCAL_LENGTH);
  let principal = parameterPair(camera + PRINCIPAL_POINT);
  let nearDepth = parameterWord(camera + NEAR_DEPTH);
  let farDepth = parameterWord(camera + FAR_DEPTH);
  if (!isFiniteValue(focal.x) || !isFiniteValue(focal.y) ||
      any(focal < vec2f(${SCENE_FLOW_MINIMUM_NORMAL})) ||
      !isFiniteValue(principal.x) || !isFiniteValue(principal.y) ||
      !isFiniteValue(nearDepth) || !isFiniteValue(farDepth) ||
      nearDepth < ${SCENE_FLOW_MINIMUM_NORMAL} || farDepth > ${SCENE_FLOW_MAXIMUM_DEPTH} ||
      nearDepth >= farDepth) {
    return false;
  }
  let basis = sceneBasis(camera);
  let right = basis[0];
  let down = basis[1];
  let forward = basis[2];
  if (!finiteTriple(right) || !finiteTriple(down) || !finiteTriple(forward)) { return false; }
  let lengths = vec3f(dot(right, right), dot(down, down), dot(forward, forward));
  let crossTerms = vec3f(dot(right, down), dot(right, forward), dot(down, forward));
  let handedness = dot(cross(right, down), forward);
  // The host packer produces a basis within a few float32 epsilons of a proper rotation.
  let tolerance = vec3f(0.0001);
  return all(abs(lengths - vec3f(1.0)) <= tolerance) &&
    all(abs(crossTerms) <= tolerance) && handedness > 0.0;
}
`;

export function getSceneFlowPrepareBody(hasInputComplete: boolean): string {
  return /* wgsl */ `
let originDifference = parameterTriple(ORIGIN_DIFFERENCE);
let maximumDifference = parameterWord(MAXIMUM_DEPTH_DIFFERENCE);
let permitted = ${hasInputComplete ? 'inputComplete[inputCompleteOffset] == 1u' : 'true'} &&
  validCamera(FIRST_CAMERA) && validCamera(SECOND_CAMERA) &&
  finiteTriple(originDifference) && isFiniteValue(maximumDifference) && maximumDifference >= 0.0;
let accepted = select(0u, 1u, permitted);
complete[completeOffset] = accepted;
approximation[approximationOffset] = accepted;
`;
}

function getPixelMathWGSL(width: number, height: number): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${CAMERA_WORDS_WGSL}
const WIDTH = ${width}u;
const HEIGHT = ${height}u;

struct SceneFlowLocation {
  anchor: vec2u,
  remainder: vec2f,
  usable: bool,
}

fn sourceLocation(pixel: u32) -> vec2u {
  return vec2u(pixel % WIDTH, pixel / WIDTH);
}

fn destinationLocation(pixel: u32, source: vec2u) -> SceneFlowLocation {
  let flow = vec2f(horizontal[horizontalOffset + pixel], vertical[verticalOffset + pixel]);
  if (!isFiniteValue(flow.x) || !isFiniteValue(flow.y)) {
    return SceneFlowLocation(source, vec2f(0.0), false);
  }
  let remaining = vec2u(WIDTH - 1u, HEIGHT - 1u) - source;
  if (any(flow < -vec2f(source)) || any(flow > vec2f(remaining))) {
    return SceneFlowLocation(source, vec2f(0.0), false);
  }
  // Truncation toward zero keeps even a tiny negative remainder separate from the anchor.
  let whole = vec2i(flow);
  return SceneFlowLocation(vec2u(vec2i(source) + whole), flow - vec2f(whole), true);
}

fn validDepth(depth: f32, camera: u32) -> bool {
  return isFiniteValue(depth) && depth >= parameterWord(camera + NEAR_DEPTH) &&
    depth <= parameterWord(camera + FAR_DEPTH);
}
`;
}

export function getSceneFlowGatherKernel(
  width: number,
  height: number,
  hasMask: boolean,
  hasSecondValidity: boolean
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${getPixelMathWGSL(width, height)}

fn readSecondDepth(column: u32, row: u32) -> f32 {
  let pixel = row * WIDTH + column;
  ${hasSecondValidity ? 'if (secondDepthValidity[secondDepthValidityOffset + pixel] == 0u) { return 0.0; }' : ''}
  let depth = secondDepthValues[secondDepthValuesOffset + pixel];
  return select(0.0, depth, validDepth(depth, SECOND_CAMERA));
}

fn gatherDepth(location: SceneFlowLocation) -> f32 {
  let anchor = location.anchor;
  let fraction = abs(location.remainder);
  // A nonzero remainder points to a neighbour within bounds by the earlier flow check.
  let neighbour = vec2u(vec2i(anchor) + vec2i(sign(location.remainder)));
  let anchorDepth = readSecondDepth(anchor.x, anchor.y);
  var columnDepth = anchorDepth;
  if (fraction.x > 0.0) { columnDepth = readSecondDepth(neighbour.x, anchor.y); }
  var rowDepth = anchorDepth;
  var diagonalDepth = columnDepth;
  if (fraction.y > 0.0) {
    rowDepth = readSecondDepth(anchor.x, neighbour.y);
    diagonalDepth = rowDepth;
    if (fraction.x > 0.0) { diagonalDepth = readSecondDepth(neighbour.x, neighbour.y); }
  }
  let nearest = min(min(anchorDepth, columnDepth), min(rowDepth, diagonalDepth));
  let farthest = max(max(anchorDepth, columnDepth), max(rowDepth, diagonalDepth));
  if (nearest == 0.0 || farthest - nearest > parameterWord(MAXIMUM_DEPTH_DIFFERENCE)) {
    return 0.0;
  }
  // Exact-centre and flat-depth matches retain the original depth without a reciprocal round trip.
  if (nearest == farthest) { return nearest; }
  // Twice inverse Z gives headroom against a subnormal weighted term at the far limit.
  let anchorRowInverse = mix(2.0 / anchorDepth, 2.0 / columnDepth, fraction.x);
  let neighbourRowInverse = mix(2.0 / rowDepth, 2.0 / diagonalDepth, fraction.x);
  let inverse = mix(anchorRowInverse, neighbourRowInverse, fraction.y);
  if (!isFiniteValue(inverse) || inverse <= 0.0) { return 0.0; }
  return clamp(2.0 / inverse, nearest, farthest);
}
`,
    body: /* wgsl */ `
var depth = 0.0;
if (complete[completeOffset] == 1u${hasMask ? ' && mask[maskOffset + index] != 0u' : ''}) {
  let location = destinationLocation(index, sourceLocation(index));
  if (location.usable) { depth = gatherDepth(location); }
}
matchedDepth[matchedDepthOffset + index] = depth;
`
  };
}

export function getSceneFlowLiftKernel(
  width: number,
  height: number,
  hasFirstValidity: boolean
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${getPixelMathWGSL(width, height)}

const MAXIMUM_RAY_COMPONENT = ${SCENE_FLOW_MAXIMUM_RAY_COMPONENT}f;

struct SceneFlowRayPoint {
  anchorPoint: vec3f,
  fractionalPoint: vec3f,
  usable: bool,
}

fn sceneRayPoint(camera: u32, anchor: vec2u, remainder: vec2f, depth: f32) -> SceneFlowRayPoint {
  let principal = parameterPair(camera + PRINCIPAL_POINT);
  let focal = parameterPair(camera + FOCAL_LENGTH);
  let maximum = vec2f(MAXIMUM_RAY_COMPONENT);
  let invalid = SceneFlowRayPoint(vec3f(0.0), vec3f(0.0), false);
  if (depth > MAXIMUM_RAY_COMPONENT || any(abs(principal) > maximum)) { return invalid; }

  let anchorOffset = vec2f(anchor) - principal;
  // Bound both terms and their sum before evaluating the quotient and depth product.
  let largestOffset = max(max(abs(anchorOffset), abs(remainder)), abs(anchorOffset + remainder));
  if (any(largestOffset > maximum * min(focal, vec2f(1.0)))) { return invalid; }
  let largestLateral = largestOffset / focal;
  if (any(largestLateral > maximum / max(depth, 1.0))) { return invalid; }

  let basis = sceneBasis(camera);
  let anchorLateral = anchorOffset / focal;
  let fractionalLateral = remainder / focal;
  return SceneFlowRayPoint(
    basis * vec3f(anchorLateral * depth, depth),
    basis * vec3f(fractionalLateral * depth, 0.0),
    true
  );
}
`,
    body: /* wgsl */ `
let destinationDepth = matchedDepth[matchedDepthOffset + index];
var result = vec3f(getNaN());
var usable = 0u;
if (destinationDepth > 0.0${hasFirstValidity ? ' && firstDepthValidity[firstDepthValidityOffset + index] != 0u' : ''}) {
  let sourceDepth = firstDepthValues[firstDepthValuesOffset + index];
  if (validDepth(sourceDepth, FIRST_CAMERA)) {
    let source = sourceLocation(index);
    let location = destinationLocation(index, source);
    if (location.usable) {
      let firstPoint = sceneRayPoint(FIRST_CAMERA, source, vec2f(0.0), sourceDepth);
      let secondPoint = sceneRayPoint(SECOND_CAMERA, location.anchor, location.remainder, destinationDepth);
      if (firstPoint.usable && secondPoint.usable) {
        let anchorDifference = (secondPoint.anchorPoint - firstPoint.anchorPoint) +
          parameterTriple(ORIGIN_DIFFERENCE);
        // A small fractional ray can survive in the displacement even if it rounds away
        // when added to either endpoint.
        let difference = anchorDifference + secondPoint.fractionalPoint;
        if (finiteTriple(difference)) {
          result = difference;
          usable = 1u;
        }
      }
    }
  }
}
let word = displacementOffset + 3u * index;
displacement[word] = result.x;
displacement[word + 1u] = result.y;
displacement[word + 2u] = result.z;
validity[validityOffset + index] = usable;
`
  };
}
