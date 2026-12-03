// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../analysis-core/kernels/wgsl-common';
import {STREET_LAYOUT_INVALID_WGSL} from '../street-statistics-kernels';

export const STREET_TURN_ANGLES_DECLARATIONS = `
${GET_NAN_WGSL}
${GUARDED_ATAN2_WGSL}
${STREET_LAYOUT_INVALID_WGSL}
${EXACT_ORIENTATION_WGSL}
fn isTraversableCost(cost: f32) -> bool {
  let bits = bitcast<u32>(cost);
  return (bits & 0x7fffffffu) == 0u ||
    (bits >= 0x00800000u && bits <= bitcast<u32>(0x1p115f));
}
fn getOutwardBearing(orientedChain: u32) -> vec2<f32> {
  let base = endpointBearingsOffset + (orientedChain / 2u) * 4u + (orientedChain % 2u) * 2u;
  return vec2<f32>(endpointBearings[base], endpointBearings[base + 1u]);
}
fn getBearingMagnitude(bearing: vec2<f32>) -> f32 {
  let magnitude = abs(bearing);
  if (!all(magnitude <= vec2<f32>(0x1p121f))) { return 0.0; }
  return max(magnitude.x, magnitude.y);
}`;

export const STREET_TURN_ANGLES_WGSL = `
  signedAngles[signedAnglesOffset + index] = getNaN();
  let liveCount = chainCount[chainCountOffset];
  if ((flags[flagsOffset] & LAYOUT_INVALID) != 0u || liveCount > CHAIN_CAPACITY) { return; }
  let incoming = turnPairs[turnPairsOffset + index * 2u];
  let outgoing = turnPairs[turnPairsOffset + index * 2u + 1u];
  if (incoming / 2u >= liveCount || outgoing / 2u >= liveCount) { return; }
  let arrival = incoming ^ 1u;
  if (chainNodes[chainNodesOffset + arrival] != chainNodes[chainNodesOffset + outgoing] ||
      !isTraversableCost(chainCosts[chainCostsOffset + incoming]) ||
      !isTraversableCost(chainCosts[chainCostsOffset + outgoing])) { return; }
  let incomingBearing = -getOutwardBearing(arrival);
  let outgoingBearing = getOutwardBearing(outgoing);
  let incomingMagnitude = getBearingMagnitude(incomingBearing);
  let outgoingMagnitude = getBearingMagnitude(outgoingBearing);
  if (incomingMagnitude < 0x1p-126f || outgoingMagnitude < 0x1p-126f) { return; }
  let incomingDirection = incomingBearing / incomingMagnitude;
  let outgoingDirection = outgoingBearing / outgoingMagnitude;
  let crossProduct = incomingDirection.x * outgoingDirection.y -
    incomingDirection.y * outgoingDirection.x;
  let dotProduct = dot(incomingDirection, outgoingDirection);
  if (dotProduct < 0.0 && abs(crossProduct) <= 4.0e-6) {
    // Unit-range products can cancel or lose their sign near the atan2 branch cut.
    // Determine the sign from the unnormalized float32 displacements in integer arithmetic.
    let turnSign = orientExact(vec2<f32>(0.0), incomingBearing, outgoingBearing);
    if (turnSign == 2) { return; }
    var angleMagnitude = 3.141592653589793f;
    if (turnSign != 0 && crossProduct != 0.0) {
      angleMagnitude = guardedAtan2(abs(crossProduct), dotProduct);
    }
    signedAngles[signedAnglesOffset + index] = select(angleMagnitude, -angleMagnitude, turnSign < 0);
    return;
  }
  signedAngles[signedAnglesOffset + index] = guardedAtan2(crossProduct, dotProduct);`;

export const PREPARE_STREET_ANGLE_TOTALS_DECLARATIONS = IS_FINITE_VALUE_WGSL;
export const PREPARE_STREET_ANGLE_TOTALS_WGSL = `
  let angle = signedAngles[signedAnglesOffset + index];
  let valid = isFiniteValue(angle);
  validPairs[validPairsOffset + index] = select(0u, 1u, valid);
  absoluteAngles[absoluteAnglesOffset + index] = select(0.0, abs(angle), valid);`;

export const PUBLISH_STREET_ANGLE_TOTALS_DECLARATIONS = `${GET_NAN_WGSL}
${STREET_LAYOUT_INVALID_WGSL}`;
export const PUBLISH_STREET_ANGLE_TOTALS_WGSL = `
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  let usableCount = validCount[validCountOffset + index];
  let total = angleSum[angleSumOffset + index];
  let usable = layoutValid && usableCount > 0u;
  var average = getNaN();
  if (usable) { average = total / f32(usableCount); }
  sum[sumOffset + index] = select(getNaN(), total, layoutValid);
  mean[meanOffset + index] = average;
  validity[validityOffset + index] = select(0u, 1u, usable);`;
