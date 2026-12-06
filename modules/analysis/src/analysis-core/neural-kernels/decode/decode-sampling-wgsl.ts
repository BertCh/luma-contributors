// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../counter-random-stream/counter-random-stream-kernels';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../kernels/wgsl-common';

export const DECODE_LOGIT_KEY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_BITS_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
fn encodeLogit(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(0u, getZeroNormalizedOrderedKeyFromBits(bits), isFiniteValueBits(bits));
}
`;

// Float keys and original row IDs sort together. Only finite, retained keys acquire mass.
export function getDecodeSamplingLeavesWGSL(vocabularySize: number, leafCount: number) {
  return {
    declarations:
      IS_FINITE_VALUE_WGSL +
      /* wgsl */ `
fn decodeSamplingLogitBits(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}

fn scaleTinyLogit(word: u32) -> f32 {
  let magnitude = word & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    let scaled = f32(magnitude) * 0x1p-125f;
    return select(scaled, -scaled, (word >> 31u) != 0u);
  }
  // Raise the exponent of a small normal float by 24. Working on the bits
  // keeps the backend from factoring a scale out of the subsequent subtraction.
  return bitcast<f32>(word + 0x0c000000u);
}

fn softmaxMass(scoreWord: u32, maximumWord: u32, temperature: f32) -> f32 {
  let scoreMagnitude = scoreWord & 0x7fffffffu;
  let maximumMagnitude = maximumWord & 0x7fffffffu;
  // Adjacent floats above 2^-103 are at least one minimum normal apart.
  // Keep both operands in integer form until they can be rescaled. A normal
  // difference can still be wrong if subtraction flushes a subnormal operand.
  if (temperature <= 1.0 && max(scoreMagnitude, maximumMagnitude) <= 0x0c000000u) {
    let scaledDifference = scaleTinyLogit(scoreWord) - scaleTinyLogit(maximumWord);
    if (min(scoreMagnitude, maximumMagnitude) < 0x00800000u ||
        (scaledDifference < 0.0 && scaledDifference > -0x1p-102f)) {
      let scaledTemperature = temperature * 0x1p24f;
      if (scaledDifference * (1.0 / 128.0) <= -scaledTemperature) { return 0.0; }
      return exp(scaledDifference / scaledTemperature);
    }
  }
  let score = bitcast<f32>(scoreWord);
  let maximum = bitcast<f32>(maximumWord);
  if (score < 0.0 && maximum > 0.0 && (score <= -0x1p127f || maximum >= 0x1p127f)) {
    // The unscaled difference can overflow. A shift of -128 or less has zero f32 mass.
    if (temperature < 1.0) { return 0.0; }
    let belowZero = -score / temperature;
    let aboveZero = maximum / temperature;
    if (belowZero >= 128.0 || aboveZero >= 128.0) { return 0.0; }
    return exp(-(belowZero + aboveZero));
  }
  let difference = score - maximum;
  // Bound the division when temperature is small.
  if (difference * (1.0 / 128.0) <= -temperature) { return 0.0; }
  return exp(difference / temperature);
}
`,
    body: /* wgsl */ `
  let topK = parameters[parametersOffset];
  let topP = bitcast<f32>(parameters[parametersOffset + 1u]);
  let temperature = bitcast<f32>(parameters[parametersOffset + 2u]);
  var mass = 0.0;
  if (index < ${vocabularySize}u && (topK == 0u || index < topK) &&
      topK <= ${vocabularySize}u && isFiniteValue(topP) && topP >= 0x1p-126f && topP <= 1.0 &&
      isFiniteValue(temperature) && temperature >= 0x1p-126f) {
    let key = sortedKeys[sortedKeysOffset + index];
    if (key != 0u) {
      mass = softmaxMass(
        decodeSamplingLogitBits(key),
        decodeSamplingLogitBits(sortedKeys[sortedKeysOffset]),
        temperature);
    }
  }
  masses[massesOffset + ${leafCount}u + index] = mass;
`
  };
}

// Heap order: parent j owns children 2j and 2j+1. One dispatch per level, bottom up.
export function getDecodeSamplingParentWGSL(levelWidth: number) {
  return /* wgsl */ `
  let parent = ${levelWidth}u + index;
  let left = massesOffset + 2u * parent;
  masses[massesOffset + parent] = masses[left] + masses[left + 1u];
`;
}

export function getDecodeSamplingDrawWGSL(leafCount: number) {
  return {
    declarations:
      COUNTER_RANDOM_STREAM_WGSL +
      /* wgsl */ `
const LEAF_COUNT: u32 = ${leafCount}u;

fn massAt(node: u32) -> f32 {
  return masses[massesOffset + node];
}
`,
    body: /* wgsl */ `
  let total = massAt(1u);
  var chosen = 0xffffffffu;
  if (total > 0.0) {
    let topP = bitcast<f32>(parameters[parametersOffset + 1u]);
    var boundary = 2u * LEAF_COUNT - 1u;
    var retainedMass = total;
    if (topP < 1.0) {
      // Find the first leaf whose inclusive prefix reaches p * total. Skip zero
      // subtrees even if the threshold product rounds to zero.
      var remaining = topP * total;
      var before = 0.0;
      boundary = 1u;
      for (var level = 0u; level < ${Math.log2(leafCount)}u; level++) {
        let left = 2u * boundary;
        let leftMass = massAt(left);
        if (massAt(left + 1u) > 0.0 && (leftMass == 0.0 || remaining > leftMass)) {
          before += leftMass;
          remaining -= leftMass;
          boundary = left + 1u;
        } else {
          boundary = left;
        }
      }
      retainedMass = before + massAt(boundary);
    }

    let key = CounterRandomKey(
      parameters[parametersOffset + 3u], parameters[parametersOffset + 4u],
      parameters[parametersOffset + 5u], parameters[parametersOffset + 6u],
      parameters[parametersOffset + 7u]
    );
    var draw = counterRandomUniform(key) * retainedMass;
    var node = 1u;
    for (var level = 0u; level < ${Math.log2(leafCount)}u; level++) {
      let left = 2u * node;
      let leftMass = massAt(left);
      if (massAt(left + 1u) > 0.0 && (leftMass == 0.0 || draw >= leftMass)) {
        draw -= leftMass;
        node = left + 1u;
      } else {
        node = left;
      }
    }
    // f32 rounding at the upper boundary must not select a dropped token.
    let rank = min(node, boundary) - LEAF_COUNT;
    chosen = sortedTokens[sortedTokensOffset + rank];
  }
  token[tokenOffset] = chosen;
  complete[completeOffset] = select(0u, 1u, chosen != 0xffffffffu);
`
  };
}
