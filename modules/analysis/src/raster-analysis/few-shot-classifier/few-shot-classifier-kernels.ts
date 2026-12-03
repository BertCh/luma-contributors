// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  FEW_SHOT_CLASS_COUNTS_BASE,
  FEW_SHOT_DIRTY_CLASSES_WORD,
  FEW_SHOT_INVALID_COUNT_WORD,
  FEW_SHOT_MAXIMUM_TEMPERATURE_BITS,
  FEW_SHOT_MINIMUM_TEMPERATURE_BITS,
  FEW_SHOT_SUM_WORD_COUNT
} from './few-shot-classifier-parameters';

export const FEW_SHOT_TEMPERATURE_WGSL = /* wgsl */ `
fn validTemperature(bits: u32) -> bool {
  return bits >= ${FEW_SHOT_MINIMUM_TEMPERATURE_BITS}u && bits <= ${FEW_SHOT_MAXIMUM_TEMPERATURE_BITS}u;
}`;

export const FEW_SHOT_COUNT_DECLARATIONS = /* wgsl */ `
const MISSING: u32 = 0xffffffffu;
override EDIT_CAPACITY: u32;
fn getEditCount() -> u32 {
  return min(parameters[parametersOffset + 1u], EDIT_CAPACITY);
}`;

export const FEW_SHOT_MAP_DECLARATIONS = /* wgsl */ `
${FEW_SHOT_COUNT_DECLARATIONS}
${IS_FINITE_VALUE_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
override DIMENSIONS: u32;
override PIXEL_CENTER_SHIFT: f32;

fn getPixelRow(position: vec2f) -> u32 {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return MISSING; }
  let originX = vec2f(affine[affineOffset + 4u], affine[affineOffset + 6u]);
  let originY = vec2f(affine[affineOffset + 5u], affine[affineOffset + 7u]);
  // The integer-backed split subtraction keeps the residual through cancellation at the origin.
  let worldOffset = vec2f(
    sub_fp64(vec2f(position.x, 0.0), originX).x,
    sub_fp64(vec2f(position.y, 0.0), originY).x
  );
  let pixel = vec2f(
    dot(vec2f(affine[affineOffset], affine[affineOffset + 1u]), worldOffset),
    dot(vec2f(affine[affineOffset + 2u], affine[affineOffset + 3u]), worldOffset)
  ) + vec2f(PIXEL_CENTER_SHIFT);
  if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return MISSING; }
  if (any(pixel < vec2f(0.0)) || any(pixel >= vec2f(f32(WIDTH), f32(HEIGHT)))) {
    return MISSING;
  }
  let cell = vec2u(floor(pixel));
  return cell.y * WIDTH + cell.x;
}`;

export function getFewShotMapBody(hasMask: boolean): string {
  return /* wgsl */ `
if (index >= getEditCount()) { return; }
var pixelRow = MISSING;
if (edits[editsOffset + index * 2u + 1u] != MISSING) {
  let positionBase = positionsOffset + index * 2u;
  pixelRow = getPixelRow(vec2f(positions[positionBase], positions[positionBase + 1u]));
  ${hasMask ? 'if (pixelRow != MISSING && mask[maskOffset + pixelRow] == 0u) { pixelRow = MISSING; }' : ''}
  if (pixelRow != MISSING) {
    let vectorBase = vectorsOffset + pixelRow * DIMENSIONS;
    for (var component = 0u; component < DIMENSIONS; component++) {
      if ((vectors[vectorBase + component] & 0x7f800000u) == 0x7f800000u) {
        pixelRow = MISSING;
        break;
      }
    }
  }
}
mappedPixels[mappedPixelsOffset + index] = pixelRow;`;
}

export const FEW_SHOT_COMMIT_DECLARATIONS = /* wgsl */ `
${FEW_SHOT_COUNT_DECLARATIONS}
override LABEL_CAPACITY: u32;
override CLASS_COUNT: u32;
override SLOT_PIXELS_BASE: u32;
override PIXEL_OCCUPANCY_BASE: u32;
const CLASS_COUNTS_BASE: u32 = ${FEW_SHOT_CLASS_COUNTS_BASE}u;
`;

// One invocation serializes slot and occupancy updates, including multiple edits to the same slot.
// A zero class code is vacant. Other codes are the zero-based class plus one.
export const FEW_SHOT_COMMIT_BODY = /* wgsl */ `
var invalidCount = 0u;
var dirtyClasses = select(0u, MISSING, parameters[parametersOffset + 2u] != 0u);
let pixelBase = stateWordsOffset + SLOT_PIXELS_BASE;
let occupancyBase = stateWordsOffset + PIXEL_OCCUPANCY_BASE;
let classBase = stateWordsOffset + CLASS_COUNTS_BASE;
for (var editIndex = 0u; editIndex < getEditCount(); editIndex++) {
  let editBase = editsOffset + editIndex * 2u;
  let slot = edits[editBase];
  let classIndex = edits[editBase + 1u];
  let newPixel = mappedPixels[mappedPixelsOffset + editIndex];
  let changeBase = changesOffset + editIndex * 4u;
  changes[changeBase] = 0u;
  changes[changeBase + 2u] = 0u;
  let remove = classIndex == MISSING;
  if (slot >= LABEL_CAPACITY || (!remove && (classIndex >= CLASS_COUNT || newPixel == MISSING))) {
    invalidCount++;
    continue;
  }

  let oldClassCode = memoryClasses[memoryClassesOffset + slot];
  let oldPixel = stateWords[pixelBase + slot];
  let newClassCode = select(classIndex + 1u, 0u, remove);
  if (oldClassCode == newClassCode && (remove || oldPixel == newPixel)) { continue; }

  if (oldClassCode != 0u) {
    let oldClass = oldClassCode - 1u;
    stateWords[classBase + oldClass]--;
    stateWords[occupancyBase + oldPixel]--;
    dirtyClasses |= 1u << oldClass;
    changes[changeBase] = oldClassCode;
    changes[changeBase + 1u] = oldPixel;
  }
  if (!remove) {
    stateWords[classBase + classIndex]++;
    stateWords[occupancyBase + newPixel]++;
    dirtyClasses |= 1u << classIndex;
    changes[changeBase + 2u] = newClassCode;
    changes[changeBase + 3u] = newPixel;
    stateWords[pixelBase + slot] = newPixel;
  }
  memoryClasses[memoryClassesOffset + slot] = newClassCode;
}
stateWords[stateWordsOffset + ${FEW_SHOT_DIRTY_CLASSES_WORD}u] = dirtyClasses;
stateWords[stateWordsOffset + ${FEW_SHOT_INVALID_COUNT_WORD}u] = invalidCount;`;

// Finite f32 values are integers in units of 2^-149. Their significands have at most 24 bits,
// and the largest shift is 253. With at most 1024 labels, magnitude uses at most 287 bits.
// Nine words hold the signed sum exactly, so removing a label cannot erase smaller contributions.
export const FEW_SHOT_DELTA_DECLARATIONS = /* wgsl */ `
${FEW_SHOT_COUNT_DECLARATIONS}
override DIMENSIONS: u32;
override SUMS_BASE: u32;
const SUM_WORD_COUNT: u32 = ${FEW_SHOT_SUM_WORD_COUNT}u;

fn updatePrototypeSum(classIndex: u32, component: u32, bits: u32, remove: bool) {
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }
  let shift = max(exponent, 1u) - 1u;
  let firstWord = shift / 32u;
  let firstBit = shift % 32u;
  let low = significand << firstBit;
  let high = (significand >> 1u) >> (31u - firstBit);
  let subtract = ((bits >> 31u) != 0u) != remove;
  let base = stateWordsOffset + SUMS_BASE + (classIndex * DIMENSIONS + component) * SUM_WORD_COUNT;
  var carry = 0u;
  for (var word = firstWord; word < SUM_WORD_COUNT; word++) {
    let magnitude = select(select(0u, high, word == firstWord + 1u), low, word == firstWord);
    let previous = stateWords[base + word];
    if (subtract) {
      let partial = previous - magnitude;
      stateWords[base + word] = partial - carry;
      carry = u32(previous < magnitude || partial < carry);
    } else {
      let partial = previous + magnitude;
      let sum = partial + carry;
      stateWords[base + word] = sum;
      carry = u32(partial < previous || sum < partial);
    }
    if (word >= firstWord + 1u && carry == 0u) { break; }
  }
}`;

export const FEW_SHOT_DELTA_BODY = /* wgsl */ `
for (var editIndex = 0u; editIndex < getEditCount(); editIndex++) {
  let changeBase = changesOffset + editIndex * 4u;
  let oldClassCode = changes[changeBase];
  let newClassCode = changes[changeBase + 2u];
  if (oldClassCode != 0u) {
    let oldPixel = changes[changeBase + 1u];
    updatePrototypeSum(oldClassCode - 1u, index, vectors[vectorsOffset + oldPixel * DIMENSIONS + index], true);
  }
  if (newClassCode != 0u) {
    let newPixel = changes[changeBase + 3u];
    let value = vectors[vectorsOffset + newPixel * DIMENSIONS + index];
    let slot = edits[editsOffset + editIndex * 2u];
    updatePrototypeSum(newClassCode - 1u, index, value, false);
    memoryVectors[memoryVectorsOffset + slot * DIMENSIONS + index] = value;
  }
}`;

export const FEW_SHOT_PROTOTYPE_DECLARATIONS = /* wgsl */ `
${FIXED_POINT_WGSL}
override DIMENSIONS: u32;
override SUMS_BASE: u32;
const SUM_WORD_COUNT: u32 = ${FEW_SHOT_SUM_WORD_COUNT}u;

fn getPrototypeMeanBits(componentRow: u32, count: u32) -> u32 {
  let base = stateWordsOffset + SUMS_BASE + componentRow * SUM_WORD_COUNT;
  let negative = (stateWords[base + SUM_WORD_COUNT - 1u] >> 31u) != 0u;
  var firstNonzero = 0u;
  if (negative) {
    // Negation leaves the lower zero words alone and complements the words above this one.
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      if (stateWords[base + word] != 0u) {
        firstNonzero = word;
        break;
      }
    }
  }
  var highestWord = 0u;
  var high = 0u;
  var low = 0u;
  var sticky = false;
  var remainder = 0u;
  for (var wordsLeft = SUM_WORD_COUNT; wordsLeft > 0u; wordsLeft--) {
    let word = wordsLeft - 1u;
    var part = stateWords[base + word];
    if (negative) {
      if (word > firstNonzero) { part = ~part; }
      else if (word == firstNonzero) { part = 0u - part; }
    }

    // Long division with base-2^16 digits. Each dividend fits in u32 since count <= 1024.
    let upperDividend = (remainder << 16u) | (part >> 16u);
    let lowerDividend = ((upperDividend % count) << 16u) | (part & 0xffffu);
    let quotientWord = ((upperDividend / count) << 16u) | (lowerDividend / count);
    remainder = lowerDividend % count;

    if (high == 0u) {
      if (quotientWord != 0u) {
        highestWord = word;
        high = quotientWord;
      }
    } else if (word + 1u == highestWord) {
      low = quotientWord;
    } else {
      sticky = sticky || quotientWord != 0u;
    }
  }

  let sign = select(0u, 0x80000000u, negative);
  if (highestWord == 0u && high <= 0xffffffu) {
    let twiceRemainder = remainder * 2u;
    let roundUp = twiceRemainder > count || (twiceRemainder == count && (high & 1u) != 0u);
    // The integer quotient is already in float32 encoding through the first normal binade.
    return sign | (high + u32(roundUp));
  }

  let highestBit = firstLeadingBit(high);
  let shift = highestWord * 32u + highestBit - 23u;
  let compact = select(vec3u(high, 0u, 0u), vec3u(low, high, 0u), highestWord != 0u);
  let localShift = highestBit + select(0u, 32u, highestWord != 0u) - 23u;
  let significand = shiftFixedPointRight(compact, localShift);
  let roundBit = getFixedPointBit(compact, localShift - 1u) != 0u;
  let beyondHalf = sticky || remainder != 0u || hasFixedPointBitsBelow(compact, localShift - 1u);
  let roundUp = roundBit && (beyondHalf || (significand & 1u) != 0u);
  // Adding the leading bit sets the biased exponent. A rounded carry advances it as needed.
  return sign | ((shift << 23u) + significand + u32(roundUp));
}`;

export const FEW_SHOT_PROTOTYPE_BODY = /* wgsl */ `
let classIndex = index / DIMENSIONS;
let dirtyClasses = stateWords[stateWordsOffset + ${FEW_SHOT_DIRTY_CLASSES_WORD}u];
if ((dirtyClasses & (1u << classIndex)) == 0u) { return; }
let count = stateWords[stateWordsOffset + ${FEW_SHOT_CLASS_COUNTS_BASE}u + classIndex];
if (index % DIMENSIONS == 0u) { classCounts[classCountsOffset + classIndex] = count; }
if (count == 0u) {
  prototypes[prototypesOffset + index] = 0x7fc00000u;
} else {
  prototypes[prototypesOffset + index] = getPrototypeMeanBits(index, count);
}`;

export function getFewShotClassificationDeclarations(classCount: number): string {
  return /* wgsl */ `
${GET_QUIET_NAN_WGSL}
${FEW_SHOT_TEMPERATURE_WGSL}
const MISSING: u32 = 0xffffffffu;
const CLASS_COUNT: u32 = ${classCount}u;
override MATCH_COUNT: u32;

fn publishMissing(pixelRow: u32) {
  labels[labelsOffset + pixelRow] = MISSING;
  validity[validityOffset + pixelRow] = 0u;
  margin[marginOffset + pixelRow] = getQuietNaN();
  let probabilityBase = probabilitiesOffset + pixelRow * CLASS_COUNT;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    probabilities[probabilityBase + classIndex] = getQuietNaN();
  }
}`;
}

export function getFewShotClassificationBody(classCount: number, useNeighbors: boolean): string {
  return /* wgsl */ `
let temperatureBits = parameters[parametersOffset];
let matchBase = index * MATCH_COUNT;
if (!validTemperature(temperatureBits) || matchIds[matchIdsOffset + matchBase] == MISSING) {
  publishMissing(index);
  return;
}
let temperature = bitcast<f32>(temperatureBits);
let bestScore = clamp(matchScores[matchScoresOffset + matchBase], -1.0, 1.0);
var classWeights: array<f32, ${classCount}>;
var weightSum = 0.0;
for (var rank = 0u; rank < MATCH_COUNT; rank++) {
  let matchId = matchIds[matchIdsOffset + matchBase + rank];
  if (matchId == MISSING) { break; }
  let classIndex = ${useNeighbors ? 'memoryClasses[memoryClassesOffset + matchId] - 1u' : 'matchId'};
  let score = clamp(matchScores[matchScoresOffset + matchBase + rank], -1.0, 1.0);
  // -(1 - score) - (-(1 - bestScore)) = score - bestScore.
  let weight = exp((score - bestScore) / temperature);
  classWeights[classIndex] += weight;
  weightSum += weight;
}

var bestClass = MISSING;
var bestWeight = 0.0;
var secondWeight = 0.0;
let probabilityBase = probabilitiesOffset + index * CLASS_COUNT;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  let weight = classWeights[classIndex];
  probabilities[probabilityBase + classIndex] = weight / weightSum;
  if (weight > bestWeight) {
    secondWeight = bestWeight;
    bestWeight = weight;
    bestClass = classIndex;
  } else {
    secondWeight = max(secondWeight, weight);
  }
}
labels[labelsOffset + index] = ${useNeighbors ? 'bestClass' : 'matchIds[matchIdsOffset + matchBase]'};
validity[validityOffset + index] = 1u;
margin[marginOffset + index] = (bestWeight - secondWeight) / weightSum;`;
}
