// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  pixelEdgeToCentre
} from '../../analysis-core/contracts/camera-geometry';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD} from './object-propagation-parameters';

const MISSING_WGSL = `const MISSING: u32 = ${GPU_BACKGROUND_LABEL}u;`;
const OBJECT_COUNT_WGSL = 'override OBJECT_COUNT: u32;';
const IMAGE_SIZE_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
const FIRST_IMAGE_EDGE: f32 = ${pixelEdgeToCentre(0)};
`;
const BOX_WGSL = /* wgsl */ `
${IMAGE_SIZE_WGSL}
${IS_FINITE_VALUE_WGSL}

fn lastImageEdge() -> vec2f {
  return vec2f(f32(WIDTH), f32(HEIGHT)) + vec2f(FIRST_IMAGE_EDGE);
}

fn readReferenceBox(row: u32) -> vec4f {
  let word = referenceBoxesOffset + 4u * row;
  return vec4f(
    referenceBoxes[word], referenceBoxes[word + 1u],
    referenceBoxes[word + 2u], referenceBoxes[word + 3u]);
}

fn isUsableBox(box: vec4f) -> bool {
  return isFiniteValue(box.x) && isFiniteValue(box.y) &&
    isFiniteValue(box.z) && isFiniteValue(box.w) &&
    all(box.xy >= vec2f(FIRST_IMAGE_EDGE)) &&
    all(box.zw <= lastImageEdge()) &&
    all(box.xy < box.zw);
}
`;

const THRESHOLD_WGSL = /* wgsl */ `
fn isUsableDriftThreshold(threshold: f32) -> bool {
  return isFiniteValue(threshold) &&
    threshold >= 0.0 && threshold <= ${MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD}.0;
}
`;

// The low half sums unresolved rows and the high half sums incomplete rows. Neither sum can
// exceed the maximum object count (4096).
const STATUS_WGSL = /* wgsl */ `
const INCOMPLETE_ROW: u32 = 0x10000u;
const UNRESOLVED_MASK: u32 = 0xffffu;
`;

export function getFlowHistoryEligibilityWGSL(
  masks: readonly string[],
  certificates: readonly string[],
  hasFrameGap: boolean
) {
  const checks = [
    ...masks.map(name => `${name}[${name}Offset + index] != 0u`),
    ...certificates.map(name => `${name}[${name}Offset] == 1u`),
    ...(hasFrameGap ? ['frameGap[frameGapOffset] != 0u'] : [])
  ];
  return /* wgsl */ `
eligible[eligibleOffset + index] = select(0u, 1u, ${checks.join(' && ')});
`;
}

export function getComposeFlowWGSL(hasPreviousFlow: boolean) {
  return {
    declarations: /* wgsl */ `
${IMAGE_SIZE_WGSL}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}

fn isFiniteFlow(displacement: vec2f) -> bool {
  return isFiniteValue(displacement.x) && isFiniteValue(displacement.y);
}

${
  hasPreviousFlow
    ? /* wgsl */ `
// Called at a rounded left-edge tie. If the larger operand is more than
// twice the edge magnitude, the terms cancelled exactly by Sterbenz's lemma.
// Otherwise subtract the larger operand from the edge exactly and test the other.
fn belowIncludedEdge(first: f32, second: f32, edge: f32) -> bool {
  let firstIsLarger = abs(first) >= abs(second);
  let larger = select(second, first, firstIsLarger);
  let smaller = select(first, second, firstIsLarger);
  return 0.5 * abs(larger) <= abs(edge) && smaller < edge - larger;
}

fn readPreviousFlow(pixel: vec2i) -> vec2f {
  let sourceIndex = u32(pixel.y) * WIDTH + u32(pixel.x);
  return vec2f(previousHorizontal[previousHorizontalOffset + sourceIndex],
               previousVertical[previousVerticalOffset + sourceIndex]);
}

fn samplePreviousFlow(pixel: vec2i, displacement: vec2f, lastCenter: vec2i) -> vec2f {
  // Compute offsets before adding the integer pixel to preserve fractional precision.
  let lowerOffset = floor(displacement);
  let upperOffset = ceil(displacement);
  let lower = clamp(pixel + vec2i(lowerOffset), vec2i(0), lastCenter);
  let upper = clamp(pixel + vec2i(upperOffset), vec2i(0), lastCenter);
  let upperWeight = displacement - lowerOffset;
  let lowerWeight = select(upperOffset - displacement, vec2f(1.0), lowerOffset == upperOffset);
  // At an exact center the corresponding indices coincide, so all reads cover only positive
  // weight taps. At an outer half-pixel border, both indices on that axis clamp to the edge.
  let upperLeft = readPreviousFlow(lower);
  let upperRight = readPreviousFlow(vec2i(upper.x, lower.y));
  let lowerLeft = readPreviousFlow(vec2i(lower.x, upper.y));
  let lowerRight = readPreviousFlow(upper);
  if (!isFiniteFlow(upperLeft) || !isFiniteFlow(upperRight) ||
      !isFiniteFlow(lowerLeft) || !isFiniteFlow(lowerRight)) {
    return vec2f(getNaN());
  }
  let firstRow = lowerWeight.x * upperLeft + upperWeight.x * upperRight;
  let secondRow = lowerWeight.x * lowerLeft + upperWeight.x * lowerRight;
  return lowerWeight.y * firstRow + upperWeight.y * secondRow;
}
`
    : ''
}
`,
    body: /* wgsl */ `
let horizontalAddress = nextHorizontalOffset + index;
let verticalAddress = nextVerticalOffset + index;
nextHorizontal[horizontalAddress] = getNaN();
nextVertical[verticalAddress] = getNaN();
if (eligible[eligibleOffset + index] == 0u) { return; }
let displacement = vec2f(horizontal[horizontalOffset + index], vertical[verticalOffset + index]);
if (!isFiniteFlow(displacement)) { return; }
let pixel = vec2i(i32(index % WIDTH), i32(index / WIDTH));
let lastCenter = vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1);
let firstEdge = vec2f(-pixel) + vec2f(FIRST_IMAGE_EDGE);
let lastEdge = vec2f(lastCenter - pixel) - vec2f(FIRST_IMAGE_EDGE);
if (any(displacement < firstEdge) || any(displacement >= lastEdge)) { return; }
${hasPreviousFlow ? 'let carried = samplePreviousFlow(pixel, displacement, lastCenter);' : ''}
let composed = ${hasPreviousFlow ? 'displacement + carried' : 'displacement'};
if (!isFiniteFlow(composed) || any(composed < firstEdge) || any(composed >= lastEdge)) { return; }
${
  hasPreviousFlow
    ? `if ((composed.x == firstEdge.x && belowIncludedEdge(displacement.x, carried.x, firstEdge.x)) ||
    (composed.y == firstEdge.y && belowIncludedEdge(displacement.y, carried.y, firstEdge.y))) {
  return;
}`
    : ''
}
nextHorizontal[horizontalAddress] = composed.x;
nextVertical[verticalAddress] = composed.y;
`
  };
}

export const INITIALIZE_MATCHES_WGSL = /* wgsl */ `
sourceIndices[sourceIndicesOffset + index] = index;
sourceMatched[sourceMatchedOffset + index] = 0u;
`;

export const VALIDATE_DICTIONARY_WGSL = {
  declarations: MISSING_WGSL,
  body: /* wgsl */ `
let objectId = objectIds[objectIdsOffset + index];
if (objectId == MISSING) { return; }
if (index > 0u && objectIds[objectIdsOffset + index - 1u] >= objectId) {
  atomicOr(&sourceCounts[sourceCountsOffset], 1u);
}
`
};

export function getClassifySourcePixelsWGSL(hasInputValidity: boolean) {
  return {
    declarations: /* wgsl */ `
${MISSING_WGSL}
${OBJECT_COUNT_WGSL}
${BOX_WGSL}
${getBinarySearchWGSL('objectIds')}
`,
    body: /* wgsl */ `
let groupAddress = sourceGroupsOffset + index;
sourceGroups[groupAddress] = MISSING;
let objectId = referenceLabels[referenceLabelsOffset + index];
if (objectId == MISSING ||
    atomicLoad(&sourceCounts[sourceCountsOffset]) != 0u) { return; }
${hasInputValidity ? 'if (sourceValidity[sourceValidityOffset + index] == 0u) { return; }' : ''}
let objectRow = lowerBoundObjectIds(0u, OBJECT_COUNT, objectId);
if (objectRow == OBJECT_COUNT || objectIds[objectIdsOffset + objectRow] != objectId) { return; }
let box = readReferenceBox(objectRow);
let pixelCenter = vec2f(f32(index % WIDTH), f32(index / WIDTH));
if (!isUsableBox(box) || any(pixelCenter < box.xy) || any(pixelCenter >= box.zw)) { return; }
sourceGroups[groupAddress] = objectRow;
atomicAdd(&sourceCounts[sourceCountsOffset + 1u + 2u * objectRow], 1u);
`
  };
}

export const CLASSIFY_DESTINATIONS_WGSL = {
  declarations: MISSING_WGSL,
  body: /* wgsl */ `
let groupAddress = sampleGroupsOffset + index;
sampleGroups[groupAddress] = MISSING;
let sourceIndex = warpedIndices[warpedIndicesOffset + index];
if (sourceIndex == MISSING) { return; }
let objectRow = sourceGroups[sourceGroupsOffset + sourceIndex];
if (objectRow == MISSING) { return; }
sampleGroups[groupAddress] = objectRow;
// All usable destinations vote in the grouped flow statistics. This separate source flag
// is only for counting distinct recovered reference pixels.
atomicOr(&sourceMatched[sourceMatchedOffset + sourceIndex], 1u);
`
};

export const COUNT_RECOVERED_SOURCES_WGSL = {
  declarations: MISSING_WGSL,
  body: /* wgsl */ `
let objectRow = sourceGroups[sourceGroupsOffset + index];
if (objectRow != MISSING && sourceMatched[sourceMatchedOffset + index] != 0u) {
  atomicAdd(&sourceCounts[sourceCountsOffset + 2u + 2u * objectRow], 1u);
}
`
};

export const NEGATE_FLOW_WGSL = /* wgsl */ `
forwardHorizontal[forwardHorizontalOffset + index] = -horizontal[horizontalOffset + index];
forwardVertical[forwardVerticalOffset + index] = -vertical[verticalOffset + index];
`;

export const SUMMARIZE_MOTION_WGSL = /* wgsl */ `
let word = motionOffset + 3u * index;
motion[word] = horizontalMedian[horizontalMedianOffset + index];
motion[word + 1u] = verticalMedian[verticalMedianOffset + index];
let horizontalSpread = horizontalMaximum[horizontalMaximumOffset + index] -
  horizontalMinimum[horizontalMinimumOffset + index];
let verticalSpread = verticalMaximum[verticalMaximumOffset + index] -
  verticalMinimum[verticalMinimumOffset + index];
motion[word + 2u] = max(horizontalSpread, verticalSpread);
`;

export const PROPAGATE_BOXES_WGSL = {
  declarations: /* wgsl */ `
${MISSING_WGSL}
${BOX_WGSL}
${THRESHOLD_WGSL}

fn writeBox(row: u32, box: vec4f) {
  let word = nextBoxesOffset + 4u * row;
  nextBoxes[word] = box.x;
  nextBoxes[word + 1u] = box.y;
  nextBoxes[word + 2u] = box.z;
  nextBoxes[word + 3u] = box.w;
}
`,
  body: /* wgsl */ `
let evidenceWord = boxEvidenceOffset + 2u * index;
boxEvidence[evidenceWord] = 0u;
boxEvidence[evidenceWord + 1u] = 0u;
let referenceBox = readReferenceBox(index);
if (objectIds[objectIdsOffset + index] == MISSING || !isUsableBox(referenceBox)) {
  writeBox(index, vec4f(0.0));
  return;
}
writeBox(index, referenceBox);
let threshold = parameters[parametersOffset];
if (destinationCounts[destinationCountsOffset + index] == 0u ||
    !isUsableDriftThreshold(threshold)) { return; }

let word = motionOffset + 3u * index;
boxEvidence[evidenceWord + 1u] = select(0u, 1u, motion[word + 2u] > threshold);
let translation = vec2f(motion[word], motion[word + 1u]);
let imageEnd = lastImageEdge();
let translated = clamp(
  referenceBox + vec4f(translation, translation), vec4f(FIRST_IMAGE_EDGE), vec4f(imageEnd, imageEnd));
if (any(translated.xy >= translated.zw)) { return; }
writeBox(index, translated);
boxEvidence[evidenceWord] = 1u;
`
};

export function getPublishObjectIdentitiesWGSL(hasFrameGap: boolean) {
  return {
    declarations: MISSING_WGSL,
    body: /* wgsl */ `
let objectId = objectIds[objectIdsOffset + index];
let previousAge = inputAge[inputAgeOffset + index];
let elapsedFrames = ${hasFrameGap ? 'frameGap[frameGapOffset]' : '1u'};
let age = previousAge + min(elapsedFrames, 0xffffffffu - previousAge);
nextObjectIds[nextObjectIdsOffset + index] = objectId;
nextAge[nextAgeOffset + index] = select(age, 0u, objectId == MISSING);
`
  };
}

export const PUBLISH_OBJECT_DIAGNOSTICS_WGSL = {
  declarations: /* wgsl */ `
${MISSING_WGSL}
${STATUS_WGSL}
`,
  body: /* wgsl */ `
let evidenceWord = boxEvidenceOffset + 2u * index;
let usable = boxEvidence[evidenceWord];
let drifted = boxEvidence[evidenceWord + 1u];
let sourceWord = sourceCountsOffset + 1u + 2u * index;
let sourceCount = sourceCounts[sourceWord];
let matchCount = sourceCounts[sourceWord + 1u];
propagatedFraction[propagatedFractionOffset + index] = f32(matchCount) / f32(max(1u, sourceCount));
validity[validityOffset + index] = usable;
drift[driftOffset + index] = drifted;
let liveRow = objectIds[objectIdsOffset + index] != MISSING;
let unresolved = liveRow && usable == 0u;
let incomplete = liveRow && (unresolved || drifted != 0u || matchCount != sourceCount);
rowStatus[rowStatusOffset + index] = select(0u, 1u, unresolved) + select(0u, INCOMPLETE_ROW, incomplete);
`
};

export function getPublishObjectPropagationStatusWGSL(
  certificates: readonly string[],
  hasFrameGap: boolean
) {
  const accepted = certificates.map(name => ` && ${name}[${name}Offset] == 1u`).join('');
  return {
    declarations: /* wgsl */ `
${STATUS_WGSL}
${IS_FINITE_VALUE_WGSL}
${THRESHOLD_WGSL}
`,
    body: /* wgsl */ `
let total = reducedStatus[reducedStatusOffset];
let acceptable = total == 0u && isUsableDriftThreshold(parameters[parametersOffset])${accepted}${hasFrameGap ? ' && frameGap[frameGapOffset] != 0u' : ''};
complete[completeOffset] = select(0u, 1u, acceptable);
unresolvedCount[unresolvedCountOffset] = total & UNRESOLVED_MASK;
`
  };
}
