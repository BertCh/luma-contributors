// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RELEASED_PLUCK_DURATION} from './excitation-records';
import {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS
} from './gpu-synthesis-types';
import {
  STRING_HAMMER_STATE_FLOATS,
  STRING_PARAMETER_FLOATS,
  type StiffStringBankLayout
} from './string-bank-parameters';

/** Workgroup lanes used for each string, including one lane per enabled hammer slot. @internal */
export const STRING_WORKGROUP_SIZE = 128;

/** Shader helpers for packed pulse evaluation, normalized spatial weights and event links. @internal */
export function getSynthesisPulseWGSL(
  sampleRate: number,
  elementCount: number,
  capacity: number,
  workgroupSize: number,
  membrane: boolean
): string {
  return /* wgsl */ `
const TIME_STEP: f32 = ${Math.fround(1 / sampleRate)};
const ELEMENT_COUNT: u32 = ${elementCount}u;
const EVENT_CAPACITY: u32 = ${capacity}u;
const WORKGROUP_SIZE: u32 = ${workgroupSize}u;

fn recordWord(record: u32, field: u32) -> f32 {
  return excitations[excitationsOffset + (record - 1u) * ${EXCITATION_RECORD_FLOATS}u + field];
}
fn eventLink(record: u32) -> u32 {
  return u32(eventScratch[eventScratchOffset + ELEMENT_COUNT + record - 1u]);
}
fn gainIndex(record: u32) -> u32 {
  return eventScratchOffset + ELEMENT_COUNT + EVENT_CAPACITY + record - 1u;
}
fn sinHalfWave(fraction: f32) -> f32 {
  let angle = 3.141592653589793 * min(fraction, 1.0 - fraction);
  let squared = angle * angle;
  var polynomial = fma(-1.0 / 39916800.0, squared, 1.0 / 362880.0);
  polynomial = fma(polynomial, squared, -1.0 / 5040.0);
  polynomial = fma(polynomial, squared, 1.0 / 120.0);
  polynomial = fma(polynomial, squared, -1.0 / 6.0);
  return angle * fma(polynomial, squared, 1.0);
}
fn secondDifference(left: f32, center: f32, right: f32) -> f32 {
  return (right - center) - (center - left);
}
fn pulseForce(record: u32, frameIndex: u32) -> f32 {
  let elapsed = i32(frameIndex) - i32(recordWord(record, ${EXCITATION_RECORD.FRAME_OFFSET}u));
  let duration = recordWord(record, ${EXCITATION_RECORD.DURATION}u);
  if (elapsed < 0 || !(duration > 0.0)) { return 0.0; }
  let kind = recordWord(record, ${EXCITATION_RECORD.KIND}u);
  ${
    membrane
      ? ''
      : /* wgsl */ `
  if (kind == ${EXCITATION_KIND_CODE.pluck}.0) {
    let rampFrames = -recordWord(record, ${EXCITATION_RECORD.POSITION_Y}u);
    if (rampFrames > 0.0) {
      if (f32(elapsed) >= rampFrames) { return 0.0; }
      let amplitude = recordWord(record, ${EXCITATION_RECORD.AMPLITUDE}u);
      if (rampFrames == 1.0) { return amplitude; }
      return amplitude * (f32(elapsed) / (rampFrames - 1.0));
    }
  }
  `
  }
  let elapsedSeconds = f32(elapsed) * TIME_STEP;
  if (elapsedSeconds >= duration) { return 0.0; }
  let fraction = min(1.0, elapsedSeconds / duration);
  let amplitude = recordWord(record, ${EXCITATION_RECORD.AMPLITUDE}u);
  ${membrane ? '' : `if (kind == ${EXCITATION_KIND_CODE.pluck}.0) { return amplitude * fraction; }`}
  if (kind == ${EXCITATION_KIND_CODE.strike}.0 ${membrane ? '' : `|| kind == ${EXCITATION_KIND_CODE.hammer}.0`}) {
    return amplitude * sinHalfWave(fraction);
  }
  return 0.0;
}
fn pulsePosition(record: u32, intervals: u32) -> vec2f {
  let horizontal = clamp(recordWord(record, ${EXCITATION_RECORD.POSITION_X}u), 0.0, 1.0);
  let vertical = ${membrane ? `clamp(recordWord(record, ${EXCITATION_RECORD.POSITION_Y}u), 0.0, 1.0)` : '0.0'};
  return vec2f(horizontal, vertical) * f32(intervals);
}
fn pulseWidth(record: u32, intervals: u32) -> f32 {
  let width = recordWord(record, ${EXCITATION_RECORD.WIDTH}u);
  return select(2.0, width * f32(intervals), width > 0.0);
}
fn pulseWeight(delta: vec2f, width: f32) -> f32 {
  var distance = abs(delta.x);
  ${membrane ? 'if (delta.y != 0.0) { distance = sqrt(fma(delta.x, delta.x, delta.y * delta.y)); }' : ''}
  if (distance >= width) { return 0.0; }
  let cosine = sinHalfWave(0.5 * (1.0 - distance / width));
  return cosine * cosine;
}
fn nearestNode(position: vec2f, intervals: u32) -> vec2i {
  return clamp(vec2i(floor(position + vec2f(0.5))), vec2i(1), vec2i(i32(intervals) - 1));
}
fn pulseGain(record: u32, intervals: u32, circular: bool) -> f32 {
  let duration = recordWord(record, ${EXCITATION_RECORD.DURATION}u);
  if (!(duration > 0.0)) { return 0.0; }
  let position = pulsePosition(record, intervals);
  let width = pulseWidth(record, intervals);
  let minimum = vec2i(max(vec2f(1.0), ceil(position - vec2f(width))));
  let maximum = vec2i(min(vec2f(f32(intervals - 1u)), floor(position + vec2f(width))));
  var sum = 0.0;
  for (var row = ${membrane ? 'minimum.y' : '0'}; row <= ${membrane ? 'maximum.y' : '0'}; row++) {
    for (var column = minimum.x; column <= maximum.x; column++) {
      ${membrane ? 'if (!isMembraneNodeActive(vec2i(column, row), circular)) { continue; }' : ''}
      sum += pulseWeight(vec2f(f32(column), f32(row)) - position, width);
    }
  }
  if (sum != 0.0) { return 1.0 / sum; }
  return -1.0;
}
fn forceAtPoint(head: u32, coordinates: vec2i, intervals: u32, frameIndex: u32, contactForce: f32) -> f32 {
  var force = contactForce;
  for (var record = head; record != 0u; record = eventLink(record)) {
    let newtons = pulseForce(record, frameIndex);
    if (newtons == 0.0) { continue; }
    let position = pulsePosition(record, intervals);
    let gain = eventScratch[gainIndex(record)];
    if (gain < 0.0) {
      if (coordinates.x == nearestNode(position, intervals).x ${membrane ? '&& coordinates.y == nearestNode(position, intervals).y' : ''}) {
        force += newtons;
      }
    } else {
      let weight = pulseWeight(vec2f(coordinates) - position, pulseWidth(record, intervals));
      force = fma(newtons * gain, weight, force);
    }
  }
  return force;
}
`;
}

/** Builds per-element event lists and gains in a single workgroup prelude. @internal */
export function getPrepareSynthesisEventsWGSL(circular: string): string {
  return /* wgsl */ `
if (lane == 0u) {
  var tailIndex = eventScratchOffset + element;
  for (var record = 1u; record <= EVENT_CAPACITY; record++) {
    if (recordWord(record, ${EXCITATION_RECORD.ELEMENT}u) == f32(element)) {
      eventScratch[tailIndex] = f32(record);
      tailIndex = eventScratchOffset + ELEMENT_COUNT + record - 1u;
    }
  }
  eventScratch[tailIndex] = 0.0;
}
for (var record = lane + 1u; record <= EVENT_CAPACITY; record += WORKGROUP_SIZE) {
  if (recordWord(record, ${EXCITATION_RECORD.ELEMENT}u) == f32(element)) {
    eventScratch[gainIndex(record)] = pulseGain(record, intervals, ${circular});
  }
}
storageBarrier();
let head = u32(eventScratch[eventScratchOffset + element]);
`;
}

/** Builds the string-specific declarations and workgroup program. @internal */
export function getStiffStringBankWGSL(
  layout: StiffStringBankLayout,
  excitationCapacity: number,
  hasReleasedPluckShapes: boolean
) {
  const {blockFrames, sampleRate, elementCount, stateStride, hammerCapacityPerString} = layout;
  const contacts = hammerCapacityPerString > 0;
  const declarations = /* wgsl */ `
${getSynthesisPulseWGSL(sampleRate, elementCount, excitationCapacity, STRING_WORKGROUP_SIZE, false)}
const STATE_STRIDE: u32 = ${stateStride}u;
const CONTACT_COUNT: u32 = ${hammerCapacityPerString}u;
const ELEMENT_STRIDE: u32 = 2u * STATE_STRIDE + CONTACT_COUNT * ${STRING_HAMMER_STATE_FLOATS}u;
var<workgroup> levels: array<array<f32, STATE_STRIDE>, 3>;
${
  hasReleasedPluckShapes
    ? /* wgsl */ `
var<workgroup> nextReleaseFrame: u32;

fn isReleasedPluck(record: u32) -> bool {
  return recordWord(record, ${EXCITATION_RECORD.KIND}u) == ${EXCITATION_KIND_CODE.pluck}.0 &&
    recordWord(record, ${EXCITATION_RECORD.DURATION}u) == ${RELEASED_PLUCK_DURATION}.0;
}

fn findReleaseFrame(head: u32, firstFrame: u32) -> u32 {
  var releaseFrame = ${blockFrames}u;
  for (var record = head; record != 0u; record = eventLink(record)) {
    let frame = recordWord(record, ${EXCITATION_RECORD.FRAME_OFFSET}u);
    if (frame >= f32(firstFrame) && isReleasedPluck(record)) {
      releaseFrame = min(releaseFrame, u32(frame));
    }
  }
  return releaseFrame;
}
`
    : ''
}
${
  contacts
    ? /* wgsl */ `
var<workgroup> hammerState: array<vec4f, CONTACT_COUNT>;

fn interpolateContact(current: u32, position: f32) -> f32 {
  let left = u32(position);
  let rightWeight = position - f32(left);
  let leftValue = levels[current][left];
  return fma(rightWeight, levels[current][left + 1u] - leftValue, leftValue);
}

fn startContacts(head: u32, current: u32, frameIndex: u32, intervals: u32) {
  var slot = 0u;
  for (var record = head; record != 0u; record = eventLink(record)) {
    let velocity = recordWord(record, ${EXCITATION_RECORD.AMPLITUDE}u);
    if (recordWord(record, ${EXCITATION_RECORD.KIND}u) != ${EXCITATION_KIND_CODE.hammer}.0 ||
        recordWord(record, ${EXCITATION_RECORD.DURATION}u) != 0.0 ||
        i32(recordWord(record, ${EXCITATION_RECORD.FRAME_OFFSET}u)) != i32(frameIndex) ||
        velocity <= 0.0) { continue; }
    while (slot < CONTACT_COUNT && hammerState[slot].x != 0.0) { slot++; }
    if (slot == CONTACT_COUNT) { break; }
    let position = clamp(recordWord(record, ${EXCITATION_RECORD.POSITION_X}u) * f32(intervals), 1.0, f32(intervals - 1u));
    hammerState[slot] = vec4f(position, interpolateContact(current, position), velocity, 0.0);
  }
}

fn advanceContact(slot: u32, current: u32, stiffness: f32, exponent: f32, velocityScale: f32) {
  var contact = hammerState[slot];
  if (contact.x == 0.0) { return; }
  let compression = contact.y - interpolateContact(current, contact.x);
  if (compression <= 0.0 && (contact.w > 0.0 || contact.z <= 0.0)) {
    contact.x = 0.0;
    contact.w = 0.0;
  } else {
    contact.w = stiffness * pow(max(compression, 0.0), exponent);
    contact.z = fma(-velocityScale, contact.w, contact.z);
    contact.y = fma(TIME_STEP, contact.z, contact.y);
  }
  hammerState[slot] = contact;
}

fn forceFromContacts(point: u32, enabled: bool) -> f32 {
  if (!enabled) { return 0.0; }
  var force = 0.0;
  for (var slot = 0u; slot < CONTACT_COUNT; slot++) {
    let contact = hammerState[slot];
    let left = u32(contact.x);
    let rightWeight = contact.x - f32(left);
    if (point == left) { force = fma(contact.w, 1.0 - rightWeight, force); }
    if (point == left + 1u) { force = fma(contact.w, rightWeight, force); }
  }
  return force;
}
`
    : ''
}
`;
  const body = /* wgsl */ `
let element = workgroupIndex;
if (element >= ELEMENT_COUNT) { return; }
let lane = localInvocationIndex;
let parameter = settingsOffset + element * ${STRING_PARAMETER_FLOATS}u;
let intervals = u32(settings[parameter]);
let wave = settings[parameter + 1u];
let bend = settings[parameter + 2u];
let loss = settings[parameter + 3u];
let damping = settings[parameter + 4u];
let inverseDenominator = settings[parameter + 5u];
let forceScale = settings[parameter + 6u];
let tensionScale = settings[parameter + 7u];
let bendingScale = settings[parameter + 8u];
let stateBase = displacementOffset + element * ELEMENT_STRIDE;
${getPrepareSynthesisEventsWGSL('false')}
for (var point = lane; point <= intervals; point += WORKGROUP_SIZE) {
  if (point > 0u && point < intervals) {
    levels[0][point] = displacement[stateBase + point];
    levels[1][point] = displacement[stateBase + STATE_STRIDE + point];
  }
}
${
  contacts
    ? /* wgsl */ `
let contactBase = stateBase + 2u * STATE_STRIDE + lane * ${STRING_HAMMER_STATE_FLOATS}u;
let velocityScale = settings[parameter + 9u];
let hammerStiffness = settings[parameter + 10u];
let hammerExponent = settings[parameter + 11u];
if (lane < CONTACT_COUNT) {
  hammerState[lane] = vec4f(displacement[contactBase], displacement[contactBase + 1u],
    displacement[contactBase + 2u], displacement[contactBase + 3u]);
}
`
    : ''
}
workgroupBarrier();
${
  hasReleasedPluckShapes
    ? /* wgsl */ `
if (lane == 0u) { nextReleaseFrame = findReleaseFrame(head, 0u); }
var releaseFrame = workgroupUniformLoad(&nextReleaseFrame);
`
    : ''
}
var current = 0u;
var previous = 1u;
var next = 2u;
for (var frameIndex = 0u; frameIndex < ${blockFrames}u; frameIndex++) {
  ${
    hasReleasedPluckShapes
      ? /* wgsl */ `
  if (frameIndex == releaseFrame) {
    // Let lane zero finish sampling the previous frame before modifying its time levels.
    workgroupBarrier();
    for (var record = head; record != 0u; record = eventLink(record)) {
      if (recordWord(record, ${EXCITATION_RECORD.FRAME_OFFSET}u) != f32(frameIndex) ||
          !isReleasedPluck(record)) { continue; }
      let shapeBase = releasedPluckShapesOffset + (record - 1u) * STATE_STRIDE;
      for (var point = lane; point < intervals; point += WORKGROUP_SIZE) {
        if (point == 0u) { continue; }
        let shape = releasedPluckShapes[shapeBase + point];
        levels[current][point] += shape;
        levels[previous][point] += shape;
      }
    }
    if (lane == 0u) { nextReleaseFrame = findReleaseFrame(head, frameIndex + 1u); }
    releaseFrame = workgroupUniformLoad(&nextReleaseFrame);
  }
  `
      : ''
  }
  ${
    contacts
      ? /* wgsl */ `
  if (lane == 0u && hammerStiffness > 0.0) { startContacts(head, current, frameIndex, intervals); }
  workgroupBarrier();
  if (lane < CONTACT_COUNT && hammerStiffness > 0.0) {
    advanceContact(lane, current, hammerStiffness, hammerExponent, velocityScale);
  }
  workgroupBarrier();
  `
      : ''
  }
  for (var point = lane; point < intervals; point += WORKGROUP_SIZE) {
    if (point == 0u) { continue; }
    let center = levels[current][point];
    let old = levels[previous][point];
    let left = levels[current][point - 1u];
    let right = levels[current][point + 1u];
    let laplacian = secondDifference(left, center, right);
    // Zero support curvature gives the odd extension of the pinned string.
    var leftLaplacian = 0.0;
    var rightLaplacian = 0.0;
    if (point > 1u) { leftLaplacian = secondDifference(levels[current][point - 2u], left, center); }
    if (point + 1u < intervals) { rightLaplacian = secondDifference(center, right, levels[current][point + 2u]); }
    let bilaplacian = secondDifference(leftLaplacian, laplacian, rightLaplacian);
    let displacementStep = center - old;
    let velocityLaplacian = secondDifference(
      left - levels[previous][point - 1u], displacementStep, right - levels[previous][point + 1u]);
    let force = forceAtPoint(head, vec2i(i32(point), 0), intervals, frameIndex, ${contacts ? 'forceFromContacts(point, hammerStiffness > 0.0)' : '0.0'});
    // Update the step-sized increment before adding it to the absolute displacement.
    var drive = fma(-bend, bilaplacian, wave * laplacian);
    drive = fma(loss, velocityLaplacian, drive);
    drive = fma(-damping, displacementStep, drive);
    drive = fma(forceScale, force, drive);
    levels[next][point] = center + fma(inverseDenominator, drive, displacementStep);
  }
  workgroupBarrier();
  if (lane == 0u) {
    let bridgeCurvature = secondDifference(0.0, levels[next][1], levels[next][2]);
    output[outputOffset + element * ${blockFrames}u + frameIndex] =
      fma(-bendingScale, bridgeCurvature, tensionScale * levels[next][1]);
  }
  let recycled = previous;
  previous = current;
  current = next;
  next = recycled;
}
for (var point = lane; point <= intervals; point += WORKGROUP_SIZE) {
  displacement[stateBase + point] = levels[current][point];
  displacement[stateBase + STATE_STRIDE + point] = levels[previous][point];
}
${
  contacts
    ? /* wgsl */ `
if (lane < CONTACT_COUNT) {
  let contact = hammerState[lane];
  displacement[contactBase] = contact.x;
  displacement[contactBase + 1u] = contact.y;
  displacement[contactBase + 2u] = contact.z;
  displacement[contactBase + 3u] = contact.w;
}
`
    : ''
}
`;
  return {declarations, body};
}
