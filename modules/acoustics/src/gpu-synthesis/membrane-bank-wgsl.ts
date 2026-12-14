// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getMembranePressureLaneCount,
  MEMBRANE_PARAMETER_FLOATS,
  MEMBRANE_PRESSURE_GROUPS,
  MEMBRANE_REDUCTION_LANES,
  type MembraneBankLayout
} from './membrane-bank-parameters';
import {getPrepareSynthesisEventsWGSL, getSynthesisPulseWGSL} from './string-bank-wgsl';

/** Builds a one-dispatch stencil and its deferred pressure reduction. @internal */
export function getMembraneBankWGSL(
  layout: MembraneBankLayout,
  excitationCapacity: number,
  local: boolean,
  workgroupSize = MEMBRANE_REDUCTION_LANES,
  scratchFrames = layout.blockFrames
) {
  const {elementCount, sampleRate, blockFrames, gridSize, hasFrequencyDependentLoss: loss} = layout;
  const pressureLanes = getMembranePressureLaneCount(gridSize);
  const wideReduction = pressureLanes > MEMBRANE_REDUCTION_LANES;
  const state = local ? 'localWave' : 'displacement';
  const storageLoss = !local && loss;
  const staged = scratchFrames < blockFrames;
  const declarations = /* wgsl */ `
const GRID_SIZE: u32 = ${gridSize}u;
const POINT_COUNT: u32 = GRID_SIZE * GRID_SIZE;
const INTERVALS: u32 = GRID_SIZE + 1u;
const FRAME_COUNT: u32 = ${blockFrames}u;
const SCRATCH_FRAMES: u32 = ${scratchFrames}u;
const PRESSURE_LANES: u32 = ${pressureLanes}u;
${local ? `var<workgroup> localWave: array<f32, ${loss ? 3 : 2}u * POINT_COUNT>;` : ''}
${
  wideReduction
    ? /* wgsl */ `
const PRESSURE_GROUPS: u32 = ${MEMBRANE_PRESSURE_GROUPS}u;
const REDUCTION_TILE_FRAMES: u32 = WORKGROUP_SIZE / PRESSURE_GROUPS;
var<workgroup> pressureGroups: array<f32, WORKGROUP_SIZE>;
`
    : ''
}
${storageLoss ? 'const LOSS_LEVEL: u32 = 0xffffffffu;' : ''}

fn isMembraneNodeActive(coordinates: vec2i, circular: bool) -> bool {
  if (!circular) { return true; }
  let offset = 2 * coordinates - vec2i(i32(INTERVALS));
  return offset.x * offset.x + offset.y * offset.y < i32(INTERVALS * INTERVALS);
}

${getSynthesisPulseWGSL(sampleRate, elementCount, excitationCapacity, workgroupSize, true)}

fn readLevel(level: u32, point: u32, lossBase: u32) -> f32 {
  ${storageLoss ? 'if (level == LOSS_LEVEL) { return lossScratch[lossBase + point]; }' : ''}
  return ${state}[level + point];
}
fn writeLevel(level: u32, point: u32, lossBase: u32, value: f32) {
  ${storageLoss ? 'if (level == LOSS_LEVEL) { lossScratch[lossBase + point] = value; return; }' : ''}
  ${state}[level + point] = value;
}
fn laplacian(level: u32, point: u32, coordinates: vec2i, lossBase: u32, center: f32) -> f32 {
  var left = 0.0;
  var right = 0.0;
  var above = 0.0;
  var below = 0.0;
  if (coordinates.x > 1) { left = readLevel(level, point - 1u, lossBase); }
  if (coordinates.x < i32(GRID_SIZE)) { right = readLevel(level, point + 1u, lossBase); }
  if (coordinates.y > 1) { above = readLevel(level, point - GRID_SIZE, lossBase); }
  if (coordinates.y < i32(GRID_SIZE)) { below = readLevel(level, point + GRID_SIZE, lossBase); }
  return secondDifference(left, center, right) + secondDifference(above, center, below);
}

fn countFixedFaces(coordinates: vec2i, circular: bool) -> f32 {
  if (!circular) {
    return f32(u32(coordinates.x == 1) + u32(coordinates.x == i32(GRID_SIZE)) +
      u32(coordinates.y == 1) + u32(coordinates.y == i32(GRID_SIZE)));
  }
  let offset = 2 * coordinates - vec2i(i32(INTERVALS));
  // A face adds or subtracts two from one doubled coordinate.
  let remaining = i32(INTERVALS * INTERVALS) - (offset.x * offset.x + offset.y * offset.y) - 4;
  return f32(u32(-4 * offset.x >= remaining) + u32(4 * offset.x >= remaining) +
    u32(-4 * offset.y >= remaining) + u32(4 * offset.y >= remaining));
}

fn nodeCoordinates(point: u32) -> vec2i {
  return vec2i(i32(point % GRID_SIZE) + 1, i32(point / GRID_SIZE) + 1);
}
`;
  const advanceLane = /* wgsl */ `
    var partial = 0.0;
    for (var point = pressureLane; point < POINT_COUNT; point += PRESSURE_LANES) {
      let coordinates = nodeCoordinates(point);
      var value = 0.0;
      if (isMembraneNodeActive(coordinates, circular)) {
        let center = readLevel(current, point, lossBase);
        let old = readLevel(previous, point, lossBase);
        let displacementStep = center - old;
        let currentLaplacian = laplacian(current, point, coordinates, lossBase, center);
        let force = forceAtPoint(head, coordinates, intervals, frameIndex, 0.0);
        let load = fma(forceScale, force, -damping * displacementStep);
        var drive = fma(wave, currentLaplacian, load);
        // Across each active-active face the two fluxes cancel in the pressure sum.
        let fixedFaces = countFixedFaces(coordinates, circular);
        var pressureDrive = fma(wave, -fixedFaces * center, load);
        ${
          loss
            ? /* wgsl */ `
        if (loss != 0.0) {
          let oldLaplacian = laplacian(previous, point, coordinates, lossBase, old);
          drive = fma(loss, currentLaplacian - oldLaplacian, drive);
          pressureDrive = fma(loss, -fixedFaces * displacementStep, pressureDrive);
        }
        `
            : ''
        }
        value = center + fma(inverseDenominator, drive, displacementStep);
        partial += pressureDrive;
      }
      writeLevel(next, point, lossBase, value);
    }
    pressureScratch[partialBase + pressureLane] = partial;
`;
  const reducePressure = wideReduction
    ? /* wgsl */ `
  // Adjacent lanes gather interleaved partials for the same frame with contiguous reads.
  // All devices use the same group size and addition order, independent of workgroup size.
  let pressureGroup = lane % PRESSURE_GROUPS;
  for (var tileStart = 0u; tileStart < stageFrames; tileStart += REDUCTION_TILE_FRAMES) {
    let stageFrame = tileStart + lane / PRESSURE_GROUPS;
    var subtotal = 0.0;
    if (stageFrame < stageFrames) {
      let partialBase = pressureBase + stageFrame * PRESSURE_LANES;
      for (var sourceLane = pressureGroup; sourceLane < PRESSURE_LANES; sourceLane += PRESSURE_GROUPS) {
        subtotal += pressureScratch[partialBase + sourceLane];
      }
    }
    pressureGroups[lane] = subtotal;
    workgroupBarrier();
    if (pressureGroup == 0u && stageFrame < stageFrames) {
      var total = 0.0;
      for (var group = 0u; group < PRESSURE_GROUPS; group++) {
        total += pressureGroups[lane + group];
      }
      output[sampleBase + stageStart + stageFrame] = total * pressureGain;
    }
    workgroupBarrier();
  }
`
    : /* wgsl */ `
  for (var stageFrame = lane; stageFrame < stageFrames; stageFrame += WORKGROUP_SIZE) {
    let partialBase = pressureBase + stageFrame * PRESSURE_LANES;
    var total = 0.0;
    var sourceLane = 0u;
    for (; sourceLane + 3u < PRESSURE_LANES; sourceLane += 4u) {
      let lower = pressureScratch[partialBase + sourceLane] + pressureScratch[partialBase + sourceLane + 1u];
      let upper = pressureScratch[partialBase + sourceLane + 2u] + pressureScratch[partialBase + sourceLane + 3u];
      total += lower + upper;
    }
    for (; sourceLane < PRESSURE_LANES; sourceLane++) {
      total += pressureScratch[partialBase + sourceLane];
    }
    output[sampleBase + stageStart + stageFrame] = total * pressureGain;
  }
`;
  const body = /* wgsl */ `
let element = workgroupIndex;
if (element >= ELEMENT_COUNT) { return; }
let lane = localInvocationIndex;
let parameter = settingsOffset + element * ${MEMBRANE_PARAMETER_FLOATS}u;
let wave = settings[parameter];
let loss = settings[parameter + 1u];
let damping = settings[parameter + 2u];
let inverseDenominator = settings[parameter + 3u];
let forceScale = settings[parameter + 4u];
let pressureGain = inverseDenominator * settings[parameter + 5u];
let circular = settings[parameter + 6u] != 0.0;
let intervals = INTERVALS;
let storageBase = displacementOffset + element * 2u * POINT_COUNT;
let stateBase = ${local ? '0u' : 'storageBase'};
let lossBase = ${storageLoss ? 'lossScratchOffset + element * POINT_COUNT' : '0u'};
let pressureBase = pressureScratchOffset + element * SCRATCH_FRAMES * PRESSURE_LANES;
let sampleBase = outputOffset + element * FRAME_COUNT;
${
  local
    ? /* wgsl */ `
for (var point = lane; point < POINT_COUNT; point += WORKGROUP_SIZE) {
  let valid = isMembraneNodeActive(nodeCoordinates(point), circular);
  localWave[point] = select(0.0, displacement[storageBase + point], valid);
  localWave[POINT_COUNT + point] = select(0.0, displacement[storageBase + POINT_COUNT + point], valid);
}
`
    : /* wgsl */ `
if (circular) {
  for (var point = lane; point < POINT_COUNT; point += WORKGROUP_SIZE) {
    if (!isMembraneNodeActive(nodeCoordinates(point), true)) {
      displacement[storageBase + point] = 0.0;
      displacement[storageBase + POINT_COUNT + point] = 0.0;
    }
  }
}
`
}
// The event prelude's storage barrier also publishes the cleared exterior in storage.
${getPrepareSynthesisEventsWGSL('circular')}
${local ? 'workgroupBarrier();' : ''}
var current = stateBase;
var previous = stateBase + POINT_COUNT;
${loss ? `var next = ${local ? '2u * POINT_COUNT' : 'LOSS_LEVEL'};` : ''}

${staged ? 'for (var stageStart = 0u; stageStart < FRAME_COUNT; stageStart += SCRATCH_FRAMES) {' : 'let stageStart = 0u;'}
  let stageFrames = min(SCRATCH_FRAMES, FRAME_COUNT - stageStart);
  for (var stageFrame = 0u; stageFrame < stageFrames; stageFrame++) {
    let frameIndex = stageStart + stageFrame;
    let partialBase = pressureBase + stageFrame * PRESSURE_LANES;
    ${loss ? '' : 'let next = previous;'}
    ${
      workgroupSize === pressureLanes
        ? `let pressureLane = lane; ${advanceLane}`
        : `for (var pressureLane = lane; pressureLane < PRESSURE_LANES; pressureLane += WORKGROUP_SIZE) { ${advanceLane} }`
    }
    // The previous plane is point-private without velocity loss. With loss, the third
    // plane is write-only until rotation. Only the new level needs to be published.
    ${local ? 'workgroupBarrier();' : 'storageBarrier();'}
    ${loss ? 'let recycled = previous;' : ''}
    previous = current;
    current = next;
    ${loss ? 'next = recycled;' : ''}
  }
  ${local ? 'storageBarrier();' : ''}

${reducePressure}
${staged ? '  storageBarrier(); // Finish reading the stage before reusing its storage.\n}' : ''}

${
  local || loss || blockFrames % 2 === 1
    ? /* wgsl */ `
for (var point = lane; point < POINT_COUNT; point += WORKGROUP_SIZE) {
  let currentValue = readLevel(current, point, lossBase);
  let previousValue = readLevel(previous, point, lossBase);
  displacement[storageBase + point] = currentValue;
  displacement[storageBase + POINT_COUNT + point] = previousValue;
}
`
    : ''
}
`;
  return {declarations, body};
}
