// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MODAL_SILENCE_FLOOR,
  MODAL_STATE_CHECK_FRAMES
} from '../physical-synthesis/modal-resonator-bank';
import {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS
} from './gpu-synthesis-types';
import {
  MODAL_CONTACT_SLOTS,
  MODAL_CONTACT_STATE,
  MODAL_COUPLED_TUBE_PARAMETER,
  MODAL_ELEMENT_PARAMETER,
  MODAL_MAXIMUM_SUBSTEPS,
  MODAL_MIDPOINT_PARAMETER,
  MODAL_MODE_PARAMETER,
  MODAL_TUBE_STATE,
  type ModalBankLayout
} from './modal-bank-parameters';

/** @internal Bytes for contact reduction lanes, slot state and the workgroup control words. */
export function getModalContactWorkgroupBytes(workgroupSize: number): number {
  return (
    8 * workgroupSize +
    4 * (MODAL_CONTACT_SLOTS * (MODAL_CONTACT_STATE.length + 3) + 2 * MODAL_CONTACT_SLOTS ** 2 + 16)
  );
}

function getConstants(prefix: string, fields: Readonly<Record<string, number>>): string {
  return Object.entries(fields)
    .map(([name, value]) => {
      const constant =
        name === name.toUpperCase()
          ? name
          : name.replace(/[A-Z]/g, character => `_${character}`).toUpperCase();
      return `const ${prefix}_${constant} = ${value}u;`;
    })
    .join('\n');
}

/** @internal Generates the single-dispatch modal update and tiled pressure reduction. */
export function getModalBankWGSL(layout: ModalBankLayout, tileFrames: number, hasDrive: boolean) {
  const modeTiles = Math.max(1, Math.ceil(layout.maximumModeCount / layout.workgroupSize));
  const declarations = /* wgsl */ `
${getConstants('ELEMENT', MODAL_ELEMENT_PARAMETER)}
${getConstants('MODE', MODAL_MODE_PARAMETER)}
${getConstants('CONTACT', MODAL_CONTACT_STATE)}
${getConstants('TUBE', MODAL_TUBE_STATE)}
${getConstants('COUPLED', MODAL_COUPLED_TUBE_PARAMETER)}
${getConstants('MIDPOINT', MODAL_MIDPOINT_PARAMETER)}
${getConstants('RECORD', {...EXCITATION_RECORD, LENGTH: EXCITATION_RECORD_FLOATS})}
const CONTACT_SLOTS = ${MODAL_CONTACT_SLOTS}u;
const MAXIMUM_SUBSTEPS = ${MODAL_MAXIMUM_SUBSTEPS}u;
const SILENCE_FLOOR: f32 = ${MODAL_SILENCE_FLOOR};
const STATE_CHECK_FRAMES = ${MODAL_STATE_CHECK_FRAMES}u;
const FRAME_COUNT = ${layout.blockFrames}u;
const LANE_COUNT = ${layout.workgroupSize}u;
const MODE_TILES = ${modeTiles}u;
const TILE_FRAMES = ${tileFrames}u;
const RECORD_COUNT = ${layout.excitationCapacity}u;
const SAMPLE_RATE: f32 = ${layout.sampleRate};
const SAMPLE_STEP: f32 = ${1 / layout.sampleRate};
const HAS_COUPLED_TUBE = ${layout.elements.some(element => element.coupledTube !== undefined)};
const PI: f32 = 3.141592653589793;
const PULSE_SCALE: f32 = ${Math.fround(2 / Math.fround(Math.PI))};
const MIDPOINT_TABLE = ${layout.midpointOffset}u;
const MIDPOINT_STRIDE = ${layout.spectrumCount * MODAL_MIDPOINT_PARAMETER.length}u;

struct ModeStep {
  diagonal: vec2f,
  cross: vec2f,
  forced: vec2f,
}
struct MalletState {
  enabled: u32,
  vertex: u32,
  penetration: f32,
  velocity: f32,
  substeps: u32,
  order: u32,
  peakForce: f32,
}
struct Element {
  modeCount: u32,
  vertexCount: u32,
  modeOffset: u32,
  shapeOffset: u32,
  stateOffset: u32,
  contactOffset: u32,
  driveVertex: u32,
  excitationVertex: u32,
  phaseOffset: u32,
  tubeOffset: u32,
  inverseMass: f32,
  stiffness: f32,
  durationFrames: f32,
  hysteresis: f32,
  gain: f32,
  tube: vec3f,
  accelerationRadiation: bool,
  tubeRadiation: vec2f,
  coupledOffset: u32,
}

var<workgroup> pressureTile: array<f32, LANE_COUNT * TILE_FRAMES>;
${layout.hasTube ? 'var<workgroup> tubeFrames: array<vec2f, TILE_FRAMES>;' : ''}
var<workgroup> contactLanes: array<vec2f, LANE_COUNT>;
var<workgroup> contacts: array<MalletState, CONTACT_SLOTS>;
var<workgroup> forces: array<f32, CONTACT_SLOTS>;
var<workgroup> freeCompression: array<f32, CONTACT_SLOTS>;
var<workgroup> freeVelocity: array<f32, CONTACT_SLOTS>;
var<workgroup> displacementResponse: array<f32, CONTACT_SLOTS * CONTACT_SLOTS>;
var<workgroup> velocityResponse: array<f32, CONTACT_SLOTS * CONTACT_SLOTS>;
var<workgroup> activeMask: u32;
var<workgroup> nextStrike: u32;
var<workgroup> hasPulses: u32;
var<workgroup> strikeRecord: u32;

fn readElement(elementIndex: u32) -> Element {
  let base = parametersOffset + elementIndex * ELEMENT_LENGTH;
  return Element(
    bitcast<u32>(parameters[base + ELEMENT_MODE_COUNT]),
    bitcast<u32>(parameters[base + ELEMENT_VERTEX_COUNT]),
    parametersOffset + bitcast<u32>(parameters[base + ELEMENT_MODE_OFFSET]),
    shapesOffset + bitcast<u32>(parameters[base + ELEMENT_SHAPE_OFFSET]),
    stateOffset + bitcast<u32>(parameters[base + ELEMENT_STATE_OFFSET]),
    stateOffset + bitcast<u32>(parameters[base + ELEMENT_CONTACT_OFFSET]),
    bitcast<u32>(parameters[base + ELEMENT_DRIVE_VERTEX]),
    bitcast<u32>(parameters[base + ELEMENT_EXCITATION_VERTEX]),
    stateOffset + bitcast<u32>(parameters[base + ELEMENT_PHASE_OFFSET]),
    bitcast<u32>(parameters[base + ELEMENT_TUBE_OFFSET]),
    parameters[base + ELEMENT_INVERSE_MASS], parameters[base + ELEMENT_STIFFNESS],
    parameters[base + ELEMENT_DURATION_FRAMES], parameters[base + ELEMENT_HYSTERESIS],
    parameters[base + ELEMENT_GAIN],
    vec3f(parameters[base + ELEMENT_TUBE_STIFFNESS], parameters[base + ELEMENT_TUBE_HISTORY],
      parameters[base + ELEMENT_TUBE_INPUT]),
    bitcast<u32>(parameters[base + ELEMENT_ACCELERATION_RADIATION]) != 0u,
    vec2f(parameters[base + ELEMENT_TUBE_RADIATION_DIFFERENCE],
      parameters[base + ELEMENT_TUBE_RADIATION_COORDINATE]),
    bitcast<u32>(parameters[base + ELEMENT_COUPLED_OFFSET])
  );
}

// The paired structural mode and tube live on lane zero. The rows store A − I
// and the force column, preserving small midpoint increments in float32.
fn advanceCoupledRow(offset: u32, value: f32, motion: vec4f, force: f32) -> f32 {
  return value + fma(parameters[offset], motion.x,
    fma(parameters[offset + 1u], motion.y,
      fma(parameters[offset + 2u], motion.z,
        fma(parameters[offset + 3u], motion.w, parameters[offset + 4u] * force))));
}

fn advanceCoupled(offset: u32, motion: vec4f, force: f32) -> vec4f {
  return vec4f(advanceCoupledRow(offset, motion.x, motion, force),
    advanceCoupledRow(offset + 5u, motion.y, motion, force),
    advanceCoupledRow(offset + 10u, motion.z, motion, force),
    advanceCoupledRow(offset + 15u, motion.w, motion, force));
}

fn flushCoupled(motion: vec2f, acoustic: vec2f) -> bool {
  return max(max(abs(motion.x), abs(motion.y)), max(abs(acoustic.x), abs(acoustic.y))) < SILENCE_FLOOR;
}

fn isAddressed(offset: u32, elementIndex: u32, vertexCount: u32) -> bool {
  let kind = excitations[offset + RECORD_KIND];
  let vertex = excitations[offset + RECORD_POSITION_X];
  return excitations[offset + RECORD_ELEMENT] == f32(elementIndex) &&
    (kind == ${EXCITATION_KIND_CODE.strike}.0 || kind == ${EXCITATION_KIND_CODE.hammer}.0) &&
    (vertex == -1.0 || (vertex >= 0.0 && vertex < f32(vertexCount) && floor(vertex) == vertex)) &&
    excitations[offset + RECORD_AMPLITUDE] > 0.0 &&
    excitations[offset + RECORD_AMPLITUDE] <= 3.4028234663852886e38;
}

fn readExcitationVertex(offset: u32, element: Element) -> u32 {
  let position = excitations[offset + RECORD_POSITION_X];
  return select(u32(position), element.excitationVertex, position == -1.0);
}

fn writePressure(index: u32, sample: f32) {
  output[index] = select(0.0, sample, abs(sample) >= 1e-30);
}

fn flushMotion(motion: vec2f) -> vec2f {
  return select(motion, vec2f(0.0), max(abs(motion.x), abs(motion.y)) < SILENCE_FLOOR);
}

${
  layout.hasTube
    ? /* wgsl */ `
fn flushTube(history: vec3f) -> vec3f {
  let peak = max(max(abs(history.x), abs(history.x - history.y)), abs(history.z));
  return select(history, vec3f(0.0), peak < SILENCE_FLOOR);
}
`
    : ''
}


fn readContact(offset: u32) -> MalletState {
  return MalletState(
    u32(state[offset + CONTACT_ACTIVE]), u32(state[offset + CONTACT_VERTEX]),
    state[offset + CONTACT_PENETRATION], state[offset + CONTACT_VELOCITY],
    u32(state[offset + CONTACT_SUBSTEPS]), u32(state[offset + CONTACT_ORDER]),
    state[offset + CONTACT_PEAK_FORCE]
  );
}

fn writeContact(offset: u32, contact: MalletState) {
  state[offset + CONTACT_ACTIVE] = f32(contact.enabled);
  state[offset + CONTACT_VERTEX] = f32(contact.vertex);
  state[offset + CONTACT_PENETRATION] = contact.penetration;
  state[offset + CONTACT_VELOCITY] = contact.velocity;
  state[offset + CONTACT_SUBSTEPS] = f32(contact.substeps);
  state[offset + CONTACT_ORDER] = f32(contact.order);
  state[offset + CONTACT_PEAK_FORCE] = contact.peakForce;
}

fn findActiveMask() -> u32 {
  var mask = 0u;
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    mask |= contacts[slot].enabled << slot;
  }
  return mask;
}

fn isActive(mask: u32, slot: u32) -> bool {
  return (mask & (1u << slot)) != 0u;
}

fn startContact(element: Element, vertex: u32, position: f32, velocity: f32) {
  var selected = 0u;
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    if (contacts[slot].enabled == 0u) {
      selected = slot;
      break;
    }
    if (contacts[slot].order < contacts[selected].order) { selected = slot; }
  }
  let oldOrder = select(0u, contacts[selected].order, contacts[selected].enabled != 0u);
  var newestOrder = 0u;
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    if (slot != selected && contacts[slot].enabled != 0u) {
      if (oldOrder > 0u && contacts[slot].order > oldOrder) { contacts[slot].order--; }
      newestOrder = max(newestOrder, contacts[slot].order);
    }
  }
  let velocityFactor = pow(velocity, 0.2);
  let substeps = u32(clamp(ceil((32.0 * velocityFactor) / element.durationFrames), 1.0, f32(MAXIMUM_SUBSTEPS)));
  contacts[selected] = MalletState(1u, vertex, position, velocity, substeps, newestOrder + 1u, 0.0);
}

fn readSampleStep(base: u32) -> ModeStep {
  return ModeStep(
    vec2f(parameters[base + MODE_DISPLACEMENT], parameters[base + MODE_VELOCITY]),
    vec2f(parameters[base + MODE_DISPLACEMENT_FROM_VELOCITY], parameters[base + MODE_VELOCITY_FROM_DISPLACEMENT]),
    vec2f(parameters[base + MODE_DISPLACEMENT_FROM_FORCE], parameters[base + MODE_VELOCITY_FROM_FORCE])
  );
}

fn readMidpointStep(mode: u32, base: u32) -> ModeStep {
  let offset = base + bitcast<u32>(parameters[mode + MODE_SPECTRUM_INDEX]) * MIDPOINT_LENGTH;
  let angularSquared = parameters[mode + MODE_ANGULAR_SQUARED];
  let inverseMass = parameters[mode + MODE_INVERSE_MASS];
  let sine = parameters[offset + MIDPOINT_DISPLACEMENT_FROM_VELOCITY];
  let integral = parameters[offset + MIDPOINT_DISPLACEMENT_PER_ACCELERATION];
  return ModeStep(
    vec2f(-angularSquared * integral, parameters[offset + MIDPOINT_VELOCITY]),
    vec2f(sine, -angularSquared * sine), vec2f(integral, sine) * inverseMass
  );
}

fn advanceMode(step: ModeStep, motion: vec2f, force: f32) -> vec2f {
  var change = fma(step.diagonal, motion, step.cross * motion.yx);
  if (force != 0.0) { change = fma(step.forced, vec2f(force), change); }
  return motion + change;
}

fn reduceContact(lane: u32, value: vec2f) -> vec2f {
  contactLanes[lane] = value;
  workgroupBarrier();
  for (var stride = LANE_COUNT / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) { contactLanes[lane] += contactLanes[lane + stride]; }
    workgroupBarrier();
  }
  return workgroupUniformLoad(&contactLanes[0]);
}

fn projectSurface(lane: u32, element: Element, vertex: u32, motion: ptr<function, array<vec2f, MODE_TILES>>) -> vec2f {
  let shapeBase = element.shapeOffset + vertex * element.modeCount;
  var surface = vec2f(0.0);
  for (var tile = 0u; tile < MODE_TILES; tile++) {
    let modeIndex = tile * LANE_COUNT + lane;
    if (modeIndex < element.modeCount) {
      surface = fma(vec2f(shapes[shapeBase + modeIndex]), (*motion)[tile], surface);
    }
  }
  return reduceContact(lane, surface);
}

fn getPulseForce(peak: f32, duration: f32, elapsed: f32) -> f32 {
  if (!(elapsed >= 0.0 && elapsed < duration)) { return 0.0; }
  let next = min(elapsed + 1.0, duration);
  let meanPhase = (PI * ((next + elapsed) / duration)) * 0.5;
  let phaseWidth = (PI * ((next - elapsed) / duration)) * 0.5;
  return ((PULSE_SCALE * duration) * sin(meanPhase)) * (peak * sin(phaseWidth));
}

fn solveHertzForce(stiffness: f32, compression: f32, damping: f32, compliance: f32, dampingResponse: f32) -> f32 {
  if (!(compression > 0.0 && damping > 0.0)) { return 0.0; }
  var lower = 0.0;
  var upper = min(((stiffness * compression) * sqrt(compression)) * damping, compression / compliance);
  if (dampingResponse > 0.0) { upper = min(upper, damping / dampingResponse); }
  var force = upper;
  for (var iteration = 0u; iteration < 32u; iteration++) {
    let gap = max(0.0, fma(-compliance, force, compression));
    let factor = max(0.0, fma(-dampingResponse, force, damping));
    let hertzSlope = stiffness * sqrt(gap);
    let residual = fma(-(hertzSlope * gap), factor, force);
    if (abs(residual) <= 1e-7 * force) { break; }
    if (residual > 0.0) { upper = force; } else { lower = force; }
    let response = fma(1.5 * compliance, factor, gap * dampingResponse);
    let slope = fma(hertzSlope, response, 1.0);
    let candidate = force - residual / slope;
    let next = select((lower + upper) * 0.5, candidate, candidate > lower && candidate < upper);
    if (next == force) { break; }
    force = next;
  }
  return force;
}

fn solveContacts(element: Element, mask: u32) {
  let activeCount = countOneBits(mask);
  for (var iteration = 0u; iteration < 24u && activeCount > 0u; iteration++) {
    var largestForce = 0.0;
    var largestChange = 0.0;
    for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
      if (!isActive(mask, slot)) { continue; }
      let responseOffset = slot * CONTACT_SLOTS;
      var compression = freeCompression[slot];
      var relativeVelocity = freeVelocity[slot];
      for (var source = 0u; source < CONTACT_SLOTS; source++) {
        if (source != slot && forces[source] != 0.0) {
          compression = fma(-displacementResponse[responseOffset + source], forces[source], compression);
          relativeVelocity = fma(-velocityResponse[responseOffset + source], forces[source], relativeVelocity);
        }
      }
      let force = solveHertzForce(element.stiffness, compression, fma(element.hysteresis, relativeVelocity, 1.0),
        displacementResponse[responseOffset + slot], element.hysteresis * velocityResponse[responseOffset + slot]);
      largestForce = max(largestForce, force);
      largestChange = max(largestChange, abs(force - forces[slot]));
      forces[slot] = force;
    }
    if (activeCount == 1u || largestChange <= 1e-10 * largestForce) { break; }
  }
}

fn maximumSubsteps(mask: u32) -> u32 {
  var substeps = 0u;
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    if (isActive(mask, slot)) { substeps = max(substeps, contacts[slot].substeps); }
  }
  return substeps;
}
`;
  const body = /* wgsl */ `
let lane = localInvocationIndex;
let elementIndex = workgroupIndex;
if (elementIndex >= ${layout.elementCount}u) { return; }
let element = readElement(elementIndex);
let outputBase = outputOffset + elementIndex * FRAME_COUNT;
let phase = u32(state[element.phaseOffset]);
let coupled = HAS_COUPLED_TUBE && element.coupledOffset != 0u;
let coupledBase = parametersOffset + element.coupledOffset;
let coupledLane = coupled && lane == 0u;
let coupledState = stateOffset + element.tubeOffset;
var acoustic = vec2f(0.0);
if (coupledLane) {
  acoustic = vec2f(state[coupledState + TUBE_COUPLED_PRESSURE], state[coupledState + TUBE_COUPLED_FLOW]);
}
${
  layout.hasTube
    ? /* wgsl */ `
let tubeStateBase = stateOffset + element.tubeOffset;
var tubeHistory = vec3f(0.0);
if (lane == 0u && element.tube.z != 0.0) {
  tubeHistory = vec3f(state[tubeStateBase + TUBE_PRESSURE], state[tubeStateBase + TUBE_DIFFERENCE],
    state[tubeStateBase + TUBE_DRIVE]);
}
`
    : ''
}


var motion: array<vec2f, MODE_TILES>;
var radiation: array<f32, MODE_TILES>;
var accelerationGains: array<vec3f, MODE_TILES>;
var sampleSteps: array<ModeStep, MODE_TILES>;
for (var tile = 0u; tile < MODE_TILES; tile++) {
  let modeIndex = tile * LANE_COUNT + lane;
  if (modeIndex < element.modeCount) {
    let stateBase = element.stateOffset + 2u * modeIndex;
    let modeBase = element.modeOffset + MODE_LENGTH * modeIndex;
    motion[tile] = vec2f(state[stateBase], state[stateBase + 1u]);
    radiation[tile] = parameters[modeBase + MODE_RADIATION];
    if (element.accelerationRadiation) {
      accelerationGains[tile] = vec3f(parameters[modeBase + MODE_ANGULAR_FREQUENCY],
        parameters[modeBase + MODE_ACCELERATION_DAMPING],
        parameters[modeBase + MODE_ACCELERATION_INVERSE_MASS]);
    }
    sampleSteps[tile] = readSampleStep(modeBase);
  }
}

if (lane == 0u) {
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    contacts[slot] = readContact(element.contactOffset + slot * CONTACT_LENGTH);
  }
  activeMask = findActiveMask();
  nextStrike = FRAME_COUNT;
  hasPulses = 0u;
  for (var record = 0u; record < RECORD_COUNT; record++) {
    let offset = excitationsOffset + record * RECORD_LENGTH;
    if (!isAddressed(offset, elementIndex, element.vertexCount)) { continue; }
    let onset = excitations[offset + RECORD_FRAME_OFFSET];
    let duration = excitations[offset + RECORD_DURATION];
    if (duration == 0.0 && onset >= 0.0 && onset < f32(FRAME_COUNT)) {
      nextStrike = min(nextStrike, u32(onset));
    } else if (duration > 0.0 && onset < f32(FRAME_COUNT) && onset + duration * SAMPLE_RATE > 0.0) {
      hasPulses = 1u;
    }
  }
}

let prescribed = workgroupUniformLoad(&hasPulses) != 0u;
var strikeFrame = workgroupUniformLoad(&nextStrike);
var mask = workgroupUniformLoad(&activeMask);

for (var tileStart = 0u; tileStart < FRAME_COUNT; tileStart += TILE_FRAMES) {
  let tileLength = min(TILE_FRAMES, FRAME_COUNT - tileStart);
  for (var tileFrame = 0u; tileFrame < tileLength; tileFrame++) {
    let frameIndex = tileStart + tileFrame;
    let startsStrike = frameIndex == strikeFrame;
    if (startsStrike) {
      // The offline renderer ends its current render span before applying a new strike.
      for (var tile = 0u; tile < MODE_TILES; tile++) {
        if (coupledLane && tile == 0u) {
          if (flushCoupled(motion[0], acoustic)) {
            motion[0] = vec2f(0.0);
            acoustic = vec2f(0.0);
          }
        } else {
          motion[tile] = flushMotion(motion[tile]);
        }
      }
      var firstRecord = 0u;
      loop {
        if (lane == 0u) {
          strikeRecord = RECORD_COUNT;
          nextStrike = FRAME_COUNT;
          for (var record = firstRecord; record < RECORD_COUNT; record++) {
            let offset = excitationsOffset + record * RECORD_LENGTH;
            if (!isAddressed(offset, elementIndex, element.vertexCount) || excitations[offset + RECORD_DURATION] != 0.0) { continue; }
            let onset = excitations[offset + RECORD_FRAME_OFFSET];
            if (onset == f32(frameIndex)) {
              strikeRecord = record;
              break;
            }
          }
        }
        let record = workgroupUniformLoad(&strikeRecord);
        if (record == RECORD_COUNT) { break; }
        let offset = excitationsOffset + record * RECORD_LENGTH;
        let vertex = readExcitationVertex(offset, element);
        let surface = projectSurface(lane, element, vertex, &motion).x;
        if (lane == 0u) {
          startContact(element, vertex, surface, excitations[offset + RECORD_AMPLITUDE]);
        }
        firstRecord = record + 1u;
      }
      if (lane == 0u) {
        activeMask = findActiveMask();
        for (var record = 0u; record < RECORD_COUNT; record++) {
          let offset = excitationsOffset + record * RECORD_LENGTH;
          if (!isAddressed(offset, elementIndex, element.vertexCount) || excitations[offset + RECORD_DURATION] != 0.0) { continue; }
          let onset = excitations[offset + RECORD_FRAME_OFFSET];
          if (onset > f32(frameIndex) && onset < f32(FRAME_COUNT)) { nextStrike = min(nextStrike, u32(onset)); }
        }
      }
      strikeFrame = workgroupUniformLoad(&nextStrike);
      mask = workgroupUniformLoad(&activeMask);
    }

    var baseForces: array<f32, MODE_TILES>;
    ${
      hasDrive
        ? /* wgsl */ `
    if (element.driveVertex < element.vertexCount) {
      let drive = drivingForces[drivingForcesOffset + elementIndex * FRAME_COUNT + frameIndex];
      let shapeBase = element.shapeOffset + element.driveVertex * element.modeCount;
      for (var tile = 0u; tile < MODE_TILES; tile++) {
        let modeIndex = tile * LANE_COUNT + lane;
        if (modeIndex < element.modeCount) { baseForces[tile] = shapes[shapeBase + modeIndex] * drive; }
      }
    }
    `
        : ''
    }
    if (prescribed) {
      for (var record = 0u; record < RECORD_COUNT; record++) {
        let offset = excitationsOffset + record * RECORD_LENGTH;
        if (!isAddressed(offset, elementIndex, element.vertexCount)) { continue; }
        let amplitude = excitations[offset + RECORD_AMPLITUDE];
        let duration = excitations[offset + RECORD_DURATION] * SAMPLE_RATE;
        let pulse = getPulseForce(amplitude, duration, f32(frameIndex) - excitations[offset + RECORD_FRAME_OFFSET]);
        if (pulse == 0.0) { continue; }
        let shapeBase = element.shapeOffset + readExcitationVertex(offset, element) * element.modeCount;
        for (var tile = 0u; tile < MODE_TILES; tile++) {
          let modeIndex = tile * LANE_COUNT + lane;
          if (modeIndex < element.modeCount) { baseForces[tile] = fma(shapes[shapeBase + modeIndex], pulse, baseForces[tile]); }
        }
      }
    }

    if (mask == 0u) {
      for (var tile = 0u; tile < MODE_TILES; tile++) {
        if (coupledLane && tile == 0u) {
          let advanced = advanceCoupled(coupledBase + COUPLED_SAMPLE, vec4f(motion[0], acoustic), baseForces[0]);
          motion[0] = advanced.xy;
          acoustic = advanced.zw;
        } else {
          motion[tile] = advanceMode(sampleSteps[tile], motion[tile], baseForces[tile]);
        }
      }
    } else {
      // Publish the selected subdivision through a uniform load before using it as a
      // loop bound for workgroup barriers. The finest active mallet grid drives all slots.
      if (lane == 0u) { strikeRecord = maximumSubsteps(mask); }
      let substeps = workgroupUniformLoad(&strikeRecord);
      let step = SAMPLE_STEP / f32(substeps);
      let halfStep = step * 0.5;
      let midpointBase = parametersOffset + MIDPOINT_TABLE + (substeps - 1u) * MIDPOINT_STRIDE;
      let coupledStep = coupledBase + COUPLED_MIDPOINT + (substeps - 1u) * COUPLED_STEP_LENGTH;
      var midpointSteps: array<ModeStep, MODE_TILES>;
      for (var tile = 0u; tile < MODE_TILES; tile++) {
        let modeIndex = tile * LANE_COUNT + lane;
        if (modeIndex < element.modeCount) {
          if (coupledLane && tile == 0u) {
            midpointSteps[0].forced = vec2f(parameters[coupledStep + 4u], parameters[coupledStep + 9u]);
          } else {
            midpointSteps[tile] = readMidpointStep(element.modeOffset + MODE_LENGTH * modeIndex, midpointBase);
          }
        }
      }
      for (var receiver = 0u; receiver < CONTACT_SLOTS; receiver++) {
        if (!isActive(mask, receiver)) { continue; }
        let receiverShape = element.shapeOffset + contacts[receiver].vertex * element.modeCount;
        for (var source = 0u; source <= receiver; source++) {
          if (!isActive(mask, source)) { continue; }
          let sourceShape = element.shapeOffset + contacts[source].vertex * element.modeCount;
          var response = vec2f(0.0);
          for (var tile = 0u; tile < MODE_TILES; tile++) {
            let modeIndex = tile * LANE_COUNT + lane;
            if (modeIndex < element.modeCount) {
              let product = shapes[receiverShape + modeIndex] * shapes[sourceShape + modeIndex];
              response = fma(vec2f(product), midpointSteps[tile].forced, response);
            }
          }
          let surface = reduceContact(lane, response);
          if (lane == 0u) {
            let malletResponse = select(0.0, halfStep * element.inverseMass, receiver == source);
            let malletDisplacement = (halfStep * 0.5) * malletResponse;
            let displacement = surface.x + malletDisplacement;
            let velocity = surface.y + malletResponse;
            displacementResponse[receiver * CONTACT_SLOTS + source] = displacement;
            displacementResponse[source * CONTACT_SLOTS + receiver] = displacement;
            velocityResponse[receiver * CONTACT_SLOTS + source] = velocity;
            velocityResponse[source * CONTACT_SLOTS + receiver] = velocity;
          }
        }
      }
      for (var substep = 0u; substep < substeps; substep++) {
        var freeMidpoint: array<vec2f, MODE_TILES>;
        for (var tile = 0u; tile < MODE_TILES; tile++) {
          if (coupledLane && tile == 0u) {
            let current = vec4f(motion[0], acoustic);
            freeMidpoint[0] = vec2f(advanceCoupledRow(coupledStep, current.x, current, baseForces[0]),
              advanceCoupledRow(coupledStep + 5u, current.y, current, baseForces[0]));
          } else {
            freeMidpoint[tile] = advanceMode(midpointSteps[tile], motion[tile], baseForces[tile]);
          }
        }
        for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
          if (lane == 0u) { forces[slot] = 0.0; }
          if (!isActive(mask, slot)) { continue; }
          let surface = projectSurface(lane, element, contacts[slot].vertex, &freeMidpoint);
          if (lane == 0u) {
            let contact = contacts[slot];
            freeCompression[slot] = fma(halfStep, contact.velocity, contact.penetration) - surface.x;
            freeVelocity[slot] = contact.velocity - surface.y;
          }
        }
        if (lane == 0u) { solveContacts(element, mask); }
        workgroupBarrier();
        for (var tile = 0u; tile < MODE_TILES; tile++) {
          let modeIndex = tile * LANE_COUNT + lane;
          var force = baseForces[tile];
          if (modeIndex < element.modeCount) {
            for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
              if (forces[slot] != 0.0) {
                let shapeBase = element.shapeOffset + contacts[slot].vertex * element.modeCount;
                force = fma(shapes[shapeBase + modeIndex], forces[slot], force);
              }
            }
          }
          // Two exact half steps compose the full held-force step on the same interval.
          if (coupledLane && tile == 0u) {
            let midpoint = advanceCoupled(coupledStep, vec4f(motion[0], acoustic), force);
            let advanced = advanceCoupled(coupledStep, midpoint, force);
            motion[0] = advanced.xy;
            acoustic = advanced.zw;
          } else {
            motion[tile] = advanceMode(midpointSteps[tile], motion[tile], force);
            motion[tile] = advanceMode(midpointSteps[tile], motion[tile], force);
          }
          if (element.accelerationRadiation && substep == substeps - 1u) {
            baseForces[tile] = force;
          }
        }
        workgroupBarrier();
        for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
          if (!isActive(mask, slot)) { continue; }
          let surface = projectSurface(lane, element, contacts[slot].vertex, &motion).x;
          if (lane == 0u) {
            var contact = contacts[slot];
            let force = forces[slot];
            let velocity = fma(-(force * element.inverseMass), step, contact.velocity);
            contact.penetration = fma((contact.velocity + velocity) * 0.5, step, contact.penetration);
            contact.velocity = velocity;
            contact.peakForce = max(contact.peakForce, force);
            if (contact.penetration <= surface) {
              contact.enabled = 0u;
              contact.penetration = fma(velocity, step * f32(substeps - substep - 1u), contact.penetration);
            }
            contacts[slot] = contact;
          }
        }
        if (lane == 0u) { activeMask = findActiveMask(); }
        mask = workgroupUniformLoad(&activeMask);
      }
    }

    var pressure = 0.0;
    for (var tile = 0u; tile < MODE_TILES; tile++) {
      var radiationSpeed = motion[tile].y;
      if (element.accelerationRadiation) {
        // End-of-step q̈/ω under the force held over the final substep.
        let gains = accelerationGains[tile];
        radiationSpeed = fma(-gains.x, motion[tile].x,
          fma(-gains.y, motion[tile].y, baseForces[tile] * gains.z));
        if (coupledLane && tile == 0u) {
          radiationSpeed = fma(-parameters[coupledBase + COUPLED_BAR_PRESSURE], acoustic.x, radiationSpeed);
        }
      }
      pressure = fma(radiation[tile], radiationSpeed, pressure);
    }
    pressureTile[tileFrame * LANE_COUNT + lane] = pressure;
    ${
      layout.hasTube
        ? /* wgsl */ `
    if (coupledLane) {
      var tubePressure = parameters[coupledBase + COUPLED_VELOCITY_RADIATION] * acoustic.y;
      if (element.accelerationRadiation) {
        tubePressure = fma(parameters[coupledBase + COUPLED_ACCELERATION_PRESSURE], acoustic.x,
          parameters[coupledBase + COUPLED_ACCELERATION_FLOW] * acoustic.y);
      }
      tubeFrames[tileFrame] = vec2f(tubePressure, 0.0);
    } else if (lane == 0u && element.tube.z != 0.0) {
      tubeFrames[tileFrame] = vec2f(radiation[0] * motion[0].y, select(0.0, 1.0, startsStrike));
    }
    `
        : ''
    }
    if ((phase + frameIndex + 1u) % STATE_CHECK_FRAMES == 0u) {
      for (var tile = 0u; tile < MODE_TILES; tile++) {
        if (coupledLane && tile == 0u) {
          if (flushCoupled(motion[0], acoustic)) {
            motion[0] = vec2f(0.0);
            acoustic = vec2f(0.0);
          }
        } else {
          motion[tile] = flushMotion(motion[tile]);
        }
      }
    }
  }

  workgroupBarrier();
  for (var stride = LANE_COUNT / 2u; stride > 0u; stride /= 2u) {
    for (var item = lane; item < tileLength * stride; item += LANE_COUNT) {
      let offset = (item / stride) * LANE_COUNT + item % stride;
      pressureTile[offset] += pressureTile[offset + stride];
    }
    workgroupBarrier();
  }
  ${
    layout.hasTube
      ? /* wgsl */ `
  if (coupled) {
    for (var frame = lane; frame < tileLength; frame += LANE_COUNT) {
      let pressure = pressureTile[frame * LANE_COUNT] + tubeFrames[frame].x;
      writePressure(outputBase + tileStart + frame, element.gain * pressure);
    }
  } else if (element.tube.z != 0.0) {
    if (lane == 0u) {
      for (var frame = 0u; frame < tileLength; frame++) {
        let input = tubeFrames[frame];
        if (input.y != 0.0) { tubeHistory = flushTube(tubeHistory); }
        // Equivalent to the two-pressure recurrence, with the small pole stiffness
        // precomputed in float64. The drive is from the preceding audio sample.
        let difference = fma(element.tube.z, tubeHistory.z,
          fma(element.tube.x, tubeHistory.x, element.tube.y * tubeHistory.y));
        tubeHistory = vec3f(tubeHistory.x + difference, difference, input.x);
        var tubePressure = tubeHistory.x;
        if (element.accelerationRadiation) {
          tubePressure = fma(element.tubeRadiation.x, difference, element.tubeRadiation.y * tubeHistory.x);
        }
        let pressure = pressureTile[frame * LANE_COUNT] + tubePressure;
        writePressure(outputBase + tileStart + frame, element.gain * pressure);
        if ((phase + tileStart + frame + 1u) % STATE_CHECK_FRAMES == 0u) {
          tubeHistory = flushTube(tubeHistory);
        }
      }
    }
  } else
  `
      : ''
  }
  {
    for (var frame = lane; frame < tileLength; frame += LANE_COUNT) {
      writePressure(outputBase + tileStart + frame, element.gain * pressureTile[frame * LANE_COUNT]);
    }
  }
  workgroupBarrier();
}

for (var tile = 0u; tile < MODE_TILES; tile++) {
  let modeIndex = tile * LANE_COUNT + lane;
  if (modeIndex < element.modeCount) {
    let offset = element.stateOffset + 2u * modeIndex;
    state[offset] = motion[tile].x;
    state[offset + 1u] = motion[tile].y;
  }
}
if (lane == 0u) {
  state[element.phaseOffset] = f32((phase + FRAME_COUNT) % STATE_CHECK_FRAMES);
  if (coupled) {
    state[coupledState + TUBE_COUPLED_PRESSURE] = acoustic.x;
    state[coupledState + TUBE_COUPLED_FLOW] = acoustic.y;
  }
  ${
    layout.hasTube
      ? /* wgsl */ `
  if (element.tube.z != 0.0) {
    state[tubeStateBase + TUBE_PRESSURE] = tubeHistory.x;
    state[tubeStateBase + TUBE_DIFFERENCE] = tubeHistory.y;
    state[tubeStateBase + TUBE_DRIVE] = tubeHistory.z;
  }
  `
      : ''
  }
  for (var slot = 0u; slot < CONTACT_SLOTS; slot++) {
    writeContact(element.contactOffset + slot * CONTACT_LENGTH, contacts[slot]);
  }
}
`;
  return {declarations, body};
}
