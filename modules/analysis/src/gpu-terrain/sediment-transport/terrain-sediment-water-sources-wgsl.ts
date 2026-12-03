// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {EROSION_MATERIAL_BIN_WORDS} from '../hydraulic-erosion/terrain-hydraulic-erosion-material';
import {
  RUNOFF_DEPTH_ARITHMETIC_WGSL,
  RUNOFF_VOLUME_ARITHMETIC_WGSL
} from '../surface-runoff/terrain-surface-runoff-kernels';
import type {GPUTerrainSedimentTransportWaterSources} from './gpu-terrain-sediment-transport';
import {
  SEDIMENT_FACE_WORDS,
  SEDIMENT_FLOW_WORDS,
  SEDIMENT_STATE_WORDS
} from './terrain-sediment-transport-kernels';
import {
  SEDIMENT_MAXIMUM_DEPTH,
  SEDIMENT_MAXIMUM_DISCHARGE,
  SEDIMENT_MAXIMUM_SPACING,
  SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME,
  SEDIMENT_MINIMUM_RAIN_MATERIAL_THICKNESS,
  SEDIMENT_MINIMUM_SOURCED_WATER_FRACTION,
  SEDIMENT_MINIMUM_SPACING,
  SEDIMENT_SOURCE_VIEW_FIELDS
} from './terrain-sediment-transport-parameters';

// Depth, remaining suspension, rain material, infiltrated material, flow code, depth correction.
export const SEDIMENT_SOURCED_FLOW_WORDS = 6;
const RAIN_MATERIAL = 3;
const INFILTRATED_MATERIAL = 4;
export const SEDIMENT_BED_EXCHANGE = 5;
// Reuse the shared product accumulator's three existing bins and allocate three more.
export const SEDIMENT_EXTENDED_MATERIAL_BIN_WORDS = 2 * EROSION_MATERIAL_BIN_WORDS;

const literal = getWGSLFloatLiteral;

export const SEDIMENT_SOURCED_FLOW_WGSL = /* wgsl */ `
fn loadFlow(cell: u32) -> vec4f {
  let address = flowOffset + ${SEDIMENT_SOURCED_FLOW_WORDS}u * cell;
  return vec4f(flow[address], flow[address + 1u], flow[address + 5u], flow[address + 4u]);
}
`;

export const SEDIMENT_SOURCED_WATER_LIMIT_WGSL = /* wgsl */ `
const MINIMUM_SOURCED_WATER_FRACTION: f32 = ${literal(SEDIMENT_MINIMUM_SOURCED_WATER_FRACTION)};
`;

export const SEDIMENT_SOURCED_ADVECTION_WGSL =
  RUNOFF_DEPTH_ARITHMETIC_WGSL +
  RUNOFF_VOLUME_ARITHMETIC_WGSL +
  SEDIMENT_SOURCED_WATER_LIMIT_WGSL +
  /* wgsl */ `
fn getSedimentOutwardDischarge(cell: u32) -> vec4f {
  let neighbours = getCellFaces(cell);
  return vec4f(
    -waterDischarge[waterDischargeOffset + neighbours.x],
    waterDischarge[waterDischargeOffset + neighbours.y],
    -waterDischarge[waterDischargeOffset + neighbours.z],
    waterDischarge[waterDischargeOffset + neighbours.w]
  );
}

fn getSedimentOutgoingDepths(cell: u32, area: f32, duration: f32) -> vec4f {
  return max(duration * getSedimentOutwardDischarge(cell), vec4f(0.0)) / area;
}
`;

export function getSedimentWaterSourcesBody(
  sources: GPUTerrainSedimentTransportWaterSources
): string {
  const getInput = (name: (typeof SEDIMENT_SOURCE_VIEW_FIELDS)[number]) =>
    sources[name] ? `${name}[${name}Offset + index]` : '0.0';
  return /* wgsl */ `
  let address = sourcedFlowOffset + ${SEDIMENT_SOURCED_FLOW_WORDS}u * index;
  let current = loadFlow(index);
  sourcedFlow[address] = 0.0;
  sourcedFlow[address + 1u] = current.y;
  sourcedFlow[address + 2u] = 0.0;
  sourcedFlow[address + 3u] = 0.0;
  sourcedFlow[address + 4u] = current.w;
  sourcedFlow[address + 5u] = 0.0;
  let duration = getStepDuration();
  if (current.w != 1.0 || !hasUsableDuration(duration)) { return; }

  let rainRate = ${getInput('rainfall')};
  let infiltrationRate = ${getInput('infiltration')};
  let rainDepth = rainRate * duration;
  let infiltrationCapacity = infiltrationRate * duration;
  let rainConcentration = ${getInput('rainfallConcentration')};
  let start = ${sources.sourceOrder === 'after-advection' ? 'current.xz' : `vec2f(current.x, ${getInput('depthRemainder')})`};
  let supplied = addRunoffChange(start, rainDepth);
  let rainMaterial = rainDepth * rainConcentration;
  let mixed = current.y + rainMaterial;
  let limit = ${literal(SEDIMENT_MAXIMUM_DEPTH)};
  let transferFloor = ${literal(SEDIMENT_MINIMUM_RAIN_MATERIAL_THICKNESS)};
  if (rainRate < 0.0 || infiltrationRate < 0.0 ||
      !inRange(start.x + start.y, 0.0, limit) || !inRange(rainDepth, 0.0, limit) ||
      !isFiniteValue(infiltrationCapacity) ||
      !isFiniteValue(rainConcentration) || rainConcentration < 0.0 ||
      !inRange(supplied.x, 0.0, limit) || !inRange(mixed, 0.0, limit) ||
      (rainDepth > 0.0 && rainConcentration > 0.0 && rainMaterial < transferFloor)) {
    sourcedFlow[address + 4u] = 2.0;
    return;
  }

  // Match runoff's source order and retain the low word for near-total face export.
  let exhaustsSupply = infiltrationCapacity > supplied.x ||
    (infiltrationCapacity == supplied.x && supplied.y <= 0.0);
  var mobileWater = supplied;
  var infiltrated = 0.0;
  var mobileSediment = mixed;
  if (supplied.x > 0.0 && infiltrationRate > 0.0) {
    if (exhaustsSupply) {
      // The commit books the two unrounded input terms individually on full drawdown.
      infiltrated = -1.0;
      mobileSediment = 0.0;
      mobileWater = vec2f(0.0);
    } else {
      mobileWater = addRunoffChange(supplied, -infiltrationCapacity);
      let keepSmallerShare = infiltrationCapacity > 0.5 * supplied.x;
      let fraction = select(infiltrationCapacity, mobileWater.x, keepSmallerShare) / supplied.x;
      if (mixed > 0.0 && fraction < MINIMUM_SOURCED_WATER_FRACTION) {
        sourcedFlow[address + 4u] = 2.0;
        return;
      }
      let smallerMaterial = mixed * fraction;
      infiltrated = select(smallerMaterial, mixed - smallerMaterial, keepSmallerShare);
      mobileSediment = select(mixed - smallerMaterial, smallerMaterial, keepSmallerShare);
    }
  }
  sourcedFlow[address] = mobileWater.x;
  sourcedFlow[address + 1u] = mobileSediment;
  sourcedFlow[address + 2u] = rainMaterial;
  sourcedFlow[address + 3u] = infiltrated;
  sourcedFlow[address + 5u] = mobileWater.y;
`;
}

export const SEDIMENT_SOURCED_FACE_BODY = /* wgsl */ `
  let address = facesOffset + ${SEDIMENT_FACE_WORDS}u * index;
  faces[address] = 0.0;
  faces[address + 1u] = 0.0;
  faces[address + 2u] = 0.0;
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }
  let discharge = waterDischarge[waterDischargeOffset + index];
  let dischargeLimit = ${literal(SEDIMENT_MAXIMUM_DISCHARGE)};
  let dischargeBits = bitcast<u32>(discharge);
  if ((dischargeBits & 0x7fffffffu) == 0u) { return; }
  let cells = getFaceCells(index);
  if (!inRange(discharge, -dischargeLimit, dischargeLimit) || cells.x == NO_CELL || cells.y == NO_CELL) {
    faces[address] = 3.0;
    return;
  }
  let first = loadFlow(cells.x);
  let second = loadFlow(cells.y);
  if (first.w != 1.0 || second.w != 1.0) {
    faces[address] = 3.0;
    return;
  }
  let width = getFaceGeometry(index, cells).x;
  if (!inRange(width, ${literal(SEDIMENT_MINIMUM_SPACING)}, ${literal(SEDIMENT_MAXIMUM_SPACING)})) {
    faces[address] = 3.0;
    return;
  }
  let positive = (dischargeBits & 0x80000000u) == 0u;
  let donor = select(cells.y, cells.x, positive);
  let donorFlow = select(second, first, positive);
  let orientation = select(-1.0, 1.0, positive);
  let area = getCellArea(donor);
  let outgoingDepths = getSedimentOutgoingDepths(donor, area, duration);
  let totalDepth = (outgoingDepths.x + outgoingDepths.y) + (outgoingDepths.z + outgoingDepths.w);
  let donorDepth = donorFlow.x;
  let budgetRoundoff = 0x1p-20 * max(donorDepth, totalDepth);
  let remainingWater = addRunoffFaceChanges(donorFlow.xz, -outgoingDepths);
  if (donorDepth == 0.0 || remainingWater.x + remainingWater.y < -budgetRoundoff) {
    faces[address] = 2.0 * orientation;
    return;
  }
  // If runoff accepted a roundoff-sized excess, dilute all exports from this donor equally.
  let movedDepth = duration * abs(discharge) / area;
  let fraction = movedDepth / max(donorDepth, totalDepth);
  let material = fraction * (donorFlow.y * area);
  if (donorFlow.y > 0.0 && (fraction < MINIMUM_SOURCED_WATER_FRACTION ||
      material < ${literal(SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME)})) {
    faces[address] = 3.0;
    return;
  }
  faces[address] = fraction * orientation;
  faces[address + 1u] = material * orientation;
  faces[address + 2u] = discharge / width;
`;

export function getSedimentAccumulateSourcesBody(sourcesAfterAdvection: boolean): string {
  return /* wgsl */ `
  let waterAddress = flowOffset + ${SEDIMENT_SOURCED_FLOW_WORDS}u * index;
  if (flow[waterAddress + 4u] == 1.0) {
    let area = getCellArea(index);
    let rain = flow[waterAddress + 2u];
    let infiltrated = flow[waterAddress + 3u];
    accumulateMaterialProduct(${RAIN_MATERIAL}u, rain, area);
    if (infiltrated < 0.0) {
      let startingSuspension = ${
        sourcesAfterAdvection
          ? `transportedFlow[transportedFlowOffset + ${SEDIMENT_FLOW_WORDS}u * index + 1u]`
          : `state[stateOffset + ${SEDIMENT_STATE_WORDS}u * index + 1u]`
      };
      accumulateMaterialProduct(${INFILTRATED_MATERIAL}u, startingSuspension, area);
      accumulateMaterialProduct(${INFILTRATED_MATERIAL}u, rain, area);
    } else {
      accumulateMaterialProduct(${INFILTRATED_MATERIAL}u, infiltrated, area);
    }
  }
`;
}

export const SEDIMENT_PUBLISH_SOURCED_MATERIAL_BODY = /* wgsl */ `
  let initial = readMaterial(0u);
  let stored = readMaterial(1u);
  let delta = combineMaterial(stored, initial, true);
  let afterRain = combineMaterial(delta, readMaterial(${RAIN_MATERIAL}u), true);
  let closure = combineMaterial(afterRain, readMaterial(${INFILTRATED_MATERIAL}u), false);
  let initialBits = encodeMaterial(initial);
  let storedBits = encodeMaterial(stored);
  let residualBits = encodeMaterial(closure);
  initialMaterial[initialMaterialOffset] = bitcast<f32>(initialBits);
  storedMaterial[storedMaterialOffset] = bitcast<f32>(storedBits);
  outflow[outflowOffset] = 0.0;
  residual[residualOffset] = bitcast<f32>(residualBits);
  let finiteLedger = all((vec3u(initialBits, storedBits, residualBits) &
    vec3u(0x7fffffffu)) < vec3u(0x7f800000u));
  let usable = control[controlOffset] == 0u && finiteLedger;
  let negativeClosure = (closure[MATERIAL_DIGITS - 1u] >> 31u) != 0u;
  var magnitude = closure;
  if (negativeClosure) {
    var zero: Material;
    magnitude = combineMaterial(zero, closure, true);
  }
  let toleranceBits = bitcast<u32>(getMassTolerance()) & 0x7fffffffu;
  let exceedsTolerance = getMaterialFloatBits(magnitude, 0u, true) > toleranceBits;
  control[controlOffset] = select(1u, 0u, usable);
  control[controlOffset + 2u] = u32(usable && exceedsTolerance);
`;

export const SEDIMENT_EXTENDED_LEDGER_INDEX = {
  rainIn: RAIN_MATERIAL,
  infiltrationLoss: INFILTRATED_MATERIAL,
  bedExchange: SEDIMENT_BED_EXCHANGE
} as const;
