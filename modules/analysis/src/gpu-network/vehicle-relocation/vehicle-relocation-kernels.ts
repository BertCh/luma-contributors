// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ROUTE_COST_ROUND_WGSL} from './exact-route-cost-rounding-wgsl';
import {
  GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
  GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT,
  GPUVehicleRelocationCode,
  RELOCATION_SEED_LOAD_WORD
} from './vehicle-relocation-parameters';

export const RELOCATION_LAYOUT_WGSL = /* wgsl */ `
const CODE_WORD: u32 = 0u;
const SEED_COST_WORD: u32 = 1u;
const SEED_LOAD_WORD: u32 = ${RELOCATION_SEED_LOAD_WORD}u;
const DELTA_SIGN: u32 = 0x80000000u;
const SUCCESS: u32 = ${GPUVehicleRelocationCode.Success}u;
const MATRIX_INCOMPLETE: u32 = ${GPUVehicleRelocationCode.MatrixIncomplete}u;
const INVALID_MATRIX_AXES: u32 = ${GPUVehicleRelocationCode.InvalidMatrixAxes}u;
const INVALID_TOURS: u32 = ${GPUVehicleRelocationCode.InvalidTours}u;
const CAPACITY_EXCEEDED: u32 = ${GPUVehicleRelocationCode.CapacityExceeded}u;
const UNREACHABLE_TOUR: u32 = ${GPUVehicleRelocationCode.UnreachableTour}u;
`;

export const RELOCATION_PREPARE_BODY = /* wgsl */ `
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return; }
  if (routeOffsets[routeOffsetsOffset] != 0u ||
      routeOffsets[routeOffsetsOffset + VEHICLE_COUNT] != CUSTOMER_COUNT) {
    seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
    return;
  }
  var seen: array<u32, 2>;
  var total: TourSum;
  // contract-allow: validates at most ${GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT} vehicle intervals.
  for (var vehicle = 0u; vehicle < VEHICLE_COUNT; vehicle++) {
    let first = routeOffsets[routeOffsetsOffset + vehicle];
    let end = routeOffsets[routeOffsetsOffset + vehicle + 1u];
    if (first > end || end > CUSTOMER_COUNT) {
      seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
      return;
    }
    let capacity = vehicleCapacities[vehicleCapacitiesOffset + vehicle];
    var load = 0u;
    var previous = 0u;
    // contract-allow: at most ${GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT - 1} customers in any tour.
    for (var position = first; position < end; position++) {
      let customer = customerRows[customerRowsOffset + position];
      if (customer == 0u || customer >= STOP_COUNT) {
        seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
        return;
      }
      let word = customer / 32u;
      let mask = 1u << (customer % 32u);
      if ((seen[word] & mask) != 0u) {
        seedData[seedDataOffset + CODE_WORD] = INVALID_TOURS;
        return;
      }
      seen[word] |= mask;
      let demand = customerDemands[customerDemandsOffset + customer - 1u];
      if (demand > capacity - load) {
        seedData[seedDataOffset + CODE_WORD] = CAPACITY_EXCEEDED;
        return;
      }
      load += demand;
      let leg = getArcBits(previous, customer);
      if (leg == INFINITY_BITS) {
        seedData[seedDataOffset + CODE_WORD] = UNREACHABLE_TOUR;
        return;
      }
      addArcCost(&total, leg);
      previous = customer;
      seedData[seedDataOffset + SOURCE_VEHICLE_WORD + position] = vehicle;
      seedData[seedDataOffset + SOURCE_DEMAND_WORD + position] = demand;
      seedData[seedDataOffset + GAP_VEHICLE_WORD + position + vehicle] = vehicle;
    }
    if (first < end) {
      let leg = getArcBits(previous, 0u);
      if (leg == INFINITY_BITS) {
        seedData[seedDataOffset + CODE_WORD] = UNREACHABLE_TOUR;
        return;
      }
      addArcCost(&total, leg);
    }
    seedData[seedDataOffset + GAP_VEHICLE_WORD + end + vehicle] = vehicle;
    seedData[seedDataOffset + SEED_LOAD_WORD + vehicle] = load;
  }
  // contract-allow: writes the nine fixed words of the seed cost.
  for (var word = 0u; word < SUM_WORDS; word++) {
    seedData[seedDataOffset + SEED_COST_WORD + word] = total[word];
  }
`;

export const RELOCATION_ROUND_WGSL = /* wgsl */ `
${EXACT_ROUTE_COST_ROUND_WGSL}
// A finite arc occupies at most 277 bits. Even 79 arcs fit below the sign bit in nine words.
fn getRelocationFloatBits(value: TourSum) -> u32 {
  var magnitude = value;
  let sign = magnitude[SUM_WORDS - 1u] & DELTA_SIGN;
  if (sign != 0u) {
    var carry = 1u;
    // contract-allow: negates a signed fixed nine-word delta.
    for (var word = 0u; word < SUM_WORDS; word++) {
      let total = ~magnitude[word] + carry;
      magnitude[word] = total;
      carry = u32(carry != 0u && total == 0u);
    }
  }
  return sign | roundExactRouteCostMagnitude(&magnitude);
}
`;

export const RELOCATION_MOVE_WGSL = /* wgsl */ `
struct RelocationMove {
  sourcePosition: u32,
  sourceVehicle: u32,
  destinationVehicle: u32,
  gapPosition: u32,
}

fn decodeRelocation(key: u32) -> RelocationMove {
  let sourcePosition = key / GAP_COUNT;
  let gapSlot = key % GAP_COUNT;
  let sourceVehicle = seedData[seedDataOffset + SOURCE_VEHICLE_WORD + sourcePosition];
  let destinationVehicle = seedData[seedDataOffset + GAP_VEHICLE_WORD + gapSlot];
  return RelocationMove(sourcePosition, sourceVehicle, destinationVehicle, gapSlot - destinationVehicle);
}
`;

export const RELOCATION_SCORE_WGSL = /* wgsl */ `
fn getRelocationDelta(key: u32) -> TourScore {
  if (seedData[seedDataOffset + CODE_WORD] != SUCCESS) { return missingTourScore(); }
  let decodedRelocation = decodeRelocation(key);
  if (decodedRelocation.sourceVehicle == decodedRelocation.destinationVehicle) { return missingTourScore(); }
  let demand = seedData[seedDataOffset + SOURCE_DEMAND_WORD + decodedRelocation.sourcePosition];
  let load = seedData[seedDataOffset + SEED_LOAD_WORD + decodedRelocation.destinationVehicle];
  if (demand > vehicleCapacities[vehicleCapacitiesOffset + decodedRelocation.destinationVehicle] - load) {
    return missingTourScore();
  }
  let sourceFirst = routeOffsets[routeOffsetsOffset + decodedRelocation.sourceVehicle];
  let sourceEnd = routeOffsets[routeOffsetsOffset + decodedRelocation.sourceVehicle + 1u];
  let destinationFirst = routeOffsets[routeOffsetsOffset + decodedRelocation.destinationVehicle];
  let destinationEnd = routeOffsets[routeOffsetsOffset + decodedRelocation.destinationVehicle + 1u];

  let customer = customerRows[customerRowsOffset + decodedRelocation.sourcePosition];
  var sourcePrevious = 0u;
  var sourceNext = 0u;
  var destinationPrevious = 0u;
  var destinationNext = 0u;
  if (decodedRelocation.sourcePosition > sourceFirst) {
    sourcePrevious = customerRows[customerRowsOffset + decodedRelocation.sourcePosition - 1u];
  }
  if (decodedRelocation.sourcePosition + 1u < sourceEnd) {
    sourceNext = customerRows[customerRowsOffset + decodedRelocation.sourcePosition + 1u];
  }
  if (decodedRelocation.gapPosition > destinationFirst) {
    destinationPrevious = customerRows[customerRowsOffset + decodedRelocation.gapPosition - 1u];
  }
  if (decodedRelocation.gapPosition < destinationEnd) {
    destinationNext = customerRows[customerRowsOffset + decodedRelocation.gapPosition];
  }

  var sourceJoin = 0u;
  if (sourceEnd - sourceFirst > 1u) { sourceJoin = getArcBits(sourcePrevious, sourceNext); }
  let destinationArrival = getArcBits(destinationPrevious, customer);
  let destinationDeparture = getArcBits(customer, destinationNext);
  if (sourceJoin == INFINITY_BITS || destinationArrival == INFINITY_BITS ||
      destinationDeparture == INFINITY_BITS) {
    return missingTourScore();
  }
  var destinationBroken = 0u;
  if (destinationFirst < destinationEnd) {
    destinationBroken = getArcBits(destinationPrevious, destinationNext);
  }

  var delta: TourSum;
  addArcCost(&delta, sourceJoin);
  addArcCost(&delta, destinationArrival);
  addArcCost(&delta, destinationDeparture);
  subtractRelocationArc(&delta, getArcBits(sourcePrevious, customer));
  subtractRelocationArc(&delta, getArcBits(customer, sourceNext));
  subtractRelocationArc(&delta, destinationBroken);
  return TourScore(delta, key);
}

fn subtractRelocationArc(delta: ptr<function, TourSum>, bits: u32) {
  if (bits == 0u) { return; }
  addExactShiftedMagnitude(delta, vec3u(getExactFloat32Significand(bits), 0u, 0u),
    getExactFloat32Shift(bits), true);
}
`;

export const RELOCATION_PUBLISH_COST_WGSL = /* wgsl */ `
fn getRelocationCost(key: u32) -> u32 {
  var total: TourSum;
  var carry = 0u;
  // contract-allow: combines the fixed nine-word seed cost and the exact selected delta.
  for (var word = 0u; word < SUM_WORDS; word++) {
    let seedCost = seedData[seedDataOffset + SEED_COST_WORD + word];
    var change = 0u;
    if (key != NONE) {
      change = records[recordsOffset + WINNING_RECORD * SCORE_WORDS + word];
      if (word == SUM_WORDS - 1u) { change ^= DELTA_SIGN; }
    }
    let partial = seedCost + change;
    total[word] = partial + carry;
    carry = u32(partial < seedCost || total[word] < partial);
  }
  return getRelocationFloatBits(total);
}
`;
