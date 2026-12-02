// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EROSION_MAXIMUM_AFFINE_SPACING,
  EROSION_MAXIMUM_GROUND_SPACING,
  EROSION_MAXIMUM_MERCATOR_EDGE,
  EROSION_MINIMUM_GROUND_SPACING,
  EROSION_SETTINGS
} from './terrain-hydraulic-erosion-parameters';

export const EROSION_FINITE_VECTOR_WGSL = /* wgsl */ `
fn isFiniteVector(value: vec4f) -> bool {
  return all((bitcast<vec4u>(value) & vec4u(0x7fffffffu)) < vec4u(0x7f800000u));
}
`;

function getSettingFunctionName(name: string): string {
  return `get${name[0].toUpperCase()}${name.slice(1)}`;
}

export const EROSION_SETTINGS_WGSL = Object.entries(EROSION_SETTINGS)
  .map(
    ([name, [slot]]) =>
      `fn ${getSettingFunctionName(name)}() -> f32 { return settings[settingsOffset + ${slot}u]; }`
  )
  .join('\n');

export function getErosionSettingsCheck(geographic: boolean): string {
  const bounds = Object.entries(EROSION_SETTINGS).map(([name, [, , minimum, maximum]]) => {
    const call = `${getSettingFunctionName(name)}()`;
    const maximumCheck = Number.isFinite(maximum)
      ? ` && ${call} <= ${getWGSLFloatLiteral(maximum)}`
      : '';
    return `isFiniteValue(${call}) && ${call} >= ${getWGSLFloatLiteral(minimum)}${maximumCheck}`;
  });
  bounds.push(
    'isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])'
  );
  if (geographic) {
    bounds.push(
      'abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0'
    );
  }
  return bounds.join(' &&\n    ');
}

export function getErosionAreaWGSL(
  cellSizeMode: 'uniform' | 'geographic' | 'web-mercator'
): string {
  const maximumEdge = cellSizeMode === 'geographic' ? 90 : EROSION_MAXIMUM_MERCATOR_EDGE;
  const maximumAffineSpacing =
    cellSizeMode === 'uniform' ? EROSION_MAXIMUM_GROUND_SPACING : EROSION_MAXIMUM_AFFINE_SPACING;
  return /* wgsl */ `
fn hasUsableAffine() -> bool {
  if (!isFiniteValue(settings[settingsOffset + 2u]) ||
      !isFiniteValue(settings[settingsOffset + 3u])) { return false; }
  let columnSpacing = settings[settingsOffset];
  let rowSpacing = settings[settingsOffset + 1u];
  return isFiniteValue(columnSpacing) && isFiniteValue(rowSpacing) &&
    columnSpacing > 0.0 && rowSpacing > 0.0 &&
    columnSpacing <= ${getWGSLFloatLiteral(maximumAffineSpacing)} &&
    rowSpacing <= ${getWGSLFloatLiteral(maximumAffineSpacing)} ${
      cellSizeMode === 'uniform'
        ? ''
        : `
    && abs(settings[settingsOffset + 2u]) <= ${getWGSLFloatLiteral(maximumEdge)}
    && abs(settings[settingsOffset + 3u]) <= ${getWGSLFloatLiteral(maximumEdge)}`
    };
}

fn getCellSpacing(cell: u32) -> vec2f {
  return getGroundCellSizeAtRowCoordinate(f32(cell / GRID_WIDTH) + 0.5);
}

fn getCellArea(cell: u32) -> f32 {
  let spacing = getCellSpacing(cell);
  return spacing.x * spacing.y;
}

fn hasUsableSpacing(cell: u32) -> bool {
  if (!hasUsableAffine()) { return false; }
  let spacing = getCellSpacing(cell);
  return all(spacing >= vec2f(${getWGSLFloatLiteral(EROSION_MINIMUM_GROUND_SPACING)})) &&
    all(spacing <= vec2f(${getWGSLFloatLiteral(EROSION_MAXIMUM_GROUND_SPACING)}));
}
`;
}

// Ledger holds initial bed, initial sediment and the active flag.

export const EROSION_ACTIVE_WGSL = /* wgsl */ `
fn isActive(cell: u32) -> bool {
  if (cell == 0xffffffffu) { return false; }
  return ledger[ledgerOffset + 3u * cell + 2u] != 0.0;
}
`;

export function getErosionInitializeBody(masked: boolean): string {
  return /* wgsl */ `
  let elevation = bed[bedOffset + index];
  let initialSediment = sediment[sedimentOffset + index];
  let activeCell = ${masked ? 'mask[maskOffset + index] != 0u && ' : ''}isFiniteValue(elevation);
  let previousWater = water[waterOffset + index];
  let previousPipes = getPreviousFlux(index);
  let invalidState = !isFiniteValue(previousWater) || previousWater < 0.0 ||
    !isFiniteValue(initialSediment) || initialSediment < 0.0 ||
    !isFiniteVector(previousPipes) || any(previousPipes < vec4f(0.0));
  let account = ledgerOffset + 3u * index;
  ledger[account] = elevation;
  ledger[account + 1u] = initialSediment;
  ledger[account + 2u] = select(0.0, 1.0, activeCell);
  flags[flagsOffset + index] = select(0u, 1u, !hasUsableSpacing(index) || (activeCell && invalidState));
`;
}

export function getErosionLoadFlux(name: 'previousFlux' | 'trialFlux'): string {
  const functionName = name === 'previousFlux' ? 'getPreviousFlux' : 'getTrialFlux';
  return /* wgsl */ `
fn ${functionName}(cell: u32) -> vec4f {
  let offset = ${name}Offset + cell * ${name === 'previousFlux' ? 4 : 8}u;
  return vec4f(${name}[offset], ${name}[offset + 1u], ${name}[offset + 2u], ${name}[offset + 3u]);
}
`;
}

/** Checked float operations for the trial. An out-of-range operation sets an integer flag. */
export const EROSION_CHECKED_WGSL = /* wgsl */ `
const MAXIMUM_FINITE: f32 = 0x1.fffffep127;
const SAFE_QUOTIENT_FACTOR: f32 = 0x1.fffff8p-1;

fn checkedProduct(first: f32, second: f32, failed: ptr<function, u32>) -> f32 {
  // Division in WGSL can round. Leave four binary32 ulps of headroom in this guard.
  if (abs(second) > 1.0) {
    if (abs(first) > (MAXIMUM_FINITE / abs(second)) * SAFE_QUOTIENT_FACTOR) {
      *failed = 1u;
      return 0.0;
    }
  }
  return first * second;
}

fn checkedDivide(numerator: f32, denominator: f32, failed: ptr<function, u32>) -> f32 {
  if (denominator == 1.0) { return numerator; }
  if (denominator <= 0.0) {
    *failed = 1u;
    return 0.0;
  }
  if (denominator < 1.0) {
    if (abs(numerator) > (MAXIMUM_FINITE * denominator) * SAFE_QUOTIENT_FACTOR) {
      *failed = 1u;
      return 0.0;
    }
  }
  return numerator / denominator;
}

fn checkedSum(first: f32, second: f32, failed: ptr<function, u32>) -> f32 {
  if ((first > 0.0 && second > 0.0) || (first < 0.0 && second < 0.0)) {
    if (max(abs(first), abs(second)) > MAXIMUM_FINITE * 0.5) {
      let halfSum = 0.5 * first + 0.5 * second;
      // Compare its stored binary32 magnitude before scaling back. The bit use makes the
      // rounded half-sum observable and prevents reassociation into the unchecked add.
      if ((bitcast<u32>(halfSum) & 0x7fffffffu) > 0x7effffffu) {
        *failed = 1u;
        return 0.0;
      }
      return halfSum * 2.0;
    }
  }
  return first + second;
}

fn checkedLength(vector: vec2f, failed: ptr<function, u32>) -> f32 {
  let largest = max(abs(vector.x), abs(vector.y));
  if (largest == 0.0) { return 0.0; }
  let normal = vector / largest;
  return checkedProduct(largest, sqrt(dot(normal, normal)), failed);
}

fn getVolumeFraction(volume: f32, available: f32) -> f32 {
  // Callers supply a positive denominator. Preserve the exact full-volume endpoint.
  if (volume >= available) { return 1.0; }
  return min(1.0, volume / available);
}
`;

export function getErosionPipeBody(open: boolean): string {
  return /* wgsl */ `
  let pipeOffset = trialFluxOffset + index * 8u;
  var flux = vec4f(0.0);
  var failed = 0u;
  var rainedDepth = 0.0;
  var available = 0.0;
  var remainingDepth = 0.0;
  var sentVolume = 0.0;
  if (isActive(index)) {
    let previous = getPreviousFlux(index);
    let duration = getTimeStep();
    let rainDepth = getRainfallRate() * duration;
    rainedDepth = checkedSum(water[waterOffset + index], rainDepth, &failed);
    let area = getCellArea(index);
    available = checkedProduct(rainedDepth, area, &failed);
    let elevation = bed[bedOffset + index];
    let acceleration = duration * getPipeArea() * 9.81;
    var proposedVolumes = vec4f(0.0);
    for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
      let direction = 2u * pipeIndex;
      let neighbor = getD8Neighbor(index, direction);
      if (${open ? 'neighbor == GRID_NONE || ' : ''}isActive(neighbor)) {
        var proposed = previous[pipeIndex];
        if (acceleration > 0.0) {
          // A uniform rain increment cancels between interior cells.
          var head = rainedDepth;
          if (neighbor != GRID_NONE) {
            let bedDifference = checkedSum(elevation, -bed[bedOffset + neighbor], &failed);
            let waterDifference = water[waterOffset + index] - water[waterOffset + neighbor];
            head = checkedSum(bedDifference, waterDifference, &failed);
          }
          let distance = getD8Distance(direction, index / GRID_WIDTH);
          let increment = checkedProduct(checkedDivide(head, distance, &failed), acceleration, &failed);
          proposed = checkedSum(proposed, increment, &failed);
        }
        flux[pipeIndex] = max(0.0, proposed);
        let proposedVolume = checkedProduct(flux[pipeIndex], duration, &failed);
        proposedVolumes[pipeIndex] = proposedVolume;
        sentVolume = checkedSum(sentVolume, proposedVolume, &failed);
      }
    }
    if (sentVolume > available) {
      let demanded = sentVolume;
      sentVolume = 0.0;
      for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
        // Normalize the pipe's share first so a tiny budget does not underflow the scale.
        let share = getVolumeFraction(proposedVolumes[pipeIndex], demanded);
        let remainingVolume = max(0.0, available - sentVolume);
        let targetVolume = min(remainingVolume, available * share);
        var rate = checkedDivide(targetVolume, duration, &failed);
        var volume = checkedProduct(rate, duration, &failed);
        // Leave enough room for division and multiplication rounding at the budget edge.
        if (volume > remainingVolume) {
          rate = min(rate * SAFE_QUOTIENT_FACTOR, bitcast<f32>(bitcast<u32>(rate) - 1u));
          volume = checkedProduct(rate, duration, &failed);
          if (volume > remainingVolume) {
            rate = 0.0;
            volume = 0.0;
          }
        }
        flux[pipeIndex] = rate;
        sentVolume = checkedSum(sentVolume, volume, &failed);
      }
    }
    // Store the donor balance in its own pass. Incoming flow is added only after
    // this rounded value has gone through storage, so the compiler cannot reassociate it.
    remainingDepth = rainedDepth;
    if (sentVolume > 0.0) {
      remainingDepth = checkedDivide(max(0.0, available - sentVolume), area, &failed);
    }
  }
  trialFlux[pipeOffset] = flux.x;
  trialFlux[pipeOffset + 1u] = flux.y;
  trialFlux[pipeOffset + 2u] = flux.z;
  trialFlux[pipeOffset + 3u] = flux.w;
  trialFlux[pipeOffset + 4u] = available;
  trialFlux[pipeOffset + 5u] = remainingDepth;
  trialFlux[pipeOffset + 6u] = rainedDepth;
  trialFlux[pipeOffset + 7u] = sentVolume;
  flags[flagsOffset + index] = failed;
`;
}

export const EROSION_BED_GRADIENT_WGSL = /* wgsl */ `
fn getBedGradient(cell: u32, positiveDirection: u32, failed: ptr<function, u32>) -> f32 {
  let negativeDirection = positiveDirection + 4u;
  let positive = getD8Neighbor(cell, positiveDirection);
  let negative = getD8Neighbor(cell, negativeDirection);
  let elevation = bed[bedOffset + cell];
  var first = elevation;
  var last = elevation;
  var distance = 0.0;
  if (isActive(positive)) {
    last = bed[bedOffset + positive];
    distance += getD8Distance(positiveDirection, cell / GRID_WIDTH);
  }
  if (isActive(negative)) {
    first = bed[bedOffset + negative];
    distance += getD8Distance(negativeDirection, cell / GRID_WIDTH);
  }
  if (distance == 0.0) { return 0.0; }
  return checkedDivide(checkedSum(last, -first, failed), distance, failed);
}

`;

export const EROSION_EXCHANGE_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  let elevation = bed[bedOffset + index];
  let oldSediment = sediment[sedimentOffset + index];
  let area = getCellArea(index);
  let spacing = getCellSpacing(index);
  let pipeOffset = trialFluxOffset + 8u * index;
  let rainedDepth = trialFlux[pipeOffset + 6u];
  let outgoing = getTrialFlux(index);
  var incoming = vec4f(0.0);
  var exteriorVolume = 0.0;
  let duration = getTimeStep();
  var depth = trialFlux[pipeOffset + 5u];
  for (var pipeIndex = 0u; pipeIndex < 4u; pipeIndex++) {
    let neighbor = getD8Neighbor(index, 2u * pipeIndex);
    if (isActive(neighbor)) {
      let rate = getTrialFlux(neighbor)[(pipeIndex + 2u) % 4u];
      incoming[pipeIndex] = rate;
      let volume = checkedProduct(rate, duration, &failed);
      depth = checkedSum(depth, checkedDivide(volume, area, &failed), &failed);
    } else if (neighbor == GRID_NONE) {
      exteriorVolume = checkedSum(exteriorVolume, checkedProduct(outgoing[pipeIndex], duration, &failed), &failed);
    }
  }

  let meanDepth = 0.5 * rainedDepth + 0.5 * depth;
  var speed = vec2f(0.0);
  if (meanDepth > getDryDepth()) {
    let net = outgoing - incoming;
    let columnFlow = checkedSum(0.5 * net.x, -0.5 * net.z, &failed);
    let rowFlow = checkedSum(0.5 * net.y, -0.5 * net.w, &failed);
    speed.x = checkedDivide(columnFlow, checkedProduct(meanDepth, spacing.y, &failed), &failed);
    speed.y = checkedDivide(rowFlow, checkedProduct(meanDepth, spacing.x, &failed), &failed);
  }
  var capacity = 0.0;
  if (getSedimentCapacity() > 0.0 && any(speed != vec2f(0.0))) {
    let gradient = vec2f(getBedGradient(index, 0u, &failed), getBedGradient(index, 2u, &failed));
    let slope = checkedLength(gradient, &failed);
    let capacityFactor = getSedimentCapacity() * sin(atan(slope));
    capacity = checkedProduct(checkedLength(speed, &failed), capacityFactor, &failed);
  }
  let rate = select(getDepositionRate(), getDissolutionRate(), capacity > oldSediment);
  let relaxation = min(1.0, rate * duration);
  let difference = oldSediment - capacity;
  let bedChange = difference * relaxation;
  // Round suspension from the closer endpoint and apply the bed change independently.
  var newSediment = 0.0;
  if (relaxation == 1.0) {
    newSediment = capacity;
  } else if (relaxation > 0.5) {
    newSediment = checkedSum(capacity, difference * (1.0 - relaxation), &failed);
  } else {
    newSediment = checkedSum(oldSediment, -bedChange, &failed);
  }

  let exchangeWord = exchangeOffset + 4u * index;
  let wetVolume = trialFlux[pipeOffset + 4u];
  var exportedFraction = 0.0;
  if (wetVolume > 0.0) {
    exportedFraction = getVolumeFraction(exteriorVolume, wetVolume);
  }
  exchange[exchangeWord] = checkedSum(elevation, bedChange, &failed);
  exchange[exchangeWord + 1u] = depth * max(0.0, 1.0 - getEvaporationRate() * duration);
  exchange[exchangeWord + 2u] = newSediment;
  exchange[exchangeWord + 3u] = exportedFraction;
  let velocityOffset = trialVelocityOffset + 2u * index;
  trialVelocity[velocityOffset] = speed.x;
  trialVelocity[velocityOffset + 1u] = speed.y;
  flags[flagsOffset + index] = failed;
`;

export const EROSION_ROUTE_WGSL = /* wgsl */ `
fn canTransfer(origin: u32, direction: u32) -> bool {
  if (!isActive(getD8Neighbor(origin, direction))) { return false; }
  if (direction % 2u == 0u) { return true; }
  // A diagonal cannot cross the corner of an impermeable cell.
  return isActive(getD8Neighbor(origin, (direction + 7u) % 8u)) &&
    isActive(getD8Neighbor(origin, (direction + 1u) % 8u));
}
`;

export const EROSION_REMAP_WGSL = /* wgsl */ `
struct SedimentRouting {
  faceBlend: f32,
  bilinearFraction: f32,
}

fn getSedimentRouting(donor: u32) -> SedimentRouting {
  let pipeOffset = trialFluxOffset + 8u * donor;
  let available = trialFlux[pipeOffset + 4u];
  let sent = trialFlux[pipeOffset + 7u];
  let exported = exchange[exchangeOffset + 4u * donor + 3u];
  // Ramp up face transport after the outgoing water exceeds the retained water.
  if (sent <= 0.5 * available) { return SedimentRouting(0.0, 1.0 - exported); }
  let retained = max(0.0, available - sent) / available;
  let bilinearBlend = min(1.0, 2.0 * retained);
  let faceBlend = 1.0 - bilinearBlend;
  // Blend the retained shares directly to preserve a small remainder near full discharge.
  return SedimentRouting(faceBlend, bilinearBlend * (1.0 - exported) + faceBlend * retained);
}

fn getDisplacement(cell: u32) -> vec2f {
  let offset = trialVelocityOffset + 2u * cell;
  let speed = vec2f(trialVelocity[offset], trialVelocity[offset + 1u]);
  let spacingPerStep = getCellSpacing(cell) / getTimeStep();
  return clamp(speed, -spacingPerStep, spacingPerStep) / spacingPerStep;
}

fn getWeight(displacement: vec2f, direction: u32) -> f32 {
  let offset = vec2f(f32(getD8ColumnOffset(direction)), f32(getD8RowOffset(direction)));
  let factors = select(max(vec2f(0.0), displacement * offset), vec2f(1.0) - abs(displacement), offset == vec2f(0.0));
  return factors.x * factors.y;
}

fn getRemappedDepth(donor: u32, direction: u32, failed: ptr<function, u32>) -> f32 {
  let routing = getSedimentRouting(donor);
  let suspended = exchange[exchangeOffset + 4u * donor + 2u];
  let bilinear = (suspended * routing.bilinearFraction) * getWeight(getDisplacement(donor), direction);
  if (routing.faceBlend == 0.0 || direction % 2u != 0u) { return bilinear; }
  let pipeOffset = trialFluxOffset + 8u * donor;
  let volume = checkedProduct(trialFlux[pipeOffset + direction / 2u], getTimeStep(), failed);
  let faceFraction = routing.faceBlend * getVolumeFraction(volume, trialFlux[pipeOffset + 4u]);
  return checkedSum(bilinear, suspended * faceFraction, failed);
}
`;

export const EROSION_REMAP_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  let source = exchangeOffset + 4u * index;
  let area = getCellArea(index);
  let routing = getSedimentRouting(index);
  let bilinearDepth = exchange[source + 2u] * routing.bilinearFraction;
  let displacement = getDisplacement(index);
  let center = vec2f(1.0) - abs(displacement);
  var retainedDepth = bilinearDepth * center.x * center.y;
  var incomingDepth = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (!canTransfer(index, direction)) {
      let blockedDepth = bilinearDepth * getWeight(displacement, direction);
      retainedDepth = checkedSum(retainedDepth, blockedDepth, &failed);
    }
    let reciprocal = (direction + 4u) % 8u;
    if (isActive(neighbor) && canTransfer(neighbor, reciprocal)) {
      let neighborArea = getCellArea(neighbor);
      let contribution = getRemappedDepth(neighbor, reciprocal, &failed);
      incomingDepth = checkedSum(incomingDepth, checkedProduct(contribution, neighborArea / area, &failed), &failed);
    }
  }
  let trial = nextOffset + 4u * index;
  next[trial] = exchange[source];
  next[trial + 1u] = exchange[source + 1u];
  next[trial + 2u] = checkedSum(retainedDepth, incomingDepth, &failed);
  // Stage exported depth. The material ledger multiplies it by cell area in integers.
  next[trial + 3u] = exchange[source + 2u] * exchange[source + 3u];
  flags[flagsOffset + index] = failed;
`;

export const EROSION_THERMAL_TRANSFER_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  let elevation = exchange[exchangeOffset + 4u * index];
  let area = getCellArea(index);
  var failed = flags[flagsOffset + index];
  let talus = tan(radians(getTalusAngle()));
  let relaxation = min(1.0, getThermalRate() * getTimeStep());
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    var volume = 0.0;
    if (isActive(neighbor) && canTransfer(index, direction)) {
      let distance = getD8Distance(direction, index / GRID_WIDTH);
      let drop = checkedSum(elevation, -exchange[exchangeOffset + 4u * neighbor], &failed);
      let excess = max(0.0, drop) - talus * distance;
      // Divide by twice the stencil degree to bound the simultaneous per-edge relaxation.
      volume = checkedProduct(max(0.0, excess) * (relaxation / 16.0), min(area, getCellArea(neighbor)), &failed);
    }
    thermalTransfers[thermalTransfersOffset + 8u * index + direction] = volume;
  }
  flags[flagsOffset + index] = failed;
`;

export const EROSION_THERMAL_GATHER_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  var failed = flags[flagsOffset + index];
  var change = 0.0;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    let outgoing = thermalTransfers[thermalTransfersOffset + 8u * index + direction];
    var incoming = 0.0;
    if (isActive(neighbor)) {
      incoming = thermalTransfers[thermalTransfersOffset + 8u * neighbor + (direction + 4u) % 8u];
    }
    change = checkedSum(change, incoming - outgoing, &failed);
  }
  let trial = nextOffset + 4u * index;
  next[trial] = checkedSum(next[trial], checkedDivide(change, getCellArea(index), &failed), &failed);
  flags[flagsOffset + index] = failed;
`;

export const EROSION_VALIDATE_TRIAL_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  let trial = nextOffset + 4u * index;
  let velocityOffset = trialVelocityOffset + 2u * index;
  let usable = isFiniteVector(getTrialFlux(index)) &&
    isFiniteVector(vec4f(next[trial], next[trial + 1u], next[trial + 2u], next[trial + 3u])) &&
    isFiniteValue(trialVelocity[velocityOffset]) && isFiniteValue(trialVelocity[velocityOffset + 1u]);
  flags[flagsOffset + index] |= select(1u, 0u, usable);
`;

export const EROSION_COMMIT_STATE_BODY = /* wgsl */ `
  let account = ledgerOffset + 3u * index;
  if (ledger[account + 2u] == 0.0) { return; }
  let trial = nextOffset + 4u * index;
  bed[bedOffset + index] = next[trial];
  water[waterOffset + index] = next[trial + 1u];
  sediment[sedimentOffset + index] = next[trial + 2u];
  accumulateMaterialProduct(EXPORTED_MATERIAL, next[trial + 3u], getCellArea(index));
`;

export const EROSION_COMMIT_FLOW_BODY = /* wgsl */ `
  if (!isActive(index)) { return; }
  let flux = getTrialFlux(index);
  let pipeOffset = previousFluxOffset + 4u * index;
  previousFlux[pipeOffset] = flux.x;
  previousFlux[pipeOffset + 1u] = flux.y;
  previousFlux[pipeOffset + 2u] = flux.z;
  previousFlux[pipeOffset + 3u] = flux.w;
  let velocityWord = 2u * index;
  velocity[velocityOffset + velocityWord] = trialVelocity[trialVelocityOffset + velocityWord];
  velocity[velocityOffset + velocityWord + 1u] = trialVelocity[trialVelocityOffset + velocityWord + 1u];
`;
