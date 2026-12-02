// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  STREAM_POWER_CONTROLS,
  STREAM_POWER_MAXIMUM_AREA,
  STREAM_POWER_MAXIMUM_ELEVATION,
  STREAM_POWER_MAXIMUM_MERCATOR_EDGE,
  STREAM_POWER_MAXIMUM_SPACING,
  STREAM_POWER_MINIMUM_AREA,
  STREAM_POWER_MINIMUM_SPACING
} from './terrain-stream-power-erosion-parameters';

const RUNTIME_ROUTE_WGSL = /* wgsl */ `
const ROUTE_ABSENT: u32 = 0xfffffffeu;
const ROUTE_INVALID: u32 = 0xfffffffdu;

const LEVEL_FINISHED: u32 = 0u;
const LEVEL_WAITING: u32 = 1u;
const LEVEL_READY: u32 = 2u;
const LEVEL_INVALID: u32 = 3u;`;

export const STREAM_POWER_LEVEL_WGSL = RUNTIME_ROUTE_WGSL;

export function getStreamPowerInitializers(hasMask: boolean): string {
  return /* wgsl */ `${RUNTIME_ROUTE_WGSL}
fn hasElevation(cell: u32) -> bool {
  return ${hasMask ? 'inputMask[inputMaskOffset + cell] != 0u && ' : ''}isFiniteValue(source[sourceOffset + cell]);
}
fn getRoute(cell: u32) -> u32 {
  if (!hasElevation(cell)) { return ROUTE_ABSENT; }
  let elevation = source[sourceOffset + cell];
  let area = drainageArea[drainageAreaOffset + cell];
  if (abs(elevation) > ${getWGSLFloatLiteral(STREAM_POWER_MAXIMUM_ELEVATION)} ||
      !isFiniteValue(area) ||
      area < ${getWGSLFloatLiteral(STREAM_POWER_MINIMUM_AREA)} ||
      area > ${getWGSLFloatLiteral(STREAM_POWER_MAXIMUM_AREA)}) {
    return ROUTE_INVALID;
  }
  let direction = directions[directionsOffset + cell];
  if (direction == 0u) { return GRID_NONE; }
  if (direction > 128u || (direction & (direction - 1u)) != 0u) { return ROUTE_INVALID; }
  let receiver = getD8Neighbor(cell, firstTrailingBit(direction));
  if (receiver == GRID_NONE || !hasElevation(receiver)) { return ROUTE_INVALID; }
  return receiver;
}`;
}

export const STREAM_POWER_INITIALIZE_BODY = /* wgsl */ `
  let receiver = getRoute(index);
  receivers[receiversOffset + index] = receiver;
  levels[levelsOffset + index] = 0u;
  incised[incisedOffset + index] = select(getQuietNaN(), source[sourceOffset + index], receiver == GRID_NONE);
`;

export const STREAM_POWER_FRONTIER_BODY = /* wgsl */ `
  let receiver = receivers[receiversOffset + index];
  let level = levels[levelsOffset + index];
  var frontier = LEVEL_FINISHED;
  if (receiver == ROUTE_INVALID) {
    frontier = LEVEL_INVALID;
  } else if (receiver != ROUTE_ABSENT && level == 0u) {
    frontier = LEVEL_READY;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor != GRID_NONE && receivers[receiversOffset + neighbor] == index &&
          levels[levelsOffset + neighbor] == 0u) {
        frontier = LEVEL_WAITING;
        break;
      }
    }
  }
  flags[flagsOffset + index] = frontier;
`;

export function getStreamPowerSettingsWGSL(cellSizeMode: GPURasterCellSizeMode): string {
  const edgeLimit = cellSizeMode === 'web-mercator' ? STREAM_POWER_MAXIMUM_MERCATOR_EDGE : 90;
  const edges =
    cellSizeMode === 'uniform' ? [] : [2, 3].map(slot => [slot, -edgeLimit, edgeLimit] as const);
  const ranges = [
    ...(cellSizeMode === 'uniform'
      ? [0, 1].map(
          slot => [slot, STREAM_POWER_MINIMUM_SPACING, STREAM_POWER_MAXIMUM_SPACING] as const
        )
      : []),
    ...edges,
    ...Object.values(STREAM_POWER_CONTROLS).map(
      ([slot, , minimum, maximum]) => [slot, minimum, maximum] as const
    )
  ];
  const spacings =
    cellSizeMode === 'uniform'
      ? []
      : [0, 1].map(slot => {
          const value = `settings[settingsOffset + ${slot}u]`;
          return `isFiniteValue(${value}) && ${value} > 0.0`;
        });
  const settingsCheck = [
    ...spacings,
    ...ranges.map(([slot, minimum, maximum]) => {
      const value = `settings[settingsOffset + ${slot}u]`;
      return `isFiniteValue(${value}) && ${value} >= ${getWGSLFloatLiteral(minimum)} && ${value} <= ${getWGSLFloatLiteral(maximum)}`;
    })
  ].join(' &&\n    ');
  const groundSpacingCheck =
    cellSizeMode === 'uniform'
      ? ''
      : /* wgsl */ `
fn hasValidGroundSpacing(row: f32) -> bool {
  let spacing = getGroundCellSizeAtRowCoordinate(row);
  return isFiniteValue(spacing.x) && isFiniteValue(spacing.y) &&
    all(spacing >= vec2f(${getWGSLFloatLiteral(STREAM_POWER_MINIMUM_SPACING)})) &&
    all(spacing <= vec2f(${getWGSLFloatLiteral(STREAM_POWER_MAXIMUM_SPACING)}));
}

fn hasValidGroundSpacingExtrema() -> bool {
  let lastRow = f32(GRID_HEIGHT) - 0.5;
  let firstEdge = settings[settingsOffset + 2u];
  let lastEdge = settings[settingsOffset + 3u];
  if (firstEdge == lastEdge) { return hasValidGroundSpacing(0.5); }
  // Each ground scale is monotone in absolute latitude over the supported range.
  // Bound both the cell centers and the D8 midpoint distances.
  let equator = clamp(f32(GRID_HEIGHT) * firstEdge / (firstEdge - lastEdge), 0.5, lastRow);
  return hasValidGroundSpacing(0.5) && hasValidGroundSpacing(lastRow) &&
    hasValidGroundSpacing(equator);
}`;
  return /* wgsl */ `${groundSpacingCheck}
fn hasValidStreamPowerSettings() -> bool {
  return ${settingsCheck}${groundSpacingCheck ? ' && hasValidGroundSpacingExtrema()' : ''};
}`;
}

const NONLINEAR_BISECTION_ROUNDS = 24;

export const STREAM_POWER_INCISION_WGSL = /* wgsl */ `${COMPENSATED_SUM_WGSL}
fn solveIncision(elevation: f32, receiverElevation: f32, area: f32, distance: f32) -> f32 {
  let timeStep = settings[settingsOffset + ${STREAM_POWER_CONTROLS.timeStep[0]}u];
  let uplift = settings[settingsOffset + ${STREAM_POWER_CONTROLS.upliftRate[0]}u];
  let erodibility = settings[settingsOffset + ${STREAM_POWER_CONTROLS.erodibility[0]}u];
  let areaExponent = settings[settingsOffset + ${STREAM_POWER_CONTROLS.areaExponent[0]}u];
  let slopeExponent = settings[settingsOffset + ${STREAM_POWER_CONTROLS.slopeExponent[0]}u];
  let upliftDepth = timeStep * uplift;
  let liftedBed = addCompensatedValue(vec2f(elevation, 0.0), upliftDepth);
  let drop = getCompensated(addCompensatedValue(liftedBed, -receiverElevation));
  if (timeStep == 0.0 || erodibility == 0.0 || drop <= 0.0) { return liftedBed.x; }

  if (slopeExponent == 1.0) {
    var areaWeight = 1.0;
    if (areaExponent > 0.0) { areaWeight = pow(area, areaExponent); }
    let coefficient = timeStep * erodibility * areaWeight / distance;
    // Preserve the smaller bed or uplift term when opposing heights nearly cancel.
    if (coefficient <= 1.0) {
      let weightedBed = addCompensatedValue(liftedBed, coefficient * receiverElevation);
      return getCompensated(weightedBed) / (1.0 + coefficient);
    }
    // Divide through by a large coefficient to keep products finite.
    let weightedBed = addCompensatedValue(liftedBed / coefficient, receiverElevation);
    return getCompensated(weightedBed) / (1.0 + 1.0 / coefficient);
  }

  // D + dt*K*A^m*(D/distance)^n = drop, for D >= 0.
  // Bracket with the smaller of the two single-term roots. Solve in units of that
  // upper bound so each coefficient lies in [0,1], even if raw slope^n would overflow.
  let logDrop = log2(drop);
  let logDistance = log2(distance);
  let logStrength = log2(timeStep) + log2(erodibility) + areaExponent * log2(area);
  let logIncisionBound = logDistance + (logDrop - logStrength) / slopeExponent;
  let logUpper = min(logDrop, logIncisionBound);
  let upper = select(exp2(logUpper), drop, logDrop <= logIncisionBound);
  let linearWeight = exp2(min(0.0, logUpper - logDrop));
  let incisionWeight = exp2(min(0.0, logStrength - logDrop + slopeExponent * (logUpper - logDistance)));
  var lowerFraction = 0.0;
  var upperFraction = 1.0;
  for (var round = 0u; round < ${NONLINEAR_BISECTION_ROUNDS}u; round++) {
    let midpoint = 0.5 * (lowerFraction + upperFraction);
    let value = linearWeight * midpoint + incisionWeight * pow(midpoint, slopeExponent);
    if (value < 1.0) { lowerFraction = midpoint; }
    else { upperFraction = midpoint; }
  }
  let fraction = 0.5 * (lowerFraction + upperFraction);
  if (logUpper == logDrop && fraction > 0.5) {
    // The solved fraction can round to one even when the incision depth is representable.
    // Evaluate the incision term at the solved slope instead of subtracting nearly equal drops.
    let logSlope = (logUpper - logDistance) + log2(fraction);
    let incisionDepth = exp2(logStrength + slopeExponent * logSlope);
    return getCompensated(addCompensatedValue(liftedBed, -incisionDepth));
  }
  return receiverElevation + upper * fraction;
}`;

export const STREAM_POWER_INCISION_BODY = /* wgsl */ `
  let level = control[controlOffset + 2u];
  if (levels[levelsOffset + index] != level) { return; }
  let receiver = receivers[receiversOffset + index];
  // Only a higher level can supply a receiver elevation. It is written in an earlier
  // dispatch, and it remains NaN if its own path could not reach a scheduled outlet.
  if (receiver == GRID_NONE || levels[levelsOffset + receiver] <= level) { return; }
  let receiverElevation = incised[incisedOffset + receiver];
  if (!isFiniteValue(receiverElevation)) { return; }
  let direction = firstTrailingBit(directions[directionsOffset + index]);
  incised[incisedOffset + index] = solveIncision(
    source[sourceOffset + index], receiverElevation, drainageArea[drainageAreaOffset + index],
    getD8Distance(direction, index / GRID_WIDTH)
  );
`;

export const STREAM_POWER_BED_WGSL = /* wgsl */ `${RUNTIME_ROUTE_WGSL}
fn getBed(cell: u32) -> f32 {
  let advanced = incised[incisedOffset + cell];
  return select(source[sourceOffset + cell], advanced, isFiniteValue(advanced));
}
fn getCellArea(cell: u32) -> f32 {
  let spacing = getGroundCellSizeAtRowCoordinate(f32(cell / GRID_WIDTH) + 0.5);
  return spacing.x * spacing.y;
}`;

export const STREAM_POWER_TRANSFER_BODY = /* wgsl */ `
  let relaxation = settings[settingsOffset + ${STREAM_POWER_CONTROLS.thermalRelaxation[0]}u];
  let state = control[controlOffset + 1u];
  let transportEnabled = state == LEVEL_READY || state == LEVEL_FINISHED;
  let center = getBed(index);
  let talus = tan(radians(settings[settingsOffset + ${STREAM_POWER_CONTROLS.talusAngle[0]}u]));
  for (var direction = 0u; direction < 8u; direction++) {
    var volume = 0.0;
    if (transportEnabled && relaxation > 0.0 && receivers[receiversOffset + index] != ROUTE_ABSENT) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor != GRID_NONE && receivers[receiversOffset + neighbor] != ROUTE_ABSENT) {
        let excess = center - getBed(neighbor) - talus * getD8Distance(direction, index / GRID_WIDTH);
        // Split relaxation over twice the stencil degree for simultaneous incoming/outgoing moves.
        volume = max(excess, 0.0) * (relaxation / 16.0) * min(getCellArea(index), getCellArea(neighbor));
      }
    }
    transfers[transfersOffset + 8u * index + direction] = volume;
  }`;

export const STREAM_POWER_GATHER_BODY = /* wgsl */ `
  if (receivers[receiversOffset + index] == ROUTE_ABSENT) {
    result[resultOffset + index] = getQuietNaN();
    resultValidity[resultValidityOffset + index] = 0u;
    return;
  }
  var volume = vec2f(0.0);
  for (var direction = 0u; direction < 8u; direction++) {
    let outgoing = transfers[transfersOffset + 8u * index + direction];
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor != GRID_NONE) {
      let reciprocal = (direction + 4u) % 8u;
      // At most one direction along this edge has positive excess.
      let incoming = transfers[transfersOffset + 8u * neighbor + reciprocal];
      addCompensated(&volume, incoming - outgoing);
    }
  }
  let netVolume = getCompensated(volume);
  var elevation = getBed(index);
  if (netVolume != 0.0) { elevation = elevation + netVolume / getCellArea(index); }
  result[resultOffset + index] = elevation;
  resultValidity[resultValidityOffset + index] = 1u;`;
