// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_RASTER_D8_DIRECTIONS,
  getRasterGridWGSL
} from '../../raster-analysis/cost-distance/raster-grid-utils';
import {EXPONENTIAL_GRADE_PENALTY_WGSL} from '../../raster-analysis/cost-distance/walking-model-wgsl';
import type {RasterBufferBandSource} from '../../raster-analysis/raster-band-utils';
import type {GPUTerrainTraversabilityCostProps} from './gpu-terrain-traversability-cost';
import {
  GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT,
  TRAVERSABILITY_PARAMETER_SLOTS
} from './traversability-cost-parameters';

/** Direction stack order, each pair [column offset, row offset] in the input raster. */
export const GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS = Object.freeze(
  GPU_RASTER_D8_DIRECTIONS.map(({columnOffset, rowOffset}) =>
    Object.freeze([columnOffset, rowOffset] as const)
  )
);

const OPERATION = 'GPUTerrainTraversabilityCost';
export const TRAVERSABILITY_STATUS_FIELDS = ['invalidCount', 'approximation'] as const;

/** Creates one cell-classification pass, one edge-publication pass and an optional status pass. */
export function createTraversabilityCostNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Pick<
    GPUTerrainTraversabilityCostProps,
    'grid' | 'parameters' | 'output' | 'cellSizeMode' | 'elevation'
  > & {id: string},
  windowRadius: number,
  elevation: RasterBufferBandSource<Parameters>,
  surfaceClasses: RasterBufferBandSource<Parameters> | undefined
): GPUCommandNode<Parameters>[] {
  const {id, grid, parameters, output} = props;
  const {width, height} = grid;
  const count = width * height;
  const logFactors = createTransientView(graph, `${id}-log-factors`, 'float32', count);
  const elevationFormat = elevation.band.format;
  const elevationType =
    elevationFormat === 'float32' ? 'f32' : elevationFormat === 'uint32' ? 'u32' : 'i32';
  const elevationValues: WGSLKernelBinding = {
    name: 'elevationValues',
    view: elevation.band.storage.values,
    type: elevationType,
    access: 'read'
  };
  const settings: WGSLKernelBinding = {
    name: 'settings',
    view: parameters,
    type: 'f32',
    access: 'read'
  };
  const classBindings: WGSLKernelBinding[] = surfaceClasses
    ? [
        {
          name: 'surfaceValues',
          view: surfaceClasses.band.storage.values,
          type: 'u32',
          access: 'read'
        },
        {
          name: 'surfaceValidity',
          view: surfaceClasses.band.validity!,
          type: 'u32',
          access: 'read'
        }
      ]
    : [];
  const cellSizeMode = props.cellSizeMode ?? 'uniform';
  const slots = TRAVERSABILITY_PARAMETER_SLOTS;
  const setting = (slot: number) => `settings[settingsOffset + ${slot}u]`;
  const geographic = cellSizeMode === 'geographic';
  const parameterWGSL = /* wgsl */ `
fn validLimit(value: f32) -> bool {
  return isFiniteValue(value) && (value == -1.0 || value >= 0.0);
}
fn parametersValid() -> bool {
  let columnSize = ${setting(slots.cellSizeIndex)};
  let rowSize = ${setting(slots.cellSizeIndex + 1)};
  let basePace = ${setting(slots.basePace)};
  let sensitivity = ${setting(slots.gradeSensitivity)};
  let roughnessWeight = ${setting(slots.roughnessWeight)};
  ${
    cellSizeMode === 'uniform'
      ? ''
      : `
  let firstEdge = ${setting(slots.northEdgeIndex)};
  let lastEdge = ${setting(slots.northEdgeIndex + 1)};
  // A short grid can round both edges to the same float32 latitude. Spacing is validated separately.
  if (!isFiniteValue(firstEdge) || !isFiniteValue(lastEdge)${geographic ? ' || abs(firstEdge) > 90.0 || abs(lastEdge) > 90.0' : ''}) {
    return false;
  }`
  }
  return isFiniteValue(columnSize) && columnSize > 0.0 &&
    isFiniteValue(rowSize) && rowSize > 0.0 &&
    isFiniteValue(basePace) && basePace > 0.0 &&
    isFiniteValue(sensitivity) && sensitivity >= 0.0 &&
    isFiniteValue(${setting(slots.preferredGrade)}) &&
    isFiniteValue(roughnessWeight) && roughnessWeight >= 0.0 &&
    validLimit(${setting(slots.maximumSlope)}) &&
    validLimit(${setting(slots.maximumStepHeight)});
}`;
  const gridWGSL = getRasterGridWGSL({width, height, cellSizeMode});
  const scale = Math.fround(props.elevation.scale ?? 1);
  const elevationScale = getWGSLFloatLiteral(scale);
  const floatElevationRise =
    scale === 0 ? '0.0' : scale === 1 ? 'second - first' : `(second - first) * ${elevationScale}`;
  const getElevationRank = (value: string) =>
    elevationType === 'u32' ? value : `(bitcast<u32>(${value}) ^ 0x80000000u)`;
  const movementWGSL = /* wgsl */ `
const CELL_COUNT: u32 = ${count}u;
${EXPONENTIAL_GRADE_PENALTY_WGSL}

fn getElevationRise(first: ${elevationType}, second: ${elevationType}) -> f32 {
  ${
    elevationType === 'f32'
      ? `return ${floatElevationRise};`
      : `
  // Subtract native integer codes before conversion. Signed ranks preserve order across zero.
  let firstRank = ${getElevationRank('first')};
  let secondRank = ${getElevationRank('second')};
  if (secondRank >= firstRank) { return f32(secondRank - firstRank) * ${elevationScale}; }
  return -f32(firstRank - secondRank) * ${elevationScale};
  `
  }
}
fn exceedsLimit(value: f32, limit: f32) -> bool {
  return limit >= 0.0 && value > limit;
}
fn getLogPace(grade: f32) -> f32 {
  let base = log(${setting(slots.basePace)});
  let sensitivity = ${setting(slots.gradeSensitivity)};
  if (sensitivity == 0.0) { return base; }
  return base + getExponentialGradePenalty(grade, sensitivity, ${setting(slots.preferredGrade)});
}
// Factor out the larger exponent before taking the arithmetic mean in cost space.
fn getLogMean(first: f32, second: f32) -> f32 {
  let upper = max(first, second);
  return upper + log(0.5 + 0.5 * exp(min(first, second) - upper));
}`;

  const classify = createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation: OPERATION,
    variant: 'cell-cost',
    invocationCount: count,
    bindings: [
      elevationValues,
      {
        name: 'elevationValidity',
        view: elevation.band.validity!,
        type: 'u32',
        access: 'read'
      },
      settings,
      ...classBindings,
      {name: 'isotropicCost', view: output.isotropicCost, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'logFactors', view: logFactors, type: 'f32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${gridWGSL}
${parameterWGSL}
${movementWGSL}
const WINDOW_RADIUS: i32 = ${windowRadius};

struct TerrainCell {
  elevation: ${elevationType},
  valid: bool,
}

fn readElevation(position: vec2<i32>) -> TerrainCell {
  if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) {
    return TerrainCell(${elevationType}(0), false);
  }
  let index = u32(position.y) * GRID_WIDTH + u32(position.x);
  let value = elevationValues[elevationValuesOffset + index];
  let valid = elevationValidity[elevationValidityOffset + index] != 0u${elevationType === 'f32' ? ' && isFiniteValue(value)' : ''};
  return TerrainCell(value, valid);
}

fn getAxisRise(position: vec2<i32>, direction: vec2<i32>, center: ${elevationType}) -> f32 {
  let forward = readElevation(position + direction);
  let backward = readElevation(position - direction);
  if (forward.valid && backward.valid) { return 0.5 * getElevationRise(backward.elevation, forward.elevation); }
  if (forward.valid) { return getElevationRise(center, forward.elevation); }
  if (backward.valid) { return getElevationRise(backward.elevation, center); }
  return 0.0;
}

fn getClassMultiplier(index: u32) -> f32 {
  ${
    surfaceClasses
      ? `let classIndex = surfaceValues[surfaceValuesOffset + index];
  if (surfaceValidity[surfaceValidityOffset + index] == 0u ||
      classIndex >= ${GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT}u) {
    return 0.0;
  }
  return settings[settingsOffset + ${slots.surfaceClasses}u + classIndex];`
      : 'return 1.0;'
  }
}

fn getWindowFactor(position: vec2<i32>, center: ${elevationType}, axisRise: vec2<f32>) -> f32 {
  let stepLimit = ${setting(slots.maximumStepHeight)};
  let roughnessWeight = ${setting(slots.roughnessWeight)};
  if (stepLimit < 0.0 && roughnessWeight == 0.0) { return 1.0; }

  var squaredResiduals = 0.0;
  var sampleCount = 0u;
  for (var rowOffset = -WINDOW_RADIUS; rowOffset <= WINDOW_RADIUS; rowOffset++) {
    for (var columnOffset = -WINDOW_RADIUS; columnOffset <= WINDOW_RADIUS; columnOffset++) {
      let pixelOffset = vec2<i32>(columnOffset, rowOffset);
      let pixel = readElevation(position + pixelOffset);
      if (!pixel.valid) { continue; }
      if (roughnessWeight > 0.0) {
        let residual = getElevationRise(center, pixel.elevation) - dot(axisRise, vec2<f32>(pixelOffset));
        squaredResiduals += residual * residual;
        sampleCount++;
      }
      if (stepLimit >= 0.0) {
        // The first four offsets cover each undirected adjacent pair exactly once.
        for (var directionIndex = 0u; directionIndex < 4u; directionIndex++) {
          let nextOffset = pixelOffset + vec2<i32>(getD8ColumnOffset(directionIndex), getD8RowOffset(directionIndex));
          if (any(abs(nextOffset) > vec2<i32>(WINDOW_RADIUS))) { continue; }
          let neighbor = readElevation(position + nextOffset);
          if (neighbor.valid && abs(getElevationRise(pixel.elevation, neighbor.elevation)) > stepLimit) {
            return 0.0;
          }
        }
      }
    }
  }
  if (sampleCount == 0u) { return 1.0; }
  if (!isFiniteValue(squaredResiduals)) { return getQuietNaN(); }
  return 1.0 + roughnessWeight * sqrt(squaredResiduals / f32(sampleCount));
}

// Returns seconds per metre and a log endpoint factor. The two can fail independently.
fn evaluateCell(index: u32) -> vec2<f32> {
  let position = vec2<i32>(i32(index % GRID_WIDTH), i32(index / GRID_WIDTH));
  let center = readElevation(position);
  let classMultiplier = getClassMultiplier(index);
  let groundCellSize = getGroundCellSizeAtRowCoordinate(f32(position.y) + 0.5);
  let blocked = vec2<f32>(getQuietNaN());
  if (!center.valid || !isFiniteValue(classMultiplier) || classMultiplier <= 0.0 ||
      !isFiniteValue(groundCellSize.x) || !isFiniteValue(groundCellSize.y) ||
      groundCellSize.x <= 0.0 || groundCellSize.y <= 0.0) { return blocked; }
  let axisRise = vec2<f32>(
    getAxisRise(position, vec2<i32>(1, 0), center.elevation),
    getAxisRise(position, vec2<i32>(0, 1), center.elevation)
  );
  let grade = length(axisRise / groundCellSize);
  if (!isFiniteValue(grade) || exceedsLimit(grade, ${setting(slots.maximumSlope)})) {
    return blocked;
  }
  let windowFactor = getWindowFactor(position, center.elevation, axisRise);
  if (!isFiniteValue(windowFactor) || windowFactor <= 0.0) { return blocked; }
  let logFactor = log(classMultiplier) + log(windowFactor);
  let logCost = logFactor + getLogMean(getLogPace(grade), getLogPace(-grade));
  return vec2<f32>(exp(logCost), logFactor);
}`,
    body: /* wgsl */ `
  var result = vec2<f32>(getQuietNaN());
  if (parametersValid()) { result = evaluateCell(index); }
  let usable = isFiniteValue(result.x) && result.x > 0.0;
  isotropicCost[isotropicCostOffset + index] = select(getQuietNaN(), result.x, usable);
  validity[validityOffset + index] = u32(usable);
  logFactors[logFactorsOffset + index] = result.y;`
  });
  const publishEdges = createWGSLKernelNode(graph, {
    id: `${id}-edges`,
    operation: OPERATION,
    variant: 'directed-edges',
    invocationCount: count,
    bindings: [
      elevationValues,
      settings,
      {name: 'logFactors', view: logFactors, type: 'f32', access: 'read'},
      {name: 'directionalCosts', view: output.directionalCosts, type: 'f32', access: 'read_write'},
      {name: 'impassableMask', view: output.impassableMask, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${gridWGSL}
${movementWGSL}
fn getDirectedCost(index: u32, direction: u32, logFactor: f32, barrier: f32) -> f32 {
  let neighbor = getD8Neighbor(index, direction);
  if (!isFiniteValue(logFactor) || neighbor == GRID_NONE) { return barrier; }
  let neighborLogFactor = logFactors[logFactorsOffset + neighbor];
  if (!isFiniteValue(neighborLogFactor)) { return barrier; }

  let distance = getD8Distance(direction, index / GRID_WIDTH);
  let rise = getElevationRise(
    elevationValues[elevationValuesOffset + index],
    elevationValues[elevationValuesOffset + neighbor]
  );
  if (!isFiniteValue(distance) || distance <= 0.0 || !isFiniteValue(rise)) { return barrier; }
  let grade = rise / distance;
  if (!isFiniteValue(grade) || exceedsLimit(abs(grade), ${setting(slots.maximumSlope)}) ||
      exceedsLimit(abs(rise), ${setting(slots.maximumStepHeight)})) { return barrier; }

  let logCost = getLogMean(logFactor, neighborLogFactor) + log(distance) + getLogPace(grade);
  let cost = exp(logCost);
  return select(barrier, cost, isFiniteValue(cost) && cost > 0.0);
}`,
    body: /* wgsl */ `
  let logFactor = logFactors[logFactorsOffset + index];
  let barrier = getInfinity();
  impassableMask[impassableMaskOffset + index] = u32(!isFiniteValue(logFactor));
  for (var directionIndex = 0u; directionIndex < ${GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS.length}u; directionIndex++) {
    directionalCosts[directionalCostsOffset + directionIndex * CELL_COUNT + index] =
      getDirectedCost(index, directionIndex, logFactor, barrier);
  }`
  });
  const nodes = [classify, publishEdges];
  const status = output.status;
  const statusBindings = TRAVERSABILITY_STATUS_FIELDS.flatMap(name => {
    const view = status?.[name];
    return view ? [{name, view, type: 'u32' as const, access: 'read_write' as const}] : [];
  });
  if (statusBindings.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-status`,
        operation: OPERATION,
        variant: 'parameter-status',
        invocationCount: 1,
        bindings: [settings, ...statusBindings],
        declarations: `${IS_FINITE_VALUE_WGSL}\n${parameterWGSL}`,
        body: `let valid = parametersValid();
${status?.invalidCount ? 'invalidCount[invalidCountOffset] = u32(!valid);' : ''}
${status?.approximation ? 'approximation[approximationOffset] = u32(valid);' : ''}`
      })
    );
  }
  return nodes;
}
