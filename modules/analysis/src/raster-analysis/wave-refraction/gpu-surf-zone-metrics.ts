// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {GET_QUIET_NAN_SEEDED_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../raster-band-utils';
import {
  GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH,
  SURF_ZONE_METRICS_ID,
  SURF_ZONE_METRICS_SLOTS
} from './surf-zone-metrics-parameters';
import {validateWaveRefractionGrid} from './wave-refraction-parameters';

const OPERATION = 'GPUSurfZoneMetrics';

/** Output ports of {@link GPUSurfZoneMetrics}. All views hold one value per cell. */
export type GPUSurfZoneMetricsOutput = {
  /**
   * Root-mean-square height before breaking over the depth-limited height,
   * `unbrokenHeight / sqrt(2) / (breakerIndex * depth)`. One and above is the saturated surf
   * zone. Zero on dry cells.
   */
  saturation: GraphDataView<'float32'>;
  /**
   * Iribarren number `bedSlope / sqrt(height / deepWaterWavelength)` from the local significant
   * height after saturation. Zero on dry cells and where there are no waves.
   */
  iribarren?: GraphDataView<'float32'>;
  /**
   * Angle in radians, 0 to pi/2, between the wave crest and the depth contour. Zero is a crest
   * that reaches breaking along its whole length at once. NaN on dry cells and where the direction
   * or the bed slope is zero.
   */
  peelAngle?: GraphDataView<'float32'>;
  /** One where the depth exceeds `minimumDepth`. */
  validity: GraphDataView<'uint32'>;
};

/** Props of {@link GPUSurfZoneMetrics}. */
export type GPUSurfZoneMetricsProps = {
  /** Contributor and node ID prefix. Defaults to `surf-zone-metrics`. */
  id?: string;
  /** Axis-aligned grid of square cells in metres with columns advancing east. Compile-time. */
  grid: GPURasterMetadata;
  /**
   * Bed elevation in metres, positive up: a packed float32 buffer band with identity calibration.
   * Validity zero or NaN marks a cell without data.
   */
  elevation: GPURasterBand;
  /** Significant height before breaking, one float32 per cell, as `GPUWaveBreaking` publishes it. */
  unbrokenHeight: GraphDataView<'float32'>;
  /** `[column, row]` vectors of wave travel, one float32x2 per cell. Needed for `peelAngle`. */
  direction?: GraphDataView<'float32x2'>;
  /** `GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH` float32 values. Per-frame. */
  parameters: GraphDataView<'float32'>;
  output: GPUSurfZoneMetricsOutput;
};

/**
 * Describes how waves break over a bed: where the sea is saturated, the breaker type through the
 * Iribarren number, and how fast the break point travels along the crest through the peel angle.
 *
 * It reads the unbroken height and direction that `GPUWaveBreaking` publishes. Gradients are
 * central differences over wet neighbours, one-sided beside dry cells and grid edges, so the bed
 * slope is that of the submerged bed.
 *
 * Model limits: the peel angle takes the depth contour as the breaker line, which neglects the
 * variation of wave height along the shore, and it describes one direction of travel. The
 * Iribarren number uses the bed slope of the cell, not a slope averaged over the surf zone. Both
 * follow the roughness of the elevation raster.
 *
 * Compile-time: grid dimensions, the elevation validity port, the presence of `direction` and
 * the optional outputs. Per-frame: everything in `parameters`.
 */
export class GPUSurfZoneMetrics implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<GPUSurfZoneMetricsProps>;
  private readonly elevationValues: GraphDataView<'float32'>;
  private readonly cellCount: number;

  constructor(props: GPUSurfZoneMetricsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'unbrokenHeight',
      'direction',
      'parameters',
      'output'
    ]);
    this.id = captured.id ?? SURF_ZONE_METRICS_ID;
    const {id} = this;
    const grid = snapshotRasterGrid(captured.grid);
    const elevation = snapshotRasterBand(captured.elevation);
    const output = captureConstructionFields(captured.output, [
      'saturation',
      'iribarren',
      'peelAngle',
      'validity'
    ]);
    this.props = Object.freeze({...captured, grid, elevation, output});

    const cellCount = validateRasterGrid(id, grid);
    validateWaveRefractionGrid(id, grid);
    this.cellCount = cellCount;
    validateRequirement(
      id,
      elevation.storage.kind === 'buffer' && elevation.format === 'float32',
      'elevation must be a packed float32 buffer band'
    );
    validateRequirement(
      id,
      (elevation.scale ?? 1) === 1 &&
        (elevation.offset ?? 0) === 0 &&
        elevation.noDataValue === undefined,
      'elevation must have identity calibration and mark no data through validity or NaN'
    );
    const elevationValues = (
      elevation.storage as {kind: 'buffer'; values: GraphDataView<'float32'>}
    ).values;
    validateSinglePackedView(elevationValues, ['float32'], `${id} elevation.storage.values`);
    validateViewLength(id, 'elevation.storage.values', elevationValues, cellCount);
    if (elevation.validity) {
      validateSinglePackedView(elevation.validity, ['uint32'], `${id} elevation.validity`);
      validateViewLength(id, 'elevation.validity', elevation.validity, cellCount);
    }
    this.elevationValues = elevationValues;
    validateSinglePackedView(captured.unbrokenHeight, ['float32'], `${id} unbrokenHeight`);
    validateViewLength(id, 'unbrokenHeight', captured.unbrokenHeight, cellCount);
    if (captured.direction) {
      validateSinglePackedView(captured.direction, ['float32x2'], `${id} direction`);
      validateViewLength(id, 'direction', captured.direction, cellCount);
    }
    validateRequirement(
      id,
      !output.peelAngle || captured.direction !== undefined,
      'output.peelAngle needs direction'
    );
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH} float32 values`
    );
    validateRequirement(
      id,
      output.saturation !== undefined && output.validity !== undefined,
      'output must provide saturation and validity'
    );
    for (const name of ['saturation', 'iribarren', 'peelAngle'] as const) {
      const view = output[name];
      if (!view) continue;
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, cellCount);
    }
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.saturation': output.saturation,
        'output.iribarren': output.iribarren,
        'output.peelAngle': output.peelAngle,
        'output.validity': output.validity
      },
      {
        'elevation.storage.values': elevationValues,
        'elevation.validity': elevation.validity,
        unbrokenHeight: captured.unbrokenHeight,
        direction: captured.direction,
        parameters: captured.parameters
      }
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {output, grid} = props;
    // The direction input, two float32 words per cell, is the largest binding when it is bound.
    const bindsDirection = Boolean(output.peelAngle && props.direction);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      bindsDirection ? 'direction' : 'elevation',
      cellCount * (bindsDirection ? 8 : 4),
      'reduce the grid size'
    );
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      props.unbrokenHeight,
      props.direction,
      output.saturation,
      output.iribarren,
      output.peelAngle,
      output.validity
    ]);
    const parametersBinding: WGSLKernelBinding = {
      name: 'parameters',
      view: props.parameters,
      type: 'f32',
      access: 'read'
    };
    const elevationBinding: WGSLKernelBinding = {
      name: 'elevation',
      view: this.elevationValues,
      type: 'f32',
      access: 'read'
    };
    const unbrokenBinding: WGSLKernelBinding = {
      name: 'unbrokenHeight',
      view: props.unbrokenHeight,
      type: 'f32',
      access: 'read'
    };
    const nodes: GPUCommandNode<Parameters>[] = [];

    const saturationBindings: WGSLKernelBinding[] = [
      parametersBinding,
      elevationBinding,
      unbrokenBinding,
      {name: 'saturation', view: output.saturation, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
    ];
    if (props.elevation.validity) {
      saturationBindings.push({
        name: 'elevationValidity',
        view: props.elevation.validity,
        type: 'u32',
        access: 'read'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-saturation`,
        operation: OPERATION,
        variant: `saturation${props.elevation.validity ? '-validity' : ''}`,
        bindings: saturationBindings,
        invocationCount: cellCount,
        body: /* wgsl */ `
  let bed = elevation[elevationOffset + index];
  var hasElevation = bed > -1.0e30 && bed < 1.0e30;
  ${props.elevation.validity ? 'hasElevation = hasElevation && elevationValidity[elevationValidityOffset + index] != 0u;' : ''}
  let depth = parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.waterLevel}u] - bed;
  let isWet = hasElevation && depth > parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.minimumDepth}u];
  var ratio = 0.0;
  if (isWet) {
    // A NaN height fails the comparison and counts as no waves.
    var unbroken = 0.0;
    let value = unbrokenHeight[unbrokenHeightOffset + index];
    if (value > 0.0 && value < 1.0e30) { unbroken = value; }
    ratio = unbroken * 0.70710678 /
      (parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.breakerIndex}u] * depth);
  }
  validity[validityOffset + index] = select(0u, 1u, isWet);
  saturation[saturationOffset + index] = ratio;`
      })
    );

    if (!output.iribarren && !output.peelAngle) return nodes;
    const shapeBindings: WGSLKernelBinding[] = [
      parametersBinding,
      elevationBinding,
      unbrokenBinding,
      {name: 'validity', view: output.validity, type: 'u32', access: 'read'}
    ];
    if (output.iribarren) {
      shapeBindings.push({
        name: 'iribarren',
        view: output.iribarren,
        type: 'f32',
        access: 'read_write'
      });
    }
    if (output.peelAngle && props.direction) {
      shapeBindings.push(
        {name: 'direction', view: props.direction, type: 'f32', access: 'read'},
        {name: 'peelAngle', view: output.peelAngle, type: 'f32', access: 'read_write'}
      );
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-shape`,
        operation: OPERATION,
        variant: `shape${output.iribarren ? '-iribarren' : ''}${output.peelAngle ? '-peel' : ''}`,
        bindings: shapeBindings,
        invocationCount: cellCount,
        constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height},
        declarations: /* wgsl */ `
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
${GET_QUIET_NAN_SEEDED_WGSL}

// Bed elevation of a wet neighbour in x, and 1 in y where the neighbour is usable.
fn readBed(column: i32, row: i32) -> vec2<f32> {
  if (column < 0 || row < 0 || column >= i32(GRID_WIDTH) || row >= i32(GRID_HEIGHT)) {
    return vec2<f32>(0.0);
  }
  let cell = u32(row) * GRID_WIDTH + u32(column);
  if (validity[validityOffset + cell] == 0u) { return vec2<f32>(0.0); }
  return vec2<f32>(elevation[elevationOffset + cell], 1.0);
}

// Central difference per metre, one-sided where one neighbour is unusable.
fn getDifference(column: i32, row: i32, step: vec2<i32>, center: f32) -> f32 {
  let forward = readBed(column + step.x, row + step.y);
  let backward = readBed(column - step.x, row - step.y);
  let span = forward.y + backward.y;
  if (span == 0.0) { return 0.0; }
  let high = select(center, forward.x, forward.y > 0.0);
  let low = select(center, backward.x, backward.y > 0.0);
  return (high - low) / (span * parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.cellSize}u]);
}`,
        body: /* wgsl */ `
  let column = i32(index % GRID_WIDTH);
  let row = i32(index / GRID_WIDTH);
  let isWet = validity[validityOffset + index] != 0u;
  let bed = elevation[elevationOffset + index];
  var bedGradient = vec2<f32>(0.0);
  if (isWet) {
    bedGradient = vec2<f32>(
      getDifference(column, row, vec2<i32>(1, 0), bed),
      getDifference(column, row, vec2<i32>(0, 1), bed)
    );
  }
  ${
    output.iribarren
      ? /* wgsl */ `var number = 0.0;
  if (isWet) {
    let depth = parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.waterLevel}u] - bed;
    var unbroken = 0.0;
    let value = unbrokenHeight[unbrokenHeightOffset + index];
    if (value > 0.0 && value < 1.0e30) { unbroken = value; }
    let local = min(
      unbroken,
      parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.breakerIndex}u] * depth * 1.41421356
    );
    if (local > 0.0) {
      number = length(bedGradient) /
        sqrt(local / parameters[parametersOffset + ${SURF_ZONE_METRICS_SLOTS.deepWaterWavelength}u]);
    }
  }
  iribarren[iribarrenOffset + index] = number;`
      : ''
  }
  ${
    output.peelAngle
      ? /* wgsl */ `var angle = getQuietNaN(index);
  if (isWet) {
    let travel = vec2<f32>(
      direction[directionOffset + 2u * index],
      direction[directionOffset + 2u * index + 1u]
    );
    let scale = length(bedGradient) * length(travel);
    if (scale > 0.0) {
      angle = acos(min(abs(dot(travel, bedGradient)) / scale, 1.0));
    }
  }
  peelAngle[peelAngleOffset + index] = angle;`
      : ''
  }`
      })
    );
    return nodes;
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
