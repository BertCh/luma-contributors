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
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../raster-band-utils';
import {
  GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS,
  GPU_WAVE_BREAKING_PARAMETER_LENGTH,
  WAVE_BREAKING_FRACTION_EXPONENT,
  WAVE_BREAKING_ID,
  WAVE_BREAKING_SLOTS
} from './wave-breaking-parameters';

const OPERATION = 'GPUWaveBreaking';

/** One wave train entering {@link GPUWaveBreaking}: outputs of one `GPUWaveRefraction`. */
export type GPUWaveBreakingComponent = {
  /** Local energy over boundary energy per cell. */
  energyRatio: GraphDataView<'float32'>;
  /**
   * Mean direction of travel per cell, as `GPUWaveRefraction` writes it: a vector whose length is
   * the directional concentration of the train. Needed from every component when
   * `output.direction` is requested.
   */
  direction?: GraphDataView<'float32x2'>;
};

/** Caller-owned packed row-major raster views of {@link GPUWaveBreaking}. */
export type GPUWaveBreakingOutput = {
  /** Significant height of the combined sea after depth-limited saturation, in metres. */
  significantHeight: GraphDataView<'float32'>;
  /** Fraction of waves breaking, 0 to 1. */
  breakingFraction: GraphDataView<'float32'>;
  /** Significant height of the combined sea before breaking, in metres. */
  unbrokenHeight?: GraphDataView<'float32'>;
  /**
   * Energy-weighted mean direction of travel of the combined sea in grid axes. Its length is the
   * directional concentration, one where all the energy travels one way. Zero on dry cells and
   * without energy.
   */
  direction?: GraphDataView<'float32x2'>;
  /** One on wet cells with elevation, zero elsewhere. */
  validity: GraphDataView<'uint32'>;
};

/** Properties for {@link GPUWaveBreaking}. */
export type GPUWaveBreakingProps = {
  /** Node and resource prefix. Defaults to `'wave-breaking'`. */
  id?: string;
  /** Raster grid; only its width and height are used. */
  grid: GPURasterMetadata;
  /**
   * Bed elevation in metres, positive up, in the datum of `waterLevel`. A packed float32 buffer
   * band with identity calibration; validity and NaN mark cells without data, which are dry.
   */
  elevation: GPURasterBand;
  /** One to four wave trains, in the order of the packed heights. */
  components: readonly GPUWaveBreakingComponent[];
  /** Packed float32 parameters from `getGPUWaveBreakingParameterValues`. */
  parameters: GraphDataView<'float32'>;
  output: GPUWaveBreakingOutput;
};

/**
 * Combines refracted wave trains into one sea state and applies depth-limited breaking.
 *
 * Trains differ in frequency or direction, so their energies add: the unbroken significant height
 * is `sqrt(sum(height_i^2 * energyRatio_i))`. Breaking follows Thornton and Guza (1983): the
 * root-mean-square height `Hrms = Hs / sqrt(2)` cannot exceed `breakerIndex * depth`, and the
 * fraction of waves breaking is `min(1, (Hrms / (breakerIndex * depth))^4)` of the unbroken
 * height.
 *
 * This is a local saturation rule, not an integration of dissipation along the wave path: the
 * height seaward of the saturated zone is not reduced, and there is no wave set-up, no
 * reformation over troughs and no dependence on bed slope.
 *
 * Compile-time: id, grid dimensions, the number of components, which components carry a direction
 * and which optional outputs exist. Per-frame: every view's contents and the parameters buffer
 * (boundary heights, water level, minimum depth, breaker index).
 */
export class GPUWaveBreaking implements GPUCommandNodeProducer {
  readonly id: string;
  /** Command nodes this contributor adds: one per component, the breaking rule, and the direction. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUWaveBreakingProps>;
  private readonly elevationValues: GraphDataView<'float32'>;
  private readonly cellCount: number;

  constructor(props: GPUWaveBreakingProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'components',
      'parameters',
      'output'
    ]);
    this.id = captured.id ?? WAVE_BREAKING_ID;
    const {id} = this;
    const grid = snapshotRasterGrid(captured.grid);
    const elevation = snapshotRasterBand(captured.elevation);
    validateRequirement(
      id,
      Array.isArray(captured.components) &&
        captured.components.length >= 1 &&
        captured.components.length <= GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS,
      `components must contain 1 to ${GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS} wave trains`
    );
    const components = Object.freeze(
      captured.components.map(component =>
        captureConstructionFields(component, ['energyRatio', 'direction'])
      )
    );
    this.estimatedCommandNodeCount = components.length + 1 + (captured.output?.direction ? 1 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    const output = captureConstructionFields(captured.output, [
      'significantHeight',
      'breakingFraction',
      'unbrokenHeight',
      'direction',
      'validity'
    ]);
    this.props = Object.freeze({...captured, grid, elevation, components, output});

    const cellCount = validateRasterGrid(id, grid);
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

    const inputViews: Record<string, GraphDataView | undefined> = {
      'elevation.storage.values': elevationValues,
      'elevation.validity': elevation.validity,
      parameters: captured.parameters
    };
    components.forEach((component, index) => {
      const path = `components[${index}]`;
      validateSinglePackedView(component.energyRatio, ['float32'], `${id} ${path}.energyRatio`);
      validateViewLength(id, `${path}.energyRatio`, component.energyRatio, cellCount);
      inputViews[`${path}.energyRatio`] = component.energyRatio;
      if (component.direction) {
        validateSinglePackedView(component.direction, ['float32x2'], `${id} ${path}.direction`);
        validateViewLength(id, `${path}.direction`, component.direction, cellCount);
        inputViews[`${path}.direction`] = component.direction;
      }
    });
    validateRequirement(
      id,
      !output.direction || components.every(component => component.direction),
      'output.direction needs a direction from every component'
    );

    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_WAVE_BREAKING_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_WAVE_BREAKING_PARAMETER_LENGTH} float32 values`
    );

    validateRequirement(
      id,
      output.significantHeight !== undefined &&
        output.breakingFraction !== undefined &&
        output.validity !== undefined,
      'output must provide significantHeight, breakingFraction and validity'
    );
    for (const name of ['significantHeight', 'breakingFraction', 'unbrokenHeight'] as const) {
      const view = output[name];
      if (!view) continue;
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, cellCount);
    }
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    if (output.direction) {
      validateSinglePackedView(output.direction, ['float32x2'], `${id} output.direction`);
      validateViewLength(id, 'output.direction', output.direction, cellCount);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.significantHeight': output.significantHeight,
        'output.breakingFraction': output.breakingFraction,
        'output.unbrokenHeight': output.unbrokenHeight,
        'output.direction': output.direction,
        'output.validity': output.validity
      },
      inputViews
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {output, components} = props;
    // The direction moment is the largest per-cell scratch: two float32 words per cell.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'moment scratch',
      cellCount * 8,
      'reduce the grid size'
    );
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      ...components.flatMap(component => [component.energyRatio, component.direction]),
      output.significantHeight,
      output.breakingFraction,
      output.unbrokenHeight,
      output.direction,
      output.validity
    ]);
    const energy = createContributorTransientView(
      graph,
      `${id}-internal-energy`,
      'float32',
      cellCount
    );
    const moment = output.direction
      ? createContributorTransientView(graph, `${id}-internal-moment`, 'float32x2', cellCount)
      : undefined;
    const parametersBinding: WGSLKernelBinding = {
      name: 'parameters',
      view: props.parameters,
      type: 'f32',
      access: 'read'
    };
    const nodes: GPUCommandNode<Parameters>[] = [];

    // One accumulation per component keeps every kernel inside the storage-binding limit. The
    // first replaces the scratch, so no reset node is needed and replay starts clean.
    components.forEach((component, index) => {
      const bindings: WGSLKernelBinding[] = [
        parametersBinding,
        {name: 'energyRatio', view: component.energyRatio, type: 'f32', access: 'read'},
        {name: 'energy', view: energy, type: 'f32', access: 'read_write'}
      ];
      if (moment && component.direction) {
        bindings.push(
          {name: 'direction', view: component.direction, type: 'f32', access: 'read'},
          {name: 'moment', view: moment, type: 'f32', access: 'read_write'}
        );
      }
      const previous = index === 0 ? '0.0' : 'energy[energyOffset + index]';
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-accumulate-${index}`,
          operation: OPERATION,
          variant: `accumulate${index === 0 ? '-first' : ''}${moment ? '-direction' : ''}`,
          bindings,
          invocationCount: cellCount,
          constants: {COMPONENT_SLOT: WAVE_BREAKING_SLOTS.heights + index},
          declarations: 'override COMPONENT_SLOT: u32;',
          body: /* wgsl */ `
  let height = parameters[parametersOffset + COMPONENT_SLOT];
  let ratio = energyRatio[energyRatioOffset + index];
  // A NaN ratio fails the comparison and contributes nothing.
  var contribution = 0.0;
  if (ratio > 0.0 && ratio < 1.0e30) { contribution = height * height * ratio; }
  energy[energyOffset + index] = ${previous} + contribution;
  ${
    moment
      ? /* wgsl */ `let unit = vec2<f32>(
    direction[directionOffset + 2u * index],
    direction[directionOffset + 2u * index + 1u]
  );
  let previousMoment = ${
    index === 0
      ? 'vec2<f32>(0.0)'
      : 'vec2<f32>(moment[momentOffset + 2u * index], moment[momentOffset + 2u * index + 1u])'
  };
  // A train without energy here adds nothing, whatever its direction holds.
  var nextMoment = previousMoment;
  if (contribution > 0.0) { nextMoment += contribution * unit; }
  moment[momentOffset + 2u * index] = nextMoment.x;
  moment[momentOffset + 2u * index + 1u] = nextMoment.y;`
      : ''
  }`
        })
      );
    });

    const breakBindings: WGSLKernelBinding[] = [
      parametersBinding,
      {name: 'elevation', view: this.elevationValues, type: 'f32', access: 'read'},
      {name: 'energy', view: energy, type: 'f32', access: 'read'},
      {
        name: 'significantHeight',
        view: output.significantHeight,
        type: 'f32',
        access: 'read_write'
      },
      {name: 'breakingFraction', view: output.breakingFraction, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
    ];
    if (props.elevation.validity) {
      breakBindings.push({
        name: 'elevationValidity',
        view: props.elevation.validity,
        type: 'u32',
        access: 'read'
      });
    }
    if (output.unbrokenHeight) {
      breakBindings.push({
        name: 'unbrokenHeight',
        view: output.unbrokenHeight,
        type: 'f32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-break`,
        operation: OPERATION,
        variant: `break${props.elevation.validity ? '-validity' : ''}${output.unbrokenHeight ? '-unbroken' : ''}`,
        bindings: breakBindings,
        invocationCount: cellCount,
        body: /* wgsl */ `
  let height = elevation[elevationOffset + index];
  var hasElevation = height > -1.0e30 && height < 1.0e30;
  ${props.elevation.validity ? 'hasElevation = hasElevation && elevationValidity[elevationValidityOffset + index] != 0u;' : ''}
  let depth = parameters[parametersOffset + ${WAVE_BREAKING_SLOTS.waterLevel}u] - height;
  let isWet = hasElevation && depth > parameters[parametersOffset + ${WAVE_BREAKING_SLOTS.minimumDepth}u];
  var unbroken = 0.0;
  var broken = 0.0;
  var fraction = 0.0;
  if (isWet) {
    unbroken = sqrt(max(energy[energyOffset + index], 0.0));
    // Root-mean-square height is the significant height over sqrt(2).
    let saturated = parameters[parametersOffset + ${WAVE_BREAKING_SLOTS.breakerIndex}u] * depth;
    let ratio = min(unbroken * 0.70710678 / saturated, 1.0);
    fraction = pow(ratio, ${WAVE_BREAKING_FRACTION_EXPONENT}.0);
    broken = min(unbroken, saturated * 1.41421356);
  }
  validity[validityOffset + index] = select(0u, 1u, isWet);
  significantHeight[significantHeightOffset + index] = broken;
  breakingFraction[breakingFractionOffset + index] = fraction;
  ${output.unbrokenHeight ? 'unbrokenHeight[unbrokenHeightOffset + index] = unbroken;' : ''}`
      })
    );

    if (moment && output.direction) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-direction`,
          operation: OPERATION,
          variant: 'direction',
          bindings: [
            {name: 'moment', view: moment, type: 'f32', access: 'read'},
            {name: 'energy', view: energy, type: 'f32', access: 'read'},
            {name: 'validity', view: output.validity, type: 'u32', access: 'read'},
            {name: 'direction', view: output.direction, type: 'f32', access: 'read_write'}
          ],
          invocationCount: cellCount,
          // The breaking node has already decided which cells are wet.
          body: /* wgsl */ `
  let sum = vec2<f32>(moment[momentOffset + 2u * index], moment[momentOffset + 2u * index + 1u]);
  let total = energy[energyOffset + index];
  var mean = vec2<f32>(0.0);
  if (validity[validityOffset + index] != 0u && total > 0.0) { mean = sum / total; }
  direction[directionOffset + 2u * index] = mean.x;
  direction[directionOffset + 2u * index + 1u] = mean.y;`
        })
      );
    }
    return nodes;
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
