// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  createTransientView,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUWaveEquation2DProps} from './gpu-wave-equation-2d';
import {captureWaveConstructionFields, captureWaveDomain} from './wave-construction-snapshot';
import {WAVE_EQUATION_PARAMETER_LENGTH} from './wave-equation-cpu';
import {
  validateWaveGrid,
  validateWaveSubmissionSteps,
  WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
  WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT
} from './wave-equation-grid';

/** Validated command shape and bound buffers shared by both dimensions. */
export type WaveContributorPlan = ReturnType<typeof prepareWaveContributor>;

/** Snapshots compile-time props and validates layouts before allocating resources. */
export function prepareWaveContributor(inputProps: GPUWaveEquation2DProps, dimensions: 1 | 2) {
  const captured = captureWaveConstructionFields(inputProps, [
    'id',
    'grid',
    'simulation',
    'stepCount',
    'absorbingLayerCells',
    'parameters',
    'mask',
    'initialState',
    'output'
  ]);
  const {grid, simulation} = captureWaveDomain(captured.grid, captured.simulation);
  const {
    id = `wave-equation-${dimensions}d`,
    absorbingLayerCells = WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
    parameters,
    mask,
    stepCount
  } = captured;
  const output = captureWaveConstructionFields(captured.output, ['current', 'previous']);
  const initialState =
    captured.initialState &&
    captureWaveConstructionFields(captured.initialState, ['current', 'previous']);
  validateRequirement(
    id,
    grid.dimensions === dimensions,
    `grid.dimensions must equal ${dimensions}`
  );
  const coefficients = validateWaveGrid(id, grid, simulation, absorbingLayerCells);
  const {cellCount} = coefficients;
  validateWaveSubmissionSteps(id, stepCount);
  const {stiffness} = simulation;

  validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
  validateCapacity(id, 'parameters.length', parameters.length, WAVE_EQUATION_PARAMETER_LENGTH);
  const levels = {
    'output.current': output.current,
    'output.previous': output.previous,
    ...(initialState && {
      'initialState.current': initialState.current,
      'initialState.previous': initialState.previous
    })
  };
  for (const [name, view] of Object.entries(levels)) {
    validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
    validateViewLength(id, name, view, cellCount);
  }
  if (mask !== undefined) {
    validateSinglePackedView(mask, ['uint32'], `${id} mask`, id);
    validateViewLength(id, 'mask', mask, cellCount);
  }
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.current': output.current, 'output.previous': output.previous},
    {
      parameters,
      mask,
      'initialState.current': initialState?.current,
      'initialState.previous': initialState?.previous
    }
  );
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.current': output.current},
    {'output.previous': output.previous}
  );

  const estimatedCommandNodeCount =
    Number(Boolean(initialState)) + 1 + stepCount * (stiffness > 0 ? 2 : 1);
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    grid,
    simulation,
    absorbingLayerCells,
    stepCount,
    parameters,
    mask,
    initialState,
    output,
    levels,
    ...coefficients,
    estimatedCommandNodeCount
  };
}

function bindFloat(
  name: string,
  view: GraphDataView<'float32'>,
  access: WGSLKernelBinding['access']
): WGSLKernelBinding {
  return {name, view, type: 'f32', access};
}

function createWaveLaplacianView<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number
): GraphDataView<'float32'> {
  const base = `${id}-internal-laplacian`;
  for (let suffix = 0; ; suffix++) {
    const resourceId = suffix === 0 ? base : `${base}-${suffix}`;
    try {
      return createTransientView(graph, resourceId, 'float32', cellCount);
    } catch (error) {
      if (
        !(
          error instanceof Error &&
          error.message === `GPUCommandGraph resource id "${resourceId}" is already in use`
        )
      ) {
        throw error;
      }
    }
  }
}

function getWaveStencilWGSL(
  name: 'field' | 'laplacian',
  vertical: boolean,
  fixed: boolean
): string {
  const ghostValue = fixed ? '0.0' : 'centre';
  return /* wgsl */ `
fn read_${name}(index: u32, valid: bool, centre: f32) -> f32 {
  if (!valid || !isActive(index)) {
    return ${ghostValue};
  }
  return ${name}[${name}Offset + index]${name === 'laplacian' ? ' * INVERSE_CELL_SIZE_SQUARED' : ''};
}
fn stencil_${name}(index: u32, x: u32, y: u32, centre: f32) -> f32 {
  let left = read_${name}(index - 1u, x > 0u, centre) - centre;
  let right = read_${name}(index + 1u, x + 1u < WIDTH, centre) - centre;
  ${
    vertical
      ? `
  let top = read_${name}(index - WIDTH, y > 0u, centre) - centre;
  let bottom = read_${name}(index + WIDTH, y + 1u < HEIGHT, centre) - centre;
  return (left + right) + (top + bottom);
  `
      : 'return left + right;'
  }
}
`;
}

/** Declares the optional copy, once-per-submission strike, and ping-pong time steps. */
export function createWaveEquationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: WaveContributorPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    simulation,
    stepCount,
    absorbingLayerCells,
    parameters,
    mask,
    initialState,
    output
  } = plan;
  const {cellCount, levels, waveFactor, stiffnessFactor, inverseCellSizeSquared} = plan;
  const stiff = simulation.stiffness > 0;
  const bindings = {...levels, parameters, mask};
  validateGraphViewsBelongToGraph(id, graph, Object.values(bindings));
  const bytesPerCell = Float32Array.BYTES_PER_ELEMENT;
  const bindingHint = 'use a view or grid that fits the device storage binding limit';
  for (const [name, view] of Object.entries(bindings)) {
    if (view) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        (view.length + getViewElementOffset(view)) * bytesPerCell,
        bindingHint
      );
    }
  }
  if (stiff) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'Laplacian scratch',
      cellCount * bytesPerCell,
      bindingHint
    );
  }

  const {dimensions, cellCountX, cellCountY, timeStep} = grid;
  const operation = dimensions === 1 ? 'GPUWaveEquation1D' : 'GPUWaveEquation2D';
  const vertical = dimensions === 2;
  const fixed = simulation.boundary === 'fixed';
  const absorbing = simulation.boundary === 'absorbing';
  const nodes: GPUCommandNode<Parameters>[] = [];
  const nodeShape = {operation, invocationCount: cellCount};
  const maskBindings: WGSLKernelBinding[] = mask
    ? [{name: 'mask', type: 'u32', access: 'read', view: mask}]
    : [];
  const gridWGSL = /* wgsl */ `
const WIDTH: u32 = ${cellCountX}u;
const HEIGHT: u32 = ${cellCountY}u;
fn isActive(index: u32) -> bool {
  ${mask ? 'return mask[maskOffset + index] != 0u;' : 'return true;'}
}
`;
  const fieldStencil = getWaveStencilWGSL('field', vertical, fixed);
  // Keep the raw stencil in scratch so the tensile term needs no second field stencil.
  // Scale each sample before taking differences, including the free-boundary centre.
  const updateStencil = stiff
    ? `const INVERSE_CELL_SIZE_SQUARED: f32 = ${inverseCellSizeSquared};\n${getWaveStencilWGSL('laplacian', vertical, fixed)}`
    : fieldStencil;
  const gridCoordinates = 'let x = index % WIDTH; let y = index / WIDTH;';
  if (initialState) {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...nodeShape,
        id: `${id}-initialize`,
        bindings: [
          bindFloat('initialCurrent', initialState.current, 'read'),
          bindFloat('initialPrevious', initialState.previous, 'read'),
          bindFloat('currentField', output.current, 'read_write'),
          bindFloat('previousField', output.previous, 'read_write')
        ],
        body: /* wgsl */ `
currentField[currentFieldOffset + index] = initialCurrent[initialCurrentOffset + index];
previousField[previousFieldOffset + index] = initialPrevious[initialPreviousOffset + index];
`
      })
    );
  }
  const parameterBinding = bindFloat('settings', parameters, 'read');
  nodes.push(
    createWGSLKernelNode(graph, {
      ...nodeShape,
      id: `${id}-strike`,
      bindings: [
        bindFloat('field', output.current, 'read_write'),
        parameterBinding,
        ...maskBindings
      ],
      declarations: gridWGSL,
      body: /* wgsl */ `
let amplitude = settings[settingsOffset + 4u];
if (amplitude == 0.0 || !isActive(index)) { return; }
${gridCoordinates}
let radius = settings[settingsOffset + 3u];
let horizontal = (f32(x) - settings[settingsOffset + 1u]) / radius;
let vertical = ${vertical ? '(f32(y) - settings[settingsOffset + 2u]) / radius' : '0.0'};
let distanceSquared = horizontal * horizontal + vertical * vertical;
if (distanceSquared < 1.0) {
  let weight = 0.5 * (1.0 + cos(3.141592653589793 * sqrt(distanceSquared)));
  field[fieldOffset + index] += amplitude * weight;
}
`
    })
  );

  const laplacian = stiff ? createWaveLaplacianView(graph, id, cellCount) : undefined;
  const updateWGSL = /* wgsl */ `
${gridWGSL}
${updateStencil}
const STEP_SECONDS: f32 = ${timeStep};
const WAVE_FACTOR: f32 = ${waveFactor};
const STIFFNESS_FACTOR: f32 = ${stiffnessFactor};
`;
  const updateBody = /* wgsl */ `
if (!isActive(index)) {
  nextField[nextFieldOffset + index] = 0.0;
  return;
}
${gridCoordinates}
let centre = field[fieldOffset + index];
let stencil = ${stiff ? 'laplacian[laplacianOffset + index]' : 'stencil_field(index, x, y, centre)'};
var force = WAVE_FACTOR * stencil;
${
  stiff
    ? `
let centreLaplacian = stencil * INVERSE_CELL_SIZE_SQUARED;
force -= STIFFNESS_FACTOR * stencil_laplacian(index, x, y, centreLaplacian);
`
    : ''
}
var damping = max(0.0, settings[settingsOffset]) * STEP_SECONDS;
${
  absorbing
    ? `
let xDistance = min(x, WIDTH - 1u - x);
let edgeDistance = ${vertical ? 'min(xDistance, min(y, HEIGHT - 1u - y))' : 'xDistance'};
let fraction = max(0.0, 1.0 - f32(edgeDistance) / ${absorbingLayerCells}.0);
damping += ${WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT} * fraction * fraction;
`
    : ''
}
let inverse = 1.0 / (1.0 + damping);
let velocityFactor = 2.0 * inverse - 1.0;
let last = nextField[nextFieldOffset + index];
nextField[nextFieldOffset + index] = centre + velocityFactor * (centre - last) + inverse * force;
`;
  for (let step = 0; step < stepCount; step++) {
    const [current, previous] =
      step % 2 === 0 ? [output.current, output.previous] : [output.previous, output.current];
    const field = bindFloat('field', current, 'read');
    if (laplacian) {
      nodes.push(
        createWGSLKernelNode(graph, {
          ...nodeShape,
          id: `${id}-laplacian-${step}`,
          bindings: [field, bindFloat('laplacian', laplacian, 'read_write'), ...maskBindings],
          declarations: `${gridWGSL}\n${fieldStencil}`,
          body: /* wgsl */ `
if (!isActive(index)) {
  laplacian[laplacianOffset + index] = 0.0;
  return;
}
${gridCoordinates}
let centre = field[fieldOffset + index];
laplacian[laplacianOffset + index] = stencil_field(index, x, y, centre);
`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        ...nodeShape,
        id: `${id}-step-${step}`,
        bindings: [
          field,
          bindFloat('nextField', previous, 'read_write'),
          parameterBinding,
          ...maskBindings,
          ...(laplacian ? [bindFloat('laplacian', laplacian, 'read')] : [])
        ],
        declarations: updateWGSL,
        body: updateBody
      })
    );
  }
  return nodes;
}
