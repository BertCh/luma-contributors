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
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureWaveConstructionFields} from './wave-construction-snapshot';
import {
  validateWaveGrid3D,
  validateWaveSponge3D,
  WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT,
  WAVE_EQUATION_3D_PARAMETER_LENGTH
} from './wave-equation-3d-grid';
import {WAVE_CELL_SOLID, type WaveGrid3DDescriptor} from './wave-equation-3d-types';
import {
  validateWaveSubmissionSteps,
  WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT
} from './wave-equation-grid';

/** Packs damping in s⁻¹ and dimensionless face admittances into the eight-float frame layout. */
export {
  getWaveEquation3DParameterValues,
  WAVE_EQUATION_3D_PARAMETER_LENGTH
} from './wave-equation-3d-grid';

const FACES = [
  {outside: 'x == 0u', offset: '- 1u', flag: 1},
  {outside: 'x + 1u == WIDTH', offset: '+ 1u', flag: 2},
  {outside: 'y == 0u', offset: '- WIDTH', flag: 4},
  {outside: 'y + 1u == HEIGHT', offset: '+ WIDTH', flag: 8},
  {outside: 'z == 0u', offset: '- PLANE_SIZE', flag: 16},
  {outside: 'z + 1u == DEPTH', offset: '+ PLANE_SIZE', flag: 32}
] as const;

/** Distinct caller-owned packed float32 pressure levels, in Pa, with x fastest. */
export type GPUWaveEquation3DOutput = {
  /** Newest pressure after an even-step submission. */
  current: GraphDataView<'float32'>;
  /** Pressure one step earlier. */
  previous: GraphDataView<'float32'>;
};

/** Construction settings and bound per-frame storage for a 3D acoustic wave submission. */
export type GPUWaveEquation3DProps = {
  /** Unique prefix for graph commands and internal resources. Defaults to 'wave-equation-3d'. */
  id?: string;
  /** Cubic-cell grid with lengths in metres, wave speed in m/s and time step in seconds. */
  grid: WaveGrid3DDescriptor;
  /** Even time steps per submission, from 2 through WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION. */
  stepCount: number;
  /** Compile-time edge sponge thickness in cells. Defaults to zero. */
  absorbingLayerCells?: number;
  /**
   * At least eight floats per frame: [damping in s⁻¹, six normalized face admittances, 0].
   * Upload finite, nonnegative values using getWaveEquation3DParameterValues with grid.timeStep.
   */
  parameters: GraphDataView<'float32'>;
  /** Packed material index per cell, zero for solid. Omit for a uniform air material of index 1. */
  cellMaterials?: GraphDataView<'uint32'>;
  /**
   * Finite, nonnegative normalized admittances by material index. Missing indices are rigid.
   * Use getWaveEquation3DMaterialAdmittanceValues to validate CPU-side uploads.
   */
  materialAdmittances: GraphDataView<'float32'>;
  /** Optional unique source indices (duplicates are undefined) and step-major source terms in Pa. */
  sources?: {cells: GraphDataView<'uint32'>; values: GraphDataView<'float32'>};
  /** Optional receiver indices and output in Pa, sampled before each step and packed step-major. */
  receivers?: {cells: GraphDataView<'uint32'>; samples: GraphDataView<'float32'>};
  /** Optional starting levels copied each submission. */
  initialState?: GPUWaveEquation3DOutput;
  /** Mutable consecutive levels. Omit initialState to continue from them in place. */
  output: GPUWaveEquation3DOutput;
};

/**
 * Cell-centred seven-point finite-volume leapfrog, using the wall and loss formulation of
 * {@link import('./wave-equation-3d-cpu').WaveEquation3DSimulator}. A topology pass computes
 * face connectivity and local admittance/sponge loss once per submission. Steps ping-pong two
 * float32 levels and keep the newest in output.current. The main kernel moves up to 44 logical
 * bytes per air cell-step before cache reuse: topology, loss, seven current pressure reads,
 * one previous pressure read, and one write. Sources and receivers add their own traffic.
 *
 * The grid, step count, sponge thickness, bound view identities and optional ports are captured
 * at construction. All buffer contents may change per frame. Upload finite, nonnegative damping
 * and admittances. Out-of-grid sources are ignored and out-of-grid or solid receivers read zero.
 * Receiver sample k stores pressure after k completed steps from the submission start.
 *
 * For volume rendering copy output.current to an r32float 3D texture with padded rows using
 * the wave-field-3d-readout helpers, or copy directly from packed storage with a shader.
 */
export class GPUWaveEquation3D implements GPUCommandNodeProducer {
  /** Prefix for command nodes and scratch resources. */
  readonly id: string;
  /** Exact number of command nodes declared per submission. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof prepareWaveContributor3D>;

  /** Validates and captures the lattice and packed graph views. */
  constructor(props: GPUWaveEquation3DProps) {
    this.plan = prepareWaveContributor3D(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  /** Declares the topology, optional copies and source scatter, and ping-pong step kernels. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createWaveEquation3DNodes(graph, this.plan);
  }
}

function prepareWaveContributor3D(input: GPUWaveEquation3DProps) {
  const captured = captureWaveConstructionFields(input, [
    'id',
    'grid',
    'stepCount',
    'absorbingLayerCells',
    'parameters',
    'cellMaterials',
    'materialAdmittances',
    'sources',
    'receivers',
    'initialState',
    'output'
  ]);
  const domain = captureWaveConstructionFields(captured.grid, [
    'cellCountX',
    'cellCountY',
    'cellCountZ',
    'cellSize',
    'origin',
    'waveSpeed',
    'timeStep'
  ]);
  const {
    id = 'wave-equation-3d',
    stepCount,
    absorbingLayerCells = 0,
    parameters,
    cellMaterials,
    materialAdmittances
  } = captured;
  const output = captureWaveConstructionFields(captured.output, ['current', 'previous']);
  const initialState =
    captured.initialState &&
    captureWaveConstructionFields(captured.initialState, ['current', 'previous']);
  const sources =
    captured.sources && captureWaveConstructionFields(captured.sources, ['cells', 'values']);
  const receivers =
    captured.receivers && captureWaveConstructionFields(captured.receivers, ['cells', 'samples']);
  const cellCount = validateWaveGrid3D(id, domain);
  const grid: WaveGrid3DDescriptor = {...domain, origin: [...domain.origin]};
  validateWaveSubmissionSteps(id, stepCount);
  validateWaveSponge3D(id, absorbingLayerCells);
  const courant = grid.timeStep / (grid.cellSize / grid.waveSpeed);
  const waveFactor = courant ** 2;
  validateRequirement(
    id,
    Math.fround(grid.timeStep) > 0 && Number.isFinite(Math.fround(grid.timeStep)),
    'grid.timeStep must round to a positive finite float32'
  );
  validateRequirement(
    id,
    Math.fround(waveFactor) > 0 && Number.isFinite(Math.fround(waveFactor)),
    'grid wave factor must round to a positive finite float32'
  );

  const outputBindings = {
    'output.current': output.current,
    'output.previous': output.previous,
    ...(receivers && {'receivers.samples': receivers.samples})
  };
  const levelBindings = {
    'output.current': output.current,
    'output.previous': output.previous,
    ...(initialState && {
      'initialState.current': initialState.current,
      'initialState.previous': initialState.previous
    })
  };
  for (const [name, view] of Object.entries(levelBindings)) {
    validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
    validateViewLength(id, name, view, cellCount);
  }
  validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
  validateCapacity(id, 'parameters.length', parameters.length, WAVE_EQUATION_3D_PARAMETER_LENGTH);
  validateSinglePackedView(materialAdmittances, ['float32'], `${id} materialAdmittances`, id);
  validateCapacity(id, 'materialAdmittances.length', materialAdmittances.length);
  if (cellMaterials !== undefined) {
    validateSinglePackedView(cellMaterials, ['uint32'], `${id} cellMaterials`, id);
    validateViewLength(id, 'cellMaterials', cellMaterials, cellCount);
  }
  if (sources) {
    validateSinglePackedView(sources.cells, ['uint32'], `${id} sources.cells`, id);
    validateSinglePackedView(sources.values, ['float32'], `${id} sources.values`, id);
    validateCapacity(
      id,
      'sources.cells.length',
      sources.cells.length,
      1,
      WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT
    );
    validateCapacity(
      id,
      'sources.values.length',
      sources.values.length,
      stepCount * sources.cells.length
    );
  }
  if (receivers) {
    validateSinglePackedView(receivers.cells, ['uint32'], `${id} receivers.cells`, id);
    validateSinglePackedView(receivers.samples, ['float32'], `${id} receivers.samples`, id);
    validateCapacity(id, 'receivers.cells.length', receivers.cells.length);
    validateCapacity(
      id,
      'receivers.samples.length',
      receivers.samples.length,
      stepCount * receivers.cells.length
    );
  }
  const inputBindings = {
    parameters,
    cellMaterials,
    materialAdmittances,
    'initialState.current': initialState?.current,
    'initialState.previous': initialState?.previous,
    'sources.cells': sources?.cells,
    'sources.values': sources?.values,
    'receivers.cells': receivers?.cells
  };
  validateGraphOutputsDisjointFromInputs(id, outputBindings, inputBindings);
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.current': output.current},
    {'output.previous': output.previous}
  );
  if (receivers) {
    validateGraphOutputsDisjointFromInputs(
      id,
      {'receivers.samples': receivers.samples},
      levelBindings
    );
  }
  const estimatedCommandNodeCount =
    stepCount + 1 + Number(Boolean(initialState)) + Number(Boolean(sources));
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    grid,
    stepCount,
    absorbingLayerCells,
    parameters,
    materialAdmittances,
    cellMaterials,
    sources,
    receivers,
    initialState,
    output,
    cellCount,
    courant,
    waveFactor,
    estimatedCommandNodeCount,
    graphBindings: {...inputBindings, ...outputBindings}
  };
}

function bind(
  name: string,
  view: GraphDataView<'float32' | 'uint32'>,
  access: WGSLKernelBinding['access']
): WGSLKernelBinding {
  return {name, view, type: view.format === 'uint32' ? 'u32' : 'f32', access};
}

function createWaveScratch<Format extends 'uint32' | 'float32', Parameters>(
  graph: GPUCommandGraph<Parameters>,
  base: string,
  format: Format,
  length: number
): GraphDataView<Format> {
  for (let suffix = 0; ; suffix++) {
    const resourceId = suffix === 0 ? base : `${base}-${suffix}`;
    try {
      return createTransientView(graph, resourceId, format, length);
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

function createWaveEquation3DNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof prepareWaveContributor3D>
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    stepCount,
    absorbingLayerCells,
    parameters,
    materialAdmittances,
    cellMaterials,
    initialState,
    output,
    graphBindings,
    sources,
    receivers,
    cellCount,
    waveFactor,
    courant
  } = plan;
  validateGraphViewsBelongToGraph(id, graph, Object.values(graphBindings));
  const bindingHint = 'use a view or grid that fits the device storage binding limit';
  for (const [name, view] of Object.entries(graphBindings)) {
    if (view)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        (view.length + getViewElementOffset(view)) * Float32Array.BYTES_PER_ELEMENT,
        bindingHint
      );
  }
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'topology/loss scratch per binding',
    cellCount * 4,
    bindingHint
  );
  const operation = 'GPUWaveEquation3D';
  validateCapacity(
    id,
    'storage buffers per shader stage',
    Math.max(
      3 + 2 * Number(Boolean(cellMaterials)),
      4 + Number(Boolean(sources)) + 2 * Number(Boolean(receivers))
    ),
    1,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  const nodeShape = {operation, invocationCount: cellCount};
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (initialState) {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...nodeShape,
        id: `${id}-initialize`,
        bindings: [
          bind('initialCurrent', initialState.current, 'read'),
          bind('initialPrevious', initialState.previous, 'read'),
          bind('currentField', output.current, 'read_write'),
          bind('previousField', output.previous, 'read_write')
        ],
        body: /* wgsl */ `
currentField[currentFieldOffset + index] = initialCurrent[initialCurrentOffset + index];
previousField[previousFieldOffset + index] = initialPrevious[initialPreviousOffset + index];
`
      })
    );
  }

  const topology = createWaveScratch(graph, `${id}-internal-topology`, 'uint32', cellCount);
  const loss = createWaveScratch(graph, `${id}-internal-loss`, 'float32', cellCount);
  const {cellCountX, cellCountY, cellCountZ, timeStep} = grid;
  const gridDeclarations = /* wgsl */ `
const WIDTH: u32 = ${cellCountX}u;
const PLANE_SIZE: u32 = ${cellCountX * cellCountY}u;
const CELL_COUNT: u32 = ${cellCount}u;
const SOLID: u32 = 64u;
`;
  const topologyFaces = FACES.map(
    ({outside, offset, flag}, faceIndex) => /* wgsl */ `
if (${outside}) {
  wallLoss += HALF_COURANT * max(0.0, settings[settingsOffset + ${faceIndex + 1}u]);
} ${
      cellMaterials
        ? /* wgsl */ `else if (materials[materialsOffset + index ${offset}] == ${WAVE_CELL_SOLID}u) {
  wallLoss += HALF_COURANT * admittance;
} `
        : ''
    }else {
  flags |= ${flag}u;
}`
  ).join('\n');
  nodes.push(
    createWGSLKernelNode(graph, {
      ...nodeShape,
      id: `${id}-topology`,
      bindings: [
        bind('settings', parameters, 'read'),
        ...(cellMaterials
          ? [
              bind('materials', cellMaterials, 'read'),
              bind('admittances', materialAdmittances, 'read')
            ]
          : []),
        bind('topology', topology, 'read_write'),
        bind('loss', loss, 'read_write')
      ],
      declarations: /* wgsl */ `
${gridDeclarations}
const HEIGHT: u32 = ${cellCountY}u;
const DEPTH: u32 = ${cellCountZ}u;
const STEP_SECONDS: f32 = ${timeStep};
const HALF_COURANT: f32 = ${courant / 2};
`,
      body: /* wgsl */ `
${
  cellMaterials
    ? /* wgsl */ `
let material = materials[materialsOffset + index];
if (material == ${WAVE_CELL_SOLID}u) {
  topology[topologyOffset + index] = SOLID;
  loss[lossOffset + index] = 0.0;
  return;
}
var admittance = 0.0;
if (material < ${materialAdmittances.length}u) {
  admittance = max(0.0, admittances[admittancesOffset + material]);
}
`
    : ''
}
let x = index % WIDTH;
let y = (index / WIDTH) % HEIGHT;
let z = index / PLANE_SIZE;
var flags = 0u;
var wallLoss = 0.0;
${topologyFaces}
var damping = max(0.0, settings[settingsOffset]) * STEP_SECONDS;
${
  absorbingLayerCells > 0
    ? /* wgsl */ `
let xDistance = min(x, WIDTH - 1u - x);
let yDistance = min(y, HEIGHT - 1u - y);
let zDistance = min(z, DEPTH - 1u - z);
let distance = min(min(xDistance, yDistance), zDistance);
let fraction = max(0.0, 1.0 - f32(distance) / ${absorbingLayerCells}.0);
damping += ${WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT} * fraction * fraction;
`
    : ''
}
topology[topologyOffset + index] = flags;
loss[lossOffset + index] = wallLoss + damping;
`
    })
  );
  if (sources) {
    // Unique source indices give each invocation exclusive ownership of its topology word.
    nodes.push(
      createWGSLKernelNode(graph, {
        operation,
        id: `${id}-scatter-sources`,
        invocationCount: sources.cells.length,
        bindings: [
          bind('sourceCells', sources.cells, 'read'),
          bind('topology', topology, 'read_write')
        ],
        body: /* wgsl */ `
let cell = sourceCells[sourceCellsOffset + index];
if (cell < ${cellCount}u) {
  topology[topologyOffset + cell] |= (index + 1u) << 8u;
}
`
      })
    );
  }

  const stencil = FACES.map(
    ({offset, flag}) => /* wgsl */ `
if ((flags & ${flag}u) != 0u) {
  difference += field[fieldOffset + index ${offset}] - centre;
}`
  ).join('\n');
  const updateDeclarations = /* wgsl */ `
${gridDeclarations}
const WAVE_FACTOR: f32 = ${waveFactor};
${sources || receivers ? 'override STEP_INDEX: u32;' : ''}
`;
  const updateBody = /* wgsl */ `
${
  receivers
    ? /* wgsl */ `
if (index < ${receivers.cells.length}u) {
  let cell = receiverCells[receiverCellsOffset + index];
  var pressureSample = 0.0;
  if (cell < CELL_COUNT && (topology[topologyOffset + cell] & SOLID) == 0u) {
    pressureSample = field[fieldOffset + cell];
  }
  samples[samplesOffset + STEP_INDEX * ${receivers.cells.length}u + index] = pressureSample;
}
if (index >= CELL_COUNT) { return; }
`
    : ''
}
let flags = topology[topologyOffset + index];
if ((flags & SOLID) != 0u) {
  nextField[nextFieldOffset + index] = 0.0;
  return;
}
let centre = field[fieldOffset + index];
var difference = 0.0;
${stencil}
${
  sources
    ? /* wgsl */ `
var source = 0.0;
let sourceSlot = flags >> 8u;
if (sourceSlot != 0u) {
  source = sourceValues[sourceValuesOffset + STEP_INDEX * ${sources.cells.length}u + sourceSlot - 1u];
}
`
    : 'let source = 0.0;'
}
let damping = loss[lossOffset + index];
let last = nextField[nextFieldOffset + index];
nextField[nextFieldOffset + index] =
  (2.0 * centre - (1.0 - damping) * last + WAVE_FACTOR * difference + source) / (1.0 + damping);
`;
  for (let step = 0; step < stepCount; step++) {
    const even = step % 2 === 0;
    nodes.push(
      createWGSLKernelNode(graph, {
        operation,
        id: `${id}-step-${step}`,
        invocationCount: Math.max(cellCount, receivers?.cells.length ?? 0),
        bindings: [
          bind('field', even ? output.current : output.previous, 'read'),
          bind('nextField', even ? output.previous : output.current, 'read_write'),
          bind('topology', topology, 'read'),
          bind('loss', loss, 'read'),
          ...(sources ? [bind('sourceValues', sources.values, 'read')] : []),
          ...(receivers
            ? [
                bind('receiverCells', receivers.cells, 'read'),
                bind('samples', receivers.samples, 'read_write')
              ]
            : [])
        ],
        declarations: updateDeclarations,
        constants: sources || receivers ? {STEP_INDEX: step} : undefined,
        body: updateBody
      })
    );
  }
  return nodes;
}
