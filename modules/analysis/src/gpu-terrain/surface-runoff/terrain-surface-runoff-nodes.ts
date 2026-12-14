// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type AnalysisReductionOperation} from '../../analysis-core/kernels/analysis-port-types';
import {
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import {
  captureGraphCommandNodes,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLDispatchGate,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import type {GPUTerrainSurfaceRunoffProps} from './gpu-terrain-surface-runoff';
import {
  getRunoffAcceptStep,
  getRunoffBedDifferenceWGSL,
  getRunoffBoundaryWGSL,
  getRunoffControlInitialization,
  getRunoffGeometryWGSL,
  getRunoffGridWGSL,
  getRunoffSelectStep,
  getRunoffTerrainWGSL,
  RUNOFF_BUDGET_BODY,
  RUNOFF_CANDIDATE_BODY,
  RUNOFF_CELL_WATER_WORD_COUNT,
  RUNOFF_CHECK_CELL_BODY,
  RUNOFF_CONTROL_WORD_COUNT,
  RUNOFF_DEPTH_ARITHMETIC_WGSL,
  RUNOFF_COMMIT_BODY,
  RUNOFF_LEDGER_WORD_COUNT,
  RUNOFF_LIMIT_BODY,
  RUNOFF_LIMITER_ARITHMETIC_WGSL,
  RUNOFF_MAX_DEPTH_BODY,
  RUNOFF_NUMERICS_WGSL,
  RUNOFF_PROJECT_BODY,
  RUNOFF_PROSPECTIVE_WORD_COUNT,
  RUNOFF_OUTWARD_FLUX_WGSL,
  RUNOFF_VELOCITY_BODY,
  RUNOFF_VELOCITY_WGSL,
  RUNOFF_VOLUME_ARITHMETIC_WGSL
} from './terrain-surface-runoff-kernels';
import {RUNOFF_PARAMETER_SLOT} from './terrain-surface-runoff-parameters';

const OPERATION = 'GPUTerrainSurfaceRunoff';
// Public GPUReduction contract: 256 inputs per partial followed by a one-invocation finalizer.
const REDUCTION_WORKGROUP_SIZE = 256;

// The public raster converters use an 8×8 workgroup. The radius-zero buffer route
// stages one float32 value and one uint32 validity word per lane.
const RASTER_CONVERTER_TILE_SIZE = 8;

function preflightRunoffConverters<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainSurfaceRunoffProps
): void {
  const {limits} = graph.device;
  const {width, height} = props.grid;
  const tileSize = RASTER_CONVERTER_TILE_SIZE;
  for (const [name, band] of [
    ['dem', props.elevation],
    ['rainfall', props.rainfall],
    ['roughness', props.roughness],
    ['infiltration', props.infiltration]
  ] as const) {
    if (!band || (name === 'dem' && band.format !== 'float32' && band.storage.kind === 'buffer')) {
      continue;
    }
    const operation = `${id}-${name}-elevation`;
    validateRequirement(
      operation,
      limits.maxComputeInvocationsPerWorkgroup >= tileSize ** 2 &&
        limits.maxComputeWorkgroupSizeX >= tileSize &&
        limits.maxComputeWorkgroupSizeY >= tileSize,
      'raster conversion exceeds device workgroup limits'
    );
    validateRequirement(
      operation,
      Math.ceil(width / tileSize) <= limits.maxComputeWorkgroupsPerDimension &&
        Math.ceil(height / tileSize) <= limits.maxComputeWorkgroupsPerDimension,
      'raster conversion exceeds device dispatch limits'
    );
    if (band.storage.kind === 'buffer') {
      validateRequirement(
        operation,
        limits.maxComputeWorkgroupStorageSize >= tileSize ** 2 * 2 * Float32Array.BYTES_PER_ELEMENT,
        'raster conversion exceeds device workgroup storage limit'
      );
    }
  }
}

export function getSurfaceRunoffReductionShapes(rowCount: number): (readonly [number, number?])[] {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([rowCount, REDUCTION_WORKGROUP_SIZE]);
    rowCount = Math.ceil(rowCount / REDUCTION_WORKGROUP_SIZE);
  } while (rowCount > 1);
  shapes.push([1]);
  return shapes;
}

export function getSurfaceRunoffNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainSurfaceRunoffProps,
  cellCount: number,
  faceCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, state, output, elevation} = props;
  preflightRunoffConverters(graph, id, props);
  const {status} = output;
  const mass = status.massBalance;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...kernel}));
  };
  const reduce = (
    name: string,
    input: GraphDataView<'float32'>,
    result: GraphDataView<'float32'>,
    operation: AnalysisReductionOperation
  ) =>
    new GPUReduction({
      id: `${id}-${name}`,
      input,
      output: result,
      operation
    }).getCommandNodes(graph);
  const canonicalize = (name: string, band: GPURasterBand) => {
    const source = getRasterBufferBandNodes(graph, `${id}-${name}`, band, grid, true);
    nodes.push(...source.nodes);
    return [
      read('sourceValues', source.band.storage.values),
      read('sourceValidity', source.band.validity!)
    ];
  };

  const integerElevation = elevation.format !== 'float32';
  const integerScale = integerElevation ? getWGSLFloatLiteral(elevation.scale ?? 1) : undefined;
  const terrain = integerElevation
    ? createTransientView(graph, `${id}-terrain`, 'uint32', 2 * cellCount)
    : scratch('terrain', cellCount);
  let elevationBindings: ReturnType<typeof read>[];
  let initializeElevation: string;
  // The common vertical offset cancels from both sill heights and gradients.
  if (elevation.format === 'float32') {
    elevationBindings = canonicalize('dem', {...elevation, offset: 0});
    initializeElevation = `
  let candidate = sourceValues[sourceValuesOffset + index];
  let usableTerrain = sourceValidity[sourceValidityOffset + index] != 0u && isFiniteValue(candidate);
  terrain[terrainOffset + index] = select(getQuietNaN(), candidate, usableTerrain);`;
  } else {
    let values: GraphDataView<'uint32' | 'sint32'>;
    let validity = elevation.validity;
    if (elevation.storage.kind === 'texture') {
      values = createTransientView(graph, `${id}-dem-raw-values`, elevation.format, cellCount);
      const gatheredValidity = createTransientView(
        graph,
        `${id}-dem-validity`,
        'uint32',
        cellCount
      );
      const gather = new GPURasterTextureToBuffer({
        id: `${id}-dem-elevation`,
        input: elevation as GPURasterTextureBand<'uint32' | 'sint32'>,
        output: values,
        outputValidity: gatheredValidity
      });
      nodes.push(...captureGraphCommandNodes(graph, () => gather.addToGraph(graph)));
      validity = gatheredValidity;
    } else {
      values = elevation.storage.values;
    }
    elevationBindings = [read('sourceValues', values)];
    const conditions = [`isFiniteValue(f32(rawSample) * ${integerScale})`];
    if (validity) {
      elevationBindings.push(read('sourceValidity', validity));
      conditions.push('sourceValidity[sourceValidityOffset + index] != 0u');
    }
    if (elevation.storage.kind === 'buffer' && elevation.noDataValue !== undefined) {
      const noData =
        elevation.noDataValue === -2147483648
          ? '(-2147483647i - 1i)'
          : `${elevation.noDataValue}${elevation.format === 'uint32' ? 'u' : 'i'}`;
      conditions.push(`rawSample != ${noData}`);
    }
    // Bias signed samples so unsigned subtraction and comparison also work across zero.
    const ordered =
      elevation.format === 'uint32' ? 'rawSample' : 'bitcast<u32>(rawSample) ^ 0x80000000u';
    initializeElevation = `
  let rawSample = sourceValues[sourceValuesOffset + index];
  terrain[terrainOffset + 2u * index] = ${ordered};
  terrain[terrainOffset + 2u * index + 1u] = select(0u, 1u, ${conditions.join(' && ')});`;
  }
  const forcing = scratch('forcing', 3 * cellCount);
  const ledger = scratch('ledger', RUNOFF_LEDGER_WORD_COUNT * cellCount);
  const terms = scratch('cell-terms', cellCount);
  const columnMeasures = scratch('column-measures', grid.height);
  const rowMeasures = scratch('row-measures', grid.height);
  const minimumColumn = scratch('minimum-column', 1);
  const minimumRow = scratch('minimum-row', 1);
  const control = scratch('control', RUNOFF_CONTROL_WORD_COUNT);
  const dimensions = getRunoffGridWGSL(grid.width, grid.height);
  const numerics = RUNOFF_NUMERICS_WGSL + dimensions;
  const geometry = numerics + getRunoffGeometryWGSL(props.cellSizeMode ?? 'uniform');
  const activeTerrain = getRunoffTerrainWGSL(integerElevation);
  const terrainGeometry = geometry + activeTerrain;
  const boundaryGeometry = terrainGeometry + getRunoffBoundaryWGSL(props.boundary === 'open');
  const volumeArithmetic =
    terrainGeometry + RUNOFF_OUTWARD_FLUX_WGSL + RUNOFF_DEPTH_ARITHMETIC_WGSL;
  const ledgerFields = [
    [0, 'rain', mass.rainIn],
    [1, 'infiltration', mass.infiltrationLoss],
    [2, 'outflow', mass.outflow],
    [3, 'residual', mass.residual]
  ] as const;
  const measureLedger = (
    name: string,
    field: number,
    source: GraphDataView<'float32'>,
    gate?: ReturnType<WGSLDispatchGate<Parameters>['getGate']>
  ) => {
    append(`measure-${name}`, {
      invocationCount: cellCount,
      bindings: [read('ledger', source), write('terms', terms)],
      body: `
  let account = ledgerOffset + ${RUNOFF_LEDGER_WORD_COUNT}u * index + ${2 * field}u;
  terms[termsOffset + index] = ledger[account] + ledger[account + 1u];`,
      ...gate
    });
  };
  const {rainfallRate, manningRoughness, infiltrationRate} = RUNOFF_PARAMETER_SLOT;

  append('initialize-cells', {
    invocationCount: cellCount,
    bindings: [
      ...elevationBindings,
      read('settings', props.parameters),
      write('terrain', terrain),
      write('forcing', forcing),
      write('ledger', ledger)
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: `${initializeElevation}
  let rate = forcingOffset + 3u * index;
  forcing[rate] = settings[settingsOffset + ${rainfallRate}u];
  forcing[rate + 1u] = settings[settingsOffset + ${manningRoughness}u];
  forcing[rate + 2u] = settings[settingsOffset + ${infiltrationRate}u];
  let account = ledgerOffset + ${RUNOFF_LEDGER_WORD_COUNT}u * index;
  for (var word = 0u; word < ${RUNOFF_LEDGER_WORD_COUNT}u; word++) {
    ledger[account + word] = 0.0;
  }`
  });
  const measureStorage = (name: string, result: GraphDataView<'float32'>) => {
    append(`measure-${name}`, {
      invocationCount: cellCount,
      bindings: [
        read('depth', state.depth),
        read('depthRemainder', state.depthRemainder),
        read('maximumDepth', state.maximumDepth),
        read('terrain', terrain),
        read('settings', props.parameters),
        write('terms', terms)
      ],
      declarations: terrainGeometry,
      body: `
  let high = depth[depthOffset + index];
  let low = depthRemainder[depthRemainderOffset + index];
  let history = maximumDepth[maximumDepthOffset + index];
  terms[termsOffset + index] = 0.0;
  if (isActive(index)) {
    let area = getCellArea(index);
    let valid = isNonnegative(high) && high < INVALID_DEPTH &&
      isNonnegative(high + low) && isNonnegative(history);
    terms[termsOffset + index] = select(getQuietNaN(), getStorageVolume(vec2<f32>(high, low), area), valid);
  }`
    });
    nodes.push(...reduce(`sum-${name}`, terms, result, 'sum'));
  };
  measureStorage('initial-storage', mass.initialStorage);

  for (const [slot, name, band] of [
    [0, 'rainfall', props.rainfall],
    [1, 'roughness', props.roughness],
    [2, 'infiltration', props.infiltration]
  ] as const) {
    if (!band) continue;
    append(`apply-${name}`, {
      invocationCount: cellCount,
      bindings: [...canonicalize(name, band), write('forcing', forcing)],
      declarations: RUNOFF_NUMERICS_WGSL,
      body: `
  let value = sourceValues[sourceValuesOffset + index];
  if (sourceValidity[sourceValidityOffset + index] != 0u && isNonnegative(value)) {
    forcing[forcingOffset + 3u * index + ${slot}u] = value;
  }`
    });
  }

  append('measure-row-spacing', {
    invocationCount: grid.height,
    bindings: [
      read('settings', props.parameters),
      write('columnMeasures', columnMeasures),
      write('rowMeasures', rowMeasures)
    ],
    declarations: geometry,
    body: `
  let size = getGroundCellSize(index);
  let area = size.x * size.y;
  let valid = ${
    props.cellSizeMode === 'geographic'
      ? 'abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0 &&'
      : ''
  }
    isFiniteValue(size.x) && isFiniteValue(size.y) &&
    size.x > 0.0 && size.y > 0.0 && isFiniteValue(area) && area > 0.0;
  columnMeasures[columnMeasuresOffset + index] = select(0.0, size.x, valid);
  rowMeasures[rowMeasuresOffset + index] = select(0.0, size.y, valid);`
  });
  nodes.push(...reduce('reduce-minimum-column', columnMeasures, minimumColumn, 'min'));
  nodes.push(...reduce('reduce-minimum-row', rowMeasures, minimumRow, 'min'));

  const reductionShapes = getSurfaceRunoffReductionShapes(cellCount);
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [[cellCount], [faceCount], ...reductionShapes]
  });
  append('initialize-controls', {
    invocationCount: 1,
    bindings: [
      read('settings', props.parameters),
      read('minimumColumn', minimumColumn),
      read('minimumRow', minimumRow),
      write('control', control),
      dispatch.binding
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: getRunoffControlInitialization(dispatch.armWGSL, dispatch.disarmWGSL)
  });

  if (props.stepCount > 0) {
    const extremum = scratch('step-extremum', 1);
    const trial = scratch('trial-discharge', faceCount);
    const cellWater = scratch('cell-water-budget', RUNOFF_CELL_WATER_WORD_COUNT * cellCount);
    const prospective = scratch(
      'prospective-depth-outflow',
      RUNOFF_PROSPECTIVE_WORD_COUNT * cellCount
    );
    const nextLedger = scratch('prospective-ledger', RUNOFF_LEDGER_WORD_COUNT * cellCount);
    const summary = scratch('prospective-summary', 1 + ledgerFields.length);
    const summaryFields = Array.from({length: summary.length}, (_, field) =>
      graph.createDataView(summary.buffer, {
        format: 'float32',
        byteOffset: field * Float32Array.BYTES_PER_ELEMENT,
        length: 1
      })
    );
    const cellGate = dispatch.getGate(0);
    const faceGate = dispatch.getGate(1);
    const appendGatedReduction = (
      name: string,
      result = extremum,
      operation: AnalysisReductionOperation = 'max'
    ) => {
      const reduction = reduce(name, terms, result, operation);
      validateRequirement(
        id,
        reduction.length === reductionShapes.length,
        'GPUReduction must match the documented 256-row hierarchy and finalizer'
      );
      for (const [index, node] of reduction.entries()) {
        validateRequirement(
          id,
          node.type === 'compute',
          'GPUReduction round nodes must be compute nodes'
        );
        const gate = dispatch.getGate(index + 2);
        nodes.push({
          ...node,
          condition: gate.condition,
          resources: [...(node.resources ?? []), ...gate.extraResources]
        });
      }
    };
    for (let step = 0; step < props.stepCount; step++) {
      append(`step-${step}-measure-depths`, {
        invocationCount: cellCount,
        bindings: [
          read('depth', state.depth),
          read('depthRemainder', state.depthRemainder),
          read('maximumDepth', state.maximumDepth),
          read('terrain', terrain),
          write('terms', terms)
        ],
        declarations: numerics + activeTerrain,
        body: RUNOFF_MAX_DEPTH_BODY,
        ...cellGate
      });
      appendGatedReduction(`step-${step}-maximum-depth`);
      append(`step-${step}-select-duration`, {
        invocationCount: 1,
        bindings: [
          read('maximumDepth', extremum),
          read('minimumColumn', minimumColumn),
          read('minimumRow', minimumRow),
          read('settings', props.parameters),
          write('control', control),
          dispatch.binding
        ],
        declarations: RUNOFF_NUMERICS_WGSL,
        body: getRunoffSelectStep(props.timeStepping === 'fixed', dispatch.disarmWGSL)
      });
      append(`step-${step}-candidate-faces`, {
        invocationCount: faceCount,
        bindings: [
          read('depth', state.depth),
          read('depthRemainder', state.depthRemainder),
          read('discharge', state.faceDischarge),
          read('terrain', terrain),
          read('forcing', forcing),
          read('settings', props.parameters),
          read('control', control),
          write('trial', trial)
        ],
        declarations:
          boundaryGeometry +
          RUNOFF_DEPTH_ARITHMETIC_WGSL +
          getRunoffBedDifferenceWGSL(integerScale),
        body: RUNOFF_CANDIDATE_BODY,
        ...faceGate
      });
      append(`step-${step}-donor-budgets`, {
        invocationCount: cellCount,
        bindings: [
          read('depth', state.depth),
          read('depthRemainder', state.depthRemainder),
          read('trial', trial),
          read('terrain', terrain),
          read('forcing', forcing),
          read('settings', props.parameters),
          read('control', control),
          write('cellWater', cellWater)
        ],
        declarations: volumeArithmetic + RUNOFF_LIMITER_ARITHMETIC_WGSL,
        body: RUNOFF_BUDGET_BODY,
        ...cellGate
      });
      append(`step-${step}-limit-faces`, {
        invocationCount: faceCount,
        bindings: [read('cellWater', cellWater), write('trial', trial)],
        declarations: numerics + RUNOFF_LIMITER_ARITHMETIC_WGSL,
        body: RUNOFF_LIMIT_BODY,
        ...faceGate
      });
      append(`step-${step}-project-depths`, {
        invocationCount: cellCount,
        bindings: [
          read('terrain', terrain),
          read('trial', trial),
          read('control', control),
          read('settings', props.parameters),
          read('cellWater', cellWater),
          read('depth', state.depth),
          read('depthRemainder', state.depthRemainder),
          write('prospective', prospective)
        ],
        declarations: volumeArithmetic + RUNOFF_VOLUME_ARITHMETIC_WGSL,
        body: RUNOFF_PROJECT_BODY,
        ...cellGate
      });
      append(`step-${step}-check-ledger`, {
        invocationCount: cellCount,
        bindings: [
          read('settings', props.parameters),
          read('cellWater', cellWater),
          read('prospective', prospective),
          read('ledger', ledger),
          write('nextLedger', nextLedger),
          write('terms', terms)
        ],
        declarations: geometry + RUNOFF_DEPTH_ARITHMETIC_WGSL,
        body: RUNOFF_CHECK_CELL_BODY,
        ...cellGate
      });
      appendGatedReduction(`step-${step}-numerical-check`);
      // Reduce the same rounded cell terms used for publication before advancing the checkpoint.
      append(`step-${step}-measure-stored`, {
        invocationCount: cellCount,
        bindings: [
          read('prospective', prospective),
          read('settings', props.parameters),
          write('terms', terms)
        ],
        declarations: geometry,
        body: `
  let next = prospectiveOffset + ${RUNOFF_PROSPECTIVE_WORD_COUNT}u * index;
  let area = getCellArea(index);
  terms[termsOffset + index] = getStorageVolume(
    vec2<f32>(prospective[next], prospective[next + 1u]), area
  );`,
        ...cellGate
      });
      appendGatedReduction(`step-${step}-sum-stored`, summaryFields[0], 'sum');
      for (const [field, name] of ledgerFields) {
        measureLedger(`step-${step}-${name}`, field, nextLedger, cellGate);
        appendGatedReduction(`step-${step}-sum-${name}`, summaryFields[field + 1], 'sum');
      }
      append(`step-${step}-accept`, {
        invocationCount: 1,
        bindings: [
          read('failure', extremum),
          read('initialStorage', mass.initialStorage),
          read('summary', summary),
          write('control', control),
          dispatch.binding
        ],
        declarations: RUNOFF_NUMERICS_WGSL + RUNOFF_DEPTH_ARITHMETIC_WGSL,
        body: getRunoffAcceptStep(dispatch.disarmWGSL)
      });
      append(`step-${step}-commit-faces`, {
        invocationCount: faceCount,
        bindings: [read('trial', trial), write('discharge', state.faceDischarge)],
        body: 'discharge[dischargeOffset + index] = trial[trialOffset + index];',
        ...faceGate
      });
      append(`step-${step}-commit-cells`, {
        invocationCount: cellCount,
        bindings: [
          read('prospective', prospective),
          read('terrain', terrain),
          read('nextLedger', nextLedger),
          write('ledger', ledger),
          write('depth', state.depth),
          write('depthRemainder', state.depthRemainder),
          write('maximumDepth', state.maximumDepth)
        ],
        declarations: numerics + activeTerrain,
        body: RUNOFF_COMMIT_BODY,
        ...cellGate
      });
    }
  }

  const invalidVelocity = scratch('invalid-velocity', 1);
  const invalidSummary = scratch('invalid-summary', 1);
  append('publish-velocity', {
    invocationCount: cellCount,
    bindings: [
      read('depth', state.depth),
      read('depthRemainder', state.depthRemainder),
      read('discharge', state.faceDischarge),
      read('terrain', terrain),
      read('settings', props.parameters),
      write('velocity', output.velocityMagnitude),
      write('validity', output.validity),
      write('terms', terms)
    ],
    declarations: boundaryGeometry + RUNOFF_VELOCITY_WGSL,
    body: RUNOFF_VELOCITY_BODY
  });
  nodes.push(...reduce('reduce-invalid-velocity', terms, invalidVelocity, 'max'));

  measureStorage('stored', mass.stored);
  for (const [field, name, target] of ledgerFields) {
    measureLedger(name, field, ledger);
    nodes.push(...reduce(`sum-${name}`, terms, target, 'sum'));
  }

  append('check-summary', {
    invocationCount: 1,
    bindings: [
      read('initialStorage', mass.initialStorage),
      read('rainIn', mass.rainIn),
      read('infiltration', mass.infiltrationLoss),
      read('outflow', mass.outflow),
      read('stored', mass.stored),
      read('residual', mass.residual),
      read('invalidVelocity', invalidVelocity),
      write('invalidSummary', invalidSummary)
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: `
  let valid = invalidVelocity[invalidVelocityOffset] == 0.0 &&
    isNonnegative(initialStorage[initialStorageOffset]) && isNonnegative(rainIn[rainInOffset]) &&
    isNonnegative(infiltration[infiltrationOffset]) && isNonnegative(outflow[outflowOffset]) &&
    isNonnegative(stored[storedOffset]) && isFiniteValue(residual[residualOffset]);
  invalidSummary[invalidSummaryOffset] = select(1.0, 0.0, valid);`
  });
  append('publish-completeness', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      read('invalidSummary', invalidSummary),
      write('complete', status.complete),
      write('validity', status.validity),
      write('approximation', status.approximation),
      write('cflExceeded', status.cflExceeded)
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: `
  let failureCode = control[controlOffset + FAILURE];
  let valid = failureCode != NUMERICAL_FAILURE && invalidSummary[invalidSummaryOffset] == 0.0;
  complete[completeOffset] = select(0u, 1u, valid && failureCode == 0.0);
  validity[validityOffset] = select(0u, 1u, valid);
  approximation[approximationOffset] = 1u;
  cflExceeded[cflExceededOffset] = select(0u, 1u, failureCode == CFL_FAILURE);`
  });
  append('publish-time', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      write('iterations', status.iterationCount),
      write('elapsed', status.simulatedTime),
      write('lastStep', status.lastTimeStep)
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: `
  iterations[iterationsOffset] = u32(control[controlOffset + STEPS]);
  elapsed[elapsedOffset] = control[controlOffset + ELAPSED] + control[controlOffset + ELAPSED_REMAINDER];
  lastStep[lastStepOffset] = control[controlOffset + LAST_STEP];`
  });
  return nodes;
}
