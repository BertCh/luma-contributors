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
import {type AnalysisReductionOperation} from '../../../analysis-core/kernels/analysis-port-types';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../../../raster-analysis/raster-band-utils';
import {
  getRunoffBedDifferenceWGSL,
  getRunoffGeometryWGSL,
  getRunoffGridWGSL,
  getRunoffTerrainWGSL,
  RUNOFF_DEPTH_ARITHMETIC_WGSL,
  RUNOFF_LEDGER_WORD_COUNT,
  RUNOFF_NUMERICS_WGSL,
  RUNOFF_VOLUME_ARITHMETIC_WGSL
} from '../terrain-surface-runoff-kernels';
import {getSurfaceRunoffReductionShapes} from '../terrain-surface-runoff-nodes';
import {RUNOFF_PARAMETER_SLOT as SLOT} from '../terrain-surface-runoff-parameters';
import type {GPUTerrainShallowWaterRunoffProps} from './gpu-terrain-shallow-water-runoff';
import {
  getShallowWaterDecision,
  getShallowWaterFaceBody,
  getShallowWaterInitializeControl,
  getShallowWaterSelectDuration,
  SHALLOW_WATER_BUDGETS_WGSL,
  SHALLOW_WATER_COMMIT_CELLS_BODY,
  SHALLOW_WATER_CONTROL_WGSL,
  SHALLOW_WATER_EDGE_WGSL,
  SHALLOW_WATER_LOAD_CELL_WGSL,
  SHALLOW_WATER_PREDICT_BODY,
  SHALLOW_WATER_PREDICT_WGSL,
  SHALLOW_WATER_PROJECT_BODY,
  SHALLOW_WATER_PROJECT_WGSL,
  SHALLOW_WATER_RATE_BODY,
  SHALLOW_WATER_RIEMANN_WGSL,
  SHALLOW_WATER_STATE_WGSL,
  SHALLOW_WATER_TRIAL_LEDGER_BODY
} from './shallow-water-runoff-kernels';
import {
  ACCEPTED_CELL_WORD_COUNT,
  PREDICTED_CELL_WORD_COUNT,
  SHALLOW_WATER_CONTROL_WORD_COUNT,
  SHALLOW_WATER_RUNOFF_OPERATION,
  TRIAL_CELL_WORD_COUNT,
  TRIAL_FACE_WORD_COUNT,
  TRIAL_LEDGER_FIELDS,
  TRIAL_SUMMARY_WORD_COUNT
} from './shallow-water-runoff-parameters';

// Published raster converters dispatch an 8×8 workgroup. Reductions use 256 lanes with
// up to three parallel 32-bit arrays of per-lane values and validity.
const RASTER_CONVERTER_TILE = 8;
const REDUCTION_WIDTH = 256;
const REDUCTION_WORKGROUP_BYTES = 3 * REDUCTION_WIDTH * Uint32Array.BYTES_PER_ELEMENT;

export function validateShallowWaterDevice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  bands: readonly GPURasterBand[]
): void {
  const {limits} = graph.device;
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= REDUCTION_WIDTH &&
      limits.maxComputeInvocationsPerWorkgroup >= REDUCTION_WIDTH,
    `device workgroup limits must support ${REDUCTION_WIDTH} invocations for GPUReduction`
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupStorageSize >= REDUCTION_WORKGROUP_BYTES,
    `device maxComputeWorkgroupStorageSize must be at least ${REDUCTION_WORKGROUP_BYTES} bytes`
  );
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= 8,
    'device maxStorageBuffersPerShaderStage must be at least 8'
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeY >= RASTER_CONVERTER_TILE &&
      Math.ceil(grid.width / RASTER_CONVERTER_TILE) <= limits.maxComputeWorkgroupsPerDimension &&
      Math.ceil(grid.height / RASTER_CONVERTER_TILE) <= limits.maxComputeWorkgroupsPerDimension,
    'grid extent and device limits must fit the 8-by-8 raster converter dispatch'
  );
  validateRequirement(
    id,
    !bands.some(band => band.storage.kind === 'texture') ||
      limits.maxSampledTexturesPerShaderStage >= 1,
    'device maxSampledTexturesPerShaderStage must be at least 1 for texture-backed bands'
  );
}

export function getShallowWaterRunoffNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainShallowWaterRunoffProps & {maximumIterations: number; maximumRetries: number},
  cellCount: number,
  faceCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, state, output} = props;
  const {status} = output;
  const mass = status.massBalance;
  const operation = SHALLOW_WATER_RUNOFF_OPERATION;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation, ...kernel}));
  };
  const canonicalize = (name: string, band: GPURasterBand) => {
    const decoded = getRasterBufferBandNodes(graph, `${id}-${name}`, band, grid, true);
    nodes.push(...decoded.nodes);
    return [
      read('sourceValues', decoded.band.storage.values),
      read('sourceValidity', decoded.band.validity!)
    ];
  };
  const settings = read('settings', props.parameters);
  const terrain = scratch('bed', cellCount);
  const forcing = scratch('forcing', 3 * cellCount);
  const accepted = scratch('accepted-cells', ACCEPTED_CELL_WORD_COUNT * cellCount);
  const ledger = scratch('accepted-ledger', RUNOFF_LEDGER_WORD_COUNT * cellCount);
  const acceptedSummary = scratch('accepted-summary', TRIAL_SUMMARY_WORD_COUNT);
  const terms = scratch('cell-terms', cellCount);
  const maximumRate = scratch('maximum-rate', 1);
  const control = scratch('control', SHALLOW_WATER_CONTROL_WORD_COUNT);
  const reductionShapes = getSurfaceRunoffReductionShapes(cellCount);
  const trials = createWGSLDispatchGate(graph, {
    id: `${id}-trial-dispatch`,
    operation,
    shapes: [[cellCount], [faceCount], ...reductionShapes]
  });
  const cellGate = trials.getGate(0);
  const faceGate = trials.getGate(1);
  const reduce = (
    name: string,
    result: GraphDataView<'float32'>,
    reduction: AnalysisReductionOperation,
    gated = false
  ) => {
    const passes = new GPUReduction({
      id: `${id}-${name}`,
      input: terms,
      output: result,
      operation: reduction
    }).getCommandNodes(graph);
    if (!gated) {
      nodes.push(...passes);
      return;
    }
    validateRequirement(
      id,
      passes.length === reductionShapes.length,
      'GPUReduction must match the documented 256-row hierarchy and finalizer'
    );
    for (const [passIndex, pass] of passes.entries()) {
      validateRequirement(
        id,
        pass.type === 'compute',
        'GPUReduction round nodes must be compute nodes'
      );
      const gate = trials.getGate(passIndex + 2);
      nodes.push({
        ...pass,
        condition: gate.condition,
        resources: [...(pass.resources ?? []), ...gate.extraResources]
      });
    }
  };
  const dimensions = getRunoffGridWGSL(grid.width, grid.height);
  const numerics = RUNOFF_NUMERICS_WGSL + SHALLOW_WATER_STATE_WGSL;
  const geometry = numerics + dimensions + getRunoffGeometryWGSL(props.cellSizeMode ?? 'uniform');
  const terrainGeometry = geometry + getRunoffTerrainWGSL(false);
  const cellState = terrainGeometry + SHALLOW_WATER_LOAD_CELL_WGSL;
  const bedDifferences = RUNOFF_DEPTH_ARITHMETIC_WGSL + getRunoffBedDifferenceWGSL(undefined);
  const controller = numerics + SHALLOW_WATER_CONTROL_WGSL;
  const boundedController = controller + SHALLOW_WATER_BUDGETS_WGSL;
  const attemptBudget = props.stepCount > 0 ? props.maximumIterations : 0;
  const budgets = {REQUESTED_STEPS: props.stepCount, ATTEMPT_BUDGET: attemptBudget};
  const fixed = props.timeStepping === 'fixed';

  append('initialize-terrain', {
    invocationCount: cellCount,
    // A constant vertical datum cancels out of hydrostatic reconstruction and free-surface slopes.
    bindings: [
      ...canonicalize('dem', {...props.elevation, offset: 0}),
      settings,
      write('terrain', terrain),
      write('forcing', forcing),
      write('ledger', ledger)
    ],
    declarations: numerics,
    body: `
  let bed = sourceValues[sourceValuesOffset + index];
  terrain[terrainOffset + index] = select(getQuietNaN(), bed,
    sourceValidity[sourceValidityOffset + index] != 0u && isFiniteValue(bed));
  let rates = forcingOffset + 3u * index;
  forcing[rates] = settings[settingsOffset + ${SLOT.rainfallRate}u];
  forcing[rates + 1u] = settings[settingsOffset + ${SLOT.manningRoughness}u];
  forcing[rates + 2u] = settings[settingsOffset + ${SLOT.infiltrationRate}u];
  let account = ledgerOffset + LEDGER_WORDS * index;
  for (var word = 0u; word < LEDGER_WORDS; word++) { ledger[account + word] = 0.0; }`
  });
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

  append('load-accepted-cells', {
    invocationCount: cellCount,
    bindings: [
      read('depth', state.depth),
      read('depthRemainder', state.depthRemainder),
      read('momentum', state.momentum),
      read('maximumDepth', state.maximumDepth),
      write('accepted', accepted)
    ],
    declarations: numerics,
    body: `
  let base = acceptedOffset + CELL_WORDS * index;
  accepted[base] = depth[depthOffset + index];
  accepted[base + 1u] = depthRemainder[depthRemainderOffset + index];
  accepted[base + 2u] = momentum[momentumOffset + 2u * index];
  accepted[base + 3u] = momentum[momentumOffset + 2u * index + 1u];
  accepted[base + 4u] = maximumDepth[maximumDepthOffset + index];`
  });
  const measureAcceptedRate = (name: string, gated: boolean) => {
    append(`measure-${name}`, {
      invocationCount: cellCount,
      bindings: [
        read('accepted', accepted),
        read('terrain', terrain),
        settings,
        write('terms', terms)
      ],
      declarations: cellState,
      body: `${
        props.cellSizeMode === 'geographic'
          ? `
  if (!(abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0)) {
    terms[termsOffset + index] = INVALID_DEPTH;
    return;
  }`
          : ''
      }${SHALLOW_WATER_RATE_BODY}`,
      ...(gated ? cellGate : {})
    });
    reduce(`maximum-${name}`, maximumRate, 'max', gated);
  };
  measureAcceptedRate('initial-rate', false);
  append('measure-initial-storage', {
    invocationCount: cellCount,
    bindings: [
      read('accepted', accepted),
      read('terrain', terrain),
      settings,
      write('terms', terms)
    ],
    declarations: cellState,
    body: `
  terms[termsOffset + index] = 0.0;
  if (isActive(index)) {
    let size = getGroundCellSize(index / WIDTH);
    let volume = getStorageVolume(loadDepth(index), size.x * size.y);
    if (hasUsableGeometry(size) && isNonnegative(volume)) { terms[termsOffset + index] = volume; }
  }`
  });
  reduce('sum-initial-storage', mass.initialStorage, 'sum');
  append('initialize-control', {
    invocationCount: 1,
    bindings: [
      settings,
      read('maximumRate', maximumRate),
      read('initialStorage', mass.initialStorage),
      write('control', control),
      write('acceptedSummary', acceptedSummary),
      trials.binding
    ],
    declarations: boundedController,
    constants: budgets,
    body: getShallowWaterInitializeControl(trials.armWGSL, trials.disarmWGSL)
  });

  if (attemptBudget > 0) {
    const commits = createWGSLDispatchGate(graph, {
      id: `${id}-commit-dispatch`,
      operation,
      shapes: [[cellCount], [faceCount]]
    });
    const predicted = scratch('predicted', PREDICTED_CELL_WORD_COUNT * cellCount);
    const trialFaces = scratch('trial-faces', TRIAL_FACE_WORD_COUNT * faceCount);
    const tentative = scratch('tentative-cells', TRIAL_CELL_WORD_COUNT * cellCount);
    const nextLedger = scratch('tentative-ledger', RUNOFF_LEDGER_WORD_COUNT * cellCount);
    const summary = scratch('trial-summary', TRIAL_SUMMARY_WORD_COUNT);
    const maximumCode = scratch('maximum-refusal-code', 1);
    const summaryViews = Array.from({length: TRIAL_SUMMARY_WORD_COUNT}, (_, field) =>
      graph.createDataView(summary.buffer, {
        format: 'float32',
        byteOffset: summary.byteOffset + field * Float32Array.BYTES_PER_ELEMENT,
        length: 1
      })
    );
    for (let attempt = 0; attempt < attemptBudget; attempt++) {
      const prefix = `attempt-${attempt}`;
      measureAcceptedRate(`${prefix}-rate`, true);
      append(`${prefix}-select-duration`, {
        invocationCount: 1,
        bindings: [
          settings,
          read('maximumRate', maximumRate),
          write('control', control),
          trials.binding
        ],
        declarations: controller,
        body: getShallowWaterSelectDuration(fixed, trials.disarmWGSL)
      });
      append(`${prefix}-predict`, {
        invocationCount: cellCount,
        bindings: [
          settings,
          read('terrain', terrain),
          read('control', control),
          read('accepted', accepted),
          write('predicted', predicted)
        ],
        declarations:
          cellState + bedDifferences + SHALLOW_WATER_EDGE_WGSL + SHALLOW_WATER_PREDICT_WGSL,
        body: SHALLOW_WATER_PREDICT_BODY,
        ...cellGate
      });
      append(`${prefix}-solve-faces`, {
        invocationCount: faceCount,
        bindings: [
          settings,
          read('terrain', terrain),
          read('accepted', accepted),
          read('predicted', predicted),
          write('trialFaces', trialFaces)
        ],
        declarations:
          cellState + bedDifferences + SHALLOW_WATER_EDGE_WGSL + SHALLOW_WATER_RIEMANN_WGSL,
        body: getShallowWaterFaceBody(props.boundary === 'open'),
        ...faceGate
      });
      append(`${prefix}-project-cells`, {
        invocationCount: cellCount,
        bindings: [
          settings,
          read('terrain', terrain),
          read('control', control),
          read('accepted', accepted),
          read('trialFaces', trialFaces),
          read('forcing', forcing),
          write('tentative', tentative)
        ],
        declarations:
          cellState +
          RUNOFF_DEPTH_ARITHMETIC_WGSL +
          RUNOFF_VOLUME_ARITHMETIC_WGSL +
          SHALLOW_WATER_PROJECT_WGSL,
        body: SHALLOW_WATER_PROJECT_BODY,
        ...cellGate
      });
      append(`${prefix}-project-ledger`, {
        invocationCount: cellCount,
        bindings: [
          write('tentative', tentative),
          read('ledger', ledger),
          write('nextLedger', nextLedger)
        ],
        declarations: numerics + RUNOFF_DEPTH_ARITHMETIC_WGSL,
        body: SHALLOW_WATER_TRIAL_LEDGER_BODY,
        ...cellGate
      });
      append(`${prefix}-measure-refusal`, {
        invocationCount: cellCount,
        bindings: [read('tentative', tentative), write('terms', terms)],
        declarations: numerics,
        body: 'terms[termsOffset + index] = tentative[tentativeOffset + TRIAL_WORDS * index + 9u];',
        ...cellGate
      });
      reduce(`${prefix}-maximum-refusal`, maximumCode, 'max', true);
      append(`${prefix}-measure-storage`, {
        invocationCount: cellCount,
        bindings: [settings, read('tentative', tentative), write('terms', terms)],
        declarations: geometry,
        body: `
  let next = tentativeOffset + TRIAL_WORDS * index;
  terms[termsOffset + index] = getStorageVolume(
    vec2<f32>(tentative[next], tentative[next + 1u]), getCellArea(index));`,
        ...cellGate
      });
      reduce(`${prefix}-sum-storage`, summaryViews[0], 'sum', true);
      for (const [field, name] of TRIAL_LEDGER_FIELDS.entries()) {
        append(`${prefix}-measure-${name}`, {
          invocationCount: cellCount,
          bindings: [read('nextLedger', nextLedger), write('terms', terms)],
          declarations: numerics,
          body: `
  let word = nextLedgerOffset + LEDGER_WORDS * index + ${2 * field}u;
  terms[termsOffset + index] = nextLedger[word] + nextLedger[word + 1u];`,
          ...cellGate
        });
        reduce(`${prefix}-sum-${name}`, summaryViews[field + 1], 'sum', true);
      }
      append(`${prefix}-decide`, {
        invocationCount: 1,
        bindings: [
          read('maximumCode', maximumCode),
          read('summary', summary),
          write('acceptedSummary', acceptedSummary),
          write('control', control),
          trials.binding,
          {...commits.binding, name: 'commitDispatch'}
        ],
        declarations:
          boundedController +
          RUNOFF_DEPTH_ARITHMETIC_WGSL +
          '\noverride MAXIMUM_RETRIES: u32 = 0u;',
        constants: fixed ? budgets : {...budgets, MAXIMUM_RETRIES: props.maximumRetries},
        body: getShallowWaterDecision(
          fixed,
          trials.disarmWGSL,
          commits.armWGSL.replaceAll('dispatch', 'commitDispatch'),
          commits.disarmWGSL.replaceAll('dispatch', 'commitDispatch')
        )
      });
      append(`${prefix}-commit-cells`, {
        invocationCount: cellCount,
        bindings: [
          read('tentative', tentative),
          write('accepted', accepted),
          read('nextLedger', nextLedger),
          write('ledger', ledger)
        ],
        declarations: numerics,
        body: SHALLOW_WATER_COMMIT_CELLS_BODY,
        ...commits.getGate(0)
      });
      append(`${prefix}-commit-faces`, {
        invocationCount: faceCount,
        bindings: [read('trialFaces', trialFaces), write('discharge', state.faceDischarge)],
        declarations: numerics,
        body: 'discharge[dischargeOffset + index] = trialFaces[trialFacesOffset + FACE_WORDS * index];',
        ...commits.getGate(1)
      });
    }
  }

  append('publish-cells', {
    invocationCount: cellCount,
    bindings: [
      read('control', control),
      read('accepted', accepted),
      write('depth', state.depth),
      write('depthRemainder', state.depthRemainder),
      write('momentum', state.momentum),
      write('maximumDepth', state.maximumDepth)
    ],
    declarations: numerics,
    body: `
  if (control[controlOffset + STEPS] == 0.0) { return; }
  let base = acceptedOffset + CELL_WORDS * index;
  depth[depthOffset + index] = accepted[base];
  depthRemainder[depthRemainderOffset + index] = accepted[base + 1u];
  momentum[momentumOffset + 2u * index] = accepted[base + 2u];
  momentum[momentumOffset + 2u * index + 1u] = accepted[base + 3u];
  maximumDepth[maximumDepthOffset + index] = accepted[base + 4u];`
  });
  append('publish-cell-velocity', {
    invocationCount: cellCount,
    bindings: [
      settings,
      read('terrain', terrain),
      read('accepted', accepted),
      write('velocity', output.velocityMagnitude),
      write('cellValidity', output.validity)
    ],
    declarations: cellState,
    body: `
  cellValidity[cellValidityOffset + index] = 0u;
  velocity[velocityOffset + index] = 0.0;
  if (!isActive(index) || !isNonnegative(getDryDepth())) { return; }
  let size = getGroundCellSize(index / WIDTH);
  let cell = loadCell(index);
  if (!hasUsableGeometry(size) || !isUsableCell(index, cell, size)) { return; }
  cellValidity[cellValidityOffset + index] = 1u;
  velocity[velocityOffset + index] = speedMagnitude(cellVelocity(cell, getDryDepth()));`
  });
  const faceTerms = scratch('retained-face-terms', faceCount);
  const invalidRetainedFaces = scratch('invalid-retained-faces', 1);
  append('measure-retained-faces', {
    invocationCount: faceCount,
    bindings: [
      read('control', control),
      read('discharge', state.faceDischarge),
      write('faceTerms', faceTerms)
    ],
    declarations: RUNOFF_NUMERICS_WGSL,
    body: `
  var invalid = 0.0;
  if (control[controlOffset + STEPS] == 0.0 && !isFiniteValue(discharge[dischargeOffset + index])) {
    invalid = 1.0;
  }
  faceTerms[faceTermsOffset + index] = invalid;`
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-maximum-retained-face-validity`,
      input: faceTerms,
      output: invalidRetainedFaces,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      write('complete', status.complete),
      write('converged', status.converged),
      write('validity', status.validity),
      write('approximation', status.approximation),
      write('cflExceeded', status.cflExceeded),
      write('iterationLimitReached', status.iterationLimitReached),
      read('invalidRetainedFaces', invalidRetainedFaces)
    ],
    declarations: boundedController,
    constants: budgets,
    body: `
  let validControls = control[controlOffset + FAILURE] == 0.0;
  let usable = validControls && invalidRetainedFaces[invalidRetainedFacesOffset] == 0.0;
  let acceptedCount = control[controlOffset + STEPS];
  let finished = usable && acceptedCount == f32(REQUESTED_STEPS);
  let attempts = acceptedCount + control[controlOffset + REJECTIONS];
  complete[completeOffset] = select(0u, 1u, finished);
  converged[convergedOffset] = complete[completeOffset];
  validity[validityOffset] = select(0u, 1u, usable);
  approximation[approximationOffset] = 1u;
  cflExceeded[cflExceededOffset] = u32(control[controlOffset + TERMINAL_CFL]);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u,
    validControls && acceptedCount < f32(REQUESTED_STEPS) && attempts >= f32(ATTEMPT_BUDGET));`
  });
  append('publish-time', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      write('iterationCount', status.iterationCount),
      write('rejectionCount', status.rejectionCount),
      write('elapsed', status.simulatedTime),
      write('lastStep', status.lastTimeStep),
      write('retryLimitReached', status.retryLimitReached),
      write('minimumDurationReached', status.minimumDurationReached)
    ],
    declarations: controller,
    body: `
  iterationCount[iterationCountOffset] = u32(control[controlOffset + STEPS]);
  rejectionCount[rejectionCountOffset] = u32(control[controlOffset + REJECTIONS]);
  elapsed[elapsedOffset] = control[controlOffset + ELAPSED] + control[controlOffset + ELAPSED_REMAINDER];
  lastStep[lastStepOffset] = control[controlOffset + LAST_STEP];
  retryLimitReached[retryLimitReachedOffset] = u32(control[controlOffset + RETRY_LIMIT]);
  minimumDurationReached[minimumDurationReachedOffset] = u32(control[controlOffset + MINIMUM_DURATION_REACHED]);`
  });
  append('publish-mass', {
    invocationCount: 1,
    bindings: [
      read('acceptedSummary', acceptedSummary),
      write('stored', mass.stored),
      ...TRIAL_LEDGER_FIELDS.map(field => write(field, mass[field]))
    ],
    body: `
  stored[storedOffset] = acceptedSummary[acceptedSummaryOffset];
  ${TRIAL_LEDGER_FIELDS.map(
    (field, index) =>
      `${field}[${field}Offset] = acceptedSummary[acceptedSummaryOffset + ${index + 1}u];`
  ).join('\n  ')}`
  });
  return nodes;
}
