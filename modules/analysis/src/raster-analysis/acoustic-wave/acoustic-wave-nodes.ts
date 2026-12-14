// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {
  ACOUSTIC_WAVE_AMPLITUDE_WGSL,
  ACOUSTIC_WAVE_CONTROL_WGSL,
  ACOUSTIC_WAVE_CONTROL_WORD_COUNT,
  ACOUSTIC_WAVE_PREPARE_WGSL,
  ACOUSTIC_WAVE_PRESSURE_WGSL,
  ACOUSTIC_WAVE_REPORT_FAILURE_WGSL,
  ACOUSTIC_WAVE_VELOCITY_WGSL,
  ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL
} from './acoustic-wave-kernels';
import {ACOUSTIC_WAVE_PARAMETER_SLOTS, type getAcousticWavePlan} from './acoustic-wave-parameters';
import {
  ACOUSTIC_WAVE_VOLUME_PREPARE_WGSL,
  ACOUSTIC_WAVE_VOLUME_PRESSURE_WGSL,
  ACOUSTIC_WAVE_VOLUME_VELOCITY_WGSL
} from './acoustic-wave-volume-kernels';
import type {AcousticWaveNodeProps} from './gpu-acoustic-wave-field';

const OPERATION = 'GPUAcousticWaveField';
const WORKGROUP_SIZE = 64;
/** Smallest supported bounded-dispatch workgroup for the one active acceptance invocation. */
const ACCEPT_WORKGROUP_SIZE = 2;
const CELL_TRIAL_SLOT = 0;
const SOURCE_TRIAL_SLOT = 1;
const ACCEPT_SLOT = 2;
const CELL_COMMIT_SLOT = 3;
const RECEIVER_COMMIT_SLOT = 4;
const DISPATCH_WORDS_PER_SLOT = 3;
const DISPATCH_WORDS_PER_ROUND = 5 * DISPATCH_WORDS_PER_SLOT;

export const ACOUSTIC_WAVE_DISPATCH_TEMPLATE_BYTE_LENGTH = DISPATCH_WORDS_PER_ROUND * 4;

const COPY_DISPATCH_TEMPLATE_WGSL = /* wgsl */ `
fn armWaveSlot(roundWord: u32, slot: u32) {
  let templateWord = dispatchTemplateOffset + slot * ${DISPATCH_WORDS_PER_SLOT}u;
  let destinationWord = dispatchOffset + roundWord + slot * ${DISPATCH_WORDS_PER_SLOT}u;
  dispatch[destinationWord] = dispatchTemplate[templateWord];
  dispatch[destinationWord + 1u] = dispatchTemplate[templateWord + 1u];
  dispatch[destinationWord + 2u] = dispatchTemplate[templateWord + 2u];
}
fn armWaveTrial(roundWord: u32) {
  armWaveSlot(roundWord, ${CELL_TRIAL_SLOT}u);
  armWaveSlot(roundWord, ${SOURCE_TRIAL_SLOT}u);
  armWaveSlot(roundWord, ${ACCEPT_SLOT}u);
}
fn armWaveCommit(roundWord: u32) {
  armWaveSlot(roundWord, ${CELL_COMMIT_SLOT}u);
  armWaveSlot(roundWord, ${RECEIVER_COMMIT_SLOT}u);
}`;

/** Each parity table also has room for the final round's commit in the next record. */
export function getAcousticWaveDispatchWordCount(stepCount: number): number {
  return stepCount > 0 ? Math.ceil((stepCount + 1) / 2) * DISPATCH_WORDS_PER_ROUND : 0;
}

export function createAcousticWaveNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<AcousticWaveNodeProps>,
  plan: ReturnType<typeof getAcousticWavePlan>,
  sourceCells: readonly number[],
  receiverCells: readonly number[]
): GPUCommandNode<Parameters>[] {
  const {grid, volume, soundSpeed, rigidWall, state, sources, stepCount, parameters, output} =
    props;
  const {width, height} = grid;
  const {pressure, peakPressure, validity, receivers, status} = output;
  const {particleVelocity, elapsedStepCount} = state;
  const packedHeight = height * (volume?.depth ?? 1);
  const cellCount = width * packedHeight;
  const velocityWords = volume ? 3 : 2;
  const commitLayerFace = volume
    ? /* wgsl */ '\n  velocity[velocityOffset + faceWord + 2u] = trialVelocity[trialVelocityOffset + faceWord + 2u];'
    : '';
  // The upstream radius-zero calibration only uses the packed shape, without any cross-row taps.
  const speed = getRasterBufferBandNodes(
    graph,
    `${id}-sound-speed`,
    soundSpeed,
    volume ? {...grid, height: packedHeight} : grid,
    'reuse-canonical'
  );
  const speedCoefficient = createTransientView(
    graph,
    `${id}-speed-coefficient`,
    'float32',
    cellCount
  );
  const invalidCells = createTransientView(graph, `${id}-invalid-cells`, 'uint32', cellCount);
  const control = createTransientView(
    graph,
    `${id}-run-state`,
    'uint32',
    ACOUSTIC_WAVE_CONTROL_WORD_COUNT
  );
  const dispatchWordCount = getAcousticWaveDispatchWordCount(stepCount);
  const dispatch = dispatchWordCount
    ? {
        tables: (['even', 'odd'] as const).map(parity =>
          createTransientView(
            graph,
            `${id}-dispatch-${parity}`,
            'uint32',
            dispatchWordCount,
            Buffer.STORAGE | Buffer.INDIRECT
          )
        ),
        // The shared gate computes the same tiled launch shapes as the stencil kernel builder.
        template: createWGSLDispatchGate(graph, {
          id: `${id}-dispatch-template`,
          operation: OPERATION,
          shapes: [
            [cellCount, WORKGROUP_SIZE],
            [sourceCells.length, WORKGROUP_SIZE],
            [1, ACCEPT_WORKGROUP_SIZE],
            [cellCount, WORKGROUP_SIZE],
            [receiverCells.length, WORKGROUP_SIZE]
          ]
        })
      }
    : undefined;
  const parameterRead = getWGSLKernelBinding('parameters', parameters);
  const controlRead = getWGSLKernelBinding('control', control);
  const controlWrite = getWGSLKernelBinding('control', control, 'read_write');
  const controlAtomic = getWGSLKernelBinding('control', control, 'atomic');
  const speedRead = getWGSLKernelBinding('speedCoefficient', speedCoefficient);
  const pressureRead = getWGSLKernelBinding('pressure', pressure);
  const velocityRead = getWGSLKernelBinding('velocity', particleVelocity);
  const elapsedRead = getWGSLKernelBinding('elapsed', elapsedStepCount);
  const invalidCountWrite = getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write');
  const rigidWallBindings = rigidWall ? [getWGSLKernelBinding('rigidWall', rigidWall)] : [];
  const isRigid = /* wgsl */ `fn isRigid(cell: u32) -> bool {
  return ${rigidWall ? 'rigidWall[rigidWallOffset + cell] != 0u' : 'false'};
}`;
  const gridConstants: Record<string, number> = {WIDTH: width, HEIGHT: height};
  if (volume) gridConstants['DEPTH'] = volume.depth;
  const sourceTable = getCellTable('SOURCE_CELLS', sourceCells);
  const receiverTable = getCellTable('RECEIVER_CELLS', receiverCells);

  const nodes = [
    ...speed.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-cells`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('speed', speed.band.storage.values),
        getWGSLKernelBinding('speedValidity', speed.band.validity!),
        ...rigidWallBindings,
        pressureRead,
        velocityRead,
        getWGSLKernelBinding('speedCoefficient', speedCoefficient, 'read_write'),
        getWGSLKernelBinding('invalidCells', invalidCells, 'read_write')
      ],
      declarations: `${isRigid}\n${volume ? ACOUSTIC_WAVE_VOLUME_PREPARE_WGSL : ACOUSTIC_WAVE_PREPARE_WGSL}`,
      constants: {
        ...gridConstants,
        MINIMUM_SOUND_SPEED: plan.minimumSoundSpeed,
        MAXIMUM_SOUND_SPEED: plan.maximumSoundSpeed
      },
      body: /* wgsl */ `
  speedCoefficient[speedCoefficientOffset + index] = 0.0;
  invalidCells[invalidCellsOffset + index] = 0u;
  if (isRigid(index)) { return; }
  let soundSpeed = speed[speedOffset + index];
  if (!isInitialCellUsable(index, soundSpeed)) {
    invalidCells[invalidCellsOffset + index] = 1u;
    return;
  }
  let relativeSpeed = soundSpeed / MAXIMUM_SOUND_SPEED;
  speedCoefficient[speedCoefficientOffset + index] = relativeSpeed * relativeSpeed;`
    }),
    ...new GPUReduction({
      id: `${id}-count-invalid-cells`,
      input: invalidCells,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];

  if (rigidWall && sources) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-validate-source-cells`,
        operation: OPERATION,
        invocationCount: sourceCells.length,
        bindings: [
          ...rigidWallBindings,
          getWGSLKernelBinding('invalidCount', status.invalidCount, 'atomic')
        ],
        declarations: `${sourceTable}\n${isRigid}`,
        body: /* wgsl */ `
  if (isRigid(SOURCE_CELLS[index])) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
  }`
      })
    );
  }

  if (dispatch) {
    const [even, odd] = dispatch.tables;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-clear-dispatch`,
        operation: OPERATION,
        invocationCount: dispatchWordCount,
        bindings: [
          getWGSLKernelBinding('evenDispatch', even, 'read_write'),
          getWGSLKernelBinding('oddDispatch', odd, 'read_write'),
          dispatch.template.binding
        ],
        body: /* wgsl */ `
  evenDispatch[evenDispatchOffset + index] = 0u;
  oddDispatch[oddDispatchOffset + index] = 0u;
  if (index == 0u) { ${dispatch.template.armWGSL} }`
      })
    );
  }

  const parameterConstants: Record<string, number> = {
    STEP_COUNT: stepCount,
    MAXIMUM_ELAPSED_STEPS: plan.maximumElapsedSteps,
    MINIMUM_COURANT: plan.minimumCourant,
    MAXIMUM_COLUMN_COURANT: plan.maximumColumnCourant,
    MAXIMUM_ROW_COURANT: plan.maximumRowCourant,
    MAXIMUM_SPONGE_WIDTH: plan.maximumSpongeWidth
  };
  if (plan.maximumLayerCourant !== undefined) {
    parameterConstants['MAXIMUM_LAYER_COURANT'] = plan.maximumLayerCourant;
  }
  const layerParameterRead = volume
    ? /* wgsl */ `
  let layerCourant = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.layerCourant}u];`
    : '';
  // Every validated axis coefficient is at most its packed reference value. Their
  // combined norm therefore stays within the CFL limit used to admit the reference grid.
  const layerParameterCheck = volume
    ? /* wgsl */ `
    && isFiniteValue(layerCourant) && layerCourant >= MINIMUM_COURANT
    && layerCourant <= MAXIMUM_LAYER_COURANT`
    : '';
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        elapsedRead,
        invalidCountWrite,
        controlWrite,
        parameterRead,
        ...(dispatch
          ? [
              getWGSLKernelBinding('dispatch', dispatch.tables[0], 'read_write'),
              getWGSLKernelBinding('dispatchTemplate', dispatch.template.view)
            ]
          : [])
      ],
      declarations: /* wgsl */ `
${ACOUSTIC_WAVE_CONTROL_WGSL}
${IS_FINITE_VALUE_WGSL}
${dispatch ? COPY_DISPATCH_TEMPLATE_WGSL : ''}
override STEP_COUNT: u32;
override MAXIMUM_ELAPSED_STEPS: u32;
override MINIMUM_COURANT: f32;
override MAXIMUM_COLUMN_COURANT: f32;
override MAXIMUM_ROW_COURANT: f32;
override MAXIMUM_SPONGE_WIDTH: f32;${volume ? '\noverride MAXIMUM_LAYER_COURANT: f32;' : ''}

fn hasUsableWaveParameters() -> bool {
  let columnCourant = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.columnCourant}u];
  let rowCourant = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.rowCourant}u];
  let spongeWidth = parameters[parametersOffset + ${ACOUSTIC_WAVE_PARAMETER_SLOTS.spongeWidth}u];${layerParameterRead}
  return isFiniteValue(columnCourant) && columnCourant >= MINIMUM_COURANT
    && columnCourant <= MAXIMUM_COLUMN_COURANT
    && isFiniteValue(rowCourant) && rowCourant >= MINIMUM_COURANT
    && rowCourant <= MAXIMUM_ROW_COURANT${layerParameterCheck}
    && isFiniteValue(spongeWidth) && spongeWidth >= 0.0 && spongeWidth <= MAXIMUM_SPONGE_WIDTH
    && spongeWidth == floor(spongeWidth);
}`,
      constants: parameterConstants,
      body: /* wgsl */ `
  let elapsedSteps = elapsed[elapsedOffset];
  if (elapsedSteps > MAXIMUM_ELAPSED_STEPS) { invalidCount[invalidCountOffset] += 1u; }
  if (!hasUsableWaveParameters()) { invalidCount[invalidCountOffset] += 1u; }
  let initialValid = invalidCount[invalidCountOffset] == 0u;
  var availableSteps = 0u;
  if (initialValid) { availableSteps = min(STEP_COUNT, MAXIMUM_ELAPSED_STEPS - elapsedSteps); }
  control[controlOffset + INITIAL_VALID] = u32(initialValid);
  control[controlOffset + COMPLETED_STEPS] = 0u;
  control[controlOffset + AVAILABLE_STEPS] = availableSteps;
  control[controlOffset + TRIAL_FAILED] = 0u;
  ${dispatch ? 'if (availableSteps > 0u) { armWaveTrial(0u); }' : ''}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-peak-and-validity`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        controlRead,
        speedRead,
        pressureRead,
        getWGSLKernelBinding('peak', peakPressure, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      declarations: `${ACOUSTIC_WAVE_CONTROL_WGSL}\n${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let usable = control[controlOffset + INITIAL_VALID] != 0u
    && speedCoefficient[speedCoefficientOffset + index] > 0.0;
  validity[validityOffset + index] = u32(usable);
  if (usable) {
    peak[peakOffset + index] = abs(pressure[pressureOffset + index]);
  } else {
    peak[peakOffset + index] = getNaN();
  }`
    })
  );

  if (dispatch) {
    const {tables, template} = dispatch;
    const dispatchTemplateRead = getWGSLKernelBinding('dispatchTemplate', template.view);
    const trialVelocity = createTransientView(
      graph,
      `${id}-trial-velocity`,
      volume ? 'float32x3' : 'float32x2',
      cellCount
    );
    const trialPressure = createTransientView(graph, `${id}-trial-pressure`, 'float32', cellCount);
    const trialVelocityRead = getWGSLKernelBinding('trialVelocity', trialVelocity);
    const trialPressureWrite = getWGSLKernelBinding('trialPressure', trialPressure, 'read_write');
    for (let step = 0; step < stepCount; step++) {
      // The accept pass reads this round's indirect slot, then arms commit and any next
      // trial in the other buffer. WebGPU forbids writing the active indirect buffer.
      const trialDispatch = tables[step % 2];
      const commitDispatch = tables[(step + 1) % 2];
      const trialShape = {
        invocationCount: cellCount,
        workgroupSize: WORKGROUP_SIZE,
        guardIndex: false,
        ...getAcousticWaveGate(id, trialDispatch, step, CELL_TRIAL_SLOT),
        constants: gridConstants
      };
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-velocity-${step}`,
          operation: OPERATION,
          variant: 'advance-velocity',
          ...trialShape,
          bindings: [
            pressureRead,
            velocityRead,
            speedRead,
            parameterRead,
            getWGSLKernelBinding('trialVelocity', trialVelocity, 'read_write'),
            controlAtomic
          ],
          declarations: volume ? ACOUSTIC_WAVE_VOLUME_VELOCITY_WGSL : ACOUSTIC_WAVE_VELOCITY_WGSL,
          body: /* wgsl */ `
  if (index < INVOCATION_COUNT && advanceVelocity(index)) { atomicOr(&workgroupFailed, 1u); }
  ${ACOUSTIC_WAVE_REPORT_FAILURE_WGSL}`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-pressure-${step}`,
          operation: OPERATION,
          variant: 'advance-pressure',
          ...trialShape,
          bindings: [
            pressureRead,
            speedRead,
            parameterRead,
            trialVelocityRead,
            trialPressureWrite,
            controlAtomic
          ],
          declarations: volume ? ACOUSTIC_WAVE_VOLUME_PRESSURE_WGSL : ACOUSTIC_WAVE_PRESSURE_WGSL,
          body: /* wgsl */ `
  if (index < INVOCATION_COUNT && advancePressure(index)) { atomicOr(&workgroupFailed, 1u); }
  ${ACOUSTIC_WAVE_REPORT_FAILURE_WGSL}`
        })
      );

      if (sources) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-inject-sources-${step}`,
            operation: OPERATION,
            variant: 'inject-sources',
            invocationCount: sourceCells.length,
            workgroupSize: WORKGROUP_SIZE,
            ...getAcousticWaveGate(id, trialDispatch, step, SOURCE_TRIAL_SLOT),
            bindings: [
              elapsedRead,
              getWGSLKernelBinding('waveforms', sources.samples),
              trialPressureWrite,
              controlAtomic
            ],
            declarations: /* wgsl */ `
${sourceTable}
${ACOUSTIC_WAVE_CONTROL_WGSL}
${volume ? ACOUSTIC_WAVE_VOLUME_AMPLITUDE_WGSL : ACOUSTIC_WAVE_AMPLITUDE_WGSL}
override SAMPLE_COUNT: u32;`,
            constants: {SAMPLE_COUNT: sources.sampleCount},
            body: /* wgsl */ `
  let elapsedSteps = elapsed[elapsedOffset];
  if (elapsedSteps >= SAMPLE_COUNT) { return; }
  let sampleIndex = waveformsOffset + elapsedSteps * INVOCATION_COUNT + index;
  let sourceIncrement = waveforms[sampleIndex];
  if (!isUsableAmplitude(sourceIncrement)) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
    return;
  }
  let cellWord = trialPressureOffset + SOURCE_CELLS[index];
  let sourcedPressure = trialPressure[cellWord] + sourceIncrement;
  if (!isUsableAmplitude(sourcedPressure)) {
    atomicOr(&control[controlOffset + TRIAL_FAILED], 1u);
    return;
  }
  trialPressure[cellWord] = sourcedPressure;`
          })
        );
      }

      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-accept-${step}`,
          operation: OPERATION,
          variant: 'accept-step',
          invocationCount: 1,
          workgroupSize: ACCEPT_WORKGROUP_SIZE,
          ...getAcousticWaveGate(id, trialDispatch, step, ACCEPT_SLOT),
          bindings: [
            controlWrite,
            getWGSLKernelBinding('dispatch', commitDispatch, 'read_write'),
            dispatchTemplateRead,
            getWGSLKernelBinding('elapsed', elapsedStepCount, 'read_write')
          ],
          declarations: `${ACOUSTIC_WAVE_CONTROL_WGSL}\n${COPY_DISPATCH_TEMPLATE_WGSL}`,
          body: /* wgsl */ `
  if (control[controlOffset + TRIAL_FAILED] != 0u) { return; }
  let completed = control[controlOffset + COMPLETED_STEPS] + 1u;
  control[controlOffset + COMPLETED_STEPS] = completed;
  elapsed[elapsedOffset] += 1u;
  let nextRoundWord = (completed / 2u) * ${DISPATCH_WORDS_PER_ROUND}u;
  armWaveCommit(nextRoundWord);
  if (completed < control[controlOffset + AVAILABLE_STEPS]) { armWaveTrial(nextRoundWord); }`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-commit-${step}`,
          operation: OPERATION,
          variant: 'commit-state',
          invocationCount: cellCount,
          workgroupSize: WORKGROUP_SIZE,
          ...getAcousticWaveGate(id, commitDispatch, step + 1, CELL_COMMIT_SLOT),
          bindings: [
            getWGSLKernelBinding('trialPressure', trialPressure),
            trialVelocityRead,
            speedRead,
            getWGSLKernelBinding('pressure', pressure, 'read_write'),
            getWGSLKernelBinding('velocity', particleVelocity, 'read_write'),
            getWGSLKernelBinding('peak', peakPressure, 'read_write')
          ],
          body: /* wgsl */ `
  let pressureHere = trialPressure[trialPressureOffset + index];
  pressure[pressureOffset + index] = pressureHere;
  let faceWord = ${velocityWords}u * index;
  velocity[velocityOffset + faceWord] = trialVelocity[trialVelocityOffset + faceWord];
  velocity[velocityOffset + faceWord + 1u] = trialVelocity[trialVelocityOffset + faceWord + 1u];${commitLayerFace}
  if (speedCoefficient[speedCoefficientOffset + index] > 0.0) {
    let peakWord = peakOffset + index;
    peak[peakWord] = max(peak[peakWord], abs(pressureHere));
  }`
        })
      );

      if (receivers) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-receivers-${step}`,
            operation: OPERATION,
            variant: 'gather-receivers',
            invocationCount: receiverCells.length,
            workgroupSize: WORKGROUP_SIZE,
            ...getAcousticWaveGate(id, commitDispatch, step + 1, RECEIVER_COMMIT_SLOT),
            bindings: [
              pressureRead,
              speedRead,
              controlRead,
              getWGSLKernelBinding('receiverSamples', receivers.samples, 'read_write')
            ],
            declarations: /* wgsl */ `
${receiverTable}
${ACOUSTIC_WAVE_CONTROL_WGSL}
${GET_NAN_WGSL}`,
            body: /* wgsl */ `
  let cell = RECEIVER_CELLS[index];
  let step = control[controlOffset + COMPLETED_STEPS] - 1u;
  let sampleWord = receiverSamplesOffset + step * INVOCATION_COUNT + index;
  if (speedCoefficient[speedCoefficientOffset + cell] > 0.0) {
    receiverSamples[sampleWord] = pressure[pressureOffset + cell];
  } else {
    receiverSamples[sampleWord] = getNaN();
  }`
          })
        );
      }
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        controlRead,
        getWGSLKernelBinding('stepCount', status.stepCount, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write'),
        getWGSLKernelBinding('approximation', status.approximation, 'read_write'),
        getWGSLKernelBinding(
          'propagationLimitReached',
          status.propagationLimitReached,
          'read_write'
        ),
        getWGSLKernelBinding('cursorLimitReached', status.cursorLimitReached, 'read_write'),
        getWGSLKernelBinding('numericalFailure', status.numericalFailure, 'read_write')
      ],
      declarations: /* wgsl */ `
${ACOUSTIC_WAVE_CONTROL_WGSL}
override STEP_COUNT: u32;
override PROPAGATION_LIMITS_RUN: bool;
override CURSOR_LIMITS_RUN: bool;`,
      constants: {
        STEP_COUNT: stepCount,
        PROPAGATION_LIMITS_RUN: Number(plan.propagationLimitsRun),
        CURSOR_LIMITS_RUN: Number(plan.cursorLimitsRun)
      },
      body: /* wgsl */ `
  let completed = control[controlOffset + COMPLETED_STEPS];
  let available = control[controlOffset + AVAILABLE_STEPS];
  let initialValid = control[controlOffset + INITIAL_VALID] != 0u;
  stepCount[stepCountOffset] = completed;
  complete[completeOffset] = u32(initialValid && completed == STEP_COUNT);
  approximation[approximationOffset] = u32(initialValid);
  let elapsedLimitReached = initialValid && completed == available && available < STEP_COUNT;
  propagationLimitReached[propagationLimitReachedOffset] = u32(elapsedLimitReached && PROPAGATION_LIMITS_RUN);
  cursorLimitReached[cursorLimitReachedOffset] = u32(elapsedLimitReached && CURSOR_LIMITS_RUN);
  numericalFailure[numericalFailureOffset] = control[controlOffset + TRIAL_FAILED];`
    })
  );
  return nodes;
}

function getAcousticWaveGate(
  id: string,
  table: GraphDataView<'uint32'>,
  round: number,
  slot: number
) {
  const word = Math.floor(round / 2) * DISPATCH_WORDS_PER_ROUND + slot * DISPATCH_WORDS_PER_SLOT;
  return {
    condition: {
      id: `${id}-dispatch-${round}-${slot}`,
      source: 'gpu' as const,
      mode: 'indirect' as const,
      buffer: table.buffer,
      byteOffset: table.byteOffset + word * 4
    },
    extraResources: [{buffer: table, usage: 'indirect' as const}]
  };
}

function getCellTable(name: string, cells: readonly number[]): string {
  if (!cells.length) return '';
  const words = cells.map(cell => `${cell}u`).join(', ');
  return `const ${name} = array<u32, ${cells.length}>(${words});`;
}
