// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  getWGSLFloatLiteral,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNearshoreWavesOutput, GPUNearshoreWavesProps} from './gpu-nearshore-waves';
import {
  DEFAULT_MANNING,
  MAXIMUM_EXACT_SAMPLE_COUNT,
  MAXIMUM_MANNING,
  MINIMUM_MAKER_DEPTH,
  type NearshoreWavesConfiguration
} from './nearshore-waves-parameters';
import {
  getInertiaSweepCount,
  MAIN_INERTIA,
  MAXIMUM_DISPERSIVE_BED_SLOPE,
  PHASE_INERTIA
} from './ms-wave-step';
import {
  getWaveRatesWGSL,
  WAVE_ACCEPT_BODY,
  WAVE_BLEND_BODY,
  WAVE_BLEND_DECLARATIONS,
  WAVE_DISCRETE_GEOMETRY_WGSL,
  WAVE_DIVERGENCE_WGSL,
  WAVE_DRAIN_BODY,
  WAVE_FACE_BODY,
  WAVE_FACE_READ_WGSL,
  WAVE_FACE_WGSL,
  WAVE_FACE_WORDS,
  WAVE_LINE_BODY,
  WAVE_LINE_SOLUTION_BODY,
  WAVE_LINE_WGSL,
  WAVE_LINE_WORDS,
  WAVE_NEIGHBOURS_WGSL,
  WAVE_PREPARE_BODY,
  WAVE_PREPARE_WGSL,
  WAVE_RATES_BODY,
  WAVE_RATE_WORDS,
  WAVE_REDUCE_LINE_BODY,
  WAVE_REDUCE_LINE_WGSL,
  WAVE_SOURCE_BODY,
  WAVE_SOURCE_WGSL
} from './ms-wave-wgsl';
import {
  getBedWGSL,
  getStateWGSL,
  getWaveGridWGSL,
  WAVE_COMPONENT_WORDS,
  WAVE_CONTROL_WGSL,
  WAVE_MEDIUM_WORDS,
  WAVE_PARSE_COMPONENTS_BODY,
  WAVE_PARSE_COMPONENTS_WGSL,
  WAVE_STATE_WORDS,
  WAVE_STATISTICS_WORDS
} from './nearshore-waves-wgsl';

const OPERATION = 'GPUNearshoreWaves';
const STAGE_TIMES = [0, 1, 0.5] as const;
const STAGE_MIX = [0, 0.75, 1 / 3] as const;

const MAXIMUM_OMITTED_LINE_COUPLING = 2 ** -26;

function getNearshoreWaveLinePassCount(
  configuration: NearshoreWavesConfiguration,
  phaseFilter: boolean
): number {
  const exactPasses = Math.ceil(Math.log2(Math.max(configuration.width, configuration.height)));
  const depthRatio = configuration.maximumDepth / configuration.cellSize;
  const inertia = phaseFilter ? PHASE_INERTIA : MAIN_INERTIA;
  const doubledNormal = 2 * inertia * depthRatio ** 2;
  // If skew dominates the shallowest rows, the normal term is at most slope²/(36a).
  // A reflected positive off-diagonal can subtract at most this amount from the pivot.
  const shallowSkew = phaseFilter ? 0 : (MAXIMUM_DISPERSIVE_BED_SLOPE / 6) ** 2 / inertia;
  const coupling = Math.max(
    doubledNormal / (1 + doubledNormal),
    (2 * shallowSkew) / (1 - shallowSkew)
  );
  // A PCR pass at least squares the maximum normalized off-diagonal row sum.
  // Once that bound falls below f32 precision, the remaining coupling can be omitted.
  const passes = Math.ceil(Math.log2(Math.log(MAXIMUM_OMITTED_LINE_COUPLING) / Math.log(coupling)));
  return Math.min(exactPasses, Math.max(0, passes));
}

export function getNearshoreWaveReductionCount(configuration: NearshoreWavesConfiguration): number {
  return (
    getInertiaSweepCount(configuration, false) *
      getNearshoreWaveLinePassCount(configuration, false) +
    getInertiaSweepCount(configuration, true) * getNearshoreWaveLinePassCount(configuration, true)
  );
}

export function getNearshoreWaveNodeCount(
  configuration: NearshoreWavesConfiguration,
  output: GPUNearshoreWavesOutput
): number {
  return (
    12 +
    3 *
      (5 +
        getNearshoreWaveReductionCount(configuration) +
        2 *
          (getInertiaSweepCount(configuration, false) +
            getInertiaSweepCount(configuration, true))) +
    Number(configuration.maker >= 0) +
    2 * Number(Boolean(output.statistics)) +
    Number(Boolean(output.gauges))
  );
}

type ResidentViews = {
  state: GraphDataView<'float32'>;
  control: GraphDataView<'uint32'>;
  statistics?: GraphDataView<'float32'>;
};

export function createNearshoreWaveNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: NearshoreWavesConfiguration,
  props: Readonly<GPUNearshoreWavesProps>,
  bedValues: GraphDataView<'float32'>,
  resident: ResidentViews
): GPUCommandNode<Parameters>[] {
  const {output, components, initialState} = props;
  const {state, control} = resident;
  const count = configuration.width * configuration.height;
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'float32', length);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const append = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...props}));
  };
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const settings = read('settings', props.parameters);
  const readControl = read('control', control);
  const writeControl = write('control', control);
  const bed = [
    read('elevation', bedValues),
    ...(props.elevation.validity ? [read('bedValidity', props.elevation.validity)] : [])
  ];
  const hasMaker = configuration.maker >= 0 && Boolean(components);
  const manningValue = props.useManningParameter
    ? 'settings[settingsOffset + 11u]'
    : getWGSLFloatLiteral(DEFAULT_MANNING);
  const prepared = hasMaker
    ? scratch('prepared', configuration.maximumComponentCount * WAVE_COMPONENT_WORDS)
    : undefined;
  const medium = scratch('medium', count * WAVE_MEDIUM_WORDS);
  const base = scratch('step-base', count * WAVE_STATE_WORDS);
  const stageBuffers = [
    scratch('stage-first', count * WAVE_STATE_WORDS),
    scratch('stage-second', count * WAVE_STATE_WORDS)
  ];
  const faces = scratch('face-fluxes', count * WAVE_FACE_WORDS);
  const laplacian = scratch('surface-laplacian', count);
  const rates = scratch('rates', count * WAVE_RATE_WORDS);
  const drain = scratch('drain', count);
  const source = scratch('momentum-source', 2 * count);
  const derivative = [
    scratch('acceleration-first', 2 * count),
    scratch('acceleration-second', 2 * count)
  ];
  const filtered = [scratch('filtered-first', 2 * count), scratch('filtered-second', 2 * count)];
  const lines = [
    scratch('line-first', count * WAVE_LINE_WORDS),
    scratch('line-second', count * WAVE_LINE_WORDS)
  ];
  const trial = scratch('trial', count * WAVE_STATE_WORDS);
  const fault = createContributorTransientView(graph, `${id}-internal-fault`, 'uint32', 1);
  const atomicFault = read('fault', fault, 'atomic');
  const gate = (name: string) =>
    createWGSLDispatchGate(graph, {
      id: `${id}-internal-${name}`,
      operation: OPERATION,
      shapes: [[count]]
    });
  const resetGate = gate('reset');
  const prepareGate = gate('prepare');
  const waveGate = gate('advance');
  const commitGate = gate('commit');
  const statsGate = output.statistics ? gate('statistics-dispatch') : undefined;
  const declarations =
    getWaveGridWGSL(configuration) + WAVE_CONTROL_WGSL + WAVE_DISCRETE_GEOMETRY_WGSL;
  const bedWGSL = getBedWGSL(Boolean(props.elevation.validity));
  const stageGate = (name: string, dispatch: typeof resetGate) => ({...dispatch.binding, name});
  const gateBody = (name: string, dispatch: typeof resetGate, arm: boolean) =>
    (arm ? dispatch.armWGSL : dispatch.disarmWGSL).replace(
      /\bdispatch(Offset)?\b/g,
      (_, offset) => name + (offset ?? '')
    );
  const gaugeCapacity = output.gauges?.sampleCapacity ?? 1;
  append('begin', {
    invocationCount: 1,
    bindings: [
      settings,
      writeControl,
      atomicFault,
      stageGate('resetDispatch', resetGate),
      stageGate('prepareDispatch', prepareGate)
    ],
    declarations,
    body: /* wgsl */ `
      atomicStore(&fault[faultOffset], 0u);
      let level = settings[settingsOffset];
      let timeStep = settings[settingsOffset + 1u];
      let makerDepth = settings[settingsOffset + 2u];
      let componentCount = settings[settingsOffset + 3u];
      let ramp = settings[settingsOffset + 4u];
      let threshold = settings[settingsOffset + 5u];
      let reset = settings[settingsOffset + 6u];
      let resetStatistics = settings[settingsOffset + 7u];
      let accumulate = settings[settingsOffset + 8u];
      let manning = ${manningValue};
      let valid = isFiniteValue(level) && isFiniteValue(timeStep) && timeStep >= 0.0
        && timeStep <= MAXIMUM_TIME_STEP
        && isFiniteValue(makerDepth) && makerDepth >= ${MINIMUM_MAKER_DEPTH}
        && isFiniteValue(componentCount) && componentCount == floor(componentCount)
        && componentCount >= 0.0 && componentCount <= f32(COMPONENT_LIMIT)
        && (WAVE_MAKER >= 0 || componentCount == 0.0)
        && isFiniteValue(ramp) && ramp >= 0.0
        && isFiniteValue(threshold) && threshold >= MINIMUM_WET && threshold <= 1.0
        && (reset == 0.0 || reset == 1.0)
        && (resetStatistics == 0.0 || resetStatistics == 1.0)
        && (accumulate == 0.0 || accumulate == 1.0)
        && isFiniteValue(manning) && manning >= 0.0 && manning <= ${MAXIMUM_MANNING}
        && settings[settingsOffset + 9u] == CELL_SIZE && settings[settingsOffset + 10u] == GRID_ROW_WORD;
      control[controlOffset + control_frameOK] = select(0u, 1u, valid);
      ${gateBody('resetDispatch', resetGate, false)}
      if (valid && reset == 1.0) {
        control[controlOffset + control_ready] = 1u;
        control[controlOffset + control_unstable] = 0u;
        control[controlOffset + control_time] = 0u;
        control[controlOffset + control_clockError] = 0u;
        control[controlOffset + control_level] = bitcast<u32>(level);
        control[controlOffset + control_gaugeNext] = 0u;
        control[controlOffset + control_gaugeCount] = 0u;
        ${gateBody('resetDispatch', resetGate, true)}
      }
      if (!valid || control[controlOffset + control_ready] == 0u) {
        control[controlOffset + control_unstable] = 1u;
      }
      let planned = timeStep > 0.0 && control[controlOffset + control_unstable] == 0u;
      control[controlOffset + control_planned] = select(0u, 1u, planned);
      ${gateBody('prepareDispatch', prepareGate, false)}
      if (planned) { ${gateBody('prepareDispatch', prepareGate, true)} }
    `
  });

  append('reset', {
    ...resetGate.getGate(0),
    invocationCount: count,
    bindings: [
      settings,
      ...bed,
      ...(initialState ? [read('initialState', initialState)] : []),
      write('state', state),
      atomicFault
    ],
    declarations: declarations + bedWGSL,
    body: /* wgsl */ `
      let level = settings[settingsOffset];
      let bed = rawRelativeBedAt(index, level);
      let offset = 5u * index;
      var local = vec3<f32>(0.0);
      if (isFiniteValue(bed)) {
        ${
          initialState
            ? /* wgsl */ `
        let initialWord = initialStateOffset + 4u * index;
        let westCell = west(index);
        let northCell = north(index);
        let eastFace = select(initialState[initialWord + 1u], 0.0, !isFiniteValue(bedAt(east(index), level)));
        let southFace = select(initialState[initialWord + 2u], 0.0, !isFiniteValue(bedAt(south(index), level)));
        var westFace = 0.0;
        var northFace = 0.0;
        if (isFiniteValue(bedAt(westCell, level))) { westFace = initialState[initialStateOffset + 4u * westCell + 1u]; }
        if (isFiniteValue(bedAt(northCell, level))) { northFace = initialState[initialStateOffset + 4u * northCell + 2u]; }
        local = vec3<f32>(initialState[initialWord], 0.5 * (eastFace + westFace), 0.5 * (southFace + northFace));
        if (!isFiniteValue(local.x) || !isFiniteValue(local.y) || !isFiniteValue(local.z)) {
          atomicStore(&fault[faultOffset], 1u);
          local = vec3<f32>(0.0);
        }
        `
            : ''
        }
        local.x = max(local.x, bed);
        let depth = local.x - bed;
        if (depth > MAXIMUM_DEPTH) { atomicStore(&fault[faultOffset], 1u); }
        let discharge = local.yz * select(0.0, depth, depth > MINIMUM_WET);
        if (isFiniteValue(discharge.x) && isFiniteValue(discharge.y) &&
            isFiniteValue(speed(depth, discharge.x)) && isFiniteValue(speed(depth, discharge.y))) {
          local = vec3<f32>(local.x, discharge);
        } else {
          atomicStore(&fault[faultOffset], 1u);
          local = vec3<f32>(local.x, 0.0, 0.0);
        }
      } else {
        if (relativeBedOverflowed(bed)) { atomicStore(&fault[faultOffset], 1u); }
        local.x = getNaN();
      }
      state[stateOffset + offset] = local.x;
      state[stateOffset + offset + 1u] = local.y;
      state[stateOffset + offset + 2u] = local.z;
      state[stateOffset + offset + 3u] = 0.0;
      state[stateOffset + offset + 4u] = 0.0;
    `
  });

  append('prepare', {
    ...prepareGate.getGate(0),
    invocationCount: count,
    bindings: [
      settings,
      ...bed,
      readControl,
      read('state', state),
      write('medium', medium),
      write('base', base),
      atomicFault
    ],
    declarations: declarations + bedWGSL + getStateWGSL('state') + WAVE_PREPARE_WGSL,
    body: WAVE_PREPARE_BODY
  });
  if (prepared && components) {
    append('components', {
      invocationCount: configuration.maximumComponentCount,
      bindings: [
        settings,
        readControl,
        read('components', components),
        write('prepared', prepared),
        atomicFault
      ],
      declarations: declarations + WAVE_PARSE_COMPONENTS_WGSL,
      body: `if (control[controlOffset + control_planned] == 0u) { return; }\n${WAVE_PARSE_COMPONENTS_BODY}`
    });
  }
  append('arm', {
    invocationCount: 1,
    bindings: [read('fault', fault), writeControl, waveGate.binding],
    declarations: WAVE_CONTROL_WGSL,
    body: /* wgsl */ `
      if (fault[faultOffset] != 0u) { control[controlOffset + control_unstable] = 1u; }
      ${waveGate.disarmWGSL}
      if (control[controlOffset + control_unstable] != 0u) {
        control[controlOffset + control_planned] = 0u;
      }
      if (control[controlOffset + control_planned] != 0u) { ${waveGate.armWGSL} }
    `
  });
  const advance = waveGate.getGate(0);
  const geometry = declarations + WAVE_NEIGHBOURS_WGSL;
  const topology = geometry + WAVE_FACE_READ_WGSL;
  const synthesis = prepared ? [read('prepared', prepared), readControl] : [];
  const readMedium = read('medium', medium);
  const readRates = read('rates', rates);
  const readDrain = read('drain', drain);
  const readBase = read('base', base);
  const readFaces = read('faces', faces);
  const measure = (label: string, current: GraphDataView<'float32'>, stageTime: number) => {
    const input = read('stage', current);
    const stencil = getStateWGSL('stage');
    append(`${label}-faces`, {
      ...advance,
      invocationCount: count,
      bindings: [readMedium, input, write('faces', faces), write('laplacian', laplacian)],
      declarations: geometry + stencil + WAVE_FACE_WGSL,
      body: WAVE_FACE_BODY
    });
    append(`${label}-drain`, {
      ...advance,
      invocationCount: count,
      bindings: [settings, readMedium, input, readFaces, write('drain', drain)],
      declarations: topology + stencil,
      body: WAVE_DRAIN_BODY
    });
    append(`${label}-rates`, {
      ...advance,
      invocationCount: count,
      bindings: [
        settings,
        readMedium,
        input,
        readFaces,
        readDrain,
        ...synthesis,
        write('rates', rates)
      ],
      declarations: topology + stencil + WAVE_DIVERGENCE_WGSL + getWaveRatesWGSL(hasMaker),
      constants: hasMaker ? {STAGE_FRACTION: stageTime} : undefined,
      body: WAVE_RATES_BODY
    });
  };
  let stage = base;
  for (const [stageIndex, stageTime] of STAGE_TIMES.entries()) {
    const label = `stage-${stageIndex + 1}`;
    measure(label, stage, stageTime);
    append(`${label}-source`, {
      ...advance,
      invocationCount: count,
      bindings: [
        readMedium,
        read('stage', stage),
        readFaces,
        readDrain,
        readRates,
        read('laplacian', laplacian),
        write('source', source)
      ],
      declarations: topology + getStateWGSL('stage') + WAVE_DIVERGENCE_WGSL + WAVE_SOURCE_WGSL,
      body: WAVE_SOURCE_BODY
    });
    const solve = (forcing: GraphDataView<'float32'>, phaseFilter: boolean) => {
      const solverLabel = phaseFilter ? `${label}-phase` : label;
      let estimate = forcing;
      const sweeps = getInertiaSweepCount(configuration, phaseFilter);
      const linePasses = getNearshoreWaveLinePassCount(configuration, phaseFilter);
      for (let sweep = 0; sweep < sweeps; sweep++) {
        append(`${solverLabel}-lines-${sweep}`, {
          ...advance,
          invocationCount: count,
          bindings: [
            readMedium,
            read('source', forcing),
            read('estimate', estimate),
            write('line', lines[0])
          ],
          declarations: geometry + WAVE_LINE_WGSL,
          constants: {COUPLED: Number(sweep !== 0), PHASE_FILTER: Number(phaseFilter)},
          body: WAVE_LINE_BODY
        });
        let currentLine = lines[0];
        for (let iteration = 0; iteration < linePasses; iteration++) {
          const nextLine = lines[(iteration + 1) % 2];
          append(`${solverLabel}-line-reduction-${sweep}-${iteration}`, {
            ...advance,
            invocationCount: count,
            bindings: [read('incomingLine', currentLine), write('outgoingLine', nextLine)],
            declarations: declarations + WAVE_REDUCE_LINE_WGSL,
            constants: {LINE_DISTANCE: 2 ** iteration},
            body: WAVE_REDUCE_LINE_BODY
          });
          currentLine = nextLine;
        }
        estimate = (phaseFilter ? filtered : derivative)[sweep % 2];
        append(`${solverLabel}-acceleration-${sweep}`, {
          ...advance,
          invocationCount: count,
          bindings: [read('line', currentLine), write('derivative', estimate)],
          body: WAVE_LINE_SOLUTION_BODY
        });
      }
      return estimate;
    };
    const estimate = solve(solve(source, false), true);
    const nextStage = stageBuffers[stageIndex % 2];
    append(`${label}-blend`, {
      ...advance,
      invocationCount: count,
      bindings: [
        settings,
        readMedium,
        read('stage', stage),
        readBase,
        readRates,
        read('derivative', estimate),
        write('nextStage', nextStage),
        atomicFault
      ],
      declarations:
        geometry +
        getStateWGSL('stage') +
        WAVE_BLEND_DECLARATIONS +
        `fn manningRoughness() -> f32 { return ${manningValue}; }`,
      constants: {STAGE_MIX: STAGE_MIX[stageIndex]},
      body: WAVE_BLEND_BODY
    });
    stage = nextStage;
  }
  measure('trial', stage, 1);
  append('accept', {
    ...advance,
    invocationCount: count,
    bindings: [
      settings,
      readMedium,
      read('stage', stage),
      readRates,
      read('faces', faces),
      write('trial', trial),
      atomicFault
    ],
    declarations: geometry + getStateWGSL('stage') + WAVE_FACE_READ_WGSL,
    body: WAVE_ACCEPT_BODY
  });
  append('complete', {
    invocationCount: 1,
    bindings: [
      settings,
      read('fault', fault),
      writeControl,
      stageGate('commitDispatch', commitGate),
      ...(statsGate ? [stageGate('statsDispatch', statsGate)] : [])
    ],
    declarations: declarations + ADDITION_ROUNDING_ERROR_WGSL,
    body: /* wgsl */ `
      ${gateBody('commitDispatch', commitGate, false)}
      ${statsGate ? gateBody('statsDispatch', statsGate, false) : ''}
      let timeStep = settings[settingsOffset + 1u];
      let clock = bitcast<f32>(control[controlOffset + control_time]);
      let error = bitcast<f32>(control[controlOffset + control_clockError]);
      let increment = timeStep + error;
      let time = clock + increment;
      let planned = control[controlOffset + control_planned] != 0u;
      let failed = fault[faultOffset] != 0u || (planned && !isFiniteValue(time));
      if (failed) { control[controlOffset + control_unstable] = 1u; }
      let committed = planned && !failed;
      control[controlOffset + control_planned] = select(0u, 1u, committed);
      if (committed) {
        control[controlOffset + control_time] = bitcast<u32>(time);
        control[controlOffset + control_clockError] = bitcast<u32>(getAdditionRoundingError(clock, increment, time));
        control[controlOffset + control_level] = bitcast<u32>(settings[settingsOffset]);
        control[controlOffset + control_gaugeSlot] = control[controlOffset + control_gaugeNext];
        control[controlOffset + control_gaugeNext] = (control[controlOffset + control_gaugeSlot] + 1u) % ${gaugeCapacity}u;
        control[controlOffset + control_gaugeCount] = min(${gaugeCapacity}u, control[controlOffset + control_gaugeCount] + 1u);
        ${gateBody('commitDispatch', commitGate, true)}
      }
      ${
        statsGate
          ? /* wgsl */ `
      let statisticsReady = (control[controlOffset + control_statisticFlags] & 1u) != 0u;
      let reset = !statisticsReady ||
        (control[controlOffset + control_frameOK] != 0u && settings[settingsOffset + 7u] == 1.0);
      if (reset) { control[controlOffset + control_statisticCount] = 0u; }
      let samples = control[controlOffset + control_statisticCount];
      let accumulate = committed && settings[settingsOffset + 8u] == 1.0 && samples < ${MAXIMUM_EXACT_SAMPLE_COUNT}u;
      if (accumulate) { control[controlOffset + control_statisticCount] = samples + 1u; }
      control[controlOffset + control_statisticFlags] = 1u | select(0u, 2u, reset) | select(0u, 4u, accumulate);
      if (reset || accumulate) { ${gateBody('statsDispatch', statsGate, true)} }
      `
          : ''
      }
    `
  });
  append('commit', {
    ...commitGate.getGate(0),
    invocationCount: count,
    bindings: [read('trial', trial), write('state', state)],
    body: /* wgsl */ `
      let offset = 5u * index;
      state[stateOffset + offset] = trial[trialOffset + offset];
      state[stateOffset + offset + 1u] = trial[trialOffset + offset + 1u];
      state[stateOffset + offset + 2u] = trial[trialOffset + offset + 2u];
      state[stateOffset + offset + 3u] = trial[trialOffset + offset + 3u];
      state[stateOffset + offset + 4u] = trial[trialOffset + offset + 4u];
    `
  });
  append('publish', {
    invocationCount: count,
    bindings: [
      readControl,
      ...bed,
      read('state', state),
      write('surfaceElevation', output.surfaceElevation),
      write('wet', output.wet),
      write('velocity', output.velocity),
      ...(output.breaking ? [write('breaking', output.breaking)] : [])
    ],
    declarations: declarations + bedWGSL + getStateWGSL('state'),
    body: /* wgsl */ `
      let level = bitcast<f32>(control[controlOffset + control_level]);
      let bed = bedAt(index, level);
      let local = readState(index);
      let ready = control[controlOffset + control_ready] != 0u;
      let isWet = ready && isFiniteValue(bed) && local.x - bed > MINIMUM_WET;
      surfaceElevation[surfaceElevationOffset + index] = select(bed, local.x, isWet);
      wet[wetOffset + index] = select(0u, 1u, isWet);
      let waterVelocity = vec2<f32>(speed(local.x - bed, local.y), speed(local.x - bed, local.z));
      let reportedVelocity = select(vec2<f32>(0.0), waterVelocity, isWet);
      velocity[velocityOffset + 2u * index] = reportedVelocity.x;
      velocity[velocityOffset + 2u * index + 1u] = reportedVelocity.y;
      ${output.breaking ? 'breaking[breakingOffset + index] = select(0.0, local.w, isWet);' : ''}
    `
  });
  append('status', {
    invocationCount: 1,
    bindings: [readControl, write('unstable', output.status.unstable)],
    declarations: WAVE_CONTROL_WGSL,
    body: 'unstable[unstableOffset] = control[controlOffset + control_unstable];'
  });

  if (output.statistics && resident.statistics && statsGate) {
    const statistics = output.statistics;
    append('statistics-accumulate', {
      ...statsGate.getGate(0),
      invocationCount: count,
      bindings: [
        settings,
        readControl,
        read('state', state),
        write('moments', resident.statistics),
        read('surfaceElevation', output.surfaceElevation),
        read('wet', output.wet),
        read('velocity', output.velocity)
      ],
      declarations:
        declarations + getStateWGSL('state') + ADDITION_ROUNDING_ERROR_WGSL + WAVE_SUM_WGSL,
      body: WAVE_STATISTICS_BODY
    });
    append('statistics-publish', {
      ...statsGate.getGate(0),
      invocationCount: count,
      bindings: [
        readControl,
        read('moments', resident.statistics),
        write('significantHeight', statistics.significantHeight),
        write('maximumCrest', statistics.maximumCrest),
        write('breakingShare', statistics.breakingShare),
        write('meanCurrent', statistics.meanCurrent)
      ],
      declarations: declarations,
      body: WAVE_PUBLISH_STATISTICS_BODY
    });
  }
  if (output.gauges) {
    const gauges = output.gauges;
    append('gauges', {
      invocationCount: gauges.cells.length,
      bindings: [
        readControl,
        read('cells', gauges.cells),
        read('surfaceElevation', output.surfaceElevation),
        write('surfaceRing', gauges.surfaceElevation),
        write('timeRing', gauges.time),
        write('cursor', gauges.cursor)
      ],
      declarations,
      body: /* wgsl */ `
        if (index == 0u) {
          cursor[cursorOffset] = control[controlOffset + control_gaugeNext];
          cursor[cursorOffset + 1u] = control[controlOffset + control_gaugeCount];
        }
        if (control[controlOffset + control_planned] == 0u) { return; }
        let slot = control[controlOffset + control_gaugeSlot];
        if (index == 0u) { timeRing[timeRingOffset + slot] = bitcast<f32>(control[controlOffset + control_time]); }
        let cell = cells[cellsOffset + index];
        var surface = getNaN();
        if (cell < CELL_COUNT) { surface = surfaceElevation[surfaceElevationOffset + cell]; }
        surfaceRing[surfaceRingOffset + slot * ${gauges.cells.length}u + index] = surface;
      `
    });
  }
  return nodes;
}

const WAVE_SUM_WGSL = /* wgsl */ `
fn addToSum(previous: vec2<f32>, term: f32) -> vec2<f32> {
  let sum = previous.x + term;
  let remainder = previous.y + getAdditionRoundingError(previous.x, term, sum);
  let high = sum + remainder;
  // Keep the low word bounded by about half an ULP of the high word over long windows.
  return vec2<f32>(high, getAdditionRoundingError(sum, remainder, high));
}
`;

const WAVE_STATISTICS_BODY = /* wgsl */ `
  let flags = control[controlOffset + control_statisticFlags];
  let offset = momentsOffset + index * ${WAVE_STATISTICS_WORDS}u;
  var sampleCount = moments[offset];
  var reference = moments[offset + 1u];
  var mean = moments[offset + 2u];
  var variance = moments[offset + 3u];
  var crest = moments[offset + 4u];
  var hits = moments[offset + 5u];
  var duration = vec2<f32>(moments[offset + 6u], moments[offset + 7u]);
  var columnIntegral = vec2<f32>(moments[offset + 8u], moments[offset + 9u]);
  var rowIntegral = vec2<f32>(moments[offset + 10u], moments[offset + 11u]);
  if ((flags & 2u) != 0u) {
    sampleCount = 0.0;
    reference = 0.0;
    mean = 0.0;
    variance = 0.0;
    crest = getNaN();
    hits = 0.0;
    duration = vec2<f32>(0.0);
    columnIntegral = vec2<f32>(0.0);
    rowIntegral = vec2<f32>(0.0);
  }
  let elevationSample = surfaceElevation[surfaceElevationOffset + index];
  if ((flags & 4u) != 0u && isFiniteValue(elevationSample)) {
    if (sampleCount == 0.0) {
      reference = elevationSample;
      crest = elevationSample;
    }
    sampleCount += 1.0;
    let centered = elevationSample - reference;
    let delta = centered - mean;
    mean += delta / sampleCount;
    variance += (delta * (centered - mean) - variance) / sampleCount;
    crest = max(crest, elevationSample);
    let breaks = wet[wetOffset + index] != 0u && readState(index).w > 0.0;
    hits += select(0.0, 1.0, breaks);
    let dt = settings[settingsOffset + 1u];
    duration = addToSum(duration, dt);
    columnIntegral = addToSum(columnIntegral, dt * velocity[velocityOffset + 2u * index]);
    rowIntegral = addToSum(rowIntegral, dt * velocity[velocityOffset + 2u * index + 1u]);
  }
  moments[offset] = sampleCount;
  moments[offset + 1u] = reference;
  moments[offset + 2u] = mean;
  moments[offset + 3u] = variance;
  moments[offset + 4u] = crest;
  moments[offset + 5u] = hits;
  moments[offset + 6u] = duration.x;
  moments[offset + 7u] = duration.y;
  moments[offset + 8u] = columnIntegral.x;
  moments[offset + 9u] = columnIntegral.y;
  moments[offset + 10u] = rowIntegral.x;
  moments[offset + 11u] = rowIntegral.y;
`;

const WAVE_PUBLISH_STATISTICS_BODY = /* wgsl */ `
  let offset = momentsOffset + index * ${WAVE_STATISTICS_WORDS}u;
  let duration = moments[offset + 6u] + moments[offset + 7u];
  let divisor = select(1.0, duration, duration > 0.0);
  significantHeight[significantHeightOffset + index] = 4.0 * sqrt(max(0.0, moments[offset + 3u]));
  maximumCrest[maximumCrestOffset + index] = moments[offset + 4u];
  breakingShare[breakingShareOffset + index] = moments[offset + 5u] / max(1.0, moments[offset]);
  meanCurrent[meanCurrentOffset + 2u * index] = (moments[offset + 8u] + moments[offset + 9u]) / divisor;
  meanCurrent[meanCurrentOffset + 2u * index + 1u] = (moments[offset + 10u] + moments[offset + 11u]) / divisor;
`;
