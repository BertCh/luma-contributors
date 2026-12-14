// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphGPUIndirectCondition,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphBufferUse as GraphBufferUse,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUConvolution} from '@luma.gl/graph/gpu-primitives';
import {
  GPUDenseNetwork,
  getGPUDenseNetworkControlValues,
  type GPUDenseNetworkLayer,
  type GPUDenseNetworkLayout
} from '../../analysis-core/dense-network/index';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNeuralCellularAutomatonOutput} from './gpu-neural-cellular-automaton';
import {
  GATHER_NEURAL_CELLULAR_AUTOMATON_PERCEPTION_WGSL,
  getNeuralCellularAutomatonGridDeclarations,
  getNeuralCellularAutomatonInitializeBody,
  getNeuralCellularAutomatonLivenessDeclaration,
  NEURAL_CELLULAR_AUTOMATON_CANDIDATE_DECLARATIONS,
  NEURAL_CELLULAR_AUTOMATON_CANDIDATE_WGSL,
  NEURAL_CELLULAR_AUTOMATON_COMMIT_WGSL,
  PACK_NEURAL_CELLULAR_AUTOMATON_PLANES_WGSL
} from './neural-cellular-automaton-kernels';

// One pack, two direct convolutions, one gather, six dense nodes and one candidate update.
export const NEURAL_CELLULAR_AUTOMATON_PHASE_NODES = 11;

const ADVANCE_DISPATCH_SLOT = NEURAL_CELLULAR_AUTOMATON_PHASE_NODES + 1;
const DISPATCH_WORDS_PER_STEP = 3 * (ADVANCE_DISPATCH_SLOT + 1);
const ARM_DISPATCH_WGSL = /* wgsl */ `
fn armDispatchWords(stepWord: u32, firstWord: u32, endWord: u32) {
  for (var word = firstWord; word < endWord; word++) {
    dispatch[dispatchOffset + stepWord + word] = dispatchTemplate[dispatchTemplateOffset + word];
  }
}
`;

/** Each parity schedule includes space for the last step's commit. */
export function getNeuralCellularAutomatonDispatchWordCount(maximumSteps: number): number {
  return Math.ceil((maximumSteps + 1) / 2) * DISPATCH_WORDS_PER_STEP;
}

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;

export type NeuralCellularAutomatonNodeProps = {
  id: string;
  width: number;
  height: number;
  channelCount: number;
  maximumSteps: number;
  state: FloatView;
  generation: WordView;
  modelParameters: FloatView;
  parameters: WordView;
  output: GPUNeuralCellularAutomatonOutput;
  layers: readonly GPUDenseNetworkLayer[];
  layout: GPUDenseNetworkLayout;
};

function readFloat(name: string, view: FloatView): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read'};
}

function writeFloat(name: string, view: FloatView): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read_write'};
}

function getStepGate(id: string, schedule: WordView, stepIndex: number, slot: number) {
  const wordOffset = Math.floor(stepIndex / 2) * DISPATCH_WORDS_PER_STEP + 3 * slot;
  const condition: GPUCommandGraphGPUIndirectCondition = {
    id: `${id}-step-${stepIndex}-dispatch-${slot}`,
    source: 'gpu',
    mode: 'indirect',
    buffer: schedule.buffer,
    byteOffset: schedule.byteOffset + 4 * wordOffset
  };
  const extraResources: GraphBufferUse[] = [{buffer: schedule, usage: 'indirect'}];
  return {condition, extraResources};
}

export function getNeuralCellularAutomatonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: NeuralCellularAutomatonNodeProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    channelCount,
    maximumSteps,
    state,
    generation,
    modelParameters,
    parameters,
    output,
    layers,
    layout
  } = props;
  const operation = 'GPUNeuralCellularAutomaton';
  const cellCount = width * height;
  const stateLength = cellCount * channelCount;
  const stackedHeight = (height + 1) * channelCount;
  const stackedLength = width * stackedHeight;
  const createFloatScratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const stacked = createFloatScratch('stacked-planes', stackedLength);
  const gradientX = createFloatScratch('gradient-x', stackedLength);
  const gradientY = createFloatScratch('gradient-y', stackedLength);
  const sobelX = createFloatScratch('sobel-x-coefficients', 9);
  const sobelY = createFloatScratch('sobel-y-coefficients', 9);
  const perception = createFloatScratch('perception', 3 * stateLength);
  const prediction = createFloatScratch('prediction', stateLength);
  const candidate = createFloatScratch('candidate-state', stateLength);
  const previouslyAlive = createTransientView(graph, `${id}-previously-alive`, 'uint32', cellCount);
  const runState = createTransientView(graph, `${id}-run-state`, 'uint32', 3);
  const networkComplete = createTransientView(graph, `${id}-network-complete`, 'uint32', 1);
  const networkControlValues = getGPUDenseNetworkControlValues(layout);
  const networkControls = createFloatScratch('network-controls', networkControlValues.length);
  const parametersRead = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  } as const;
  const generationRead = {
    name: 'generation',
    view: generation,
    type: 'u32',
    access: 'read'
  } as const;
  const runStateRead = {name: 'runState', view: runState, type: 'u32', access: 'read'} as const;
  const networkCompleteRead = {
    name: 'networkComplete',
    view: networkComplete,
    type: 'u32',
    access: 'read'
  } as const;
  const previouslyAliveRead = {
    name: 'previouslyAlive',
    view: previouslyAlive,
    type: 'u32',
    access: 'read'
  } as const;

  const kernel = (
    name: string,
    description: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${name}`, operation, ...description});
  const gridDeclarations = getNeuralCellularAutomatonGridDeclarations(width, height, channelCount);
  const convolution = {
    width,
    height: stackedHeight,
    input: stacked,
    kernelWidth: 3,
    kernelHeight: 3,
    strategy: 'direct',
    boundary: 'zero'
  } as const;
  const getPhase = (step: string) =>
    [
      kernel(`${step}-pack-planes`, {
        invocationCount: stackedLength,
        bindings: [readFloat('state', state), writeFloat('stacked', stacked)],
        declarations: gridDeclarations,
        body: PACK_NEURAL_CELLULAR_AUTOMATON_PLANES_WGSL
      }),
      ...new GPUConvolution({
        ...convolution,
        id: `${id}-${step}-sobel-x`,
        kernel: sobelX,
        output: gradientX
      }).getCommandNodes(graph),
      ...new GPUConvolution({
        ...convolution,
        id: `${id}-${step}-sobel-y`,
        kernel: sobelY,
        output: gradientY
      }).getCommandNodes(graph),
      kernel(`${step}-gather-perception`, {
        invocationCount: stateLength,
        bindings: [
          readFloat('stacked', stacked),
          readFloat('gradientX', gradientX),
          readFloat('gradientY', gradientY),
          writeFloat('perception', perception)
        ],
        declarations: gridDeclarations,
        body: GATHER_NEURAL_CELLULAR_AUTOMATON_PERCEPTION_WGSL
      }),
      ...new GPUDenseNetwork({
        id: `${id}-${step}-network`,
        rowCount: cellCount,
        inputWidth: 3 * channelCount,
        layers,
        inputs: perception,
        parameters: modelParameters,
        controls: networkControls,
        output: {predictions: prediction, status: {complete: networkComplete}}
      }).getCommandNodes(graph),
      kernel(`${step}-candidate`, {
        invocationCount: cellCount,
        bindings: [
          readFloat('state', state),
          readFloat('prediction', prediction),
          generationRead,
          parametersRead,
          networkCompleteRead,
          writeFloat('candidate', candidate),
          {...previouslyAliveRead, access: 'read_write'},
          {...runStateRead, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations:
          gridDeclarations +
          getNeuralCellularAutomatonLivenessDeclaration('state') +
          NEURAL_CELLULAR_AUTOMATON_CANDIDATE_DECLARATIONS,
        body: NEURAL_CELLULAR_AUTOMATON_CANDIDATE_WGSL
      })
    ].map(node => {
      const groupCount = node.workload?.maximumWorkgroupCount;
      validateRequirement(
        id,
        node.type === 'compute' &&
          node.condition === undefined &&
          node.workload?.commandCount === 1 &&
          groupCount !== undefined &&
          groupCount > 0,
        'step phase nodes must be unconditional single compute dispatches with a workgroup count'
      );
      // Replanning the padded workgroup count with two placeholder lanes preserves the layout.
      return {node, shape: [2 * groupCount, 2] as const};
    });

  const firstPhase = getPhase('step-0');
  validateRequirement(
    id,
    firstPhase.length === NEURAL_CELLULAR_AUTOMATON_PHASE_NODES,
    `one step phase must declare ${NEURAL_CELLULAR_AUTOMATON_PHASE_NODES} command nodes`
  );
  // A record holds the preceding step's commit, this step's phase, then this step's advance.
  const dispatchTemplate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch-template`,
    operation,
    shapes: [[cellCount], ...firstPhase.map(({shape}) => shape), [1]]
  });
  const scheduleWordCount = getNeuralCellularAutomatonDispatchWordCount(maximumSteps);
  const schedules = (['even', 'odd'] as const).map(parity =>
    createTransientView(
      graph,
      `${id}-dispatch-${parity}`,
      'uint32',
      scheduleWordCount,
      Buffer.STORAGE | Buffer.INDIRECT
    )
  );
  const templateRead = getWGSLKernelBinding('dispatchTemplate', dispatchTemplate.view);
  const nodes = [
    kernel('clear-dispatch', {
      invocationCount: scheduleWordCount,
      bindings: [
        getWGSLKernelBinding('evenDispatch', schedules[0], 'read_write'),
        getWGSLKernelBinding('oddDispatch', schedules[1], 'read_write'),
        dispatchTemplate.binding
      ],
      body: /* wgsl */ `
evenDispatch[evenDispatchOffset + index] = 0u;
oddDispatch[oddDispatchOffset + index] = 0u;
if (index == 0u) { ${dispatchTemplate.armWGSL} }
`
    }),
    kernel('initialize', {
      invocationCount: 1,
      bindings: [
        parametersRead,
        {...runStateRead, access: 'read_write'},
        writeFloat('sobelX', sobelX),
        writeFloat('sobelY', sobelY),
        writeFloat('networkControls', networkControls),
        getWGSLKernelBinding('dispatch', schedules[0], 'read_write'),
        templateRead
      ],
      declarations: IS_FINITE_VALUE_WGSL + ARM_DISPATCH_WGSL,
      body: /* wgsl */ `
${getNeuralCellularAutomatonInitializeBody(maximumSteps, channelCount, networkControlValues)}
if (valid && requestedSteps > 0u) { armDispatchWords(0u, 3u, ${DISPATCH_WORDS_PER_STEP}u); }
`
    })
  ];

  for (let stepIndex = 0; stepIndex < maximumSteps; stepIndex++) {
    const step = `step-${stepIndex}`;
    const phase = stepIndex === 0 ? firstPhase : getPhase(step);
    const schedule = schedules[stepIndex % 2];
    // An advance writes the opposite buffer. WebGPU forbids storage writes to the active
    // indirect buffer, and each later step has untouched slots even when an advance fails.
    const nextSchedule = schedules[(stepIndex + 1) % 2];
    nodes.push(
      ...phase.map(({node}, index) => {
        const {condition, extraResources} = getStepGate(id, schedule, stepIndex, index + 1);
        return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
      }),
      kernel(`${step}-advance`, {
        invocationCount: 1,
        ...getStepGate(id, schedule, stepIndex, ADVANCE_DISPATCH_SLOT),
        bindings: [
          {...runStateRead, access: 'read_write'},
          networkCompleteRead,
          getWGSLKernelBinding('dispatch', nextSchedule, 'read_write'),
          templateRead
        ],
        declarations: ARM_DISPATCH_WGSL,
        body: /* wgsl */ `
if (runState[runStateOffset + 2u] == 0u) { return; }
if (networkComplete[networkCompleteOffset] == 0u) {
  runState[runStateOffset + 2u] = 0u;
  return;
}
let committedSteps = runState[runStateOffset + 1u] + 1u;
runState[runStateOffset + 1u] = committedSteps;
let nextStepWord = (committedSteps / 2u) * ${DISPATCH_WORDS_PER_STEP}u;
armDispatchWords(nextStepWord, 0u, 3u);
if (committedSteps < runState[runStateOffset]) {
  armDispatchWords(nextStepWord, 3u, ${DISPATCH_WORDS_PER_STEP}u);
}
`
      }),
      kernel(`${step}-commit`, {
        invocationCount: cellCount,
        ...getStepGate(id, nextSchedule, stepIndex + 1, 0),
        bindings: [
          readFloat('candidate', candidate),
          previouslyAliveRead,
          parametersRead,
          writeFloat('state', state)
        ],
        declarations: gridDeclarations + getNeuralCellularAutomatonLivenessDeclaration('candidate'),
        body: NEURAL_CELLULAR_AUTOMATON_COMMIT_WGSL
      })
    );
  }

  nodes.push({
    ...kernel('publish', {
      invocationCount: 1,
      bindings: [
        runStateRead,
        {...generationRead, access: 'read_write'},
        {
          name: 'iterationCount',
          view: output.status.iterationCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let committed = runState[runStateOffset + 1u];
generation[generationOffset] += committed;
iterationCount[iterationCountOffset] = committed;
complete[completeOffset] = runState[runStateOffset + 2u];
`
    }),
    dependsOn: [`${id}-step-${maximumSteps - 1}-commit`]
  });
  return nodes;
}
