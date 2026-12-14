// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import type {CommandEncoder} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNodeWorkloadEstimate,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTerrainRockfallEnsembleOutput} from './gpu-terrain-rockfall-ensemble';
import {
  ROCKFALL_CONTACT_PUBLISH_BODY,
  ROCKFALL_CONTACT_PUBLISH_DECLARATIONS,
  ROCKFALL_RASTER_BODY,
  ROCKFALL_RASTER_DECLARATIONS,
  ROCKFALL_STATUS_FIELDS,
  getRockfallSampleBody,
  getRockfallSampleDeclarations,
  getRockfallStateInitializeBody,
  getRockfallStateWordCount,
  getRockfallStatusBody
} from './terrain-rockfall-ensemble-kernels';
import {ROCKFALL_ENSEMBLE_ID} from './terrain-rockfall-ensemble-parameters';
import {ROCKFALL_CELL_WORDS} from './terrain-rockfall-segments';

type RockfallNodeProps = {
  id: string;
  width: number;
  height: number;
  realizationCount: number;
  maximumIterations: number;
  visitationWordsPerCell: number;
  output: GPUTerrainRockfallEnsembleOutput;
  sweptContact?: {
    maximumIterations: number;
    output: NonNullable<GPUTerrainRockfallEnsembleOutput['contact']>;
  };
  parameters: GraphDataView<'float32'>;
  motion: {
    positions: GraphDataView<'float32x4'>;
    velocities: GraphDataView<'float32x4'>;
    angularVelocities: GraphDataView<'float32x4'>;
    sleepStates: GraphDataView<'float32x4'>;
  };
  physicsStep: {
    workload: GPUCommandGraphNodeWorkloadEstimate;
    encode(commandEncoder: CommandEncoder, step: number): void;
  };
};

export function getRockfallCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RockfallNodeProps
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    realizationCount,
    maximumIterations,
    visitationWordsPerCell,
    motion,
    physicsStep,
    output,
    sweptContact,
    parameters
  } = props;
  const swept = sweptContact !== undefined;
  const cellCount = width * height;
  const operation = ROCKFALL_ENSEMBLE_ID;
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    getRockfallStateWordCount(realizationCount, swept)
  );
  const cellLedger = createTransientView(
    graph,
    `${id}-cell-ledger`,
    'uint32',
    ROCKFALL_CELL_WORDS * cellCount
  );
  const visitation = createTransientView(
    graph,
    `${id}-visitation`,
    'uint32',
    cellCount * visitationWordsPerCell
  );
  const motionBindings = [
    getWGSLKernelBinding('positions', motion.positions),
    getWGSLKernelBinding('velocities', motion.velocities),
    getWGSLKernelBinding('angularVelocities', motion.angularVelocities),
    getWGSLKernelBinding('sleepStates', motion.sleepStates, 'read_write')
  ];
  const sampleDeclarations = getRockfallSampleDeclarations(swept);
  const sampleBody = getRockfallSampleBody(swept);
  const sample = (step: number, gate?: ReturnType<typeof createWGSLDispatchGate<Parameters>>) =>
    createWGSLKernelNode(graph, {
      id: `${id}-sample-${step}`,
      operation,
      variant: 'sample-motion',
      invocationCount: realizationCount,
      ...gate?.getGate(0),
      bindings: [
        ...motionBindings,
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('state', state, 'atomic'),
        getWGSLKernelBinding('cellLedger', cellLedger, 'atomic'),
        getWGSLKernelBinding('visitation', visitation, 'atomic')
      ],
      declarations: sampleDeclarations,
      constants: {
        GRID_WIDTH: width,
        GRID_HEIGHT: height,
        VISIT_WORDS_PER_CELL: visitationWordsPerCell,
        INITIAL_SAMPLE: step === 0 ? 1 : 0,
        ...(sweptContact && {
          REALIZATION_COUNT: realizationCount,
          MAXIMUM_SWEEP_ITERATIONS: sweptContact.maximumIterations
        })
      },
      body: sampleBody
    });

  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-ledger`,
      operation,
      view: cellLedger,
      type: 'u32',
      value: '0u'
    }),
    createFillNode(graph, {
      id: `${id}-clear-visitation`,
      operation,
      view: visitation,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-start-trajectories`,
      operation,
      invocationCount: realizationCount,
      bindings: [getWGSLKernelBinding('state', state, 'read_write')],
      declarations: 'override REALIZATION_COUNT: u32;',
      constants: {REALIZATION_COUNT: realizationCount},
      body: getRockfallStateInitializeBody(swept)
    }),
    sample(0)
  ];

  if (maximumIterations > 0) {
    const gate = createWGSLDispatchGate(graph, {
      id: `${id}-sample-dispatch`,
      operation,
      shapes: [[realizationCount]]
    });
    for (let step = 1; step <= maximumIterations; step++) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-arm-sample-${step}`,
          operation,
          invocationCount: 1,
          bindings: [getWGSLKernelBinding('state', state), gate.binding],
          body: /* wgsl */ `
            if (state[stateOffset] != 0u) {
              ${gate.armWGSL}
            } else {
              ${gate.disarmWGSL}
            }
          `
        }),
        // A pass-independent node may record the already compiled physics graph. The motion
        // resources fence the upstream write against every preceding and following raster sample.
        {
          type: 'copy',
          id: `${id}-advance-${step}`,
          resources: Object.values(motion).map(view => ({
            buffer: view,
            usage: 'storage-read-write' as const
          })),
          workload: {
            operation,
            variant: 'physics-step',
            ...physicsStep.workload
          },
          compile: () => ({encode: ({commandEncoder}) => physicsStep.encode(commandEncoder, step)})
        } satisfies GPUCommandGraphCopyNode<Parameters>,
        sample(step, gate)
      );
    }
  }

  if (sweptContact) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-contact`,
        operation,
        invocationCount: realizationCount,
        bindings: [
          getWGSLKernelBinding('state', state),
          getWGSLKernelBinding(
            'positionAndTime',
            sweptContact.output.positionAndTime,
            'read_write'
          ),
          getWGSLKernelBinding('kineticEnergy', sweptContact.output.kineticEnergy, 'read_write')
        ],
        declarations: ROCKFALL_CONTACT_PUBLISH_DECLARATIONS,
        constants: {REALIZATION_COUNT: realizationCount},
        body: ROCKFALL_CONTACT_PUBLISH_BODY
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-rasters`,
      operation,
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('cellLedger', cellLedger),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('reachProbability', output.reachProbability, 'read_write'),
        getWGSLKernelBinding('maximumKineticEnergy', output.maximumKineticEnergy, 'read_write'),
        getWGSLKernelBinding('passageCounts', output.passageCounts, 'read_write'),
        getWGSLKernelBinding('stoppingCounts', output.stoppingCounts, 'read_write')
      ],
      declarations: ROCKFALL_RASTER_DECLARATIONS,
      constants: {REALIZATION_COUNT: realizationCount},
      body: ROCKFALL_RASTER_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state),
        ...ROCKFALL_STATUS_FIELDS.map(name =>
          getWGSLKernelBinding(name, output.status[name], 'read_write')
        )
      ],
      ...(swept && {
        declarations: 'override REALIZATION_COUNT: u32;',
        constants: {REALIZATION_COUNT: realizationCount}
      }),
      body: getRockfallStatusBody(swept)
    })
  );
  return nodes;
}
