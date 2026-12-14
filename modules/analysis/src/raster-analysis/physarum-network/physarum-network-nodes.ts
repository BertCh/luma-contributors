// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPURasterNeighborhood} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {GPUPhysarumNetworkProps} from './gpu-physarum-network';
import {
  getPhysarumAgentsWGSL,
  getPhysarumDomainWGSL,
  PHYSARUM_CONTROL_WGSL,
  PHYSARUM_CONTROL_WORD_COUNT,
  PHYSARUM_DECAY_KERNEL,
  PHYSARUM_DEPOSIT_KERNEL
} from './physarum-network-kernels';

const OPERATION = 'GPUPhysarumNetwork';
// GPURasterNeighborhood.addToGraph documents one 8×8 dispatch per stencil.
const NEIGHBORHOOD_TILE_SIZE = 8;
const NEIGHBORHOOD_DISPATCH_SLOT = 2;
const MEAN_COEFFICIENTS = Object.freeze(Array<number>(9).fill(1 / 9));

export function getPhysarumNetworkNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUPhysarumNetworkProps>,
  agentCount: number
): GPUCommandNode<Parameters>[] {
  const {grid, state, maximumSteps, output, mask} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const bind = getWGSLKernelBinding;
  const control = createTransientView(
    graph,
    `${id}-control`,
    'uint32',
    PHYSARUM_CONTROL_WORD_COUNT
  );
  const controlWrite = bind('control', control, 'read_write');
  const gate =
    maximumSteps > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-dispatch`,
          operation: OPERATION,
          shapes: [[agentCount], [cellCount], [1]]
        })
      : undefined;

  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-setup`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('words', props.uint32Parameters),
        bind('step', state.step),
        controlWrite,
        ...(gate ? [gate.binding] : [])
      ],
      declarations: `${PHYSARUM_CONTROL_WGSL}\noverride MAXIMUM_STEPS: u32;`,
      constants: {MAXIMUM_STEPS: maximumSteps},
      body: /* wgsl */ `
  let requested = words[wordsOffset];
  let stepTarget = min(requested, MAXIMUM_STEPS);
  control[controlOffset + STEP_TARGET] = stepTarget;
  control[controlOffset + ITERATION] = 0u;
  control[controlOffset + STARTING_STEP] = step[stepOffset];
  control[controlOffset + SEED] = words[wordsOffset + 1u];
  control[controlOffset + INVALID_COUNT] = 0u;
  control[controlOffset + LIMIT_REACHED] = select(0u, 1u, requested > MAXIMUM_STEPS);
  ${
    gate
      ? /* wgsl */ `
  ${gate.armWGSL}
  dispatch[dispatchOffset + ${3 * NEIGHBORHOOD_DISPATCH_SLOT}u] =
    ${Math.ceil(width / NEIGHBORHOOD_TILE_SIZE)}u;
  dispatch[dispatchOffset + ${3 * NEIGHBORHOOD_DISPATCH_SLOT + 1}u] =
    ${Math.ceil(height / NEIGHBORHOOD_TILE_SIZE)}u;
  if (stepTarget == 0u) {
    ${gate.disarmWGSL}
  }
  `
      : ''
  }
`
    })
  ];

  if (gate) {
    const agentGate = gate.getGate(0);
    const cellGate = gate.getGate(1);
    const neighborhoodGate = gate.getGate(NEIGHBORHOOD_DISPATCH_SLOT);
    const gateNeighborhood = (node: GPUCommandNode<Parameters>): GPUCommandNode<Parameters> => {
      validateRequirement(
        id,
        node.type === 'compute',
        'GPURasterNeighborhood must declare one compute node'
      );
      return {
        ...node,
        condition: neighborhoodGate.condition,
        resources: [...(node.resources ?? []), ...neighborhoodGate.extraResources]
      };
    };
    const domain = createTransientView(graph, `${id}-domain`, 'uint32', cellCount);
    const deposits = createTransientView(graph, `${id}-deposits`, 'uint32', cellCount);
    const combined = createTransientView(graph, `${id}-combined`, 'float32', cellCount);
    const diffused = createTransientView(graph, `${id}-diffused`, 'float32', cellCount);
    const diffusedValidity = createTransientView(
      graph,
      `${id}-diffused-validity`,
      'uint32',
      cellCount
    );
    const attractor =
      props.attractor &&
      getRasterBufferBandNodes(graph, `${id}-attractor`, props.attractor, grid, true);

    const domainRead = bind('domain', domain);
    const atomicDeposits = bind('deposits', deposits, 'atomic');
    const parameters = bind('parameters', props.parameters);
    const trail = state.trail.storage.values;
    const gridConstants = {WIDTH: width, HEIGHT: height};
    nodes.push(...(attractor?.nodes.map(gateNeighborhood) ?? []));
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-domain`,
        operation: OPERATION,
        invocationCount: cellCount,
        ...cellGate,
        bindings: [
          bind('domain', domain, 'read_write'),
          atomicDeposits,
          ...(mask ? [bind('mask', mask)] : []),
          ...(state.trail.validity ? [bind('trailValidity', state.trail.validity)] : []),
          ...(output.validity ? [bind('validity', output.validity, 'read_write')] : [])
        ],
        constants: gridConstants,
        ...getPhysarumDomainWGSL(
          Boolean(mask),
          Boolean(state.trail.validity),
          Boolean(output.validity)
        )
      })
    );

    const agentKernel = getPhysarumAgentsWGSL(Boolean(attractor));
    for (let round = 0; round < maximumSteps; round++) {
      const roundId = `${id}-step-${round}`;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${roundId}-agents`,
          operation: OPERATION,
          invocationCount: agentCount,
          ...agentGate,
          bindings: [
            bind('positions', state.positions, 'read_write'),
            bind('headings', state.headings, 'read_write'),
            bind('trail', trail),
            domainRead,
            atomicDeposits,
            parameters,
            bind('control', control, 'atomic'),
            ...(attractor ? [bind('attractor', attractor.band.storage.values)] : [])
          ],
          constants: gridConstants,
          ...agentKernel
        })
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${roundId}-combine-deposits`,
          operation: OPERATION,
          invocationCount: cellCount,
          ...cellGate,
          bindings: [
            atomicDeposits,
            domainRead,
            bind('trail', trail),
            bind('combined', combined, 'read_write')
          ],
          ...PHYSARUM_DEPOSIT_KERNEL
        })
      );
      nodes.push(
        ...captureGraphCommandNodes(graph, () =>
          new GPURasterNeighborhood({
            id: `${roundId}-diffuse`,
            width,
            height,
            input: {id: 'combined', format: 'float32', storage: {kind: 'buffer', values: combined}},
            output: diffused,
            outputValidity: diffusedValidity,
            radius: 1,
            kernel: MEAN_COEFFICIENTS,
            borderMode: 'constant',
            borderValue: 0
          }).addToGraph(graph)
        ).map(gateNeighborhood)
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${roundId}-decay`,
          operation: OPERATION,
          invocationCount: cellCount,
          ...cellGate,
          bindings: [
            domainRead,
            parameters,
            bind('combined', combined),
            bind('diffused', diffused),
            bind('trail', trail, 'read_write')
          ],
          ...PHYSARUM_DECAY_KERNEL
        })
      );
      // A gate writer cannot itself read the same buffer as indirect arguments. Idle
      // controllers return immediately. Agent and raster dispatches use the indirect gate.
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${roundId}-advance`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [controlWrite, gate.binding],
          declarations: PHYSARUM_CONTROL_WGSL,
          body: /* wgsl */ `
  let completed = control[controlOffset + ITERATION];
  let stepTarget = control[controlOffset + STEP_TARGET];
  if (completed >= stepTarget) { return; }
  let advanced = completed + 1u;
  control[controlOffset + ITERATION] = advanced;
  if (advanced == stepTarget) {
    ${gate.disarmWGSL}
  }
`
        })
      );
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('control', control),
        bind('step', state.step, 'read_write'),
        bind('iterationCount', output.status.iterationCount, 'read_write'),
        bind('converged', output.status.converged, 'read_write'),
        bind('iterationLimitReached', output.status.iterationLimitReached, 'read_write'),
        bind('invalidCount', output.status.invalidCount, 'read_write')
      ],
      declarations: PHYSARUM_CONTROL_WGSL,
      body: /* wgsl */ `
  let completed = control[controlOffset + ITERATION];
  step[stepOffset] = control[controlOffset + STARTING_STEP] + completed;
  iterationCount[iterationCountOffset] = completed;
  converged[convergedOffset] = 0u;
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + LIMIT_REACHED];
  invalidCount[invalidCountOffset] = control[controlOffset + INVALID_COUNT];
`
    })
  );
  return nodes;
}
