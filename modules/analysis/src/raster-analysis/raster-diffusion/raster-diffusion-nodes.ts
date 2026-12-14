// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as bind
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {GPURasterDiffusionProps} from './gpu-raster-diffusion';
import {
  DIFFUSION_CONTROL_LENGTH,
  DIFFUSION_CONTROL_WGSL,
  DIFFUSION_DOMAIN_WGSL,
  DIFFUSION_SETTINGS_LENGTH,
  DIFFUSION_SETTINGS_WGSL,
  getDiffusionDomainWGSL,
  getDiffusionSetupWGSL,
  getDiffusionUpdateWGSL,
  getDiffusionWeightsWGSL
} from './raster-diffusion-kernels';

import {getRasterDiffusionMassNodes} from './raster-diffusion-mass-nodes';
import {
  GPU_RASTER_DIFFUSION_EXPLICIT_MAXIMUM_COURANT,
  GPU_RASTER_DIFFUSION_IMPLICIT_MAXIMUM_COURANT
} from './raster-diffusion-parameters';

const OPERATION = 'GPURasterDiffusion';

/** Declares all persistent-state updates against caller-owned views. @internal */
export function getRasterDiffusionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterDiffusionProps,
  minimumCellSize: number
): GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const state = props.state.storage.values;
  const alternate = output.alternate;
  const implicit = props.method === 'implicit-jacobi';
  const hasMass = Boolean(output.massBalance || output.status.massConserved);
  const diffusivityBand =
    props.diffusivity &&
    getRasterBufferBandNodes(graph, `${id}-diffusivity`, props.diffusivity, grid, true);
  const sourceBand =
    props.source && getRasterBufferBandNodes(graph, `${id}-source`, props.source, grid, true);
  const diffusivity = diffusivityBand?.band.storage.values;
  const source = sourceBand?.band.storage.values;
  const settings = createTransientView(
    graph,
    `${id}-settings`,
    'float32',
    DIFFUSION_SETTINGS_LENGTH
  );
  const control = createTransientView(graph, `${id}-control`, 'uint32', DIFFUSION_CONTROL_LENGTH);
  const domain = createTransientView(graph, `${id}-domain`, 'uint32', cellCount);
  const forcing = createTransientView(graph, `${id}-forcing`, 'float32', cellCount);
  const faces = createTransientView(graph, `${id}-faces`, 'float32', 4 * cellCount);
  const evolutionGate = createWGSLDispatchGate(graph, {
    id: `${id}-evolution-dispatch`,
    operation: OPERATION,
    shapes: [[cellCount]]
  });
  const settingsRead = bind('settings', settings);
  const controlAtomic = bind('control', control, 'atomic');
  const controlRead = bind('control', control);
  const domainRead = bind('domain', domain);
  const forcingRead = bind('forcing', forcing);
  const stateRead = bind('state', state);
  const gridConstants = {WIDTH: width, HEIGHT: height};

  const nodes: GPUCommandNode<Parameters>[] = [
    ...(diffusivityBand?.nodes ?? []),
    ...(sourceBand?.nodes ?? []),
    createWGSLKernelNode(graph, {
      id: `${id}-setup`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('parameters', props.parameters),
        bind('settings', settings, 'read_write'),
        controlAtomic
      ],
      constants: {
        MAXIMUM_TIME_STEP: Math.fround(props.maximumTimeStep),
        MAXIMUM_DIFFUSIVITY: Math.fround(props.maximumDiffusivity),
        MINIMUM_CELL_SIZE: minimumCellSize
      },
      ...getDiffusionSetupWGSL(Boolean(diffusivity))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-domain`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        stateRead,
        settingsRead,
        controlAtomic,
        bind('domain', domain, 'read_write'),
        bind('forcing', forcing, 'read_write'),
        ...(props.state.validity ? [bind('validity', props.state.validity)] : []),
        ...(diffusivity ? [bind('diffusivity', diffusivity)] : []),
        ...(source ? [bind('sourceRate', source)] : [])
      ],
      constants: props.boundary === 'dirichlet' ? gridConstants : undefined,
      ...getDiffusionDomainWGSL({
        hasValidity: Boolean(props.state.validity),
        hasDiffusivity: Boolean(diffusivity),
        hasSource: Boolean(source),
        dirichlet: props.boundary === 'dirichlet'
      })
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-enable-face-weights`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [controlRead, evolutionGate.binding],
      declarations: DIFFUSION_CONTROL_WGSL,
      body: `if (control[controlOffset + INVALID_COUNT] == 0u) {
        ${evolutionGate.armWGSL}
      } else {
        ${evolutionGate.disarmWGSL}
      }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-face-weights`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        domainRead,
        settingsRead,
        controlAtomic,
        bind('faces', faces, 'read_write'),
        ...(diffusivity ? [bind('diffusivity', diffusivity)] : [])
      ],
      ...getDiffusionWeightsWGSL(Boolean(diffusivity)),
      constants: {
        ...gridConstants,
        MAXIMUM_WEIGHT: implicit
          ? GPU_RASTER_DIFFUSION_IMPLICIT_MAXIMUM_COURANT
          : GPU_RASTER_DIFFUSION_EXPLICIT_MAXIMUM_COURANT
      },
      ...evolutionGate.getGate(0)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-face-weights`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [controlRead, evolutionGate.binding],
      declarations: DIFFUSION_CONTROL_WGSL,
      body: `if (control[controlOffset + INVALID_COUNT] != 0u) {
        ${evolutionGate.disarmWGSL}
      }`
    })
  ];

  const mass =
    hasMass &&
    getRasterDiffusionMassNodes(graph, id, {
      state,
      domain,
      forcing,
      settings,
      control,
      output,
      stepCount: props.stepCount
    });
  if (mass) nodes.push(mass.snapshot);

  const trial = implicit && createTransientView(graph, `${id}-jacobi-trial`, 'float32', cellCount);
  const solveGate =
    implicit &&
    createWGSLDispatchGate(graph, {
      id: `${id}-solve-dispatch`,
      operation: OPERATION,
      shapes: [[cellCount]]
    });
  const maximumIterations = props.maximumIterations ?? 0;
  for (let stepIndex = 0; stepIndex < props.stepCount; stepIndex++) {
    const stepId = `${id}-step-${stepIndex}`;
    if (trial && solveGate) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-begin-jacobi`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [controlAtomic, solveGate.binding],
          declarations: DIFFUSION_CONTROL_WGSL,
          body: `
  if (atomicLoad(&control[controlOffset + INVALID_COUNT]) != 0u) {
    ${solveGate.disarmWGSL}
    return;
  }
  atomicStore(&control[controlOffset + LOCAL_ITERATIONS], 0u);
  atomicStore(&control[controlOffset + CHANGED], 0u);
  atomicStore(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);
  atomicStore(&control[controlOffset + SOLVING], 1u);
  ${solveGate.armWGSL}`
        }),
        createWGSLKernelNode(graph, {
          id: `${stepId}-initial-guess`,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            stateRead,
            settingsRead,
            domainRead,
            bind('alternate', alternate, 'read_write')
          ],
          declarations: `${DIFFUSION_DOMAIN_WGSL}\n${DIFFUSION_SETTINGS_WGSL}`,
          body: `
  alternate[alternateOffset + index] = select(state[stateOffset + index],
    settings[settingsOffset + BOUNDARY_VALUE], domain[domainOffset + index] == PINNED);`,
          ...evolutionGate.getGate(0)
        })
      );

      // Evaluate the current guess's residual before accepting another update. The last
      // evaluation checks the final budgeted guess, including the zero-budget case.
      for (let iterationIndex = 0; iterationIndex <= maximumIterations; iterationIndex++) {
        const even = iterationIndex % 2 === 0;
        const iterationId = `${stepId}-jacobi-${iterationIndex}`;
        nodes.push(
          createWGSLKernelNode(graph, {
            id: iterationId,
            operation: OPERATION,
            invocationCount: cellCount,
            bindings: [
              stateRead,
              bind('estimate', even ? alternate : trial),
              bind('candidate', even ? trial : alternate, 'read_write'),
              domainRead,
              forcingRead,
              bind('faces', faces),
              settingsRead,
              controlAtomic
            ],
            constants: gridConstants,
            ...getDiffusionUpdateWGSL(true),
            ...solveGate.getGate(0)
          }),
          createWGSLKernelNode(graph, {
            id: `${iterationId}-gate`,
            operation: OPERATION,
            invocationCount: 1,
            bindings: [controlAtomic, solveGate.binding],
            declarations: `${DIFFUSION_CONTROL_WGSL}\noverride HAS_BUDGET: u32;`,
            constants: {HAS_BUDGET: Number(iterationIndex < maximumIterations)},
            body: `
  if (atomicLoad(&control[controlOffset + SOLVING]) == 0u) { return; }
  let valid = atomicLoad(&control[controlOffset + INVALID_COUNT]) == 0u;
  let changed = atomicExchange(&control[controlOffset + CHANGED], 0u) != 0u;
  let candidateInvalidCount = atomicExchange(&control[controlOffset + CANDIDATE_INVALID_COUNT], 0u);
  if (valid && changed && HAS_BUDGET != 0u) {
    if (candidateInvalidCount == 0u) {
      atomicAdd(&control[controlOffset + LOCAL_ITERATIONS], 1u);
      return;
    }
    atomicAdd(&control[controlOffset + INVALID_COUNT], candidateInvalidCount);
  } else if (valid && changed) {
    atomicStore(&control[controlOffset + LIMIT_REACHED], 1u);
  }
  atomicStore(&control[controlOffset + SOLVING], 0u);
  ${solveGate.disarmWGSL}`
          })
        );
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-publish-guess`,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            controlRead,
            bind('alternate', alternate),
            bind('trial', trial),
            bind('state', state, 'read_write')
          ],
          declarations: DIFFUSION_CONTROL_WGSL,
          body: `
  if (control[controlOffset + INVALID_COUNT] != 0u) { return; }
  let odd = (control[controlOffset + LOCAL_ITERATIONS] & 1u) != 0u;
  state[stateOffset + index] = select(alternate[alternateOffset + index], trial[trialOffset + index], odd);`,
          ...evolutionGate.getGate(0)
        })
      );
    } else {
      const even = stepIndex % 2 === 0;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: stepId,
          operation: OPERATION,
          invocationCount: cellCount,
          bindings: [
            bind('estimate', even ? state : alternate),
            bind('candidate', even ? alternate : state, 'read_write'),
            domainRead,
            forcingRead,
            bind('faces', faces),
            settingsRead,
            controlAtomic
          ],
          constants: gridConstants,
          ...getDiffusionUpdateWGSL(false),
          ...evolutionGate.getGate(0)
        })
      );
    }

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${stepId}-finish`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [controlAtomic, evolutionGate.binding],
        declarations: DIFFUSION_CONTROL_WGSL,
        body: `
  if (atomicLoad(&control[controlOffset + INVALID_COUNT]) != 0u) {
    ${evolutionGate.disarmWGSL}
    return;
  }
  atomicAdd(&control[controlOffset + COMPLETED_STEPS], 1u);
  atomicAdd(&control[controlOffset + TOTAL_ITERATIONS], ${
    implicit ? 'atomicLoad(&control[controlOffset + LOCAL_ITERATIONS])' : '1u'
  });`
      })
    );
  }

  if (!implicit) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-current`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [controlRead, bind('alternate', alternate), bind('state', state, 'read_write')],
        declarations: DIFFUSION_CONTROL_WGSL,
        body: `
  if ((control[controlOffset + COMPLETED_STEPS] & 1u) != 0u) {
    state[stateOffset + index] = alternate[alternateOffset + index];
  }`
      })
    );
  }

  const status = output.status;
  const statusFields = {
    converged: 'u32(completeResult)',
    complete: 'u32(completeResult)',
    iterationCount: 'control[controlOffset + TOTAL_ITERATIONS]',
    iterationLimitReached: 'limitReached',
    approximation: 'limitReached',
    invalidCount: 'rejectedCount'
  };
  const requestedStatus = Object.entries(statusFields).flatMap(([name, value]) => {
    const view = status[name as keyof typeof statusFields];
    return view ? [{name, value, view}] : [];
  });
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        controlRead,
        ...requestedStatus.map(({name, view}) => bind(name, view, 'read_write'))
      ],
      declarations: DIFFUSION_CONTROL_WGSL,
      body: `
  let rejectedCount = control[controlOffset + INVALID_COUNT];
  let limitReached = control[controlOffset + LIMIT_REACHED];
  let completeResult = rejectedCount == 0u && limitReached == 0u;
  ${requestedStatus.map(({name, value}) => `${name}[${name}Offset] = ${value};`).join('\n  ')}`
    })
  );

  if (mass) nodes.push(...mass.massNodes);
  return nodes;
}
