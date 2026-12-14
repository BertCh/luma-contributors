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
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPURasterSuperpixelRefinement,
  GPURasterSuperpixelsProps
} from './gpu-raster-superpixels';
import {getSuperpixelRefinementNodes} from './superpixel-refinement-nodes';
import {COMPONENT_STATE_WGSL, getSuperpixelConnectivityNodes} from './superpixels-connectivity';
import {
  ASSIGN_BODY,
  ASSIGN_WGSL,
  CENTROID_BODY,
  CENTROID_WGSL,
  COMPACTNESS_WGSL,
  getSuperpixelGridWGSL,
  NO_LABEL,
  SEED_BODY,
  STATE_WGSL,
  STORE_CENTER_WGSL,
  VALID_FLOAT_WGSL
} from './superpixels-kernels';
import {
  DEFAULT_SUPERPIXEL_CONNECTIVITY_ITERATIONS,
  getSuperpixelNoDataFlagWord,
  SUPERPIXEL_CENTER_WORDS,
  SUPERPIXEL_STATE_WORDS,
  SUPERPIXEL_WORKGROUP_SIZE
} from './superpixels-parameters';

export function getRasterSuperpixelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: GPURasterSuperpixelsProps & {
    maximumIterations: number;
    refinement?: Required<GPURasterSuperpixelRefinement>;
  },
  cellCount: number,
  seedCount: number
): GPUCommandNode<Parameters>[] {
  const {
    grid,
    parameters,
    bands,
    seedSpacing,
    connectivity,
    maximumConnectivityIterations = DEFAULT_SUPERPIXEL_CONNECTIVITY_ITERATIONS,
    maximumIterations,
    refinement,
    output
  } = props;
  const features = createTransientView(
    graph,
    `${id}-features`,
    'float32',
    cellCount * bands.length
  );
  const featureValidity = createTransientView(graph, `${id}-feature-validity`, 'uint32', cellCount);
  const assignments = createTransientView(graph, `${id}-assignments`, 'uint32', cellCount);
  const centers = createTransientView(
    graph,
    `${id}-centers`,
    'float32',
    seedCount * SUPERPIXEL_CENTER_WORDS
  );
  const state = createTransientView(graph, `${id}-state`, 'uint32', SUPERPIXEL_STATE_WORDS);
  const workgroupSize = SUPERPIXEL_WORKGROUP_SIZE;
  const centroidInvocationCount = seedCount * workgroupSize;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-gate`,
    operation,
    shapes: [
      [cellCount, workgroupSize],
      [centroidInvocationCount, workgroupSize]
    ]
  });
  const gridWGSL = getSuperpixelGridWGSL(grid.width, grid.height, seedSpacing, bands.length);
  const kernel = (
    suffix: string,
    settings: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'workgroupSize'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation, workgroupSize, ...settings});

  const readFeatures = read('features', features, 'f32');
  const readValidity = read('featureValidity', featureValidity);
  const readAssignments = read('assignments', assignments);
  const writeCenters = write('centers', centers, 'f32');
  const readParameters = read('parameters', parameters, 'f32');
  const nodes = bands.map((band, bandIndex) => {
    const noDataFlagWord = getSuperpixelNoDataFlagWord(bandIndex);
    const hasPreviousBand = bandIndex > 0;
    return kernel(`band-${bandIndex}`, {
      variant: 'gather-feature-band',
      invocationCount: cellCount,
      bindings: [
        read('bandValues', band.storage.values, 'f32'),
        readParameters,
        ...(band.validity ? [read('bandValidity', band.validity)] : []),
        write('features', features, 'f32'),
        write('featureValidity', featureValidity),
        ...(!hasPreviousBand ? [write('assignments', assignments)] : [])
      ],
      declarations: VALID_FLOAT_WGSL,
      body: `let value = bandValues[bandValuesOffset + index];
  let usable = acceptsMagnitude(value)
    ${band.validity ? '&& bandValidity[bandValidityOffset + index] != 0u' : ''}
    && (parameters[parametersOffset + ${noDataFlagWord}u] == 0.0 ||
        value != parameters[parametersOffset + ${noDataFlagWord + 1}u])
    ${hasPreviousBand ? '&& featureValidity[featureValidityOffset + index] != 0u' : ''};
  features[featuresOffset + index * ${bands.length}u + ${bandIndex}u] = select(0.0, value, usable);
  featureValidity[featureValidityOffset + index] = u32(usable);
  ${hasPreviousBand ? '' : `assignments[assignmentsOffset + index] = ${NO_LABEL};`}`
    });
  });

  nodes.push(
    kernel('seed', {
      variant: 'grid-seed-initialization',
      invocationCount: seedCount,
      bindings: [readFeatures, readValidity, writeCenters],
      declarations: gridWGSL + STORE_CENTER_WGSL,
      body: SEED_BODY
    }),
    kernel('start', {
      variant: 'iteration-start',
      invocationCount: 1,
      bindings: [readParameters, write('state', state), gate.binding],
      declarations: COMPACTNESS_WGSL + STATE_WGSL,
      body: `let compactness = parameters[parametersOffset];
  let usable = acceptsCompactness(compactness);
  state[stateOffset + PARAMETERS_VALID] = u32(usable);
  state[stateOffset + CONVERGED] = 0u;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + CHANGED] = 0u;
  ${gate.armWGSL}
  if (!usable) { ${gate.disarmWGSL} }`
    })
  );
  // The indirect dimensions must be initialized even on an invalid first submission.
  // The start pass arms both triples before optionally setting their x dimensions to zero.
  const assignmentGate = gate.getGate(0);
  const centroidGate = gate.getGate(1);
  for (let round = 0; round < maximumIterations; round++) {
    nodes.push(
      kernel(`assign-${round}`, {
        ...assignmentGate,
        variant: 'assign-neighboring-seeds',
        invocationCount: cellCount,
        guardIndex: false,
        bindings: [
          readFeatures,
          readValidity,
          read('centers', centers, 'f32'),
          readParameters,
          write('assignments', assignments),
          write('state', state, 'atomic<u32>')
        ],
        declarations: gridWGSL + STATE_WGSL + ASSIGN_WGSL,
        body: ASSIGN_BODY
      }),
      kernel(`centroid-${round}`, {
        ...centroidGate,
        variant: 'recompute-centers',
        invocationCount: centroidInvocationCount,
        guardIndex: false,
        bindings: [readFeatures, readAssignments, writeCenters],
        declarations: gridWGSL + STORE_CENTER_WGSL + CENTROID_WGSL,
        body: CENTROID_BODY
      }),
      kernel(`advance-${round}`, {
        variant: 'iteration-advance',
        invocationCount: 1,
        bindings: [write('state', state), gate.binding],
        declarations: STATE_WGSL,
        body: `if (dispatch[dispatchOffset] != 0u) {
    state[stateOffset + ITERATION_COUNT] += 1u;
    if (state[stateOffset + CHANGED] == 0u) {
      state[stateOffset + CONVERGED] = 1u;
      ${gate.disarmWGSL}
    }
    state[stateOffset + CHANGED] = 0u;
  }`
      })
    );
  }

  const component =
    connectivity === 4
      ? getSuperpixelConnectivityNodes(
          graph,
          `${id}-connectivity`,
          operation,
          grid.width,
          maximumConnectivityIterations,
          assignments,
          state
        )
      : undefined;
  if (component) nodes.push(...component.nodes);
  nodes.push(
    kernel('publish-labels', {
      variant: 'publish-superpixel-raster',
      invocationCount: cellCount,
      bindings: [
        component ? read('sourceLabels', component.parents) : read('sourceLabels', assignments),
        write('labels', output.labels),
        write('validity', output.validity)
      ],
      body: `let label = sourceLabels[sourceLabelsOffset + index];
  labels[labelsOffset + index] = label;
  validity[validityOffset + index] = u32(label != ${NO_LABEL});`
    }),
    kernel('publish-status', {
      variant: 'publish-superpixel-status',
      invocationCount: 1,
      bindings: [
        read('state', state),
        ...(component ? [read('componentState', component.state)] : []),
        write('iterationCount', output.status.iterationCount),
        write('converged', output.status.converged),
        write('iterationLimitReached', output.status.iterationLimitReached),
        write('complete', output.status.complete),
        write('approximation', output.status.approximation)
      ],
      declarations: STATE_WGSL + (component ? COMPONENT_STATE_WGSL : ''),
      body: `let usable = state[stateOffset + PARAMETERS_VALID] != 0u;
  let stable = state[stateOffset + CONVERGED] != 0u
    ${component ? '&& componentState[componentStateOffset + COMPONENT_CONVERGED] != 0u' : ''};
  let rounds = state[stateOffset + ITERATION_COUNT]
    ${component ? '+ componentState[componentStateOffset + COMPONENT_ROUNDS]' : ''};
  iterationCount[iterationCountOffset] = rounds;
  converged[convergedOffset] = u32(usable && stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !stable);
  complete[completeOffset] = u32(usable && stable);
  approximation[approximationOffset] = u32(usable);`
    })
  );
  if (refinement && component && output.refinement) {
    nodes.push(
      ...getSuperpixelRefinementNodes(graph, id, operation, {
        width: grid.width,
        refinement,
        output: output.refinement,
        regions: component.parents,
        clusteringState: state,
        componentState: component.state
      })
    );
  }
  return nodes;
}

function read(
  name: string,
  view: WGSLKernelBinding['view'],
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: WGSLKernelBinding['view'],
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}
