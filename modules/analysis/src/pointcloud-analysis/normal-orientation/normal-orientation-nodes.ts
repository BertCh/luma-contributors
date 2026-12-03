// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointCloudNormalOrientationProps} from './gpu-pointcloud-normal-orientation';
import {
  getNormalOrientationDeclarations,
  getNormalOrientationInitializeRowsBody,
  getNormalOrientationReadEndpointsWGSL,
  NORMAL_ORIENTATION_AXIS_WGSL,
  NORMAL_ORIENTATION_BUILD_EDGES_BODY,
  NORMAL_ORIENTATION_CHOOSE_COST_BODY,
  NORMAL_ORIENTATION_CHOOSE_SLOT_BODY,
  NORMAL_ORIENTATION_COMMIT_BODY,
  NORMAL_ORIENTATION_JUMP_BODY,
  NORMAL_ORIENTATION_LINK_BODY,
  NORMAL_ORIENTATION_PUBLISH_ROWS_BODY,
  NORMAL_ORIENTATION_READ_AXIS_WGSL,
  NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL,
  NORMAL_ORIENTATION_READ_NORMAL_WORDS_WGSL
} from './normal-orientation-kernels';
import {
  getNormalOrientationDepth,
  NORMAL_ORIENTATION_STATUS_FIELDS
} from './normal-orientation-parameters';
import {NORMAL_ORIENTATION_DOT_SIGN_WGSL} from './normal-orientation-sign-wgsl';

const OPERATION = 'GPUPointCloudNormalOrientation';
const ROW_DISPATCH = 0;
const SLOT_DISPATCH = 1;

/** Declares the signed Borůvka passes after validation and device preflight. */
export function getPointCloudNormalOrientationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudNormalOrientationProps,
  roundCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {normals, neighbors, euclideanTreeEdges, featureStatus, output} = props;
  const pointCount = normals.length;
  const slotCount = neighbors.indices.length + (euclideanTreeEdges?.length ?? 0);
  const statusBindings = NORMAL_ORIENTATION_STATUS_FIELDS.map(field =>
    getWGSLKernelBinding(field, output.status[field], 'read_write')
  );
  if (pointCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-publish-empty`,
        operation: OPERATION,
        variant: 'publish-empty',
        invocationCount: 1,
        bindings: statusBindings,
        body: NORMAL_ORIENTATION_STATUS_FIELDS.map(
          field =>
            `${field}[${field}Offset] = ${field === 'complete' || field === 'converged' ? 1 : 0}u;`
        ).join('\n')
      })
    ];
  }

  const nodes: GPUCommandNode<Parameters>[] = [];
  const declarations = getNormalOrientationDeclarations(pointCount, neighbors.capacity);
  const addNode = (
    name: string,
    variant: string,
    invocationCount: number,
    bindings: readonly WGSLKernelBinding[],
    body: string,
    extraDeclarations = '',
    condition?: Pick<WGSLKernelProps<Parameters>, 'condition' | 'extraResources'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        variant,
        invocationCount,
        bindings,
        declarations: `${declarations}\n${extraDeclarations}`,
        body,
        ...condition
      })
    );
  };

  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [[pointCount], [slotCount]]
  });
  const rowGate = dispatch.getGate(ROW_DISPATCH);
  const slotGate = dispatch.getGate(SLOT_DISPATCH);
  const state = createTransientView(graph, `${id}-state`, 'uint32', 4);
  const axes = createTransientView(graph, `${id}-unit-axes`, 'float32x3', pointCount);
  const components = createTransientView(graph, `${id}-components`, 'uint32', pointCount);
  const anchors = createTransientView(graph, `${id}-anchors`, 'uint32', pointCount);
  const edgeWords = createTransientView(graph, `${id}-edge-words`, 'uint32', slotCount);
  const sourceNormals = getWGSLKernelBinding('normals', normals);
  const endpointBindings = [
    getWGSLKernelBinding('indices', neighbors.indices),
    ...(euclideanTreeEdges?.length
      ? [getWGSLKernelBinding('euclideanTreeEdges', euclideanTreeEdges)]
      : [])
  ];
  const readEndpoints = getNormalOrientationReadEndpointsWGSL(Boolean(euclideanTreeEdges?.length));
  const counts = getWGSLKernelBinding('counts', neighbors.counts);
  const readAxes = getWGSLKernelBinding('axes', axes);
  const readComponents = getWGSLKernelBinding('components', components);
  const writeComponents = getWGSLKernelBinding('components', components, 'read_write');
  const atomicState = getWGSLKernelBinding('state', state, 'atomic');
  const writeState = getWGSLKernelBinding('state', state, 'read_write');
  const edgeInputs = [
    ...endpointBindings,
    readComponents,
    getWGSLKernelBinding('edgeWords', edgeWords)
  ];

  addNode(
    'start',
    'start',
    1,
    [writeState, dispatch.binding],
    /* wgsl */ `
state[stateOffset + PENDING] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + CANDIDATE_OVERFLOW] = 0u;
state[stateOffset + INPUT_INCOMPLETE] = 0u;
${dispatch.armWGSL}`
  );

  addNode(
    'initialize-rows',
    'initialize-rows',
    pointCount,
    [
      sourceNormals,
      counts,
      ...(neighbors.status ? [getWGSLKernelBinding('neighborhoodStatus', neighbors.status)] : []),
      ...(featureStatus ? [getWGSLKernelBinding('featureStatus', featureStatus)] : []),
      getWGSLKernelBinding('axes', axes, 'read_write'),
      writeComponents,
      getWGSLKernelBinding('anchors', anchors, 'read_write'),
      atomicState
    ],
    getNormalOrientationInitializeRowsBody(Boolean(neighbors.status), Boolean(featureStatus)),
    NORMAL_ORIENTATION_AXIS_WGSL
  );

  addNode(
    'build-edges',
    'build-edges',
    slotCount,
    [
      ...endpointBindings,
      counts,
      readAxes,
      {...sourceNormals, name: 'normalWords', type: 'u32'},
      getWGSLKernelBinding('edgeWords', edgeWords, 'read_write'),
      atomicState
    ],
    NORMAL_ORIENTATION_BUILD_EDGES_BODY,
    [
      readEndpoints,
      NORMAL_ORIENTATION_READ_AXIS_WGSL,
      NORMAL_ORIENTATION_READ_NORMAL_WORDS_WGSL,
      NORMAL_ORIENTATION_DOT_SIGN_WGSL
    ].join('\n')
  );

  if (roundCount > 0) {
    const depth = getNormalOrientationDepth(pointCount);
    const bestCosts = createTransientView(graph, `${id}-best-costs`, 'uint32', pointCount);
    const bestSlots = createTransientView(graph, `${id}-best-slots`, 'uint32', pointCount);
    const parentFirst = createTransientView(graph, `${id}-parent-first`, 'uint32', pointCount);
    const parentSecond = createTransientView(graph, `${id}-parent-second`, 'uint32', pointCount);
    const readBestCosts = getWGSLKernelBinding('bestCosts', bestCosts);
    const readBestSlots = getWGSLKernelBinding('bestSlots', bestSlots);

    for (let round = 0; round < roundCount; round++) {
      const name = `round-${round}`;
      addNode(
        `${name}-clear-choices`,
        'clear-choices',
        pointCount,
        [
          getWGSLKernelBinding('bestCosts', bestCosts, 'read_write'),
          getWGSLKernelBinding('bestSlots', bestSlots, 'read_write')
        ],
        'bestCosts[bestCostsOffset + index] = NONE; bestSlots[bestSlotsOffset + index] = NONE;',
        '',
        rowGate
      );
      addNode(
        `${name}-choose-cost`,
        'choose-cost',
        slotCount,
        [...edgeInputs, getWGSLKernelBinding('bestCosts', bestCosts, 'atomic')],
        NORMAL_ORIENTATION_CHOOSE_COST_BODY,
        readEndpoints,
        slotGate
      );
      addNode(
        `${name}-choose-slot`,
        'choose-slot',
        slotCount,
        [...edgeInputs, readBestCosts, getWGSLKernelBinding('bestSlots', bestSlots, 'atomic')],
        NORMAL_ORIENTATION_CHOOSE_SLOT_BODY,
        readEndpoints,
        slotGate
      );
      addNode(
        `${name}-link`,
        'link',
        pointCount,
        [
          ...edgeInputs,
          readBestSlots,
          getWGSLKernelBinding('parentOut', parentFirst, 'read_write'),
          atomicState
        ],
        NORMAL_ORIENTATION_LINK_BODY,
        readEndpoints,
        rowGate
      );
      // A mutual pair always yields one hook. No hook means no cut edge remains, so neither
      // this round's pointer jumps and commit nor any later edge work need dispatch.
      addNode(
        `${name}-update-gate`,
        'update-gate',
        1,
        [writeState, dispatch.binding],
        /* wgsl */ `
if (state[stateOffset + PENDING] != 0u) {
  state[stateOffset + ITERATION_COUNT] += 1u;
} else {
  ${dispatch.disarmWGSL}
}
state[stateOffset + PENDING] = 0u;`
      );

      let parentIn = parentFirst;
      let parentOut = parentSecond;
      // Components with edges to other components at least halve each completed round.
      // A chain uses only those active roots, so 2^(depth - round) covers its length.
      for (let jump = 0; jump < depth - round; jump++) {
        addNode(
          `${name}-jump-${jump}`,
          'jump',
          pointCount,
          [
            getWGSLKernelBinding('parentIn', parentIn),
            getWGSLKernelBinding('parentOut', parentOut, 'read_write')
          ],
          NORMAL_ORIENTATION_JUMP_BODY,
          '',
          rowGate
        );
        [parentIn, parentOut] = [parentOut, parentIn];
      }
      addNode(
        `${name}-commit`,
        'commit',
        pointCount,
        [writeComponents, getWGSLKernelBinding('parentIn', parentIn)],
        NORMAL_ORIENTATION_COMMIT_BODY,
        '',
        rowGate
      );
    }
  }

  // If the GPU found an empty cut during a round, its gate already proves convergence. Otherwise
  // check after the last commit (also handles a zero budget and a graph with no eligible edges).
  addNode(
    'check-cut',
    'check-cut',
    slotCount,
    [...edgeInputs, atomicState],
    `${NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL}\natomicOr(&state[stateOffset + PENDING], 1u);`,
    readEndpoints,
    slotGate
  );
  addNode(
    'choose-anchors',
    'choose-anchors',
    pointCount,
    [readComponents, getWGSLKernelBinding('anchors', anchors, 'atomic')],
    /* wgsl */ `
let root = components[componentsOffset + index] & LOW_BITS;
atomicMin(&anchors[anchorsOffset + root], index);`
  );
  addNode(
    'publish-rows',
    'publish-rows',
    pointCount,
    [
      sourceNormals,
      readAxes,
      readComponents,
      getWGSLKernelBinding('anchors', anchors),
      getWGSLKernelBinding('resultNormals', output.normals, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      getWGSLKernelBinding('componentRows', output.componentRows, 'read_write')
    ],
    NORMAL_ORIENTATION_PUBLISH_ROWS_BODY,
    NORMAL_ORIENTATION_READ_AXIS_WGSL
  );
  addNode(
    'publish-status',
    'publish-status',
    1,
    [getWGSLKernelBinding('state', state), ...statusBindings],
    /* wgsl */ `
let pending = state[stateOffset + PENDING];
let lostCandidates = state[stateOffset + CANDIDATE_OVERFLOW];
let lostSupport = state[stateOffset + INPUT_INCOMPLETE];
complete[completeOffset] = u32((pending | lostCandidates | lostSupport) == 0u);
converged[convergedOffset] = u32(pending == 0u);
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = pending;
candidateOverflow[candidateOverflowOffset] = lostCandidates;
inputIncomplete[inputIncompleteOffset] = lostSupport;`
  );
  return nodes;
}
