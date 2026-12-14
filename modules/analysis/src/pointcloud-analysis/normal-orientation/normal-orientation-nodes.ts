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
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUPointCloudAutomaticNormalOrientationProps,
  GPUPointCloudNormalOrientationProps
} from './gpu-pointcloud-normal-orientation';
import {
  getNormalOrientationBuildEuclideanEdgesBody,
  NORMAL_ORIENTATION_EUCLIDEAN_DECLARATIONS,
  NORMAL_ORIENTATION_EXACT_DISTANCE_WGSL,
  NORMAL_ORIENTATION_POSITION_RANGE_WGSL,
  NORMAL_ORIENTATION_READ_EUCLIDEAN_ENDPOINTS_WGSL,
  NORMAL_ORIENTATION_READ_POSITION_WGSL
} from './normal-orientation-euclidean-wgsl';
import {getNormalOrientationIndexNodes} from './normal-orientation-index-nodes';
import {
  getNormalOrientationIndexDeclarations,
  NORMAL_ORIENTATION_GUARD_INDEXED_EDGE_WGSL,
  NORMAL_ORIENTATION_READ_INDEXED_ENDPOINTS_WGSL,
  NORMAL_ORIENTATION_READ_INDEXED_SLOT_WGSL
} from './normal-orientation-index-wgsl';
import {
  getNormalOrientationChooseSlotBody,
  getNormalOrientationDeclarations,
  getNormalOrientationInitializeRowsBody,
  getNormalOrientationLinkBody,
  getNormalOrientationReadEndpointsWGSL,
  NORMAL_ORIENTATION_AXIS_WGSL,
  NORMAL_ORIENTATION_BUILD_EDGES_BODY,
  NORMAL_ORIENTATION_CHOOSE_COST_BODY,
  NORMAL_ORIENTATION_COMMIT_BODY,
  NORMAL_ORIENTATION_JUMP_BODY,
  NORMAL_ORIENTATION_PUBLISH_ROWS_BODY,
  NORMAL_ORIENTATION_READ_AXIS_WGSL,
  NORMAL_ORIENTATION_READ_CUT_EDGE_WGSL,
  NORMAL_ORIENTATION_READ_NORMAL_WORDS_WGSL
} from './normal-orientation-kernels';
import {
  getNormalOrientationDepth,
  NORMAL_ORIENTATION_RADIUS_WGSL,
  NORMAL_ORIENTATION_STATUS_FIELDS
} from './normal-orientation-parameters';
import {
  NORMAL_ORIENTATION_DOT_SIGN_BODY_WGSL,
  NORMAL_ORIENTATION_DOT_SIGN_WGSL
} from './normal-orientation-sign-wgsl';

const OPERATION = 'GPUPointCloudNormalOrientation';
const ROW_DISPATCH = 0;
const SLOT_DISPATCH = 1;

/** Declares the signed Borůvka passes after validation and device preflight. */
export function getPointCloudNormalOrientationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPointCloudNormalOrientationProps | GPUPointCloudAutomaticNormalOrientationProps,
  roundCount: number,
  slotCount: number,
  indexedCapacity?: number
): readonly GPUCommandNode<Parameters>[] {
  const {normals, featureStatus, output} = props;
  const automatic = 'positions' in props ? props : undefined;
  const {neighbors, euclideanTreeEdges} = props;
  const positions = automatic?.positions;
  const mask = automatic?.mask;
  const parameters = automatic?.parameters;
  const pointCount = normals.length;
  const radiusBindings = parameters
    ? [{...getWGSLKernelBinding('parameters', parameters), type: 'u32' as const}]
    : [];
  const declarations =
    getNormalOrientationDeclarations(pointCount, neighbors?.capacity ?? 0) +
    (neighbors ? '' : NORMAL_ORIENTATION_EUCLIDEAN_DECLARATIONS) +
    (indexedCapacity === undefined ? '' : getNormalOrientationIndexDeclarations(indexedCapacity));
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
        bindings: [...statusBindings, ...radiusBindings],
        declarations: parameters ? declarations + NORMAL_ORIENTATION_RADIUS_WGSL : '',
        body: /* wgsl */ `
let invalidRadius = ${parameters ? 'getRadiusWord() == NONE' : 'false'};
complete[completeOffset] = u32(!invalidRadius);
converged[convergedOffset] = 1u;
iterationCount[iterationCountOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = 0u;
candidateOverflow[candidateOverflowOffset] = 0u;
inputIncomplete[inputIncompleteOffset] = u32(invalidRadius);`
      })
    ];
  }

  const nodes: GPUCommandNode<Parameters>[] = [];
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
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    indexedCapacity === undefined ? (neighbors ? 4 : 5) : 7
  );
  const axes = createTransientView(graph, `${id}-unit-axes`, 'float32x3', pointCount);
  const components = createTransientView(graph, `${id}-components`, 'uint32', pointCount);
  const anchors = createTransientView(graph, `${id}-anchors`, 'uint32', pointCount);
  const edgeWords = createTransientView(graph, `${id}-edge-words`, 'uint32', slotCount);
  const sourceNormals = getWGSLKernelBinding('normals', normals);
  const endpointBindings = [
    ...(neighbors ? [getWGSLKernelBinding('indices', neighbors.indices)] : []),
    ...(euclideanTreeEdges?.length
      ? [getWGSLKernelBinding('euclideanTreeEdges', euclideanTreeEdges)]
      : [])
  ];
  const countBindings = neighbors ? [getWGSLKernelBinding('counts', neighbors.counts)] : [];
  const positionBindings = positions
    ? [{...getWGSLKernelBinding('positions', positions), type: 'u32' as const}]
    : [];
  const readAxes = getWGSLKernelBinding('axes', axes);
  const readComponents = getWGSLKernelBinding('components', components);
  const writeComponents = getWGSLKernelBinding('components', components, 'read_write');
  const atomicState = getWGSLKernelBinding('state', state, 'atomic');
  const writeState = getWGSLKernelBinding('state', state, 'read_write');
  const initializeRadius = neighbors
    ? ''
    : /* wgsl */ `let radiusWord = ${parameters ? 'getRadiusWord()' : '0x7f800000u'};
state[stateOffset + RADIUS_WORD] = radiusWord;
`;
  const distanceAndSignWGSL = neighbors
    ? NORMAL_ORIENTATION_DOT_SIGN_WGSL
    : [
        NORMAL_ORIENTATION_READ_POSITION_WGSL,
        NORMAL_ORIENTATION_EXACT_DISTANCE_WGSL,
        NORMAL_ORIENTATION_DOT_SIGN_BODY_WGSL
      ].join('\n');

  addNode(
    'start',
    'start',
    1,
    [writeState, dispatch.binding, ...radiusBindings],
    /* wgsl */ `
${initializeRadius}state[stateOffset + PENDING] = 0u;
${indexedCapacity === undefined ? '' : 'state[stateOffset + INDEX_CANDIDATE_OVERFLOW] = 0u;'}
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + CANDIDATE_OVERFLOW] = 0u;
state[stateOffset + INPUT_INCOMPLETE] = ${parameters ? 'u32(radiusWord == NONE)' : '0u'};
${dispatch.armWGSL}`,
    parameters ? NORMAL_ORIENTATION_RADIUS_WGSL : ''
  );

  addNode(
    'initialize-rows',
    'initialize-rows',
    pointCount,
    [
      sourceNormals,
      ...countBindings,
      ...(neighbors?.status ? [getWGSLKernelBinding('neighborhoodStatus', neighbors.status)] : []),
      ...positionBindings,
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      ...(featureStatus ? [getWGSLKernelBinding('featureStatus', featureStatus)] : []),
      getWGSLKernelBinding('axes', axes, 'read_write'),
      writeComponents,
      getWGSLKernelBinding('anchors', anchors, 'read_write'),
      atomicState
    ],
    getNormalOrientationInitializeRowsBody(
      Boolean(neighbors?.status),
      Boolean(featureStatus),
      neighbors ? undefined : {hasMask: Boolean(mask)}
    ),
    neighbors
      ? NORMAL_ORIENTATION_AXIS_WGSL
      : [
          NORMAL_ORIENTATION_AXIS_WGSL,
          NORMAL_ORIENTATION_READ_POSITION_WGSL,
          NORMAL_ORIENTATION_POSITION_RANGE_WGSL
        ].join('\n')
  );

  const index =
    indexedCapacity !== undefined && positions
      ? getNormalOrientationIndexNodes(
          graph,
          `${id}-internal-index`,
          OPERATION,
          declarations,
          positions,
          axes,
          state
        )
      : undefined;
  if (index) {
    nodes.push(...index.nodes);
    endpointBindings.push(getWGSLKernelBinding('sortedRows', index.sortedRows));
  }
  const indexBindings = index ? [getWGSLKernelBinding('indexRows', index.indexRows)] : [];
  const readEndpoints = neighbors
    ? getNormalOrientationReadEndpointsWGSL(Boolean(euclideanTreeEdges?.length))
    : index
      ? NORMAL_ORIENTATION_READ_INDEXED_ENDPOINTS_WGSL
      : NORMAL_ORIENTATION_READ_EUCLIDEAN_ENDPOINTS_WGSL;
  const edgeInputs = [
    ...endpointBindings,
    readComponents,
    getWGSLKernelBinding('edgeWords', edgeWords)
  ];

  addNode(
    'build-edges',
    'build-edges',
    slotCount,
    [
      ...endpointBindings,
      ...indexBindings,
      ...countBindings,
      ...positionBindings,
      readAxes,
      {...sourceNormals, name: 'normalWords', type: 'u32'},
      getWGSLKernelBinding('edgeWords', edgeWords, 'read_write'),
      neighbors ? atomicState : getWGSLKernelBinding('state', state)
    ],
    neighbors
      ? NORMAL_ORIENTATION_BUILD_EDGES_BODY
      : getNormalOrientationBuildEuclideanEdgesBody(
          index ? NORMAL_ORIENTATION_GUARD_INDEXED_EDGE_WGSL : ''
        ),
    [
      readEndpoints,
      NORMAL_ORIENTATION_READ_AXIS_WGSL,
      NORMAL_ORIENTATION_READ_NORMAL_WORDS_WGSL,
      distanceAndSignWGSL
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
        getNormalOrientationChooseSlotBody(Boolean(index)),
        readEndpoints,
        slotGate
      );
      addNode(
        `${name}-link`,
        'link',
        pointCount,
        [
          ...edgeInputs,
          ...indexBindings,
          readBestSlots,
          getWGSLKernelBinding('parentOut', parentFirst, 'read_write'),
          atomicState
        ],
        getNormalOrientationLinkBody(Boolean(index)),
        readEndpoints + (index ? NORMAL_ORIENTATION_READ_INDEXED_SLOT_WGSL : ''),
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
let indexOverflow = ${index ? 'state[stateOffset + INDEX_CANDIDATE_OVERFLOW]' : '0u'};
let lostCandidates = state[stateOffset + CANDIDATE_OVERFLOW] | indexOverflow;
let lostSupport = state[stateOffset + INPUT_INCOMPLETE];
complete[completeOffset] = u32((pending | lostCandidates | lostSupport) == 0u);
converged[convergedOffset] = u32((pending | indexOverflow) == 0u);
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = pending;
candidateOverflow[candidateOverflowOffset] = lostCandidates;
inputIncomplete[inputIncompleteOffset] = lostSupport;`
  );
  return nodes;
}
