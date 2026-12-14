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
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPointLabelPlacementProps} from './gpu-point-label-placement';
import {REDUCTION_WORKGROUP_SIZE} from './label-placement-limits';
import {
  ACCEPT_REFINEMENT_WGSL,
  ANCHOR_WGSL,
  BOX_ARITHMETIC_WGSL,
  CANDIDATE_BOX_WGSL,
  getPlacementDeclarations,
  getPlacementDirectionsWGSL,
  getReadBoxWGSL,
  getRetireCandidatesWGSL,
  getWriteBoxWGSL,
  INDEX_WRITE_WGSL,
  LATTICE_WGSL,
  PARAMETER_WGSL,
  PRIORITY_WGSL,
  PROPOSE_REFINEMENT_WGSL,
  RESOLVE_WGSL
} from './label-placement-kernels';
import {POINT_LABEL_PLACEMENT_OPERATION} from './label-placement-parameters';

type LabelPlacementPlan = {
  id: string;
  inputs: Pick<
    GPUPointLabelPlacementProps,
    'anchors' | 'labelSizes' | 'priorities' | 'mask' | 'obstacleBoxes' | 'parameters'
  >;
  output: GPUPointLabelPlacementProps['output'];
  candidateIndices: readonly number[];
  verticalSign: number;
  gridSize: number;
  maximumIterations: number;
  maximumCellOccupancy: number;
};

export function getPointLabelPlacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LabelPlacementPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    inputs,
    output,
    candidateIndices,
    verticalSign,
    gridSize,
    maximumIterations,
    maximumCellOccupancy
  } = plan;
  const {anchors, labelSizes, priorities, mask, obstacleBoxes, parameters} = inputs;
  const {status} = output;
  const labelCount = anchors.length;
  const obstacleCount = obstacleBoxes?.length ?? 0;
  const boxCount = labelCount * candidateIndices.length + obstacleCount;
  const cellCount = gridSize * gridSize;
  const declarations = getPlacementDeclarations(
    labelCount,
    gridSize,
    maximumCellOccupancy,
    candidateIndices
  );

  const states = createTransientView(graph, `${id}-states`, 'uint32', labelCount);
  const decisions = createTransientView(graph, `${id}-decisions`, 'uint32', labelCount);
  // This row-sized scratch is reused for each of the integer flag reductions.
  const rowFlags = createTransientView(graph, `${id}-row-flags`, 'uint32', labelCount);
  const boxes = createTransientView(graph, `${id}-candidate-boxes`, 'float32x4', boxCount);
  const gridPositions = createTransientView(graph, `${id}-grid-positions`, 'float32x2', boxCount);
  const pendingCount = createTransientView(graph, `${id}-pending-count`, 'uint32', 1);
  const invalidObstacleCount = createTransientView(
    graph,
    `${id}-invalid-obstacle-count`,
    'uint32',
    1
  );
  const invalidLabelCount = createTransientView(graph, `${id}-invalid-label-count`, 'uint32', 1);
  const obstacleFlags = createTransientView(graph, `${id}-obstacle-flags`, 'uint32', obstacleCount);
  const precisionLimited =
    status.approximation ?? createTransientView(graph, `${id}-precision-limited`, 'uint32', 1);
  const cellSizes = createTransientView(graph, `${id}-cell-sizes`, 'uint32', cellCount);
  const largestCell = createTransientView(graph, `${id}-largest-cell`, 'uint32', 1);
  // Eligibility, candidate overflow, executed rounds, and whether the current gate is armed.
  const control = createTransientView(graph, `${id}-control`, 'uint32', 4);

  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  // Bind the priority float32 view as words so comparisons preserve subnormal bits even
  // on devices where floating-point comparison flushes subnormals to zero.
  const priorityWords = {
    name: 'priorities',
    view: priorities,
    type: 'u32',
    access: 'read'
  } as const;
  const kernel = (
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'> & {
      variant: string;
      suffix?: number;
    }
  ) =>
    createWGSLKernelNode(graph, {
      ...props,
      id:
        props.suffix === undefined
          ? `${id}-${props.variant}`
          : `${id}-${props.variant}-${props.suffix}`,
      operation: POINT_LABEL_PLACEMENT_OPERATION,
      declarations: declarations + (props.declarations ?? '')
    });
  const reduce = (
    name: string,
    input: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>,
    operation: 'sum' | 'max' = 'sum'
  ) =>
    new GPUReduction({id: `${id}-${name}`, input, output: destination, operation}).getCommandNodes(
      graph
    );

  const nodes: GPUCommandNode<Parameters>[] = [];
  if (labelCount > 0) {
    nodes.push(
      kernel({
        variant: 'prepare-labels',
        invocationCount: labelCount,
        bindings: [
          read('anchors', anchors),
          read('labelSizes', labelSizes),
          priorityWords,
          read('parameters', parameters),
          ...(mask ? [read('labelMask', mask)] : []),
          write('boxes', boxes),
          write('gridPositions', gridPositions),
          write('decisions', decisions)
        ],
        declarations:
          PARAMETER_WGSL +
          LATTICE_WGSL +
          INDEX_WRITE_WGSL +
          ANCHOR_WGSL +
          BOX_ARITHMETIC_WGSL +
          getPlacementDirectionsWGSL(verticalSign) +
          CANDIDATE_BOX_WGSL +
          getWriteBoxWGSL('boxes', 'storeBox'),
        body: /* wgsl */ `
let lattice = getLattice();
let include = ${mask ? 'labelMask[labelMaskOffset + index] != 0u' : 'true'};
let usableParameters = parametersAreUsable(lattice);
let anchor = getAnchor(index);
let word = labelSizesOffset + index * 2u;
let size = vec2f(labelSizes[word], labelSizes[word + 1u]);
let widthBits = bitcast<u32>(size.x);
let heightBits = bitcast<u32>(size.y);
let cellSizeBits = bitcast<u32>(lattice.cellSize);
let usable = include && usableParameters && isUsablePoint(anchor) &&
  widthBits > 0u && widthBits <= cellSizeBits && heightBits > 0u && heightBits <= cellSizeBits &&
  (priorities[prioritiesOffset + index] & 0x7fffffffu) < 0x7f800000u;
if (!usable) {
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    storeIndexPosition(index * CANDIDATE_COUNT + slot, false, vec4f(0.0), lattice);
  }
  let unavailable = select(INVALID, PENDING, !usableParameters);
  decisions[decisionsOffset + index] = select(EXCLUDED, unavailable, include);
  return;
}
var live = 0u;
var precisionLoss = false;
for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
  let boxIndex = index * CANDIDATE_COUNT + slot;
  let candidate = getCandidateBox(anchor, size, slot);
  let box = candidate.box;
  let eligible = candidate.accuracy != FOOTPRINT_UNENCODABLE && isUsableBox(box, lattice);
  precisionLoss = precisionLoss || candidate.accuracy != FOOTPRINT_EXACT;
  if (eligible) { live |= candidateBit(slot); }
  storeBox(boxIndex, box);
  storeIndexPosition(boxIndex, eligible, box, lattice);
}
let state = select(INVALID, PENDING | live, live != 0u);
decisions[decisionsOffset + index] = state | select(0u, PRECISION_LIMITED, precisionLoss);`
      })
    );
  }
  if (obstacleBoxes && obstacleCount > 0) {
    nodes.push(
      kernel({
        variant: 'prepare-obstacles',
        invocationCount: obstacleCount,
        bindings: [
          read('obstacles', obstacleBoxes),
          read('parameters', parameters),
          write('boxes', boxes),
          write('gridPositions', gridPositions),
          write('obstacleFlags', obstacleFlags)
        ],
        declarations:
          PARAMETER_WGSL +
          BOX_ARITHMETIC_WGSL +
          LATTICE_WGSL +
          INDEX_WRITE_WGSL +
          getReadBoxWGSL('obstacles', 'loadObstacle') +
          getWriteBoxWGSL('boxes', 'storeBox'),
        body: /* wgsl */ `
let lattice = getLattice();
let box = loadObstacle(index);
let usableParameters = parametersAreUsable(lattice);
let usableBox = isUsableBox(box, lattice);
let boxIndex = OBSTACLE_START + index;
storeBox(boxIndex, box);
storeIndexPosition(boxIndex, usableParameters && usableBox, box, lattice);
obstacleFlags[obstacleFlagsOffset + index] = select(0u, 1u, usableParameters && !usableBox);`
      })
    );
  }

  const grid = createPointNeighborGridIndexNodes(graph, {
    id: `${id}-box-grid`,
    positions: gridPositions,
    gridSize: [gridSize, gridSize],
    rowCount: boxCount
  });
  const gridBindings = [read('cellOffsets', grid.cellOffsets), read('objectIds', grid.sortedRows)];
  nodes.push(
    ...grid.nodes,
    kernel({
      variant: 'cell-sizes',
      invocationCount: cellCount,
      bindings: [gridBindings[0], write('cellSizes', cellSizes)],
      body: 'cellSizes[cellSizesOffset + index] = cellOffsets[cellOffsetsOffset + index + 1u] - cellOffsets[cellOffsetsOffset + index];'
    }),
    ...reduce('largest-cell-reduction', cellSizes, largestCell, 'max'),
    ...reduce('invalid-obstacle-reduction', obstacleFlags, invalidObstacleCount),
    kernel({
      variant: 'begin-frame',
      invocationCount: 1,
      bindings: [
        read('parameters', parameters),
        read('largestCell', largestCell),
        read('gridOverflow', grid.gridOverflow),
        read('invalidObstacles', invalidObstacleCount),
        write('control', control),
        write('validity', status.validity)
      ],
      declarations: PARAMETER_WGSL,
      body: /* wgsl */ `
let usable = parametersAreUsable(getLattice()) && invalidObstacles[invalidObstaclesOffset] == 0u;
let overflow = largestCell[largestCellOffset] > MAXIMUM_CELL_OCCUPANCY || gridOverflow[gridOverflowOffset] != 0u;
validity[validityOffset] = select(0u, 1u, usable);
control[controlOffset] = select(0u, 1u, usable);
control[controlOffset + 1u] = select(0u, 1u, overflow);
control[controlOffset + 2u] = 0u;
control[controlOffset + 3u] = 0u;`
    }),
    kernel({
      variant: 'initial-candidates',
      invocationCount: labelCount,
      bindings: [
        read('decisions', decisions),
        write('states', states),
        write('rowFlags', rowFlags),
        ...(obstacleCount > 0
          ? [
              read('parameters', parameters),
              read('boxes', boxes),
              ...gridBindings,
              read('control', control)
            ]
          : [])
      ],
      declarations:
        obstacleCount > 0
          ? PARAMETER_WGSL +
            LATTICE_WGSL +
            getReadBoxWGSL('boxes', 'loadBox') +
            getRetireCandidatesWGSL(false)
          : '',
      body: /* wgsl */ `
var packed = decisions[decisionsOffset + index];
${
  obstacleCount > 0
    ? `if (isPending(packed) && control[controlOffset] != 0u && control[controlOffset + 1u] == 0u) {
  packed = retireCandidates(index, packed, getLattice());
}`
    : ''
}
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`
    }),
    ...reduce('initial-pending-reduction', rowFlags, pendingCount)
  );

  // Packed uint32 GPUReduction uses one dispatch per documented 256-way level and a
  // final one-workgroup publication pass. Each gets its own indirect dispatch slot.
  const reductionShapes: (readonly [number, number])[] = [];
  for (let rows = labelCount; rows > 0; rows = Math.ceil(rows / REDUCTION_WORKGROUP_SIZE)) {
    reductionShapes.push([rows, REDUCTION_WORKGROUP_SIZE]);
    if (rows <= REDUCTION_WORKGROUP_SIZE) break;
  }
  reductionShapes.push([2, 2]); // One group for publication (or an empty reduction).
  const roundGate = createWGSLDispatchGate(graph, {
    id: `${id}-round-dispatch`,
    operation: POINT_LABEL_PLACEMENT_OPERATION,
    shapes: [[labelCount], ...reductionShapes]
  });
  const roundCondition = roundGate.getGate(0);
  nodes.push(
    kernel({
      variant: 'begin-rounds',
      invocationCount: 1,
      bindings: [read('pendingCount', pendingCount), write('control', control), roundGate.binding],
      body: /* wgsl */ `
let shouldRun = control[controlOffset] != 0u && control[controlOffset + 1u] == 0u &&
  pendingCount[pendingCountOffset] > 0u;
control[controlOffset + 3u] = select(0u, 1u, shouldRun);
if (shouldRun) { ${roundGate.armWGSL} } else { ${roundGate.disarmWGSL} }`
    })
  );

  for (let round = 0; labelCount > 0 && round < maximumIterations; round++) {
    nodes.push(
      kernel({
        variant: 'resolve-candidates',
        suffix: round,
        invocationCount: labelCount,
        ...roundCondition,
        bindings: [
          read('parameters', parameters),
          priorityWords,
          read('states', states),
          read('boxes', boxes),
          ...gridBindings,
          write('decisions', decisions)
        ],
        declarations:
          PARAMETER_WGSL +
          LATTICE_WGSL +
          PRIORITY_WGSL +
          getReadBoxWGSL('boxes', 'loadBox') +
          RESOLVE_WGSL,
        body: /* wgsl */ `
var packed = states[statesOffset + index];
if (isPending(packed)) { packed = choosePosition(index, packed, getLattice()); }
decisions[decisionsOffset + index] = packed;`
      }),
      kernel({
        variant: 'retire-candidates',
        suffix: round,
        invocationCount: labelCount,
        ...roundCondition,
        bindings: [
          read('parameters', parameters),
          priorityWords,
          read('decisions', decisions),
          read('boxes', boxes),
          ...gridBindings,
          write('states', states),
          write('rowFlags', rowFlags)
        ],
        declarations:
          PARAMETER_WGSL +
          LATTICE_WGSL +
          PRIORITY_WGSL +
          getReadBoxWGSL('boxes', 'loadBox') +
          getRetireCandidatesWGSL(true),
        body: /* wgsl */ `
var packed = decisions[decisionsOffset + index];
if (isPending(packed)) { packed = retireCandidates(index, packed, getLattice()); }
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`
      }),
      ...reduce(`remaining-${round}`, rowFlags, pendingCount).map((node, slot) => {
        validateRequirement(
          id,
          node.type === 'compute',
          'pending GPUReduction must produce compute nodes'
        );
        const {condition, extraResources} = roundGate.getGate(slot + 1);
        return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
      }),
      kernel({
        variant: 'advance-rounds',
        suffix: round,
        invocationCount: 1,
        bindings: [
          read('pendingCount', pendingCount),
          write('control', control),
          roundGate.binding
        ],
        body: /* wgsl */ `
let ran = control[controlOffset + 3u];
if (ran == 0u) { return; }
control[controlOffset + 2u] += ran;
if (pendingCount[pendingCountOffset] == 0u) {
  control[controlOffset + 3u] = 0u;
  ${roundGate.disarmWGSL}
}`
      })
    );
  }

  nodes.push(
    kernel({
      variant: 'publish-discrete',
      invocationCount: labelCount,
      bindings: [
        read('states', states),
        read('boxes', boxes),
        write('chosenOutput', output.chosenPositions),
        write('boxOutput', output.boxes),
        write('rowFlags', rowFlags)
      ],
      declarations:
        GET_NAN_WGSL +
        getReadBoxWGSL('boxes', 'loadBox') +
        getWriteBoxWGSL('boxOutput', 'storeOutputBox'),
      body: /* wgsl */ `
let state = placementState(states[statesOffset + index]);
var chosen = NOT_PLACED;
var box = vec4f(getNaN());
if (state < CANDIDATE_COUNT) {
  chosen = POSITIONS[state];
  box = loadBox(index * CANDIDATE_COUNT + state);
}
chosenOutput[chosenOutputOffset + index] = chosen;
storeOutputBox(index, box);
rowFlags[rowFlagsOffset + index] = select(0u, 1u, chosen != NOT_PLACED);`
    }),
    ...reduce('placed-reduction', rowFlags, status.count),
    kernel({
      variant: 'invalid-label-flags',
      invocationCount: labelCount,
      bindings: [read('states', states), write('rowFlags', rowFlags)],
      body: 'rowFlags[rowFlagsOffset + index] = select(0u, 1u, placementState(states[statesOffset + index]) == INVALID);'
    }),
    ...reduce('invalid-label-reduction', rowFlags, invalidLabelCount),
    kernel({
      variant: 'precision-flags',
      invocationCount: labelCount,
      bindings: [read('states', states), write('rowFlags', rowFlags)],
      body: 'rowFlags[rowFlagsOffset + index] = select(0u, 1u, (states[statesOffset + index] & PRECISION_LIMITED) != 0u);'
    }),
    ...reduce('precision-reduction', rowFlags, precisionLimited, 'max'),
    kernel({
      variant: 'publish-counts',
      invocationCount: 1,
      bindings: [
        read('pendingCount', pendingCount),
        read('invalidLabels', invalidLabelCount),
        read('invalidObstacles', invalidObstacleCount),
        read('placedCount', status.count),
        write('unplacedCount', status.unplacedCount),
        write('unresolvedCount', status.unresolvedCount),
        write('invalidCount', status.invalidCount)
      ],
      body: /* wgsl */ `
unplacedCount[unplacedCountOffset] = LABEL_COUNT - placedCount[placedCountOffset];
unresolvedCount[unresolvedCountOffset] = pendingCount[pendingCountOffset];
invalidCount[invalidCountOffset] = invalidLabels[invalidLabelsOffset] + invalidObstacles[invalidObstaclesOffset];`
    }),
    kernel({
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        read('control', control),
        read('pendingCount', pendingCount),
        write('candidateOverflow', status.candidateOverflow),
        write('iterationCount', status.iterationCount),
        write('converged', status.converged),
        write('iterationLimitReached', status.iterationLimitReached)
      ],
      body: /* wgsl */ `
let canSolve = control[controlOffset] != 0u && control[controlOffset + 1u] == 0u;
let finished = pendingCount[pendingCountOffset] == 0u;
candidateOverflow[candidateOverflowOffset] = control[controlOffset + 1u];
iterationCount[iterationCountOffset] = control[controlOffset + 2u];
converged[convergedOffset] = select(0u, 1u, canSolve && finished);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, canSolve && !finished);`
    }),
    kernel({
      variant: 'publish-completeness',
      invocationCount: 1,
      bindings: [
        read('converged', status.converged),
        read('invalidCount', status.invalidCount),
        read('precisionLimited', precisionLimited),
        write('complete', status.complete)
      ],
      body: /* wgsl */ `
let certified = converged[convergedOffset] != 0u && invalidCount[invalidCountOffset] == 0u &&
  precisionLimited[precisionLimitedOffset] == 0u;
complete[completeOffset] = select(0u, 1u, certified);`
    })
  );

  if (labelCount > 0) {
    const proposals = createTransientView(
      graph,
      `${id}-refinement-proposals`,
      'float32x4',
      labelCount
    );
    const refinementGate = createWGSLDispatchGate(graph, {
      id: `${id}-refinement-dispatch`,
      operation: POINT_LABEL_PLACEMENT_OPERATION,
      shapes: [[labelCount]]
    });
    const refinementCondition = refinementGate.getGate(0);
    nodes.push(
      kernel({
        variant: 'begin-refinement',
        invocationCount: 1,
        bindings: [
          read('parameters', parameters),
          read('converged', status.converged),
          read('placedCount', status.count),
          refinementGate.binding
        ],
        declarations: PARAMETER_WGSL,
        body: /* wgsl */ `
if (converged[convergedOffset] != 0u && placedCount[placedCountOffset] != 0u && getRefinementStep() > 0.0) {
  ${refinementGate.armWGSL}
} else { ${refinementGate.disarmWGSL} }`
      }),
      kernel({
        variant: 'propose-refinement',
        invocationCount: labelCount,
        ...refinementCondition,
        bindings: [
          read('parameters', parameters),
          read('anchors', anchors),
          read('states', states),
          read('boxes', boxes),
          ...gridBindings,
          write('proposals', proposals)
        ],
        declarations:
          PARAMETER_WGSL +
          LATTICE_WGSL +
          ANCHOR_WGSL +
          BOX_ARITHMETIC_WGSL +
          getPlacementDirectionsWGSL(verticalSign) +
          PROPOSE_REFINEMENT_WGSL +
          getReadBoxWGSL('boxes', 'loadBox') +
          getWriteBoxWGSL('proposals', 'storeProposal'),
        body: /* wgsl */ `
let state = placementState(states[statesOffset + index]);
if (state >= CANDIDATE_COUNT) { return; }
let box = loadBox(index * CANDIDATE_COUNT + state);
storeProposal(index, proposeBox(index, box, getAnchor(index), state, getLattice()));`
      }),
      kernel({
        variant: 'accept-refinement',
        invocationCount: labelCount,
        ...refinementCondition,
        bindings: [
          read('parameters', parameters),
          priorityWords,
          read('states', states),
          read('boxes', boxes),
          ...gridBindings,
          read('proposals', proposals),
          write('boxOutput', output.boxes)
        ],
        declarations:
          PARAMETER_WGSL +
          LATTICE_WGSL +
          PRIORITY_WGSL +
          ACCEPT_REFINEMENT_WGSL +
          getReadBoxWGSL('boxes', 'loadBox') +
          getReadBoxWGSL('proposals', 'loadProposal') +
          getWriteBoxWGSL('boxOutput', 'storeOutputBox'),
        body: /* wgsl */ `
let state = placementState(states[statesOffset + index]);
if (state >= CANDIDATE_COUNT) { return; }
let box = loadBox(index * CANDIDATE_COUNT + state);
let proposal = loadProposal(index);
if (any(proposal != box) && canMove(index, box, proposal, getLattice())) {
  storeOutputBox(index, proposal);
}`
      })
    );
  }
  return nodes;
}
