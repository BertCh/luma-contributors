// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUPointLabelPlacement,
  GPU_POINT_LABEL_POSITIONS,
  type GPUPointLabelPlacementStatus
} from '../label-placement/gpu-point-label-placement';
import {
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
  RESOLVE_WGSL
} from '../label-placement/label-placement-kernels';
import {REDUCTION_WORKGROUP_SIZE} from '../label-placement/label-placement-limits';
import {GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH} from '../label-placement/label-placement-parameters';
import type {GPUTemporalLabelPlacementProps} from './gpu-temporal-label-placement';
import {
  CHOOSE_TEMPORAL_POSITION_WGSL,
  getTemporalPriorityWGSL,
  GHOST_ELIGIBILITY_WGSL,
  PUBLISH_DRAW_WGSL,
  TEMPORAL_LABEL_CONSTANTS_WGSL,
  TEMPORAL_PARAMETER_WGSL,
  TRANSITION_KEYS_WGSL,
  UPDATE_HISTORY_WGSL
} from './temporal-label-placement-kernels';
import {TEMPORAL_LABEL_PLACEMENT_OPERATION} from './temporal-label-placement-parameters';

type TemporalPlan = Required<
  Pick<
    GPUTemporalLabelPlacementProps,
    | 'id'
    | 'state'
    | 'output'
    | 'spatialContext'
    | 'candidatePositions'
    | 'gridSize'
    | 'maximumCellOccupancy'
    | 'maximumIterations'
  >
> & {
  inputs: Pick<
    GPUTemporalLabelPlacementProps,
    | 'anchors'
    | 'labelSizes'
    | 'priorityTiers'
    | 'mask'
    | 'visibilityFractions'
    | 'obstacleBoxes'
    | 'parameters'
  >;
};

export function getTemporalLabelPlacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TemporalPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    inputs,
    output,
    state,
    spatialContext,
    candidatePositions,
    gridSize,
    maximumCellOccupancy,
    maximumIterations
  } = plan;
  const {anchors, labelSizes, priorityTiers, mask, obstacleBoxes, visibilityFractions, parameters} =
    inputs;
  const {status} = output;
  const rowCount = anchors.length;
  const obstacleCount = obstacleBoxes?.length ?? 0;
  const candidateIndices = candidatePositions.map(position =>
    GPU_POINT_LABEL_POSITIONS.indexOf(position)
  );
  const boxCount = rowCount * candidateIndices.length + obstacleCount;
  const cellCount = gridSize * gridSize;
  const scratch = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x4'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const placementDeclarations = getPlacementDeclarations(
    rowCount,
    gridSize,
    maximumCellOccupancy,
    candidateIndices
  );
  const kernel = (
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'> & {
      variant: string;
      round?: number;
    }
  ) =>
    createWGSLKernelNode(graph, {
      ...props,
      id: `${id}-${props.variant}${props.round === undefined ? '' : `-${props.round}`}`,
      operation: TEMPORAL_LABEL_PLACEMENT_OPERATION,
      declarations:
        placementDeclarations + TEMPORAL_LABEL_CONSTANTS_WGSL + (props.declarations ?? '')
    });
  const reduce = (
    name: string,
    input: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>,
    operation: 'sum' | 'max' = 'sum'
  ) =>
    new GPUReduction({
      id: `${id}-${name}`,
      input,
      output: destination,
      operation
    }).getCommandNodes(graph);

  const rowEligibility = scratch('row-eligibility', 'uint32', rowCount);
  const freshMask = scratch('fresh-mask', 'uint32', rowCount);
  const freshPriorities = scratch('fresh-priorities', 'float32', rowCount);
  const freshPositions = scratch('fresh-positions', 'uint32', rowCount);
  const freshBoxes = scratch('fresh-boxes', 'float32x4', rowCount);
  const freshStatus: Required<GPUPointLabelPlacementStatus> = {
    count: scratch('fresh-count', 'uint32', 1),
    unplacedCount: scratch('fresh-unplaced-count', 'uint32', 1),
    unresolvedCount: scratch('fresh-unresolved-count', 'uint32', 1),
    invalidCount: scratch('fresh-invalid-count', 'uint32', 1),
    validity: scratch('fresh-validity', 'uint32', 1),
    candidateOverflow: scratch('fresh-candidate-overflow', 'uint32', 1),
    iterationCount: scratch('fresh-iteration-count', 'uint32', 1),
    converged: scratch('fresh-converged', 'uint32', 1),
    iterationLimitReached: scratch('fresh-iteration-limit-reached', 'uint32', 1),
    complete: scratch('fresh-complete', 'uint32', 1),
    approximation: scratch('fresh-approximation', 'uint32', 1)
  };
  const boxes = scratch('temporal-boxes', 'float32x4', boxCount);
  const gridPositions = scratch('temporal-grid-positions', 'float32x2', boxCount);
  const candidateInfo = scratch('candidate-info', 'uint32x4', rowCount);
  const initialStates = scratch('initial-states', 'uint32', rowCount);
  const decisions = scratch('temporal-decisions', 'uint32', rowCount);
  const rowFlags = scratch('row-flags', 'uint32', rowCount);
  const cellSizes = scratch('temporal-cell-sizes', 'uint32', cellCount);
  const largestCell = scratch('temporal-largest-cell', 'uint32', 1);
  const control = scratch('frame-control', 'uint32', 6);
  const drawCandidates = scratch('draw-candidates', 'uint32', rowCount);
  const temporalInvalid = scratch('temporal-invalid', 'uint32', 1);
  const temporalApproximation = scratch('temporal-approximation', 'uint32', 1);

  const parameterBindings = [read('parameters', parameters)];
  const parameterDeclarations = PARAMETER_WGSL + TEMPORAL_PARAMETER_WGSL;
  const boxWriter = getWriteBoxWGSL('boxes', 'storeBox');
  const boxReader = getReadBoxWGSL('boxes', 'loadBox');
  const indexWriter = PARAMETER_WGSL + LATTICE_WGSL + INDEX_WRITE_WGSL + boxWriter;

  const freshPlacement = new GPUPointLabelPlacement({
    id: `${id}-fresh`,
    coordinateUnits: 'screen',
    spatialContext,
    anchors,
    labelSizes,
    priorities: freshPriorities,
    mask: freshMask,
    obstacleBoxes,
    parameters: graph.createDataView(parameters.buffer, {
      format: 'float32',
      length: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
      byteOffset: parameters.byteOffset
    }),
    candidatePositions,
    gridSize,
    maximumCellOccupancy,
    maximumIterations,
    output: {chosenPositions: freshPositions, boxes: freshBoxes, status: freshStatus}
  });
  const nodes: GPUCommandNode<Parameters>[] = [
    kernel({
      variant: 'prepare-visibility',
      invocationCount: rowCount,
      bindings: [
        ...parameterBindings,
        read('history', state),
        read('priorityTiers', priorityTiers),
        ...(mask ? [read('labelMask', mask)] : []),
        ...(visibilityFractions ? [read('visibilityFractions', visibilityFractions)] : []),
        write('rowEligibility', rowEligibility),
        write('freshMask', freshMask),
        write('freshPriorities', freshPriorities)
      ],
      declarations: parameterDeclarations,
      body: /* wgsl */ `
let include = ${mask ? 'labelMask[labelMaskOffset + index] != 0u' : 'true'};
let tier = priorityTiers[priorityTiersOffset + index];
let fraction = ${visibilityFractions ? 'visibilityFractions[visibilityFractionsOffset + index]' : '1.0'};
let wasVisible = history[historyOffset + 4u * index + 3u] != 0u;
let threshold = select(getShowThreshold(), getHideThreshold(), wasVisible);
let validRow = tier <= MAXIMUM_PRIORITY_TIER && isFraction(fraction);
let visible = include && validRow && temporalParametersAreUsable(getLattice()) &&
  fractionKey(fraction) >= fractionKey(threshold);
let eligible = select(0u, ROW_VISIBLE, visible);
rowEligibility[rowEligibilityOffset + index] = eligible | select(0u, ROW_INVALID, include && !validRow);
freshMask[freshMaskOffset + index] = eligible;
let admitted = history[historyOffset + 4u * index + 1u] != 0u;
freshPriorities[freshPrioritiesOffset + index] =
  f32(2u * min(tier, MAXIMUM_PRIORITY_TIER) + select(0u, 1u, admitted));`
    }),
    ...freshPlacement.getCommandNodes(graph),
    kernel({
      variant: 'index-temporal-candidates',
      invocationCount: rowCount,
      bindings: [
        ...parameterBindings,
        read('history', state),
        read('rowEligibility', rowEligibility),
        read('anchors', anchors),
        read('labelSizes', labelSizes),
        write('boxes', boxes),
        write('gridPositions', gridPositions),
        write('candidateInfo', candidateInfo)
      ],
      declarations:
        indexWriter +
        ANCHOR_WGSL +
        BOX_ARITHMETIC_WGSL +
        getPlacementDirectionsWGSL(-1) +
        CANDIDATE_BOX_WGSL,
      body: /* wgsl */ `
let visibility = rowEligibility[rowEligibilityOffset + index] & ROW_VISIBLE;
let encoded = history[historyOffset + 4u * index];
let sizeWord = labelSizesOffset + index * 2u;
let size = vec2f(labelSizes[sizeWord], labelSizes[sizeWord + 1u]);
let anchor = getAnchor(index);
let lattice = getLattice();
let widthBits = bitcast<u32>(size.x);
let heightBits = bitcast<u32>(size.y);
let cellSizeBits = bitcast<u32>(lattice.cellSize);
let usableRow = visibility != 0u && isUsablePoint(anchor) &&
  widthBits > 0u && widthBits <= cellSizeBits && heightBits > 0u && heightBits <= cellSizeBits;
var historical = 0u;
var live = 0u;
var precisionLoss = false;
for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
  let boxRow = index * CANDIDATE_COUNT + slot;
  var box = vec4f(0.0);
  var usable = false;
  if (usableRow) {
    let footprint = getCandidateBox(anchor, size, slot);
    box = footprint.box;
    usable = footprint.accuracy != FOOTPRINT_UNENCODABLE && isUsableBox(box, lattice);
    precisionLoss = precisionLoss || footprint.accuracy != FOOTPRINT_EXACT;
    if (usable) {
      live |= candidateBit(slot);
      if (encoded == POSITIONS[slot] + 1u) { historical = slot + 1u; }
    }
  }
  storeBox(boxRow, box);
  storeIndexPosition(boxRow, usable, box, lattice);
}
let word = candidateInfoOffset + index * 4u;
candidateInfo[word] = historical;
candidateInfo[word + 3u] = visibility | select(0u, FOOTPRINT_PRECISION_LOSS, precisionLoss) |
  (live << GEOMETRY_SHIFT);`
    }),
    kernel({
      variant: 'prepare-temporal-preferences',
      invocationCount: rowCount,
      bindings: [
        read('history', state),
        read('priorityTiers', priorityTiers),
        read('freshPositions', freshPositions),
        read('freshConverged', freshStatus.converged),
        write('candidateInfo', candidateInfo)
      ],
      body: /* wgsl */ `
let word = candidateInfoOffset + index * 4u;
let admitted = history[historyOffset + index * 4u + 1u] != 0u;
let fresh = freshPositions[freshPositionsOffset + index];
var freshPreference = 0u;
// Partial fresh proposals are advisory. The temporal solve below owns pending flags
// for every row and starts from the same complete candidate set in either case.
if (freshConverged[freshConvergedOffset] != 0u) {
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    if (POSITIONS[slot] == fresh) { freshPreference = slot + 1u; }
  }
}
candidateInfo[word + 1u] = freshPreference;
candidateInfo[word + 2u] = 2u * min(priorityTiers[priorityTiersOffset + index], MAXIMUM_PRIORITY_TIER) +
  select(0u, 1u, admitted);`
    })
  ];

  if (obstacleBoxes && obstacleCount > 0) {
    nodes.push(
      kernel({
        variant: 'index-obstacles',
        invocationCount: obstacleCount,
        bindings: [
          ...parameterBindings,
          read('obstacles', obstacleBoxes),
          write('boxes', boxes),
          write('gridPositions', gridPositions)
        ],
        declarations:
          indexWriter + BOX_ARITHMETIC_WGSL + getReadBoxWGSL('obstacles', 'loadObstacle'),
        body: /* wgsl */ `
let lattice = getLattice();
let box = loadObstacle(index);
let usable = parametersAreUsable(lattice) && isUsableBox(box, lattice);
storeBox(OBSTACLE_START + index, box);
storeIndexPosition(OBSTACLE_START + index, usable, box, lattice);`
      })
    );
  }

  const grid = createPointNeighborGridIndexNodes(graph, {
    id: `${id}-temporal-grid`,
    positions: gridPositions,
    gridSize: [gridSize, gridSize],
    rowCount: boxCount
  });
  const gridBindings = [read('cellOffsets', grid.cellOffsets), read('objectIds', grid.sortedRows)];
  const canCheckObstacles = obstacleCount > 0;
  nodes.push(
    ...grid.nodes,
    kernel({
      variant: 'measure-cell-sizes',
      invocationCount: cellCount,
      bindings: [gridBindings[0], write('cellSizes', cellSizes)],
      body: 'cellSizes[cellSizesOffset + index] = cellOffsets[cellOffsetsOffset + index + 1u] - cellOffsets[cellOffsetsOffset + index];'
    }),
    ...reduce('largest-temporal-cell', cellSizes, largestCell, 'max'),
    kernel({
      variant: 'begin-temporal-solve',
      invocationCount: 1,
      bindings: [
        ...parameterBindings,
        read('freshValidity', freshStatus.validity),
        read('freshOverflow', freshStatus.candidateOverflow),
        read('gridOverflow', grid.gridOverflow),
        read('largestCell', largestCell),
        write('control', control),
        write('frameValidity', status.validity)
      ],
      declarations: parameterDeclarations,
      body: /* wgsl */ `
let valid = freshValidity[freshValidityOffset] != 0u && temporalParametersAreUsable(getLattice());
let overflow = freshOverflow[freshOverflowOffset] != 0u || gridOverflow[gridOverflowOffset] != 0u ||
  largestCell[largestCellOffset] > MAXIMUM_CELL_OCCUPANCY;
frameValidity[frameValidityOffset] = select(0u, 1u, valid);
control[controlOffset + CAN_RESOLVE] = select(0u, 1u, valid && !overflow);
control[controlOffset + FRAME_OVERFLOW] = select(0u, 1u, overflow);
control[controlOffset + TEMPORAL_ROUNDS] = 0u;
control[controlOffset + ROUND_ARMED] = 0u;
control[controlOffset + USE_SHORTLIST] = 0u;
control[controlOffset + USE_PROTECTED] = 0u;`
    }),
    kernel({
      variant: 'prepare-temporal-candidates',
      invocationCount: rowCount,
      bindings: [
        read('control', control),
        read('candidateInfo', candidateInfo),
        write('initialStates', initialStates),
        ...(canCheckObstacles ? [...parameterBindings, read('boxes', boxes), ...gridBindings] : [])
      ],
      declarations: canCheckObstacles
        ? PARAMETER_WGSL + LATTICE_WGSL + boxReader + getRetireCandidatesWGSL(false)
        : '',
      body: /* wgsl */ `
let word = candidateInfoOffset + index * 4u;
let live = candidateInfo[word + 3u] >> GEOMETRY_SHIFT;
var packed = REJECTED;
if (control[controlOffset + CAN_RESOLVE] != 0u && live != 0u) {
  packed = PENDING | live;
  ${canCheckObstacles ? 'packed = retireCandidates(index, packed, getLattice());' : ''}
}
initialStates[initialStatesOffset + index] = packed;`
    })
  );

  const neighborhoodBindings = [...parameterBindings, read('boxes', boxes), ...gridBindings];
  const neighborhoodDeclarations = PARAMETER_WGSL + LATTICE_WGSL + boxReader;
  const reductionShapes: (readonly [number, number])[] = [];
  for (let rows = rowCount; rows > 0; rows = Math.ceil(rows / REDUCTION_WORKGROUP_SIZE)) {
    reductionShapes.push([rows, REDUCTION_WORKGROUP_SIZE]);
    if (rows <= REDUCTION_WORKGROUP_SIZE) break;
  }
  reductionShapes.push([2, 2]);

  function solve(
    name: string,
    initial: GraphDataView<'uint32'>,
    mode: 'preferred' | 'shortlist' | 'protected' | 'ghosts',
    approval?: GraphDataView<'uint32'>
  ) {
    const states = scratch(`${name}-states`, 'uint32', rowCount);
    const pending = scratch(`${name}-pending`, 'uint32', 1);
    const gateField =
      mode === 'shortlist'
        ? 'USE_SHORTLIST'
        : mode === 'protected'
          ? 'USE_PROTECTED'
          : 'CAN_RESOLVE';
    nodes.push(
      kernel({
        variant: `initialize-${name}`,
        invocationCount: rowCount,
        bindings: [
          read('initial', initial),
          read('control', control),
          ...(approval ? [read('approval', approval), read('candidateInfo', candidateInfo)] : []),
          write('states', states),
          write('rowFlags', rowFlags)
        ],
        body: /* wgsl */ `
var packed = REJECTED;
if (control[controlOffset + ${gateField}] != 0u) {
  packed = initial[initialOffset + index];
  ${
    approval
      ? `
  if ((candidateInfo[candidateInfoOffset + 4u * index + 2u] & 1u) == 0u &&
      approval[approvalOffset + index] != APPEARANCE) { packed = REJECTED; }
  `
      : ''
  }
}
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`
      }),
      ...reduce(`initial-${name}-pending`, rowFlags, pending)
    );

    if (rowCount === 0 || maximumIterations === 0) return {states, pending};
    const dispatchGate = createWGSLDispatchGate(graph, {
      id: `${id}-${name}-dispatch`,
      operation: TEMPORAL_LABEL_PLACEMENT_OPERATION,
      shapes: [[rowCount], ...reductionShapes]
    });
    nodes.push(
      kernel({
        variant: `arm-${name}-rounds`,
        invocationCount: 1,
        bindings: [read('pendingCount', pending), write('control', control), dispatchGate.binding],
        body: /* wgsl */ `
let shouldRun = pendingCount[pendingCountOffset] != 0u;
control[controlOffset + ROUND_ARMED] = select(0u, 1u, shouldRun);
if (shouldRun) { ${dispatchGate.armWGSL} } else { ${dispatchGate.disarmWGSL} }`
      })
    );

    const ghosts = mode === 'ghosts';
    const solveBindings = [
      ...neighborhoodBindings,
      ...(ghosts ? [] : [read('candidateInfo', candidateInfo)])
    ];
    const solveDeclarations =
      neighborhoodDeclarations + getTemporalPriorityWGSL(mode === 'protected', ghosts);
    for (let round = 0; round < maximumIterations; round++) {
      const roundCondition = dispatchGate.getGate(0);
      nodes.push(
        kernel({
          variant: `choose-${name}-position`,
          invocationCount: rowCount,
          round,
          ...roundCondition,
          bindings: [...solveBindings, read('states', states), write('decisions', decisions)],
          declarations:
            solveDeclarations + RESOLVE_WGSL + (ghosts ? '' : CHOOSE_TEMPORAL_POSITION_WGSL),
          body: /* wgsl */ `
var packed = states[statesOffset + index];
if (isPending(packed)) {
  packed = ${ghosts ? 'choosePosition' : 'chooseTemporalPosition'}(index, packed, getLattice());
}
decisions[decisionsOffset + index] = packed;`
        }),
        kernel({
          variant: `retire-${name}-candidates`,
          invocationCount: rowCount,
          round,
          ...roundCondition,
          bindings: [
            ...solveBindings,
            read('decisions', decisions),
            write('states', states),
            write('rowFlags', rowFlags)
          ],
          declarations: solveDeclarations + getRetireCandidatesWGSL(true),
          body: /* wgsl */ `
var packed = decisions[decisionsOffset + index];
if (isPending(packed)) { packed = retireCandidates(index, packed, getLattice()); }
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`
        }),
        ...reduce(`remaining-${name}-${round}`, rowFlags, pending).map((node, slot) => {
          validateRequirement(
            id,
            node.type === 'compute',
            'temporal pending reduction must generate compute nodes'
          );
          const {condition, extraResources} = dispatchGate.getGate(slot + 1);
          return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
        }),
        kernel({
          variant: `advance-${name}-rounds`,
          invocationCount: 1,
          round,
          bindings: [
            read('pendingCount', pending),
            write('control', control),
            dispatchGate.binding
          ],
          body: /* wgsl */ `
let ran = control[controlOffset + ROUND_ARMED];
if (ran == 0u) { return; }
control[controlOffset + TEMPORAL_ROUNDS] += ran;
if (pendingCount[pendingCountOffset] == 0u) {
  control[controlOffset + ROUND_ARMED] = 0u;
  ${dispatchGate.disarmWGSL}
}`
        })
      );
    }
    return {states, pending};
  }

  function rankTransitions(
    name: string,
    states: GraphDataView<'uint32'>,
    includesDepartures: boolean
  ) {
    const spans = scratch(`${name}-transition-spans`, 'uint32', 2);
    const codes = scratch(`${name}-transition-codes`, 'uint32', rowCount);
    if (rowCount === 0) {
      nodes.push(
        kernel({
          variant: `empty-${name}-transition-groups`,
          invocationCount: 1,
          bindings: [write('transitionSpans', spans)],
          body: 'transitionSpans[transitionSpansOffset] = 0u; transitionSpans[transitionSpansOffset + 1u] = 0u;'
        })
      );
      return {spans, codes};
    }
    const transitionKeys = scratch(`${name}-transition-keys`, 'uint32', rowCount);
    const transitionRows = scratch(`${name}-transition-rows`, 'uint32', rowCount);
    const sortedKeys = scratch(`${name}-sorted-keys`, 'uint32', rowCount);
    const sortedRows = scratch(`${name}-sorted-rows`, 'uint32', rowCount);
    nodes.push(
      kernel({
        variant: `rank-${name}-transitions`,
        invocationCount: rowCount,
        bindings: [
          read('states', states),
          read('control', control),
          read('candidateInfo', candidateInfo),
          ...(includesDepartures ? [read('initialStates', initialStates)] : []),
          write('transitionKeys', transitionKeys),
          write('transitionRows', transitionRows)
        ],
        body:
          TRANSITION_KEYS_WGSL +
          (includesDepartures
            ? /* wgsl */ `
let definite = initialStates[initialStatesOffset + index] == REJECTED;
let noProtection = control[controlOffset + USE_PROTECTED] == 0u;
if (control[controlOffset + CAN_RESOLVE] != 0u && admitted &&
    (definite || (noProtection && packed == REJECTED))) {
  key = DEPARTURE_KEYS + tier * SLOT_KEY_COUNT + index;
}
`
            : '') +
          /* wgsl */ `
transitionKeys[transitionKeysOffset + index] = key;
transitionRows[transitionRowsOffset + index] = index;`
      }),
      ...new GPUSort({
        id: `${id}-${name}-transition-sort`,
        keys: transitionKeys,
        values: transitionRows,
        outputKeys: sortedKeys,
        outputValues: sortedRows,
        keyBits: 24
      }).getCommandNodes(graph),
      kernel({
        variant: `find-${name}-transition-groups`,
        invocationCount: 1,
        bindings: [read('sortedKeys', sortedKeys), write('transitionSpans', spans)],
        declarations: getBinarySearchWGSL('sortedKeys'),
        body: /* wgsl */ `
let departures = lowerBoundSortedKeys(0u, LABEL_COUNT, DEPARTURE_KEYS);
let unchanged = lowerBoundSortedKeys(departures, LABEL_COUNT, UNCHANGED_KEYS);
transitionSpans[transitionSpansOffset] = departures;
transitionSpans[transitionSpansOffset + 1u] = unchanged - departures;`
      }),
      kernel({
        variant: `apply-${name}-transition-budgets`,
        invocationCount: rowCount,
        bindings: [
          ...parameterBindings,
          read('sortedRows', sortedRows),
          read('control', control),
          read('transitionSpans', spans),
          write('transitionCodes', codes)
        ],
        declarations: parameterDeclarations,
        body: /* wgsl */ `
let row = sortedRows[sortedRowsOffset + index];
let appearanceCount = transitionSpans[transitionSpansOffset];
let disappearanceCount = transitionSpans[transitionSpansOffset + 1u];
var decision = NO_TRANSITION;
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  if (index < appearanceCount) {
    decision = select(DEFERRED, APPEARANCE, index < u32(getAppearanceBudget()));
  } else if (index < appearanceCount + disappearanceCount) {
    decision = select(DEFERRED, DISAPPEARANCE, index - appearanceCount < u32(getDisappearanceBudget()));
  }
}
transitionCodes[transitionCodesOffset + row] = decision;`
      })
    );
    return {spans, codes};
  }

  const preferred = solve('temporal', initialStates, 'preferred');
  const proposed = rankTransitions('proposed', preferred.states, false);
  nodes.push(
    kernel({
      variant: 'choose-shortlist',
      invocationCount: 1,
      bindings: [
        ...parameterBindings,
        read('transitionSpans', proposed.spans),
        read('preferredPending', preferred.pending),
        write('control', control)
      ],
      declarations: parameterDeclarations,
      body: /* wgsl */ `
if (control[controlOffset + CAN_RESOLVE] != 0u && preferredPending[preferredPendingOffset] == 0u) {
  control[controlOffset + USE_SHORTLIST] =
    select(0u, 1u, transitionSpans[transitionSpansOffset] > u32(getAppearanceBudget()));
}`
    })
  );
  const shortlist = solve('shortlist', initialStates, 'shortlist', proposed.codes);
  const proposedDepartures = scratch('proposed-departures', 'uint32', 1);
  nodes.push(
    kernel({
      variant: 'measure-departure-demand',
      invocationCount: rowCount,
      bindings: [
        read('preferredStates', preferred.states),
        read('shortlistStates', shortlist.states),
        read('candidateInfo', candidateInfo),
        read('control', control),
        write('rowFlags', rowFlags)
      ],
      body: /* wgsl */ `
let useShortlist = control[controlOffset + USE_SHORTLIST] != 0u;
let packed = select(preferredStates[preferredStatesOffset + index],
  shortlistStates[shortlistStatesOffset + index], useShortlist);
let admitted = (candidateInfo[candidateInfoOffset + index * 4u + 2u] & 1u) != 0u;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, admitted && packed == REJECTED);`
    }),
    ...reduce('proposed-departure-count', rowFlags, proposedDepartures),
    kernel({
      variant: 'choose-protection',
      invocationCount: 1,
      bindings: [
        ...parameterBindings,
        read('preferredPending', preferred.pending),
        read('shortlistPending', shortlist.pending),
        read('departureDemand', proposedDepartures),
        write('control', control)
      ],
      declarations: parameterDeclarations,
      body: /* wgsl */ `
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  let pending = preferredPending[preferredPendingOffset] != 0u || shortlistPending[shortlistPendingOffset] != 0u;
  let overBudget = departureDemand[departureDemandOffset] > u32(getDisappearanceBudget());
  control[controlOffset + USE_PROTECTED] = select(0u, 1u, pending || overBudget);
}`
    })
  );

  // When the shortlist cannot be committed, keep incumbents ahead of every newcomer.
  // Independent admissions can still fill space left over by those incumbents.
  const protectedLayout = solve('protected', initialStates, 'protected');
  const effective = scratch('effective-states', 'uint32', rowCount);
  nodes.push(
    kernel({
      variant: 'choose-frame-layout',
      invocationCount: rowCount,
      bindings: [
        read('preferredStates', preferred.states),
        read('shortlistStates', shortlist.states),
        read('protectedStates', protectedLayout.states),
        read('control', control),
        write('effective', effective)
      ],
      body: /* wgsl */ `
let shortlisted = select(preferredStates[preferredStatesOffset + index],
  shortlistStates[shortlistStatesOffset + index], control[controlOffset + USE_SHORTLIST] != 0u);
effective[effectiveOffset + index] = select(shortlisted,
  protectedStates[protectedStatesOffset + index], control[controlOffset + USE_PROTECTED] != 0u);`
    })
  );
  const committed = rankTransitions('committed', effective, true);
  const ghostInitial = scratch('ghost-initial-states', 'uint32', rowCount);
  nodes.push(
    kernel({
      variant: 'update-history',
      invocationCount: rowCount,
      bindings: [
        ...parameterBindings,
        read('control', control),
        read('states', effective),
        read('candidateInfo', candidateInfo),
        read('transitionCodes', committed.codes),
        write('history', state),
        write('opacityOutput', output.opacity),
        write('drawCandidates', drawCandidates)
      ],
      declarations: parameterDeclarations,
      body: UPDATE_HISTORY_WGSL
    }),
    kernel({
      variant: 'prepare-ghost-candidates',
      invocationCount: rowCount,
      bindings: [
        ...neighborhoodBindings,
        read('drawCandidates', drawCandidates),
        write('initial', ghostInitial)
      ],
      declarations: neighborhoodDeclarations + GHOST_ELIGIBILITY_WGSL,
      body: /* wgsl */ `
let draw = drawCandidates[drawCandidatesOffset + index];
var packed = REJECTED;
if ((draw & GHOST_BIT) != 0u) {
  let slot = draw & DRAW_SLOT_MASK;
  let box = loadBox(index * CANDIDATE_COUNT + slot);
  if (ghostHasClearPrimary(index, box, getLattice())) { packed = PENDING | candidateBit(slot); }
}
initial[initialOffset + index] = packed;`
    })
  );
  const ghosts = solve('ghosts', ghostInitial, 'ghosts');

  nodes.push(
    kernel({
      variant: 'publish-boxes',
      invocationCount: rowCount,
      bindings: [
        read('boxes', boxes),
        read('drawCandidates', drawCandidates),
        read('ghostStates', ghosts.states),
        write('chosenOutput', output.chosenPositions),
        write('boxOutput', output.boxes),
        write('validityOutput', output.validity)
      ],
      declarations: GET_NAN_WGSL + boxReader + getWriteBoxWGSL('boxOutput', 'storeOutputBox'),
      body: PUBLISH_DRAW_WGSL
    }),
    ...reduce('drawable-count', output.validity, status.count),
    kernel({
      variant: 'invalid-row-flags',
      invocationCount: rowCount,
      bindings: [read('rowEligibility', rowEligibility), write('rowFlags', rowFlags)],
      body: 'rowFlags[rowFlagsOffset + index] = select(0u, 1u, (rowEligibility[rowEligibilityOffset + index] & ROW_INVALID) != 0u);'
    }),
    ...reduce('invalid-temporal-rows', rowFlags, temporalInvalid),
    kernel({
      variant: 'precision-row-flags',
      invocationCount: rowCount,
      bindings: [read('candidateInfo', candidateInfo), write('rowFlags', rowFlags)],
      body: /* wgsl */ `
let word = candidateInfo[candidateInfoOffset + index * 4u + 3u];
rowFlags[rowFlagsOffset + index] = select(0u, 1u, (word & FOOTPRINT_PRECISION_LOSS) != 0u);`
    }),
    ...reduce('temporal-precision', rowFlags, temporalApproximation),
    kernel({
      variant: 'unresolved-row-flags',
      invocationCount: rowCount,
      bindings: [
        read('preferredStates', preferred.states),
        read('shortlistStates', shortlist.states),
        read('effective', effective),
        read('candidateInfo', candidateInfo),
        read('ghostStates', ghosts.states),
        read('control', control),
        read('transitionCodes', committed.codes),
        write('rowFlags', rowFlags)
      ],
      body: /* wgsl */ `
let preferred = preferredStates[preferredStatesOffset + index];
let shortlisted = shortlistStates[shortlistStatesOffset + index];
let packed = effective[effectiveOffset + index];
let decision = transitionCodes[transitionCodesOffset + index];
let admitted = (candidateInfo[candidateInfoOffset + index * 4u + 2u] & 1u) != 0u;
let pending = isPending(preferred) || isPending(shortlisted) || isPending(packed) ||
  isPending(ghostStates[ghostStatesOffset + index]);
let lostAppearance = !admitted && preferred < CANDIDATE_COUNT && decision != APPEARANCE;
let withheldDeparture = admitted && decision != DISAPPEARANCE &&
  (packed == REJECTED || (preferred == REJECTED && control[controlOffset + USE_PROTECTED] != 0u));
let unresolved = control[controlOffset + CAN_RESOLVE] == 0u ||
  pending || decision == DEFERRED || lostAppearance || withheldDeparture;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, unresolved);`
    }),
    ...reduce('unresolved-temporal-rows', rowFlags, status.unresolvedCount),
    kernel({
      variant: 'publish-transition-counts',
      invocationCount: 1,
      bindings: [
        ...parameterBindings,
        read('control', control),
        read('transitionSpans', committed.spans),
        write('appearances', status.appearanceCount),
        write('disappearances', status.disappearanceCount)
      ],
      declarations: parameterDeclarations,
      body: /* wgsl */ `
var appearanceCount = 0u;
var disappearanceCount = 0u;
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  appearanceCount = min(transitionSpans[transitionSpansOffset], u32(getAppearanceBudget()));
  disappearanceCount = min(transitionSpans[transitionSpansOffset + 1u], u32(getDisappearanceBudget()));
}
appearances[appearancesOffset] = appearanceCount;
disappearances[disappearancesOffset] = disappearanceCount;`
    }),
    kernel({
      variant: 'publish-invalid-count',
      invocationCount: 1,
      bindings: [
        read('freshInvalid', freshStatus.invalidCount),
        read('temporalInvalid', temporalInvalid),
        write('invalidCount', status.invalidCount)
      ],
      body: 'invalidCount[invalidCountOffset] = freshInvalid[freshInvalidOffset] + temporalInvalid[temporalInvalidOffset];'
    }),
    kernel({
      variant: 'publish-iterations',
      invocationCount: 1,
      bindings: [
        read('control', control),
        read('freshIterations', freshStatus.iterationCount),
        read('temporalPending', preferred.pending),
        read('shortlistPending', shortlist.pending),
        read('protectedPending', protectedLayout.pending),
        read('ghostPending', ghosts.pending),
        write('iterationCount', status.iterationCount),
        write('iterationLimitReached', status.iterationLimitReached)
      ],
      body: /* wgsl */ `
let pending = (temporalPending[temporalPendingOffset] | shortlistPending[shortlistPendingOffset] |
  protectedPending[protectedPendingOffset] | ghostPending[ghostPendingOffset]) != 0u;
iterationCount[iterationCountOffset] = freshIterations[freshIterationsOffset] + control[controlOffset + TEMPORAL_ROUNDS];
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, pending);`
    }),
    kernel({
      variant: 'publish-solve-flags',
      invocationCount: 1,
      bindings: [
        read('control', control),
        read('iterationLimitReached', status.iterationLimitReached),
        write('candidateOverflow', status.candidateOverflow),
        write('converged', status.converged)
      ],
      body: /* wgsl */ `
candidateOverflow[candidateOverflowOffset] = control[controlOffset + FRAME_OVERFLOW];
converged[convergedOffset] = select(0u, 1u,
  control[controlOffset + CAN_RESOLVE] != 0u && iterationLimitReached[iterationLimitReachedOffset] == 0u);`
    }),
    kernel({
      variant: 'publish-completeness',
      invocationCount: 1,
      bindings: [
        read('converged', status.converged),
        read('unresolvedCount', status.unresolvedCount),
        read('invalidCount', status.invalidCount),
        read('freshApproximation', freshStatus.approximation),
        read('temporalApproximation', temporalApproximation),
        write('approximation', status.approximation),
        write('complete', status.complete)
      ],
      body: /* wgsl */ `
let precisionLoss = select(0u, 1u,
  (freshApproximation[freshApproximationOffset] | temporalApproximation[temporalApproximationOffset]) != 0u);
let certified = converged[convergedOffset] != 0u && invalidCount[invalidCountOffset] == 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u && precisionLoss == 0u;
approximation[approximationOffset] = precisionLoss;
complete[completeOffset] = select(0u, 1u, certified);`
    })
  );
  return nodes;
}
