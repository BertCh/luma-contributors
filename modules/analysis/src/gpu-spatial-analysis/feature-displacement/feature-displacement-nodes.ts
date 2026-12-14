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
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DISPLACEMENT_COORDINATE_WGSL,
  DISPLACEMENT_DISTANCE_COMPARISON_WGSL,
  DISPLACEMENT_SEPARATION_SHORTFALL_WGSL
} from './feature-displacement-distance-wgsl';
import {
  DISPLACEMENT_CANDIDATE_ENCODING_WGSL,
  DISPLACEMENT_CANDIDATES_WGSL,
  DISPLACEMENT_CHECK_PROPOSAL_WGSL,
  DISPLACEMENT_COUNT_UNRESOLVED_WGSL,
  DISPLACEMENT_DIRECTION_WGSL,
  DISPLACEMENT_GRID_WGSL,
  DISPLACEMENT_INITIALIZE_WGSL,
  DISPLACEMENT_ITERATE_WGSL,
  DISPLACEMENT_LOAD_FINAL_STATE_WGSL,
  DISPLACEMENT_LOAD_PROPOSAL_WGSL,
  DISPLACEMENT_LOAD_STATE_WGSL,
  DISPLACEMENT_POSITION_WGSL,
  DISPLACEMENT_PROPOSAL_WGSL,
  DISPLACEMENT_SETTINGS_WGSL
} from './feature-displacement-kernels';
import type {GPUFeatureDisplacementProps} from './gpu-feature-displacement';

const WORKGROUP_SIZE = 64;

type DisplacementNodeProps = Required<Omit<GPUFeatureDisplacementProps, 'spatialContext'>>;

function read(name: string, view: GraphDataView, type: 'f32' | 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(name: string, view: GraphDataView, type: 'f32' | 'u32'): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getFeatureDisplacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: DisplacementNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, positions, parameters, output, candidateCapacity, gridSide, maximumIterations} = props;
  const status = output.status;
  const rowCount = positions.length;
  const cellCount = gridSide ** 2;
  if (rowCount > 0) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'positions rows × (candidateCapacity + 1) scratch',
      rowCount * (candidateCapacity + 1) * Uint32Array.BYTES_PER_ELEMENT,
      'Reduce positions rows or candidateCapacity'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'gridSide squared plus one cell offsets',
      (cellCount + 1) * Uint32Array.BYTES_PER_ELEMENT,
      'Reduce gridSide'
    );
  }
  const createNode = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>,
    index?: number
  ) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-${variant}${index === undefined ? '' : `-${index}`}`,
      operation: 'GPUFeatureDisplacement',
      variant,
      ...options
    });
  const parameterBinding = read('parameters', parameters, 'f32');
  const writeApproximation = write('approximation', status.approximation, 'u32');
  const iterationBindings = [
    write('iterationCount', status.iterationCount, 'u32'),
    write('converged', status.converged, 'u32'),
    write('iterationLimitReached', status.iterationLimitReached, 'u32')
  ];
  if (rowCount === 0) {
    return [
      createNode('empty-counts', {
        invocationCount: 1,
        bindings: [
          write('candidateOverflow', status.candidateOverflow, 'u32'),
          write('unresolvedCount', status.unresolvedCount, 'u32'),
          write('invalidCount', status.invalidCount, 'u32')
        ],
        body: `candidateOverflow[candidateOverflowOffset] = 0u;
unresolvedCount[unresolvedCountOffset] = 0u;
invalidCount[invalidCountOffset] = 0u;`
      }),
      createNode('empty-iterations', {
        invocationCount: 1,
        bindings: [parameterBinding, ...iterationBindings, writeApproximation],
        declarations: DISPLACEMENT_SETTINGS_WGSL,
        body: `iterationCount[iterationCountOffset] = 0u;
converged[convergedOffset] = select(0u, 1u, validSettings(loadSettings()));
iterationLimitReached[iterationLimitReachedOffset] = 0u;
approximation[approximationOffset] = 1u;`
      })
    ];
  }

  const scratch = <Format extends 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ) => createTransientView(graph, `${id}-${name}`, format, rows);
  const keys = scratch('keys', 'uint32', rowCount);
  const sourceRows = scratch('source-rows', 'uint32', rowCount);
  const candidates = scratch('candidates', 'uint32', rowCount * (candidateCapacity + 1));
  const firstState = scratch('first-state', 'float32x2', rowCount);
  const secondState = scratch('second-state', 'float32x2', rowCount);
  const executedIterations = scratch('executed-iterations', 'uint32', 1);
  const overflowRows = scratch('overflow-rows', 'uint32', rowCount);
  const activeRows = scratch('active-rows', 'uint32', rowCount);
  const conflictsPresent = scratch('active', 'uint32', 1);
  const proposedPositions = scratch('proposed-positions', 'float32x2', rowCount);
  const proposalRows = scratch('proposal-rows', 'uint32', rowCount);
  const proposalCheck = scratch('proposal-check', 'uint32', 1);
  const invalidRows = scratch('invalid-rows', 'uint32', rowCount);
  const unresolvedRows = scratch('unresolved-rows', 'uint32', rowCount);

  const rowNode = (
    variant: string,
    bindings: WGSLKernelBinding[],
    declarations: string,
    body: string,
    dispatch?: Pick<WGSLKernelProps<Parameters>, 'condition' | 'extraResources' | 'guardIndex'>,
    index?: number
  ) =>
    createNode(
      variant,
      {
        invocationCount: rowCount,
        workgroupSize: WORKGROUP_SIZE,
        bindings,
        declarations,
        body,
        ...dispatch
      },
      index
    );
  const reduce = (
    name: string,
    input: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>,
    operation: 'sum' | 'max'
  ) =>
    new GPUReduction({
      id: `${id}-reduce-${name}`,
      input,
      output: destination,
      operation
    }).getCommandNodes(graph);
  const positionsBinding = read('positions', positions, 'f32');
  const readKeys = read('keys', keys, 'u32');
  const readCandidates = read('candidates', candidates, 'u32');
  const readOverflow = read('candidateOverflow', status.candidateOverflow, 'u32');
  const readActive = read('conflictsPresent', conflictsPresent, 'u32');
  const settingsAndPosition = `${DISPLACEMENT_SETTINGS_WGSL}\n${DISPLACEMENT_POSITION_WGSL}`;
  const gridDeclarations = `const GRID_SIDE: u32 = ${gridSide}u;
const CELL_COUNT: u32 = ${cellCount}u;`;
  const candidateDeclarations = `const CANDIDATE_CAPACITY: u32 = ${candidateCapacity}u;
${settingsAndPosition}\n${DISPLACEMENT_CANDIDATE_ENCODING_WGSL}`;
  const distanceDeclarations = `${candidateDeclarations}\n${DISPLACEMENT_DISTANCE_COMPARISON_WGSL}`;
  const iterateDeclarations = `${distanceDeclarations}
${DISPLACEMENT_SEPARATION_SHORTFALL_WGSL}
${DISPLACEMENT_LOAD_STATE_WGSL}\n${DISPLACEMENT_DIRECTION_WGSL}
var<workgroup> workgroupChanged: atomic<u32>;`;
  const nodes = [
    rowNode(
      'initialize',
      [
        positionsBinding,
        parameterBinding,
        write('keys', keys, 'u32'),
        write('sourceRows', sourceRows, 'u32'),
        write('firstState', firstState, 'f32'),
        write('secondState', secondState, 'f32'),
        write('executedIterations', executedIterations, 'u32'),
        writeApproximation
      ],
      `${gridDeclarations}\n${settingsAndPosition}\n${DISPLACEMENT_GRID_WGSL}`,
      DISPLACEMENT_INITIALIZE_WGSL
    )
  ];
  const grid = createPointNeighborGridIndexNodes(graph, {
    id: `${id}-grid`,
    rowCount,
    cellKeys: keys,
    sourceRows,
    cellCount
  });
  nodes.push(
    ...grid.nodes,
    rowNode(
      'candidates',
      [
        positionsBinding,
        parameterBinding,
        readKeys,
        read('cellOffsets', grid.cellOffsets, 'u32'),
        read('sortedRows', grid.sortedRows, 'u32'),
        write('candidates', candidates, 'u32'),
        write('overflowRows', overflowRows, 'u32'),
        write('activeRows', activeRows, 'u32')
      ],
      `${gridDeclarations}\n${distanceDeclarations}`,
      DISPLACEMENT_CANDIDATES_WGSL
    ),
    ...reduce('overflow', overflowRows, status.candidateOverflow, 'max'),
    ...reduce('active', activeRows, conflictsPresent, 'max')
  );

  if (maximumIterations > 0) {
    const changed = getWGSLKernelBinding('changed', scratch('changed', 'uint32', 1), 'atomic');
    const gate = createWGSLDispatchGate(graph, {
      id: `${id}-iteration-dispatch`,
      operation: 'GPUFeatureDisplacement',
      shapes: [[rowCount, WORKGROUP_SIZE]]
    });
    nodes.push(
      createNode('prepare-iterations', {
        invocationCount: 1,
        bindings: [parameterBinding, readActive, readOverflow, gate.binding, changed],
        declarations: DISPLACEMENT_SETTINGS_WGSL,
        body: `atomicStore(&changed[changedOffset], 0u);
if (loadSettings().cap > 0.0 && conflictsPresent[conflictsPresentOffset] != 0u
    && candidateOverflow[candidateOverflowOffset] == 0u) {
  ${gate.armWGSL}
} else {
  ${gate.disarmWGSL}
}`
      })
    );
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const [current, next] =
        iteration % 2 === 0 ? [firstState, secondState] : [secondState, firstState];
      nodes.push(
        rowNode(
          'iterate',
          [
            positionsBinding,
            parameterBinding,
            readCandidates,
            read('displacement', current, 'f32'),
            write('nextDisplacement', next, 'f32'),
            changed
          ],
          iterateDeclarations,
          DISPLACEMENT_ITERATE_WGSL,
          {...gate.getGate(0), guardIndex: false},
          iteration
        ),
        // The gate cannot be an indirect argument and a writable binding in the same dispatch.
        createNode(
          'advance-iterations',
          {
            invocationCount: 1,
            bindings: [
              gate.binding,
              changed,
              write('executedIterations', executedIterations, 'u32')
            ],
            body: `if (dispatch[dispatchOffset] == 0u) { return; }
executedIterations[executedIterationsOffset] = executedIterations[executedIterationsOffset] + 1u;
if (atomicExchange(&changed[changedOffset], 0u) == 0u) {
  ${gate.disarmWGSL}
}`
          },
          iteration
        )
      );
    }
  }

  // Choose the last written buffer, including the initial zero state for gated-off solves.
  const readExecutedIterations = read('executedIterations', executedIterations, 'u32');
  const finalStateBindings = [
    read('firstState', firstState, 'f32'),
    read('secondState', secondState, 'f32'),
    readExecutedIterations
  ];
  const readProposalCheck = read('proposalCheck', proposalCheck, 'u32');
  const readProposedPositions = read('proposedPositions', proposedPositions, 'f32');
  nodes.push(
    rowNode(
      'make-proposal',
      [
        positionsBinding,
        parameterBinding,
        readKeys,
        ...finalStateBindings,
        write('proposedPositions', proposedPositions, 'f32')
      ],
      `${gridDeclarations}\n${settingsAndPosition}\n${DISPLACEMENT_DISTANCE_COMPARISON_WGSL}
${DISPLACEMENT_LOAD_FINAL_STATE_WGSL}\n${DISPLACEMENT_PROPOSAL_WGSL}`,
      `var position = loadPosition(index);
if (keys[keysOffset + index] != CELL_COUNT) {
  position = proposePosition(index, loadSettings().cap);
}
let element = proposedPositionsOffset + index * 2u;
proposedPositions[element] = position.x;
proposedPositions[element + 1u] = position.y;`
    ),
    rowNode(
      'check-proposal',
      [
        positionsBinding,
        parameterBinding,
        readCandidates,
        ...finalStateBindings,
        readProposedPositions,
        write('proposalRows', proposalRows, 'u32')
      ],
      `${distanceDeclarations}\n${DISPLACEMENT_LOAD_FINAL_STATE_WGSL}\n${DISPLACEMENT_LOAD_PROPOSAL_WGSL}`,
      DISPLACEMENT_CHECK_PROPOSAL_WGSL
    ),
    ...reduce('proposal-check', proposalRows, proposalCheck, 'max'),
    rowNode(
      'publish-positions',
      [
        positionsBinding,
        readKeys,
        readProposedPositions,
        readProposalCheck,
        write('publishedPositions', output.positions, 'f32'),
        write('displacementMagnitude', output.displacementMagnitude, 'f32'),
        write('validity', output.validity, 'u32')
      ],
      `${gridDeclarations}\n${DISPLACEMENT_POSITION_WGSL}\n${DISPLACEMENT_LOAD_PROPOSAL_WGSL}
${DISPLACEMENT_COORDINATE_WGSL}\n${DISPLACEMENT_DIRECTION_WGSL}\n${GET_NAN_WGSL}`,
      `
let original = loadPosition(index);
let valid = keys[keysOffset + index] != CELL_COUNT;
var position = original;
var movement = getNaN();
if (valid) {
  if (proposalCheck[proposalCheckOffset] < 2u) {
    position = loadProposedPosition(index);
  }
  movement = getDisplacementDirection(position, original, vec2f(0.0)).z;
}
let element = publishedPositionsOffset + index * 2u;
publishedPositions[element] = position.x;
publishedPositions[element + 1u] = position.y;
displacementMagnitude[displacementMagnitudeOffset + index] = movement;
validity[validityOffset + index] = select(0u, 1u, valid);
`
    ),
    rowNode(
      'count-unresolved',
      [
        read('positions', output.positions, 'f32'),
        parameterBinding,
        readCandidates,
        read('validity', output.validity, 'u32'),
        write('unresolvedRows', unresolvedRows, 'u32'),
        write('invalidRows', invalidRows, 'u32')
      ],
      distanceDeclarations,
      `${DISPLACEMENT_COUNT_UNRESOLVED_WGSL}
invalidRows[invalidRowsOffset + index] = 1u - validity[validityOffset + index];`
    ),
    ...reduce('unresolved', unresolvedRows, status.unresolvedCount, 'sum'),
    ...reduce('invalid', invalidRows, status.invalidCount, 'sum'),
    createNode('publish-iterations', {
      invocationCount: 1,
      bindings: [
        parameterBinding,
        readActive,
        readOverflow,
        readProposalCheck,
        readExecutedIterations,
        ...iterationBindings
      ],
      declarations: `${DISPLACEMENT_SETTINGS_WGSL}
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;`,
      body: `let settings = loadSettings();
let usable = validSettings(settings) && candidateOverflow[candidateOverflowOffset] == 0u;
let solve = usable && settings.cap > 0.0 && conflictsPresent[conflictsPresentOffset] != 0u;
let executed = executedIterations[executedIterationsOffset];
let settled = usable && (!solve || (executed > 0u && proposalCheck[proposalCheckOffset] == 0u));
iterationCount[iterationCountOffset] = executed;
converged[convergedOffset] = select(0u, 1u, settled);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, solve && !settled && executed == MAXIMUM_ITERATIONS);`
    })
  );
  return nodes;
}
