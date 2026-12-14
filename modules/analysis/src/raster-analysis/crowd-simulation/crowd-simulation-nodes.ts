// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUGridIndex} from '@luma.gl/graph/gpu-geospatial';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  CROWD_AFFINE_WGSL,
  CROWD_CONTROLS_WGSL,
  CROWD_DIAGNOSTIC_LENGTH,
  CROWD_DIAGNOSTICS_WGSL,
  CROWD_STEP_WGSL,
  CROWD_VALIDATE_CONTROLS_WGSL,
  CROWD_VECTOR_WGSL,
  getCrowdAgentStateStride,
  getCrowdFieldWGSL,
  getCrowdGridWGSL,
  getCrowdStateWGSL
} from './crowd-simulation-kernels';
import {
  GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL,
  type CrowdGridAffine
} from './crowd-simulation-parameters';
import type {CrowdSimulationNodeProps} from './gpu-crowd-simulation';

const OPERATION = 'GPUCrowdSimulation';
/** Upper bound on setup and publication kernels, including empty-agent cases. */
export const CROWD_FIXED_COMMAND_NODE_COUNT = 8;
/** Gate update, index positioning, neighbor ordering, movement and commit. */
export const CROWD_STEP_COMMAND_NODE_COUNT = 5;

export function getCrowdSimulationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: CrowdSimulationNodeProps,
  affine: CrowdGridAffine
): readonly GPUCommandNode<Parameters>[] {
  const {
    grid,
    positions,
    velocities,
    goals,
    navigation,
    destinations,
    passability,
    parameters,
    output
  } = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const destinationCount = destinations?.count ?? 1;
  const multipleDestinations = destinationCount > 1;
  const passabilityIndex = multipleDestinations ? 'cellIndex' : 'index';
  const navigationCellCount = cellCount * destinationCount;
  const agentStateStride = getCrowdAgentStateStride(destinationCount);
  const stateWGSL = getCrowdStateWGSL(destinationCount);
  const fieldWGSL = getCrowdFieldWGSL(destinationCount, cellCount);
  const agentCount = positions.length;
  const hasSteps = agentCount > 0 && props.maximumSteps > 0;
  const field = createTransientView(graph, `${id}-field`, 'float32', navigationCellCount);
  const occupancy = createTransientView(graph, `${id}-occupancy`, 'uint32', cellCount);
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    CROWD_DIAGNOSTIC_LENGTH
  );
  const controlsBinding: WGSLKernelBinding = {
    name: 'controls',
    view: parameters,
    type: 'f32',
    access: 'read'
  };
  const fieldBinding: WGSLKernelBinding = {name: 'field', view: field, type: 'f32', access: 'read'};
  const diagnosticsBinding: WGSLKernelBinding = {
    name: 'diagnostics',
    view: diagnostics,
    type: 'u32',
    access: 'read'
  };
  const atomicDiagnosticsBinding: WGSLKernelBinding = {
    ...diagnosticsBinding,
    type: 'atomic<u32>',
    access: 'read_write'
  };
  const gridWGSL = getCrowdGridWGSL(width, height);
  const rasterBindings: WGSLKernelBinding[] = [
    {name: 'costs', view: navigation.values, type: 'f32', access: 'read'},
    {name: 'openCells', view: passability.storage.values, type: 'u32', access: 'read'},
    {...fieldBinding, access: 'read_write'}
  ];
  if (navigation.validity) {
    rasterBindings.push({
      name: 'costValidity',
      view: navigation.validity,
      type: 'u32',
      access: 'read'
    });
  }
  if (passability.validity) {
    rasterBindings.push({
      name: 'wallValidity',
      view: passability.validity,
      type: 'u32',
      access: 'read'
    });
  }
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-begin`,
      operation: OPERATION,
      variant: 'begin',
      bindings: [controlsBinding, {...diagnosticsBinding, access: 'read_write'}],
      invocationCount: 1,
      declarations: `${CROWD_DIAGNOSTICS_WGSL}${CROWD_VALIDATE_CONTROLS_WGSL}`,
      constants: {
        EXPECTED_ORIGIN_X: affine[0],
        EXPECTED_ORIGIN_Y: affine[1],
        EXPECTED_COLUMN_STEP: affine[2],
        EXPECTED_ROW_STEP: affine[3]
      },
      body: /* wgsl */ `
  let valid = validControls();
  diagnostics[diagnosticsOffset + PARAMETERS_VALID] = select(0u, 1u, valid);
  diagnostics[diagnosticsOffset + INVALID_COUNT] = 0u;
  diagnostics[diagnosticsOffset + ARRIVAL_COUNT] = 0u;
  diagnostics[diagnosticsOffset + UNRESOLVED_COUNT] = 0u;
  diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW] = 0u;
  diagnostics[diagnosticsOffset + LIVE_COUNT] = 0u;
  diagnostics[diagnosticsOffset + STEP_COUNT] = 0u;
  `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-field`,
      operation: OPERATION,
      variant: 'field',
      bindings: rasterBindings,
      invocationCount: navigationCellCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  let cost = costs[costsOffset + index];
  ${multipleDestinations ? `let cellIndex = index % ${cellCount}u;` : ''}
  let isOpen = openCells[openCellsOffset + ${passabilityIndex}] != 0u &&
    ${navigation.validity ? 'costValidity[costValidityOffset + index] != 0u &&' : ''}
    ${passability.validity ? `wallValidity[wallValidityOffset + ${passabilityIndex}] != 0u &&` : ''}
    isFiniteValue(cost) && cost >= 0.0;
  field[fieldOffset + index] = select(-1.0, cost, isOpen);
  `
    }),
    createFillNode(graph, {
      id: `${id}-clear-occupancy`,
      operation: OPERATION,
      view: occupancy,
      type: 'u32',
      value: '0u'
    })
  ];

  if (agentCount > 0) {
    const first = createTransientView(
      graph,
      `${id}-agent-a`,
      'float32',
      agentCount * agentStateStride
    );
    const alternate = hasSteps
      ? createTransientView(graph, `${id}-agent-b`, 'float32', agentCount * agentStateStride)
      : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-initial-agents`,
        operation: OPERATION,
        variant: 'initial-agents',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'velocities', view: velocities, type: 'f32', access: 'read'},
          {name: 'goals', view: goals, type: 'f32', access: 'read'},
          {name: 'agents', view: first, type: 'f32', access: 'read_write'},
          controlsBinding,
          fieldBinding,
          atomicDiagnosticsBinding,
          ...(destinations
            ? [
                {
                  name: 'destinationRows',
                  view: destinations.agentDestinationRows,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : [])
        ],
        invocationCount: agentCount,
        declarations: `
${gridWGSL}${stateWGSL}${CROWD_DIAGNOSTICS_WGSL}${fieldWGSL}
${CROWD_CONTROLS_WGSL}${CROWD_VECTOR_WGSL}${IS_FINITE_VALUE_WGSL}
`,
        body: /* wgsl */ `
  var position = vec2f(0.0);
  var velocity = vec2f(0.0);
  var goal = vec2f(0.0);
  var mode = INVALID_AGENT;
  ${destinations ? 'let destinationRow = destinationRows[destinationRowsOffset + index];' : ''}
  if (atomicLoad(&diagnostics[diagnosticsOffset + PARAMETERS_VALID]) != 0u${
    destinations ? ` && destinationRow < ${destinationCount}u` : ''
  }) {
    ${multipleDestinations ? 'destinationFieldOffset = destinationRow * DESTINATION_FIELD_CELL_COUNT;' : ''}
    let row = index * 2u;
    let worldPosition = vec2f(positions[positionsOffset + row], positions[positionsOffset + row + 1u]);
    let worldGoal = vec2f(goals[goalsOffset + row], goals[goalsOffset + row + 1u]);
    let worldVelocity = vec2f(velocities[velocitiesOffset + row], velocities[velocitiesOffset + row + 1u]);
    if (isFiniteValue(worldPosition.x) && isFiniteValue(worldPosition.y) &&
        isFiniteValue(worldGoal.x) && isFiniteValue(worldGoal.y) &&
        isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y)) {
      let initial = toLattice(worldPosition);
      let destination = toLattice(worldGoal);
      if (inBounds(initial) && inBounds(destination) &&
          cellCost(vec2i(floor(initial))) >= 0.0 && cellCost(vec2i(floor(destination))) >= 0.0) {
        let settings = readControls();
        position = worldPosition;
        goal = destination;
        mode = ARRIVED_AGENT;
        if (length(initial - destination) > settings.arrivalTolerance / abs(signedCellSize().x)) {
          mode = MOVING_AGENT;
          velocity = capSpeed(worldVelocity, settings.freeSpeed);
          atomicAdd(&diagnostics[diagnosticsOffset + LIVE_COUNT], 1u);
        }
      }
    }
  }
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  agents[base] = position.x;
  agents[base + 1u] = position.y;
  agents[base + 2u] = velocity.x;
  agents[base + 3u] = velocity.y;
  agents[base + 4u] = goal.x;
  agents[base + 5u] = goal.y;
  agents[base + 6u] = mode;
  ${
    multipleDestinations
      ? 'agents[base + AGENT_DESTINATION_SLOT] = f32(select(0u, destinationRow, mode != INVALID_AGENT));'
      : ''
  }
  `
      })
    );

    if (alternate) {
      const gridPositions = createTransientView(
        graph,
        `${id}-grid-positions`,
        'float32x2',
        agentCount
      );
      const offsets = createTransientView(graph, `${id}-grid-offsets`, 'uint32', cellCount + 1);
      const objectIds = createTransientView(graph, `${id}-grid-ids`, 'uint32', agentCount);
      const indexCount = createTransientView(graph, `${id}-grid-count`, 'uint32', 1);
      const indexOverflow = createTransientView(graph, `${id}-grid-overflow`, 'uint32', 1);
      const sortedRows = createTransientView(
        graph,
        `${id}-ordered-neighbors`,
        'uint32',
        agentCount
      );
      for (let step = 0; step < props.maximumSteps; ++step) {
        const stepId = `${id}-step-${step}`;
        // The index has one slot per input row. It cannot drop an accepted row.
        const indexNodes = new GPUGridIndex({
          id: `${stepId}-grid`,
          positions: gridPositions,
          gridSize: [width, height],
          bounds: [0, 0, width, height],
          cellOffsets: offsets,
          objectIds,
          count: indexCount,
          overflow: indexOverflow
        }).getCommandNodes(graph);
        // The published packed index and scan report the exact workgroup total for each
        // single-dispatch node. These bounded inputs use only the X axis on core WebGPU.
        const indexDispatches = indexNodes.map(node => {
          const workgroups = node.workload?.maximumWorkgroupCount;
          validateRequirement(
            id,
            node.type === 'compute' &&
              node.condition === undefined &&
              node.workload?.commandCount === 1 &&
              workgroups != null &&
              Number.isInteger(workgroups) &&
              workgroups >= 1 &&
              workgroups <= graph.device.limits.maxComputeWorkgroupsPerDimension,
            `grid step requires a one-dimensional dispatch count for ${node.id}`
          );
          // The shared layout helper requires a power-of-two workgroup size of at least two.
          return {node, shape: [workgroups * 2, 2] as const};
        });
        const gate = createWGSLDispatchGate(graph, {
          id: `${stepId}-gate`,
          operation: OPERATION,
          shapes: [[agentCount], ...indexDispatches.map(({shape}) => shape)]
        });
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-gate-update`,
            operation: OPERATION,
            variant: 'step-gate',
            bindings: [{...diagnosticsBinding, access: 'read_write'}, gate.binding],
            invocationCount: 1,
            declarations: CROWD_DIAGNOSTICS_WGSL,
            body: /* wgsl */ `
  let runStep = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u &&
    diagnostics[diagnosticsOffset + LIVE_COUNT] != 0u;
  ${gate.armWGSL}
  if (runStep) {
    diagnostics[diagnosticsOffset + STEP_COUNT] += 1u;
  } else {
    ${gate.disarmWGSL}
  }
  `
          })
        );
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-index-positions`,
            operation: OPERATION,
            variant: 'index-positions',
            bindings: [
              {name: 'agents', view: first, type: 'f32', access: 'read'},
              {name: 'gridPositions', view: gridPositions, type: 'f32', access: 'read_write'},
              {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read_write'},
              controlsBinding
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `${stateWGSL}${CROWD_AFFINE_WGSL}`,
            body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  var position = vec2f(-1.0);
  if (agents[base + 6u] == MOVING_AGENT) {
    // Bin exact raster membership through the cell center, away from grid-index roundoff at edges.
    position = floor(toLattice(vec2f(agents[base], agents[base + 1u]))) + vec2f(0.5);
  }
  gridPositions[gridPositionsOffset + index * 2u] = position.x;
  gridPositions[gridPositionsOffset + index * 2u + 1u] = position.y;
  sortedRows[sortedRowsOffset + index] = 0xffffffffu;
  `
          })
        );
        for (const [nodeIndex, {node}] of indexDispatches.entries()) {
          const indirect = gate.getGate(nodeIndex + 1);
          nodes.push({
            ...node,
            condition: indirect.condition,
            resources: [...(node.resources ?? []), ...indirect.extraResources]
          });
        }
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-order-neighbors`,
            operation: OPERATION,
            variant: 'order-neighbors',
            bindings: [
              {name: 'objectIds', view: objectIds, type: 'u32', access: 'read'},
              {name: 'indexCount', view: indexCount, type: 'u32', access: 'read'},
              {name: 'gridPositions', view: gridPositions, type: 'f32', access: 'read'},
              {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
              {name: 'sortedRows', view: sortedRows, type: 'atomic<u32>', access: 'read_write'}
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `${gridWGSL}
const CAPACITY: u32 = ${GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL}u;`,
            body: /* wgsl */ `
  if (index >= indexCount[indexCountOffset]) {
    return;
  }
  var row = objectIds[objectIdsOffset + index];
  let positionRow = gridPositionsOffset + row * 2u;
  // Indexed positions sit at nonnegative cell centers. Truncation recovers the cell.
  let cellCenter = vec2f(gridPositions[positionRow], gridPositions[positionRow + 1u]);
  let bucket = rasterIndex(vec2i(cellCenter));
  let firstSlot = offsets[offsetsOffset + bucket];
  let available = offsets[offsetsOffset + bucket + 1u] - firstSlot;
  // Each slot retains the minimum row it received. Only the larger row proceeds to the
  // next slot, so the first min(available, CAPACITY) rows are stable under any interleaving.
  for (var slot = 0u; slot < CAPACITY; slot += 1u) {
    if (slot >= available || row == 0xffffffffu) {
      break;
    }
    let previous = atomicMin(&sortedRows[sortedRowsOffset + firstSlot + slot], row);
    row = max(row, previous);
  }
  `
          }),
          createWGSLKernelNode(graph, {
            id: `${stepId}-advance`,
            operation: OPERATION,
            variant: 'advance',
            bindings: [
              {name: 'agentsIn', view: first, type: 'f32', access: 'read'},
              {name: 'agentsOut', view: alternate, type: 'f32', access: 'read_write'},
              {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
              {name: 'sortedRows', view: sortedRows, type: 'u32', access: 'read'},
              fieldBinding,
              controlsBinding,
              atomicDiagnosticsBinding
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: `
${gridWGSL}${stateWGSL}${CROWD_DIAGNOSTICS_WGSL}${fieldWGSL}
${CROWD_CONTROLS_WGSL}${CROWD_VECTOR_WGSL}${CROWD_STEP_WGSL}
`,
            body: /* wgsl */ `
  let row = index * AGENT_STATE_STRIDE;
  ${
    multipleDestinations
      ? `
  // Initialization wrote only valid destination rows (exactly representable in float32).
  let destinationRow = u32(agentsIn[agentsInOffset + row + AGENT_DESTINATION_SLOT]);
  destinationFieldOffset = destinationRow * DESTINATION_FIELD_CELL_COUNT;
  `
      : ''
  }
  advanceAgent(index, agentsInOffset + row, agentsOutOffset + row);
  ${
    multipleDestinations
      ? 'agentsOut[agentsOutOffset + row + AGENT_DESTINATION_SLOT] = f32(destinationRow);'
      : ''
  }
  `
          }),
          createWGSLKernelNode(graph, {
            id: `${stepId}-commit`,
            operation: OPERATION,
            variant: 'commit-agents',
            bindings: [
              {name: 'nextAgents', view: alternate, type: 'f32', access: 'read'},
              {name: 'agents', view: first, type: 'f32', access: 'read_write'}
            ],
            invocationCount: agentCount,
            ...gate.getGate(0),
            declarations: stateWGSL,
            body: /* wgsl */ `
  let row = index * AGENT_STATE_STRIDE;
  for (var component = 0u; component < AGENT_STATE_STRIDE; component += 1u) {
    agents[agentsOffset + row + component] = nextAgents[nextAgentsOffset + row + component];
  }
  `
          })
        );
      }
    }

    const finalAgents: WGSLKernelBinding = {
      name: 'agents',
      view: first,
      type: 'f32',
      access: 'read'
    };
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-count`,
        operation: OPERATION,
        variant: 'count',
        bindings: [
          finalAgents,
          atomicDiagnosticsBinding,
          controlsBinding,
          {name: 'occupancy', view: occupancy, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: agentCount,
        declarations: `${gridWGSL}${stateWGSL}${CROWD_DIAGNOSTICS_WGSL}${CROWD_AFFINE_WGSL}`,
        body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  if (mode == MOVING_AGENT) {
    let cell = vec2i(floor(toLattice(vec2f(agents[base], agents[base + 1u]))));
    atomicAdd(&occupancy[occupancyOffset + rasterIndex(cell)], 1u);
    atomicAdd(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT], 1u);
  } else if (mode == ARRIVED_AGENT) {
    atomicAdd(&diagnostics[diagnosticsOffset + ARRIVAL_COUNT], 1u);
  } else {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  }
  `
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-agents`,
        operation: OPERATION,
        variant: 'publish-agents',
        bindings: [
          finalAgents,
          {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'},
          {name: 'velocities', view: output.velocities, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'arrived', view: output.arrived, type: 'u32', access: 'read_write'}
        ],
        invocationCount: agentCount,
        declarations: `${stateWGSL}${GET_NAN_WGSL}`,
        body: /* wgsl */ `
  let base = agentsOffset + index * AGENT_STATE_STRIDE;
  let mode = agents[base + 6u];
  var position = vec2f(getNaN());
  var velocity = vec2f(getNaN());
  if (mode != INVALID_AGENT) {
    position = vec2f(agents[base], agents[base + 1u]);
    velocity = vec2f(agents[base + 2u], agents[base + 3u]);
  }
  let row = index * 2u;
  positions[positionsOffset + row] = position.x;
  positions[positionsOffset + row + 1u] = position.y;
  velocities[velocitiesOffset + row] = velocity.x;
  velocities[velocitiesOffset + row + 1u] = velocity.y;
  validity[validityOffset + index] = select(0u, 1u, mode != INVALID_AGENT);
  arrived[arrivedOffset + index] = select(0u, 1u, mode == ARRIVED_AGENT);
  `
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-density`,
      operation: OPERATION,
      variant: 'publish-density',
      bindings: [
        controlsBinding,
        fieldBinding,
        diagnosticsBinding,
        {name: 'occupancy', view: occupancy, type: 'u32', access: 'read'},
        {name: 'density', view: output.density.values, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.density.validity, type: 'u32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: `${CROWD_AFFINE_WGSL}${CROWD_DIAGNOSTICS_WGSL}${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  var value = getNaN();
  ${
    multipleDestinations
      ? `
  var openForAnyDestination = false;
  for (var destinationRow = 0u; destinationRow < ${destinationCount}u; destinationRow += 1u) {
    if (field[fieldOffset + destinationRow * ${cellCount}u + index] >= 0.0) {
      openForAnyDestination = true;
      break;
    }
  }
  `
      : ''
  }
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u &&
    ${multipleDestinations ? 'openForAnyDestination' : 'field[fieldOffset + index] >= 0.0'};
  if (valid) {
    let spacing = abs(signedCellSize().x);
    value = f32(occupancy[occupancyOffset + index]) / (spacing * spacing);
  }
  density[densityOffset + index] = value;
  validity[validityOffset + index] = select(0u, 1u, valid);
  `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'publish-status',
      bindings: [
        diagnosticsBinding,
        {name: 'arrivalCount', view: output.arrivalCount, type: 'u32', access: 'read_write'},
        {name: 'stepCount', view: output.status.stepCount, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'},
        {
          name: 'unresolvedCount',
          view: output.status.unresolvedCount,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'candidateOverflow',
          view: output.status.candidateOverflow,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      declarations: CROWD_DIAGNOSTICS_WGSL,
      body: /* wgsl */ `
  let valid = diagnostics[diagnosticsOffset + PARAMETERS_VALID] != 0u;
  let invalid = diagnostics[diagnosticsOffset + INVALID_COUNT];
  let overflow = diagnostics[diagnosticsOffset + CANDIDATE_OVERFLOW];
  arrivalCount[arrivalCountOffset] = diagnostics[diagnosticsOffset + ARRIVAL_COUNT];
  stepCount[stepCountOffset] = diagnostics[diagnosticsOffset + STEP_COUNT];
  invalidCount[invalidCountOffset] = invalid;
  unresolvedCount[unresolvedCountOffset] = diagnostics[diagnosticsOffset + UNRESOLVED_COUNT];
  candidateOverflow[candidateOverflowOffset] = overflow;
  complete[completeOffset] = select(0u, 1u, valid && invalid == 0u && overflow == 0u);
  approximation[approximationOffset] = select(0u, 1u, valid);
  `
    })
  );
  return nodes;
}
