// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUFootprintRegularizationInput,
  GPUFootprintRegularizationOutput
} from './gpu-footprint-regularization';
import {FOOTPRINT_STATUS_FIELDS} from './footprint-regularization-parameters';
import {FOOTPRINT_REGULARIZATION_WGSL} from './footprint-regularization-kernels';

const OPERATION = 'GPUFootprintRegularization';
export const FOOTPRINT_STATE_LENGTH = 6;
const STATE_LAYOUT = /* wgsl */ `
const POLYGON_COUNT: u32 = 0u;
const RING_COUNT: u32 = 1u;
const VERTEX_COUNT: u32 = 2u;
const BAD_LAYOUT: u32 = 3u;
const INPUT_LOSS: u32 = 4u;
const CHANGED: u32 = 5u;
`;

const read = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'u32') =>
  ({name, view, type, access: 'read'}) as const;
const write = (name: string, view: GraphDataView, type: WGSLKernelBinding['type'] = 'u32') =>
  ({name, view, type, access: 'read_write'}) as const;

type NodeProps = {
  id: string;
  input: GPUFootprintRegularizationInput;
  parameters: GraphDataView<'float32'>;
  output: GPUFootprintRegularizationOutput;
};

export function createFootprintRegularizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, input, parameters, output}: NodeProps
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const state = createTransientView(
    graph,
    `${id}-internal-live-state`,
    'uint32',
    FOOTPRINT_STATE_LENGTH
  );
  const polygonCapacity = input.polygonOffsets.length - 1;
  const ringCapacity = input.ringOffsets.length - 1;
  const vertexCapacity = input.positions.length;

  function kernel(
    variant: string,
    descriptor: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: OPERATION,
        variant,
        ...descriptor
      })
    );
  }

  const {count, ringCount, vertexCount, complete, overflow, inputIncomplete} = input.status;
  const upstreamInputLoss = inputIncomplete
    ? ' || sourceIncomplete[sourceIncompleteOffset] != 0u'
    : '';
  // The simplifier may certify a complete fallback after its candidate search or solver fails.
  kernel('read-live-counts', {
    bindings: [
      read('sourceCount', count),
      read('sourceRingCount', ringCount),
      read('sourceVertexCount', vertexCount),
      read('sourceComplete', complete),
      read('sourceOverflow', overflow),
      ...(inputIncomplete ? [read('sourceIncomplete', inputIncomplete)] : []),
      write('state', state)
    ],
    invocationCount: 1,
    declarations: STATE_LAYOUT,
    body: `
  let polygons = sourceCount[sourceCountOffset];
  let rings = sourceRingCount[sourceRingCountOffset];
  let vertices = sourceVertexCount[sourceVertexCountOffset];
  state[stateOffset + POLYGON_COUNT] = polygons;
  state[stateOffset + RING_COUNT] = rings;
  state[stateOffset + VERTEX_COUNT] = vertices;
  state[stateOffset + BAD_LAYOUT] = u32(polygons > ${polygonCapacity}u ||
    rings > ${ringCapacity}u || vertices > ${vertexCapacity}u);
  state[stateOffset + INPUT_LOSS] = u32(sourceComplete[sourceCompleteOffset] != 1u ||
    sourceOverflow[sourceOverflowOffset] != 0u${upstreamInputLoss});
  state[stateOffset + CHANGED] = 0u;`
  });

  for (const [name, offsets, countWord, terminalWord] of [
    ['polygon', input.polygonOffsets, 'POLYGON_COUNT', 'RING_COUNT'],
    ['ring', input.ringOffsets, 'RING_COUNT', 'VERTEX_COUNT']
  ] as const) {
    // Adjacent ranges must be disjoint before any invocation can overwrite copied positions.
    kernel(`check-${name}-offsets`, {
      bindings: [read('offsets', offsets), write('state', state, 'atomic<u32>')],
      invocationCount: offsets.length,
      declarations: STATE_LAYOUT,
      body: `
  if (atomicLoad(&state[stateOffset + BAD_LAYOUT]) != 0u) { return; }
  let count = atomicLoad(&state[stateOffset + ${countWord}]);
  if (index > count) { return; }
  let terminal = atomicLoad(&state[stateOffset + ${terminalWord}]);
  let current = offsets[offsetsOffset + index];
  var bad = (index == 0u && current != 0u) || (index == count && current != terminal);
  if (index < count) {
    let following = offsets[offsetsOffset + index + 1u];
    bad = bad || following <= current || following > terminal;
  }
  if (bad) { atomicOr(&state[stateOffset + BAD_LAYOUT], 1u); }`
    });
  }

  if (vertexCapacity > 0) {
    kernel('copy-live-position-words', {
      bindings: [
        read('sourcePositions', input.positions),
        read('state', state),
        write('result', output.positions)
      ],
      invocationCount: vertexCapacity,
      declarations: STATE_LAYOUT,
      body: `
  if (state[stateOffset + BAD_LAYOUT] != 0u || index >= state[stateOffset + VERTEX_COUNT]) { return; }
  result[resultOffset + 2u * index] = sourcePositions[sourcePositionsOffset + 2u * index];
  result[resultOffset + 2u * index + 1u] = sourcePositions[sourcePositionsOffset + 2u * index + 1u];`
    });
  }

  if (polygonCapacity > 0 && vertexCapacity > 0) {
    kernel('square-live-footprints', {
      bindings: [
        read('sourcePositions', input.positions),
        read('ringOffsets', input.ringOffsets),
        read('polygonOffsets', input.polygonOffsets),
        read('settingsWords', parameters, 'f32'),
        write('state', state, 'atomic<u32>'),
        write('result', output.positions),
        write('regularized', output.regularized)
      ],
      invocationCount: polygonCapacity,
      declarations: STATE_LAYOUT + FOOTPRINT_REGULARIZATION_WGSL,
      body: `
  if (atomicLoad(&state[stateOffset + BAD_LAYOUT]) != 0u ||
      index >= atomicLoad(&state[stateOffset + POLYGON_COUNT])) { return; }
  regularized[regularizedOffset + index] = 0u;
  if (atomicLoad(&state[stateOffset + INPUT_LOSS]) != 0u) { return; }
  let settings = vec3f(settingsWords[settingsWordsOffset], settingsWords[settingsWordsOffset + 1u],
    settingsWords[settingsWordsOffset + 2u]);
  if (!usableSettings(settings)) { return; }
  let firstRing = polygonOffsets[polygonOffsetsOffset + index];
  let endRing = polygonOffsets[polygonOffsetsOffset + index + 1u];
  if (squareFootprint(firstRing, endRing, settings)) {
    regularized[regularizedOffset + index] = 1u;
    atomicOr(&state[stateOffset + CHANGED], 1u);
  }`
    });
  }

  const statusExpressions = {
    count: 'select(state[stateOffset + POLYGON_COUNT], 0u, bad)',
    ringCount: 'select(state[stateOffset + RING_COUNT], 0u, bad)',
    vertexCount: 'select(state[stateOffset + VERTEX_COUNT], 0u, bad)',
    complete: 'u32(!bad && state[stateOffset + INPUT_LOSS] == 0u)',
    overflow: '0u',
    inputIncomplete: 'u32(bad || state[stateOffset + INPUT_LOSS] != 0u)',
    approximation: 'state[stateOffset + CHANGED]'
  };
  // Publish one scalar per node so disjoint subviews of a shared caller status buffer work.
  for (const name of FOOTPRINT_STATUS_FIELDS) {
    kernel(`publish-${name}`, {
      bindings: [read('state', state), write('destination', output.status[name])],
      invocationCount: 1,
      declarations: STATE_LAYOUT,
      body: `let bad = state[stateOffset + BAD_LAYOUT] != 0u;
  destination[destinationOffset] = ${statusExpressions[name]};`
    });
  }
  return nodes;
}
