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
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPURasterCellularAutomatonBoundary,
  GPURasterCellularAutomatonNeighborAggregation,
  GPURasterCellularAutomatonNeighborhood
} from './cellular-automaton-parameters';
import {
  getCellularAutomatonInitBody,
  getCellularAutomatonStateDeclarations,
  getCellularAutomatonStepBody,
  getCellularAutomatonStepDeclarations
} from './cellular-automaton-kernels';
import type {GPURasterCellularAutomatonOutput} from './gpu-raster-cellular-automaton';

export type CellularAutomatonNodeProps = {
  id: string;
  width: number;
  height: number;
  stateCount: number;
  transitionColumns: number;
  neighborhood: GPURasterCellularAutomatonNeighborhood;
  neighborAggregation: GPURasterCellularAutomatonNeighborAggregation;
  boundaryMode: GPURasterCellularAutomatonBoundary;
  maximumSteps: number;
  state: GraphDataView<'uint32'>;
  validity?: GraphDataView<'uint32'>;
  scratch: GraphDataView<'uint32'>;
  generation: GraphDataView<'uint32'>;
  parameters: GraphDataView<'uint32'>;
  output: GPURasterCellularAutomatonOutput;
};

export function getCellularAutomatonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: CellularAutomatonNodeProps
): GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    stateCount,
    transitionColumns,
    neighborhood,
    neighborAggregation,
    boundaryMode,
    maximumSteps,
    state,
    validity,
    scratch,
    generation,
    parameters,
    output
  } = props;
  const operation = 'GPURasterCellularAutomaton';
  const cellCount = width * height;
  const changes = createTransientView(graph, `${id}-cell-changes`, 'uint32', cellCount);
  const invalid = createTransientView(graph, `${id}-cell-invalid`, 'uint32', cellCount);
  const runInfo = createTransientView(graph, `${id}-run-info`, 'uint32', 2);
  // One indirect record per step, followed by the record for the odd-result copy.
  const dispatchShape = [cellCount] as const;
  const gate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: Array.from({length: maximumSteps + 1}, () => dispatchShape)
  });
  const validityBindings: WGSLKernelBinding[] = validity
    ? [{name: 'cellValidity', view: validity, type: 'u32', access: 'read'}]
    : [];
  const runInfoRead = {name: 'runInfo', view: runInfo, type: 'u32', access: 'read'} as const;
  const parametersRead = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  } as const;
  const changesWrite = {name: 'changes', view: changes, type: 'u32', access: 'read_write'} as const;
  const generationRead = {
    name: 'generation',
    view: generation,
    type: 'u32',
    access: 'read'
  } as const;
  const nodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-init-run`,
      operation,
      // contract-allow: single-invocation checks up to 1936 table entries and disables up to 128 unused step records.
      invocationCount: 1,
      bindings: [parametersRead, {...runInfoRead, access: 'read_write'}, gate.binding],
      body: getCellularAutomatonInitBody(stateCount, transitionColumns, maximumSteps, gate.armWGSL)
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-init-cells`,
      operation,
      invocationCount: cellCount,
      bindings: [
        {name: 'source', view: state, type: 'u32', access: 'read'},
        ...validityBindings,
        changesWrite,
        {name: 'invalid', view: invalid, type: 'u32', access: 'read_write'}
      ],
      declarations: getCellularAutomatonStateDeclarations(stateCount, Boolean(validity)),
      body: /* wgsl */ `
changes[changesOffset + index] = 0u;
invalid[invalidOffset + index] =
  u32(isCellEnabled(index) && source[sourceOffset + index] >= STATE_COUNT);
`
    })
  ];
  const stepDeclarations = getCellularAutomatonStepDeclarations(
    width,
    height,
    stateCount,
    Boolean(validity),
    boundaryMode,
    neighborAggregation
  );
  const stepBody = getCellularAutomatonStepBody(transitionColumns, neighborhood);
  for (let stepIndex = 0; stepIndex < maximumSteps; stepIndex++) {
    const [source, destination] = stepIndex % 2 === 0 ? [state, scratch] : [scratch, state];
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-step-${stepIndex}`,
        operation,
        invocationCount: cellCount,
        ...gate.getGate(stepIndex),
        bindings: [
          {name: 'source', view: source, type: 'u32', access: 'read'},
          {name: 'destination', view: destination, type: 'u32', access: 'read_write'},
          ...validityBindings,
          parametersRead,
          generationRead,
          changesWrite
        ],
        declarations: stepDeclarations,
        constants: {STEP_INDEX: stepIndex},
        body: stepBody
      })
    );
  }
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-copy-odd-result`,
      operation,
      invocationCount: cellCount,
      ...gate.getGate(maximumSteps),
      bindings: [
        {name: 'source', view: scratch, type: 'u32', access: 'read'},
        {name: 'destination', view: state, type: 'u32', access: 'read_write'}
      ],
      body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
    })
  );
  for (const [name, input, destination] of [
    ['changes', changes, output.changeCount],
    ['invalid', invalid, output.status.invalidCount]
  ] as const) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-sum-${name}`,
        input,
        output: destination,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish`,
      operation,
      invocationCount: 1,
      bindings: [
        runInfoRead,
        {...generationRead, access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read'},
        {
          name: 'iterationCount',
          view: output.status.iterationCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let steps = runInfo[runInfoOffset];
generation[generationOffset] += steps;
iterationCount[iterationCountOffset] = steps;
complete[completeOffset] = u32(runInfo[runInfoOffset + 1u] != 0u && invalidCount[invalidCountOffset] == 0u);
`
    })
  );
  return nodes;
}
