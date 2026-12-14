// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUActiveSetIterationOutput,
  GPUActiveSetIterationStatus
} from '../../../src/analysis-core/active-set/active-set-iterations';
import {
  GPUActiveSetPropagation,
  type GPUActiveSetPropagationDispatchMode
} from '../../../src/analysis-core/active-set/gpu-active-set-propagation';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

type TestDestination = {buffer: Buffer; view: GraphDataView<'uint32'>};

export function createIterationDestinations(
  makeOutput: (name: string, length: number) => TestDestination,
  maximumIterations: number
) {
  const counts = maximumIterations > 0 ? makeOutput('active-counts', maximumIterations) : undefined;
  const words = {
    iterationCount: makeOutput('iteration-count', 1),
    converged: makeOutput('converged', 1),
    iterationLimitReached: makeOutput('iteration-limit-reached', 1),
    activeCellCount: makeOutput('active-cell-count', 1),
    processedCellCount: makeOutput('processed-cell-count', 1),
    wholeGridIterationCount: makeOutput('whole-grid-iteration-count', 1)
  };
  const output: GPUActiveSetIterationOutput = {
    activeCounts: counts?.view,
    status: {
      iterationCount: words.iterationCount.view,
      converged: words.converged.view,
      iterationLimitReached: words.iterationLimitReached.view,
      activeCellCount: words.activeCellCount.view,
      processedCellCount: words.processedCellCount.view,
      wholeGridIterationCount: words.wholeGridIterationCount.view
    }
  };
  return {
    output,
    async read() {
      const [activeCounts, statusEntries] = await Promise.all([
        counts ? readUint32(counts.buffer) : Promise.resolve([]),
        Promise.all(
          Object.entries(words).map(async ([name, destination]) => {
            const [value] = await readUint32(destination.buffer, 1);
            return [name, value] as const;
          })
        )
      ]);
      return {
        activeCounts,
        status: Object.fromEntries(statusEntries) as Record<
          keyof GPUActiveSetIterationStatus,
          number
        >
      };
    }
  };
}

export function createPropagationRun(
  device: Device,
  onTestFinished: (cleanup: () => void) => void,
  grid: {width: number; height: number},
  mask: Uint32Array,
  seeds: Uint32Array,
  maximumIterations: number,
  dispatchMode: GPUActiveSetPropagationDispatchMode,
  captureDispatch = false
) {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  function track<Resource extends {destroy(): void}>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  const graph = new GPUCommandGraph(device);
  const maskBuffer = track(createInputBuffer(device, mask));
  const seedBuffer = track(createInputBuffer(device, seeds));
  function makeOutput(name: string, length: number) {
    const buffer = track(createOutputBuffer(device, length));
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32')};
  }
  const arrivals = makeOutput('arrivals', mask.length);
  const iteration = createIterationDestinations(makeOutput, maximumIterations);
  const contributor = new GPUActiveSetPropagation({
    grid,
    mask: importGraphBuffer(graph, 'mask', maskBuffer, 'uint32'),
    seedMask: importGraphBuffer(graph, 'seeds', seedBuffer, 'uint32'),
    maximumIterations,
    dispatchMode,
    output: {arrivalIterations: arrivals.view, ...iteration.output}
  });
  const nodes = contributor.getCommandNodes(graph);
  graph.add(nodes);
  const recordedDispatches: Buffer[] = [];
  if (captureDispatch) {
    for (const node of nodes) {
      if (node.type !== 'compute' || !node.id.endsWith('-expand')) continue;
      const {condition} = node;
      if (condition?.source !== 'gpu' || condition.mode !== 'indirect') {
        throw new Error(`${node.id} must consume an indirect dispatch record`);
      }
      // Read the exact GPU record attached to this expansion's condition. The capture's resource
      // use keeps the record live through measurement, including entries that launch no work.
      const record = graph.createDataView(condition.buffer, {
        format: 'uint32',
        byteOffset: condition.byteOffset ?? 0,
        length: 3
      });
      const captured = makeOutput(`${node.id}-record`, 3);
      recordedDispatches.push(captured.buffer);
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${node.id}-capture-indirect`,
          operation: 'active-set-test',
          invocationCount: 3,
          bindings: [
            getWGSLKernelBinding('recordWords', record),
            getWGSLKernelBinding('capturedWords', captured.view, 'read_write')
          ],
          body: 'capturedWords[capturedWordsOffset + index] = recordWords[recordWordsOffset + index];'
        })
      );
    }
  }
  const compiled = track(graph.compile());
  return {
    update(nextMask: Uint32Array, nextSeeds: Uint32Array) {
      maskBuffer.write(nextMask);
      seedBuffer.write(nextSeeds);
    },
    submit: () => submitGraph(device, compiled),
    readDispatchRecords: () => Promise.all(recordedDispatches.map(buffer => readUint32(buffer))),
    async read() {
      const [arrivalIterations, rounds] = await Promise.all([
        readUint32(arrivals.buffer),
        iteration.read()
      ]);
      return {arrivals: arrivalIterations, ...rounds};
    }
  };
}
