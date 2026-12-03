// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUCapacitatedPMedian,
  type GPUCapacitatedPMedianProps
} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {
  CAPACITY_BOUND_PROBLEM,
  enumerateTinyPMedian,
  enumerateTinyPMedianDual,
  JOINT_PROBLEM,
  REROUTE_PROBLEM,
  SPLIT_PROBLEM
} from './capacitated-p-median-oracle';
import {createPMedianOutput} from './capacitated-p-median.test-utils';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `p-median-fixture-${sequence++}`, format, length);
  const props: GPUCapacitatedPMedianProps = {
    id: 'p-median-validation',
    costs: view('uint32', 6),
    demand: view('uint32', 2),
    capacities: view('uint32', 3),
    selectCount: 2,
    output: createPMedianOutput(view, 2, 3)
  };
  return {device, graph, props, view};
}

it('enumerates a split-only optimum, a joint optimum and a residual reroute independently', () => {
  expect(enumerateTinyPMedian(SPLIT_PROBLEM)).toBe(6);
  expect(enumerateTinyPMedian(SPLIT_PROBLEM, 'unsplit')).toBe(Infinity);
  expect(enumerateTinyPMedian(JOINT_PROBLEM)).toBe(7);
  expect(enumerateTinyPMedian(JOINT_PROBLEM, 'unsplit')).toBe(7);
  expect(enumerateTinyPMedian(REROUTE_PROBLEM)).toBe(4);
  expect(enumerateTinyPMedian({...REROUTE_PROBLEM, capacities: [1, 2]})).toBe(Infinity);
  expect(enumerateTinyPMedianDual({...REROUTE_PROBLEM, costs: [0, 2, 0, 2]}, [5, 5])).toBe(4);
});

it('computes independent dual values and retains both capacity and facility cardinality', () => {
  expect(enumerateTinyPMedianDual(JOINT_PROBLEM, [0, 0])).toBe(0);
  expect(enumerateTinyPMedianDual(JOINT_PROBLEM, [10, 10])).toBe(7);
  expect(enumerateTinyPMedian(CAPACITY_BOUND_PROBLEM)).toBe(4);
  expect(enumerateTinyPMedianDual(CAPACITY_BOUND_PROBLEM, [6, 6])).toBe(4);
  expect(enumerateTinyPMedianDual({...CAPACITY_BOUND_PROBLEM, capacities: [4, 4, 4]}, [6, 6])).toBe(
    0
  );
  expect(enumerateTinyPMedianDual({...CAPACITY_BOUND_PROBLEM, selectCount: 3}, [6, 6])).toBe(0);
});

type RefusalCase = [
  name: string,
  changes: (fixture: ReturnType<typeof createFixture>) => Partial<GPUCapacitatedPMedianProps>,
  diagnostic: RegExp
];

it.each<RefusalCase>([
  ['select count', () => ({selectCount: 4}), /selectCount must be an integer in \[1, 3\]/],
  ['empty demand', ({view}) => ({demand: view('uint32', 0)}), /demand rows .*\[1, 64\]/],
  ['demand cap', ({view}) => ({demand: view('uint32', 65)}), /demand rows .*\[1, 64\]/],
  ['facility cap', ({view}) => ({capacities: view('uint32', 17)}), /capacities rows .*\[1, 16\]/],
  [
    'transport arc cap',
    ({view}) => ({demand: view('uint32', 64), capacities: view('uint32', 16)}),
    /.*transport edges.*at most 1024/
  ],
  ['empty outer budget', () => ({maximumIterations: 0}), /maximumIterations .*\[1, 32\]/],
  ['outer budget cap', () => ({maximumIterations: 33}), /maximumIterations .*\[1, 32\]/],
  [
    'inner budget cap',
    () => ({transport: {maximumIterations: 257}}),
    /transport\.maximumIterations .*\[0, 256\]/
  ],
  ['cost length', ({view}) => ({costs: view('uint32', 5)}), /costs must have 6 rows/],
  [
    'cost format',
    ({view}) => ({costs: view('float32', 6) as never}),
    /costs must be packed, uint32-aligned uint32 GPU data/
  ],
  [
    'cost limit format',
    ({view}) => ({costLimit: view('uint32', 1) as never}),
    /.*packed, uint32-aligned float32 GPU data/
  ],
  [
    'cost limit length',
    ({view}) => ({costLimit: view('float32', 2)}),
    /costLimit must contain one row/
  ],
  [
    'cost witness length',
    ({view}) => ({costsComplete: view('uint32', 2)}),
    /costsComplete must contain one row/
  ],
  [
    'fixed mask length',
    ({view}) => ({fixedFacilities: view('uint32', 2)}),
    /fixedFacilities must have 3 rows/
  ],
  [
    'unsplit pairing',
    ({view}) => ({unsplitAssignments: view('uint32', 2)}),
    /unsplitAssignments and output\.unsplit must be supplied together/
  ],
  [
    'unsplit assignment length',
    ({view}) => ({
      output: createPMedianOutput(view, 2, 3, true),
      unsplitAssignments: view('uint32', 3)
    }),
    /unsplitAssignments must have 2 rows/
  ],
  [
    'allocation length',
    ({props, view}) => ({output: {...props.output, allocation: view('uint32', 5)}}),
    /output\.allocation must have 6 rows/
  ],
  [
    'facility flag length',
    ({props, view}) => ({output: {...props.output, selectedFacilities: view('uint32', 2)}}),
    /output\.selectedFacilities must have 3 rows/
  ],
  [
    'objective length',
    ({props, view}) => ({output: {...props.output, objective: view('uint32', 2)}}),
    /output\.objective must have 1 rows/
  ],
  [
    'missing status',
    ({props}) => ({output: {...props.output, status: undefined as never}}),
    /output\.status must supply all seven/
  ],
  [
    'missing complete destination',
    ({props}) => ({
      output: {...props.output, status: {...props.output.status, complete: undefined as never}}
    }),
    /output\.status\.complete must be one packed view/
  ],
  [
    'complete length',
    ({props, view}) => ({
      output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}
    }),
    /output\.status\.complete must contain one row, received 2/
  ],
  [
    'unsupported own status destination',
    ({props, view}) => {
      const status = {...props.output.status, overflow: view('uint32', 1)};
      return {output: {...props.output, status}};
    },
    /output\.status\.overflow has no writer/
  ],
  [
    'unsupported inherited status destination',
    ({props, view}) => {
      const status = {...props.output.status};
      Object.setPrototypeOf(status, {overflow: view('uint32', 1)});
      return {output: {...props.output, status}};
    },
    /output\.status\.overflow has no writer/
  ],
  [
    'a getter adding a status destination',
    ({props, view}) => {
      const status = {...props.output.status};
      const overflow = view('uint32', 1);
      Object.defineProperty(status, 'complete', {
        get() {
          Object.defineProperty(status, 'overflow', {value: overflow});
          return props.output.status.complete;
        }
      });
      return {output: {...props.output, status}};
    },
    /output\.status\.overflow was added or removed while output\.status was being read/
  ],
  [
    'output alias',
    ({props}) => ({output: {...props.output, lowerBound: props.output.objective}}),
    /output views must use distinct buffers/
  ],
  [
    'input/output alias',
    ({props}) => ({output: {...props.output, allocation: props.costs}}),
    /outputs must not share buffers with inputs/
  ]
])('rejects %s by name', (_name, changes, diagnostic) => {
  const fixture = createFixture();
  try {
    expect(() => new GPUCapacitatedPMedian({...fixture.props, ...changes(fixture)})).toThrow(
      new RegExp(`^p-median-validation ${diagnostic.source}`)
    );
  } finally {
    fixture.device.destroy();
  }
});

it('accepts non-view metadata on the status object', () => {
  const {device, props} = createFixture();
  try {
    const status = {...props.output.status, label: 'solve status', overflow: 0};
    expect(
      () => new GPUCapacitatedPMedian({...props, output: {...props.output, status}})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('snapshots options and encodes the counted GPU-gated schedule within eight bindings', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const transport = {maximumIterations: 5};
    const output = createPMedianOutput(view, 2, 3, true);
    const complete = output.status.complete;
    const contributor = new GPUCapacitatedPMedian({
      ...props,
      maximumIterations: 3,
      costsComplete: view('uint32', 1),
      costLimit: view('float32', 1),
      unsplitAssignments: view('uint32', 2),
      transport,
      output
    });
    transport.maximumIterations = -1;
    output.status.complete = view('uint32', 99);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(21);
    expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(15);
    const status = nodes.find(node => node.id.endsWith('-status'));
    expect(
      status?.resources?.some(resource => 'buffer' in resource && resource.buffer === complete)
    ).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels).toHaveLength(nodes.length);
    for (const kernel of kernels) {
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
      expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
    }
    expect(kernels.find(kernel => kernel.operation === 'GPUNetworkFlow')?.source).toContain(
      'const MAXIMUM_AUGMENTATIONS: u32 = 5u'
    );
  } finally {
    device.destroy();
  }
});

it('gates acceptance independently from its writes and uses a fresh slot per round', () => {
  const {device, graph, props} = createFixture();
  try {
    recordWGSLKernelNodes(graph);
    const nodes = new GPUCapacitatedPMedian({...props, maximumIterations: 3}).getCommandNodes(
      graph
    );
    const initialization = getWGSLKernelNodeRecord(
      graph,
      'p-median-validation-initialize-transport-dispatch'
    );
    const acceptances = nodes.filter(node => node.id.includes('-accept-transport-'));
    const dualRounds = nodes.filter(node => node.id.includes('-dual-round-'));
    expect(acceptances).toHaveLength(3);
    expect(dualRounds).toHaveLength(3);
    const offsets = acceptances.map((node, iteration) => {
      const condition = node.condition;
      const dualCondition = dualRounds[iteration].condition;
      if (condition?.source !== 'gpu' || dualCondition?.source !== 'gpu') {
        throw new Error('acceptance and dual rounds must both use indirect dispatch');
      }
      expect(condition.buffer).not.toBe(dualCondition.buffer);
      expect(
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.usage === 'indirect' &&
            'buffer' in resource.buffer &&
            resource.buffer.buffer === condition.buffer
        )
      ).toBe(true);
      expect(
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.usage === 'storage-read-write' &&
            'buffer' in resource.buffer &&
            resource.buffer.buffer === dualCondition.buffer
        )
      ).toBe(true);
      const byteOffset = condition.byteOffset ?? 0;
      const word = byteOffset / Uint32Array.BYTES_PER_ELEMENT;
      expect(initialization?.body).toContain(`dispatch[dispatchOffset + ${word}u] = 0u;`);
      return byteOffset;
    });
    expect(offsets).toEqual([24, 60, 96]);
  } finally {
    device.destroy();
  }
});

it('records each selected transportation kernel by its scheduled ID and indirect dispatch', () => {
  const {device, graph, props} = createFixture();
  try {
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(device, 'createComputePipeline', {
      value: (pipeline: {id?: string}) => ({id: pipeline.id ?? '', hash: '', destroy: () => {}})
    });
    recordWGSLKernelNodes(graph);
    graph.add(new GPUCapacitatedPMedian({...props, maximumIterations: 2}));
    const compiled = graph.compile();
    try {
      for (const iteration of [0, 1]) {
        const id = `p-median-validation-transportation-${iteration}`;
        expect(getCompiledWGSLKernelNodeRecord(graph, id)).toMatchObject({
          id,
          operation: 'GPUNetworkFlow',
          variant: 'minimum-cost',
          workgroups: [1, 1, 1],
          indirect: true
        });
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('rejects foreign graph views and storage-limited transport scratch before emission', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const foreign = new GPUCommandGraph(device);
    const costs = createTransientView(foreign, 'foreign-costs', 'uint32', 6);
    expect(() => new GPUCapacitatedPMedian({...props, costs}).getCommandNodes(graph)).toThrow(
      /p-median-validation.*graph/
    );
    const large = new GPUCapacitatedPMedian({
      ...props,
      demand: view('uint32', 64),
      capacities: view('uint32', 14),
      costs: view('uint32', 896),
      output: createPMedianOutput(view, 64, 14)
    });
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 4000});
    expect(() => large.getCommandNodes(graph)).toThrow(
      /p-median-validation edgePairs needs 7792 bytes.*limit.*4000/
    );
  } finally {
    device.destroy();
  }
});
