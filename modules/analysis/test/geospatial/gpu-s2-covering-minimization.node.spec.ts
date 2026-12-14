// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {computeS2CoveringMinimizationOnCPU} from '../../src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation';
import {GPUS2CoveringMinimizationOperation} from '../../src/geospatial-analysis/s2-adaptive/gpu-s2-covering-minimization-operation';
import {
  GPUS2CoveringMinimization,
  type GPUS2CoveringMinimizationProps
} from '../../src/geospatial-analysis/s2-adaptive/gpu-s2-covering-minimization';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';
import {
  S2_MINIMIZATION_FIXTURES,
  enumerateCoveringMinimizationLeaves,
  getCoveringMinimizationFixtureInput,
  getCoveringMinimizationOutputNames,
  getExpectedCoveringMinimization,
  unpackCoveringMinimizationKeys
} from './gpu-s2-covering-minimization-reference';

const ID = 's2-covering-minimization';

function makeProps<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputCapacity = 4,
  maximumCellCount = 2
): GPUS2CoveringMinimizationProps {
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    inputCapacity,
    maximumCellCount,
    mode: 'exterior',
    input: {
      cells: createTransientView(graph, 'input-cells', 'uint32x2', inputCapacity),
      counts: createTransientView(graph, 'input-counts', 'uint32x2', 1),
      status: scalar('input-status')
    },
    output: {
      cells: createTransientView(graph, 'output-cells', 'uint32x2', maximumCellCount),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        complete: scalar('complete'),
        approximation: scalar('approximation'),
        inputIncomplete: scalar('input-incomplete'),
        invalidCount: scalar('invalid-count')
      }
    }
  };
}

for (const fixture of S2_MINIMIZATION_FIXTURES) {
  it(`checks the CPU minimizer against enumerated S2 cells: ${fixture.name}`, () => {
    const {data, ...options} = getCoveringMinimizationFixtureInput(fixture);
    const actual = computeS2CoveringMinimizationOnCPU(data, options);
    expect(actual).toEqual(getExpectedCoveringMinimization(fixture));
    if (fixture.coverageLevel !== undefined) {
      const input = enumerateCoveringMinimizationLeaves(fixture.inputKeys, fixture.coverageLevel);
      const output = enumerateCoveringMinimizationLeaves(
        unpackCoveringMinimizationKeys(actual.cells, actual.status.count),
        fixture.coverageLevel
      );
      const addedLeaves = output.filter(leaf => !input.includes(leaf));
      if (options.mode === 'interior') {
        expect(addedLeaves).toEqual([]);
      } else {
        expect(addedLeaves).toHaveLength(fixture.addedLeafCount ?? 0);
      }
      expect(input.filter(leaf => !output.includes(leaf))).toHaveLength(
        fixture.omittedLeafCount ?? 0
      );
    }
  });
}

it('refuses invalid options, layouts, aliases and unsupported status views at construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  try {
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32x2', 4);
    const wrongCells = wrongFormat as unknown as GraphDataView<'uint32x2'>;
    const wrongStatus = props.input.counts as unknown as GraphDataView<'uint32'>;
    const shortCells = createTransientView(graph, 'short-cells', 'uint32x2', 1);
    const longCells = createTransientView(graph, 'long-cells', 'uint32x2', 3);
    const longStatus = createTransientView(graph, 'long-status', 'uint32', 2);
    const aliasedCells = graph.createDataView(props.input.cells.buffer, {
      format: 'uint32x2',
      length: 2
    });
    const {input, output} = props;
    const refusals: [Partial<GPUS2CoveringMinimizationProps>, string][] = [
      [{inputCapacity: 0}, 'inputCapacity must be an integer in [1, 4096]'],
      [{inputCapacity: 4097}, 'inputCapacity must be an integer in [1, 4096]'],
      [{maximumCellCount: -1}, 'maximumCellCount must be an integer in [0, 65536]'],
      [{maximumCellCount: 65537}, 'maximumCellCount must be an integer in [0, 65536]'],
      [{minimumLevel: 31}, 'minimumLevel must be an integer in [0, 30]'],
      [{mode: 'unknown' as 'exterior'}, "mode must be 'interior' or 'exterior'"],
      [{input: undefined}, 'input must contain cells, counts and status'],
      [{output: undefined}, 'output must contain cells and status'],
      [{output: {...output, status: undefined!}}, 'output.status must contain seven scalar views'],
      [
        {input: {...input, cells: wrongCells}},
        'input.cells must be packed, uint32-aligned uint32x2'
      ],
      [{input: {...input, cells: shortCells}}, 'input.cells must have 4 rows'],
      [{input: {...input, counts: longCells}}, 'input.counts must have 1 rows'],
      [{input: {...input, status: longStatus}}, 'input.status must have 1 rows'],
      [{output: {...output, cells: longCells}}, 'output.cells must have 2 rows'],
      [
        {output: {...output, status: {...output.status, count: wrongStatus}}},
        'output.status.count must be packed, uint32-aligned uint32'
      ],
      [
        {output: {...output, status: {...output.status, count: longStatus}}},
        'output.status.count must have 1 rows'
      ],
      [
        {output: {...output, cells: aliasedCells}},
        'outputs must not share buffers with inputs: output.cells conflicts with input.cells'
      ],
      [
        {output: {...output, status: {...output.status, overflow: output.status.count}}},
        'output.status.count chunk 0 and output.status.overflow chunk 0 aligned binding byte ranges must not overlap'
      ]
    ];
    for (const [change, message] of refusals) {
      expect(() => new GPUS2CoveringMinimization({...props, ...change})).toThrow(
        `${ID} ${message}`
      );
    }
    for (const field of Object.keys(output.status) as (keyof typeof output.status)[]) {
      expect(
        () =>
          new GPUS2CoveringMinimization({
            ...props,
            output: {...output, status: {...output.status, [field]: undefined}}
          })
      ).toThrow(`${ID} output.status.${field} must be one packed view`);
    }
    const unexpectedStatus = {...output.status, iterationCount: longStatus};
    expect(
      () => new GPUS2CoveringMinimization({...props, output: {...output, status: unexpectedStatus}})
    ).toThrow(`${ID} output.status.iterationCount has no writer`);
  } finally {
    device.destroy();
  }
});

it('accepts adjacent cell and count views while enforcing separation within each dispatch', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = makeProps(graph, 4, 1);
    const backing = createTransientView(graph, 'shared-output', 'uint32', 4).buffer;
    const cells = graph.createDataView(backing, {format: 'uint32x2', length: 1});
    const count = graph.createDataView(backing, {format: 'uint32', length: 1, byteOffset: 8});
    const status = {...props.output.status, count};
    const contributor = new GPUS2CoveringMinimization({...props, output: {cells, status}});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toContain(`${ID}-publish-cells`);
    expect(nodes.map(node => node.id)).toContain(`${ID}-publish-status`);

    const overlappingCount = graph.createDataView(backing, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUS2CoveringMinimization({
          ...props,
          output: {cells, status: {...status, count: overlappingCount}}
        })
    ).toThrow(
      `${ID} output.cells chunk 0 and output.status.count chunk 0 logical byte ranges must not overlap`
    );

    const adjacentOverflow = graph.createDataView(backing, {
      format: 'uint32',
      length: 1,
      byteOffset: 12
    });
    expect(
      () =>
        new GPUS2CoveringMinimization({
          ...props,
          output: {cells, status: {...status, overflow: adjacentOverflow}}
        })
    ).toThrow(
      `${ID} output.status.count chunk 0 and output.status.overflow chunk 0 aligned binding byte ranges must not overlap`
    );
  } finally {
    device.destroy();
  }
});

it('preflights scratch storage and leaves the zero-capacity destination unbound', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = makeProps(graph, 1, 0);
    const contributor = new GPUS2CoveringMinimization(props);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 12});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${ID} minimization scratch needs 16 bytes in one binding (limit 12)`
    );
    Object.assign(device.limits, {maxStorageBufferBindingSize: 16});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).not.toContain(`${ID}-publish-cells`);
  } finally {
    device.destroy();
  }
});

it('snapshots view identities, emits an integer scan and budgets even the global sort', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = makeProps(graph, 4096);
    const originalCells = props.input.cells;
    const originalCount = props.output.status.count;
    const contributor = new GPUS2CoveringMinimization(props);
    props.inputCapacity = 1;
    props.minimumLevel = 30;
    props.mode = 'interior';
    props.input.cells = props.output.cells;
    props.output.status.count = props.output.status.overflow;

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const minimize = nodes.find(node => node.id === `${ID}-minimize`)!;
    const publish = nodes.find(node => node.id === `${ID}-publish-status`)!;
    const inputResource = minimize.resources?.[0];
    const statusResource = publish.resources?.[1];
    expect(inputResource && 'buffer' in inputResource && inputResource.buffer).toBe(originalCells);
    expect(statusResource && 'buffer' in statusResource && statusResource.buffer).toBe(
      originalCount
    );
    expect(inputResource?.usage).toBe('storage-read');
    expect(statusResource?.usage).toBe('storage-read-write');
    const [minimizeKernel, statusKernel] = getGPUCommandNodeKernelSources([minimize, publish]);
    for (const kernel of [minimizeKernel, statusKernel]) {
      const bound = /if \(workgroupIndex >= (\d+)u\)/.exec(kernel.source);
      expect(bound).not.toBeNull();
      expect(Number(bound?.[1])).toBeLessThanOrEqual(0xffffffff);
      expect(kernel.source).toContain('if (index >= INVOCATION_COUNT)');
      expect(kernel.constants['INVOCATION_COUNT']).toBe(1);
    }
    expect(minimizeKernel.constants).toMatchObject({
      INPUT_CAPACITY: 4096,
      MINIMUM_LEVEL: 0,
      EXTERIOR_MODE: 1
    });
    expect(minimizeKernel.source).toContain('cellTopologyS2GetParent(first, parentLevel)');
    expect(minimizeKernel.source).toContain(
      'mergeS2CoveringQuartets(parent, writeRow, groupEnd, cellCount)'
    );
    expect(minimizeKernel.source).toContain('readRow = merged.suffixStart');
  } finally {
    device.destroy();
  }
});

it('validates graph names and declares a zero-length CellId output with seven scalar words', () => {
  const input = {cells: 'rawCells', counts: 'rawCounts', status: 'rawStatus'};
  const output = getCoveringMinimizationOutputNames('result');
  const props = {input, output, inputCapacity: 4, maximumCellCount: 0, mode: 'exterior' as const};
  expect(
    () => new GPUS2CoveringMinimizationOperation({...props, input: {...input, counts: ''}})
  ).toThrow(`${ID} inputs.counts must be a non-empty graph value name`);
  expect(
    () =>
      new GPUS2CoveringMinimizationOperation({...props, output: {...output, cells: input.cells}})
  ).toThrow(`${ID} outputs.minimizedCells must name a graph value`);
  expect(
    () =>
      new GPUS2CoveringMinimizationOperation({
        ...props,
        output: {...output, status: {...output.status, complete: ''}}
      })
  ).toThrow(`${ID} outputs.complete.value must be a non-empty graph value name`);
  const operation = new GPUS2CoveringMinimizationOperation(props);
  expect(operation.outputs['minimizedCells']).toEqual({
    value: output.cells,
    format: 'uint32x2',
    length: 0
  });
  for (const [field, value] of Object.entries(output.status)) {
    expect(operation.outputs[field]).toEqual({value, format: 'uint32', length: 1});
  }
});
