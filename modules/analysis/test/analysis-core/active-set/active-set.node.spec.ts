// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUActiveSet,
  type GPUActiveSetProps
} from '../../../src/analysis-core/active-set/gpu-active-set';
import {
  GPUActiveSetPropagation,
  type GPUActiveSetPropagationProps
} from '../../../src/analysis-core/active-set/gpu-active-set-propagation';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {compactActiveRowsOnCPU, getOracleWorkCounts, propagateOnCPU} from './active-set-oracle';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  const mask = view('mask', 6);
  const activeSet: GPUActiveSetProps = {
    mask,
    output: {
      ids: view('ids', 4),
      status: {
        count: view('count', 1),
        requiredCount: view('total', 1),
        overflow: view('overflow', 1)
      }
    }
  };
  const propagation: GPUActiveSetPropagationProps = {
    grid: {width: 3, height: 2},
    mask,
    seedMask: view('seeds', 6),
    maximumIterations: 3,
    output: {
      arrivalIterations: view('arrivals', 6),
      activeCounts: view('active-counts', 3),
      status: {
        iterationCount: view('iteration-count', 1),
        converged: view('converged', 1),
        iterationLimitReached: view('iteration-limit-reached', 1),
        activeCellCount: view('active-cell-count', 1),
        processedCellCount: view('processed-cell-count', 1),
        wholeGridIterationCount: view('whole-grid-iteration-count', 1)
      }
    }
  };
  return {device, graph, view, activeSet, propagation};
}

it('refuses invalid active-set storage, cardinality, and layout during construction', ({
  onTestFinished
}) => {
  const {device, graph, view, activeSet} = createFixture();
  onTestFinished(() => device.destroy());
  const {output} = activeSet;
  const wrongFormat = createTransientView(
    graph,
    'float-mask',
    'float32',
    6
  ) as unknown as typeof activeSet.mask;
  expect(() => new GPUActiveSet({...activeSet, mask: wrongFormat})).toThrow(
    'active-set mask must be packed, uint32-aligned uint32 GPU data'
  );
  expect(() => new GPUActiveSet({...activeSet, output: {...output, ids: wrongFormat}})).toThrow(
    'active-set output.ids must have format uint32; received float32'
  );
  const stridedIds = graph.createDataView(output.ids.buffer, {
    format: 'uint32',
    length: 2,
    byteStride: 8
  });
  expect(() => new GPUActiveSet({...activeSet, output: {...output, ids: stridedIds}})).toThrow(
    'active-set output.ids must be packed, uint32-aligned uint32 GPU data'
  );
  const tooLong = view('too-long', 1_048_577);
  expect(() => new GPUActiveSet({...activeSet, mask: tooLong})).toThrow(
    'active-set mask.length must be an integer in [0, 1048576]'
  );
  expect(() => new GPUActiveSet({...activeSet, output: {...output, ids: tooLong}})).toThrow(
    'active-set output.ids.length must be an integer in [0, 1048576]'
  );
  for (const workgroupSize of [1, 3, 257]) {
    expect(() => new GPUActiveSet({...activeSet, workgroupSize})).toThrow(
      'active-set workgroupSize must be a power of two in [2, 256]'
    );
  }
  expect(() => new GPUActiveSet({...activeSet, output: undefined!})).toThrow(
    'active-set output must provide ids and status'
  );
  expect(() => new GPUActiveSet({...activeSet, output: {...output, status: undefined!}})).toThrow(
    'active-set output.status must provide count and overflow'
  );
  for (const name of ['count', 'requiredCount', 'overflow'] as const) {
    expect(
      () =>
        new GPUActiveSet({
          ...activeSet,
          output: {...output, status: {...output.status, [name]: output.ids}}
        })
    ).toThrow(`active-set output.status.${name} must contain one uint32 row`);
  }
  const unsupportedStatus = {...output.status, candidateOverflow: output.status.count};
  expect(
    () => new GPUActiveSet({...activeSet, output: {...output, status: unsupportedStatus}})
  ).toThrow('active-set output.status.candidateOverflow has no writer');
  expect(() => new GPUActiveSet({...activeSet, output: {...output, ids: activeSet.mask}})).toThrow(
    'active-set outputs must not share buffers with inputs: output.ids conflicts with mask'
  );
  expect(
    () =>
      new GPUActiveSet({
        ...activeSet,
        output: {...output, status: {...output.status, overflow: output.status.count}}
      })
  ).toThrow(/active-set .*aligned binding byte ranges must not overlap/);
  const copyMaskBuffer = graph.importBuffer({
    id: 'copy-mask',
    byteLength: 24,
    usage: Buffer.COPY_SRC
  });
  const copyMask = graph.createDataView(copyMaskBuffer, {format: 'uint32', length: 6});
  expect(() => new GPUActiveSet({...activeSet, mask: copyMask})).toThrow(
    'active-set mask buffer usage must include Buffer.STORAGE'
  );
});

it('refuses invalid propagation shape, budget, views, usages, and aliased results', ({
  onTestFinished
}) => {
  const {device, graph, view, propagation} = createFixture();
  onTestFinished(() => device.destroy());
  const {grid, output} = propagation;
  expect(() => new GPUActiveSetPropagation({...propagation, grid: undefined!})).toThrow(
    'active-set-propagation grid must provide width and height'
  );
  for (const name of ['width', 'height'] as const) {
    expect(() => new GPUActiveSetPropagation({...propagation, grid: {...grid, [name]: 0}})).toThrow(
      `active-set-propagation grid.${name} must be an integer in [1, 1048576]`
    );
  }
  expect(
    () => new GPUActiveSetPropagation({...propagation, grid: {width: 1025, height: 1024}})
  ).toThrow('active-set-propagation grid cellCount must be at most 1048576');
  expect(() => new GPUActiveSetPropagation({...propagation, maximumIterations: 1025})).toThrow(
    'active-set-propagation maximumIterations must be an integer in [0, 1024]'
  );
  expect(
    () => new GPUActiveSetPropagation({...propagation, dispatchMode: 'invalid' as never})
  ).toThrow('active-set-propagation dispatchMode must be active-set, adaptive, or whole-grid');
  expect(() => new GPUActiveSetPropagation({...propagation, output: undefined!})).toThrow(
    'active-set-propagation output must provide arrivalIterations and status'
  );
  expect(
    () => new GPUActiveSetPropagation({...propagation, output: {...output, status: undefined!}})
  ).toThrow('active-set-propagation output.status must provide iteration and work counts');
  const wrongSize = view('wrong-size', 2);
  const wrongFormat = createTransientView(
    graph,
    'wrong-format',
    'float32',
    6
  ) as unknown as typeof propagation.mask;
  for (const name of ['mask', 'seedMask'] as const) {
    expect(() => new GPUActiveSetPropagation({...propagation, [name]: wrongSize})).toThrow(
      `active-set-propagation ${name} must have 6 rows`
    );
    expect(() => new GPUActiveSetPropagation({...propagation, [name]: wrongFormat})).toThrow(
      `active-set-propagation ${name} must be packed, uint32-aligned uint32 GPU data`
    );
  }
  expect(
    () =>
      new GPUActiveSetPropagation({
        ...propagation,
        output: {...output, arrivalIterations: wrongSize}
      })
  ).toThrow('active-set-propagation output.arrivalIterations must have 6 rows');
  expect(
    () =>
      new GPUActiveSetPropagation({
        ...propagation,
        output: {...output, arrivalIterations: wrongFormat}
      })
  ).toThrow(
    'active-set-propagation output.arrivalIterations must be packed, uint32-aligned uint32 GPU data'
  );
  expect(
    () =>
      new GPUActiveSetPropagation({...propagation, output: {...output, activeCounts: wrongSize}})
  ).toThrow('active-set-propagation output.activeCounts must have 3 rows');
  expect(
    () =>
      new GPUActiveSetPropagation({...propagation, output: {...output, activeCounts: wrongFormat}})
  ).toThrow(
    'active-set-propagation output.activeCounts must be packed, uint32-aligned uint32 GPU data'
  );
  for (const name of Object.keys(output.status)) {
    expect(
      () =>
        new GPUActiveSetPropagation({
          ...propagation,
          output: {...output, status: {...output.status, [name]: wrongSize}}
        })
    ).toThrow(`active-set-propagation output.status.${name} must have 1 rows`);
  }
  const unsupportedStatus = {...output.status, requiredCount: output.status.activeCellCount};
  expect(
    () =>
      new GPUActiveSetPropagation({...propagation, output: {...output, status: unsupportedStatus}})
  ).toThrow('active-set-propagation output.status.requiredCount has no writer');
  expect(
    () =>
      new GPUActiveSetPropagation({
        ...propagation,
        output: {...output, arrivalIterations: propagation.mask}
      })
  ).toThrow(
    'active-set-propagation outputs must not share buffers with inputs: output.arrivalIterations conflicts with mask'
  );
  expect(
    () =>
      new GPUActiveSetPropagation({
        ...propagation,
        output: {...output, status: {...output.status, converged: output.status.iterationCount}}
      })
  ).toThrow(/active-set-propagation .*logical byte ranges must not overlap/);
  const copySeedsBuffer = graph.importBuffer({
    id: 'copy-seeds',
    byteLength: 24,
    usage: Buffer.COPY_SRC
  });
  const copySeeds = graph.createDataView(copySeedsBuffer, {format: 'uint32', length: 6});
  expect(() => new GPUActiveSetPropagation({...propagation, seedMask: copySeeds})).toThrow(
    'active-set-propagation seedMask buffer usage must include Buffer.STORAGE'
  );
});

it('snapshots port maps and emits bounded indirect expansion using distinct ping-pong lists', ({
  onTestFinished
}) => {
  const {device, graph, view, propagation} = createFixture();
  onTestFinished(() => device.destroy());
  const contributor = new GPUActiveSetPropagation(propagation);
  const arrivals = propagation.output.arrivalIterations;
  propagation.grid.width = 99;
  propagation.maximumIterations = 17;
  propagation.output.arrivalIterations = view('other-arrivals', 6);
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.props.output.arrivalIterations).toBe(arrivals);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const expansions = nodes.filter(node => node.id.endsWith('-expand'));
  expect(expansions).toHaveLength(3);
  for (const expansion of expansions) {
    expect(expansion).toMatchObject({
      type: 'compute',
      condition: {source: 'gpu', mode: 'indirect'}
    });
    expect(expansion.resources).toEqual(
      expect.arrayContaining([expect.objectContaining({usage: 'indirect'})])
    );
  }
  const firstFrontier = 'active-set-propagation-frontier-first';
  const secondFrontier = 'active-set-propagation-frontier-second';
  const frontierBindings = expansions.map(expansion =>
    expansion.resources?.flatMap(resource => {
      if (!('buffer' in resource) || !('buffer' in resource.buffer)) return [];
      const {id} = resource.buffer.buffer;
      return id === firstFrontier || id === secondFrontier ? [id] : [];
    })
  );
  expect(frontierBindings).toEqual([
    [firstFrontier, secondFrontier],
    [secondFrontier, firstFrontier],
    [firstFrontier, secondFrontier]
  ]);
  const sources = getParsedKernelSources(nodes);
  const first = 'active-set-propagation-iteration-0-expand';
  const next = 'active-set-propagation-iteration-1-expand';
  expect(sources.get(first)).toContain('atomicMin(&arrivalIterations');
  expect(sources.get(first)).toContain('atomicAdd(&nextCount');
  expect(sources.get(first)).toContain('index >= control');
  expect(sources.get(first)).toBe(sources.get(next));
  expect(sources.constantsById.get(first)).toMatchObject({GRID_WIDTH: 3, GRID_HEIGHT: 2});
  expect(sources.constantsById.get(next)).toEqual(sources.constantsById.get(first));
});

it('bounds published scan depth and gives the indirect consumer its configured workgroup size', ({
  onTestFinished
}) => {
  const {device, graph, view, activeSet} = createFixture();
  onTestFinished(() => device.destroy());
  const contributor = new GPUActiveSet({
    ...activeSet,
    mask: view('three-scan-levels', 70_000),
    workgroupSize: 32
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const dispatch = contributor.getDispatch(graph);
  const sources = getParsedKernelSources([dispatch.updateNode]);
  expect(sources.constantsById.get('active-set-dispatch')).toMatchObject({
    TARGET_WORKGROUP_SIZE: 32,
    MAXIMUM_ITEM_COUNT: 4
  });
  expect(dispatch.condition).toMatchObject({source: 'gpu', mode: 'indirect', byteOffset: 0});
});

it('rejects the first one-dimensional dispatch spill and accepts the preceding capacity', ({
  onTestFinished
}) => {
  const {device, graph, view, activeSet} = createFixture();
  onTestFinished(() => device.destroy());
  for (const capacity of [131_070, 131_071]) {
    const id = `active-set-${capacity}`;
    const contributor = new GPUActiveSet({
      id,
      mask: view(`${id}-mask`, capacity),
      output: {...activeSet.output, ids: view(`${id}-ids`, capacity)},
      workgroupSize: 2
    });
    if (capacity === 131_070) {
      expect(contributor.getDispatch(graph).condition.mode).toBe('indirect');
    } else {
      expect(() => contributor.getDispatch(graph)).toThrow(
        'active-set-131071 output.ids.length must be at most 131070'
      );
    }
  }
});

it('uses published visibility and scatters directly into an output with full capacity', ({
  onTestFinished
}) => {
  const {device, graph, view, activeSet} = createFixture();
  onTestFinished(() => device.destroy());
  const ids = view('full-capacity-ids', activeSet.mask.length);
  const nodes = new GPUActiveSet({
    ...activeSet,
    output: {...activeSet.output, ids}
  }).getCommandNodes(graph);
  expect(nodes.some(node => node.id === 'active-set-visibility-identity')).toBe(true);
  const scatter = nodes.find(node => node.id === 'active-set-visibility-compact-scatter');
  expect(scatter?.resources).toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: ids})])
  );
  const publish = nodes.find(node => node.id === 'active-set-publish');
  expect(publish).toBeDefined();
  expect(publish?.resources).not.toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: ids})])
  );
});

it('derives compact order, threshold rounds, barriers, and budget independently on the CPU', () => {
  expect(compactActiveRowsOnCPU([0, 7, 0, 1, 0xffffffff], 2)).toEqual({
    ids: [1, 3],
    count: 2,
    requiredCount: 3,
    overflow: 1
  });
  const all = new Array<number>(9).fill(1);
  const seeds = [1, 1, 1, 1, 0, 0, 1, 0, 0];
  expect(propagateOnCPU(3, 3, all, seeds, 5)).toEqual({
    arrivals: [0, 0, 0, 0, 1, 2, 0, 2, 3],
    activeCounts: [5, 1, 2, 1, 0],
    status: {activeCellCount: 9, iterationCount: 4, converged: 1, iterationLimitReached: 0}
  });
  const partial = propagateOnCPU(3, 3, all, seeds, 2);
  expect(partial.arrivals).toEqual([0, 0, 0, 0, 1, 2, 0, 2, 0xffffffff]);
  expect(partial.status).toEqual({
    activeCellCount: 6,
    iterationCount: 2,
    converged: 0,
    iterationLimitReached: 1
  });
  const barrier = all.map((flag, cell) => (cell === 4 ? 0 : flag));
  expect(propagateOnCPU(3, 3, barrier, seeds, 5).arrivals).toEqual([
    0, 0, 0, 0, 0xffffffff, 0xffffffff, 0, 0xffffffff, 0xffffffff
  ]);
  expect(propagateOnCPU(3, 2, all, [0, 0, 1, 0, 1, 0], 4).arrivals).toEqual([
    0xffffffff, 1, 0, 0xffffffff, 0, 1
  ]);
  expect(getOracleWorkCounts([4, 1, 1, 0], 6, 'adaptive')).toEqual({
    processedCellCount: 8,
    wholeGridIterationCount: 1
  });
});
