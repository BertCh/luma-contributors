// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUCapacitatedPMedian,
  type GPUCapacitatedPMedianProps
} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {enumerateTinyPMedian} from './capacitated-p-median-oracle';
import {
  BACKTRACK_PROBLEM,
  enumerateTinyWholeAssignments,
  INTEGER_INFEASIBLE,
  OTHER_FACILITY_SET,
  POSITIVE_GAP_PROBLEM,
  scoreTinyWholeAssignment
} from './unsplit-p-median-oracle';
import {createUnsplitPMedianOutput} from './unsplit-p-median.test-utils';

const MISSING = 0xffffffff;

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `unsplit-fixture-${sequence++}`, format, length);
  const output = createUnsplitPMedianOutput(view, 2, 3);
  const props = {
    id: 'unsplit-validation',
    costs: view('uint32', 6),
    demand: view('uint32', 2),
    capacities: view('uint32', 3),
    selectCount: 2,
    unsplitSearch: {maximumIterations: 7},
    output
  } satisfies GPUCapacitatedPMedianProps;
  return {device, graph, props, output, view};
}

it('checks the Cartesian oracle against hand-computed feasible and infeasible problems', () => {
  expect(enumerateTinyPMedian(INTEGER_INFEASIBLE)).toBe(3);
  expect(enumerateTinyWholeAssignments(INTEGER_INFEASIBLE)).toBe(Infinity);
  expect(enumerateTinyWholeAssignments(BACKTRACK_PROBLEM)).toBe(4);
  expect(scoreTinyWholeAssignment(BACKTRACK_PROBLEM, [0, MISSING, 0])).toBe(Infinity);
  expect(scoreTinyWholeAssignment(BACKTRACK_PROBLEM, [2, MISSING, 1])).toBe(Infinity);
  expect(scoreTinyWholeAssignment(BACKTRACK_PROBLEM, [2, MISSING, 0])).toBe(4);
  expect(enumerateTinyPMedian(POSITIVE_GAP_PROBLEM)).toBe(7);
  expect(enumerateTinyWholeAssignments(POSITIVE_GAP_PROBLEM)).toBe(10);
  expect(enumerateTinyPMedian(OTHER_FACILITY_SET)).toBe(0);
  expect(enumerateTinyWholeAssignments(OTHER_FACILITY_SET)).toBe(6);
  expect(scoreTinyWholeAssignment(OTHER_FACILITY_SET, [0, 2, 2], [1, 1, 0])).toBe(Infinity);
  expect(scoreTinyWholeAssignment(OTHER_FACILITY_SET, [0, 2, 2], [1, 0, 1])).toBe(6);
});

it.each([-1, 0.5, 16385])('names the legal budget range when given %s', maximumIterations => {
  const {device, props} = createFixture();
  try {
    expect(() => new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations}})).toThrow(
      /^unsplit-validation unsplitSearch\.maximumIterations must be an integer in \[0, 16384\]/
    );
  } finally {
    device.destroy();
  }
});

it.each([
  {name: 'boolean', unsplitSearch: true},
  {name: 'null', unsplitSearch: null},
  {name: 'array', unsplitSearch: []}
])('rejects a $name search option by name', ({unsplitSearch}) => {
  const {device, props} = createFixture();
  try {
    expect(
      () => new GPUCapacitatedPMedian({...props, unsplitSearch: unsplitSearch as never})
    ).toThrow(/^unsplit-validation unsplitSearch must be an options object/);
  } finally {
    device.destroy();
  }
});

it('requires the search option and full search destinations together', () => {
  const {device, props, output} = createFixture();
  try {
    const pairing =
      /^unsplit-validation unsplitSearch and output\.unsplit\.search must be supplied together/;
    expect(() => new GPUCapacitatedPMedian({...props, unsplitSearch: undefined})).toThrow(pairing);
    expect(
      () => new GPUCapacitatedPMedian({...props, output: {...output, unsplit: undefined}})
    ).toThrow(pairing);
    expect(
      () =>
        new GPUCapacitatedPMedian({
          ...props,
          output: {
            ...output,
            unsplit: {
              ...output.unsplit,
              search: {...output.unsplit.search, status: undefined as never}
            }
          }
        })
    ).toThrow(
      /^unsplit-validation output\.unsplit\.search\.status must supply all five scalar views/
    );
  } finally {
    device.destroy();
  }
});

type Fixture = ReturnType<typeof createFixture>;
type SearchOutput = Fixture['output']['unsplit']['search'];
type RefusalCase = [string, (fixture: Fixture) => Partial<SearchOutput>, RegExp];

it.each<RefusalCase>([
  [
    'assignment length',
    ({view}) => ({assignments: view('uint32', 1)}),
    /output\.unsplit\.search\.assignments must have 2 rows/
  ],
  [
    'assignment format',
    ({view}) => ({assignments: view('float32', 2) as never}),
    /output\.unsplit\.search\.assignments must be packed, uint32-aligned uint32 GPU data/
  ],
  [
    'facility length',
    ({view}) => ({selectedFacilities: view('uint32', 2)}),
    /output\.unsplit\.search\.selectedFacilities must have 3 rows/
  ],
  [
    'missing status destination',
    ({output}) => ({status: {...output.unsplit.search.status, complete: undefined as never}}),
    /output\.unsplit\.search\.status\.complete must be one packed view/
  ],
  [
    'status scalar length',
    ({output, view}) => ({status: {...output.unsplit.search.status, complete: view('uint32', 2)}}),
    /output\.unsplit\.search\.status\.complete must have 1 rows/
  ],
  [
    'unwritten status destination',
    ({output, view}) => {
      const status = {...output.unsplit.search.status, overflow: view('uint32', 1)};
      return {status};
    },
    /output\.unsplit\.search\.status\.overflow has no writer/
  ],
  [
    'fractional output alias',
    ({output}) => ({selectedFacilities: output.selectedFacilities}),
    /output views must use distinct buffers/
  ],
  [
    'input alias',
    ({props}) => ({assignments: props.demand}),
    /outputs must not share buffers with inputs/
  ]
])('rejects %s by name', (_name, changes, diagnostic) => {
  const fixture = createFixture();
  const {device, props, output} = fixture;
  try {
    const search = {...output.unsplit.search, ...changes(fixture)};
    expect(
      () =>
        new GPUCapacitatedPMedian({
          ...props,
          output: {...output, unsplit: {...output.unsplit, search}}
        })
    ).toThrow(new RegExp('^unsplit-validation ' + diagnostic.source));
  } finally {
    device.destroy();
  }
});

it.each([
  false,
  true
])('snapshots search options and declares bounded kernels (fixed = %s)', fixed => {
  const {device, graph, props, output, view} = createFixture();
  try {
    const assignments = output.unsplit.search.assignments;
    const contributor = new GPUCapacitatedPMedian({
      ...props,
      maximumIterations: 1,
      fixedFacilities: fixed ? view('uint32', 3) : undefined,
      unsplitAssignments: view('uint32', 2)
    });
    props.unsplitSearch.maximumIterations = 0;
    output.unsplit.search.assignments = view('uint32', 99);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(13);
    const publication = nodes.find(node => node.id.endsWith('-publish-unsplit-search'));
    expect(
      publication?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === assignments
      )
    ).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes).filter(kernel =>
      /-(?:seed-unsplit|unsplit-search|publish-unsplit-search|unsplit-search-status)$/.test(
        kernel.id
      )
    );
    expect(kernels).toHaveLength(4);
    const search = kernels.find(kernel => kernel.id === 'unsplit-validation-unsplit-search')!;
    expect(search.source).toContain('const MAXIMUM_UNSPLIT_ITERATIONS: u32 = 7u;');
    expect(search.source.includes('fn nextFacilityMask')).toBe(!fixed);
    for (const kernel of kernels) {
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
      expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});
