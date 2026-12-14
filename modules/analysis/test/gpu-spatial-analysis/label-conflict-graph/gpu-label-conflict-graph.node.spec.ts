// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT} from '../../../src/analysis-core/contracts/spatial-context';
import {
  GPULabelConflictGraph,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS,
  getGPULabelConflictGraphParameterValues,
  type GPULabelConflictGraphProps
} from '../../../src/gpu-spatial-analysis/label-conflict-graph/index';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BOUNDARY_CANDIDATES,
  CONFLICT_STATUS_FIELDS,
  EXACT_PAIR_CASES,
  getConflictGraphOnCPU,
  packConflictCandidates,
  type ConflictCandidate
} from './label-conflict-graph-oracle';

function createProps(
  graph: GPUCommandGraph,
  rowCount = 6,
  maximumPairs = 5
): GPULabelConflictGraphProps {
  const view = (name: string, length: number) => createTransientView(graph, name, 'uint32', length);
  const [count, requiredCount, overflow, invalidCount, complete] = CONFLICT_STATUS_FIELDS.map(
    name => view(name, 1)
  );
  return {
    id: 'conflict',
    boxes: createTransientView(graph, 'boxes', 'float32x4', rowCount),
    featureIds: view('features', rowCount),
    parameters: createTransientView(graph, 'parameters', 'float32', 3),
    maximumPairs,
    output: {
      leftRows: view('left', maximumPairs),
      rightRows: view('right', maximumPairs),
      degrees: view('degrees', rowCount),
      offsets: view('offsets', rowCount + 1),
      neighbors: view('neighbors', 2 * maximumPairs),
      status: {count, requiredCount, overflow, invalidCount, complete}
    }
  };
}

it('derives the hand-computed pair list and the symmetric sorted CSR', () => {
  const candidates = packConflictCandidates(BOUNDARY_CANDIDATES);
  expect(getConflictGraphOnCPU(candidates, 5)).toEqual({
    leftRows: [0, 1, 1],
    rightRows: [1, 2, 3],
    degrees: [1, 3, 1, 1, 0, 0],
    offsets: [0, 1, 4, 5, 6, 6, 6],
    neighbors: [1, 0, 2, 3, 1, 1],
    count: 3,
    requiredCount: 3,
    overflow: 0,
    invalidCount: 0,
    complete: 1
  });
  expect(getConflictGraphOnCPU(candidates, 2)).toEqual({
    leftRows: [0, 1],
    rightRows: [1, 2],
    degrees: [1, 2, 1, 0, 0, 0],
    offsets: [0, 1, 3, 4, 4, 4, 4],
    neighbors: [1, 0, 2, 1],
    count: 2,
    requiredCount: 3,
    overflow: 1,
    invalidCount: 0,
    complete: 0
  });
  const ownerless = packConflictCandidates([
    {box: [0, 0, 1, 1], featureId: 0xffffffff},
    BOUNDARY_CANDIDATES[0]
  ]);
  expect(getConflictGraphOnCPU(ownerless, 0)).toMatchObject({
    offsets: [0, 0, 0],
    count: 0,
    requiredCount: 0,
    invalidCount: 1,
    complete: 0
  });
});

it('uses uploaded float32 geometry and reports invalid parameters for empty input', () => {
  const candidates = packConflictCandidates([
    {box: [0, 0, 1 + 2 ** -25, 1], featureId: 1},
    {box: [1, 0, 2, 1], featureId: 2}
  ]);
  expect(candidates.boxes[2]).toBe(1);
  expect(getConflictGraphOnCPU(candidates, 1)).toMatchObject({
    count: 0,
    requiredCount: 0,
    degrees: [0, 0],
    offsets: [0, 0, 0],
    complete: 1
  });
  expect(getConflictGraphOnCPU(packConflictCandidates([]), 1, false)).toMatchObject({
    offsets: [0],
    count: 0,
    requiredCount: 0,
    invalidCount: 0,
    complete: 0
  });
});

it('packs frame geometry and rejects bad float32 parameter values with named limits', () => {
  expect([...getGPULabelConflictGraphParameterValues({cellSize: 2, gridOrigin: [-3, 4]})]).toEqual([
    2, -3, 4
  ]);
  expect([...getGPULabelConflictGraphParameterValues({cellSize: 0.5})]).toEqual([0.5, 0, 0]);
  expect(() => getGPULabelConflictGraphParameterValues({cellSize: 0})).toThrow(
    /^GPULabelConflictGraph cellSize must be a finite number in \[/
  );
  expect(() => getGPULabelConflictGraphParameterValues({cellSize: 2 ** 61})).toThrow(
    /^GPULabelConflictGraph cellSize must be a finite number in \[/
  );
  expect(() =>
    getGPULabelConflictGraphParameterValues({cellSize: 1, gridOrigin: [NaN, 0]})
  ).toThrow(/^GPULabelConflictGraph gridOrigin\[0\] must be a finite number in \[/);
  expect(() =>
    getGPULabelConflictGraphParameterValues({cellSize: 1, gridOrigin: [0, Infinity]})
  ).toThrow(/^GPULabelConflictGraph gridOrigin\[1\] must be a finite number in \[/);
});

it('rejects unsupported dimensions, coordinate spaces, view layouts and aliasing at construction', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  for (const maximumPairs of [-1, 1.5, GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS + 1]) {
    expect(() => new GPULabelConflictGraph({...props, maximumPairs})).toThrow(
      /^conflict maximumPairs must be an integer in \[0, 1048576\]/
    );
  }
  const oversized = createTransientView(
    graph,
    'oversized',
    'float32x4',
    GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT + 1
  );
  expect(() => new GPULabelConflictGraph({...props, boxes: oversized})).toThrow(
    /^conflict boxes length must be an integer in \[0, 16384\]/
  );
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        spatialContext: GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT
      })
  ).toThrow(/^conflict spatialContext does not support longitude-latitude coordinates/);
  const wrongBoxFormat = props.featureIds as unknown as GraphDataView<'float32x4'>;
  expect(() => new GPULabelConflictGraph({...props, boxes: wrongBoxFormat})).toThrow(
    /^conflict boxes must be packed, uint32-aligned float32x4/
  );
  expect(() => new GPULabelConflictGraph({...props, featureIds: props.output.offsets})).toThrow(
    /^conflict featureIds must have 6 rows/
  );
  const shortParameters = createTransientView(graph, 'short-parameters', 'float32', 2);
  expect(() => new GPULabelConflictGraph({...props, parameters: shortParameters})).toThrow(
    /^conflict parameters must have 3 rows/
  );

  expect(() => new GPULabelConflictGraph({...props, output: undefined!})).toThrow(
    /^conflict output must contain the pair, CSR and status views/
  );
  const nonObjectOutput = 1 as unknown as GPULabelConflictGraphProps['output'];
  expect(
    () => new GPULabelConflictGraph({...props, id: 'custom-conflict', output: nonObjectOutput})
  ).toThrow(/^custom-conflict output must contain the pair, CSR and status views/);
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        output: {...props.output, status: undefined!}
      })
  ).toThrow(/^conflict output.status must contain the named uint32 scalar views/);
  const unsupported = {...props.output.status, candidateOverflow: props.output.status.count};
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        output: {...props.output, status: unsupported}
      })
  ).toThrow(/^conflict output.status.candidateOverflow is unsupported; accepted fields are/);
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: props.featureIds}}
      })
  ).toThrow(/^conflict output.status.complete must have 1 rows/);

  for (const [field, length] of [
    ['leftRows', 5],
    ['rightRows', 5],
    ['degrees', 6],
    ['offsets', 7],
    ['neighbors', 10]
  ] as const) {
    expect(
      () =>
        new GPULabelConflictGraph({
          ...props,
          output: {...props.output, [field]: props.output.status.count}
        })
    ).toThrow(new RegExp(`^conflict output\\.${field} must have ${length} rows`));
  }
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        output: {...props.output, degrees: props.featureIds}
      })
  ).toThrow(
    /^conflict outputs must not share buffers with inputs: output.degrees conflicts with featureIds/
  );
  expect(
    () =>
      new GPULabelConflictGraph({
        ...props,
        output: {...props.output, rightRows: props.output.leftRows}
      })
  ).toThrow(/^conflict output.rightRows must use a distinct output buffer from output.leftRows/);
});

it('checks graph membership and transient storage binding limits before declaring work', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const contributor = new GPULabelConflictGraph(createProps(graph));
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^conflict views must belong to the target graph/
  );
  Object.assign(device.limits, {maxStorageBufferBindingSize: 256});
  expect(() => contributor.getCommandNodes(graph)).toThrow(/^conflict cell visit offsets .*limit/);
});

it('allows a same-ID count-only retry after a storage binding refusal', () => {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 7});
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph, 2, 1);
  expect(() => graph.add(new GPULabelConflictGraph(props))).toThrow(/emit-directed-edges.*7/);

  const {output} = props;
  const emptyView = (view: GraphDataView<'uint32'>) =>
    graph.createDataView(view.buffer, {format: 'uint32', length: 0});
  const countOnly = new GPULabelConflictGraph({
    ...props,
    maximumPairs: 0,
    output: {
      ...output,
      leftRows: emptyView(output.leftRows),
      rightRows: emptyView(output.rightRows),
      neighbors: emptyView(output.neighbors)
    }
  });
  expect(() => graph.add(countOnly)).not.toThrow();
});

it('snapshots nested outputs and declares bounded, parallel compute at maximum shapes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(
    graph,
    GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
    GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS
  );
  const contributor = new GPULabelConflictGraph(props);
  props.maximumPairs = 0;
  props.boxes = createTransientView(graph, 'different-box-count', 'float32x4', 1);
  props.output.status.count = createTransientView(graph, 'different-count', 'uint32', 1);
  props.output.offsets = createTransientView(graph, 'different-offsets', 'uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeGreaterThan(15);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);

  const kernels = getParsedKernelSources(nodes);
  for (const kernel of kernels.configurations) {
    if (kernel.operation === 'GPULabelConflictGraph') {
      expect(findReservedIdentifiers(stripWGSLComments(kernel.source)), kernel.id).toEqual([]);
    }
  }
  expect(kernels.constantsById.get('conflict-publish-status')).toMatchObject({
    ROW_COUNT: GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
    PAIR_CAPACITY: GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS
  });
  expect(kernels.get('conflict-prepare-cell-entries')).toContain('slot < ENTRIES_PER_BOX');
  expect(kernels.get('conflict-count-pairs')).toContain('upperBoundVisitOffsets');
  expect(kernels.get('conflict-count-pairs')).toContain('isCanonicalConflict(visit)');
  expect(kernels.get('conflict-emit-directed-edges')).toContain('visit.y > lastRight');
  expect(kernels.get('conflict-publish-edges')).toContain('if (sourceRow < neighborRow)');
});

const INTERPRETER_CASES = [
  {name: 'hash cells', rows: BOUNDARY_CANDIDATES, fallbackCount: 0, cellSize: 1, maximumPairs: 2},
  {
    name: 'mixed hash and fallback rows',
    cellSize: 1,
    maximumPairs: 2,
    rows: [
      {box: [0, 0, 4, 1], featureId: 1},
      {box: [1, 0, 2, 1], featureId: 2},
      {box: [1.25, 0, 5.25, 1], featureId: 3},
      {box: [1.5, 0.25, 2.5, 0.75], featureId: 4}
    ],
    fallbackCount: 2
  },
  ...EXACT_PAIR_CASES.map(scene => ({...scene, maximumPairs: 1}))
] as const satisfies readonly {
  name: string;
  rows: readonly ConflictCandidate[];
  fallbackCount: number;
  cellSize: number;
  maximumPairs: number;
}[];

it.each(INTERPRETER_CASES)('executes the conflict kernels for $name', ({
  rows,
  fallbackCount,
  cellSize,
  maximumPairs
}) => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const candidates = packConflictCandidates(rows);
  const rowCount = rows.length;
  const contributor = new GPULabelConflictGraph(createProps(graph, rowCount, maximumPairs));
  const nodes = contributor.getCommandNodes(graph);
  for (const node of nodes) graph.add(node);
  const kernels = getParsedKernelSources(nodes);
  const boxes = new Uint32Array(candidates.boxes.buffer);
  const owners = candidates.featureIds;
  const parameters = new Uint32Array(getGPULabelConflictGraphParameterValues({cellSize}).buffer);
  const boxIndexStates = new Uint32Array(rowCount);
  const cellKeys = new Uint32Array(16 * rowCount);
  const cellEntries = new Uint32Array(cellKeys.length);
  const invalidCount = new Uint32Array(1);
  execute('prepare-cell-entries', 1, [
    boxes,
    owners,
    parameters,
    boxIndexStates,
    cellKeys,
    cellEntries,
    invalidCount
  ]);

  expect(invalidCount[0]).toBe(0);
  expect([...boxIndexStates].filter(state => state === 0x40000000)).toHaveLength(fallbackCount);
  const order = [...cellEntries].sort((first, second) => cellKeys[first] - cellKeys[second]);
  const sortedCellKeys = Uint32Array.from(order, entry => cellKeys[entry]);
  const sortedCellEntries = Uint32Array.from(order);
  const visitCounts = new Uint32Array(cellKeys.length + rowCount + 1).fill(999);
  expect(kernels.constantsById.get('conflict-count-visits')).toMatchObject({
    INVOCATION_COUNT: visitCounts.length,
    ENTRY_COUNT: cellKeys.length,
    ROW_COUNT: rowCount
  });
  execute('count-visits', 1, [sortedCellKeys, boxIndexStates, visitCounts]);
  expect(visitCounts.indexOf(999)).toBe(-1);
  expect([...visitCounts.slice(cellKeys.length)]).toEqual([
    ...Array.from(boxIndexStates, state => (state === 0x40000000 ? rowCount - 1 : 0)),
    0
  ]);
  const visitOffsets = scan(visitCounts);
  expect(visitOffsets.at(-1)).toBeGreaterThan(0);
  const visitBindings = [visitOffsets, sortedCellEntries, boxIndexStates, boxes, owners];
  const pairCounts = new Uint32Array(rowCount + 1);
  execute('count-pairs', 1, [...visitBindings, pairCounts]);
  const fullGraph = getConflictGraphOnCPU(candidates, rowCount ** 2);
  const expectedPairCounts = new Uint32Array(rowCount + 1);
  for (const left of fullGraph.leftRows) expectedPairCounts[left]++;
  expect(pairCounts).toEqual(expectedPairCounts);
  const pairOffsets = scan(pairCounts);

  const retention = new Uint32Array(3);
  const partialFlags = new Uint32Array(rowCount + 1);
  const cursors = new Uint32Array(rowCount);
  execute('find-retained-left', 1, [pairOffsets, retention]);
  execute('rank-partial-row', 1, [
    retention,
    boxIndexStates,
    boxes,
    owners,
    pairOffsets,
    partialFlags,
    cursors
  ]);
  execute('find-retained-right', 1, [scan(partialFlags), retention]);

  const directedKeys = new Uint32Array(2 * maximumPairs).fill(0xffffffff);
  execute('emit-directed-edges', 1, [...visitBindings, retention, cursors, directedKeys]);
  const sortedDirectedKeys = directedKeys.sort();
  const count = new Uint32Array(1);
  const requiredCount = new Uint32Array(1);
  const overflow = new Uint32Array(1);
  const complete = new Uint32Array(1);
  execute('publish-status', 1, [
    pairOffsets,
    parameters,
    invalidCount,
    count,
    requiredCount,
    overflow,
    complete
  ]);
  const offsets = new Uint32Array(rowCount + 1);
  const degrees = new Uint32Array(rowCount);
  execute('publish-offsets', 1, [sortedDirectedKeys, count, offsets, degrees]);
  const neighbors = new Uint32Array(2 * maximumPairs);
  const leftRows = new Uint32Array(maximumPairs);
  const rightRows = new Uint32Array(maximumPairs);
  execute('publish-edges', 1, [
    sortedDirectedKeys,
    count,
    pairOffsets,
    offsets,
    neighbors,
    leftRows,
    rightRows
  ]);
  expect({
    leftRows: [...leftRows],
    rightRows: [...rightRows],
    degrees: [...degrees],
    offsets: [...offsets],
    neighbors: [...neighbors],
    count: count[0],
    requiredCount: requiredCount[0],
    overflow: overflow[0],
    invalidCount: invalidCount[0],
    complete: complete[0]
  }).toEqual(getConflictGraphOnCPU(candidates, maximumPairs));

  function execute(
    name: string,
    workgroups: number,
    bindings: readonly (Uint32Array | Float32Array)[]
  ) {
    const identifier = `conflict-${name}`;
    // Adapt WGSL syntax the interpreter mishandles. A value preserves the effect of a void return.
    const source = kernels
      .get(identifier)!
      .replace(/^\s*_ = [^;]+;$/gm, '')
      .replace(/@workgroup_size\((\d+)\)/g, '@workgroup_size($1, 1, 1)')
      .replace(/(fn main\([\s\S]*?\n\)) \{/, '$1 -> u32 {')
      .replace(/\breturn;/g, 'return 0u;');
    try {
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        'main',
        workgroups,
        {0: Object.fromEntries(bindings.map((binding, index) => [index, binding]))},
        {constants: kernels.constantsById.get(identifier)}
      );
    } catch (error) {
      throw new Error(`Interpreting ${identifier} failed`, {cause: error});
    }
  }

  function scan(input: Uint32Array) {
    let total = 0;
    return input.map(value => {
      const exclusive = total;
      total += value;
      return exclusive;
    });
  }
});
