// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUSplatSemanticComponents,
  type GPUSplatSemanticComponentsProps
} from '../../../src/splat-analysis/feature-lifting/semantic-components/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {MISSING_COMPONENT} from './splat-semantic-components-reference';
import {
  COMPLETE_SEAM_COUNT,
  SEMANTIC_SEAM_PAGES,
  SEMANTIC_SEAM_PAIRS,
  computeSplatSemanticSeamsReference
} from './splat-semantic-seams-reference';

function makeFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const integer = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const float = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const pages = [1, 2].map((length, pageIndex) => ({
    input: {labels: integer(`labels-${pageIndex}`, length)},
    neighbors: {
      capacity: 2,
      counts: integer(`counts-${pageIndex}`, length),
      indices: integer(`indices-${pageIndex}`, 2 * length)
    },
    globalRowIds: integer(`global-ids-${pageIndex}`, length)
  }));
  const seams = {
    leftIds: integer('left-ids', 2),
    rightIds: integer('right-ids', 2),
    status: {count: integer('live-seams', 1), complete: integer('seam-complete', 1)}
  };
  const output = {
    componentIds: integer('component-ids', 3),
    componentSizes: integer('component-sizes', 3),
    status: {
      componentCount: integer('component-count', 1),
      candidateOverflow: integer('candidate-overflow', 1),
      inputIncomplete: integer('input-incomplete', 1),
      complete: integer('complete', 1),
      iterationCount: integer('iteration-count', 1),
      converged: integer('converged', 1),
      iterationLimitReached: integer('iteration-limit-reached', 1)
    }
  };
  const props = {mode: 'labels', pages, seams, output} satisfies GPUSplatSemanticComponentsProps;
  return {graph, props, integer, float};
}

function expectRefusal(props: unknown, message: string) {
  expect(() => new GPUSplatSemanticComponents(props as GPUSplatSemanticComponentsProps)).toThrow(
    `gpu-splat-semantic-components ${message}`
  );
}

it('matches hand-counted components across pages and an incomplete seam prefix', () => {
  const missing = MISSING_COMPONENT;
  const options = {mode: 'labels', liveCount: COMPLETE_SEAM_COUNT, seamComplete: 1} as const;
  expect(
    computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, options)
  ).toEqual({
    componentIds: [5, 5, missing, 5, 5, 55, 5, missing, 0xfffffffe],
    componentSizes: [5, 5, 0, 5, 5, 1, 5, 0, 1],
    componentCount: 3,
    candidateOverflow: 0,
    inputIncomplete: 0,
    complete: 1
  });
  expect(
    computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, {
      ...options,
      liveCount: COMPLETE_SEAM_COUNT - 1,
      seamComplete: 0
    })
  ).toEqual({
    componentIds: [10, 10, missing, 10, 10, 55, 5, missing, 0xfffffffe],
    componentSizes: [4, 4, 0, 4, 4, 1, 1, 0, 1],
    componentCount: 4,
    candidateOverflow: 0,
    inputIncomplete: 1,
    complete: 0
  });
  expect(
    computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, {
      ...options,
      mode: 'scores'
    })
  ).toEqual({
    componentIds: [5, 5, missing, 5, missing, 5, 5, missing, 0xfffffffe],
    componentSizes: [5, 5, 0, 5, 0, 5, 5, 0, 1],
    componentCount: 2,
    candidateOverflow: 0,
    inputIncomplete: 0,
    complete: 1
  });
});

it('separates invalid global identities from invalid endpoints and reported seam loss', () => {
  const pages = SEMANTIC_SEAM_PAGES.map((page, index) =>
    index === 2 ? {...page, ids: [70, 10, MISSING_COMPONENT]} : page
  );
  expect(
    computeSplatSemanticSeamsReference(pages, SEMANTIC_SEAM_PAIRS, {
      mode: 'labels',
      liveCount: COMPLETE_SEAM_COUNT
    })
  ).toEqual({
    componentIds: [
      900,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      MISSING_COMPONENT,
      10,
      MISSING_COMPONENT,
      5,
      MISSING_COMPONENT,
      0xfffffffe
    ],
    componentSizes: [1, 0, 0, 0, 1, 0, 1, 0, 1],
    componentCount: 4,
    candidateOverflow: 1,
    inputIncomplete: 1,
    complete: 0
  });
  expect(
    computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, SEMANTIC_SEAM_PAIRS, {
      mode: 'labels',
      liveCount: COMPLETE_SEAM_COUNT - 1,
      requiredCount: COMPLETE_SEAM_COUNT
    })
  ).toMatchObject({componentCount: 4, candidateOverflow: 1, inputIncomplete: 0, complete: 0});
  expect(
    computeSplatSemanticSeamsReference(SEMANTIC_SEAM_PAGES, [[70, 60]], {
      mode: 'labels',
      liveCount: 1,
      requiredCount: 0
    })
  ).toMatchObject({
    componentSizes: [4, 4, 0, 4, 4, 1, 1, 0, 1],
    componentCount: 4,
    candidateOverflow: 1,
    inputIncomplete: 0,
    complete: 0
  });
});

it('walks only stored local edges and retains all nine supplied seams', () => {
  const makePage = (ids: number[], neighbors: number[][]) => ({
    ids,
    neighbors,
    labels: ids.map(() => 1),
    scores: ids.map(() => 1),
    mask: ids.map(() => 1),
    validity: ids.map(() => 1),
    capacity: 1
  });
  const mode = 'labels' as const;
  expect(
    computeSplatSemanticSeamsReference([makePage([10, 20, 30], [[1, 2], [], []])], [], {mode})
  ).toEqual({
    componentIds: [10, 10, 30],
    componentSizes: [2, 2, 1],
    componentCount: 2,
    candidateOverflow: 1,
    inputIncomplete: 0,
    complete: 0
  });

  const endpointIds = [1, 2, 3, 4, 5, 6, 7, 8, 9];
  const pages = [
    makePage([12], [[]]),
    makePage(
      endpointIds,
      endpointIds.map(() => [])
    )
  ];
  const pairs = endpointIds.map(endpoint => [12, endpoint] as const);
  expect(computeSplatSemanticSeamsReference(pages, pairs, {mode})).toEqual({
    componentIds: Array(10).fill(1),
    componentSizes: Array(10).fill(10),
    componentCount: 1,
    candidateOverflow: 0,
    inputIncomplete: 0,
    complete: 1
  });
});

it('refuses malformed pages, endpoint views, seam status and aliasing at construction', () => {
  const {props, graph, integer, float} = makeFixture();
  const {pages, seams, output} = props;
  expectRefusal({...props, pages: null}, 'pages must be an array');
  expectRefusal({...props, pages: []}, 'pages.length must be an integer in [1, 256]');
  expectRefusal(
    {...props, pages: Array(257).fill(pages[0])},
    'pages.length must be an integer in [1, 256]'
  );
  expectRefusal({...props, pages: [null]}, 'pages[0] must be given as an object');
  expectRefusal({...props, pages: undefined}, 'seams requires pages');
  expectRefusal({...props, seams: undefined}, 'seams must be given as an object');
  expectRefusal(
    {...props, input: pages[0].input},
    'pages cannot be supplied with input, neighbors or mask'
  );
  expectRefusal(
    {...props, pages: [{...pages[0], globalRowIds: undefined}]},
    'pages[0].globalRowIds must be one packed view'
  );
  expectRefusal(
    {...props, pages: [{...pages[0], globalRowIds: float('float-ids', 1)}]},
    'pages[0].globalRowIds must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...props, pages: [{...pages[0], globalRowIds: integer('long-ids', 2)}]},
    'pages[0].globalRowIds must have 1 rows'
  );
  expectRefusal(
    {
      ...props,
      pages: [{...pages[0], neighbors: {...pages[0].neighbors, indices: seams.status.count}}]
    },
    'pages[0].neighbors.indices must have 2 rows'
  );
  expectRefusal(
    {...props, seams: {...seams, leftIds: float('wrong-left', 2)}},
    'seams.leftIds must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...props, seams: {...seams, leftIds: integer('too-many-seams', 65537)}},
    'seams.leftIds.length must be an integer in [0, 65536]'
  );
  expectRefusal(
    {...props, seams: {...seams, rightIds: float('wrong-right', 2)}},
    'seams.rightIds must be packed, uint32-aligned uint32'
  );
  expectRefusal(
    {...props, seams: {...seams, rightIds: seams.status.count}},
    'seams.rightIds must have 2 rows'
  );
  expectRefusal(
    {...props, seams: {...seams, status: null}},
    'seams.status must be given as an object'
  );
  expectRefusal(
    {...props, seams: {...seams, status: {complete: seams.leftIds}}},
    'seams.status.complete must have 1 rows'
  );
  expectRefusal(
    {...props, seams: {...seams, status: {approximation: seams.status.count}}},
    'seams.status.approximation is unsupported'
  );
  expectRefusal(
    {...props, output: {...output, status: {...output.status, complete: seams.status.complete}}},
    'outputs must not share buffers with inputs: output.status.complete conflicts with seams.status.complete'
  );
  const sharedWithIds = graph.createDataView(pages[0].globalRowIds.buffer, {
    format: 'uint32',
    length: 1
  });
  expectRefusal(
    {...props, output: {...output, status: {...output.status, complete: sharedWithIds}}},
    'outputs must not share buffers with inputs: output.status.complete conflicts with pages[0].globalRowIds'
  );
});

it('keeps the contributor ID and complete field path in paged validation errors', () => {
  const {props, float} = makeFixture();
  const [first, second] = props.pages;
  const wrongFormat = float('wrong-page-format', 2);
  const cases = [
    {
      page: {...second, input: {labels: wrongFormat}},
      path: 'pages[1].input.labels'
    },
    {
      page: {...second, neighbors: {...second.neighbors, counts: wrongFormat}},
      path: 'pages[1].neighbors.counts'
    }
  ];
  for (const {page, path} of cases) {
    expect(
      () =>
        new GPUSplatSemanticComponents({
          ...props,
          id: 'scene',
          pages: [first, page]
        } as unknown as GPUSplatSemanticComponentsProps)
    ).toThrow(
      expect.objectContaining({
        id: 'scene',
        contributor: 'GPUSplatSemanticComponents',
        code: 'VIEW_FORMAT',
        path,
        message: expect.stringContaining(`scene ${path} must be packed, uint32-aligned uint32`)
      })
    );
  }
});

it.each([
  0, 257
])('captures the validated page list before a seam getter changes its length to %d', alteredLength => {
  const {graph, props, integer} = makeFixture();
  const pages = [props.pages[0]];
  const output = {
    ...props.output,
    componentIds: integer('only-page-ids', 1),
    componentSizes: integer('only-page-sizes', 1)
  };
  const seams = {
    get leftIds() {
      pages.length = 0;
      pages.push(...Array.from({length: alteredLength}, () => props.pages[1]));
      return props.seams.leftIds;
    },
    rightIds: props.seams.rightIds
  };
  const components = new GPUSplatSemanticComponents({...props, pages, seams, output});
  expect(pages).toHaveLength(alteredLength);
  const nodes = components.getCommandNodes(graph);
  expect(nodes.filter(node => node.id.endsWith('-layout')).map(node => node.id)).toEqual([
    `${components.id}-page-0-layout`
  ]);
});

it('accepts a prototype getter for a supported seam status and refuses unsupported getters', () => {
  const {graph, props} = makeFixture();
  const count = props.seams.status.count;
  let reads = 0;
  class SeamStatus {
    get count() {
      reads++;
      return count;
    }
  }
  class UnsupportedSeamStatus extends SeamStatus {
    get approximation() {
      return count;
    }
  }
  const components = new GPUSplatSemanticComponents({
    ...props,
    seams: {...props.seams, status: new SeamStatus()}
  });
  const node = components.getCommandNodes(graph).find(node => node.id.endsWith('-resolve-seams'));
  expect(node?.resources?.some(use => 'buffer' in use && use.buffer === count)).toBe(true);
  expect(reads).toBe(1);
  expectRefusal(
    {...props, seams: {...props.seams, status: new UnsupportedSeamStatus()}},
    'seams.status.approximation is unsupported'
  );
});

it('refuses seam loss views that a later getter replaces or removes', () => {
  const {props, integer} = makeFixture();
  const initialOverflow = integer('initial-seam-overflow', 1);
  const replacementOverflow = integer('replacement-seam-overflow', 1);
  const {seams} = props;
  for (const [replacement, message] of [
    [replacementOverflow, 'changed'],
    [undefined, 'disappeared']
  ] as const) {
    const status: {complete: GraphDataView<'uint32'>; overflow?: GraphDataView<'uint32'>} = {
      overflow: initialOverflow,
      get complete() {
        if (replacement === undefined) delete status.overflow;
        else status.overflow = replacement;
        return seams.status.complete;
      }
    };
    expectRefusal(
      {...props, seams: {...seams, status}},
      `seams.status.overflow ${message} during capture`
    );
  }
});

it('preflights counted seam bindings before any allocation and allows retry on the same graph', () => {
  const {graph, props, integer} = makeFixture();
  const seams = {
    ...props.seams,
    leftIds: integer('single-left-id', 1),
    rightIds: integer('single-right-id', 1)
  };
  Object.defineProperty(graph.device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
  const counted = new GPUSplatSemanticComponents({...props, seams});
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  try {
    expect(() => counted.getCommandNodes(graph)).toThrow(
      'gpu-splat-semantic-components device.limits.maxStorageBuffersPerShaderStage must be at least 8'
    );
    expect(allocate).not.toHaveBeenCalled();
    const uncounted = new GPUSplatSemanticComponents({
      ...props,
      seams: {...seams, status: {complete: seams.status.complete}}
    });
    const resolver = uncounted
      .getCommandNodes(graph)
      .find(node => node.id.endsWith('-resolve-seams'));
    expect(uncounted.id).toBe(counted.id);
    expect(resolver?.resources).toHaveLength(7);
  } finally {
    allocate.mockRestore();
  }
});

it('bounds the total rows without allocating a scene or compiling kernels', () => {
  const {props, integer} = makeFixture();
  const length = 262145;
  const page = {
    input: {labels: integer('many-labels', length)},
    globalRowIds: integer('many-ids', length),
    neighbors: {
      capacity: 1,
      counts: integer('many-counts', length),
      indices: integer('many-indices', length)
    }
  };
  expectRefusal(
    {...props, pages: [page, page]},
    'pages total row count must be an integer in [0, 524288]'
  );
});

it('snapshots page and seam ports and bounds the declared GPU schedule', () => {
  const {graph, props, integer} = makeFixture();
  const originalIds = props.pages[0].globalRowIds;
  const originalRight = props.seams.rightIds;
  const originalCount = props.seams.status.count;
  const components = new GPUSplatSemanticComponents({...props, maximumIterations: 3});
  props.pages[0].globalRowIds = integer('replaced-ids', originalIds.length);
  props.pages[1].neighbors.capacity = 64;
  props.pages.reverse();
  props.seams.rightIds = integer('replaced-endpoints', originalRight.length);
  props.seams.status.count = integer('replaced-live-count', originalCount.length);

  const nodes = components.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(components.estimatedCommandNodeCount);
  const binds = (suffix: string, view: GraphDataView) =>
    nodes
      .find(node => node.id === `${components.id}-${suffix}`)
      ?.resources?.some(use => 'buffer' in use && use.buffer === view);
  expect(binds('page-0-layout', originalIds)).toBe(true);
  expect(binds('resolve-seams', originalRight)).toBe(true);
  expect(binds('resolve-seams', originalCount)).toBe(true);
  expect(binds('seam-status', originalCount)).toBe(true);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get(`${components.id}-page-1-layout`)).toContain('2u + index * 2u');
  expect(sources.get(`${components.id}-page-1-semantic-edges`)).toContain('other + 1u');
  expect(sources.get(`${components.id}-seam-offsets`)).toContain('6u + 2u * index');
  expect(sources.get(`${components.id}-resolve-seams`)).toContain(
    'index >= pairCount[pairCountOffset]'
  );
  expect(sources.get(`${components.id}-admit-seams`)).toContain('membershipOffset + 3u + index');
  expect(sources.get(`${components.id}-count-members`)).toContain('atomicMin(&minimumIds');
  const hookingNodes = nodes.filter(node => node.id.endsWith('-hook'));
  expect(hookingNodes).toHaveLength(3);
  for (const node of hookingNodes) {
    expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  }
});

it('bounds the schedule with the full row, seam and round budgets', () => {
  const {graph, props, integer} = makeFixture();
  const length = 524288;
  const page = {
    input: {labels: integer('limit-labels', length)},
    globalRowIds: integer('limit-ids', length),
    neighbors: {
      capacity: 1,
      counts: integer('limit-counts', length),
      indices: integer('limit-indices', length)
    }
  };
  const components = new GPUSplatSemanticComponents({
    ...props,
    pages: [page],
    seams: {
      leftIds: integer('limit-left-ids', 65536),
      rightIds: integer('limit-right-ids', 65536)
    },
    maximumIterations: 64,
    output: {
      ...props.output,
      componentIds: integer('limit-component-ids', length),
      componentSizes: integer('limit-component-sizes', length)
    }
  });
  expect(components.getCommandNodes(graph).length).toBeLessThanOrEqual(
    components.estimatedCommandNodeCount
  );
});
