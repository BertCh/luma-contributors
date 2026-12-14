// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSplatFeatureLifting,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT,
  getGPUSplatFeatureLiftingParameterValues,
  type GPUSplatFeatureLiftingProps
} from '../../../src/splat-analysis/feature-lifting/index';
import {
  getSplatTileLayout,
  type GPUSplatFramePort
} from '../../../src/splat-analysis/operations/splat-frame-port';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE
} from '../../../src/splat-analysis/operations/splat-limits';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeSplatFeatureLiftingReference} from './splat-feature-lifting-reference';

function makeFixture(rowCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const makeFrame = (name: string, width = 2, height = 1, tileSize = 1): GPUSplatFramePort => ({
    cameraKind: 'orthographic',
    width,
    height,
    tileSize,
    rowCount,
    cameraParameters: floatView(`${name}-camera`, GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    records: floatView(`${name}-records`, rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: integerView(
      `${name}-offsets`,
      getSplatTileLayout(width, height, tileSize).tileCount + 1
    ),
    sceneRows: integerView(`${name}-rows`, rowCount),
    status: {
      count: integerView(`${name}-count`, 1),
      requiredCount: integerView(`${name}-required`, 1),
      overflow: integerView(`${name}-overflow`, 1),
      precisionCullCount: integerView(`${name}-precision`, 1)
    }
  });
  const frame = makeFrame('frame');
  const view = {
    frame,
    values: floatView('features', 4),
    validity: integerView('pixel-validity', 2),
    status: {complete: integerView('image-complete', 1)}
  };
  const props = {
    mode: 'feature',
    views: [view],
    featureCount: 2,
    query: floatView('query', 2),
    maximumTileSplats: 1,
    output: {
      mean: floatView('mean', rowCount * 2),
      weightSum: floatView('weights', rowCount),
      scores: floatView('scores', rowCount),
      labels: integerView('labels', rowCount),
      validity: integerView('validity', rowCount),
      status: {
        candidateOverflow: integerView('candidate-overflow', 1),
        precisionCullCount: integerView('precision-culls', 1),
        inputIncomplete: integerView('input-incomplete', 1),
        complete: integerView('complete', 1)
      }
    }
  } satisfies GPUSplatFeatureLiftingProps;
  return {graph, props, view, frame, makeFrame, floatView, integerView};
}

function expectRefusal(props: unknown, message: string) {
  expect(() => new GPUSplatFeatureLifting(props as GPUSplatFeatureLiftingProps)).toThrow(
    `gpu-splat-feature-lifting ${message}`
  );
}

it('validates the mode, batch, frame grid and bounded accumulations before graph declaration', () => {
  const {props, view, frame, makeFrame, floatView} = makeFixture();
  expectRefusal({...props, mode: 'unknown'}, "mode must be 'feature' or 'mask'");
  expectRefusal({...props, views: null}, 'views must be an array');
  expectRefusal({...props, views: []}, 'views count must be an integer in [1, 64]');
  expectRefusal(
    {...props, views: Array(GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT + 1).fill(view)},
    'views count must be an integer in [1, 64]'
  );
  expectRefusal({...props, views: [null]}, 'views[0] must be given');
  expectRefusal({...props, views: [{...view, frame: undefined}]}, 'views[0].frame must be given');
  expectRefusal(
    {...props, maximumTileSplats: 65537},
    'maximumTileSplats must be an integer in [1, 65536]'
  );
  expectRefusal(
    {...props, featureCount: GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT + 1},
    'featureCount must be an integer in [1, 1024]'
  );
  expectRefusal(
    {...props, views: [{...view, frame: {...frame, width: 8193}}]},
    'width must be an integer in [1, 8192]'
  );
  expectRefusal(
    {...props, views: [{...view, frame: {...frame, height: 0}}]},
    'height must be an integer in [1, 8192]'
  );
  expectRefusal(
    {...props, views: [{...view, frame: {...frame, tileSize: 65}}]},
    'frame.tileSize must be an integer in [1, 64]'
  );
  expectRefusal(
    {...props, views: [{...view, frame: {...frame, rowCount: 4194305}}]},
    'views[0].frame.rowCount must be an integer in [0, 4194304]'
  );
  expectRefusal(
    {...props, views: [{...view, frame: {...frame, cameraKind: 'slice'}}]},
    "views[0].frame.cameraKind must be 'perspective' or 'orthographic'"
  );
  expectRefusal(
    {
      ...props,
      views: [view, {...view, frame: {...frame, rowCount: 1, records: floatView('one-row', 8)}}]
    },
    'views[1].frame.rowCount must match views[0] (2)'
  );

  // Oversize cases only reserve graph metadata. No device allocation or kernel declaration occurs.
  const wideFrame = makeFrame('large', 8192, 8192, 64);
  expectRefusal(
    {
      ...props,
      featureCount: 64,
      query: floatView('wide-query', 64),
      views: [{...view, frame: wideFrame}]
    },
    'views[0].values word count'
  );
  expectRefusal(
    {
      ...props,
      mode: 'mask',
      featureCount: undefined,
      query: undefined,
      views: Array(64).fill({
        frame: wideFrame,
        values: floatView('large-logits', 8192 * 8192)
      })
    },
    'sum of view width * height must be an integer in [1, 4294967295]'
  );
  const manyRows = {...frame, rowCount: 2000000, records: floatView('many-records', 16000000)};
  expectRefusal(
    {
      ...props,
      featureCount: 1024,
      query: floatView('large-query', 1024),
      views: [{...view, frame: manyRows, values: floatView('wide-features', 2048)}]
    },
    'accumulation scratch word count'
  );
});

it('refuses incompatible packed inputs, invalid certificates, outputs and aliases', () => {
  const {props, view, floatView, integerView} = makeFixture();
  const {output} = props;
  expectRefusal({...props, query: undefined}, 'query must be a packed float32 feature vector');
  expectRefusal({...props, query: integerView('integer-query', 2)}, 'query must be packed');
  expectRefusal({...props, query: floatView('short-query', 1)}, 'query must have 2 rows');
  expectRefusal({...props, mode: 'mask'}, "query requires mode 'feature'");
  expectRefusal({...props, mode: 'mask', query: undefined}, "featureCount requires mode 'feature'");
  expectRefusal(
    {...props, parameters: integerView('integer-parameters', 4)},
    'parameters must be packed'
  );
  expectRefusal(
    {...props, parameters: floatView('short-parameters', 3)},
    'parameters must have 4 rows'
  );
  expectRefusal(
    {...props, views: [{...view, values: integerView('integer-image', 4)}]},
    'views[0].values must be packed'
  );
  expectRefusal(
    {...props, views: [{...view, values: floatView('short-image', 2)}]},
    'views[0].values must have 4 rows'
  );
  expectRefusal(
    {...props, views: [{...view, validity: floatView('float-validity', 2)}]},
    'views[0].validity must be packed'
  );
  expectRefusal(
    {...props, views: [{...view, validity: integerView('short-validity', 1)}]},
    'views[0].validity must have 2 rows'
  );
  expectRefusal(
    {...props, views: [{...view, status: {}}]},
    'views[0].status.complete must be given'
  );
  expectRefusal(
    {...props, views: [{...view, status: {complete: integerView('long-certificate', 2)}}]},
    'views[0].status.complete must have 1 rows'
  );
  expectRefusal(
    {
      ...props,
      views: [{...view, status: {...view.status, candidateOverflow: integerView('image-loss', 1)}}]
    },
    'views[0].status.candidateOverflow is unsupported'
  );
  expectRefusal({...props, output: undefined}, 'output must be given');
  expectRefusal(
    {...props, output: {...output, status: undefined}},
    'output.status must be given as an object'
  );
  expectRefusal(
    {
      ...props,
      output: {...output, status: {...output.status, overflow: integerView('overflow', 1)}}
    },
    'output.status.overflow has no writer'
  );
  expectRefusal(
    {
      ...props,
      output: {...output, status: {...output.status, complete: integerView('long-status', 2)}}
    },
    'output.status.complete must have 1 rows'
  );
  expectRefusal(
    {...props, output: {...output, mean: undefined}},
    'output.mean must be a packed float32 feature matrix'
  );
  expectRefusal(
    {...props, output: {...output, mean: floatView('short-mean', 2)}},
    'output.mean must have 4 rows'
  );
  expectRefusal(
    {
      ...props,
      mode: 'mask',
      query: undefined,
      featureCount: undefined,
      views: [{...view, values: view.validity}]
    },
    "output.mean requires mode 'feature'"
  );
  expectRefusal(
    {...props, output: {...output, labels: integerView('short-labels', 1)}},
    'output.labels must have 2 rows'
  );
  expectRefusal(
    {...props, output: {...output, scores: props.query}},
    'outputs must not share buffers with inputs: output.scores conflicts with query'
  );
  expectRefusal(
    {...props, output: {...output, validity: output.labels}},
    'output.validity must use a different buffer from output.labels'
  );
});

it('packs replayable cutoffs and rejects thresholds outside their defined ranges', () => {
  expect(
    Array.from(
      getGPUSplatFeatureLiftingParameterValues({
        minimumAlpha: 0.25,
        minimumSimilarity: -0.5,
        minimumMaskVote: 1,
        maskLogitThreshold: -2
      })
    )
  ).toEqual([0.25, -0.5, 1, -2]);
  for (const [name, value] of [
    ['minimumAlpha', -1],
    ['minimumSimilarity', 2],
    ['minimumMaskVote', -0.1],
    ['maskLogitThreshold', Infinity],
    ['maskLogitThreshold', Number.MAX_VALUE]
  ] as const) {
    expect(() => getGPUSplatFeatureLiftingParameterValues({[name]: value})).toThrow(
      `gpu-splat-feature-lifting ${name} must be`
    );
  }
});

function getBoundViews(nodes: readonly GPUCommandNode[], id: string) {
  const node = nodes.find(candidate => candidate.id === id);
  expect(node).toBeDefined();
  return (
    node?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : [])) ?? []
  );
}

it('snapshots nested ports and uses bounded compositor, fixed-point and publication shaders', () => {
  const {graph, props, view, frame, floatView, integerView} = makeFixture();
  const originalValues = view.values;
  const originalComplete = props.output.status.complete;
  const contributor = new GPUSplatFeatureLifting(props);
  view.values = floatView('unvalidated', 1);
  props.featureCount = 3;
  frame.rowCount = 0;
  props.views.length = 0;
  props.output.status.complete = integerView('replacement-complete', 1);

  const nodes = contributor.getCommandNodes(graph);
  const compositeViews = getBoundViews(nodes, 'gpu-splat-feature-lifting-view-0-composite');
  expect(compositeViews).toContain(originalValues);
  expect(compositeViews).not.toContain(view.values);
  const statusViews = getBoundViews(nodes, 'gpu-splat-feature-lifting-publish-status');
  expect(statusViews).toContain(originalComplete);
  expect(statusViews).not.toContain(props.output.status.complete);
  const sources = getParsedKernelSources(nodes);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(sources.get('gpu-splat-feature-lifting-view-0-composite')).toContain('row * 3u');
  expect(sources.get('gpu-splat-feature-lifting-view-0-composite')).toContain(
    'quantizeFixedPoint(weight,'
  );
  expect(sources.get('gpu-splat-feature-lifting-view-0-composite')).toContain(
    'readImageComplete(0u) != 1u'
  );
  expect(sources.get('gpu-splat-feature-lifting-view-0-composite')).toContain(
    'min(listedCount, 1u)'
  );
  expect(sources.get('gpu-splat-feature-lifting-publish-rows')).toContain('index * 2u');
  expect(sources.get('gpu-splat-feature-lifting-publish-rows')).toContain('score >= parameters');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('captures one frame status map once and uses the same precision view in both walks', () => {
  const {graph, props, view, frame, integerView} = makeFixture();
  const originalCull = frame.status.precisionCullCount;
  const replacementCull = integerView('replacement-cull', 1);
  let getterCount = 0;
  Object.defineProperty(frame.status, 'precisionCullCount', {
    get() {
      getterCount++;
      return getterCount === 1 ? originalCull : replacementCull;
    }
  });
  const contributor = new GPUSplatFeatureLifting({...props, views: [view, {...view}]});
  const nodes = contributor.getCommandNodes(graph);
  expect(getterCount).toBe(1);
  for (const viewIndex of [0, 1]) {
    const resetViews = getBoundViews(
      nodes,
      `gpu-splat-feature-lifting-view-${viewIndex}-reset-overflow`
    );
    expect(resetViews).toContain(originalCull);
    expect(resetViews).not.toContain(replacementCull);
  }
});

it('names malformed object ports and the custom contributor ID', () => {
  const {props, view} = makeFixture();
  for (const [fields, path] of [
    [{views: [42]}, 'views[0]'],
    [{views: [{...view, frame: 42}]}, 'views[0].frame'],
    [{output: 42}, 'output']
  ] as const) {
    const malformed = {
      ...props,
      ...fields,
      id: 'custom-lifting'
    } as unknown as GPUSplatFeatureLiftingProps;
    expect(() => new GPUSplatFeatureLifting(malformed)).toThrow(
      `custom-lifting ${path} must be given as an object`
    );
  }
});

it('publishes status even with zero Gaussian rows', () => {
  const {graph, props} = makeFixture(0);
  const contributor = new GPUSplatFeatureLifting(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toContain('gpu-splat-feature-lifting-publish-status');
  expect(nodes.map(node => node.id)).not.toContain('gpu-splat-feature-lifting-view-0-composite');
  expect(nodes.map(node => node.id)).not.toContain('gpu-splat-feature-lifting-publish-rows');
});

it('preflights graph membership and the single accumulation binding', () => {
  const {graph, props, view, floatView} = makeFixture(12000);
  const contributor = new GPUSplatFeatureLifting({
    ...props,
    featureCount: 1024,
    query: floatView('wide-query', 1024),
    views: [{...view, values: floatView('wide-features', 2048)}],
    output: {...props.output, mean: floatView('wide-mean', 12000 * 1024)}
  });
  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(foreignGraph)).toThrow(
    'gpu-splat-feature-lifting views must belong to the target graph'
  );
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    'gpu-splat-feature-lifting accumulation scratch needs 147600004 bytes in one binding'
  );
});

it('rounds logit and classification cutoffs to their encoded float32 values', () => {
  const pixel = {contributions: [{row: 0, weight: 0.5}]};
  const votes = computeSplatFeatureLiftingReference(
    1,
    [{pixels: [pixel, pixel], values: Float32Array.of(0.5, 1)}],
    {mode: 'mask', logitThreshold: 0.49999999, minimumMaskVote: 0.50000001}
  );
  expect(votes.scores).toEqual([0.5]);
  expect(votes.labels).toEqual([1]);
});

it('matches hand-derived signed feature means, occlusion and weighted mask votes', () => {
  const forward = [
    {
      contributions: [
        {row: 0, weight: 0.75},
        {row: 1, weight: 0.125}
      ]
    }
  ];
  const backward = [
    {
      contributions: [
        {row: 1, weight: 0.5},
        {row: 0, weight: 0.375}
      ]
    }
  ];
  const features = computeSplatFeatureLiftingReference(
    3,
    [
      {pixels: forward, values: Float32Array.of(2, -2)},
      {pixels: backward, values: Float32Array.of(-1, 2)}
    ],
    {mode: 'feature', query: Float32Array.of(1, 0), minimumSimilarity: 0}
  );
  expect(features.weightSum).toEqual([1.125, 0.625, 0]);
  expect(features.mean).toEqual([1, -2 / 3, -0.4, 1.2, NaN, NaN]);
  expect(features.scores[0]).toBeCloseTo(3 / Math.sqrt(13), 12);
  expect(features.scores[1]).toBeCloseTo(-1 / Math.sqrt(10), 12);
  expect(features.labels).toEqual([1, 0, 0xffffffff]);
  expect(features.validity).toEqual([1, 1, 0]);

  const votes = computeSplatFeatureLiftingReference(
    3,
    [
      {pixels: forward, values: Float32Array.of(0)},
      {pixels: backward, values: Uint32Array.of(2)}
    ],
    {mode: 'mask', logitThreshold: 0, minimumMaskVote: 0.8}
  );
  expect(votes.scores).toEqual([1 / 3, 0.8, NaN]);
  expect(votes.labels).toEqual([0, 1, 0xffffffff]);
});

it('keeps a defined zero mean but excludes unqualified image pixels', () => {
  const pixels = Array.from({length: 5}, () => ({contributions: [{row: 0, weight: 0.5}]}));
  const result = computeSplatFeatureLiftingReference(
    1,
    [
      {
        pixels,
        values: Float32Array.of(1, -1, NaN, 65537, 7),
        validity: Uint32Array.of(1, 1, 1, 1, 0)
      },
      {pixels: pixels.slice(0, 1), values: Float32Array.of(10), complete: 0}
    ],
    {mode: 'feature', query: Float32Array.of(1), minimumSimilarity: 0}
  );
  expect(result).toEqual({
    weightSum: [1],
    mean: [0],
    scores: [NaN],
    labels: [0xffffffff],
    validity: [0]
  });
});
