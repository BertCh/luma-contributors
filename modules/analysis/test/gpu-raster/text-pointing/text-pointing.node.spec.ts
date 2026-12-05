// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUTextPointing,
  getGPUTextPointingMolmoPoint,
  getGPUTextPointingParameterValues,
  getGPUTextPointingPatchTransformValues,
  packGPUTextPointingPhraseProposals,
  type GPUTextPointingProps
} from '../../../src/raster-analysis/text-pointing/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computePointingOnCPU,
  createCroppedPatchScene,
  createDINOv2PointingScene,
  createNarrowBoxScene,
  createPatchEdgeScene,
  createPhrasePointingScene,
  createPixelCentreScene,
  createTinyCLIPPointingScene,
  fillPointingMaskWithHole
} from './text-pointing-oracle';

function createNodeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const scalar = (name: string) => view(name, 'uint32', 1);
  const textQuery = {
    kind: 'tinyclip',
    embeddingWidth: 2,
    text: {embedding: view('text', 'float32', 2), status: {complete: scalar('text-complete')}},
    imageEmbeddings: view('image', 'float32', 12),
    imageComplete: view('image-complete', 'uint32', 6)
  } as const;
  const exemplarQuery = {
    kind: 'dinov2',
    embeddingWidth: 2,
    patchColumns: 3,
    patchRows: 2,
    features: {
      patchEmbeddings: view('patches', 'float32', 12),
      patchValidity: view('patch-validity', 'uint32', 6),
      status: {complete: scalar('features-complete')}
    },
    exemplarEmbedding: view('exemplar', 'float32', 2),
    exemplarComplete: scalar('exemplar-complete')
  } as const;
  const props: GPUTextPointingProps = {
    width: 12,
    height: 7,
    detections: {
      pixelBoxes: view('pixel-boxes', 'float32x4', 6),
      status: {
        count: scalar('detector-count'),
        requiredCount: scalar('detector-required-count'),
        complete: scalar('detector-complete'),
        overflow: scalar('detector-overflow'),
        candidateOverflow: scalar('detector-candidate-overflow'),
        invalidCount: scalar('detector-invalid-count')
      }
    },
    query: textQuery,
    masks: [
      {mask: view('logits', 'float32', 84), complete: scalar('mask-complete')},
      {mask: view('binary', 'uint32', 84)}
    ],
    parameters: view('parameters', 'float32', 6),
    output: {
      points: view('points', 'float32x4', 3),
      pixelPoints: view('pixel-points', 'float32x2', 3),
      confidence: view('confidence', 'float32', 3),
      instance: view('instance', 'uint32', 3),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        invalidCount: scalar('invalid-count'),
        complete: scalar('complete')
      }
    }
  };
  return {device, graph, view, props, textQuery, exemplarQuery};
}

it('rejects malformed shapes, unsupported status destinations, and overlapping writable ranges', () => {
  const {device, view, props, textQuery, exemplarQuery} = createNodeFixture();
  try {
    const badCount = view('bad-count', 'uint32', 2);
    const shortMask = view('short-mask', 'uint32', 83);
    const wrongBoxes = view('wrong-boxes', 'float32', 6);
    const malformed = (overrides: Record<string, unknown>) =>
      overrides as Partial<GPUTextPointingProps>;
    const cases: readonly [Partial<GPUTextPointingProps>, RegExp][] = [
      [{width: 0}, /^text-pointing width must be an integer/],
      [{height: 16385}, /^text-pointing height must be an integer/],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'}},
        /^text-pointing units meters are not supported/
      ],
      [malformed({detections: null}), /^text-pointing detections must supply pixelBoxes/],
      [
        {
          detections: {
            pixelBoxes: wrongBoxes as unknown as GPUTextPointingProps['detections']['pixelBoxes']
          }
        },
        /^text-pointing detections.pixelBoxes must be packed/
      ],
      [
        {detections: {...props.detections, pixelBoxes: view('too-many-boxes', 'float32x4', 301)}},
        /^text-pointing detections.pixelBoxes.length must be an integer/
      ],
      [
        {detections: {...props.detections, status: {count: badCount}}},
        /^text-pointing detections.status.count must have 1 rows/
      ],
      [
        malformed({detections: {...props.detections, status: {converged: badCount}}}),
        /^text-pointing detections.status.converged must be one of/
      ],
      [malformed({query: {kind: 'unsupported'}}), /^text-pointing query.kind must be/],
      [
        {query: {...textQuery, embeddingWidth: 513}},
        /^text-pointing query.embeddingWidth must be an integer/
      ],
      [malformed({query: {...textQuery, text: null}}), /^text-pointing query.text must supply/],
      [
        malformed({query: {...textQuery, text: {...textQuery.text, status: null}}}),
        /^text-pointing query.text.status must supply/
      ],
      [
        {query: {...textQuery, imageEmbeddings: view('short-embeddings', 'float32', 11)}},
        /^text-pointing query.imageEmbeddings must have 12 rows/
      ],
      [
        {query: {...textQuery, imageComplete: badCount}},
        /^text-pointing query.imageComplete must have 6 rows/
      ],
      [
        {query: {...textQuery, text: {...textQuery.text, status: {complete: badCount}}}},
        /^text-pointing query.text.status.complete must have 1 rows/
      ],
      [
        {query: {...exemplarQuery, patchColumns: 0}},
        /^text-pointing query.patchColumns must be an integer/
      ],
      [
        {query: {...exemplarQuery, patchColumns: 65, patchRows: 64}},
        /^text-pointing query.patchRows must be an integer/
      ],
      [
        malformed({query: {...exemplarQuery, features: null}}),
        /^text-pointing query.features must supply/
      ],
      [
        {query: {...exemplarQuery, exemplarComplete: badCount}},
        /^text-pointing query.exemplarComplete must have 1 rows/
      ],
      [
        {query: {...exemplarQuery, exemplarEmbedding: view('short-exemplar', 'float32', 1)}},
        /^text-pointing query.exemplarEmbedding must have 2 rows/
      ],
      [
        {query: {...exemplarQuery, features: {...exemplarQuery.features, patchValidity: badCount}}},
        /^text-pointing query.features.patchValidity must have 6 rows/
      ],
      [
        {
          query: {
            ...exemplarQuery,
            features: {...exemplarQuery.features, status: {complete: badCount}}
          }
        },
        /^text-pointing query.features.status.complete must have 1 rows/
      ],
      [
        {
          query: {
            ...exemplarQuery,
            patchTransform: {
              tensorSize: [12, 8],
              parameters: view('short-patch-transform', 'float32', 7)
            }
          }
        },
        /^text-pointing query.patchTransform.parameters must have 8 rows/
      ],
      [
        {query: {kind: 'phrase-selected', sourceRows: badCount}},
        /^text-pointing query.sourceRows must have 6 rows/
      ],
      [
        {parameters: view('short-parameters', 'float32', 5)},
        /^text-pointing parameters must have 6 rows/
      ],
      [malformed({masks: {}}), /^text-pointing masks must be an array/],
      [malformed({masks: [null]}), /^text-pointing masks\[0\] must supply a foreground plane/],
      [{masks: new Array<undefined>(7)}, /^text-pointing masks.length must be an integer/],
      [{masks: [{mask: shortMask}]}, /^text-pointing masks\[0\].mask must have 84 rows/],
      [
        {masks: [{mask: props.masks![0]!.mask, complete: badCount}]},
        /^text-pointing masks\[0\].complete must have 1 rows/
      ],
      [
        {output: {...props.output, confidence: view('short-confidence', 'float32', 2)}},
        /^text-pointing output.confidence must have 3 rows/
      ],
      [
        {output: {...props.output, pixelPoints: view('short-pixel-points', 'float32x2', 2)}},
        /^text-pointing output.pixelPoints must have 3 rows/
      ],
      [
        {output: {...props.output, instance: badCount}},
        /^text-pointing output.instance must have 3 rows/
      ],
      [
        malformed({output: {...props.output, status: null}}),
        /^text-pointing output.status must supply/
      ],
      [
        {output: {...props.output, status: {...props.output.status, count: badCount}}},
        /^text-pointing output.status.count must have 1 rows/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, count: textQuery.text.status.complete}
          }
        },
        /^text-pointing outputs must not share buffers with inputs: output.status.count/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, overflow: props.output.status.count}
          }
        },
        /^text-pointing output.status.count chunk 0 and output.status.overflow chunk 0 aligned binding/
      ],
      [
        {
          output: {
            ...props.output,
            status: Object.assign({}, props.output.status, {candidateOverflow: badCount})
          }
        },
        /^text-pointing .*candidateOverflow/
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPUTextPointing({...props, ...overrides})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('accepts partial detector status and rejects hidden unsupported loss evidence', () => {
  const {device, props, view} = createNodeFixture();
  try {
    const count = view('partial-count', 'uint32', 1);
    const loss = view('unresolved-count', 'uint32', 1);
    const partial = {count};
    expect(
      () =>
        new GPUTextPointing({
          ...props,
          detections: {...props.detections, status: partial}
        })
    ).not.toThrow();
    const status = {...props.detections.status, count};
    const hiddenLoss = Object.defineProperty({...status}, 'unresolvedCount', {value: loss});
    const inheritedLoss: typeof status = Object.assign(
      Object.create({unresolvedCount: loss}),
      status
    );
    for (const statusWithLoss of [hiddenLoss, inheritedLoss]) {
      expect(
        () =>
          new GPUTextPointing({
            ...props,
            detections: {...props.detections, status: statusWithLoss}
          })
      ).toThrow(/^text-pointing detections.status.unresolvedCount must be one of/);
    }
  } finally {
    device.destroy();
  }
});

it('declares disjoint status slots in one buffer and only binds destinations used by the route', () => {
  const {device, graph, props, view} = createNodeFixture();
  try {
    const statusStorage = view('shared-status', 'uint32', 65);
    const count = graph.createDataView(statusStorage.buffer, {format: 'uint32', length: 1});
    const requiredCount = graph.createDataView(statusStorage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const status = {...props.output.status, count, requiredCount};
    const pointing = new GPUTextPointing({...props, output: {...props.output, status}});
    expect(pointing.getCommandNodes(graph).length).toBeGreaterThan(0);

    const emptyPoints = graph.createDataView(view('point-prefix', 'float32x4', 1).buffer, {
      format: 'float32x4',
      length: 0,
      byteOffset: 16
    });
    const output = {
      points: emptyPoints,
      confidence: view('empty-confidence', 'float32', 0),
      instance: view('empty-instance', 'uint32', 0),
      status
    };
    const empty = new GPUTextPointing({...props, id: 'empty', output});
    expect(empty.getCommandNodes(graph).length).toBeGreaterThan(0);

    const foreignGraph = new GPUCommandGraph(device);
    const foreignInstance = createTransientView(foreignGraph, 'empty-instance', 'uint32', 0);
    const wrongGraph = new GPUTextPointing({
      ...props,
      output: {...output, instance: foreignInstance}
    });
    expect(() => wrongGraph.getCommandNodes(graph)).toThrow(/^text-pointing views must belong/);
  } finally {
    device.destroy();
  }
});

it('caps distance transform workloads and validates every packed calibration word', () => {
  const {device, view, props, textQuery} = createNodeFixture();
  try {
    const mask = {mask: view('large-mask', 'uint32', 1024 * 1024)};
    const boxes = view('many-mask-boxes', 'float32x4', 9);
    const query = {
      ...textQuery,
      imageEmbeddings: view('many-mask-embeddings', 'float32', 18),
      imageComplete: view('many-mask-complete', 'uint32', 9)
    };
    const large = {...props, width: 1024, height: 1024, detections: {pixelBoxes: boxes}, query};
    expect(
      () => new GPUTextPointing({...large, masks: Array.from({length: 9}, () => mask)})
    ).toThrow(/^text-pointing masks supplied count must be an integer/);
    expect(
      () => new GPUTextPointing({...large, masks: Array.from({length: 4}, () => mask)})
    ).toThrow(/^text-pointing masks padded cell count must be an integer/);
    expect(
      () =>
        new GPUTextPointing({
          ...large,
          width: 1025,
          masks: [{mask: view('wide-mask', 'uint32', 1025 * 1024)}]
        })
    ).toThrow(/^text-pointing width with masks must be an integer/);
  } finally {
    device.destroy();
  }

  const parameters = createTinyCLIPPointingScene().parameters;
  expect(Array.from(getGPUTextPointingParameterValues(parameters))).toEqual([
    Math.fround(0.6),
    Math.fround(0.6),
    2,
    0.5,
    0,
    0.5
  ]);
  for (const [name, value] of [
    ['minimumSimilarity', -2],
    ['intersectionOverUnionThreshold', 1.5],
    ['confidenceMidpoint', Infinity],
    ['confidenceScale', 0]
  ] as const) {
    expect(() => getGPUTextPointingParameterValues({...parameters, [name]: value})).toThrow(
      new RegExp(`^text-pointing ${name} must be a finite number in`)
    );
  }
});

it('snapshots view maps and declares bounded WGSL for both score routes and exact masks', () => {
  const {device, graph, props, exemplarQuery} = createNodeFixture();
  try {
    const output = props.output;
    const textPointing = new GPUTextPointing(props);
    const exemplarPointing = new GPUTextPointing({
      ...props,
      id: 'exemplar-pointing',
      query: exemplarQuery,
      masks: undefined
    });
    props.width = 88;
    props.output = {...output, points: props.detections.pixelBoxes};
    expect(textPointing.output.points).toBe(output.points);
    expect(textPointing.output.confidence).toBe(output.confidence);
    expect(textPointing.output.status.count).toBe(output.status.count);
    expect(textPointing.output.coordinateConvention).toBe('pixel-centre');
    const textNodes = textPointing.getCommandNodes(graph);
    const exemplarNodes = exemplarPointing.getCommandNodes(graph);
    expect(textNodes.length).toBeLessThanOrEqual(textPointing.estimatedCommandNodeCount);
    expect(exemplarNodes.length).toBeLessThanOrEqual(exemplarPointing.estimatedCommandNodeCount);
    const sources = getGPUCommandNodeKernelSources([...textNodes, ...exemplarNodes]);
    const pointingSources = sources.filter(source => source.operation === 'text-pointing');
    expect(pointingSources.length).toBeGreaterThan(10);
    const combined = pointingSources.map(source => source.source).join('\n');
    expect(combined).toContain('pixelCentreToEdge(x) / 12.0');
    expect(combined).not.toContain('pixelCentreToEdge(x) / 88.0');
    expect(combined).toContain('atomicMax');
    expect(combined).toContain('centerAtOrAboveEdge');
    expect(sources.some(source => source.operation === 'GPURasterEmbeddingSimilarity')).toBe(true);
    expect(combined).toContain('horizontal * horizontal + vertical * vertical');
    for (const {id, source} of pointingSources) {
      expect(() => new WgslReflect(source), id).not.toThrow();
    }
  } finally {
    device.destroy();
  }
});

it('selects an off-center mask maximum, retains the lower-score box after rejecting an empty mask, and clips edges', () => {
  const scene = createTinyCLIPPointingScene();
  const result = computePointingOnCPU(scene);
  expect(result.status).toEqual({
    count: 2,
    requiredCount: 2,
    overflow: 0,
    invalidCount: 1,
    complete: 0
  });
  expect(result.points.map(row => row.instance)).toEqual([0, 2]);
  expect(result.points.map(row => row.point)).toEqual([
    [5, 1, 5.5 / 12, 1.5 / 7],
    [9.5, 4.5, 10 / 12, 5 / 7]
  ]);
  expect(result.points[0].confidence).toBeCloseTo(0.689974, 6);
  expect(result.points[1].confidence).toBe(0.5);
  scene.masks![1]!.values.fill(1);
  const allForeground = computePointingOnCPU(scene);
  expect(allForeground.points.map(row => row.instance)).toEqual([0, 1]);
  // The best clearance is 4 on row 3 at columns 3 through 8. The first is column 3.
  expect(allForeground.points[1].point).toEqual([3, 3, 3.5 / 12, 3.5 / 7]);
  expect(allForeground.status.complete).toBe(1);

  fillPointingMaskWithHole(scene);
  // Near the hole, the first candidate on the center row has Euclidean clearance sqrt(2).
  // The next row reaches 2. Manhattan distance would tie at 2 and select the earlier row.
  expect(computePointingOnCPU(scene).points[0].point).toEqual([2, 4, 2.5 / 12, 4.5 / 7]);
});

it('ranks DINOv2 patches by cosine within each box and counts selected rows before truncating', () => {
  const result = computePointingOnCPU(createDINOv2PointingScene());
  expect(result.status).toEqual({
    count: 1,
    requiredCount: 2,
    overflow: 1,
    invalidCount: 1,
    complete: 0
  });
  expect(result.points[0].instance).toBe(1);
  expect(result.points[0].point).toEqual([5.5, 4, 0.5, 0.75]);
  expect(result.points[0].confidence).toBeCloseTo(0.768525, 6);
});

it('assigns rational and exactly representable patch centers by half-open ownership', () => {
  const result = computePointingOnCPU(createPatchEdgeScene());
  expect(result.points.map(row => row.instance)).toEqual([0, 3]);
  expect(result.status).toEqual({
    count: 2,
    requiredCount: 2,
    overflow: 0,
    invalidCount: 3,
    complete: 0
  });
});

it('rejects subnormal box area and keeps rounded point coordinates indexable', () => {
  const scene = createNarrowBoxScene();
  expect(computePointingOnCPU(scene).points[0].point).toEqual([0, 0, 0.5, 0.5]);
  const tinyOnly = computePointingOnCPU({...scene, boxes: scene.boxes.slice(1), liveCount: 1});
  expect(tinyOnly.status).toEqual({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    invalidCount: 1,
    complete: 0
  });
});

it('converts only at the Molmo boundary and preserves edge-based normalization', () => {
  const scene = createPixelCentreScene(1);
  const maskPoint = computePointingOnCPU(scene).points[0].point;
  expect(maskPoint).toEqual([0, 0, 0.5, 0.5]);
  scene.masks = undefined;
  expect(computePointingOnCPU(scene).points[0].point).toEqual(maskPoint);
  expect(getGPUTextPointingMolmoPoint(maskPoint, 2)).toEqual({
    mm_ix: 2,
    x: 0.5,
    y: 0.5,
    x_norm: 0.5,
    y_norm: 0.5
  });
});

it('packs the crop affine and content bounds and selects the crop-correct detector row', () => {
  const scene = createCroppedPatchScene();
  if (scene.query.kind !== 'dinov2' || !scene.query.mapping)
    throw new Error('Expected the crop fixture');
  const mapping = scene.query.mapping;
  expect(Array.from(getGPUTextPointingPatchTransformValues(mapping))).toEqual([
    1, 1, 112, 0, 0, 0, 224, 224
  ]);
  expect(computePointingOnCPU(scene).points.map(row => row.instance)).toEqual([0]);
  expect(() =>
    getGPUTextPointingPatchTransformValues({
      ...mapping,
      tensorContent: {...mapping.tensorContent, left: 8}
    })
  ).toThrow(/^text-pointing tensorContent.width must be an integer/);
});

it('packs Florence phrase matches without manufacturing scores or identities', () => {
  const {result} = createPhrasePointingScene();
  const packed = packGPUTextPointingPhraseProposals(result, 'chair', 3);
  expect([...packed.pixelBoxes]).toEqual([0, 0, 3, 3, 15, 20, 30, 40, 0, 0, 0, 0]);
  expect([...packed.sourceRows]).toEqual([1, 2, 0xffffffff]);
  expect([...packed.confidence]).toEqual([NaN, 0.25, NaN]);
  expect(packed.status.count[0]).toBe(2);
  expect(packed.status.complete[0]).toBe(1);
  const truncated = packGPUTextPointingPhraseProposals(result, 'chair', 1);
  expect(truncated.status.requiredCount[0]).toBe(2);
  expect(truncated.status.overflow[0]).toBe(1);
  expect(truncated.status.complete[0]).toBe(0);
  const incomplete = packGPUTextPointingPhraseProposals(
    {...result, status: {complete: 0}},
    'chair'
  );
  expect(incomplete.status.count[0]).toBe(2);
  expect(incomplete.status.complete[0]).toBe(0);
});
