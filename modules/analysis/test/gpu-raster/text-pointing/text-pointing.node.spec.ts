// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUTextPointing,
  getGPUTextPointingMolmoPoint,
  getGPUTextPointingParameterValues,
  getGPUTextPointingPatchTransformValues,
  packGPUTextPointingPhraseProposals,
  type GPUTextPointingProps
} from '../../../src/raster-analysis/text-pointing/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computePointingOnCPU,
  createCroppedPatchScene,
  createCancellingCosineScene,
  createDINOv2PointingScene,
  createNarrowBoxScene,
  createMidpointBoundaryScene,
  createSourceOrderScene,
  createSeededPointingCases,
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

it('retains the smaller original source row on a suppressed missing-confidence tie', () => {
  for (const sourceRows of [
    [9, 2],
    [2, 9]
  ]) {
    const result = computePointingOnCPU(createSourceOrderScene(sourceRows));
    expect.soft(result.points).toEqual([{instance: 2, point: [0, 0, 0.5, 0.25], confidence: NaN}]);
    expect(result.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  }
});

it('retains both contained rows when endpoint IoU rounds to the packed cutoff', () => {
  const scene = createSourceOrderScene([0, 1]);
  scene.width = 2;
  scene.boxes = [
    [0, 2 ** -25, 2, 2],
    [1, 1, 2, 2]
  ];
  // Containment gives intersection 1 and union 2 * (2 - 2^-25).
  const exactIoU = 1 / (2 * (2 - 2 ** -25));
  expect(exactIoU).toBeGreaterThan(0.25);
  expect(Math.fround(exactIoU)).toBe(0.25);
  for (const threshold of [0.25, 0.25 - 2 ** -30]) {
    scene.parameters.intersectionOverUnionThreshold = threshold;
    expect(getGPUTextPointingParameterValues(scene.parameters)[3]).toBe(0.25);
    const result = computePointingOnCPU(scene);
    expect(result.points.map(row => row.instance)).toEqual([0, 1]);
    expect(result.status).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  }
});

it('keeps the boundary midpoint in pixel zero and preserves committed interior midpoint bits', () => {
  const scene = createMidpointBoundaryScene();
  const expected = 0.4999999701976776;
  expect.soft(computePointingOnCPU(scene).points[0].point[0]).toBe(expected);
  const {device, graph, props} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({
      ...props,
      width: 2,
      height: 1,
      masks: undefined
    });
    const kernel = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(source =>
      source.id.endsWith('-clip-boxes')
    )!;
    // Isolate scalar arithmetic; the Node interpreter does not implement the clip
    // kernel's vector bitcasts used to classify subnormal rectangle edges.
    const midpoint = kernel.source.match(/fn getNativeMidpoint[\s\S]*?^}/m)?.[0];
    expect(midpoint).toBeDefined();
    const source = `
fn pixelEdgeToCentre(coordinate: f32) -> f32 { return coordinate - 0.5; }
${midpoint}
@group(0) @binding(0) var<storage, read_write> edges: array<f32>;
@compute @workgroup_size(1) fn main() {
  edges[2] = getNativeMidpoint(edges[0], edges[1]);
}
`;
    const program = new WgslExec(new WgslParser().parse(source));
    for (const [lower, upper, native, pixel] of [
      [scene.boxes[0][0], scene.boxes[0][2], expected, 0],
      // Pin the committed ordinary midpoint bits. The rounded edge midpoint loses
      // one native ULP for each of these stored endpoints, without crossing a pixel edge.
      [15.5, Math.fround(48.7), 31.599998474121094, 32],
      [15.5, Math.fround(48.8), 31.650001525878906, 32],
      [15.5, Math.fround(49.2), 31.849998474121094, 32]
    ]) {
      const edges = Float32Array.of(lower, upper, NaN);
      program.dispatchWorkgroups('main', 1, {0: {0: edges}});
      expect(edges[2], `native midpoint of [${lower}, ${upper}]`).toBe(native);
      expect(Math.floor(edges[2] + 0.5)).toBe(pixel);
    }
  } finally {
    device.destroy();
  }
});

it.each([
  3, 4
])('recovers the sign of a cancelling %i-channel cosine in either order', embeddingWidth => {
  const {device, graph, props, exemplarQuery, view} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({
      ...props,
      masks: undefined,
      query: {
        ...exemplarQuery,
        embeddingWidth,
        patchRows: 1,
        patchColumns: 1,
        exemplarEmbedding: view('audit-exemplar', 'float32', embeddingWidth),
        features: {
          patchEmbeddings: view('audit-patch-embeddings', 'float32', embeddingWidth)
        }
      }
    });
    const kernel = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(source =>
      source.id.endsWith('-recover-cancelled-cosine')
    )!;
    expect(kernel).toBeDefined();
    // Both scales are one. Adapt unsupported builtins and interpreter-only unsigned
    // shift and pointer behavior, as in the exact volume-isosurface kernel audit.
    const source = kernel.source
      .replaceAll(/_ = .*?;/g, '')
      .replace(
        /fn getScaledQuotient[\s\S]*?^}/m,
        'fn getScaledQuotient(value: f32, first: f32, second: f32, power: i32) -> f32 { return value * exp2(f32(power)); }'
      )
      .replace('let previous = (*accumulator)[word];', 'let previous = (*accumulator)[word] + 0u;')
      .replace(/\b(\w+) >> 16u/g, '(($1 >> 16u) & 0xffffu)')
      .replace(
        'vec4u(0u, magnitude) >> vec4u(32u - bit)',
        '(vec4u(0u, magnitude) >> vec4u(32u - bit)) & vec4u((1u << bit) - 1u)'
      );
    const executor = new WgslExec(new WgslParser().parse(source));
    const scene = createCancellingCosineScene();
    if (scene.query.kind !== 'dinov2') throw new Error('Expected DINOv2 scene');
    const negativeTerm = 2 ** -26;
    const cases =
      embeddingWidth === 3
        ? [
            {exemplar: [1, 2 ** -13, 1], patch: [1, -(2 ** -13), -1], productResidual: false},
            {exemplar: [1, 1, 2 ** -13], patch: [1, -1, -(2 ** -13)], productResidual: false}
          ]
        : [
            {
              exemplar: [1, 1, 1, 1],
              patch: [1, -negativeTerm, -1, 2 ** -27],
              productResidual: false
            },
            {
              exemplar: [1, 1, 1, 1],
              patch: [1, -1, -negativeTerm, 2 ** -27],
              productResidual: false
            },
            {
              exemplar: [0, 1, Math.fround(0.7), 1],
              patch: [1, 0, Math.fround(0.8), -Math.fround(Math.fround(0.7) * Math.fround(0.8))],
              productResidual: true
            }
          ];
    for (const {exemplar: query, patch, productResidual} of cases) {
      const exemplar = Float32Array.from(query);
      const patches = Float32Array.from(patch);
      const dot = patches.reduce(
        (sum, value, channel) => Math.fround(sum + Math.fround(value * exemplar[channel])),
        0
      );
      const float32Length = (vector: Float32Array) =>
        vector.reduce((sum, value) => Math.fround(sum + Math.fround(value * value)), 0);
      const scores = Float32Array.of(
        dot / Math.sqrt(float32Length(exemplar) * float32Length(patches))
      );
      const values: Record<string, Float32Array | Uint32Array> = {
        exemplar,
        patches,
        scores,
        queryComplete: Uint32Array.of(1)
      };
      const bindings = Object.fromEntries(
        new WgslReflect(kernel.source).storage.map(binding => [
          binding.binding,
          values[binding.name]
        ])
      );
      let program = executor;
      if (productResidual) {
        // The interpreter truncates some unsigned 16×16 partial products to 24 bits.
        // In this case supply the exact accumulator from BigInt and exercise the same
        // shader's admission and conversion. The headless case runs the real multiply.
        const queryWords = new Uint32Array(exemplar.buffer);
        const patchWords = new Uint32Array(patches.buffer);
        const asInteger = (bits: number) => {
          const sign = bits >>> 31 ? -1n : 1n;
          const exponent = (bits >>> 23) & 255;
          const significand = (bits & 0x7fffff) | (exponent ? 0x800000 : 0);
          return sign * (BigInt(significand) << BigInt(Math.max(exponent, 1) - 1));
        };
        let integer = 0n;
        for (let channel = 0; channel < queryWords.length; channel++) {
          integer += asInteger(queryWords[channel]) * asInteger(patchWords[channel]);
        }
        const words = Array.from(
          {length: 18},
          (_, word) => `0x${((integer >> BigInt(word * 32)) & 0xffffffffn).toString(16)}u`
        );
        program = new WgslExec(
          new WgslParser().parse(
            source
              .replace(
                'var product: array<u32, 18>;',
                `var product = array<u32, 18>(${words.join(', ')});`
              )
              .replace(
                'addExactFloat32Product(&product, bitcast<u32>(left), bitcast<u32>(right), 1u, false);',
                ''
              )
          )
        );
      }
      program.dispatchWorkgroups(
        kernel.entryPoint,
        1,
        {0: bindings},
        {constants: kernel.constants}
      );
      const exact =
        patch.reduce((sum, value, channel) => sum + value * query[channel], 0) /
        (Math.hypot(...query) * Math.hypot(...patch));
      expect(exact).toBeLessThan(0);
      // With powers of two, norm rounding and division fit four unit roundoffs. The
      // product-residual case adds rounded squares, their sums and magnitude conversion.
      expect(Math.abs(scores[0] - exact)).toBeLessThanOrEqual(
        (productResidual ? 16 : 4) * 2 ** -24 * Math.abs(exact)
      );
      scene.query.exemplar = query;
      scene.query.patches = [patch];
      expect(computePointingOnCPU(scene).status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        invalidCount: 0,
        complete: 1
      });
    }
  } finally {
    device.destroy();
  }
});

it.each([
  'tinyclip',
  'dinov2',
  'phrase-selected'
] as const)('checks 24 seeded CPU %s scenes against disjoint-box geometry and closed-form scores', kind => {
  for (const {scene, expected} of createSeededPointingCases(kind)) {
    const actual = computePointingOnCPU(scene);
    expect(actual.status).toEqual(expected.status);
    for (const [row, point] of actual.points.entries()) {
      expect(point.instance).toBe(expected.points[row].instance);
      expect(point.point).toEqual(expected.points[row].point);
      if (Number.isNaN(expected.points[row].confidence)) {
        expect(point.confidence).toBeNaN();
      } else {
        // The reference uses hypot while the closed form uses sqrt of two bounded squares.
        // Allow eight float64 unit roundoffs after the divisions and logistic evaluation.
        expect(Math.abs(point.confidence - expected.points[row].confidence)).toBeLessThanOrEqual(
          8 * 2 ** -53
        );
      }
    }
  }
});

it('checks phrase packing and crop-transform boundary diagnostics and maximum capacity', () => {
  const status = {complete: 1 as const, invalidCount: 0};
  const boxes = Array.from({length: 301}, (_, row) => ({
    phrase: 'cat',
    box: [row, 0, row + 1, 2] as const
  }));
  const exact = packGPUTextPointingPhraseProposals(
    {boxes: boxes.slice(0, 300), status},
    'cat',
    300
  );
  const overflow = packGPUTextPointingPhraseProposals({boxes, status}, 'cat', 300);
  expect(overflow.pixelBoxes).toEqual(exact.pixelBoxes);
  expect(overflow.sourceRows).toEqual(exact.sourceRows);
  expect(overflow.confidence).toEqual(exact.confidence);
  expect([...exact.pixelBoxes.slice(-4)]).toEqual([299, 0, 300, 2]);
  expect(overflow.status).toEqual({
    count: Uint32Array.of(300),
    requiredCount: Uint32Array.of(301),
    overflow: Uint32Array.of(1),
    complete: Uint32Array.of(0),
    invalidCount: Uint32Array.of(0)
  });
  expect(packGPUTextPointingPhraseProposals({boxes, status}, 'cat', 0).status).toEqual({
    count: Uint32Array.of(0),
    requiredCount: Uint32Array.of(301),
    overflow: Uint32Array.of(1),
    complete: Uint32Array.of(0),
    invalidCount: Uint32Array.of(0)
  });
  expect(() => packGPUTextPointingPhraseProposals({boxes, status}, 'cat', 301)).toThrow(
    'text-pointing capacity must be an integer in [0, 300]'
  );
  expect(() => packGPUTextPointingPhraseProposals({boxes, status}, '')).toThrow(
    'text-pointing phrase must be a nonempty exact proposal label'
  );
  expect(() =>
    packGPUTextPointingPhraseProposals({boxes, status: {...status, invalidCount: -1}}, 'cat')
  ).toThrow('text-pointing result.status.invalidCount must be an integer in [0, 4294967295]');
  expect(() =>
    packGPUTextPointingPhraseProposals(
      {boxes: [{...boxes[0], confidence: Infinity}], status},
      'cat'
    )
  ).toThrow('text-pointing result.boxes[0].confidence must be a finite number in [0, 1]');

  const maximum = {
    tensorSize: [16384, 1] as const,
    tensorContent: {left: 16383, top: 0, width: 1, height: 1},
    tensorToSource: [0.25, 4, -5, 13.5] as const
  };
  expect(getGPUTextPointingPatchTransformValues(maximum)).toEqual(
    Float32Array.of(0.25, 4, -5, 13.5, 16383, 0, 16384, 1)
  );
  expect(() =>
    getGPUTextPointingPatchTransformValues({
      ...maximum,
      tensorSize: [16385, 1]
    })
  ).toThrow('text-pointing tensorSize.width must be an integer in [1, 16384]');
  expect(() =>
    getGPUTextPointingPatchTransformValues({
      ...maximum,
      tensorSize: [16384, 0]
    })
  ).toThrow('text-pointing tensorSize.height must be an integer in [1, 16384]');
  for (const [axis, values] of [
    ['scaleX', [0, 4, -5, 13.5]],
    ['scaleY', [0.25, -1, -5, 13.5]],
    ['offsetX', [0.25, 4, NaN, 13.5]],
    ['offsetY', [0.25, 4, -5, Infinity]]
  ] as const) {
    expect(() =>
      getGPUTextPointingPatchTransformValues({
        ...maximum,
        tensorToSource: values
      })
    ).toThrow(`text-pointing tensorToSource.${axis} must be a finite number`);
  }
});

it('declares source ordering within the maximum phrase-route graph budget', () => {
  const {device, graph, props, view} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({
      ...props,
      width: 16384,
      height: 1,
      masks: undefined,
      detections: {pixelBoxes: view('maximum-boxes', 'float32x4', 300)},
      query: {
        kind: 'phrase-selected',
        sourceRows: view('source-rows', 'uint32', 300)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(sources.some(kernel => kernel.id.includes('source-row-sort'))).toBe(true);
    for (const suffix of [
      'gather-phrase-candidates',
      'publish-points',
      'publish-point-identities'
    ]) {
      const kernel = sources.find(source => source.id.endsWith(suffix));
      expect(kernel).toBeDefined();
      expect(new WgslReflect(kernel!.source).storage.map(binding => binding.name)).toContain(
        'packedRows'
      );
    }
  } finally {
    device.destroy();
  }
});

it.each([
  {
    width: 3,
    native: 0.4999999701976776,
    edge: 0.9999999701976776,
    normalized: 0.3333333134651184,
    pixel: 0
  },
  // Edges 43 and 63 give native x = 52.5. Round-to-nearest 53/100 reconstructs
  // below edge 53, so the next float32 above it is the first one owned by pixel 53.
  {width: 100, native: 52.5, edge: 53, normalized: 0.5300000309944153, pixel: 53}
])('keeps native and normalized pixel ownership on an image of width $width', ({
  width,
  native,
  edge,
  normalized,
  pixel
}) => {
  const {device, graph, props} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({...props, width, height: 1, masks: undefined});
    const kernel = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(source =>
      source.id.endsWith('-publish-points')
    )!;
    const row = new Float32Array(12).fill(NaN);
    const pixelPoints = new Float32Array(6);
    const arrays: Record<string, Float32Array | Uint32Array> = {
      count: Uint32Array.of(1),
      selectedRows: Uint32Array.of(0),
      centers: Float32Array.of(native, 0),
      points: row,
      pixelPoints
    };
    const bindings = Object.fromEntries(
      new WgslReflect(kernel.source).storage.map(binding => [binding.binding, arrays[binding.name]])
    );
    new WgslExec(
      new WgslParser().parse(kernel.source.replaceAll(/_ = .*?;/g, ''))
    ).dispatchWorkgroups(kernel.entryPoint, 1, {0: bindings}, {constants: kernel.constants});
    expect.soft(row.slice(0, 4)).toEqual(Float32Array.of(native, 0, normalized, 0.5));
    expect(pixelPoints.slice(0, 2)).toEqual(Float32Array.of(native, 0));
    const point = getGPUTextPointingMolmoPoint(row, 2);
    expect(point).toEqual({mm_ix: 2, x: edge, y: 0.5, x_norm: normalized, y_norm: 0.5});
    expect(Math.floor(point.x)).toBe(pixel);
    expect(Math.floor(point.x_norm * width)).toBe(pixel);
  } finally {
    device.destroy();
  }
});

it('keeps a midpoint inside a one-ULP interval ending at an excluded pixel edge', () => {
  const scene = createMidpointBoundaryScene();
  scene.width = 3;
  scene.boxes = [[2 - 2 ** -23, 0, 2, 1]];
  const [x] = computePointingOnCPU(scene).points[0].point;
  // The exact midpoint is halfway between 1.5 and its float32 predecessor.
  expect.soft(x).toBe(1.4999998807907104);
  expect(Math.floor(x + 0.5)).toBe(1);
});

it('rounds strict box suppression from the stored edges on both sides of the cutoff', () => {
  const {device, graph, props} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({...props, masks: undefined});
    const kernel = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(source =>
      source.id.endsWith('-pair-matrix')
    )!;
    expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    const source = kernel.source
      .replaceAll(/_ = .*?;/g, '')
      .replace(
        'return bitcast<vec4<f32>>(readBoxWords(row));',
        `
        let words = readBoxWords(row);
        return vec4f(bitcast<f32>(words.x), bitcast<f32>(words.y), bitcast<f32>(words.z), bitcast<f32>(words.w));
      `
      )
      .replace('let previous = (*accumulator)[word];', 'let previous = (*accumulator)[word] + 0u;')
      .replace(/\b(\w+) >> 16u/g, '(($1 >> 16u) & 0xffffu)')
      .replace(
        'vec4u(0u, magnitude) >> vec4u(32u - bit)',
        '(vec4u(0u, magnitude) >> vec4u(32u - bit)) & vec4u((1u << bit) - 1u)'
      );

    const floatWord = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];
    const exactEdgeUnits = (bits: number) => {
      const exponent = (bits >>> 23) & 255;
      const significand = (bits & 0x7fffff) | (exponent ? 0x800000 : 0);
      return BigInt(significand) << BigInt(Math.max(exponent, 1) - 1);
    };
    for (const {outer, inner, threshold, suppress, adaptBorrow} of [
      {
        outer: [2 ** -24, 2 ** -24, 2, 2],
        inner: [1, 1, 2, 2],
        threshold: 0.25,
        suppress: true,
        adaptBorrow: false
      },
      {
        outer: [0, 2 ** -25, 2, 2],
        inner: [1, 1, 2, 2],
        threshold: 0.25,
        suppress: false,
        adaptBorrow: true
      },
      {
        outer: [0, 0, Math.fround(0.7), 2],
        inner: [0, 0, Math.fround(0.7), 1],
        threshold: 0.5,
        suppress: false,
        adaptBorrow: true
      }
    ]) {
      // Containment gives the inner area as the intersection and the outer area as the union.
      const area = ([left, top, right, bottom]: number[]) => (right - left) * (bottom - top);
      expect(Math.fround(area(inner) / area(outer)) > threshold).toBe(suppress);
      let executable = source;
      if (adaptBorrow) {
        // wgsl_reflect loses the sign extension of borrows across the high words in
        // these negative fixtures. Supply the equivalent exact signed word array to
        // test the emitted rounding decision. The headless cases run all the arithmetic.
        const exactArea = (box: number[]) => {
          const [left, top, right, bottom] = box.map(value => exactEdgeUnits(floatWord(value)));
          return (right - left) * (bottom - top);
        };
        const cutoff = floatWord(threshold);
        const twiceMidpoint = exactEdgeUnits(cutoff) + exactEdgeUnits(cutoff + 1);
        const difference = (exactArea(inner) << 150n) - exactArea(outer) * twiceMidpoint;
        expect(difference < 0n).toBe(true);
        const words = Array.from(
          {length: 16},
          (_, word) => `0x${((difference >> BigInt(word * 32)) & 0xffffffffn).toString(16)}u`
        );
        executable = executable
          .replace(
            'var difference: array<u32, 16>;',
            `var difference = array<u32, 16>(${words.join(', ')});`
          )
          .replace(/^ *addScaledArea\(&difference,.*$/gm, '');
      }
      const boxWords = new Float32Array(24);
      boxWords.set([...outer, ...inner]);
      const matrix = new Uint32Array(6).fill(0xdeadbeef);
      const values: Record<string, Float32Array | Uint32Array> = {
        boxes: new Uint32Array(boxWords.buffer),
        orderKeys: Uint32Array.of(0, 1, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff),
        orderedRows: Uint32Array.of(0, 1, 2, 3, 4, 5),
        parameters: Float32Array.of(0, 0, 0, threshold, 0, 0),
        matrix
      };
      const bindings = Object.fromEntries(
        new WgslReflect(kernel.source).storage.map(binding => [
          binding.binding,
          values[binding.name]
        ])
      );
      new WgslExec(new WgslParser().parse(executable)).dispatchWorkgroups(
        kernel.entryPoint,
        1,
        {0: bindings},
        {constants: kernel.constants}
      );
      expect.soft([...matrix]).toEqual([suppress ? 2 : 0, 0, 0, 0, 0, 0]);
    }
  } finally {
    device.destroy();
  }
});

it('applies suppressions only from greedy survivors and publishes the untruncated count', () => {
  const {device, graph, props} = createNodeFixture();
  try {
    const contributor = new GPUTextPointing({...props, masks: undefined});
    const kernel = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph)).find(source =>
      source.id.endsWith('-greedy-suppression')
    )!;
    const program = new WgslExec(new WgslParser().parse(kernel.source.replaceAll(/_ = .*?;/g, '')));
    const arrays = {
      orderKeys: Uint32Array.of(0, 1, 2, 3, 4, 5),
      orderedRows: Uint32Array.of(5, 2, 0, 4, 3, 1),
      // Rank 0 excludes rank 1. Rank 1 therefore cannot exclude rank 2.
      matrix: Uint32Array.of(1 << 1, 1 << 2, 0, 0, 0, 0),
      selectedRows: new Uint32Array(3).fill(0xdeadbeef),
      count: Uint32Array.of(0xdeadbeef),
      requiredCount: Uint32Array.of(0xdeadbeef),
      overflow: Uint32Array.of(0xdeadbeef)
    };
    const bindings = Object.fromEntries(
      new WgslReflect(kernel.source).storage.map(binding => [
        binding.binding,
        arrays[binding.name as keyof typeof arrays]
      ])
    );
    program.dispatchWorkgroups(kernel.entryPoint, 1, {0: bindings}, {constants: kernel.constants});
    expect([...arrays.selectedRows]).toEqual([5, 0, 4]);
    expect([arrays.count[0], arrays.requiredCount[0], arrays.overflow[0]]).toEqual([3, 5, 1]);

    arrays.orderKeys.fill(0xffffffff);
    program.dispatchWorkgroups(kernel.entryPoint, 1, {0: bindings}, {constants: kernel.constants});
    expect([...arrays.selectedRows]).toEqual([5, 0, 4]);
    expect([arrays.count[0], arrays.requiredCount[0], arrays.overflow[0]]).toEqual([0, 0, 0]);
  } finally {
    device.destroy();
  }
});
