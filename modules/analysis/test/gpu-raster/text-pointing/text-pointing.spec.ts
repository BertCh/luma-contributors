// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTextPointingMolmoPoint,
  getGPUTextPointingParameterValues,
  getGPUTextPointingPatchTransformValues,
  GPUTextPointing,
  packGPUTextPointingPhraseProposals,
  uploadGPUTextPointingPhraseProposals,
  type GPUTextPointingMask,
  type GPUTextPointingQuery
} from '../../../src/raster-analysis/text-pointing/index';
import {
  BytePairTokenizer,
  getFlorence2BaseAddedTokens
} from '../../../src/analysis-core/neural-kernels/tokenizer/index';
import {
  decodeFlorence2Boxes,
  getFlorence2TextPointingProposals
} from '../../../src/raster-analysis/florence2/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computePointingOnCPU,
  createCroppedPatchScene,
  createDINOv2PointingScene,
  createNarrowBoxScene,
  createMidpointBoundaryScene,
  createSourceOrderScene,
  createSeededPointingCases,
  createCancellingCosineScene,
  createPatchEdgeScene,
  createPhrasePointingScene,
  createPixelCentreScene,
  createTinyCLIPPointingScene,
  fillPointingMaskWithHole,
  type PointingScene
} from './text-pointing-oracle';

const FLOAT_TAIL = -19;
const UINT_TAIL = 0xdeadbeef;

function buildPointingGraph(
  device: Device,
  scene: PointingScene,
  proposals?: ReturnType<typeof packGPUTextPointingPhraseProposals>
) {
  const graph = new GPUCommandGraph(device);
  const resources: Buffer[] = [];
  const track = (buffer: Buffer) => {
    resources.push(buffer);
    return buffer;
  };
  const createInput = (values: Float32Array | Uint32Array) =>
    track(createInputBuffer(device, values));
  const scalar = (name: string, value: number) => {
    const buffer = createInput(Uint32Array.of(value));
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', 1)};
  };
  const packed = (vectors: readonly (readonly number[])[]) => Float32Array.from(vectors.flat());
  const uploaded = proposals ? uploadGPUTextPointingPhraseProposals(graph, proposals) : undefined;
  const phraseRows =
    scene.query.kind === 'phrase-selected' && !uploaded
      ? createInput(Uint32Array.from(scene.query.sourceRows))
      : undefined;
  const phraseScores =
    scene.query.kind === 'phrase-selected' &&
    !uploaded &&
    scene.query.confidence.some(Number.isFinite)
      ? createInput(Float32Array.from(scene.query.confidence))
      : undefined;
  const patchEmbeddings =
    scene.query.kind === 'dinov2' ? createInput(packed(scene.query.patches)) : undefined;
  const detectorBoxes = !uploaded ? createInput(packed(scene.boxes)) : undefined;
  const imageEmbeddings =
    scene.query.kind === 'tinyclip' ? createInput(packed(scene.query.imageEmbeddings)) : undefined;
  const imageComplete =
    scene.query.kind === 'tinyclip'
      ? createInput(Uint32Array.from(scene.query.imageComplete))
      : undefined;
  const patchValidity =
    scene.query.kind === 'dinov2'
      ? createInput(Uint32Array.from(scene.query.patchValidity))
      : undefined;
  const detectorCount = uploaded ? undefined : scalar('detector-count', scene.liveCount);
  const detectorComplete =
    scene.detectorComplete === undefined || uploaded
      ? undefined
      : scalar('detector-complete', Number(scene.detectorComplete));
  const parameterBuffer = createInput(getGPUTextPointingParameterValues(scene.parameters));
  const maskViews = scene.masks?.map((entry, row) => {
    if (!entry) return undefined;
    const values = entry.values;
    const format = values instanceof Float32Array ? 'float32' : 'uint32';
    const withPrefix =
      format === 'float32'
        ? new Float32Array(values.length + 1)
        : new Uint32Array(values.length + 1);
    withPrefix[0] = 99;
    withPrefix.set(values, 1);
    const buffer = createInput(withPrefix);
    const source = importGraphBuffer(graph, `mask-buffer-${row}`, buffer, format);
    const mask =
      format === 'float32'
        ? graph.createDataView(source.buffer, {
            format: 'float32',
            length: values.length,
            byteOffset: 4
          })
        : graph.createDataView(source.buffer, {
            format: 'uint32',
            length: values.length,
            byteOffset: 4
          });
    const complete = scalar(`mask-complete-${row}`, Number(entry.complete));
    const input: GPUTextPointingMask = {mask, complete: complete.view};
    return {buffer, complete, input};
  });

  const queryComplete =
    scene.query.kind === 'phrase-selected'
      ? undefined
      : scalar('query-complete', Number(scene.query.complete));
  const featureComplete =
    scene.query.kind === 'dinov2' && scene.query.featureComplete !== undefined
      ? scalar('feature-complete', Number(scene.query.featureComplete))
      : undefined;
  const queryVector = (query: Exclude<PointingScene['query'], {kind: 'phrase-selected'}>) =>
    Float32Array.from(query.kind === 'tinyclip' ? query.embedding : query.exemplar);
  const queryBuffer =
    scene.query.kind === 'phrase-selected' ? undefined : createInput(queryVector(scene.query));
  const queryEmbedding =
    queryBuffer && importGraphBuffer(graph, 'query-embedding', queryBuffer, 'float32');
  const mapping = scene.query.kind === 'dinov2' ? scene.query.mapping : undefined;
  const transformBuffer = mapping && createInput(getGPUTextPointingPatchTransformValues(mapping));
  let query: GPUTextPointingQuery;
  if (scene.query.kind === 'phrase-selected') {
    query = uploaded?.query ?? {
      kind: 'phrase-selected',
      sourceRows: importGraphBuffer(graph, 'phrase-rows', phraseRows!, 'uint32'),
      ...(phraseScores
        ? {
            confidence: importGraphBuffer(graph, 'phrase-scores', phraseScores, 'float32')
          }
        : {})
    };
  } else if (scene.query.kind === 'tinyclip') {
    query = {
      kind: 'tinyclip',
      embeddingWidth: scene.query.embedding.length,
      text: {
        embedding: queryEmbedding!,
        status: {complete: queryComplete!.view}
      },
      imageEmbeddings: importGraphBuffer(graph, 'image-embeddings', imageEmbeddings!, 'float32'),
      imageComplete: importGraphBuffer(graph, 'image-complete', imageComplete!, 'uint32')
    };
  } else {
    query = {
      kind: 'dinov2',
      embeddingWidth: scene.query.exemplar.length,
      patchColumns: scene.query.columns,
      patchRows: scene.query.rows,
      exemplarEmbedding: queryEmbedding!,
      exemplarComplete: queryComplete!.view,
      ...(mapping && transformBuffer
        ? {
            patchTransform: {
              tensorSize: mapping.tensorSize,
              parameters: importGraphBuffer(graph, 'patch-transform', transformBuffer, 'float32')
            }
          }
        : {}),
      features: {
        patchEmbeddings: importGraphBuffer(graph, 'patch-embeddings', patchEmbeddings!, 'float32'),
        patchValidity: importGraphBuffer(graph, 'patch-validity', patchValidity!, 'uint32'),
        ...(featureComplete ? {status: {complete: featureComplete.view}} : {})
      }
    };
  }
  // Use disjoint 256-byte-aligned views on one physical status buffer.
  const statusStrideWords = 256 / Uint32Array.BYTES_PER_ELEMENT;
  const statusBuffer = track(createOutputBuffer(device, 4 * statusStrideWords + 1));
  statusBuffer.write(new Uint32Array(4 * statusStrideWords + 1).fill(UINT_TAIL));
  const statusResource = importGraphBuffer(graph, 'status-buffer', statusBuffer, 'uint32');
  const statusView = (slot: number) =>
    graph.createDataView(statusResource.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: slot * 256
    });

  // A four-word prefix before the points view deliberately exercises scalar WGSL view offsets.
  const pointWordCount = 4 * (scene.capacity + 1);
  const pointBuffer = track(createOutputBuffer(device, pointWordCount));
  const projectionBuffer = track(createOutputBuffer(device, scene.capacity * 2));
  const confidenceBuffer = track(createOutputBuffer(device, scene.capacity));
  const instanceBuffer = track(createOutputBuffer(device, scene.capacity));
  pointBuffer.write(new Float32Array(pointWordCount).fill(FLOAT_TAIL));
  projectionBuffer.write(new Float32Array(Math.max(1, scene.capacity * 2)).fill(FLOAT_TAIL));
  confidenceBuffer.write(new Float32Array(Math.max(1, scene.capacity)).fill(FLOAT_TAIL));
  instanceBuffer.write(new Uint32Array(Math.max(1, scene.capacity)).fill(UINT_TAIL));
  const pointsResource = importGraphBuffer(graph, 'points-buffer', pointBuffer, 'float32x4');
  const contributor = new GPUTextPointing({
    width: scene.width,
    height: scene.height,
    detections: uploaded?.detections ?? {
      pixelBoxes: importGraphBuffer(graph, 'detector-boxes', detectorBoxes!, 'float32x4'),
      status: {
        count: detectorCount!.view,
        ...(detectorComplete ? {complete: detectorComplete.view} : {})
      }
    },
    query,
    masks: maskViews?.map(entry => entry?.input),
    parameters: importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32'),
    output: {
      points: graph.createDataView(pointsResource.buffer, {
        format: 'float32x4',
        length: scene.capacity,
        byteOffset: 16
      }),
      pixelPoints: importGraphBuffer(
        graph,
        'pixel-points',
        projectionBuffer,
        'float32x2',
        scene.capacity
      ),
      confidence: importGraphBuffer(
        graph,
        'confidence',
        confidenceBuffer,
        'float32',
        scene.capacity
      ),
      instance: importGraphBuffer(graph, 'instance', instanceBuffer, 'uint32', scene.capacity),
      status: {
        count: statusView(0),
        requiredCount: statusView(1),
        overflow: statusView(2),
        invalidCount: statusView(3),
        complete: statusView(4)
      }
    }
  });
  const compiled = (() => {
    try {
      graph.add(contributor);
      return graph.compile();
    } catch (error) {
      uploaded?.destroy();
      for (const buffer of resources) buffer.destroy();
      throw error;
    }
  })();
  return {
    async run() {
      submitGraph(device, compiled);
      const [points, pixelPoints, confidence, instance, statusWords] = await Promise.all([
        readFloat32(pointBuffer),
        readFloat32(projectionBuffer),
        readFloat32(confidenceBuffer),
        readUint32(instanceBuffer),
        readUint32(statusBuffer)
      ]);
      const [count, requiredCount, overflow, invalidCount, complete] = [0, 1, 2, 3, 4].map(
        slot => statusWords[slot * statusStrideWords]
      );
      return {
        points,
        pixelPoints,
        confidence,
        instance,
        status: {count, requiredCount, overflow, invalidCount, complete},
        coordinateConvention: contributor.output.coordinateConvention
      };
    },
    readOutputWords() {
      return Promise.all(
        [pointBuffer, projectionBuffer, confidenceBuffer, instanceBuffer, statusBuffer].map(
          buffer => readUint32(buffer)
        )
      );
    },
    update() {
      detectorBoxes?.write(packed(scene.boxes));
      detectorCount?.buffer.write(Uint32Array.of(scene.liveCount));
      detectorComplete?.buffer.write(Uint32Array.of(Number(scene.detectorComplete)));
      if (scene.query.kind !== 'phrase-selected') {
        queryComplete?.buffer.write(Uint32Array.of(Number(scene.query.complete)));
        queryBuffer?.write(queryVector(scene.query));
      }
      if (scene.query.kind === 'phrase-selected') {
        phraseRows?.write(Uint32Array.from(scene.query.sourceRows));
        phraseScores?.write(Float32Array.from(scene.query.confidence));
      }
      if (scene.query.kind === 'tinyclip') {
        imageEmbeddings?.write(packed(scene.query.imageEmbeddings));
        imageComplete?.write(Uint32Array.from(scene.query.imageComplete));
      }
      if (scene.query.kind === 'dinov2') {
        patchValidity?.write(Uint32Array.from(scene.query.patchValidity));
        patchEmbeddings?.write(packed(scene.query.patches));
        featureComplete?.buffer.write(Uint32Array.of(Number(scene.query.featureComplete)));
        if (scene.query.mapping)
          transformBuffer?.write(getGPUTextPointingPatchTransformValues(scene.query.mapping));
      }
      maskViews?.forEach((entry, row) => {
        if (!entry) return;
        const mask = scene.masks![row]!;
        entry.buffer.write(mask.values, 4);
        entry.complete.buffer.write(Uint32Array.of(Number(mask.complete)));
      });
    },
    writeInvalidParameters() {
      parameterBuffer.write(Float32Array.of(NaN));
    },
    destroy() {
      try {
        compiled.destroy();
      } finally {
        uploaded?.destroy();
        for (const buffer of resources) buffer.destroy();
      }
    }
  };
}

function expectOracle(
  actual: Awaited<ReturnType<ReturnType<typeof buildPointingGraph>['run']>>,
  scene: PointingScene
) {
  const reference = computePointingOnCPU(scene);
  expect(actual.status).toEqual(reference.status);
  expect(actual.points.slice(0, 4)).toEqual(Array(4).fill(FLOAT_TAIL));
  for (const [index, row] of reference.points.entries()) {
    expect(actual.instance[index]).toBe(row.instance);
    for (const [word, value] of row.point.entries()) {
      const computed = actual.points[4 + index * 4 + word];
      expect(Number.isFinite(computed)).toBe(true);
      if (word < 2) {
        expect(computed).toBe(value);
        expect(actual.pixelPoints[2 * index + word]).toBe(value);
      } else {
        expect(Math.abs(computed - value)).toBeLessThanOrEqual(1e-6);
      }
    }
    if (Number.isNaN(row.confidence)) {
      expect(actual.confidence[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual.confidence[index])).toBe(true);
      expect(Math.abs(actual.confidence[index] - row.confidence)).toBeLessThanOrEqual(2e-6);
    }
  }
  if (scene.capacity > 0) {
    expect(actual.pixelPoints.slice(2 * reference.points.length).every(Number.isNaN)).toBe(true);
  }
  return reference;
}

it('points into SAM foreground, suppresses true duplicates, and rewrites all status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createTinyCLIPPointingScene();
  const fixture = buildPointingGraph(device, scene);
  try {
    const first = await fixture.run();
    expectOracle(first, scene);
    expect(first.points.slice(12)).toEqual(Array(4).fill(FLOAT_TAIL));
    expect(first.instance[2]).toBe(UINT_TAIL);
    expect(first.confidence[2]).toBe(FLOAT_TAIL);

    scene.masks![1]!.values.fill(1);
    fixture.update();
    const filled = await fixture.run();
    expectOracle(filled, scene);
    expect(filled.points.slice(8, 10)).toEqual([3, 3]);
    expect(filled.status.complete).toBe(1);

    fillPointingMaskWithHole(scene);
    fixture.update();
    const withHole = await fixture.run();
    expectOracle(withHole, scene);
    expect(withHole.points.slice(4, 6)).toEqual([2, 4]);

    scene.detectorComplete = false;
    fixture.update();
    const uncertifiedDetector = await fixture.run();
    expectOracle(uncertifiedDetector, scene);
    expect(uncertifiedDetector.points).toEqual(withHole.points);
    expect(uncertifiedDetector.instance).toEqual(withHole.instance);
    expect(uncertifiedDetector.confidence).toEqual(withHole.confidence);
    expect(uncertifiedDetector.status).toEqual({...withHole.status, invalidCount: 0, complete: 0});

    scene.detectorComplete = true;
    if (scene.query.kind !== 'tinyclip') throw new Error('Expected the TinyCLIP fixture');
    scene.query.embedding = [0, 1];
    fixture.update();
    const orthogonalQuery = await fixture.run();
    expectOracle(orthogonalQuery, scene);
    expect(orthogonalQuery.instance.slice(0, 2)).toEqual([4, 2]);
    expect(orthogonalQuery.status.complete).toBe(1);

    scene.query.embedding = [1, 0];
    scene.masks![1]!.complete = false;
    fixture.update();
    expectOracle(await fixture.run(), scene);

    // Keep the foreground pixels but invalidate one logit. It cannot suppress a good row.
    (scene.masks![0]!.values as Float32Array)[0] = NaN;
    fixture.update();
    const beforeInvalidParameters = await fixture.run();
    expectOracle(beforeInvalidParameters, scene);

    fixture.writeInvalidParameters();
    scene.parameters.minimumSimilarity = NaN;
    const invalid = await fixture.run();
    expectOracle(invalid, scene);
    expect(invalid.points).toEqual(beforeInvalidParameters.points);
    expect(invalid.instance).toEqual(beforeInvalidParameters.instance);
    expect(invalid.confidence).toEqual(beforeInvalidParameters.confidence);
  } finally {
    fixture.destroy();
  }
});

it('uses DINOv2 patch validity and robust cosine, and propagates incomplete features without dropping usable rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createDINOv2PointingScene();
  const fixture = buildPointingGraph(device, scene);
  try {
    const overflow = await fixture.run();
    expectOracle(overflow, scene);
    expect(overflow.instance[0]).toBe(1);

    if (scene.query.kind !== 'dinov2') throw new Error('Expected the DINOv2 fixture');
    scene.query.exemplar = [0, Math.fround(1e20)];
    fixture.update();
    const orthogonalQuery = await fixture.run();
    expectOracle(orthogonalQuery, scene);
    expect(orthogonalQuery.instance[0]).toBe(0);

    scene.query.featureComplete = false;
    scene.liveCount = 1;
    fixture.update();
    const incomplete = await fixture.run();
    expectOracle(incomplete, scene);
    expect(incomplete.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 0
    });

    scene.query.featureComplete = true;
    fixture.update();
    const certified = await fixture.run();
    expectOracle(certified, scene);
    expect(certified.points).toEqual(incomplete.points);
    expect(certified.status.complete).toBe(1);

    scene.query.complete = false;
    fixture.update();
    expectOracle(await fixture.run(), scene);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'detector',
  'features'
] as const)('keeps usable rows when the %s certificate is omitted', async source => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createDINOv2PointingScene();
  if (scene.query.kind !== 'dinov2') throw new Error('Expected the DINOv2 fixture');
  scene.liveCount = 1;
  if (source === 'detector') delete scene.detectorComplete;
  else delete scene.query.featureComplete;
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.instance[0]).toBe(0);
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('keeps rational patch centers in the correct half-open box and rejects zero directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createPatchEdgeScene();
  if (scene.query.kind !== 'dinov2') throw new Error('Expected the DINOv2 fixture');
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.instance.slice(0, 2)).toEqual([0, 3]);
    expect(actual.status.invalidCount).toBe(3);
    scene.query.exemplar = [0, 0];
    fixture.update();
    const zeroExemplar = await fixture.run();
    expectOracle(zeroExemplar, scene);
    expect(zeroExemplar.status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      invalidCount: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes an indexable midpoint and excludes a box with subnormal area', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createNarrowBoxScene();
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.instance[0]).toBe(0);
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 1,
      complete: 0
    });
    const [x, y, xNormalized] = actual.points.slice(4, 7);
    const image = Uint8Array.of(23);
    expect(x).toBe(0);
    expect(xNormalized).toBe(0.5);
    expect(image[Math.floor(y) * scene.width + Math.floor(x)]).toBe(23);
  } finally {
    fixture.destroy();
  }
});

it('reports the required point count even when the output has zero capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createTinyCLIPPointingScene();
  scene.capacity = 0;
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.status).toEqual({
      count: 0,
      requiredCount: 2,
      overflow: 1,
      invalidCount: 1,
      complete: 0
    });
    expect(actual.points).toEqual([FLOAT_TAIL, FLOAT_TAIL, FLOAT_TAIL, FLOAT_TAIL]);
    expect(actual.confidence).toEqual([FLOAT_TAIL]);
    expect(actual.instance).toEqual([UINT_TAIL]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  1, 2
] as const)('projects the top-left mask point into a %i-pixel-wide geometry grid', async size => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createPixelCentreScene(size);
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.points.slice(4, 8)).toEqual([0, 0, 0.5 / size, 0.5 / size]);
    const [x, y] = actual.pixelPoints;
    expect(x).toBeGreaterThanOrEqual(0);
    expect(y).toBeGreaterThanOrEqual(0);
    expect(x).toBeLessThanOrEqual(size - 1);
    expect(y).toBeLessThanOrEqual(size - 1);
    if (size === 2) {
      const depth = [1, 10, 100, 1000];
      // Nearest depth follows the cross-view tie rule. Bilinear uses the point-attribute frame.
      const nearest = depth[Math.floor(y + 0.5) * size + Math.floor(x + 0.5)];
      const bilinear =
        depth[0] * (1 - x) * (1 - y) +
        depth[1] * x * (1 - y) +
        depth[2] * (1 - x) * y +
        depth[3] * x * y;
      expect(nearest).toBe(1);
      expect(bilinear).toBe(1);
    }
  } finally {
    fixture.destroy();
  }
});

it('maps crop patch centers to source boxes and ignores a padded patch on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCroppedPatchScene();
  if (scene.query.kind !== 'dinov2' || !scene.query.mapping)
    throw new Error('Expected the crop fixture');
  const fixture = buildPointingGraph(device, scene);
  try {
    const cropped = await fixture.run();
    expectOracle(cropped, scene);
    expect(cropped.instance[0]).toBe(0);
    expect(cropped.confidence[0]).toBeCloseTo(0.880797, 6);
    scene.query.mapping = {
      ...scene.query.mapping,
      tensorContent: {left: 14, top: 0, width: 210, height: 224},
      tensorToSource: [1, 1, 98, 0]
    };
    fixture.update();
    const padded = await fixture.run();
    expectOracle(padded, scene);
    expect(padded.status.count).toBe(1);
    expect(padded.instance[0]).toBe(0);
    expect(padded.confidence[0]).toBeCloseTo(0.598688, 6);
  } finally {
    fixture.destroy();
  }
});

it('uses uploaded Florence phrase proposals and preserves missing confidence and source identity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {result, scene} = createPhrasePointingScene();
  const proposals = packGPUTextPointingPhraseProposals(result, 'chair');
  const fixture = buildPointingGraph(device, scene, proposals);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.instance).toEqual([2, 1]);
    expect(actual.pixelPoints).toEqual([22, 29.5, 0, 0]);
    expect(actual.confidence).toEqual([0.25, NaN]);
    expect(actual.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('uploads an empty Florence selection and publishes a certified empty prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {result, scene} = createPhrasePointingScene();
  scene.boxes = [];
  scene.liveCount = 0;
  scene.masks = undefined;
  scene.query = {kind: 'phrase-selected', sourceRows: [], confidence: []};
  const fixture = buildPointingGraph(
    device,
    scene,
    packGPUTextPointingPhraseProposals(result, 'lamp')
  );
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.status).toEqual({
      count: 0,
      requiredCount: 0,
      invalidCount: 0,
      overflow: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('declares compact native point rows for evaluation and leaves spare rows outside the live prefix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createPixelCentreScene(2);
  scene.boxes = [[0.75, 0, 1.75, 1]];
  scene.masks = undefined;
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expectOracle(actual, scene);
    expect(actual.coordinateConvention).toBe('pixel-centre');
    expect(actual.status.count).toBe(1);
    expect(actual.points.slice(4, 8)).toEqual([0.75, 0, 0.625, 0.25]);
    expect(actual.points.slice(8)).toEqual([FLOAT_TAIL, FLOAT_TAIL, FLOAT_TAIL, FLOAT_TAIL]);
    const labels = Uint32Array.of(0, 1, 0, 0);
    const [x, y] = actual.points.slice(4, 6);
    expect(labels[Math.floor(y + 0.5) * scene.width + Math.floor(x + 0.5)]).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('publishes the native midpoint of actual Florence grounding IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tokenizer = new BytePairTokenizer({
    model: {type: 'BPE', vocab: {cat: 8729}, merges: []},
    added_tokens: getFlorence2BaseAddedTokens()
  });
  const decoded = decodeFlorence2Boxes(tokenizer, '<OD>', [8729, 50279, 50289, 50282, 50292, 2], {
    width: 1000,
    height: 1000
  });
  const proposals = packGPUTextPointingPhraseProposals(
    getFlorence2TextPointingProposals(decoded),
    'cat'
  );
  const scene = {
    ...createSourceOrderScene([0]),
    width: 1000,
    height: 1000,
    liveCount: 1,
    capacity: 1
  };
  const fixture = buildPointingGraph(device, scene, proposals);
  try {
    const actual = await fixture.run();
    expect(actual.pixelPoints).toEqual([11.5, 21.5]);
    expect(actual.points.slice(4, 6)).toEqual([11.5, 21.5]);
    expect(actual.pixelPoints.map(value => Math.floor(value + 0.5))).toEqual([12, 22]);
    expect(actual.instance).toEqual([0]);
    expect(actual.confidence[0]).toBeNaN();
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('keeps contained boxes whose exact IoU is the strict cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createSourceOrderScene([0, 1]);
  const width = Math.fround(0.7);
  scene.boxes = [
    [0, 0, width, 2],
    [0, 0, width, 1]
  ];
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    // Containment and equal width make the exact ratio 1/2 for the stored box words.
    expect(actual.instance).toEqual([0, 1]);
    expect(actual.status).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('suppresses a contained box whose exact outer span makes IoU exceed the cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createSourceOrderScene([0, 1]);
  scene.width = 2;
  scene.boxes = [
    [2 ** -24, 2 ** -24, 2, 2],
    [1, 1, 2, 2]
  ];
  scene.parameters.intersectionOverUnionThreshold = 0.25;
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    // Containment gives a unit intersection and union (2 - 2^-24)^2.
    expect(actual.instance).toEqual([0, UINT_TAIL]);
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });

    // The exact ratio now lies above 0.25 but below its rounding midpoint. Both
    // boxes survive the strict comparison against correctly rounded float32 IoU.
    scene.boxes = [
      [0, 2 ** -25, 2, 2],
      [1, 1, 2, 2]
    ];
    fixture.update();
    const roundedEqual = await fixture.run();
    expect(roundedEqual.instance).toEqual([0, 1]);
    expect(roundedEqual.status).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
    expectOracle(roundedEqual, scene);
  } finally {
    fixture.destroy();
  }
});

it('keeps the lowest original source row across tied packed permutations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sourceRows = [9, 2];
  const scene = createSourceOrderScene(sourceRows);
  const fixture = buildPointingGraph(device, scene);
  try {
    for (const order of [
      [9, 2],
      [2, 9],
      [9, 2]
    ]) {
      sourceRows.splice(0, 2, ...order);
      fixture.update();
      const actual = await fixture.run();
      expect(actual.instance).toEqual([2, UINT_TAIL]);
      expect(actual.confidence).toEqual([NaN, FLOAT_TAIL]);
      expect(actual.status).toEqual({
        count: 1,
        requiredCount: 1,
        overflow: 0,
        invalidCount: 0,
        complete: 1
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the native midpoint just below a half-pixel boundary in both geometry ports', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = buildPointingGraph(device, createMidpointBoundaryScene());
  try {
    const actual = await fixture.run();
    expect(actual.points.slice(4, 6)).toEqual([0.4999999701976776, 0]);
    expect(actual.pixelPoints).toEqual([0.4999999701976776, 0]);
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes consistent native, normalized and Molmo coordinates around pixel edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMidpointBoundaryScene();
  scene.width = 3;
  const fixture = buildPointingGraph(device, scene);
  try {
    const first = await fixture.run();
    const row = first.points.slice(4, 8);
    expect(row).toEqual([0.4999999701976776, 0, 0.3333333134651184, 0.5]);
    expect(first.pixelPoints).toEqual([row[0], row[1]]);
    const molmo = getGPUTextPointingMolmoPoint(row, 2);
    expect(molmo).toEqual({
      mm_ix: 2,
      x: 0.9999999701976776,
      y: 0.5,
      x_norm: 0.3333333134651184,
      y_norm: 0.5
    });
    expect(Math.floor(molmo.x)).toBe(0);
    expect(Math.floor(molmo.x_norm * 3)).toBe(0);

    scene.boxes = [[2 - 2 ** -23, 0, 2, 1]];
    fixture.update();
    const adjacent = await fixture.run();
    expectOracle(adjacent, scene);
    expect(adjacent.pixelPoints).toEqual([1.4999998807907104, 0]);
    expect(Math.floor(adjacent.pixelPoints[0] + 0.5)).toBe(1);
    expect(Math.floor(adjacent.points[6] * 3)).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('rejects a DINO cosine rounded to the wrong sign in both channel orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCancellingCosineScene();
  if (scene.query.kind !== 'dinov2') throw new Error('Expected DINOv2 scene');
  scene.query.exemplar = [1, 1, 1, 1];
  scene.query.patches = [[1, -(2 ** -26), -1, 2 ** -27]];
  const fixture = buildPointingGraph(device, scene);
  try {
    const cases = [
      {exemplar: [1, 1, 1, 1], patch: [1, -(2 ** -26), -1, 2 ** -27]},
      {exemplar: [1, 1, 1, 1], patch: [1, -1, -(2 ** -26), 2 ** -27]},
      {
        exemplar: [0, 1, Math.fround(0.7), 1],
        patch: [1, 0, Math.fround(0.8), -Math.fround(Math.fround(0.7) * Math.fround(0.8))]
      }
    ];
    for (const {exemplar, patch} of cases) {
      scene.query.exemplar = exemplar;
      scene.query.patches = [patch];
      fixture.update();
      const actual = await fixture.run();
      // The first two orders leave -2^-27. In the last case the rounded product
      // cancels, but the exact product is 3.5762788286319847e-9 below it.
      expect(actual.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        invalidCount: 0,
        complete: 1
      });
      expect(actual.pixelPoints).toEqual([NaN, NaN]);
      expect(actual.instance).toEqual([UINT_TAIL]);
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects negative cosine at zero cutoff in both channel orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createCancellingCosineScene();
  if (scene.query.kind !== 'dinov2') throw new Error('Expected DINOv2 scene');
  const fixture = buildPointingGraph(device, scene);
  try {
    for (const smallTermFirst of [true, false]) {
      const small = 2 ** -13;
      scene.query.exemplar = smallTermFirst ? [1, small, 1] : [1, 1, small];
      scene.query.patches = [smallTermFirst ? [1, -small, -1] : [1, -1, -small]];
      fixture.update();
      const actual = await fixture.run();
      // The unit products cancel and the third product is -2^-26.
      expect(actual.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        invalidCount: 0,
        complete: 1
      });
      expect(actual.pixelPoints).toEqual([NaN, NaN]);
      expect(actual.instance).toEqual([UINT_TAIL]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  'tinyclip',
  'dinov2',
  'phrase-selected'
] as const)('replays 24 seeded %s scenes against independent geometry, ranking and status', async kind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = createSeededPointingCases(kind);
  const current = {...cases[0].scene};
  const fixture = buildPointingGraph(device, current);
  try {
    await fixture.run();
    const initial = await fixture.readOutputWords();
    for (const {scene, expected} of cases) {
      Object.assign(current, scene);
      fixture.update();
      const actual = await fixture.run();
      expect(actual.status).toEqual(expected.status);
      for (const [row, point] of expected.points.entries()) {
        expect(actual.instance[row]).toBe(point.instance);
        expect(actual.pixelPoints.slice(row * 2, row * 2 + 2)).toEqual(point.point.slice(0, 2));
        expect(actual.points.slice(4 + row * 4, 6 + row * 4)).toEqual(point.point.slice(0, 2));
        // In this dyadic fixture, the coordinates and edge shift are exact. Normalization
        // has one division (WGSL allows 2.5 ULP); the unit-scale bound is 3 * 2^-23.
        for (const axis of [2, 3]) {
          expect(
            Math.abs(actual.points[4 + row * 4 + axis] - point.point[axis])
          ).toBeLessThanOrEqual(3 * 2 ** -23);
        }
        if (Number.isNaN(point.confidence)) {
          expect(actual.confidence[row]).toBeNaN();
        } else {
          // Length uses two squares, an addition and sqrt on components in [1/4, 7/8].
          // Allow 16 unit roundoffs for cosine, 1/4-Lipschitz sigmoid and shader exp/divide.
          expect(Math.abs(actual.confidence[row] - point.confidence)).toBeLessThanOrEqual(
            16 * 2 ** -24
          );
        }
      }
      expect(actual.pixelPoints.slice(2 * expected.status.count).every(Number.isNaN)).toBe(true);
    }
    Object.assign(current, cases[0].scene);
    fixture.update();
    await fixture.run();
    expect(await fixture.readOutputWords()).toEqual(initial);
  } finally {
    fixture.destroy();
  }
});

it('points at the last pixel of the largest declared image axis with a one-box dispatch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMidpointBoundaryScene();
  scene.width = 16_384;
  scene.boxes = [[16_383.5, 0, 16_384, 1]];
  const fixture = buildPointingGraph(device, scene);
  try {
    const actual = await fixture.run();
    expect(actual.pixelPoints).toEqual([16_383, 0]);
    expect(actual.points.slice(4)).toEqual([16_383, 0, 1 - 2 ** -15, 0.5]);
    expect(actual.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('matches exhaustive mask clearance on 24 seeded replays of one asymmetric image', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 9;
  const height = 6;
  const values = new Float32Array(width * height);
  const mask = {values, complete: true};
  const scene: PointingScene = {
    ...createPixelCentreScene(1),
    width,
    height,
    boxes: [[0, 0, width, height]],
    masks: [mask]
  };
  const fixture = buildPointingGraph(device, scene);
  try {
    let seed = 0xd5912437;
    for (let frame = 0; frame < 24; frame++) {
      for (let pixel = 0; pixel < values.length; pixel++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        values[pixel] = seed >>> 28 < 12 ? 1 : -1;
      }
      mask.complete = frame !== 3;
      if (frame === 0) values.fill(0);
      if (frame === 1) {
        values.fill(-1);
        values[width + 7] = 1;
      }
      if (frame === 2) values.fill(1);
      if (frame === 4) values[8] = Infinity;
      fixture.update();
      const actual = await fixture.run();
      // The oracle enumerates distances to every background and exterior cell and selects
      // the earliest row-major maximizer. Squared integer distances here are exact.
      expectOracle(actual, scene);
      if (frame === 1) expect(actual.pixelPoints.slice(0, 2)).toEqual([7, 1]);
      if (frame === 2) expect(actual.pixelPoints.slice(0, 2)).toEqual([2, 2]);
    }
  } finally {
    fixture.destroy();
  }
});
