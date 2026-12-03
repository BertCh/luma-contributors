// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {
  addPromptExtractionImageRecipe,
  addPromptExtractionRecipe,
  getGPUPromptExtractionParameterValues
} from '../../../src/raster-analysis/prompt-extraction/index';
import {createPromptExtractionMaskNode} from '../../../src/raster-analysis/prompt-extraction/prompt-extraction-kernels';
import {getMobileSAMOutputSizes} from '../../../src/raster-analysis/segment-anything/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {polygonizeMaskOnCPU} from '../mask-polygons/mask-polygons-oracle';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  band,
  getSyntheticImageChannel,
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from '../segment-anything/mobile-sam-test-data';
import reference from '../segment-anything/synthetic-mobile-sam.json';
import {
  createPromptExtractionTestOutput,
  PROMPT_TEST_BOX,
  PROMPT_TEST_EDGE_REPLAY,
  PROMPT_TEST_GRID,
  PROMPT_TEST_MIXED,
  PROMPT_TEST_ORIGIN,
  thresholdPromptMasksOnCPU
} from './prompt-extraction-oracle';

const OUTPUT_SENTINEL = 0x42424242;

function createOutputFixture(
  device: Device,
  graph: GPUCommandGraph,
  owned: {destroy(): void}[],
  id: string,
  cellCount: number,
  polygonCapacity = cellCount
) {
  const buffers = new Map<string, Buffer>();
  const output = createPromptExtractionTestOutput(
    (name, format, length) => {
      const buffer = createOutputBuffer(device, length * (format === 'float32x2' ? 2 : 1));
      buffers.set(name, buffer);
      owned.push(buffer);
      return importGraphBuffer(graph, `${id}-${name}`, buffer, format, length);
    },
    cellCount,
    polygonCapacity
  );
  const fixture = {
    output,
    integers: (name: string, length?: number) => readUint32(buffers.get(name)!, length),
    floats: (name: string, length?: number) => readFloat32(buffers.get(name)!, length),
    seedStatusAndOffsets() {
      for (const name of [
        ...MASK_POLYGON_STATUS_FIELDS,
        'mask-complete',
        'prompt-approximation',
        'polygon-offsets',
        'ring-offsets'
      ]) {
        buffers.get(name)!.write(Uint32Array.of(OUTPUT_SENTINEL));
      }
    }
  };
  fixture.seedStatusAndOffsets();
  return fixture;
}

type OutputFixture = ReturnType<typeof createOutputFixture>;

async function readPolygonStatus(fixture: OutputFixture) {
  return (await Promise.all(MASK_POLYGON_STATUS_FIELDS.map(name => fixture.integers(name)))).flat();
}

async function expectEmptyResult(fixture: OutputFixture, cellCount: number, complete: 0 | 1) {
  expect(await fixture.integers('values')).toEqual(new Array(cellCount).fill(0));
  expect(await fixture.integers('validity')).toEqual(new Array(cellCount).fill(complete));
  expect(await fixture.integers('mask-complete')).toEqual([complete]);
  expect(await readPolygonStatus(fixture)).toEqual([0, 0, 0, 0, 0, 0, 0, complete]);
  expect(await fixture.integers('polygon-offsets', 1)).toEqual([0]);
  expect(await fixture.integers('ring-offsets', 1)).toEqual([0]);
}

it('encodes RGB once and reuses the cache across submissions for mixed and box-only prompts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = PROMPT_TEST_GRID;
  const cellCount = grid.width * grid.height;
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  const {embedding: embeddingLength} = getMobileSAMOutputSizes(
    grid,
    0,
    false,
    false,
    configuration
  );
  const owned: {destroy(): void}[] = [];
  const own = <Resource extends {destroy(): void}>(resource: Resource) => {
    owned.push(resource);
    return resource;
  };
  let encoding: CompiledGPUCommandGraph | undefined;
  let decoding: CompiledGPUCommandGraph | undefined;
  try {
    const encoderGraph = new GPUCommandGraph(device, {id: 'prompt-encode'});
    const decoderGraph = new GPUCommandGraph(device, {id: 'prompt-decode'});
    const weightBuffers = Object.entries(getSyntheticMobileSAMWeights().groups).map(
      ([name, values]) => [name, own(createInputBuffer(device, values)), values.length] as const
    );
    const importWeights = (graph: GPUCommandGraph) =>
      Object.fromEntries(
        weightBuffers.map(([name, buffer, length]) => [
          name,
          importGraphBuffer(graph, name, buffer, 'float32', length)
        ])
      );
    const rgb = ([0, 1, 2] as const).map(channel =>
      band(
        importGraphBuffer(
          encoderGraph,
          `rgb-${channel}`,
          own(createInputBuffer(device, getSyntheticImageChannel(channel))),
          'float32',
          cellCount
        )
      )
    );
    const embedding = own(createOutputBuffer(device, embeddingLength));
    const encodeComplete = own(createOutputBuffer(device, 1));
    const importCacheViews = (graph: GPUCommandGraph) => ({
      embedding: importGraphBuffer(graph, 'embedding', embedding, 'float32', embeddingLength),
      status: {complete: importGraphBuffer(graph, 'encode-complete', encodeComplete, 'uint32', 1)}
    });
    const {cache} = addPromptExtractionImageRecipe(encoderGraph, {
      grid,
      configuration,
      weights: importWeights(encoderGraph),
      image: [rgb[0], rgb[1], rgb[2]],
      output: importCacheViews(encoderGraph)
    }).outputs;
    encoding = encoderGraph.compile();
    submitGraph(device, encoding);
    expect(await readUint32(encodeComplete)).toEqual([1]);
    encoding.destroy();
    encoding = undefined;

    const mixedWords = getGPUPromptExtractionParameterValues(cache.grid, PROMPT_TEST_MIXED);
    // A nonzero offset past a storage alignment boundary exercises all mixed-format subviews.
    const firstPromptWord = 65;
    const paddedWords = new Uint32Array(firstPromptWord + mixedWords.length);
    paddedWords.set(mixedWords, firstPromptWord);
    const mixedParameters = own(
      new GPUParameterBuffer(device, {
        id: 'mixed-prompt-words',
        format: 'uint32',
        length: paddedWords.length,
        values: paddedWords
      })
    );
    const mixedView = decoderGraph.createDataView(
      mixedParameters.importToGraph(decoderGraph).buffer,
      {
        format: 'uint32',
        byteOffset: firstPromptWord * 4,
        length: mixedWords.length
      }
    );
    const boxThreshold = 0.0114;
    const boxWords = getGPUPromptExtractionParameterValues(cache.grid, {
      box: PROMPT_TEST_BOX,
      threshold: boxThreshold
    });
    const boxParameters = own(
      new GPUParameterBuffer(device, {
        id: 'box-prompt-words',
        format: 'uint32',
        length: boxWords.length,
        values: boxWords
      })
    );
    const mixed = createOutputFixture(device, decoderGraph, owned, 'mixed', cellCount);
    const boxOnly = createOutputFixture(device, decoderGraph, owned, 'box-only', cellCount, 0);
    const shared = {
      cache: {...cache, ...importCacheViews(decoderGraph)},
      weights: importWeights(decoderGraph)
    };
    const mixedResult = addPromptExtractionRecipe(decoderGraph, {
      ...shared,
      id: 'mixed',
      pointCount: 2,
      hasBox: true,
      multimask: true,
      parameters: mixedView,
      output: mixed.output
    });
    addPromptExtractionRecipe(decoderGraph, {
      ...shared,
      id: 'box-only',
      hasBox: true,
      parameters: boxParameters.importToGraph(decoderGraph),
      output: boxOnly.output
    });
    expect(mixedResult.outputs.mask.grid).toEqual(grid);
    expect(mixedResult.outputs.polygonLocalOrigin).toEqual(PROMPT_TEST_ORIGIN);
    decoding = decoderGraph.compile();
    submitGraph(device, decoding);

    const mixedReference = reference.cases.find(
      prompt => prompt.name === 'points-and-box'
    )!.outputs;
    const boxReference = reference.cases.find(prompt => prompt.name === 'box-only')!.outputs;
    const expectedMixed = thresholdPromptMasksOnCPU(
      mixedReference.maskLogits,
      mixedReference.iou,
      cellCount,
      PROMPT_TEST_MIXED.threshold!
    );
    const expectedBox = thresholdPromptMasksOnCPU(
      boxReference.maskLogits,
      boxReference.iou,
      cellCount,
      boxThreshold
    );
    // These interior thresholds are separated from all selected fixture logits by > 9e-4.
    // Require both classes and distinct masks so a constant mask or reused prior mask fails.
    expect(expectedMixed.values).toContain(0);
    expect(expectedMixed.values).toContain(1);
    expect(expectedBox.values).toContain(0);
    expect(expectedBox.values).toContain(1);
    expect(expectedMixed.values).not.toEqual(expectedBox.values);
    for (const [fixture, expected] of [
      [mixed, expectedMixed],
      [boxOnly, expectedBox]
    ] as const) {
      expect(await fixture.integers('values')).toEqual(expected.values);
      expect(await fixture.integers('validity')).toEqual(expected.validity);
      expect(await fixture.integers('mask-complete')).toEqual([1]);
    }

    const expectedPolygons = polygonizeMaskOnCPU({
      grid,
      ...expectedMixed,
      noDataValue: 0,
      localOrigin: PROMPT_TEST_ORIGIN
    });
    const expectedBoxPolygons = polygonizeMaskOnCPU({
      grid,
      ...expectedBox,
      noDataValue: 0,
      localOrigin: PROMPT_TEST_ORIGIN
    });
    expect(expectedBoxPolygons.length).toBeGreaterThan(0);
    const boxRings = expectedBoxPolygons.flatMap(polygon => polygon.rings);
    const boxVertexCount = boxRings.reduce((count, ring) => count + ring.positions.length, 0);
    expect(await readPolygonStatus(boxOnly)).toEqual([
      0,
      expectedBoxPolygons.length,
      0,
      boxRings.length,
      0,
      boxVertexCount,
      1,
      0
    ]);
    expect(await boxOnly.integers('polygon-offsets')).toEqual([0]);
    expect(await boxOnly.integers('ring-offsets', 1)).toEqual([0]);

    const polygonOffsets = [0];
    const ringOffsets = [0];
    const positions: number[] = [];
    for (const polygon of expectedPolygons) {
      for (const ring of polygon.rings) {
        positions.push(...ring.positions.flat());
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    const ringCount = ringOffsets.length - 1;
    const vertexCount = positions.length / 2;
    expect(await readPolygonStatus(mixed)).toEqual([
      expectedPolygons.length,
      expectedPolygons.length,
      ringCount,
      ringCount,
      vertexCount,
      vertexCount,
      0,
      1
    ]);
    expect(expectedPolygons.length).toBeGreaterThan(0);
    expect(await mixed.integers('prompt-approximation')).toEqual([0]);
    expect(await mixed.integers('polygon-offsets', polygonOffsets.length)).toEqual(polygonOffsets);
    expect(await mixed.integers('ring-offsets', ringOffsets.length)).toEqual(ringOffsets);
    expect(await mixed.integers('class-values', expectedPolygons.length)).toEqual(
      expectedPolygons.map(() => 1)
    );
    expect(await mixed.integers('source-rows', expectedPolygons.length)).toEqual(
      expectedPolygons.map(polygon => polygon.sourceRow)
    );
    // The relative affine axes and lattice vertices are exactly representable for this case.
    expect(await mixed.floats('positions', positions.length)).toEqual(positions);
    expect(await mixed.floats('area', expectedPolygons.length)).toEqual(
      expectedPolygons.map(polygon => polygon.cellCount * 8)
    );

    const {threshold, coordinates, foregroundRows} = PROMPT_TEST_EDGE_REPLAY;
    const replayPrompt = {...PROMPT_TEST_MIXED, threshold};
    const expectedBeforeEdit = thresholdPromptMasksOnCPU(
      mixedReference.maskLogits,
      mixedReference.iou,
      cellCount,
      threshold
    );
    const editedForeground = new Set(foregroundRows);
    const expectedEditedValues = Array.from({length: cellCount}, (_, row) =>
      Number(editedForeground.has(row))
    );
    // At the same threshold the edited click adds source cell 109 to the foreground.
    expect(expectedBeforeEdit.values[109]).toBe(0);
    expect(expectedEditedValues[109]).toBe(1);
    mixedParameters.write(
      getGPUPromptExtractionParameterValues(cache.grid, replayPrompt),
      firstPromptWord
    );
    submitGraph(device, decoding);
    expect(await mixed.integers('values')).toEqual(expectedBeforeEdit.values);
    expect(await mixed.integers('validity')).toEqual(expectedBeforeEdit.validity);
    expect(await mixed.integers('prompt-approximation')).toEqual([0]);

    const edited = getGPUPromptExtractionParameterValues(cache.grid, {
      ...replayPrompt,
      points: [{coordinates, label: 1}, PROMPT_TEST_MIXED.points![1]]
    });
    mixedParameters.write(edited, firstPromptWord);
    submitGraph(device, decoding);
    expect(await mixed.integers('values')).toEqual(expectedEditedValues);
    expect(await mixed.integers('validity')).toEqual(expectedBeforeEdit.validity);
    expect(await mixed.integers('prompt-approximation')).toEqual([1]);
    expect(await mixed.integers('complete')).toEqual([1]);

    expect(await readUint32(encodeComplete)).toEqual([1]);
    encodeComplete.write(Uint32Array.of(0));
    submitGraph(device, decoding);
    await expectEmptyResult(mixed, cellCount, 0);
    await expectEmptyResult(boxOnly, cellCount, 0);
    expect(await mixed.integers('prompt-approximation')).toEqual([1]);

    encodeComplete.write(Uint32Array.of(1));
    submitGraph(device, decoding);
    expect(await mixed.integers('values')).toEqual(expectedEditedValues);
    expect(await mixed.integers('validity')).toEqual(expectedBeforeEdit.validity);
    expect(await mixed.integers('complete')).toEqual([1]);

    mixedParameters.write(mixedWords, firstPromptWord);
    submitGraph(device, decoding);
    expect(await mixed.integers('values')).toEqual(expectedMixed.values);
    expect(await mixed.integers('count')).toEqual([expectedPolygons.length]);
    mixed.seedStatusAndOffsets();
    const invalid = mixedWords.slice();
    invalid[6] = 2; // Corrupt the negative click label immediately after a nonempty result.
    mixedParameters.write(invalid, firstPromptWord);
    submitGraph(device, decoding);
    await expectEmptyResult(mixed, cellCount, 0);

    mixedParameters.write(
      getGPUPromptExtractionParameterValues(cache.grid, {...PROMPT_TEST_MIXED, threshold: 1}),
      firstPromptWord
    );
    submitGraph(device, decoding);
    await expectEmptyResult(mixed, cellCount, 1);
    expect(await mixed.integers('prompt-approximation')).toEqual([0]);
  } finally {
    decoding?.destroy();
    encoding?.destroy();
    for (const resource of owned.reverse()) resource.destroy();
  }
}, 120_000);

it('uses the highest score even when it is negative, keeps the first tie, and thresholds strictly', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const logits = [5, 5, 5, 5, -0.5, 0.25, 0.5, Infinity, -1, -1, -1, -1];
  const scores = [-3, -1, -1];
  const expected = thresholdPromptMasksOnCPU(logits, scores, 4, 0.25);
  const result = await harness.run({
    getCommandNodes: graph => [
      createPromptExtractionMaskNode(graph, 'mask-unit', {
        parameters: harness.integers(new Uint32Array(Float32Array.of(0.25).buffer)),
        maskLogits: harness.floats(logits),
        iou: harness.floats(scores),
        decodeComplete: harness.integers([1]),
        values: harness.output('values', 'uint32', 4),
        validity: harness.output('validity', 'uint32', 4)
      })
    ]
  });
  expect(result['values']).toEqual(expected.values);
  expect(result['validity']).toEqual(expected.validity);
});
