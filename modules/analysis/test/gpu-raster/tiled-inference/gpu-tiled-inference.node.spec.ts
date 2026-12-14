// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {createRequire} from 'node:module';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {ScalarData, WgslExec, WgslParser} from 'wgsl_reflect';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {resolveImageDenseFeaturesProps} from '../../../src/raster-analysis/image-dense-features/gpu-image-dense-features';
import {
  IMAGE_DENSE_FEATURES_SMALL_MODEL,
  getImageDenseFeaturesWeightLayout
} from '../../../src/raster-analysis/image-dense-features/index';
import {createImageDenseFeaturesNodes} from '../../../src/raster-analysis/image-dense-features/image-dense-features-nodes';
import {resolveImageDenseFeaturesModel} from '../../../src/raster-analysis/image-dense-features/image-dense-features-parameters';
import {
  createImageDenseFeaturesPlan,
  getImageDenseFeaturesStepStorage
} from '../../../src/raster-analysis/image-dense-features/image-dense-features-plan';
import {
  GPUTiledInference,
  getGPUTiledInferenceCalibrationParameterValues,
  planGPUTiledInference,
  type GPUTiledInferenceModel,
  type GPUTiledInferenceProps
} from '../../../src/raster-analysis/tiled-inference/index';
import {
  createTileBlendNode,
  createTileFinalizeNode
} from '../../../src/raster-analysis/tiled-inference/tiled-inference-kernels';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {convolveOnCPU, stitchOnCPU, type OracleOptions} from './tiled-inference-oracle';

function fixture(graph = new GPUCommandGraph(createNullWebGPUDevice())) {
  const grid = {
    width: 11,
    height: 7,
    affine: [2, 3, 10, -1, -4, 20] as const,
    pixelInterpretation: 'area' as const
  };
  const cellCount = grid.width * grid.height;
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const model: GPUTiledInferenceModel = {
    receptiveFieldRadius: 1,
    predictionChannelCount: 1,
    maximumCommandNodeCount: 1,
    scratchByteLengths: [4],
    addTileToGraph(tileGraph, tile) {
      tileGraph.add(
        createWGSLKernelNode(tileGraph, {
          id: `${tile.id}-model`,
          operation: 'TiledInferenceTestModel',
          invocationCount: tile.prediction.length,
          bindings: [
            {name: 'sourceValues', view: tile.input, type: 'f32', access: 'read'},
            {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
          ],
          body: 'predictions[predictionsOffset + index] = sourceValues[sourceValuesOffset + index];'
        })
      );
    }
  };
  const props: GPUTiledInferenceProps = {
    grid,
    tileWidth: 6,
    tileHeight: 6,
    halo: 2,
    maximumTileBatchByteLength: 1180,
    blend: 'cosine',
    model,
    input: [
      {
        id: 'pixels',
        format: 'float32',
        storage: {kind: 'buffer', values: view('input', 'float32', cellCount)},
        validity: view('mask', 'uint32', cellCount),
        scale: 2,
        offset: -1,
        noDataValue: -999
      }
    ],
    output: {
      values: view('values', 'float32', cellCount),
      weightSum: view('weight', 'float32', cellCount),
      validity: view('validity', 'uint32', cellCount),
      labels: view('labels', 'uint32', cellCount),
      status: {
        tileCount: view('tiles', 'uint32', 1),
        batchCount: view('batches', 'uint32', 1),
        budgetLimitedBatchCount: view('limited', 'uint32', 1),
        complete: view('complete', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1)
      }
    }
  };
  return {graph, view, props};
}

it('plans row-major, inward-shifted tiles and resolves an out-of-core window on a rotated affine', () => {
  const {props} = fixture();
  const plan = planGPUTiledInference(props);
  expect([plan.strideX, plan.strideY, plan.tileColumns, plan.tileRows, plan.tileCount]).toEqual([
    2, 2, 4, 2, 8
  ]);
  expect(Array.from({length: plan.tileCount}, (_, index) => plan.getTile(index).bounds)).toEqual([
    [0, 0, 6, 6],
    [2, 0, 8, 6],
    [4, 0, 10, 6],
    [5, 0, 11, 6],
    [0, 1, 6, 7],
    [2, 1, 8, 7],
    [4, 1, 10, 7],
    [5, 1, 11, 7]
  ]);
  const window = plan.getWindow([9, 1, 10, 2]);
  expect(window.tileBounds).toEqual([2, 0, 4, 2]);
  expect(window.inputBounds).toEqual([4, 0, 11, 7]);
  expect(window.outputGrid.affine).toEqual([2, 3, 31, -1, -4, 7]);
  expect(plan.getTile(7).grid.affine).toEqual([2, 3, 23, -1, -4, 11]);
  expect(() => plan.getTile(8)).toThrow(/tiled-inference tile index .*\[0, 7\]/);
  expect(() => plan.getWindow([11, 0, 12, 1])).toThrow(/tiled-inference outputBounds.left/);
  expect(() => plan.getWindow([0, 7, 1, 8])).toThrow(/tiled-inference outputBounds.top/);
  expect(() => plan.getWindow([1, 0, 1, 1])).toThrow(/tiled-inference outputBounds.right/);
  expect(() => plan.getWindow([0, 1, 1, 1])).toThrow(/tiled-inference outputBounds.bottom/);
  const large = planGPUTiledInference({
    ...props,
    grid: {...props.grid, width: 100000, height: 100000}
  });
  expect(large.tileCount).toBeGreaterThan(1000000000);
  expect(large.getWindow([99999, 99999, 100000, 100000]).inputBounds).toEqual([
    99994, 99994, 100000, 100000
  ]);
  expect(
    planGPUTiledInference({...props, grid: {...props.grid, width: 2, height: 1}}).getTile(0).bounds
  ).toEqual([0, 0, 2, 1]);
});

it('plans just the one context-safe tile for a central pixel under a large halo', () => {
  const {graph, props, view} = fixture();
  const grid = {...props.grid, width: 257, height: 257};
  const plan = planGPUTiledInference({
    grid,
    tileWidth: 129,
    tileHeight: 129,
    halo: 64,
    receptiveFieldRadius: 64
  });
  const outputBounds = [128, 128, 129, 129] as const;
  const window = plan.getWindow(outputBounds);
  expect(plan.tileCount).toBe(16641);
  expect(window.tileCount).toBe(1);
  expect(window.tileBounds).toEqual([64, 64, 65, 65]);
  expect(window.inputBounds).toEqual([64, 64, 193, 193]);
  expect([window.inputGrid.width, window.inputGrid.height]).toEqual([129, 129]);
  const contributor = new GPUTiledInference({
    ...props,
    grid,
    tileWidth: 129,
    tileHeight: 129,
    halo: 64,
    outputBounds,
    maximumTileBatchByteLength: 129 * 129 * 12 + 8,
    model: {...props.model, receptiveFieldRadius: 64},
    input: [
      {
        id: 'central-source',
        format: 'float32',
        storage: {kind: 'buffer', values: view('central-input', 'float32', 129 * 129)}
      }
    ],
    output: {
      ...props.output,
      values: view('central-values', 'float32', 1),
      weightSum: view('central-weight', 'float32', 1),
      validity: view('central-validity', 'uint32', 1),
      labels: undefined
    }
  });
  expect(contributor.window).toEqual(window);
  expect(contributor.tilesPerBatch).toBe(1);
  expect(contributor.estimatedCommandNodeCount).toBe(7);
  expect(() => graph.add(contributor)).not.toThrow();
});

it('partitions 16,641 radius-zero contributions to one pixel without splitting the window', () => {
  const {props} = fixture();
  const device = createNullWebGPUDevice();
  const grid = {...props.grid, width: 257, height: 257};
  const physicalBuffers = new Map<string, Buffer>();
  function getPartition(index?: number) {
    const graph = new GPUCommandGraph(device);
    function view<Format extends 'float32' | 'uint32'>(id: string, format: Format, length = 1) {
      let physical = physicalBuffers.get(id);
      if (!physical) {
        physical = device.createBuffer({byteLength: length * 4, usage: Buffer.STORAGE});
        physicalBuffers.set(id, physical);
      }
      const handle = graph.importBuffer(
        {id, byteLength: length * 4, usage: Buffer.STORAGE},
        physical
      );
      return graph.createDataView(handle, {format, length});
    }
    const contributor = new GPUTiledInference({
      ...props,
      grid,
      tileWidth: 129,
      tileHeight: 129,
      halo: 64,
      blend: 'none',
      outputBounds: [128, 128, 129, 129],
      maximumTileBatchByteLength: 129 * 129 * 12 + 4,
      graphPartition:
        index === undefined ? undefined : {index, correction: view('correction', 'float32')},
      model: {...props.model, receptiveFieldRadius: 0, scratchByteLengths: []},
      input: [
        {
          id: 'input',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: view('input', 'float32', 257 * 257)
          }
        }
      ],
      output: {
        values: view('values', 'float32'),
        weightSum: view('weight-sum', 'float32'),
        validity: view('validity', 'uint32'),
        status: {
          tileCount: view('tile-count', 'uint32'),
          batchCount: view('batch-count', 'uint32'),
          budgetLimitedBatchCount: view('budget-limited', 'uint32'),
          complete: view('complete', 'uint32'),
          approximation: view('approximation', 'uint32')
        }
      }
    });
    return {graph, contributor};
  }
  try {
    const {graph, contributor} = getPartition();
    expect(contributor.window.tileCount).toBe(16641);
    expect(contributor.graphPartitionCount).toBe(3);
    expect(contributor.tilesPerBatch).toBe(1);
    expect(() => graph.add(contributor)).toThrow(/graphPartition is required/);
    const last = getPartition(2);
    const nodes = last.contributor.getCommandNodes(last.graph);
    expect(nodes).toHaveLength(last.contributor.estimatedCommandNodeCount);
    expect(nodes.length).toBeLessThanOrEqual(32768);
    expect(nodes[0].id).toBe('tiled-inference-tile-13106-extract-0');
    expect(nodes[0].dependsOn).toBeUndefined();
    expect(nodes.at(-2)?.id).toBe('tiled-inference-finalize');
    expect(nodes.at(-1)?.publication?.completeness).toBe('complete');
  } finally {
    for (const buffer of physicalBuffers.values()) buffer.destroy();
    device.destroy();
  }
});

it('accepts command resources whose graph view comes from the CommonJS entry point', () => {
  const require = createRequire(import.meta.url);
  const commonJS: typeof import('@luma.gl/graph/api') = require('@luma.gl/graph/api');
  const graph = new commonJS.GPUCommandGraph(createNullWebGPUDevice());
  const {props} = fixture(graph);
  const view = props.input[0].storage.values;
  expect(view).toBeInstanceOf(commonJS.GPUGraphDataView);
  expect(view).not.toBeInstanceOf(GraphDataView);
  expect(() => graph.add(new GPUTiledInference(props))).not.toThrow();
});

it('schedules the tracked DINO producer with budgeted workspace and all 384 channels', () => {
  const {graph, props, view} = fixture();
  const device = graph.device;
  const dinoModel = {...IMAGE_DENSE_FEATURES_SMALL_MODEL, patchSize: 2, blockCount: 1};
  const grid = {...props.grid, width: 2, height: 2};
  const pixelCount = grid.width * grid.height;
  const {embeddingWidth} = dinoModel;
  const predictionLength = embeddingWidth * pixelCount;
  const layout = getImageDenseFeaturesWeightLayout(dinoModel);
  const steps = createImageDenseFeaturesPlan({
    ...grid,
    model: resolveImageDenseFeaturesModel('dino-test', dinoModel),
    layout,
    masks: [true, true, true],
    initialTokens: false,
    pixelEmbeddings: true,
    patchValidity: false,
    pixelValidity: true
  });
  const workspace = [...new Set(steps.flatMap(getImageDenseFeaturesStepStorage))].filter(
    storage => typeof storage !== 'string' && 'format' in storage
  );
  const scratchByteLengths = [
    embeddingWidth,
    predictionLength,
    pixelCount,
    1,
    ...workspace.map(storage => storage.length)
  ].map(length => length * 4);
  const weightBuffers = layout.bufferLengths.map(length =>
    device.createBuffer({byteLength: length * 4, usage: Buffer.STORAGE})
  );
  try {
    const buffers = weightBuffers.map((buffer, index) =>
      graph.createDataView(
        graph.importBuffer(
          {id: `dino-weights-${index}`, byteLength: buffer.byteLength, usage: Buffer.STORAGE},
          buffer
        ),
        {format: 'float32', length: layout.bufferLengths[index]}
      )
    );
    const input = ['red', 'green', 'blue'].map(id => ({
      id,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view(id, 'float32', pixelCount)}
    }));
    const contributor = new GPUTiledInference({
      ...props,
      grid,
      tileWidth: 2,
      tileHeight: 2,
      halo: 0,
      maximumTileBatchByteLength:
        (6 * pixelCount + 2 * predictionLength) * 4 +
        scratchByteLengths.reduce((total, bytes) => total + bytes, 0),
      input,
      model: {
        predictionChannelCount: embeddingWidth,
        receptiveFieldRadius: 0,
        approximateTiling: true,
        maximumCommandNodeCount: steps.length + 2,
        scratchByteLengths,
        addTileToGraph(tileGraph, tile) {
          const id = `${tile.id}-dino`;
          const imageBand = (channel: number) => ({
            ...input[channel],
            storage: {
              kind: 'buffer' as const,
              values: tileGraph.createDataView(tile.input.buffer, {
                format: 'float32',
                length: pixelCount,
                byteOffset: channel * pixelCount * 4
              })
            },
            validity: tileGraph.createDataView(tile.validity.buffer, {
              format: 'uint32',
              length: pixelCount,
              byteOffset: channel * pixelCount * 4
            })
          });
          const pixels = tileGraph.createDataView(tile.scratch[1].buffer, {
            format: 'float32',
            length: predictionLength
          });
          const plan = resolveImageDenseFeaturesProps({
            id,
            device,
            grid,
            image: [imageBand(0), imageBand(1), imageBand(2)],
            model: dinoModel,
            weights: {layout, buffers},
            output: {
              patchEmbeddings: tileGraph.createDataView(tile.scratch[0].buffer, {
                format: 'float32',
                length: embeddingWidth
              }),
              pixelEmbeddings: pixels,
              pixelValidity: tile.scratch[2],
              status: {complete: tile.scratch[3]}
            }
          });
          const scratchByName = new Map(
            workspace.map(({name, format, length}, index) => [
              name,
              tileGraph.createDataView(tile.scratch[index + 4].buffer, {format, length})
            ])
          );
          const nodes = createImageDenseFeaturesNodes(tileGraph, plan, undefined, ({name}) => {
            const scratchView = scratchByName.get(name);
            if (!scratchView) {
              throw new Error(`Unexpected DINO workspace request: ${name}`);
            }
            scratchByName.delete(name);
            return scratchView;
          });
          expect(scratchByName.size).toBe(0);
          for (const node of nodes) {
            tileGraph.add(node);
          }
          for (const [firstChannel, channelCount] of [
            [0, 256],
            [256, 128]
          ]) {
            tileGraph.add(
              createWGSLKernelNode(tileGraph, {
                id: `${tile.id}-transpose-${firstChannel}`,
                operation: 'TiledInferenceDinoFixture',
                invocationCount: pixelCount * channelCount,
                bindings: [
                  {name: 'pixels', view: pixels, type: 'f32', access: 'read'},
                  {name: 'mask', view: tile.scratch[2], type: 'u32', access: 'read'},
                  {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
                ],
                body: `
let pixel = index % ${pixelCount}u;
let channel = ${firstChannel}u + index / ${pixelCount}u;
if (mask[maskOffset + pixel] != 0u) {
  predictions[predictionsOffset + channel * ${pixelCount}u + pixel] =
    pixels[pixelsOffset + pixel * ${embeddingWidth}u + channel];
}`
              })
            );
          }
        }
      },
      output: {
        ...props.output,
        values: view('dino-values', 'float32', predictionLength),
        weightSum: view('dino-weight', 'float32', pixelCount),
        validity: view('dino-validity', 'uint32', pixelCount),
        labels: view('dino-labels', 'uint32', pixelCount)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const tileId = 'tiled-inference-tile-0';
    expect(kernels.constantsById.get(`${tileId}-stitch`)?.['CHANNEL_COUNT']).toBe(384);
    graph.add(nodes.map(node => ({...node, compile: () => ({encode() {}})})));
    const compiled = graph.compile();
    try {
      const {nodeOrder} = compiled.stats;
      const publication = nodeOrder.indexOf(`${tileId}-dino-publish-pixel`);
      const firstBlock = nodeOrder.indexOf(`${tileId}-transpose-0`);
      const lastBlock = nodeOrder.indexOf(`${tileId}-transpose-256`);
      expect(publication).toBeGreaterThanOrEqual(0);
      expect(firstBlock).toBeGreaterThan(publication);
      expect(lastBlock).toBeGreaterThan(firstBlock);
      expect(nodeOrder.indexOf(`${tileId}-stitch`)).toBeGreaterThan(lastBlock);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of weightBuffers) buffer.destroy();
    device.destroy();
  }
});

it('requires named dimensions, adapter configuration, ports and capacity', () => {
  const {graph, props, view} = fixture();
  const largeGrid = {...props.grid, width: 65536, height: 65536};
  const smallerGrid = {...props.grid, width: 50000, height: 50000};
  const invalid: [Partial<GPUTiledInferenceProps>, RegExp][] = [
    [{grid: undefined!}, /grid must supply raster metadata/],
    [{grid: {...props.grid, width: 0}}, /grid.width .*\[1,/],
    [{grid: {...props.grid, height: 0}}, /grid.height .*\[1,/],
    [
      {grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}},
      /grid.affine must contain six finite values/
    ],
    [
      {grid: {...props.grid, affine: [0, 0, 0, 0, 0, 0]}},
      /grid.affine must have a finite nonzero determinant/
    ],
    [
      {grid: {...props.grid, affine: [1e200, 0, 0, 0, 1e200, 0]}},
      /grid.affine must have a finite nonzero determinant/
    ],
    [{grid: {...props.grid, level: -1}}, /grid.level .*\[0,/],
    [
      {grid: {...props.grid, levelZeroOrigin: [0, Infinity]}},
      /grid.levelZeroOrigin must contain two finite coordinates/
    ],
    [
      {grid: {...props.grid, pixelInterpretation: 'unknown' as 'area'}},
      /grid.pixelInterpretation must be area or point/
    ],
    [
      {
        grid: {...props.grid, width: 0xffffffff, height: 0xffffffff},
        tileWidth: 1,
        tileHeight: 1,
        halo: 0
      },
      /grid tile count/
    ],
    [{tileWidth: 0}, /tileWidth .*\[1,/],
    [{tileHeight: 0}, /tileHeight .*\[1,/],
    [{halo: 3}, /halo .*\[0, 2\]/],
    [{blend: 'unknown' as 'none'}, /blend must be none, linear, cosine or gaussian/],
    [
      {model: {...props.model, tileOriginAlignment: [0, 1]}},
      /model.tileOriginAlignment\[0\] .*\[1,/
    ],
    [
      {model: {...props.model, tileOriginAlignment: [2, 0]}},
      /model.tileOriginAlignment\[1\] .*\[1,/
    ],
    [
      {model: {...props.model, tileOriginAlignment: [2] as never}},
      /model.tileOriginAlignment must contain two positive integer multiples/
    ],
    [
      {model: {...props.model, approximateTiling: 1 as never}},
      /model.approximateTiling must be boolean/
    ],
    [
      {input: [{...props.input[0], calibration: view('short-calibration', 'float32', 1)}]},
      /input\[0\].calibration must have 2 or 4 rows/
    ],
    [{input: undefined!}, /input must be an array/],
    [{input: []}, /input.length .*\[1, 384\]/],
    [{model: undefined!}, /model must supply a tile adapter/],
    [
      {model: {...props.model, predictionChannelCount: 385}},
      /model.predictionChannelCount .*\[1, 384\]/
    ],
    [{model: {...props.model, receptiveFieldRadius: -1}}, /model.receptiveFieldRadius .*\[0,/],
    [
      {model: {...props.model, maximumCommandNodeCount: 0}},
      /model.maximumCommandNodeCount .*\[1, 32768\]/
    ],
    [
      {model: {...props.model, maximumCommandNodeCount: 32768}},
      /model.maximumCommandNodeCount \(one tile\) estimated command node count/
    ],
    [
      {model: {...props.model, addTileToGraph: undefined!}},
      /model.addTileToGraph must be a function/
    ],
    [
      {model: {...props.model, scratchByteLengths: Array(257).fill(4)}},
      /model.scratchByteLengths.length .*\[0, 256\]/
    ],
    [{model: {...props.model, scratchByteLengths: [0]}}, /model.scratchByteLengths\[0\] .*\[4,/],
    [
      {model: {...props.model, scratchByteLengths: [5]}},
      /model.scratchByteLengths\[0\] must be a multiple of four bytes/
    ],
    [
      {model: {...props.model, scratchByteLengths: 4 as never}},
      /model.scratchByteLengths must be an array/
    ],
    [{grid: largeGrid, tileWidth: 65536, tileHeight: 65536}, /input tile element count/],
    [
      {
        grid: smallerGrid,
        tileWidth: 50000,
        tileHeight: 50000,
        model: {...props.model, predictionChannelCount: 2}
      },
      /prediction tile element count/
    ],
    [{grid: largeGrid}, /input window cell count/],
    [
      {grid: smallerGrid, model: {...props.model, predictionChannelCount: 2}},
      /output window prediction element count/
    ],
    [{maximumTileBatchByteLength: 743}, /maximumTileBatchByteLength .*\[744,/],
    [
      {input: [{...props.input[0], format: 'uint32' as 'float32'}]},
      /input\[0\] must be a buffer-backed float32 raster band/
    ],
    [
      {input: [{...props.input[0], offset: Number.MAX_VALUE}]},
      /input\[0\].offset must be a finite number/
    ],
    [{input: [{...props.input[0], scale: Infinity}]}, /input\[0\].scale must be a finite number/],
    [
      {input: [{...props.input[0], noDataValue: Infinity}]},
      /input\[0\].noDataValue must be a finite number/
    ],
    [
      {input: [{...props.input[0], validity: view('short-mask', 'uint32', 1)}]},
      /input\[0\].validity must have 77 rows/
    ],
    [
      {output: {...props.output, values: view('short-output', 'float32', 1)}},
      /output.values must have 77 rows/
    ],
    [
      {output: {...props.output, weightSum: view('wrong-format', 'uint32', 77) as never}},
      /output.weightSum must be packed, uint32-aligned float32 GPU data/
    ],
    [{output: {...props.output, validity: undefined!}}, /output.validity must be a view/],
    [{output: undefined!}, /output must supply caller-owned mosaic and status views/],
    [
      {output: {...props.output, status: undefined!}},
      /output.status must supply the five named scalar views/
    ],
    [
      {output: {...props.output, labels: props.output.validity}},
      /output.labels must use a distinct buffer from output.validity/
    ],
    [
      {output: {...props.output, weightSum: props.input[0].storage.values}},
      /outputs must not share buffers with inputs: output.weightSum conflicts with input\[0\].storage.values/
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: view('extra-complete', 'uint32', 2)}
        }
      },
      /output.status.complete must have 1 rows/
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, overflow: props.output.status.complete} as never
        }
      },
      /output.status.overflow/
    ],
    [
      {
        output: {
          ...props.output,
          labels: graph.createDataView(
            graph.createTransientBuffer({
              id: 'no-storage',
              byteLength: 77 * 4,
              usage: Buffer.COPY_DST
            }),
            {format: 'uint32', length: 77}
          )
        }
      },
      /output.labels buffer usage must include Buffer.STORAGE/
    ]
  ];
  for (const [override, message] of invalid) {
    expect(() => new GPUTiledInference({...props, ...override})).toThrow(
      new RegExp(`^tiled-inference ${message.source}`)
    );
  }
});

it('preflights graph membership, scratch limits and the adapter resource and node contracts', () => {
  const {graph, props} = fixture();
  const otherGraph = new GPUCommandGraph(graph.device);
  expect(() => new GPUTiledInference(props).getCommandNodes(otherGraph)).toThrow(
    /^tiled-inference views must belong to the target graph/
  );
  const oversized = graph.device.limits.maxStorageBufferBindingSize + 4;
  expect(() =>
    new GPUTiledInference({
      ...props,
      maximumTileBatchByteLength: oversized + 740,
      model: {...props.model, scratchByteLengths: [oversized]}
    }).getCommandNodes(graph)
  ).toThrow(/^tiled-inference model.scratchByteLengths\[0\] needs .*bytes in one binding/);

  for (const route of ['empty', 'extra', 'private-scratch', 'writes-input'] as const) {
    const example = fixture();
    const validModel = example.props.model;
    const model: GPUTiledInferenceModel = {
      ...validModel,
      addTileToGraph(tileGraph, tile) {
        if (route === 'empty') return;
        validModel.addTileToGraph(tileGraph, tile);
        if (route === 'extra') {
          validModel.addTileToGraph(tileGraph, tile);
          return;
        }
        const invalid =
          route === 'writes-input'
            ? tile.input
            : createTransientView(tileGraph, 'private', 'float32', 1);
        tileGraph.add(
          createWGSLKernelNode(tileGraph, {
            id: `${tile.id}-invalid`,
            operation: 'TiledInferenceInvalidTestModel',
            invocationCount: 1,
            bindings: [{name: 'invalidValues', view: invalid, type: 'f32', access: 'read_write'}],
            body: 'invalidValues[invalidValuesOffset] = 0.0;'
          })
        );
      }
    };
    model.maximumCommandNodeCount = route === 'extra' ? 1 : 2;
    expect(() =>
      new GPUTiledInference({...example.props, model}).getCommandNodes(example.graph)
    ).toThrow(
      route === 'empty' || route === 'extra'
        ? /^tiled-inference model.addTileToGraph command node count/
        : /^tiled-inference model.addTileToGraph buffer .*must be the read-only tile input/
    );
  }
});

it('rejects model weights that alias writable mosaic outputs through either graph handle', () => {
  for (const distinctHandle of [false, true]) {
    const {graph, props} = fixture();
    const length = props.grid.width * props.grid.height;
    const physical = graph.device.createBuffer({byteLength: length * 4, usage: Buffer.STORAGE});
    try {
      const weightSum = graph.createDataView(
        graph.importBuffer(
          {id: 'aliased-weight-sum', byteLength: physical.byteLength, usage: Buffer.STORAGE},
          physical
        ),
        {format: 'float32', length}
      );
      const coefficientHandle = distinctHandle
        ? graph.importBuffer(
            {id: 'model-coefficient', byteLength: physical.byteLength, usage: Buffer.STORAGE},
            physical
          )
        : weightSum.buffer;
      expect(coefficientHandle === weightSum.buffer).toBe(!distinctHandle);
      const coefficient = graph.createDataView(coefficientHandle, {format: 'float32', length: 1});
      const model: GPUTiledInferenceModel = {
        ...props.model,
        addTileToGraph(tileGraph, tile) {
          tileGraph.add(
            createWGSLKernelNode(tileGraph, {
              id: `${tile.id}-coefficient-model`,
              operation: 'TiledInferenceAliasFixture',
              invocationCount: tile.prediction.length,
              bindings: [
                {name: 'coefficient', view: coefficient, type: 'f32', access: 'read'},
                {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
              ],
              body: 'predictions[predictionsOffset + index] = coefficient[coefficientOffset];'
            })
          );
        }
      };
      expect(() =>
        graph.add(new GPUTiledInference({...props, output: {...props.output, weightSum}, model}))
      ).toThrow(/^tiled-inference model.addTileToGraph buffer .* must not alias output.weightSum/);
    } finally {
      physical.destroy();
    }
  }
});

it('rejects implicit private indirect scratch and accepts indirect dispatch from a budgeted slot', () => {
  const {graph, props} = fixture();
  const privateBuffer = graph.createTransientBuffer({
    id: 'unbudgeted-indirect',
    byteLength: 64 * 1024 * 1024,
    usage: Buffer.INDIRECT
  });
  function addConditionModel(usePrivate: boolean): GPUTiledInferenceModel {
    return {
      ...props.model,
      scratchByteLengths: [12],
      addTileToGraph(tileGraph, tile) {
        // Only the condition references the buffer. luma.gl adds its resource when it adds the node.
        tileGraph.add({
          type: 'compute',
          id: `${tile.id}-gate-fixture`,
          condition: {
            id: `${tile.id}-gate`,
            source: 'gpu',
            mode: 'indirect',
            buffer: usePrivate ? privateBuffer : tile.scratch[0].buffer
          },
          compile: () => ({encode() {}})
        } satisfies GPUCommandGraphComputeNode);
      }
    };
  }
  expect(() =>
    graph.add(new GPUTiledInference({...props, model: addConditionModel(true)}))
  ).toThrow(
    /^tiled-inference model.addTileToGraph buffer unbudgeted-indirect .* supplied prediction or scratch/
  );
  expect(() =>
    graph.add(new GPUTiledInference({...props, model: addConditionModel(false)}))
  ).not.toThrow();
});

it('preflights duplicate model and tiler node IDs before insertion and permits a corrected retry', () => {
  function compile(rejection?: 'empty' | 'model-duplicate' | 'tiler-duplicate') {
    const {graph, props} = fixture();
    if (rejection) {
      const rejected = new GPUTiledInference({
        ...props,
        model: {
          ...props.model,
          maximumCommandNodeCount: 2,
          addTileToGraph(tileGraph, tile) {
            if (rejection === 'empty') return;
            props.model.addTileToGraph(tileGraph, tile);
            if (tile.tile.index !== 0) return;
            tileGraph.add({
              type: 'compute',
              id: rejection === 'model-duplicate' ? `${tile.id}-model` : 'tiled-inference-finalize',
              compile: () => ({encode() {}})
            } satisfies GPUCommandGraphComputeNode);
          }
        }
      });
      expect(() => graph.add(rejected)).toThrow(
        rejection === 'empty'
          ? /^tiled-inference model.addTileToGraph command node count/
          : /^tiled-inference duplicate expanded command node ID/
      );
    }
    Object.defineProperty(graph.device, 'props', {
      value: {...graph.device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(graph.device, 'createComputePipeline', {
      value: () => ({hash: '', destroy() {}})
    });
    // Change slot shape for the corrected model as well as the implementation.
    graph.add(new GPUTiledInference({...props, model: {...props.model, scratchByteLengths: [12]}}));
    const compiled = graph.compile();
    try {
      return {
        nodeOrder: compiled.stats.nodeOrder,
        bytes: compiled.stats.physicalTransientBytes,
        allocations: compiled.stats.physicalTransientBufferCount
      };
    } finally {
      compiled.destroy();
    }
  }
  const clean = compile();
  for (const rejection of ['empty', 'model-duplicate', 'tiler-duplicate'] as const) {
    expect(compile(rejection)).toEqual(clean);
  }
});

it('reports misaligned tile origins from their batch onward and honors declared approximate tiling', () => {
  for (const approximateTiling of [false, true]) {
    const {graph, props} = fixture();
    const nodes = new GPUTiledInference({
      ...props,
      halo: 1,
      model: {...props.model, tileOriginAlignment: [2, 1], approximateTiling}
    }).getCommandNodes(graph);
    const constants = getParsedKernelSources(nodes).constantsById;
    expect(
      [0, 1, 2].map(
        batch => constants.get(`tiled-inference-batch-${batch}`)?.['approximationValue']
      )
    ).toEqual([Number(approximateTiling), 1, 1]);
  }
  expect(getGPUTiledInferenceCalibrationParameterValues()).toEqual(new Float32Array([1, 0]));
  expect(getGPUTiledInferenceCalibrationParameterValues(2, -5)).toEqual(new Float32Array([2, -5]));
  expect(getGPUTiledInferenceCalibrationParameterValues(2, -5, -32768)).toEqual(
    new Float32Array([2, -5, -32768, 1])
  );
  expect(getGPUTiledInferenceCalibrationParameterValues(2, -5, NaN)).toEqual(
    new Float32Array([2, -5, 0, 0])
  );
  expect(() => getGPUTiledInferenceCalibrationParameterValues(Infinity)).toThrow(
    /^tiled-inference calibration scale/
  );
  expect(() => getGPUTiledInferenceCalibrationParameterValues(1, Infinity)).toThrow(
    /^tiled-inference calibration offset/
  );
});

it('snapshots compile-time options and declares bounded, chained batch publications', () => {
  const {graph, props} = fixture();
  const contributor = new GPUTiledInference(props);
  props.tileWidth = 3;
  props.halo = 0;
  props.model.predictionChannelCount = 9;
  props.model.addTileToGraph = () => {};
  (props.model.scratchByteLengths as number[])[0] = 50000;
  props.output.status.complete = undefined!;
  props.input[0].scale = 50;
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.tileByteLength).toBe(436);
  expect(contributor.tilesPerBatch).toBe(2);
  expect(contributor.batchCount).toBe(4);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  expect(nodes.filter(node => node.publication).map(node => node.publication)).toEqual([
    {id: 'tiled-inference-batch-0', completeness: 'partial'},
    {id: 'tiled-inference-batch-1', completeness: 'partial'},
    {id: 'tiled-inference-batch-2', completeness: 'partial'},
    {id: 'tiled-inference-batch-3', completeness: 'complete'}
  ]);
  expect(nodes.find(node => node.id === 'tiled-inference-tile-2-extract-0')?.dependsOn).toEqual([
    'tiled-inference-batch-0'
  ]);
  expect(nodes.find(node => node.id === 'tiled-inference-tile-3-stitch')?.dependsOn).toContain(
    'tiled-inference-tile-2-stitch'
  );
  const kernels = getParsedKernelSources(nodes);
  for (const {source, constants} of kernels.configurations) {
    expect(auditWGSLModule(source, constants)).toEqual([]);
  }
  expect(kernels.constantsById.get('tiled-inference-tile-0-extract-0')).toMatchObject({
    TILE_WIDTH: 6,
    BAND_SCALE: 2,
    BAND_OFFSET: -1
  });
  const stitch = kernels.get('tiled-inference-tile-1-stitch');
  expect(stitch).toContain('if ((tileColumn) < 1u) { return; }');
  expect(stitch).toContain('if (valueBits == previousBits)');
  expect(stitch).toContain('previousCorrection * previousFraction');
  expect(stitch).toContain('getAdditionRoundingError(left, right, sum)');
  expect(contributor.correctionByteLength).toBe(77 * 4);
  expect(stitch).toContain('previousWeight + weight');
  expect(stitch).toContain('incomingFraction = weight / combinedWeight');
  expect(stitch).toContain('previousFraction = previousWeight / combinedWeight');

  // Run the actual luma.gl scheduler with no-op executables, without a WebGPU device.
  graph.add(nodes.map(node => ({...node, compile: () => ({encode() {}})})));
  const compiled = graph.compile();
  try {
    const {steps} = compiled.getExecutionPlan(
      {maximumInvocationCount: Number.MAX_SAFE_INTEGER},
      {publicationPolicy: 'progressive'}
    );
    expect(steps.map(step => step.nodeCount)).toEqual([10, 9, 9, 10]);
    expect(steps.map(step => step.publications[0].completeness)).toEqual([
      'partial',
      'partial',
      'partial',
      'complete'
    ]);
  } finally {
    compiled.destroy();
  }
});

it('reproduces the float32 complement error and checks the exact cancellation oracle', () => {
  const options: OracleOptions = {
    width: 7,
    height: 1,
    tileWidth: 5,
    tileHeight: 5,
    halo: 2,
    receptiveFieldRadius: 0,
    blend: 'none',
    predictionChannelCount: 2
  };
  const predictions = [2 ** 24, 2 ** 24, -(2 ** 25)];
  const oracle = stitchOnCPU(options, (_, ordinal) => [
    ...Array<number>(5).fill(predictions[ordinal]),
    ...Array<number>(5).fill(0)
  ]);
  expect(oracle.values[3]).toBe(0);
  expect(oracle.labels[3]).toBe(0);
  const incomingFraction = Math.fround(1 / 3);
  const incoming = Math.fround(predictions[2] * incomingFraction);
  expect(Math.fround(predictions[0] * Math.fround(1 - incomingFraction)) + incoming).toBe(-1);
  expect(Math.fround(predictions[0] * Math.fround(2 / 3)) + incoming).toBe(0);
  const reordered = [2 ** 24, 1, -(2 ** 24)];
  const result = stitchOnCPU(options, (_, ordinal) => [
    ...Array<number>(5).fill(reordered[ordinal]),
    ...Array<number>(5).fill(0.25)
  ]);
  expect(result.values[3]).toBe(Math.fround(1 / 3));
  expect(result.labels[3]).toBe(0);
});

it('retains the unit residual in the generated stitch and finalize kernels', () => {
  const {graph, props, view} = fixture();
  const plan = planGPUTiledInference({
    grid: {...props.grid, width: 7, height: 1},
    tileWidth: 5,
    tileHeight: 5,
    halo: 2
  });
  const window = plan.getWindow();
  const output = {
    ...props.output,
    values: view('cancellation-values', 'float32', 14),
    weightSum: view('cancellation-weight', 'float32', 7),
    validity: view('cancellation-validity', 'uint32', 7),
    labels: view('cancellation-labels', 'uint32', 7)
  };
  const correctionView = view('cancellation-correction', 'float32', 14);
  const predictionView = view('cancellation-prediction', 'float32', 10);
  const passIds = ['cancellation-first', 'cancellation-second', 'cancellation-third'];
  const kernels = getParsedKernelSources([
    ...passIds.map((id, index) =>
      createTileBlendNode(
        graph,
        id,
        predictionView,
        output,
        correctionView,
        2,
        plan.getTile(index),
        window,
        2,
        0,
        'none',
        7,
        1
      )
    ),
    createTileFinalizeNode(graph, 'cancellation-finalize', output, correctionView, 7, 2)
  ]);
  const mosaic = new Float32Array(14);
  const correction = new Float32Array(14);
  const weightSum = new Float32Array(7);
  const validity = new Uint32Array(7);
  const labels = new Uint32Array(7);
  const execute = (id: string, bindings: (Float32Array | Uint32Array)[]) =>
    new WgslExec(new WgslParser().parse(kernels.get(id)!)).dispatchWorkgroups(
      'main',
      1,
      {0: bindings},
      {
        constants: kernels.constantsById.get(id)
      }
    );

  // Supply the WGSL builtin missing from the CPU interpreter. Execute the rest of the
  // generated kernel unchanged, including the shared integer-significand correction.
  const callBuiltin = WgslExec.prototype._callBuiltinFunction;
  const builtin = vi.spyOn(WgslExec.prototype, '_callBuiltinFunction').mockImplementation(function (
    this: WgslExec,
    node,
    context
  ) {
    if (node.name !== 'ldexp') return callBuiltin.call(this, node, context);
    const value = this.evalExpression(node.args![0], context) as ScalarData;
    const exponent = this.evalExpression(node.args![1], context) as ScalarData;
    return new ScalarData(Math.fround(value.value * 2 ** exponent.value), this.getTypeInfo('f32')!);
  });
  try {
    const predictions = [2 ** 24, 1, -(2 ** 24)];
    for (const [index, id] of passIds.entries()) {
      const prediction = new Float32Array(10).fill(0.25);
      prediction.fill(predictions[index], 0, 5);
      execute(id, [prediction, mosaic, correction, weightSum]);
      if (index === 1) expect(correction[3]).toBe(0.5);
    }
    execute('cancellation-finalize', [mosaic, correction, weightSum, validity, labels]);
    expect(mosaic[3]).toBe(Math.fround(1 / 3));
    expect(mosaic[10]).toBe(0.25);
    expect(weightSum[3]).toBe(3);
    expect(labels[3]).toBe(0);
  } finally {
    builtin.mockRestore();
  }
});

it('has hand-checkable halo weights, excludes poisoned predictions and preserves first-channel ties', () => {
  const options: OracleOptions = {
    width: 8,
    height: 1,
    tileWidth: 6,
    tileHeight: 6,
    halo: 2,
    receptiveFieldRadius: 1,
    blend: 'linear',
    predictionChannelCount: 2
  };
  const result = stitchOnCPU(options, (_, ordinal) => [
    ...(ordinal === 0 ? [NaN, 2, 2, 2, 2, 2] : [6, 6, 6, 6, 6, 6]),
    ...(ordinal === 0 ? [1, 2, 2, 2, 2, 2] : [4, 4, 4, 4, 4, 4])
  ]);
  expect(Array.from(result.weightSum)).toEqual([0, 1, 1, 1.5, 1.5, 1, 1, 1]);
  expect(result.values[3]).toBe(Math.fround(10 / 3));
  expect(result.values[4]).toBe(Math.fround(14 / 3));
  expect(result.values[0]).toBeNaN();
  expect(Array.from(result.validity)).toEqual([0, 1, 1, 1, 1, 1, 1, 1]);
  expect(Array.from(result.labels)).toEqual([0xffffffff, 0, 0, 0, 0, 0, 0, 0]);
});

it('matches the untiled convolution with context and exposes a missing-halo seam', () => {
  const width = 13;
  const height = 9;
  const samples = new Float32Array(width * height).fill(1);
  const options: OracleOptions = {
    width,
    height,
    tileWidth: 6,
    tileHeight: 6,
    halo: 2,
    receptiveFieldRadius: 1,
    blend: 'gaussian',
    predictionChannelCount: 2
  };
  const expected = convolveOnCPU(samples, width, [0, 0, width, height]);
  expect(expected[0]).toBe(4);
  expect(expected[width + 5]).toBe(9);
  const withHalo = stitchOnCPU(options, bounds => convolveOnCPU(samples, width, bounds));
  expect(withHalo.values).toEqual(expected);
  const withoutHalo = stitchOnCPU({...options, halo: 0}, bounds =>
    convolveOnCPU(samples, width, bounds)
  );
  expect(withoutHalo.values[width + 5]).toBe(6);
  expect(withoutHalo.values).not.toEqual(expected);
});
