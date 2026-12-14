// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterCloudMask,
  type GPURasterCloudMaskProps
} from '../../../src/raster-analysis/cloud-mask/gpu-raster-cloud-mask';
import {
  getCloudMaskWeightLayout,
  packRasterCloudMaskWeights,
  planRasterCloudMaskWeights
} from '../../../src/raster-analysis/cloud-mask/cloud-mask-weights';
import {planCloudNetwork} from '../../../src/raster-analysis/cloud-mask/cloud-mask-plan';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createNullWebGPUDevice,
  createOutputBuffer,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CHECKPOINT_HEADERS,
  countCheckpointTensors,
  createBatchNormCheckpoint
} from './cloud-mask-checkpoint-fixture';
import {createCloudFixture} from './cloud-mask-fixture';
import {
  classifyCloudSceneOnCPU,
  createCloudScene,
  crossCovarianceOnCPU,
  MISSING_PIXEL,
  normalizeCloudBandOnCPU,
  PARTIALLY_MISSING_PIXEL,
  SCENE_WIDTH,
  softmaxOnCPU
} from './cloud-mask-oracle';

function createDeclarationDevice() {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {
      ...device.limits,
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    }
  });
  return device;
}

it('distinguishes population variance, missing bands, weighted logits and stable class probabilities', () => {
  expect(normalizeCloudBandOnCPU([4, NaN, 8])).toEqual([-1, 0, 1]);
  expect(normalizeCloudBandOnCPU([1, 1 + 2 ** -23])).toEqual([-1, 1]);
  expect(normalizeCloudBandOnCPU([7, 7, NaN])).toEqual([0, 0, 0]);
  expect(normalizeCloudBandOnCPU([NaN, NaN])).toEqual([0, 0]);
  expect(softmaxOnCPU([1000, 1000])).toEqual([0.5, 0.5]);
  const {labels, validity, probabilities, weightSum, tileLogits} = classifyCloudSceneOnCPU(
    createCloudScene()
  );
  expect(labels[MISSING_PIXEL]).toBe(0xffff_ffff);
  expect(probabilities[MISSING_PIXEL]).toBeNaN();
  expect(validity[PARTIALLY_MISSING_PIXEL]).toBe(1);
  const overlap = 28 * SCENE_WIDTH + 24;
  expect(weightSum[overlap]).toBeCloseTo(1 + 8 / 9, 12);
  expect(tileLogits[0][1]).toBeGreaterThan(1.5);
  expect(tileLogits[1][1]).toBe(0);
  const first = softmaxOnCPU(tileLogits[0]);
  const second = softmaxOnCPU(tileLogits[1]);
  const probabilityDifferences = first.map((value, channel) =>
    Math.abs(
      probabilities[channel * labels.length + overlap] - (8 * value + 9 * second[channel]) / 17
    )
  );
  expect(Math.max(...probabilityDifferences)).toBeGreaterThan(0.005);
});

it('pins the class difference caused by the repository taper at an identical seam', () => {
  const leftMargin = 1;
  const rightMargin = -12;
  // At scene column 16 the right tile starts and the left tile's right taper
  // has weight one. The same vertical factor cancels in the normalized margin.
  const repository = (leftMargin + rightMargin / 9) / (1 + 1 / 9);
  const upstream = (leftMargin + rightMargin / 16) / (1 + 1 / 16);
  expect(repository).toBeCloseTo(-0.3, 12);
  expect(upstream).toBeCloseTo(4 / 17, 12);
  expect(softmaxOnCPU([repository, 0])[0]).toBeLessThan(0.5);
  expect(softmaxOnCPU([upstream, 0])[0]).toBeGreaterThan(0.5);
});

it('computes head-local signed channel covariance with a zero-norm query', () => {
  const actual = crossCovarianceOnCPU(
    [
      [2, 0],
      [0, 0]
    ],
    [
      [1, 0],
      [-3, 0]
    ],
    [
      [2, 4],
      [6, 8]
    ],
    [Math.log(2)]
  );
  // Scores log(2), -log(2) give 4:1; the zero-norm query produces a mean.
  expect(actual[0]).toBeCloseTo(2.8, 12);
  expect(actual[1]).toBeCloseTo(4.8, 12);
  expect(actual.slice(2)).toEqual([4, 6]);
});

it('plans the checkpoint tensor shapes for both encoders and both decoder families', () => {
  for (const modelVersion of [2, 3, 4] as const) {
    for (const encoder of ['regnety_004', 'edgenext_small'] as const) {
      const size = 33;
      const network = planCloudNetwork(size, size + 2, [{encoder, modelVersion}]);
      const layout = planRasterCloudMaskWeights({encoder, modelVersion});
      const shapes = new Map(
        network.steps.flatMap(({weight}) =>
          weight?.kind === 'convolution' ? [[weight.name, weight.shape] as const] : []
        )
      );
      const header = CHECKPOINT_HEADERS[modelVersion][encoder];
      expect(shapes.size).toBe(header.convolutions);
      expect(
        countCheckpointTensors(network.steps.flatMap(({weight}) => (weight ? [weight] : [])))
      ).toEqual({
        tensors: header.tensors,
        learnedCoefficients: header.learnedCoefficients
      });
      if (encoder === 'regnety_004') {
        if (modelVersion === 4) {
          expect(shapes.get('encoder.model.s4.b6.conv2.conv')).toEqual([440, 8, 3, 3]);
          expect(shapes.get('decoder.blocks.0.conv1.0')).toEqual([256, 648, 3, 3]);
        } else {
          expect(shapes.get('layers.4.shuf.0.0')).toEqual([880, 440, 1, 1]);
          expect(shapes.get('layers.7.conv1.0')).toEqual([67, 135, 3, 3]);
          expect(shapes.get('layers.12.0')).toEqual([4, 70, 1, 1]);
        }
      } else if (modelVersion === 4) {
        expect(shapes.get('encoder.model.stages_1.blocks.2.xca.qkv')).toEqual([288, 96]);
        expect(shapes.get('decoder.blocks.0.conv1.0')).toEqual([256, 464, 3, 3]);
        expect(shapes.get('decoder.blocks.3.conv1.0')).toEqual([32, 64, 3, 3]);
      } else {
        expect(shapes.get('layers.0.1.2.blocks.8.convs.1')).toEqual([54, 1, 3, 3]);
        expect(shapes.get('layers.4.conv1.0')).toEqual([100, 200, 3, 3]);
        expect(shapes.get('layers.9.0')).toEqual([4, 103, 1, 1]);
      }
      expect(layout.layers.map(layer => layer.name)).toEqual(
        network.steps.flatMap(({weight}) => (weight ? [weight.name] : []))
      );
      const last = network.steps.at(-1)!;
      expect(last.output).toMatchObject({width: 33, height: 35, channels: 4, length: 4620});
      const live = new Map<number, number>();
      for (const step of network.steps.slice(0, -1)) {
        const outputSlot = network.scratchSlots[step.output.index];
        for (const input of step.inputs) {
          if (input.index < 0) continue;
          const inputSlot = network.scratchSlots[input.index];
          expect(live.get(inputSlot)).toBe(input.index);
          expect(outputSlot).not.toBe(inputSlot);
        }
        live.set(outputSlot, step.output.index);
      }
      for (const input of last.inputs)
        expect(live.get(network.scratchSlots[input.index])).toBe(input.index);
    }
  }
  expect(() =>
    planRasterCloudMaskWeights({
      encoder: 'regnety_004',
      modelVersion: 4,
      maximumWeightBufferByteLength: 1024
    })
  ).toThrow(/raster-cloud-mask weights .*maximumWeightBufferByteLength/);
  const emptyHeader = Uint8Array.of(2, 0, 0, 0, 0, 0, 0, 0, 123, 125);
  expect(() =>
    packRasterCloudMaskWeights({
      encoder: 'regnety_004',
      modelVersion: 4,
      safetensors: emptyHeader
    })
  ).toThrow(/raster-cloud-mask weights encoder\.model\.stem\.conv\.weight must have shape/);
});

it('packs a complete Safetensors checkpoint and folds one stem BatchNorm channel by hand', () => {
  const props = {modelVersion: 4, encoder: 'regnety_004'} as const;
  const layout = getCloudMaskWeightLayout('raster-cloud-mask', props);
  const shards = packRasterCloudMaskWeights({
    ...props,
    safetensors: createBatchNormCheckpoint(layout.weights)
  });
  const {bufferIndex, offset} = layout.layers.find(
    layer => layer.name === 'encoder.model.stem.conv'
  )!;
  const shard = shards[bufferIndex];
  const deviation = Math.sqrt(4 + 0.00001);
  expect(shard[offset + 4]).toBeCloseTo(6 / deviation, 6);
  expect(shard[offset + 32 * 3 * 3 * 3]).toBeCloseTo(5 - 12 / deviation, 6);
  expect(shard[offset + 32 * 3 * 3 * 3 + 1]).toBe(0);
});

it('rejects invalid construction inputs and records a bounded publication after the mosaic', () => {
  const {graph, props, destroy} = createCloudFixture(createDeclarationDevice());
  try {
    const construct = (changes: Partial<GPURasterCloudMaskProps>) =>
      new GPURasterCloudMask({...props, ...changes});
    expect(() => construct({device: undefined!})).toThrow(
      /raster-cloud-mask device must be a WebGPU device/
    );
    expect(() => construct({modelVersion: 1 as 2})).toThrow(
      /raster-cloud-mask modelVersion must be 2, 3 or 4/
    );
    expect(() => construct({input: [] as unknown as typeof props.input})).toThrow(
      /raster-cloud-mask input must supply three packed bands/
    );
    expect(() => construct({weights: undefined!})).toThrow(
      /raster-cloud-mask weights must supply one or two encoders/
    );
    expect(() => construct({weights: []})).toThrow(/raster-cloud-mask weights.length.*1, 2/);
    expect(() => construct({tileWidth: 31})).toThrow(/raster-cloud-mask tileWidth.*32/);
    expect(() => construct({tileHeight: 2049})).toThrow(/raster-cloud-mask tileHeight.*2048/);
    expect(() => construct({grid: {...props.grid, height: 31}})).toThrow(
      /raster-cloud-mask grid.width and grid.height.*32/
    );
    expect(() => construct({halo: 16})).toThrow(/raster-cloud-mask halo.*15/);
    expect(() => construct({graphPartition: null!})).toThrow(
      /raster-cloud-mask graphPartition must supply/
    );
    expect(() => construct({output: undefined!})).toThrow(
      /raster-cloud-mask output must supply probabilities/
    );
    expect(() => construct({output: {...props.output, labels: undefined!}})).toThrow(
      /raster-cloud-mask output.labels must supply a packed uint32/
    );
    expect(() => construct({output: {...props.output, probabilities: undefined!}})).toThrow(
      /raster-cloud-mask output.probabilities must supply a packed float32/
    );
    const inheritedStatus: typeof props.output.status = Object.assign(
      Object.create({overflow: props.output.status.complete}),
      props.output.status
    );
    const hiddenStatus = Object.defineProperty({...props.output.status}, 'overflow', {
      value: props.output.status.complete,
      enumerable: false
    });
    for (const status of [
      {...props.output.status, overflow: props.output.status.complete},
      inheritedStatus,
      hiddenStatus
    ]) {
      expect(() => construct({output: {...props.output, status}})).toThrow(
        /raster-cloud-mask output.status.overflow has no writer/
      );
    }
    expect(() =>
      construct({weights: [{...props.weights[0], encoder: 'wrong' as 'regnety_004'}]})
    ).toThrow(/raster-cloud-mask weights.encoder must be regnety_004 or edgenext_small/);
    expect(() => construct({weights: [props.weights[0], props.weights[0]]})).toThrow(
      /raster-cloud-mask weights must contain at most one model per encoder/
    );
    expect(() => construct({weights: [{...props.weights[0], buffers: []}]})).toThrow(
      /raster-cloud-mask weights\[0\].buffers must have .* rows/
    );
    const original = props.weights[0].buffers[0];
    const transient = createTransientView(
      graph,
      'forbidden-weight-scratch',
      'float32',
      original.length
    );
    expect(() =>
      construct({
        weights: [{...props.weights[0], buffers: [transient, ...props.weights[0].buffers.slice(1)]}]
      })
    ).toThrow(
      /raster-cloud-mask weights\[0\].buffers\[0\] must be an imported buffer with STORAGE usage/
    );
    const overlapping = graph.createDataView(original.buffer, {
      format: 'float32',
      length: props.output.probabilities.length
    });
    expect(() => construct({output: {...props.output, probabilities: overlapping}})).toThrow(
      /raster-cloud-mask outputs must not share buffers with inputs.*output.probabilities/
    );
    expect(() =>
      construct({
        output: {
          ...props.output,
          probabilities: props.output.labels as unknown as GraphDataView<'float32'>
        }
      })
    ).toThrow(/raster-cloud-mask output.probabilities/);
    expect(() => construct({maximumTileBatchByteLength: 0})).toThrow(
      /raster-cloud-mask maximumTileBatchByteLength/
    );

    // Use one tile here. The browser test exercises two actual overlapping tiles.
    const largerTile = construct({tileWidth: 48});
    const nodes = largerTile.getCommandNodes(graph);
    expect(nodes.length).toBe(largerTile.estimatedCommandNodeCount);
    expect(nodes[0].id).toBe('raster-cloud-mask-reset-completion');
    expect(nodes.at(-2)?.id).toBe('raster-cloud-mask-publish-probabilities');
    expect(nodes.at(-1)?.dependsOn).toEqual([nodes.at(-2)?.id]);
    expect(nodes.at(-1)?.publication?.completeness).toBe('complete');
    expect(nodes.slice(0, -1).some(node => node.publication?.completeness === 'complete')).toBe(
      false
    );
    const sources = getParsedKernelSources(
      nodes.filter(
        node => node.id.endsWith('-model-0') || node.id.endsWith('-publish-probabilities')
      )
    );
    expect(sources.size).toBe(2);
    expect([...sources.values()].some(source => source.includes('workgroupBarrier()'))).toBe(true);
  } finally {
    destroy();
  }
});

it('snapshots getter-backed partition fields once for an actual multi-graph window', () => {
  const device = createDeclarationDevice();
  const {graph, props, destroy} = createCloudFixture(device, false, {width: 4096});
  const correctionBuffer = createOutputBuffer(device, props.output.probabilities.length);
  try {
    const correction = importGraphBuffer(
      graph,
      'partition-correction',
      correctionBuffer,
      'float32'
    );
    let indexReads = 0;
    let correctionReads = 0;
    const mask = new GPURasterCloudMask({
      ...props,
      halo: 0,
      graphPartition: {
        get index() {
          return indexReads++;
        },
        get correction() {
          correctionReads++;
          return correction;
        }
      }
    });
    expect(mask.graphPartitionCount).toBeGreaterThan(1);
    expect(indexReads).toBe(1);
    expect(correctionReads).toBe(1);
  } finally {
    correctionBuffer.destroy();
    destroy();
  }
});
