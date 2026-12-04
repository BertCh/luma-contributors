// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getGPUAnalysisModelCapability} from '../../../src/gpu-spatial-analysis/ontology/model-catalog/index';
import {captureXFeatStatus} from '../../../src/raster-analysis/image-feature-match/gpu-image-feature-match';
import {getMultiviewDepthWeightLayout} from '../../../src/raster-analysis/multiview-depth/index';
import {
  getGPURasterNeuralTileCodecLayout,
  GPURasterNeuralTileCodec
} from '../../../src/raster-analysis/neural-tile-codec/index';
import {OBJECT_DETECTION_STATUS_FIELDS} from '../../../src/raster-analysis/object-detection/gpu-image-object-detection';
import {
  getGPUImageObjectDetectionParameterValues,
  resolveImageObjectDetectionModel
} from '../../../src/raster-analysis/object-detection/object-detection-parameters';
import {
  getMobileSAMOutputSizes,
  MOBILE_SAM_CONFIGURATION
} from '../../../src/raster-analysis/segment-anything/mobile-sam-parameters';
import {
  GPUTiledInference,
  type GPUTiledInferenceProps
} from '../../../src/raster-analysis/tiled-inference/index';
import {
  EFFICIENT_TAM_CONFIGURATION,
  getGPUVideoSegmentAnythingOutputSizes
} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {getEfficientTAMCheckpointLayout} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import {
  GPUVideoSegmentAnything,
  type GPUVideoSegmentAnythingProps
} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  band,
  FIXTURE_CONFIGURATION
} from '../../gpu-raster/video-segment-anything/efficienttam-fixture';
import {COMPOSITION_GRID} from './model-catalog-composition-reference';

it('publishes compact capacities, caller-owned counts and scope for detection and matching', () => {
  const detection = getGPUAnalysisModelCapability('GPUImageObjectDetection');
  const statuses = detection?.output.filter(port => port.port.startsWith('status.'));
  expect(statuses?.map(port => port.port.split('.')[1]).sort()).toEqual(
    [...OBJECT_DETECTION_STATUS_FIELDS].sort()
  );
  expect(statuses?.every(port => port.dtype === 'uint32' && !port.optional)).toBe(true);
  expect(detection?.livePrefix).toEqual({detections: 'status.count'});
  expect(detection?.shapeLimits['output.boxes capacity']).toEqual([
    1,
    resolveImageObjectDetectionModel('image-object-detection', 'nano').queryCount
  ]);
  expect(detection?.shapeRequirements).toContain('[0, status.count)');
  const parameterPort = detection?.input.find(port => port.port === 'parameters');
  expect(parameterPort).toMatchObject({
    dtype: 'float32',
    wordOrder: ['threshold', 'a', 'b', 'c', 'd', 'e', 'f']
  });
  expect(parameterPort?.shape).toContain('getGPUImageObjectDetectionParameterValues');
  expect(
    getGPUImageObjectDetectionParameterValues(
      {...COMPOSITION_GRID, coordinateReferenceSystem: undefined},
      0.25
    )
  ).toEqual(Float32Array.of(0.25, 2, 1, 100, -1, 3, 200));

  const matching = getGPUAnalysisModelCapability('GPUImageFeatureMatch');
  expect(matching?.livePrefix).toEqual({
    first: 'first.status.count',
    second: 'second.status.count',
    matches: 'matches.status.count'
  });
  for (const group of ['first', 'second', 'matches']) {
    for (const field of ['count', 'requiredCount', 'overflow']) {
      const port = matching?.output.find(port => port.port === `${group}.status.${field}`);
      expect(port?.dtype).toBe('uint32');
      expect(port?.optional).toBeUndefined();
    }
  }
  for (const path of [
    'first.status.invalidCount',
    'second.status.invalidCount',
    'matches.status.complete'
  ]) {
    expect(matching?.output.find(port => port.port === path)?.optional).toBe(true);
  }
  const affine = matching?.routes?.['affine'].output;
  expect(affine?.map(port => port.port)).toEqual([
    'affine.coefficients',
    'affine.inlierCount',
    'affine.validity',
    'affine.status.iterationCount',
    'affine.status.converged',
    'affine.status.iterationLimitReached',
    'affine.status.approximation'
  ]);
  expect(affine?.some(port => port.optional)).toBe(false);
  const {view} = createKernelAuditContext('model-catalog-compact');
  const matchStatus = {
    count: undefined,
    requiredCount: view('uint32', 1),
    overflow: view('uint32', 1)
  };
  expect(() =>
    captureXFeatStatus('image-feature-match', 'output.matches.status', matchStatus, [
      'count',
      'requiredCount',
      'overflow'
    ])
  ).toThrow(/^image-feature-match output\.matches\.status\.count must supply one uint32 row/);
});

it('distinguishes byte-domain MobileSAM RGB and token layout from EfficientTAM RGB', () => {
  const mobile = getGPUAnalysisModelCapability('GPUImageSegmentAnything');
  const efficient = getGPUAnalysisModelCapability('GPUVideoSegmentAnything');
  expect(mobile?.bands['image']).toEqual(['red', 'green', 'blue']);
  expect(efficient?.bands['image']).toEqual(['red', 'green', 'blue']);
  const mobileImage = mobile?.input.find(port => port.port === 'image');
  const efficientImage = efficient?.input.find(port => port.port === 'image');
  expect(mobileImage?.sampleRange).toEqual([0, 255]);
  expect(efficientImage?.sampleRange).toEqual([0, 1]);
  expect(mobileImage?.shape).toContain('half ties rounded up');
  expect(efficientImage?.shape).toContain('without byte rounding');
  const embedding = mobile?.output.find(port => port.port === 'promptEmbedding');
  expect(embedding?.shape).toContain('One IoU token, four mask tokens');
  expect(embedding?.shape).toContain('One point without a box uses seven vectors');
  expect(getMobileSAMOutputSizes({width: 32, height: 24}, 1, false, false).promptEmbedding).toBe(
    7 * MOBILE_SAM_CONFIGURATION.embeddingChannels
  );
});

it('sizes a binary EfficientTAM mask on the square model canvas for a rectangular frame', () => {
  const efficient = getGPUAnalysisModelCapability('GPUVideoSegmentAnything');
  const mask = efficient?.input.find(port => port.port === 'maskPrompt');
  expect(mask).toMatchObject({dtype: 'uint32', optional: true});
  expect(mask?.shape).toContain('[configuration.imageSize, configuration.imageSize]');
  expect(mask?.shape).toContain('without points or box');
  expect(EFFICIENT_TAM_CONFIGURATION.imageSize ** 2).toBe(262_144);
  expect(getGPUVideoSegmentAnythingOutputSizes({width: 640, height: 480}).maskLogits).toBe(307_200);

  const {device, view} = createKernelAuditContext('model-catalog-efficienttam');
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const grid = {width: 32, height: 24};
  const configuration = FIXTURE_CONFIGURATION;
  const sizes = getGPUVideoSegmentAnythingOutputSizes(grid, configuration);
  const {groups} = getEfficientTAMCheckpointLayout(configuration);
  const imageBand = () => band(view('float32', sizes.maskLogits));
  const props: GPUVideoSegmentAnythingProps = {
    device,
    stage: 'initialize',
    grid,
    configuration,
    image: [imageBand(), imageBand(), imageBand()],
    weights: Object.fromEntries([...groups].map(([name, count]) => [name, view('float32', count)])),
    memory: view('float32', sizes.memory),
    memoryState: view('uint32', sizes.memoryState),
    maskPrompt: view('uint32', 1024),
    output: {
      maskLogits: view('float32', sizes.maskLogits),
      lowResolutionLogits: view('float32', sizes.lowResolutionLogits),
      iou: view('float32', 1),
      objectScoreLogit: view('float32', 1),
      status: {complete: view('uint32', 1)}
    }
  };
  try {
    expect(() => new GPUVideoSegmentAnything(props)).not.toThrow();
    expect(() => new GPUVideoSegmentAnything({...props, maskPrompt: view('uint32', 768)})).toThrow(
      /^video-segment-anything maskPrompt must have 1024 rows/
    );
    expect(() => new GPUVideoSegmentAnything({...props, box: view('float32', 4)})).toThrow(
      /^video-segment-anything maskPrompt must be supplied without points or box/
    );
  } finally {
    device.destroy();
  }
});

it('describes each Galileo group axes with matching value and validity strides', () => {
  const galileo = getGPUAnalysisModelCapability('GPURasterGalileoEncoder');
  expect(Object.keys(galileo?.bandAxes ?? {}).sort()).toEqual(
    Object.keys(galileo?.bands ?? {}).sort()
  );
  const layouts = [
    [
      ['S1', 'S2_RGB', 'S2_Red_Edge', 'S2_NIR_10m', 'S2_NIR_20m', 'S2_SWIR', 'NDVI'],
      ['row', 'column', 'time']
    ],
    [
      ['SRTM', 'DW', 'WC'],
      ['row', 'column']
    ],
    [['ERA5', 'TC', 'VIIRS'], ['time']],
    [['LS', 'location', 'DW_static', 'WC_static'], []]
  ] as const;
  for (const [groups, axes] of layouts) {
    for (const group of groups) expect(galileo?.bandAxes?.[group]).toEqual(axes);
  }
  expect(galileo?.input.find(port => port.port === 'groups')?.shape).toContain(
    'Time varies fastest in space-time bands and validity'
  );
  const sizes = {row: 2, column: 2, time: 2};
  const position = {row: 0, column: 1, time: 0};
  const offset = galileo?.bandAxes?.['S2_RGB'].reduce(
    (index, axis) => index * sizes[axis] + position[axis],
    0
  );
  expect(offset).toBe(2);
});

it('describes cloud-mask partial publication and includes four correction words per window cell', () => {
  const cloud = getGPUAnalysisModelCapability('GPURasterCloudMask');
  expect(cloud?.output.find(port => port.port === 'probabilities')?.shape).toMatch(
    /Nonfinal.*running logits where weightSum > 0.*final.*softmax probabilities/
  );
  expect(
    cloud?.output.filter(port => port.port.startsWith('status.')).map(port => port.port)
  ).toEqual([
    'status.tileCount',
    'status.batchCount',
    'status.budgetLimitedBatchCount',
    'status.approximation',
    'status.complete'
  ]);
  expect(cloud?.output.find(port => port.port === 'status.complete')?.shape).toMatch(
    /zero on a nonfinal partition.*after final probability publication/
  );
  expect(cloud?.memory.budgetProp).toBe('maximumTileBatchByteLength');
  expect(cloud?.memory.windowBytesPerCell).toBe(16);

  const {view} = createKernelAuditContext('model-catalog-cloud-budget');
  const grid = {...COMPOSITION_GRID, width: 4, height: 4};
  const inputBand = () => band(view('float32', 16));
  const props: GPUTiledInferenceProps = {
    grid,
    tileWidth: 4,
    tileHeight: 4,
    halo: 0,
    maximumTileBatchByteLength: 900,
    input: [inputBand(), inputBand(), inputBand()],
    model: {
      receptiveFieldRadius: 0,
      predictionChannelCount: 4,
      maximumCommandNodeCount: 1,
      scratchByteLengths: [4],
      addTileToGraph() {}
    },
    output: {
      values: view('float32', 64),
      weightSum: view('float32', 16),
      validity: view('uint32', 16),
      status: {
        tileCount: view('uint32', 1),
        batchCount: view('uint32', 1),
        budgetLimitedBatchCount: view('uint32', 1),
        approximation: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  // 16 cells * (two copies of three input bands + four prediction channels) * 4 + 4 scratch
  // plus 16 destination cells * four correction channels * 4.
  expect(() => new GPUTiledInference(props)).not.toThrow();
  expect(() => new GPUTiledInference({...props, maximumTileBatchByteLength: 899})).toThrow(
    /^tiled-inference maximumTileBatchByteLength must be an integer in \[900,/
  );
});

it('describes the codec route ports and rejects decode windows above the finer-grained cap', () => {
  const codec = getGPUAnalysisModelCapability('GPURasterNeuralTileCodec');
  expect(
    codec?.routes?.['encode'].input.filter(port => !port.optional).map(port => port.port)
  ).toEqual(['band', 'initialWeights', 'minibatchParameters', 'adamParameters', 'errorParameters']);
  expect(codec?.routes?.['encode'].output.map(port => port.port)).toEqual([
    'encoded.models',
    'encoded.validity',
    'reconstruction.values',
    'reconstruction.validity',
    'error.tiles.metrics',
    'error.tiles.counts',
    'error.tiles.diagnostics',
    'error.global.metrics',
    'error.global.counts',
    'error.global.diagnostics',
    'error.status.complete',
    'error.status.validity',
    'error.status.invalidCount',
    'status.iterationCount',
    'status.converged',
    'status.iterationLimitReached',
    'status.invalidCount'
  ]);
  expect(codec?.routes?.['encode'].output.some(port => port.optional)).toBe(false);
  expect(
    codec?.routes?.['decode'].input.filter(port => !port.optional).map(port => port.port)
  ).toEqual(['encoded.models', 'encoded.validity']);
  expect(codec?.routes?.['decode'].output.map(port => port.port)).toEqual(['values', 'validity']);
  expect(codec?.output.map(port => port.port)).toEqual(['status.complete', 'status.approximation']);
  expect(codec?.shapeLimits['resolution cells per halo window']).toEqual([1, 262_144]);
  const {view} = createKernelAuditContext('model-catalog-codec-window');
  const grid = {...COMPOSITION_GRID, width: 64, height: 64, coordinateReferenceSystem: undefined};
  const model = {
    bandCount: 1,
    encoding: {kind: 'fourier' as const, frequencyCount: 1},
    hiddenWidths: []
  };
  const layout = getGPURasterNeuralTileCodecLayout(grid, model, 64);
  const decode = (side: number) =>
    new GPURasterNeuralTileCodec({
      mode: 'decode',
      grid,
      model,
      tileSize: 64,
      denseControls: view('float32', layout.denseControlCount),
      frequencies: view('float32', layout.frequencyValueCount),
      encoded: {
        models: view('uint32', layout.modelWordCount),
        validity: view('uint32', layout.validityWordCount)
      },
      resolution: {width: side, height: side},
      output: {
        values: view('float32', side ** 2),
        validity: view('uint32', side ** 2),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    });
  expect(() => decode(512)).not.toThrow();
  expect(() => decode(1024)).toThrow(
    /^raster-neural-tile-codec resolution cells per halo window must be at most 262144/
  );
});

it('describes the conditioned DA3 camera frame, packed poses and extra checkpoint tensors', () => {
  const model = getGPUAnalysisModelCapability('GPUImageMultiviewDepth');
  expect(model?.variants).toContain('Depth Anything 3 Small, camera-conditioned');
  expect(model?.coordinateFrame).toContain('caller’s input frame');
  expect(model?.coordinateFrame).toContain(
    'Depth and predicted translation share the model’s relative scale'
  );
  expect(model?.coordinateFrame).toContain('before metric use');
  expect(model?.output.find(port => port.port === 'depth')?.shape).toContain(
    'relative camera-space Z'
  );
  expect(model?.output.find(port => port.port === 'extrinsics')?.shape).toContain(
    'model’s relative frame'
  );
  expect(model?.routes?.['conditioned'].selector).toContain('camera-to-world');
  expect(
    model?.routes?.['conditioned'].input.find(port => port.port === 'cameraPoseParameters')
  ).toMatchObject({
    dtype: 'float32',
    optional: true,
    wordOrder: [
      'centerX',
      'centerY',
      'centerZ',
      'quaternionX',
      'quaternionY',
      'quaternionZ',
      'quaternionW',
      'verticalFovRadians',
      'horizontalFovRadians'
    ]
  });
  expect(model?.weights.layout).toContain('includeCameraEncoder');
  const imageOnly = getMultiviewDepthWeightLayout();
  const conditioned = getMultiviewDepthWeightLayout(undefined, true);
  expect(conditioned.tensors.length).toBeGreaterThan(imageOnly.tensors.length);
  expect(conditioned.shardLengths.length).toBeGreaterThan(imageOnly.shardLengths.length);
});
