// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import {load} from '@loaders.gl/core';
import {ImageLoader} from '@loaders.gl/images/image';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  validateCapacity
} from '@luma-contributors/analysis/analysis-core';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  GPUImageGeometryEstimate,
  GPUImageObjectDetection,
  GPUImageSegmentAnything,
  getGPUDetectionBoxPrompt,
  getGPUImageObjectDetectionParameterValues,
  getMobileSAMOutputSizes,
  type GPUImageGeometryEstimateOutput,
  type GPUImageObjectDetectionOutput,
  type MobileSAMImageBands,
  type MobileSAMWeights
} from '@luma-contributors/analysis/raster-analysis';
import {
  describeGPUCommandGraph,
  GPUComputationRecorder
} from '@luma-contributors/analysis/computation-record';
import type {SceneInput} from './pipeline';
import {SCENE_OBJECT_CAPACITY} from './object-scene';
import {PHOTO_RGB_BILINEAR_WGSL} from './photo-resampling';
import {sha256Hex, type PhotoWeights} from './photo-weights';
import type {ImageSize} from './room';
import {SceneBuffers, submitGraph} from './scene-buffers';
import {addTinyCLIPPhotoSearch} from './text-search';

const PHOTO_OBJECT_CAPACITY = SCENE_OBJECT_CAPACITY;
const MAXIMUM_PHOTO_SIDE = 320;
// The published RF-DETR Nano contributor requires its exact training grid.
const DETECTOR_SIDE = 384;

export type DecodedPhoto = {bitmap: ImageBitmap; originalSize: ImageSize; sha256: string};

export async function decodePhoto(file: File, signal: AbortSignal): Promise<DecodedPhoto> {
  validateCapacity('ask-the-scene-photo', 'photo file bytes', file.size, 1, 32 * 1024 ** 2);
  const decoded = await load(file, ImageLoader, {image: {type: 'imagebitmap'}, signal});
  if (!(decoded instanceof ImageBitmap))
    throw new Error('The image loader did not return a bitmap.');
  try {
    signal.throwIfAborted();
    const sha256 = await sha256Hex(await file.arrayBuffer());
    signal.throwIfAborted();
    const originalSize = {width: decoded.width, height: decoded.height};
    // The public sparse query scene currently bounds each original-media dimension to 4096.
    validateCapacity('ask-the-scene-photo', 'original width', originalSize.width, 1, 4096);
    validateCapacity('ask-the-scene-photo', 'original height', originalSize.height, 1, 4096);
    const scale = Math.min(1, MAXIMUM_PHOTO_SIDE / Math.max(decoded.width, decoded.height));
    const bitmap = await createImageBitmap(decoded, {
      resizeWidth: Math.max(1, Math.round(decoded.width * scale)),
      resizeHeight: Math.max(1, Math.round(decoded.height * scale)),
      resizeQuality: 'high'
    });
    return {bitmap, originalSize, sha256};
  } finally {
    decoded.close();
  }
}

export function addPhotoBands(buffers: SceneBuffers, bitmap: ImageBitmap) {
  const {width, height} = bitmap;
  const pixelCount = width * height;
  const format = 'rgba8unorm';
  const usage = Texture.COPY_DST | Texture.SAMPLE | Texture.RENDER;
  const source = buffers.own(
    buffers.device.createTexture({id: 'photo-source', width, height, format, usage})
  );
  source.copyExternalImage({image: bitmap, width, height, flipY: false, premultipliedAlpha: false});
  const texture = buffers.graph.importTexture(
    {id: 'photo-source', width, height, format, usage},
    source
  );
  const textureView = buffers.graph.createTextureView(texture);
  const rgb = buffers.view('photo-rgb', 'uint32', pixelCount);
  const createBand = (name: string): MobileSAMImageBands[number] => ({
    id: name,
    format: 'float32',
    storage: {kind: 'buffer', values: buffers.view(name, 'float32', pixelCount)}
  });
  const normalized = [
    createBand('red-unit'),
    createBand('green-unit'),
    createBand('blue-unit')
  ] as const;
  const bytes = [
    createBand('red-byte'),
    createBand('green-byte'),
    createBand('blue-byte')
  ] as const;
  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: 'photo-rgb-bands',
      operation: 'ask-the-scene-photo',
      invocationCount: pixelCount,
      declarations: 'override WIDTH: u32;',
      constants: {WIDTH: width},
      textures: [{name: 'photoImage', texture: textureView, sampleType: 'float'}],
      bindings: [
        {name: 'rgb', view: rgb, type: 'u32', access: 'read_write'},
        ...normalized.map(
          ({storage: {values}}, index) =>
            ({
              name: ['red', 'green', 'blue'][index],
              view: values,
              type: 'f32',
              access: 'read_write'
            }) as const
        ),
        ...bytes.map(
          ({storage: {values}}, index) =>
            ({
              name: ['redBytes', 'greenBytes', 'blueBytes'][index],
              view: values,
              type: 'f32',
              access: 'read_write'
            }) as const
        )
      ],
      body: /* wgsl */ `
  let pixel = vec2i(i32(index % WIDTH), i32(index / WIDTH));
  let color = textureLoad(photoImage, pixel, 0);
  let channels = color.rgb * color.a + vec3f(0.5) * (1.0 - color.a);
  rgb[rgbOffset + index] = pack4x8unorm(vec4f(channels, 1.0));
  red[redOffset + index] = channels.r;
  green[greenOffset + index] = channels.g;
  blue[blueOffset + index] = channels.b;
  redBytes[redBytesOffset + index] = channels.r * 255.0;
  greenBytes[greenBytesOffset + index] = channels.g * 255.0;
  blueBytes[blueBytesOffset + index] = channels.b * 255.0;`
    })
  );
  return {rgb, normalized, bytes};
}

/** Share the image embedding and mask destinations across the live decoder slots. */
function createMobileSAMDecoder(
  buffers: SceneBuffers,
  size: ImageSize,
  image: MobileSAMImageBands,
  weights: MobileSAMWeights,
  detector: GPUImageObjectDetectionOutput
) {
  const sizes = getMobileSAMOutputSizes(size, 0, true, false);
  const embedding = buffers.view('sam-image-embedding', 'float32', sizes.embedding);
  const status = buffers.status('sam-encode', 'complete');
  buffers.graph.add(
    new GPUImageSegmentAnything({
      id: 'sam-encode',
      device: buffers.device,
      stage: 'encode',
      grid: size,
      image,
      weights,
      output: {embedding, status}
    })
  );
  const logits = buffers.view('sam-mask-logits', 'float32', sizes.maskLogits);
  const lowResolutionLogits = buffers.view(
    'sam-low-resolution',
    'float32',
    sizes.lowResolutionLogits
  );
  const score = buffers.view('sam-mask-iou', 'float32', 1);
  const decoded = buffers.view('sam-decode-complete', 'uint32', 1);
  return {
    encoded: status.complete,
    decode(slot: number) {
      buffers.graph.add(
        new GPUImageSegmentAnything({
          id: `sam-decode-${slot}`,
          device: buffers.device,
          stage: 'decode',
          grid: size,
          weights,
          embedding,
          inputStatus: status,
          box: getGPUDetectionBoxPrompt(buffers.graph, detector.boxes, slot, detector.boxes.length),
          multimask: false,
          output: {maskLogits: logits, lowResolutionLogits, iou: score, status: {complete: decoded}}
        })
      );
      return {decoded, logits, score};
    }
  };
}

export function addPhotoMasks(
  buffers: SceneBuffers,
  size: ImageSize,
  image: MobileSAMImageBands,
  weights: MobileSAMWeights,
  detector: GPUImageObjectDetectionOutput,
  geometryComplete: GraphDataView<'uint32'>,
  createDecoder = createMobileSAMDecoder
) {
  const liveCount = detector.boxes.length;
  const pixelCount = size.width * size.height;
  const labels = buffers.view('photo-instance-ids', 'uint32', pixelCount);
  buffers.graph.add(
    createFillNode(buffers.graph, {
      id: 'sam-initialize-labels',
      operation: 'ask-the-scene-photo',
      view: labels,
      type: 'u32',
      value: `${GPU_BACKGROUND_LABEL}u`
    })
  );
  const decoder =
    liveCount > 0 ? createDecoder(buffers, size, image, weights, detector) : undefined;
  const complete = buffers.view('photo-geometry-complete', 'uint32', 1);
  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: decoder ? 'sam-initialize-certificate' : 'photo-empty-geometry-certificate',
      operation: 'ask-the-scene-photo',
      invocationCount: 1,
      constants: {LIVE_ROWS: liveCount},
      declarations: 'override LIVE_ROWS: u32;',
      bindings: [
        {name: 'count', view: detector.status.count, type: 'u32', access: 'read'},
        {name: 'requiredCount', view: detector.status.requiredCount, type: 'u32', access: 'read'},
        {name: 'overflow', view: detector.status.overflow, type: 'u32', access: 'read'},
        {name: 'invalidCount', view: detector.status.invalidCount, type: 'u32', access: 'read'},
        {name: 'detectorComplete', view: detector.status.complete, type: 'u32', access: 'read'},
        ...(decoder
          ? [{name: 'encoded', view: decoder.encoded, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'geometryComplete', view: geometryComplete, type: 'u32', access: 'read'},
        {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  complete[completeOffset] = u32(count[countOffset] == LIVE_ROWS &&
    requiredCount[requiredCountOffset] == LIVE_ROWS && overflow[overflowOffset] == 0u &&
    invalidCount[invalidCountOffset] == 0u && detectorComplete[detectorCompleteOffset] == 1u &&
    ${decoder ? 'encoded[encodedOffset] == 1u &&' : ''} geometryComplete[geometryCompleteOffset] == 1u);`
    })
  );
  if (!decoder) return {labels, complete};
  const bestScore = buffers.view('sam-best-pixel-score', 'float32', pixelCount);
  for (let slot = 0; slot < liveCount; slot++) {
    const {decoded, logits, score} = decoder.decode(slot);
    buffers.graph.add(
      createWGSLKernelNode(buffers.graph, {
        id: `sam-mask-${slot}-paint`,
        operation: 'ask-the-scene-photo',
        invocationCount: pixelCount,
        constants: {SLOT: slot, BACKGROUND: GPU_BACKGROUND_LABEL},
        declarations: 'override SLOT: u32; override BACKGROUND: u32;',
        bindings: [
          {name: 'decoded', view: decoded, type: 'u32', access: 'read'},
          {name: 'logits', view: logits, type: 'f32', access: 'read'},
          {name: 'score', view: score, type: 'f32', access: 'read'},
          {name: 'labels', view: labels, type: 'u32', access: 'read_write'},
          {name: 'bestScore', view: bestScore, type: 'f32', access: 'read_write'},
          {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
  let candidate = score[scoreOffset];
  let finite = (bitcast<u32>(candidate) & 0x7f800000u) != 0x7f800000u;
  if (decoded[decodedOffset] != 1u || !finite) {
    // Only invocation zero writes the scalar. The graph orders the decodes and paints.
    if (index == 0u) { complete[completeOffset] = 0u; }
    return;
  }
  if (!(logits[logitsOffset + index] > 0.0)) { return; }
  // Any finite value can claim an unassigned pixel. Earlier rows keep equal scores.
  if (labels[labelsOffset + index] != BACKGROUND && candidate <= bestScore[bestScoreOffset + index]) {
    return;
  }
  labels[labelsOffset + index] = SLOT;
  bestScore[bestScoreOffset + index] = candidate;`
      })
    );
  }
  return {labels, complete};
}

export function addDetectorBands(
  buffers: SceneBuffers,
  size: ImageSize,
  rgb: GraphDataView<'uint32'>
): MobileSAMImageBands {
  const pixelCount = DETECTOR_SIDE ** 2;
  const red = buffers.view('detector-red', 'float32', pixelCount);
  const green = buffers.view('detector-green', 'float32', pixelCount);
  const blue = buffers.view('detector-blue', 'float32', pixelCount);
  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: 'resize-rf-detr-input',
      operation: 'ask-the-scene-photo',
      invocationCount: pixelCount,
      declarations: `${PHOTO_RGB_BILINEAR_WGSL}\noverride SIDE: u32;`,
      constants: {WIDTH: size.width, HEIGHT: size.height, SIDE: DETECTOR_SIDE},
      bindings: [
        {name: 'rgb', view: rgb, type: 'u32', access: 'read'},
        {name: 'red', view: red, type: 'f32', access: 'read_write'},
        {name: 'green', view: green, type: 'f32', access: 'read_write'},
        {name: 'blue', view: blue, type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let edge = vec2f(pixelCentreToEdge(f32(index % SIDE)), pixelCentreToEdge(f32(index / SIDE)));
  let source = (edge / f32(SIDE)) * vec2f(f32(WIDTH), f32(HEIGHT));
  let color = samplePhoto(vec2f(pixelEdgeToCentre(source.x), pixelEdgeToCentre(source.y)));
  red[redOffset + index] = color.r;
  green[greenOffset + index] = color.g;
  blue[blueOffset + index] = color.b;`
    })
  );
  return [
    {id: 'detector-red', format: 'float32', storage: {kind: 'buffer', values: red}},
    {id: 'detector-green', format: 'float32', storage: {kind: 'buffer', values: green}},
    {id: 'detector-blue', format: 'float32', storage: {kind: 'buffer', values: blue}}
  ];
}

function declarePhotoDetection(buffers: SceneBuffers, bitmap: ImageBitmap, weights: PhotoWeights) {
  const size = {width: bitmap.width, height: bitmap.height};
  const bands = addPhotoBands(buffers, bitmap);
  // The positive, diagonal affine publishes detector envelopes directly in photo pixel edges.
  const detectorGrid: GPURasterMetadata = {
    width: DETECTOR_SIDE,
    height: DETECTOR_SIDE,
    affine: [size.width / DETECTOR_SIDE, 0, 0, 0, size.height / DETECTOR_SIDE, 0],
    pixelInterpretation: 'area'
  };
  const detector = {
    boxes: buffers.view('photo-detection-boxes', 'float32x4', PHOTO_OBJECT_CAPACITY),
    scores: buffers.view('photo-detection-scores', 'float32', PHOTO_OBJECT_CAPACITY),
    classIds: buffers.view('photo-class-ids', 'uint32', PHOTO_OBJECT_CAPACITY),
    queryIds: buffers.view('photo-detection-queries', 'uint32', PHOTO_OBJECT_CAPACITY),
    status: buffers.status(
      'detector',
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'invalidCount'
    )
  };
  const parameters = getGPUImageObjectDetectionParameterValues(detectorGrid);
  buffers.graph.add(
    new GPUImageObjectDetection({
      id: 'detect-photo-objects',
      device: buffers.device,
      grid: detectorGrid,
      image: addDetectorBands(buffers, size, bands.rgb),
      classCount: weights.classNames.length,
      weights: {
        buffers: weights.detector.map((values, index) =>
          buffers.view(`detector-shard-${index}`, 'float32', values.length, values)
        ),
        maximumBufferBytes: weights.detectorLayout.maximumBufferBytes
      },
      parameters: buffers.view(
        'photo-detector-parameters',
        'float32',
        parameters.length,
        parameters
      ),
      output: detector
    })
  );
  return {bands, detector};
}

export function readDetectorPrefix(count: number, capacity: number): number {
  validateCapacity('ask-the-scene-photo', 'detector count', count, 0, capacity);
  return count;
}

export async function addPhotoInput(
  buffers: SceneBuffers,
  photo: DecodedPhoto,
  weights: PhotoWeights,
  signal?: AbortSignal
): Promise<SceneInput> {
  const {bitmap, originalSize, sha256} = photo;
  const size = {width: bitmap.width, height: bitmap.height};
  const pixelCount = size.width * size.height;
  const first = new SceneBuffers(buffers.device, 'ask-the-scene-detection');
  let staged: ReturnType<typeof declarePhotoDetection>;
  let detectionGraph: ReturnType<typeof describeGPUCommandGraph>;
  let rgb: GraphDataView<'uint32'>;
  let normalized: MobileSAMImageBands;
  let bytes: MobileSAMImageBands;
  let detector: GPUImageObjectDetectionOutput;
  try {
    const recorder = new GPUComputationRecorder();
    recorder.recordKernels(first.graph);
    staged = declarePhotoDetection(first, bitmap, weights);
    const compiled = await first.graph.compileAsync();
    let liveCount: number;
    try {
      detectionGraph = describeGPUCommandGraph(compiled, {recorder});
      await submitGraph(buffers.device, compiled);
      liveCount = readDetectorPrefix(
        new Uint32Array(await first.read(staged.detector.status.count))[0],
        PHOTO_OBJECT_CAPACITY
      );
    } finally {
      compiled.destroy();
    }
    signal?.throwIfAborted();
    const transferBand = (band: MobileSAMImageBands[number]): MobileSAMImageBands[number] => ({
      ...band,
      storage: {kind: 'buffer', values: buffers.transfer(first, band.id, band.storage.values)}
    });
    rgb = buffers.transfer(first, 'photo-rgb', staged.bands.rgb);
    normalized = [
      transferBand(staged.bands.normalized[0]),
      transferBand(staged.bands.normalized[1]),
      transferBand(staged.bands.normalized[2])
    ];
    bytes = [
      transferBand(staged.bands.bytes[0]),
      transferBand(staged.bands.bytes[1]),
      transferBand(staged.bands.bytes[2])
    ];
    const data = staged.detector;
    detector = {
      boxes: buffers.transfer(first, 'photo-detection-boxes', data.boxes, liveCount),
      scores: buffers.transfer(first, 'photo-detection-scores', data.scores, liveCount),
      classIds: buffers.transfer(first, 'photo-class-ids', data.classIds, liveCount),
      queryIds: buffers.transfer(first, 'photo-detection-queries', data.queryIds, liveCount),
      status: {
        count: buffers.transfer(first, 'detector-count', data.status.count),
        requiredCount: buffers.transfer(first, 'detector-requiredCount', data.status.requiredCount),
        overflow: buffers.transfer(first, 'detector-overflow', data.status.overflow),
        complete: buffers.transfer(first, 'detector-complete', data.status.complete),
        invalidCount: buffers.transfer(first, 'detector-invalidCount', data.status.invalidCount)
      }
    };
  } finally {
    first.destroy();
  }
  const geometry = {
    pointMap: buffers.view('photo-point-map', 'float32x3', pixelCount),
    normals: buffers.view('photo-normal-map', 'float32x3', pixelCount),
    depth: buffers.view('photo-depth', 'float32', pixelCount),
    validity: buffers.view('photo-depth-validity', 'uint32', pixelCount),
    fieldOfView: buffers.view('photo-field-of-view', 'float32x2', 1),
    cameraBoundary: buffers.view('photo-camera-boundary', 'uint32', 1),
    status: buffers.status(
      'moge',
      'complete',
      'approximation',
      'converged',
      'iterationLimitReached',
      'iterationCount'
    )
  } satisfies GPUImageGeometryEstimateOutput;
  buffers.graph.add(
    new GPUImageGeometryEstimate({
      id: 'estimate-photo-geometry',
      device: buffers.device,
      grid: size,
      image: normalized,
      tokenBudget: 400,
      weights: {
        buffers: weights.moge.map((values, index) =>
          buffers.view(`moge-shard-${index}`, 'float32', values.length, values)
        ),
        layout: weights.mogeLayout
      },
      output: geometry
    })
  );

  const mobileSam =
    detector.boxes.length === 0
      ? {}
      : Object.fromEntries(
          Object.entries(weights.mobileSam).map(([name, values]) => [
            name,
            buffers.view(`mobile-sam-${name}`, 'float32', values.length, values)
          ])
        );
  const masks = addPhotoMasks(buffers, size, bytes, mobileSam, detector, geometry.status.complete);
  const textSearch = weights.tinyclip
    ? addTinyCLIPPhotoSearch(buffers, size, rgb, detector, weights.tinyclip, originalSize)
    : undefined;
  return {
    kind: 'photo',
    size,
    originalSize,
    sourceSha256: sha256,
    frame: {...geometry, rgb, labels: masks.labels},
    complete: masks.complete,
    approximation: geometry.status.approximation,
    objectStatus: {
      complete: detector.status.complete,
      overflow: detector.status.overflow,
      invalidCount: detector.status.invalidCount
    },
    fieldOfView: geometry.fieldOfView,
    classIds: detector.classIds,
    classes: weights.classNames,
    nameObject: (objectId, className) => `${className ?? 'Object'} · ${objectId + 1}`,
    textSelection: textSearch?.select,
    retained: textSearch?.retained,
    detections: {
      boxes: detector.boxes,
      embeddingsComplete: textSearch?.embeddingsComplete
    },
    sourceGraphs: [detectionGraph],
    revision: photoSceneIdentity(sha256, weights.identity)
  };
}

export function photoSceneIdentity(photoSha256: string, checkpointIdentity: string): string {
  return JSON.stringify({photoSha256, checkpointIdentity});
}
