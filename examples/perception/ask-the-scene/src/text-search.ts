// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getGPUNeuralLayerNormParameterValues
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTinyCLIPEncoder,
  type GPUImageObjectDetectionOutput,
  type GPUTinyCLIPEncoderOutput
} from '@luma-contributors/analysis/raster-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPU_CAMERA_GEOMETRY_WGSL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {PHOTO_RGB_BILINEAR_WGSL} from './photo-resampling';
import {getTensor, type PhotoWeights} from './photo-weights';
import {
  GPUTextPointing,
  type GPUTextPointingDetections,
  type GPUTextPointingQuery
} from '../../../../modules/analysis/src/raster-analysis/text-pointing/index';
import type {TextSelection} from './query';
import type {ImageSize} from './room';
import type {SceneBuffers} from './scene-buffers';

type WeightView = (name: string, shape: readonly number[]) => GraphDataView<'float32'>;

function encoderOutput(
  buffers: SceneBuffers,
  name: string,
  width: number
): GPUTinyCLIPEncoderOutput {
  return {
    pooledEmbedding: buffers.view(`${name}-pooled`, 'float32', width),
    embedding: buffers.view(`${name}-embedding`, 'float32', width),
    status: buffers.status(name, 'complete')
  };
}

function addCrop(
  buffers: SceneBuffers,
  size: ImageSize,
  rgb: GraphDataView<'uint32'>,
  detector: GPUImageObjectDetectionOutput,
  slot: number,
  imageSize: number,
  image: GraphDataView<'float32'>
) {
  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: `tinyclip-crop-${slot}`,
      operation: 'ask-the-scene-tinyclip',
      invocationCount: imageSize ** 2,
      constants: {WIDTH: size.width, HEIGHT: size.height, IMAGE_SIDE: imageSize, SLOT: slot},
      declarations: /* wgsl */ `
${PHOTO_RGB_BILINEAR_WGSL}
override IMAGE_SIDE: u32;
override SLOT: u32;
`,
      bindings: [
        {name: 'rgb', view: rgb, type: 'u32', access: 'read'},
        {name: 'boxes', view: detector.boxes, type: 'f32', access: 'read'},
        {name: 'liveCount', view: detector.status.count, type: 'u32', access: 'read'},
        {name: 'crop', view: image, type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  var normalized = vec3f(0.0);
  if (SLOT < liveCount[liveCountOffset]) {
    let start = boxesOffset + SLOT * 4u;
    let lower = vec2f(boxes[start], boxes[start + 1u]);
    let upper = vec2f(boxes[start + 2u], boxes[start + 3u]);
    let fraction = (vec2f(f32(index % IMAGE_SIDE), f32(index / IMAGE_SIDE)) + vec2f(0.5)) / f32(IMAGE_SIDE);
    // Detector boxes use pixel edges. Conversion to a centre-indexed bilinear grid subtracts half a pixel.
    let edge = mix(lower, upper, fraction);
    let pixel = vec2f(pixelEdgeToCentre(edge.x), pixelEdgeToCentre(edge.y));
    normalized = (samplePhoto(pixel) - vec3f(0.48145466, 0.4578275, 0.40821073)) /
      vec3f(0.26862954, 0.26130258, 0.27577711);
  }
  let area = IMAGE_SIDE * IMAGE_SIDE;
  crop[cropOffset + index] = normalized.r;
  crop[cropOffset + area + index] = normalized.g;
  crop[cropOffset + 2u * area + index] = normalized.b;`
    })
  );
}

export function addTinyCLIPPhotoSearch(
  owner: SceneBuffers,
  size: ImageSize,
  rgb: GraphDataView<'uint32'>,
  detector: GPUImageObjectDetectionOutput,
  tinyclip: NonNullable<PhotoWeights['tinyclip']>,
  originalSize = size
):
  | {
      select: TextSelection;
      retained: readonly GraphDataView[];
      embeddingsComplete: GraphDataView<'uint32'>;
    }
  | undefined {
  if (detector.boxes.length === 0) return undefined;
  const id = 'ask-the-scene-tinyclip';
  const {weights, layout} = tinyclip;
  const {tokenizer, embeddingWidth, imageSize, patchSize} = layout;
  const capacity = detector.boxes.length;

  const textViews = new Map<string, GraphDataView<'float32'>>();
  const read: WeightView = (name, shape) => {
    const values = getTensor(weights, name, shape);
    const view = owner.view(`tinyclip-${name}`, 'float32', values.length, values);
    if (name.startsWith('text.')) textViews.set(name, view);
    return view;
  };
  // Validate and upload all text tensors while caller-supplied archive bytes are available.
  layout.text(read);
  const {weights: imageWeights, ...visionWeights} = layout.vision(read);
  const image = owner.view('tinyclip-model-crop', 'float32', 3 * imageSize ** 2);
  const tower = {kind: 'image' as const, imageSize, patchSize, image, ...visionWeights};
  const normalize = getGPUNeuralLayerNormParameterValues();
  const parameters = owner.view('tinyclip-image-normalize', 'float32', normalize.length, normalize);
  const encoded = encoderOutput(owner, 'tinyclip-image', embeddingWidth);
  const embeddings = owner.view('tinyclip-region-embeddings', 'float32', capacity * embeddingWidth);
  const imageComplete = owner.view('tinyclip-region-complete', 'uint32', capacity);
  for (let slot = 0; slot < capacity; slot++) {
    addCrop(owner, size, rgb, detector, slot, imageSize, image);
    owner.graph.add(
      new GPUTinyCLIPEncoder({
        id: `tinyclip-image-${slot}`,
        tower,
        parameters,
        ...imageWeights,
        output: encoded
      })
    );
    owner.graph.add(
      createWGSLKernelNode(owner.graph, {
        id: `tinyclip-publish-region-${slot}`,
        operation: id,
        invocationCount: embeddingWidth,
        constants: {SLOT: slot, EMBEDDING_WIDTH: embeddingWidth},
        declarations: 'override SLOT: u32; override EMBEDDING_WIDTH: u32;',
        bindings: [
          {name: 'encoded', view: encoded.embedding, type: 'f32', access: 'read'},
          {name: 'usable', view: encoded.status.complete, type: 'u32', access: 'read'},
          {name: 'liveCount', view: detector.status.count, type: 'u32', access: 'read'},
          {name: 'regions', view: embeddings, type: 'f32', access: 'read_write'},
          {name: 'regionComplete', view: imageComplete, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
  let valid = SLOT < liveCount[liveCountOffset] && usable[usableOffset] == 1u;
  regions[regionsOffset + SLOT * EMBEDDING_WIDTH + index] = select(0.0, encoded[encodedOffset + index], valid);
  if (index == 0u) { regionComplete[regionCompleteOffset + SLOT] = select(0u, 1u, valid); }`
      })
    );
  }

  const select: TextSelection = (buffers, prompt) => {
    const tokens = tokenizer.tokenize(prompt);
    if (tokens.truncated) throw new Error('The prompt is too long for this TinyCLIP checkpoint.');
    const readText: WeightView = name => {
      const source = textViews.get(name);
      if (!source) throw new Error(`Missing TinyCLIP text tensor ${name}.`);
      return buffers.borrow(owner, `query-${name}`, source);
    };
    const output = encoderOutput(buffers, 'tinyclip-text', embeddingWidth);
    const {weights: textWeights, tokenEmbedding} = layout.text(readText);
    buffers.graph.add(
      new GPUTinyCLIPEncoder({
        id: 'tinyclip-text',
        ...textWeights,
        parameters: buffers.view('tinyclip-text-normalize', 'float32', normalize.length, normalize),
        tower: {
          kind: 'text',
          contextLength: tokenizer.contextLength,
          vocabularySize: tokenizer.vocabularySize,
          startTokenId: tokenizer.startTokenId,
          endTokenId: tokenizer.endTokenId,
          tokenIds: buffers.view(
            'tinyclip-token-ids',
            'uint32',
            tokens.tokenIds.length,
            tokens.tokenIds
          ),
          endTokenPosition: buffers.view(
            'tinyclip-token-end',
            'uint32',
            1,
            tokens.endTokenPosition
          ),
          tokenEmbedding
        },
        output
      })
    );
    return addPhotoTextPointing(
      buffers,
      size,
      originalSize,
      {
        pixelBoxes: buffers.borrow(owner, 'tinyclip-detector-boxes', detector.boxes),
        status: {
          count: buffers.borrow(owner, 'tinyclip-detector-count', detector.status.count),
          requiredCount: buffers.borrow(
            owner,
            'tinyclip-detector-required-count',
            detector.status.requiredCount
          ),
          overflow: buffers.borrow(owner, 'tinyclip-detector-overflow', detector.status.overflow),
          complete: buffers.borrow(owner, 'tinyclip-detector-complete', detector.status.complete),
          invalidCount: buffers.borrow(
            owner,
            'tinyclip-detector-invalid',
            detector.status.invalidCount
          )
        }
      },
      {
        kind: 'tinyclip',
        embeddingWidth,
        text: output,
        imageEmbeddings: buffers.borrow(owner, 'tinyclip-crop-embeddings', embeddings),
        imageComplete: buffers.borrow(owner, 'tinyclip-crop-complete', imageComplete)
      },
      layout.pointingParameters
    );
  };
  return {
    select,
    embeddingsComplete: imageComplete,
    retained: [
      ...textViews.values(),
      embeddings,
      imageComplete,
      detector.boxes,
      ...Object.values(detector.status)
    ]
  };
}

/** Ground the existing crop and text embeddings and preserve detector row identity. */
export function addPhotoTextPointing(
  buffers: SceneBuffers,
  size: ImageSize,
  originalSize: ImageSize,
  detections: GPUTextPointingDetections,
  query: Extract<GPUTextPointingQuery, {kind: 'tinyclip'}>,
  parameterValues: Float32Array
): ReturnType<TextSelection> {
  const capacity = detections.pixelBoxes.length;
  const output = {
    points: buffers.view('tinyclip-points', 'float32x4', capacity),
    confidence: buffers.view('tinyclip-confidence', 'float32', capacity),
    instance: buffers.view('tinyclip-source-rows', 'uint32', capacity),
    status: buffers.status(
      'tinyclip-pointing',
      'count',
      'requiredCount',
      'overflow',
      'complete',
      'invalidCount'
    )
  };
  buffers.graph.add(
    new GPUTextPointing({
      id: 'tinyclip-text-pointing',
      width: size.width,
      height: size.height,
      detections,
      query,
      parameters: buffers.view(
        'tinyclip-pointing-parameters',
        'float32',
        parameterValues.length,
        parameterValues
      ),
      output
    })
  );

  let points = output.points;
  if (size.width !== originalSize.width || size.height !== originalSize.height) {
    points = buffers.view('tinyclip-original-points', 'float32x4', capacity);
    buffers.graph.add(
      createWGSLKernelNode(buffers.graph, {
        id: 'tinyclip-original-image-coordinates',
        operation: 'ask-the-scene-tinyclip',
        invocationCount: capacity,
        declarations: `
override SCALE_X: f32;
override SCALE_Y: f32;
${GPU_CAMERA_GEOMETRY_WGSL}`,
        constants: {
          SCALE_X: originalSize.width / size.width,
          SCALE_Y: originalSize.height / size.height
        },
        bindings: [
          {name: 'sourcePoints', view: output.points, type: 'f32', access: 'read'},
          {name: 'count', view: output.status.count, type: 'u32', access: 'read'},
          {name: 'originalPoints', view: points, type: 'f32', access: 'read_write'}
        ],
        body: /* wgsl */ `
  if (index >= count[countOffset]) { return; }
  let source = sourcePointsOffset + 4u * index;
  let destination = originalPointsOffset + 4u * index;
  originalPoints[destination] = pixelEdgeToCentre(pixelCentreToEdge(sourcePoints[source]) * SCALE_X);
  originalPoints[destination + 1u] = pixelEdgeToCentre(pixelCentreToEdge(sourcePoints[source + 1u]) * SCALE_Y);
  originalPoints[destination + 2u] = sourcePoints[source + 2u];
  originalPoints[destination + 3u] = sourcePoints[source + 3u];`
      })
    );
  }
  return {
    ...output,
    points,
    detectorObjectRows: buffers.view(
      'tinyclip-scene-rows',
      'uint32',
      capacity,
      Uint32Array.from({length: capacity}, (_, index) => index)
    )
  };
}
