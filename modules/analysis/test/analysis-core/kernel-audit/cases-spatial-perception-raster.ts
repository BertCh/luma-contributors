// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {GPUCameraRigFrames} from '../../../src/raster-analysis/camera-rig-frames/index';
import {MAXIMUM_CAMERA_RIG_CAMERA_COUNT} from '../../../src/raster-analysis/camera-rig-frames/camera-rig-frames-parameters';
import {GPUDepthScaleConsistency} from '../../../src/raster-analysis/depth-scale-consistency/index';
import {
  DEPTH_SCALE_PARAMETER_COUNT,
  DEPTH_SCALE_STATE_LENGTH,
  MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT,
  MAXIMUM_DEPTH_SCALE_IMAGE_AXIS,
  MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT
} from '../../../src/raster-analysis/depth-scale-consistency/depth-scale-consistency-parameters';
import {GPUObjectPropagation} from '../../../src/raster-analysis/object-propagation/index';
import {
  GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH,
  MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT
} from '../../../src/raster-analysis/object-propagation/object-propagation-parameters';
import {
  GPUPerceptionLabelMaskStack,
  GPUPerceptionMaskLabelStack,
  GPUPerceptionMetrics,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_METRIC_ROWS,
  MAXIMUM_PERCEPTION_METRIC_THRESHOLDS,
  MAXIMUM_PERCEPTION_POINT_PREDICTIONS
} from '../../../src/raster-analysis/perception-metrics/index';
import {
  GPUTextPointing,
  GPU_TEXT_POINTING_LIMITS,
  GPU_TEXT_POINTING_PARAMETER_LENGTH
} from '../../../src/raster-analysis/text-pointing/index';
import {
  getGPUSmolVLMFramePlan,
  GPUSmolVLMFrameTiles,
  GPUVideoFrameTensor,
  VIDEO_FRAME_IDENTITY_WORD_COUNT
} from '../../../src/raster-analysis/video-frame-tensor/index';
import {
  VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT,
  VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
} from '../../../src/raster-analysis/video-frame-tensor/video-frame-tensor-parameters';
import {makeRigCamera} from '../../gpu-raster/camera-rig-frames/camera-rig-frames-reference';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const auditCases: KernelAuditCase[] = [];
function add(exportName: string, name: string, build: KernelAuditCase['build']): void {
  auditCases.push({exportName, name, build});
}

function makeDepthBand({view}: KernelAuditContext, length: number, id: string) {
  return {
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', length)},
    validity: view('uint32', length)
  };
}

function makePointingProps(
  {view}: KernelAuditContext,
  route: 'tinyclip' | 'dinov2' | 'phrase-selected'
): ConstructorParameters<typeof GPUTextPointing>[0] {
  const count = GPU_TEXT_POINTING_LIMITS.maximumObjectCount;
  const scalar = () => view('uint32', 1);
  const width = 64;
  const height = 64;
  const embeddingWidth = GPU_TEXT_POINTING_LIMITS.maximumExemplarWidth;
  const patchCount = GPU_TEXT_POINTING_LIMITS.maximumPatchCount;
  const query = {
    tinyclip: () => ({
      kind: 'tinyclip' as const,
      embeddingWidth: 512,
      text: {embedding: view('float32', 512), status: {complete: scalar()}},
      imageEmbeddings: view('float32', count * 512),
      imageComplete: view('uint32', count)
    }),
    dinov2: () => ({
      kind: 'dinov2' as const,
      embeddingWidth,
      patchColumns: width,
      patchRows: height,
      features: {
        patchEmbeddings: view('float32', patchCount * embeddingWidth),
        patchValidity: view('uint32', patchCount),
        status: {complete: scalar()}
      },
      exemplarEmbedding: view('float32', embeddingWidth),
      exemplarComplete: scalar()
    }),
    'phrase-selected': () => ({
      kind: 'phrase-selected' as const,
      sourceRows: view('uint32', count),
      confidence: view('float32', count)
    })
  }[route]();
  return {
    width,
    height,
    detections: {
      pixelBoxes: view('float32x4', count),
      status: {
        count: scalar(),
        requiredCount: scalar(),
        complete: scalar(),
        overflow: scalar(),
        candidateOverflow: scalar(),
        invalidCount: scalar()
      }
    },
    query,
    masks: Array.from({length: GPU_TEXT_POINTING_LIMITS.maximumMaskCount}, (_, index) => ({
      mask: index % 2 ? view('uint32', width * height) : view('float32', width * height),
      complete: scalar()
    })),
    parameters: view('float32', GPU_TEXT_POINTING_PARAMETER_LENGTH),
    output: {
      points: view('float32x4', count),
      pixelPoints: view('float32x2', count),
      confidence: view('float32', count),
      instance: view('uint32', count),
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        invalidCount: scalar(),
        complete: scalar()
      }
    }
  };
}
for (const route of ['tinyclip', 'dinov2', 'phrase-selected'] as const) {
  add(
    'GPUTextPointing',
    `maximum proposal slots with ${route} and multi-band mask distances`,
    context => {
      context.graph.add(new GPUTextPointing(makePointingProps(context, route)));
    }
  );
}
add('GPUTextPointing', 'proposal count above the maximum', context => {
  const props = makePointingProps(context, 'tinyclip');
  context.construct(GPUTextPointing, {
    ...props,
    detections: {
      ...props.detections,
      pixelBoxes: context.view('float32x4', GPU_TEXT_POINTING_LIMITS.maximumObjectCount + 1)
    }
  });
});

function makePropagationProps({view}: KernelAuditContext) {
  const grid = {width: 2048, height: 1024};
  const pixelCount = grid.width * grid.height;
  const objectCount = MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT;
  const scalar = () => view('uint32', 1);
  const objects = () => ({
    boxes: view('float32x4', objectCount),
    objectIds: view('uint32', objectCount),
    age: view('uint32', objectCount)
  });
  const flow = () => ({u: view('float32', pixelCount), v: view('float32', pixelCount)});
  return {
    grid,
    objectCount,
    objects: objects(),
    input: {
      id: 'labels',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', pixelCount)},
      validity: view('uint32', pixelCount)
    },
    flow: flow(),
    previousToReference: flow(),
    flowValidity: view('uint32', pixelCount),
    visibility: view('uint32', pixelCount),
    inputComplete: scalar(),
    flowComplete: scalar(),
    frameGap: scalar(),
    parameters: view('float32', GPU_OBJECT_PROPAGATION_PARAMETER_LENGTH),
    output: {
      ...objects(),
      propagatedFraction: view('float32', objectCount),
      validity: view('uint32', objectCount),
      drift: view('uint32', objectCount),
      currentToReference: flow(),
      mask: {
        values: view('uint32', pixelCount),
        validity: view('uint32', pixelCount),
        coverage: view('uint32', pixelCount),
        status: {complete: scalar(), unresolvedCount: scalar()}
      },
      status: {complete: scalar(), unresolvedCount: scalar()}
    }
  } satisfies ConstructorParameters<typeof GPUObjectPropagation>[0];
}

add(
  'GPUObjectPropagation',
  'maximum grid and slots with flow history and certificates',
  context => {
    context.graph.add(new GPUObjectPropagation(makePropagationProps(context)));
  }
);
add('GPUObjectPropagation', 'object count above the maximum', context => {
  context.construct(GPUObjectPropagation, {
    ...makePropagationProps(context),
    objectCount: MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT + 1
  });
});
add('GPUObjectPropagation', 'pixel count above the maximum', context => {
  const props = makePropagationProps(context);
  context.construct(GPUObjectPropagation, {
    ...props,
    grid: {...props.grid, height: props.grid.height + 1}
  });
});

function makeDepthScaleProps(
  context: KernelAuditContext,
  estimateShift: boolean,
  sampleCount = estimateShift
    ? MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT
    : MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT
): ConstructorParameters<typeof GPUDepthScaleConsistency>[0] {
  const {graph, view} = context;
  const grid = {width: 1024, height: 1024};
  const pixelCount = grid.width * grid.height;
  const scalar = () => view('uint32', 1);
  const state = graph.importBuffer({
    id: 'depth-scale-filter-state',
    byteLength: DEPTH_SCALE_STATE_LENGTH * 4,
    usage: Buffer.STORAGE
  });
  return {
    grid,
    depth: makeDepthBand(context, pixelCount, 'depth'),
    reference: {
      layout: 'landmarks',
      pixelRows: view('uint32', sampleCount),
      depth: makeDepthBand(context, sampleCount, 'reference'),
      weights: view('uint32', sampleCount),
      propagated: scalar(),
      status: {complete: scalar()}
    },
    estimateShift,
    parameters: view('float32', DEPTH_SCALE_PARAMETER_COUNT),
    state: graph.createDataView(state, {format: 'float32', length: DEPTH_SCALE_STATE_LENGTH}),
    estimatedWorldToCamera: {
      transform: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      validity: scalar()
    },
    knownWorldToCamera: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    output: {
      depth: makeDepthBand(context, pixelCount, 'aligned'),
      scale: view('float32', 1),
      variance: view('float32', 1),
      shift: view('float32', 1),
      validity: scalar(),
      inlierCount: scalar(),
      drift: {values: view('float32', 2), validity: scalar()},
      status: {
        complete: scalar(),
        invalidCount: scalar(),
        inputIncomplete: scalar(),
        approximation: scalar()
      }
    }
  };
}
for (const estimateShift of [true, false]) {
  const route = estimateShift ? 'affine' : 'scale-only';
  const maxSamples = estimateShift
    ? MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT
    : MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT;
  add('GPUDepthScaleConsistency', `maximum ${route} samples with pose and provenance`, context => {
    context.graph.add(new GPUDepthScaleConsistency(makeDepthScaleProps(context, estimateShift)));
  });
  add('GPUDepthScaleConsistency', `${route} sample count above the maximum`, context => {
    context.construct(
      GPUDepthScaleConsistency,
      makeDepthScaleProps(context, estimateShift, maxSamples + 1)
    );
  });
}
add('GPUDepthScaleConsistency', 'grid axis above the maximum', context => {
  const props = makeDepthScaleProps(context, true);
  context.construct(GPUDepthScaleConsistency, {
    ...props,
    grid: {width: MAXIMUM_DEPTH_SCALE_IMAGE_AXIS + 1, height: 1}
  });
});

function makeVideoProps(
  {device, graph, texture, view}: KernelAuditContext,
  external: boolean
): ConstructorParameters<typeof GPUVideoFrameTensor>[0] {
  Object.assign(device.limits, {maxBindGroups: 4, maxBindingsPerBindGroup: 1000});
  const width = 10;
  const height = 8;
  const tensorSize = [6, 4] as const;
  const pixels = tensorSize[0] * tensorSize[1];
  return {
    device,
    source: external
      ? {kind: 'external', texture: graph.importExternalTexture({id: 'video-image', width, height})}
      : {
          kind: 'texture',
          view: graph.createTextureView(texture('rgba8unorm', width, height, 'video-image'))
        },
    preset: 'smolvlm-single-view',
    tensorSize,
    sourceCrop: {left: 0, top: 0, width: 8, height: 6},
    dtype: 'float16',
    layout: 'NHWC',
    cropOrigin: view('uint32', VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT),
    parameters: view('float32', VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT),
    frameStamp: view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    output: {
      tensor: view('uint32', Math.ceil((3 * pixels) / 2)),
      validity: view('uint32', pixels),
      frameIdentity: view('uint32', VIDEO_FRAME_IDENTITY_WORD_COUNT),
      status: {complete: view('uint32', 1)}
    }
  };
}
for (const external of [true, false]) {
  add(
    'GPUVideoFrameTensor',
    external
      ? 'external frame staging and tensor publication'
      : 'RGBA texture with runtime crop, normalization and identity',
    context => {
      context.graph.add(new GPUVideoFrameTensor(makeVideoProps(context, external)));
    }
  );
}
add('GPUVideoFrameTensor', 'frame stamp without identity destination', context => {
  const props = makeVideoProps(context, false);
  context.construct(GPUVideoFrameTensor, {
    ...props,
    output: {...props.output, frameIdentity: undefined}
  });
});

function makeRigFramesProps({
  device,
  graph,
  buffer,
  texture,
  view
}: KernelAuditContext): ConstructorParameters<typeof GPUCameraRigFrames>[0] {
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const cameraCount = MAXIMUM_CAMERA_RIG_CAMERA_COUNT;
  const stampWords = cameraCount * GPU_FRAME_STAMP_LAYOUT.wordCount;
  const stampByteLength = stampWords * Uint32Array.BYTES_PER_ELEMENT;
  const tensorWords = Math.ceil((cameraCount * 3) / 2);
  const byteOffset = device.limits.minStorageBufferOffsetAlignment + 4;
  const tensor = graph.createDataView(buffer(byteOffset + 4 * tensorWords, 'rig-tensor'), {
    format: 'uint32',
    length: tensorWords,
    byteOffset
  });
  return {
    device,
    cameras: Array.from({length: cameraCount}, (_, index) => makeRigCamera(`camera-${index}`)),
    sources: Array.from({length: cameraCount}, () => ({
      kind: 'texture' as const,
      view: graph.createTextureView(texture('rgba8unorm', 2, 2))
    })),
    model: {tensorSize: [1, 1], layout: 'NHWC', dtype: 'float16'},
    toleranceMicroseconds: 3,
    normalizationParameters: view('float32', VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT),
    frameStamps: graph.createDataView(buffer(stampByteLength, 'rig-frame-stamps'), {
      format: 'uint32',
      length: stampWords
    }),
    parameters: view('uint32', cameraCount),
    output: {
      tensor,
      validity: view('uint32', cameraCount),
      cameraValidity: view('uint32', cameraCount),
      frameStamps: graph.createDataView(buffer(stampByteLength, 'rig-output-frame-stamps'), {
        format: 'uint32',
        length: stampWords
      }),
      status: {complete: view('uint32', 1)}
    }
  };
}
add(
  'GPUCameraRigFrames',
  'maximum rig with packed odd camera strides and shared stamps',
  context => {
    context.graph.add(new GPUCameraRigFrames(makeRigFramesProps(context)));
  }
);
add('GPUCameraRigFrames', 'camera count above the maximum', context => {
  const props = makeRigFramesProps(context);
  context.construct(GPUCameraRigFrames, {
    ...props,
    cameras: [...props.cameras, makeRigCamera('overflow')]
  });
});

function makeDenseMetricsOutput({view}: KernelAuditContext) {
  return {
    metrics: view('float32x4', 1),
    validCount: view('uint32', 1),
    validity: view('uint32', 1)
  };
}
for (const alignment of ['median', 'least-squares'] as const) {
  add('GPUPerceptionMetrics', `maximum depth rows with ${alignment} alignment`, context => {
    const rowCount = MAXIMUM_PERCEPTION_METRIC_ROWS;
    context.graph.add(
      new GPUPerceptionMetrics({
        metric: 'depth',
        prediction: makeDepthBand(context, rowCount, 'prediction'),
        reference: makeDepthBand(context, rowCount, 'reference'),
        alignment,
        output: makeDenseMetricsOutput(context)
      })
    );
  });
}
add('GPUPerceptionMetrics', 'maximum masked normal rows', context => {
  const {graph, view} = context;
  const rowCount = MAXIMUM_PERCEPTION_METRIC_ROWS;
  const normals = () => ({values: view('float32x3', rowCount), validity: view('uint32', rowCount)});
  graph.add(
    new GPUPerceptionMetrics({
      metric: 'normals',
      prediction: normals(),
      reference: normals(),
      mask: view('uint32', rowCount),
      output: makeDenseMetricsOutput(context)
    })
  );
});
add('GPUPerceptionMetrics', 'maximum flattened dense masks', ({graph, view}) => {
  const cellCount = MAXIMUM_PERCEPTION_METRIC_ROWS / MAXIMUM_PERCEPTION_METRIC_INSTANCES;
  graph.add(
    new GPUPerceptionMetrics({
      metric: 'masks',
      cellCount,
      prediction: view('uint32', MAXIMUM_PERCEPTION_METRIC_ROWS),
      reference: view('uint32', MAXIMUM_PERCEPTION_METRIC_ROWS),
      output: {iou: view('float32', MAXIMUM_PERCEPTION_METRIC_INSTANCES)}
    })
  );
});
function makeCompactMetricsProps({view}: KernelAuditContext, predictionCount: number) {
  const width = 128;
  const height = 128;
  const scalar = () => view('uint32', 1);
  return {
    metric: 'points',
    width,
    height,
    compactPrediction: {
      points: view('float32x4', predictionCount),
      confidence: view('float32', predictionCount),
      coordinateConvention: 'pixel-centre',
      status: {
        count: scalar(),
        complete: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        candidateOverflow: scalar(),
        invalidCount: scalar()
      }
    },
    reference: view('uint32', width * height * MAXIMUM_PERCEPTION_METRIC_INSTANCES),
    output: {
      metrics: view('float32x3', 1),
      pairCounts: view('uint32x3', 1),
      status: {complete: scalar()}
    }
  } satisfies ConstructorParameters<typeof GPUPerceptionMetrics>[0];
}
add('GPUPerceptionMetrics', 'maximum compact points and reference masks', context => {
  context.graph.add(
    new GPUPerceptionMetrics(makeCompactMetricsProps(context, MAXIMUM_PERCEPTION_POINT_PREDICTIONS))
  );
});
add('GPUPerceptionMetrics', 'compact prediction count above the maximum', context => {
  context.construct(
    GPUPerceptionMetrics,
    makeCompactMetricsProps(context, MAXIMUM_PERCEPTION_POINT_PREDICTIONS + 1)
  );
});
add('GPUPerceptionMetrics', 'maximum box pairs and AP thresholds', ({graph, view}) => {
  const instanceCount = MAXIMUM_PERCEPTION_METRIC_INSTANCES;
  const thresholds = MAXIMUM_PERCEPTION_METRIC_THRESHOLDS;
  const boxes = () => ({
    centerYaw: view('float32x4', instanceCount),
    size: view('float32x3', instanceCount),
    sceneIds: view('uint32', instanceCount)
  });
  graph.add(
    new GPUPerceptionMetrics({
      metric: 'boxes',
      prediction: boxes(),
      reference: boxes(),
      averagePrecision: {
        scores: view('float32', instanceCount),
        thresholds: view('float32', thresholds)
      },
      output: {
        iou: view('float32', instanceCount ** 2),
        averagePrecision: view('float32', thresholds)
      }
    })
  );
});
add(
  'GPUPerceptionLabelMaskStack',
  'maximum instance slots and flattened mask rows',
  ({graph, view}) => {
    const objectCount = MAXIMUM_PERCEPTION_METRIC_INSTANCES;
    graph.add(
      new GPUPerceptionLabelMaskStack({
        labels: view('uint32', MAXIMUM_PERCEPTION_METRIC_ROWS / objectCount),
        objectCount,
        output: view('uint32', MAXIMUM_PERCEPTION_METRIC_ROWS)
      })
    );
  }
);

add('GPUPerceptionMaskLabelStack', 'packed clip with a whole-clip certificate', ({graph, view}) => {
  const cellCount = 16;
  const scalar = () => view('uint32', 1);
  graph.add(
    new GPUPerceptionMaskLabelStack({
      cellCount,
      objectCount: 2,
      frames: [
        [
          {slot: 0, maskLogits: view('float32', cellCount), complete: scalar()},
          {slot: 1, maskLogits: view('float32', cellCount), complete: scalar()}
        ],
        []
      ],
      inputComplete: scalar(),
      output: {labels: view('uint32', 2 * cellCount), status: {complete: scalar()}}
    })
  );
});

for (const available of [true, false]) {
  add(
    'GPUSmolVLMFrameTiles',
    available ? 'maximum tile grid with split resize' : 'unavailable frame',
    ({device, graph, texture, view}) => {
      Object.assign(device.limits, {maxBindGroups: 4, maxBindingsPerBindGroup: 1000});
      const sourceSize = [1024, 896] as const;
      const plan = getGPUSmolVLMFramePlan(sourceSize);
      const pixelCount = plan.tensorSize[0] * plan.tensorSize[1];
      const source = available
        ? {
            kind: 'texture' as const,
            view: graph.createTextureView(texture('rgba8unorm', ...sourceSize))
          }
        : {kind: 'unavailable' as const, sourceSize};
      graph.add(
        new GPUSmolVLMFrameTiles({
          device,
          source,
          availability: available ? view('uint32', 1) : undefined,
          output: {
            tiles: plan.tiles.map(() => ({
              tensor: view('float32', 3 * pixelCount),
              validity: view('uint32', pixelCount),
              status: {complete: view('uint32', 1)}
            }))
          }
        })
      );
    }
  );
}

export const SPATIAL_PERCEPTION_RASTER_AUDIT_CASES: readonly KernelAuditCase[] = auditCases;
