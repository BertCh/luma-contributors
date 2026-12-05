// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {GPUBirdsEyeViewFusion} from '../../../src/raster-analysis/birds-eye-view-fusion/index';
import {
  GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH,
  MAXIMUM_BIRDS_EYE_VIEW_CAMERAS,
  MAXIMUM_BIRDS_EYE_VIEW_CLASSES
} from '../../../src/raster-analysis/birds-eye-view-fusion/birds-eye-view-fusion-parameters';
import {
  GPULoopPoseCorrespondences,
  GPULoopPoseEdge,
  GPUPlaceRecognition,
  GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT,
  GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT
} from '../../../src/raster-analysis/place-recognition/index';
import {
  MAXIMUM_EMBEDDING_WIDTH,
  MAXIMUM_KEYFRAME_COUNT,
  MAXIMUM_PATCH_COUNT,
  MAXIMUM_RESULT_COUNT
} from '../../../src/raster-analysis/place-recognition/place-recognition-parameters';
import {
  GPURigExtrinsicCalibration,
  type GPURigExtrinsicMatchObservation
} from '../../../src/raster-analysis/rig-extrinsic-calibration/index';
import {
  MAXIMUM_RIG_CAMERA_COUNT,
  MAXIMUM_RIG_HYPOTHESIS_COUNT,
  MAXIMUM_RIG_ITERATION_COUNT,
  MAXIMUM_RIG_KEYPOINT_COUNT,
  MAXIMUM_RIG_MATCH_COUNT,
  MAXIMUM_RIG_OBSERVATION_COUNT,
  RIG_CALIBRATION_PARAMETER_COUNT
} from '../../../src/raster-analysis/rig-extrinsic-calibration/rig-extrinsic-calibration-parameters';
import {
  GPUDepthTSDFFusion,
  GPUTSDFESDF,
  GPU_TSDF_ESDF_MAXIMUM_RADIUS
} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {
  GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH,
  MAXIMUM_IMAGE_AXIS
} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/depth-tsdf-fusion-parameters';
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

function importView<Format extends 'float32' | 'uint32' | 'uint32x2' | 'float32x4'>(
  {graph}: KernelAuditContext,
  id: string,
  format: Format,
  length: number
) {
  const wordsPerRow = {float32: 1, uint32: 1, uint32x2: 2, float32x4: 4};
  const byteLength = length * wordsPerRow[format] * 4;
  return graph.createDataView(graph.importBuffer({id, byteLength, usage: Buffer.STORAGE}), {
    format,
    length
  });
}

function makeTSDFProps(context: KernelAuditContext) {
  const {view} = context;
  const dimensions: [number, number, number] = [256, 128, 128];
  const image = {width: MAXIMUM_IMAGE_AXIS, height: 512};
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const pixelCount = image.width * image.height;
  const scalar = () => view('uint32', 1);
  return {
    grid: {dimensions, parameters: view('float32', 4)},
    image,
    range: makeDepthBand(context, pixelCount, 'range'),
    intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
    cameraToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    parameters: view('float32', GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH),
    color: view('float32x3', pixelCount),
    inputComplete: scalar(),
    reset: true,
    output: {
      distances: importView(context, 'tsdf-distances', 'float32', cellCount),
      weights: importView(context, 'tsdf-weights', 'float32', cellCount),
      validity: view('uint32', cellCount),
      color: importView(context, 'tsdf-colors', 'float32x4', cellCount),
      status: {
        count: scalar(),
        invalidCount: scalar(),
        invalidParameters: scalar(),
        inputIncomplete: scalar(),
        complete: scalar()
      }
    }
  } satisfies ConstructorParameters<typeof GPUDepthTSDFFusion>[0];
}
add('GPUDepthTSDFFusion', 'maximum voxels and pixels with masked range and color', context => {
  context.graph.add(new GPUDepthTSDFFusion(makeTSDFProps(context)));
});
add('GPUDepthTSDFFusion', 'image width above the maximum', context => {
  const props = makeTSDFProps(context);
  context.construct(GPUDepthTSDFFusion, {
    ...props,
    image: {...props.image, width: MAXIMUM_IMAGE_AXIS + 1}
  });
});

function makeESDFProps({view}: KernelAuditContext, useMaximumRadius: boolean) {
  // The maximum radius and maximum volume cannot share a cubic shape within the visit budget.
  const dimensions: [number, number, number] = useMaximumRadius ? [64, 64, 112] : [256, 128, 128];
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const scalar = () => view('uint32', 1);
  return {
    grid: {dimensions, parameters: view('float32', 4)},
    distances: view('float32', cellCount),
    validity: view('uint32', cellCount),
    maximumDistanceInVoxels: useMaximumRadius ? GPU_TSDF_ESDF_MAXIMUM_RADIUS : 3,
    inputComplete: scalar(),
    output: {
      distances: view('float32', cellCount),
      validity: view('uint32', cellCount),
      status: {
        invalidParameters: scalar(),
        inputIncomplete: scalar(),
        complete: scalar(),
        approximation: scalar()
      }
    }
  } satisfies ConstructorParameters<typeof GPUTSDFESDF>[0];
}
for (const useMaximumRadius of [true, false]) {
  add(
    'GPUTSDFESDF',
    useMaximumRadius
      ? 'maximum radius within the visit budget'
      : 'maximum volume with a bounded radius',
    context => {
      context.graph.add(new GPUTSDFESDF(makeESDFProps(context, useMaximumRadius)));
    }
  );
}
add('GPUTSDFESDF', 'radius above the maximum', context => {
  context.construct(GPUTSDFESDF, {
    ...makeESDFProps(context, true),
    maximumDistanceInVoxels: GPU_TSDF_ESDF_MAXIMUM_RADIUS + 1
  });
});

function makePlaceProps(context: KernelAuditContext) {
  const {view} = context;
  const patchCount = MAXIMUM_PATCH_COUNT;
  const embeddingWidth = MAXIMUM_EMBEDDING_WIDTH;
  const capacity = MAXIMUM_KEYFRAME_COUNT;
  const scalar = () => view('uint32', 1);
  return {
    patchCount,
    embeddingWidth,
    patches: {
      patchEmbeddings: view('float32', patchCount * embeddingWidth),
      patchValidity: view('uint32', patchCount),
      status: {complete: scalar()}
    },
    frameStamp: view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    parameters: view('uint32', GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT),
    database: {
      capacity,
      descriptors: importView(context, 'place-descriptors', 'float32', capacity * embeddingWidth),
      frameIndices: importView(context, 'place-indices', 'uint32x2', capacity),
      state: importView(
        context,
        'place-state',
        'uint32',
        GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT
      )
    },
    whitening: {
      dimensions: embeddingWidth,
      matrix: view('float32', embeddingWidth * embeddingWidth),
      mean: view('float32', embeddingWidth)
    },
    output: {
      descriptor: view('float32', embeddingWidth),
      validity: scalar(),
      ids: view('uint32x2', MAXIMUM_RESULT_COUNT),
      similarity: view('float32', MAXIMUM_RESULT_COUNT),
      status: {count: scalar(), requiredCount: scalar(), overflow: scalar(), complete: scalar()}
    }
  } satisfies ConstructorParameters<typeof GPUPlaceRecognition>[0];
}
add('GPUPlaceRecognition', 'maximum patches, whitening, database and top-k', context => {
  context.graph.add(new GPUPlaceRecognition(makePlaceProps(context)));
});
add('GPUPlaceRecognition', 'keyframe capacity above the maximum', context => {
  const props = makePlaceProps(context);
  context.construct(GPUPlaceRecognition, {
    ...props,
    database: {...props.database, capacity: MAXIMUM_KEYFRAME_COUNT + 1}
  });
});
add('GPUPlaceRecognition', 'patch count above the maximum', context => {
  context.construct(GPUPlaceRecognition, {
    ...makePlaceProps(context),
    patchCount: MAXIMUM_PATCH_COUNT + 1
  });
});
add('GPUPlaceRecognition', 'embedding width above the maximum', context => {
  context.construct(GPUPlaceRecognition, {
    ...makePlaceProps(context),
    embeddingWidth: MAXIMUM_EMBEDDING_WIDTH + 1
  });
});
add('GPUPlaceRecognition', 'result count above the maximum', context => {
  const props = makePlaceProps(context);
  context.construct(GPUPlaceRecognition, {
    ...props,
    output: {...props.output, ids: context.view('uint32x2', MAXIMUM_RESULT_COUNT + 1)}
  });
});

function makeCalibrationProps(
  {view}: KernelAuditContext,
  useTargets: boolean,
  matchCount = MAXIMUM_RIG_MATCH_COUNT
): ConstructorParameters<typeof GPURigExtrinsicCalibration>[0] {
  const cameraCount = MAXIMUM_RIG_CAMERA_COUNT;
  const observationCount = MAXIMUM_RIG_OBSERVATION_COUNT;
  const scalar = () => view('uint32', 1);
  const observations = Array.from({length: observationCount}, (_, frameSet) => {
    const pair = {frameSet, leftCamera: 0, rightCamera: 1 + (frameSet % (cameraCount - 1))};
    if (useTargets) {
      return {
        ...pair,
        kind: 'known-target' as const,
        leftPose: {
          targetToCamera: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
          validity: scalar()
        },
        rightPose: {
          transform: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount + 1),
          validity: scalar()
        }
      };
    }
    const scale: GPURigExtrinsicMatchObservation['scale'] =
      frameSet % 2 === 0
        ? {kind: 'depth', depth: view('float32', MAXIMUM_RIG_KEYPOINT_COUNT)}
        : {kind: 'baseline', baseline: view('float32', 1)};
    return {
      ...pair,
      kind: 'matches' as const,
      leftCoordinates: view('float32', 2 * MAXIMUM_RIG_KEYPOINT_COUNT),
      rightCoordinates: view('float32', 2 * MAXIMUM_RIG_KEYPOINT_COUNT),
      matches: {
        leftRows: view('uint32', matchCount),
        rightRows: view('uint32', matchCount),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          complete: scalar(),
          converged: scalar(),
          iterationLimitReached: scalar()
        }
      },
      scale
    };
  });
  return {
    cameraCount,
    ...(useTargets ? {} : {intrinsics: view('float32x4', cameraCount)}),
    observations,
    parameters: view('uint32', RIG_CALIBRATION_PARAMETER_COUNT),
    hypothesisCount: MAXIMUM_RIG_HYPOTHESIS_COUNT,
    maximumIterations: MAXIMUM_RIG_ITERATION_COUNT,
    output: {
      cameraToRig: view('float32', cameraCount * GPU_POSE_RECORD_LAYOUT.wordCount),
      validity: view('uint32', cameraCount),
      residuals: view('float32x2', cameraCount),
      edgeCounts: view('uint32', cameraCount),
      edgeStatus: view('uint32', observationCount),
      status: {
        code: scalar(),
        complete: scalar(),
        inputIncomplete: scalar(),
        iterationCount: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar()
      }
    }
  };
}
for (const useTargets of [true, false]) {
  add(
    'GPURigExtrinsicCalibration',
    useTargets
      ? 'maximum known-target observations'
      : 'maximum rig with metric depth and baseline matches',
    context => {
      context.graph.add(new GPURigExtrinsicCalibration(makeCalibrationProps(context, useTargets)));
    }
  );
}
add('GPURigExtrinsicCalibration', 'camera count above the maximum', context => {
  context.construct(GPURigExtrinsicCalibration, {
    ...makeCalibrationProps(context, true),
    cameraCount: MAXIMUM_RIG_CAMERA_COUNT + 1
  });
});
add('GPURigExtrinsicCalibration', 'observation count above the maximum', context => {
  const props = makeCalibrationProps(context, true);
  context.construct(GPURigExtrinsicCalibration, {
    ...props,
    observations: [...props.observations, props.observations[0]]
  });
});
add('GPURigExtrinsicCalibration', 'match count above the maximum', context => {
  context.construct(
    GPURigExtrinsicCalibration,
    makeCalibrationProps(context, false, MAXIMUM_RIG_MATCH_COUNT + 1)
  );
});
add('GPURigExtrinsicCalibration', 'views from a different graph', context => {
  const props = makeCalibrationProps(context, true);
  const foreignGraph = new GPUCommandGraph(context.device);
  const parameters = createTransientView(
    foreignGraph,
    'foreign-parameters',
    'uint32',
    RIG_CALIBRATION_PARAMETER_COUNT
  );
  context.graph.add(new GPURigExtrinsicCalibration({...props, parameters}));
});

function makeBEVProps(context: KernelAuditContext) {
  const {view} = context;
  const classCount = MAXIMUM_BIRDS_EYE_VIEW_CLASSES;
  const grid = {width: 512, height: 512};
  const cellCount = grid.width * grid.height;
  const imageGrid = {width: 64, height: 64};
  const pixelCount = imageGrid.width * imageGrid.height;
  const scalar = () => view('uint32', 1);
  return {
    grid,
    cameras: Array.from({length: MAXIMUM_BIRDS_EYE_VIEW_CAMERAS}, (_, cameraIndex) => ({
      imageGrid,
      depth: makeDepthBand(context, pixelCount, `camera-${cameraIndex}`),
      intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
      cameraToRig: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      classProbabilities: view('float32', pixelCount * classCount),
      availability: scalar(),
      inputComplete: scalar()
    })),
    classCount,
    rigToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
    frameStamp: view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount),
    parameters: view('uint32', GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH),
    output: {
      logOdds: view('sint32', cellCount),
      validity: view('uint32', cellCount),
      maximumHeight: view('float32', cellCount),
      coverageMask: view('uint32', cellCount),
      coverageCount: view('uint32', cellCount),
      lastSeenFrameStamp: importView(
        context,
        'bev-stamp-history',
        'uint32',
        cellCount * GPU_FRAME_STAMP_LAYOUT.wordCount
      ),
      lastSeenValidity: importView(context, 'bev-visibility-history', 'uint32', cellCount),
      classProbabilities: view('float32', cellCount * classCount),
      friction: view('float32', cellCount),
      status: {
        invalidCount: scalar(),
        invalidParameters: scalar(),
        inputIncomplete: scalar(),
        approximation: scalar(),
        complete: scalar()
      }
    }
  } satisfies ConstructorParameters<typeof GPUBirdsEyeViewFusion>[0];
}
add(
  'GPUBirdsEyeViewFusion',
  'maximum rig and semantic class count with shared stamp history',
  context => {
    context.graph.add(new GPUBirdsEyeViewFusion(makeBEVProps(context)));
  }
);
add('GPUBirdsEyeViewFusion', 'class count above the maximum', context => {
  context.construct(GPUBirdsEyeViewFusion, {
    ...makeBEVProps(context),
    classCount: MAXIMUM_BIRDS_EYE_VIEW_CLASSES + 1
  });
});

add('GPULoopPoseCorrespondences', 'stamped depth and match inputs', ({graph, view}) => {
  const scalar = () => view('uint32', 1);
  const stamp = () => view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
  graph.add(
    new GPULoopPoseCorrespondences({
      retrieval: {
        ids: view('uint32x2', 2),
        frameStamp: stamp(),
        status: {count: scalar(), complete: scalar()}
      },
      parameters: scalar(),
      candidateKeypoints: view('float32', 6),
      currentKeypoints: view('float32', 6),
      matches: {
        leftRows: view('uint32', 3),
        rightRows: view('uint32', 3),
        frameStamps: view('uint32', 2 * GPU_FRAME_STAMP_LAYOUT.wordCount),
        status: {count: scalar(), complete: scalar()}
      },
      candidateDepth: {
        width: 2,
        height: 2,
        depth: view('float32', 4),
        validity: view('uint32', 4),
        frameStamp: stamp(),
        intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
        cameraToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
        status: {complete: scalar()}
      },
      output: {
        worldPoints: view('float32x3', 3),
        currentPixels: view('float32x2', 3),
        validity: view('uint32', 3),
        status: {complete: scalar()}
      }
    })
  );
});

for (const direction of ['destinationToSource', 'sourceToDestination'] as const) {
  add('GPULoopPoseEdge', direction, ({graph, view}) => {
    const scalar = () => view('uint32', 1);
    graph.add(
      new GPULoopPoseEdge({
        direction,
        worldToCandidate: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
        absolutePose: {
          transform: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount + 1),
          validity: scalar(),
          inlierCount: scalar(),
          truncatedCost: view('float32', 1)
        },
        parameters: view('float32', 2),
        output: {
          measurement: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
          status: {validity: scalar()}
        }
      })
    );
  });
}

export const SPATIAL_PERCEPTION_MAPPING_AUDIT_CASES: readonly KernelAuditCase[] = auditCases;
