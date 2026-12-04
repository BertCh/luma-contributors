// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {SAM2_HIERA_TINY} from './sam2-parameters';
import {planSAM2VideoFrame} from './sam2-video-frame';
import {
  SAM2_VIDEO_ID,
  SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
  validateSAM2VideoInputMode
} from './sam2-video-parameters';
import {
  getSAM2ProgramWeightLayout,
  packSAM2Layouts,
  type SAM2CheckpointTensors
} from './sam2-weights';

/** Named Meta checkpoint tensors and destination offsets for one video stage. */
export function getSAM2VideoWeightLayout(
  stage: 'initialize' | 'track',
  inputMode: 'decoder' | 'binary-mask' = 'decoder'
) {
  validateRequirement(
    SAM2_VIDEO_ID,
    stage === 'initialize' || stage === 'track',
    "stage must be 'initialize' or 'track'"
  );
  validateSAM2VideoInputMode(SAM2_VIDEO_ID, stage, inputMode);
  const {imageSize} = SAM2_HIERA_TINY;
  return getSAM2ProgramWeightLayout(
    planSAM2VideoFrame(
      SAM2_HIERA_TINY,
      {width: imageSize, height: imageSize},
      {
        stage,
        inputMode,
        memoryCapacity: SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
        pointCount: stage === 'initialize' && inputMode === 'decoder' ? 1 : 0,
        hasBox: false,
        hasMask: stage === 'initialize' && inputMode === 'decoder'
      }
    )
  );
}

/** Packs caller-supplied float32 tensors. With no stage, inputMode selects the initializer and tracking is also packed. */
export function prepareSAM2VideoWeights(
  checkpoint: SAM2CheckpointTensors,
  stage?: 'initialize' | 'track',
  inputMode: 'decoder' | 'binary-mask' = 'decoder'
): Readonly<Record<string, Float32Array>> {
  validateRequirement(
    SAM2_VIDEO_ID,
    Boolean(checkpoint),
    'checkpoint must supply named Float32 tensors'
  );
  const layouts =
    stage === undefined
      ? [getSAM2VideoWeightLayout('initialize', inputMode), getSAM2VideoWeightLayout('track')]
      : [getSAM2VideoWeightLayout(stage, inputMode)];
  return packSAM2Layouts(SAM2_VIDEO_ID, checkpoint, layouts);
}
