// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';
import {
  CameraRigFrameSynchronizer,
  getGPUCameraRigFrameStampValues,
  getGPUCameraRigFramesParameterValues,
  type GPUCameraRigFrameSet,
  type GPUCameraRigFrameWindows
} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {
  packGPUFrameStamp,
  packGPUPoseRecord
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  CAMERAS,
  FRAME_COUNT,
  MAXIMUM_SKEW_MILLISECONDS,
  PINHOLE_RECORD,
  STEP_MILLISECONDS,
  viewAToViewB
} from './scene';

export const CLOCK_EPOCH_MICROSECONDS = 100_000;

export function makeSynchronizer(toleranceMilliseconds = MAXIMUM_SKEW_MILLISECONDS, live = false) {
  validateFiniteNumber(
    'camera-rig',
    'toleranceMilliseconds',
    toleranceMilliseconds,
    0,
    STEP_MILLISECONDS / 2
  );
  return new CameraRigFrameSynchronizer({
    cameras: CAMERAS.map((camera, index) => ({
      id: camera.name,
      cameraToRig:
        index === 0
          ? packGPUPoseRecord([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0])
          : viewAToViewB(camera, CAMERAS[0]),
      intrinsics: PINHOLE_RECORD,
      nominalRateHz: 1000 / STEP_MILLISECONDS,
      timestampOffsetMicroseconds: live ? 0 : -1000 * camera.offsetMilliseconds
    })),
    toleranceMicroseconds: Math.round(1000 * toleranceMilliseconds)
  });
}

function missedCapture(camera: (typeof CAMERAS)[number], frame: number): boolean {
  // Force a single-feed handover while the southern cart is in both fields of view.
  if (frame === 18) return camera.name !== 'South';
  if (frame === 19) return camera.name !== 'West';
  if (frame === 30) return true;
  return (frame + 1) % camera.dropPeriod === 0;
}

export function replayWindows(frame: number): GPUCameraRigFrameWindows<number> {
  validateCapacity('camera-rig', 'frame', frame, 0, FRAME_COUNT - 1);
  return new Map(
    CAMERAS.map(camera => {
      if (missedCapture(camera, frame)) return [camera.name, []];
      return [
        camera.name,
        [frame - 1, frame, frame + 1].flatMap(candidate => {
          if (candidate < 0 || candidate >= FRAME_COUNT || missedCapture(camera, candidate))
            return [];
          const late = camera.name === 'South' && candidate % 23 === 8 ? 22 : 0;
          const early = camera.name === 'North' && candidate % 29 === 7 ? -22 : 0;
          const time =
            candidate * STEP_MILLISECONDS +
            (candidate ? camera.jitterMilliseconds + late + early : 0);
          return [
            {
              frameIndex: candidate,
              timestampMicroseconds:
                CLOCK_EPOCH_MICROSECONDS + Math.round(1000 * (time + camera.offsetMilliseconds)),
              source: Math.round(time * 1000)
            }
          ];
        })
      ];
    })
  );
}

export function replayAt(
  synchronizer: CameraRigFrameSynchronizer,
  frame: number,
  previous?: GPUCameraRigFrameSet<number>
): GPUCameraRigFrameSet<number> {
  return synchronizer.synchronize(
    CLOCK_EPOCH_MICROSECONDS + Math.round(frame * STEP_MILLISECONDS * 1000),
    replayWindows(frame),
    previous
  );
}

/** Keep each raw capture identity separate from the rig tick used to age composed results. */
export function getReplayFrameInputs(frameIndex: number, selection: GPUCameraRigFrameSet<number>) {
  return {
    availability: getGPUCameraRigFramesParameterValues(selection),
    sourceStamps: getGPUCameraRigFrameStampValues(selection),
    frameStamp: packGPUFrameStamp(
      {
        frameIndex,
        timestampMicroseconds: selection.referenceTimestampMicroseconds
      },
      'camera-rig'
    )
  };
}
