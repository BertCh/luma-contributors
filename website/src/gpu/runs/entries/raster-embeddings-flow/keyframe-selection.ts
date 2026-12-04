// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUKeyframeSelectionParameterValues,
  GPUKeyframeSelection,
  KEYFRAME_PARAMETER_COUNT,
  KEYFRAME_POSE_WORD_COUNT
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './keyframe-selection.parameters';

const CALIBRATION = {focalLengthX: 8, focalLengthY: 12, principalPointX: 20, principalPointY: 24};

const TIMELINE_LEFT = 0.11;
const TIMELINE_WIDTH = 0.78;

export default defineOperationRun({
  parameters,
  createInputs({world}) {
    // The headless fixture pauses, rotates, translates, loses tracks and then regains them.
    const landmarks = [
      [0, 0],
      [3, 1],
      [-3, 2],
      [1, -3],
      [2, 3]
    ];
    const visibleTracks = [4, 4, 4, 4, 2, 2, 5, 5];
    const rotated = [false, false, true, true, false, false, false, true];
    const frameCount = visibleTracks.length;
    const trackCount = landmarks.length;
    const frameSpacing = TIMELINE_WIDTH / (frameCount - 1);
    const frameX = (frame: number) => world.width * (TIMELINE_LEFT + frameSpacing * frame);
    const poses = Float32Array.from(
      visibleTracks.flatMap((_, frame) => {
        const center = Number(frame >= 3);
        return rotated[frame]
          ? [0, 1, 0, 0, -1, 0, 0, center, 0, 0, 1, 0]
          : [1, 0, 0, -center, 0, 1, 0, 0, 0, 0, 1, 0];
      })
    );
    const trackDots: number[] = [];
    const mask = new Uint32Array(frameCount * trackCount);
    const positions = Float32Array.from(
      landmarks.flatMap(([worldX, worldY], track) =>
        visibleTracks.flatMap((count, frame) => {
          if (track >= count) return [NaN, NaN];
          mask[track * frameCount + frame] = 1;
          trackDots.push(frameX(frame), 0.54 + 0.075 * track);
          const relativeX = worldX - Number(frame >= 3);
          const column = rotated[frame] ? worldY : relativeX;
          const row = rotated[frame] ? -relativeX : worldY;
          return [
            CALIBRATION.principalPointX + (CALIBRATION.focalLengthX * column) / 4,
            CALIBRATION.principalPointY + (CALIBRATION.focalLengthY * row) / 4
          ];
        })
      )
    );
    return {
      frameCount,
      trackCount,
      poses,
      mask,
      positions,
      trackDots: Float32Array.from(trackDots),
      frameDots: Float32Array.from(visibleTracks.flatMap((_, frame) => [frameX(frame), 0.39])),
      frameRows: Uint32Array.from(visibleTracks, (_, frame) => frame),
      frameSpacing
    };
  },
  build(builder, inputs) {
    const {frameCount, trackCount} = inputs;
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const thresholds = builder.allocate('thresholds', 'float32', KEYFRAME_PARAMETER_COUNT);
    const certificate = builder.upload('input-complete', 'uint32', Uint32Array.of(1));
    const retained = builder.allocate('frame-validity', 'uint32', frameCount);
    builder.graph.add(
      new GPUKeyframeSelection({
        frameCount,
        trackCount,
        poses: builder.upload('poses', 'float32', inputs.poses).view,
        positions: builder.upload('observations', 'float32', inputs.positions).view,
        mask: builder.upload('observation-mask', 'uint32', inputs.mask).view,
        parameters: thresholds.view,
        observationStatus: {complete: certificate.view},
        // One synthetic match slot per frame lets the scene draw the source-aligned flags.
        matches: {
          frameRows: builder.upload('match-frame-rows', 'uint32', inputs.frameRows).view,
          status: {complete: certificate.view}
        },
        output: {
          ids: builder.allocate('keyframe-ids', 'uint32', frameCount).view,
          poses: builder.allocate(
            'keyframe-poses',
            'float32',
            frameCount * KEYFRAME_POSE_WORD_COUNT
          ).view,
          matches: {validity: retained.view},
          status: {
            count: scalar('count'),
            requiredCount: scalar('required-count'),
            overflow: scalar('overflow'),
            invalidCount: scalar('invalid-count'),
            iterationCount: scalar('iteration-count'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            complete: scalar('complete'),
            approximation: scalar('approximation')
          }
        }
      })
    );
    return {
      outputs: {
        frames: builder.upload('frame-timeline', 'float32x2', inputs.frameDots),
        tracks: builder.upload('track-timeline', 'float32x2', inputs.trackDots),
        retained
      },
      update: values =>
        thresholds.write(
          getGPUKeyframeSelectionParameterValues({
            ...CALIBRATION,
            minimumOverlap: values.minimumOverlap,
            minimumParallax: values.minimumParallax,
            minimumTrackSurvival: values.minimumTrackSurvival
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust selection thresholds',
    x: 'minimumParallax',
    y: 'minimumTrackSurvival',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({inputs, outputs, theme}) => [
    {layer: 'dots', context: true, positions: outputs.tracks, radius: 3.4},
    {layer: 'dots', context: true, positions: outputs.frames, radius: 4.5},
    {
      layer: 'chart',
      kind: 'bars',
      values: outputs.retained,
      range: [0, 1],
      rectangle: [
        TIMELINE_LEFT - inputs.frameSpacing / 2,
        0.16,
        TIMELINE_LEFT + TIMELINE_WIDTH + inputs.frameSpacing / 2,
        0.34
      ],
      color: [...theme.categories[0], 1]
    }
  ],
  caption: 'Each column is a frame. Dots show visible tracks and bars mark retained keyframes.'
});
