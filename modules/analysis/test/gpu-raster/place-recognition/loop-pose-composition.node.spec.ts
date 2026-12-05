// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  composePoseRecords,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  invertPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPULoopPoseCorrespondences,
  type GPULoopPoseCorrespondencesProps
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-correspondences';
import {
  GPULoopPoseEdge,
  getGPULoopPoseEdgeParameterValues,
  type GPULoopPoseEdgeProps
} from '../../../src/raster-analysis/place-recognition/gpu-loop-pose-edge';
import {getGPUVideoFrameStampWords} from '../../../src/raster-analysis/video-frame-tensor/video-frame-replay-source';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {drawOraclePoseSample} from '../../gpu-spatial-analysis/absolute-pose-consensus/absolute-pose-oracle';
import {
  getLoopCandidateSubpixel,
  getLoopCurrentPixel,
  LOOP_CANDIDATE_PIXELS,
  LOOP_CANDIDATE_POINTS,
  LOOP_HYPOTHESIS_COUNT,
  LOOP_MATCH_CAPACITY,
  LOOP_MEASUREMENTS,
  LOOP_WORLD_TO_CANDIDATE,
  LOOP_WORLD_TO_CURRENT
} from './loop-pose-composition-fixture';

it('checks frame rollover, integer-centre pinholes, and both edge directions against closed-form values', () => {
  expect([
    ...getGPUVideoFrameStampWords({
      frameIndex: 0x100000003n,
      timestampMicroseconds: -7n
    })
  ]).toEqual([3, 1, 0xfffffff9, 0xffffffff]);

  // Bottom and right centres are addressed directly, with no extra half-pixel shift.
  expect(LOOP_CANDIDATE_POINTS.map(([x, y, z]) => [5 - (8 * y) / z, 5 + (8 * x) / z])).toEqual(
    LOOP_CANDIDATE_PIXELS
  );
  expect(getLoopCurrentPixel(LOOP_CANDIDATE_POINTS[0])).toEqual([5, 4]);

  const worldToCurrentWithFocalScale = Float32Array.of(...LOOP_WORLD_TO_CURRENT, 1.25);
  const worldToCurrent = worldToCurrentWithFocalScale.subarray(0, GPU_POSE_RECORD_LAYOUT.wordCount);
  expect([
    ...composePoseRecords(invertPoseRecord(worldToCurrent), LOOP_WORLD_TO_CANDIDATE)
  ]).toEqual(LOOP_MEASUREMENTS.destinationToSource);
  expect([
    ...composePoseRecords(invertPoseRecord(LOOP_WORLD_TO_CANDIDATE), worldToCurrent)
  ]).toEqual(LOOP_MEASUREMENTS.sourceToDestination);
});

it('traces the subpixel rays and the fixed consensus budget over the masked tail', () => {
  LOOP_CANDIDATE_POINTS.forEach(([, , axialDepth], feature) => {
    const [column, row] = getLoopCandidateSubpixel(feature);
    expect(Math.round(column)).toBe(LOOP_CANDIDATE_PIXELS[feature][0]);
    expect(Math.round(row)).toBe(LOOP_CANDIDATE_PIXELS[feature][1]);
    expect(((column - Math.round(column)) * axialDepth) / 8).toBeCloseTo(0.01, 12);
  });
  const fixture = {
    mode: 'dlt' as const,
    source: new Float32Array(3 * LOOP_MATCH_CAPACITY),
    target: new Float32Array(2 * LOOP_MATCH_CAPACITY),
    parameters: {inlierThreshold: 0.02}
  };
  const samples = Array.from({length: LOOP_HYPOTHESIS_COUNT}, (_, hypothesis) =>
    drawOraclePoseSample(fixture, hypothesis)
  );
  expect(samples.some(sample => sample.every(row => row < LOOP_CANDIDATE_POINTS.length))).toBe(
    true
  );
  expect(samples.some(sample => sample.includes(LOOP_MATCH_CAPACITY - 1))).toBe(true);
});

it('validates loop correspondence identity, packed widths and disjoint outputs during construction', () => {
  const {device, view, graph} = createKernelAuditContext('loop-correspondences');
  try {
    const scalar = () => view('uint32', 1);
    const stamp = () => view('uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
    const props: GPULoopPoseCorrespondencesProps = {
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
        frameStamp: stamp(),
        intrinsics: view('float32', GPU_PINHOLE_RECORD_LAYOUT.wordCount),
        cameraToWorld: view('float32', GPU_POSE_RECORD_LAYOUT.wordCount),
        validity: view('uint32', 4),
        status: {complete: scalar()}
      },
      output: {
        worldPoints: view('float32x3', 3),
        currentPixels: view('float32x2', 3),
        validity: view('uint32', 3),
        status: {complete: scalar()}
      }
    };
    const contributor = new GPULoopPoseCorrespondences(props);
    expect(contributor.getCommandNodes(graph)).toHaveLength(4);
    const invalid = [
      [{parameters: view('uint32', 2)}, /loop-pose-correspondences parameters must have 1 rows/],
      [
        {
          retrieval: {...props.retrieval, frameStamp: view('uint32', 2)}
        },
        /loop-pose-correspondences retrieval.frameStamp must have 4 rows/
      ],
      [
        {
          matches: {...props.matches, frameStamps: stamp()}
        },
        /loop-pose-correspondences matches.frameStamps must have 8 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, frameStamp: scalar()}
        },
        /loop-pose-correspondences candidateDepth.frameStamp must have 4 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, intrinsics: view('float32', 3)}
        },
        /loop-pose-correspondences candidateDepth.intrinsics must have 4 rows/
      ],
      [
        {
          candidateDepth: {...props.candidateDepth, cameraToWorld: view('float32', 11)}
        },
        /loop-pose-correspondences candidateDepth.cameraToWorld must have 12 rows/
      ],
      [
        {candidateKeypoints: view('float32', 5)},
        /loop-pose-correspondences candidateKeypoints.length \/ 2 must be an integer/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 0}},
        /loop-pose-correspondences candidateDepth.width must be an integer in \[1,/
      ],
      [
        {candidateDepth: {...props.candidateDepth, height: 0}},
        /loop-pose-correspondences candidateDepth.height must be an integer in \[1,/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 2 ** 23, height: 2}},
        /loop-pose-correspondences candidateDepth.width \* height must be an integer/
      ],
      [
        {candidateDepth: {...props.candidateDepth, width: 3}},
        /loop-pose-correspondences candidateDepth.depth must have 6 rows/
      ],
      [
        {matches: {...props.matches, rightRows: view('uint32', 2)}},
        /loop-pose-correspondences matches.rightRows must have 3 rows/
      ],
      [
        {
          matches: {...props.matches, status: {count: props.matches.status.count}}
        },
        /loop-pose-correspondences matches.status.complete must supply a uint32 scalar certificate/
      ],
      [
        {output: {...props.output, validity: props.matches.leftRows}},
        /loop-pose-correspondences outputs must not share buffers with inputs/
      ]
    ] as const;
    for (const [override, message] of invalid) {
      expect(() => new GPULoopPoseCorrespondences({...props, ...override})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('validates loop-edge thresholds, matrix prefix length and named measurement direction', () => {
  expect([
    ...getGPULoopPoseEdgeParameterValues({minimumInlierCount: 6, maximumTruncatedCost: 0.0625})
  ]).toEqual([6, 0.0625]);
  expect(() =>
    getGPULoopPoseEdgeParameterValues({minimumInlierCount: 2, maximumTruncatedCost: 1})
  ).toThrow(/loop-pose-edge minimumInlierCount must be an integer in \[3, 16777216\]/);
  expect(() =>
    getGPULoopPoseEdgeParameterValues({minimumInlierCount: 6, maximumTruncatedCost: Infinity})
  ).toThrow(/loop-pose-edge maximumTruncatedCost must be a finite number in \[0,/);

  const {device, view, graph} = createKernelAuditContext('loop-edge');
  try {
    const scalar = () => view('uint32', 1);
    const props: GPULoopPoseEdgeProps = {
      direction: 'destinationToSource',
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
    };
    expect(new GPULoopPoseEdge(props).getCommandNodes(graph)).toHaveLength(1);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow(/loop-pose-edge spatialContext does not support longitude-latitude coordinates/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          direction: 'worldToCamera' as GPULoopPoseEdgeProps['direction']
        })
    ).toThrow(/loop-pose-edge direction.*destinationToSource.*sourceToDestination/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          absolutePose: {...props.absolutePose, transform: props.worldToCandidate}
        })
    ).toThrow(/loop-pose-edge absolutePose.transform must have 13 rows/);
    expect(
      () =>
        new GPULoopPoseEdge({
          ...props,
          output: {...props.output, measurement: props.worldToCandidate}
        })
    ).toThrow(/loop-pose-edge outputs must not share buffers with inputs/);
  } finally {
    device.destroy();
  }
});
