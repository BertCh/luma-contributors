// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUDepthOdometry,
  getGPUDepthOdometryParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {
  GPU_POSE_RECORD_LAYOUT,
  type GPUPinholeIntrinsics
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {addWalkaroundKernel, getBindings, IMAGE_WGSL} from './kernels';
import {MATCH_COLUMNS, MATCH_COUNT, MATCH_ROWS} from './resources';
import type {Column, WalkaroundBuffers, WalkaroundColumns, WalkaroundGraph} from './resources';
import {IMAGE, PIXELS} from './scene';

/** Bootstrap by fitting a frame to itself on the same support grid used for tracking. */
export function addWalkaroundOdometryFit(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns,
  intrinsics: GPUPinholeIntrinsics,
  live: boolean
): void {
  const bind = getBindings.bind(null, columns);
  const complete = buffers.column('keyframe-match-input-complete', 'uint32', 1);
  const evidence = live ? (['depthComplete', 'anchorFlowConverged'] as const) : [];
  addWalkaroundKernel(
    graph,
    'certify-keyframe-inputs',
    1,
    [...bind(['anchorReady', ...evidence], []), ['matchesComplete', complete, 'write']],
    /* wgsl */ `
  matchesComplete[0] = ${
    live
      ? 'u32(depthComplete[0] == 1u && (anchorReady[0] == 0u || anchorFlowConverged[0] == 1u))'
      : '1u'
  };
`
  );
  addWalkaroundKernel(
    graph,
    'stage-uncommitted-bootstrap-depth',
    PIXELS,
    bind(['anchorReady', 'depth', 'validity'], ['anchorDepth', 'anchorValidity']),
    /* wgsl */ `
  if (anchorReady[0] == 0u) {
    anchorDepth[index] = depth[index];
    anchorValidity[index] = validity[index];
  }
`
  );
  addWalkaroundKernel(
    graph,
    'sample-flow-matches',
    MATCH_COUNT,
    bind(
      ['anchorReady', 'matchFlow', 'matchFlowValidity'],
      ['currentCoordinates', 'previousCoordinates']
    ),
    /* wgsl */ `
  let pixel = vec2f(
    f32((index % MATCH_COLUMNS + 1u) * IMAGE_WIDTH / (MATCH_COLUMNS + 1u)),
    f32((index / MATCH_COLUMNS + 1u) * IMAGE_HEIGHT / (MATCH_ROWS + 1u))
  );
  let address = nearestPixelIndex(pixel);
  let bootstrap = anchorReady[0] == 0u;
  let delta = select(vec2f(matchFlow[address], matchFlow[PIXELS + address]), vec2f(0.0), bootstrap);
  let previous = select(vec2f(-1.0), ${live ? 'liveDisplacedPosition(pixel, delta)' : 'pixel + delta'},
    bootstrap || matchFlowValidity[address] != 0u);
  let offset = 2u * index;
  previousCoordinates[offset] = previous.x;
  previousCoordinates[offset + 1u] = previous.y;
  currentCoordinates[offset] = pixel.x;
  currentCoordinates[offset + 1u] = pixel.y;
`,
    IMAGE_WGSL + `const MATCH_COLUMNS = ${MATCH_COLUMNS}u; const MATCH_ROWS = ${MATCH_ROWS}u;`
  );

  const depthBand = (values: Column<'float32'>, validity: Column<'uint32'>) => ({
    id: values.buffer.id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: graph.view(values)},
    validity: graph.view(validity)
  });
  const {fx, fy, cx, cy} = intrinsics;
  const camera = {focalLengthX: fx, focalLengthY: fy, principalPointX: cx, principalPointY: cy};
  const parameters = getGPUDepthOdometryParameterValues({
    first: camera,
    second: camera,
    inlierRadius: live ? 0.18 : 0.1
  });
  graph.add(
    new GPUDepthOdometry({
      first: {
        grid: IMAGE,
        coordinates: graph.view(columns.previousCoordinates),
        depth: depthBand(columns.anchorDepth, columns.anchorValidity)
      },
      second: {
        grid: IMAGE,
        coordinates: graph.view(columns.currentCoordinates),
        depth: depthBand(columns.depth, columns.validity)
      },
      matches: {
        leftRows: graph.view(columns.matchRows),
        rightRows: graph.view(columns.matchRows),
        status: {count: graph.view(columns.matchCount), complete: graph.view(complete)}
      },
      // priorPose is initialized to identity and replaced only by a certified fit.
      previousPose: {transform: graph.view(columns.priorPose), validity: graph.view(complete)},
      parameters: graph.view(
        buffers.column('odometry-parameters', 'float32', parameters.length, parameters)
      ),
      output: {
        relativeTransform: graph.view(
          buffers.column('keyframe-relative-pose', 'float32', GPU_POSE_RECORD_LAYOUT.wordCount)
        ),
        validity: graph.view(buffers.column('keyframe-relative-validity', 'uint32', 1)),
        inlierCount: graph.view(buffers.column('odometry-inliers', 'uint32', 1)),
        path: {transform: graph.view(columns.pose), validity: graph.view(columns.poseValidity)},
        status: graph.status(
          buffers,
          'complete',
          'invalidCount',
          'inputIncomplete',
          'approximation'
        )
      }
    })
  );
  addWalkaroundKernel(
    graph,
    'retain-successful-keyframe-images',
    PIXELS,
    bind(
      ['gray', 'depth', 'validity', 'poseValidity'],
      ['anchorGray', 'anchorDepth', 'anchorValidity']
    ),
    /* wgsl */ `
  if (poseValidity[0] == 1u) {
    anchorGray[index] = gray[index];
    anchorDepth[index] = depth[index];
    anchorValidity[index] = validity[index];
  }
`
  );
  addWalkaroundKernel(
    graph,
    'retain-successful-keyframe-pose',
    1,
    bind(['frame', 'poseValidity'], ['pose', 'priorPose', 'anchorCamera', 'anchorReady']),
    /* wgsl */ `
  if (poseValidity[0] != 1u) { return; }
  for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
    if (anchorReady[0] == 0u) { pose[word] = priorPose[word]; }
    priorPose[word] = pose[word];
  }
  for (var word = 0u; word < 4u; word++) { anchorCamera[word] = frame[word]; }
  anchorReady[0] = 1u;
`
  );
}
