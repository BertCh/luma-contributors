// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS} from '../../raster-analysis/cross-view-point-query/index';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CAMERA_POINT_DISTANCE_WGSL} from '../../raster-analysis/point-attribute-sample/point-attribute-sample-kernels';
import type {
  GPUQueryCrossViewOutput,
  GPUQueryPointSamples,
  GPUQueryTrackOutput,
  GPUQueryUintView,
  GPUQueryView
} from './gpu-query-scene-ports';
import {
  combineQueryStatus,
  hasQueryCoverageLoss,
  QUERY_OBJECT_CENTER_COMPLETE_WORD,
  queryPixel,
  queryStatusWithoutRequiredCount
} from './gpu-query-objects';
import {asFloatWords, GPUQueryScope, readWords, writeWords} from './gpu-query-scope';
import type {
  SpatialQueryLocation,
  SpatialQueryMedia,
  SpatialQueryPoint,
  SpatialQueryPointDistance,
  SpatialQueryPublication,
  SpatialQueryStatus,
  SpatialQueryTrack
} from './spatial-query-stages';
import type {SpatialQueryPixel} from './spatial-perception-tools';

export type GPUQueryEndpoint = {
  readonly words: GPUQueryUintView;
  readonly frame: string;
  readonly point?: SpatialQueryPoint;
  readonly readStatus: () => Promise<SpatialQueryStatus>;
};

function checkSamples(scope: GPUQueryScope, samples: GPUQueryPointSamples, length: number): void {
  scope.check('pointSamples.positions', samples.positions, 'float32x3', length);
  scope.check('pointSamples.depth', samples.depth, 'float32', length);
  scope.check('pointSamples.normals', samples.normals, 'float32x3', length);
  scope.check('pointSamples.validity', samples.validity, 'uint32', length);
}

export function sampleQueryPoint(
  scope: GPUQueryScope,
  view: GPUQueryView,
  point: SpatialQueryPixel
): GPUQueryEndpoint {
  const {media, metricFrame, pointGrid, samplePoints} = view;
  const pixels = scope.pixels(point.x, point.y);
  const samples = samplePoints ? samplePoints(pixels) : pointGrid;
  validateRequirement(
    scope.id,
    samples !== undefined,
    'view must supply pointGrid or samplePoints'
  );
  checkSamples(scope, samples, samplePoints ? 1 : media.width * media.height);
  const words = createTransientView(scope.graph, scope.name('sampled-endpoint'), 'uint32', 8);
  scope.kernel('gather-point-sample', {
    invocationCount: 1,
    constants: {WIDTH: media.width, HEIGHT: media.height, USE_GRID: Number(!samplePoints)},
    declarations: 'override WIDTH: u32; override HEIGHT: u32; override USE_GRID: u32;',
    bindings: [
      readWords('queryWords', pixels),
      readWords('positionWords', samples.positions),
      readWords('depthWords', samples.depth),
      readWords('normalWords', samples.normals),
      readWords('validityWords', samples.validity),
      writeWords('answerWords', words)
    ],
    body: `
for (var word = 0u; word < 8u; word++) { answerWords[answerWordsOffset + word] = 0u; }
var row = 0u;
if (USE_GRID != 0u) {
  let x = bitcast<f32>(queryWords[queryWordsOffset]);
  let y = bitcast<f32>(queryWords[queryWordsOffset + 1u]);
  if (!(x >= -0.5 && y >= -0.5 && x < f32(WIDTH) - 0.5 && y < f32(HEIGHT) - 0.5)) { return; }
  let lower = floor(vec2f(x, y));
  let nearest = lower + select(vec2f(0.0), vec2f(1.0), vec2f(x, y) - lower >= vec2f(0.5));
  row = u32(nearest.y) * WIDTH + u32(nearest.x);
}
if (validityWords[validityWordsOffset + row] == 0u) { return; }
for (var axis = 0u; axis < 3u; axis++) {
  answerWords[answerWordsOffset + axis] = positionWords[positionWordsOffset + 3u * row + axis];
  answerWords[answerWordsOffset + 5u + axis] = normalWords[normalWordsOffset + 3u * row + axis];
}
answerWords[answerWordsOffset + 3u] = 1u;
answerWords[answerWordsOffset + 4u] = depthWords[depthWordsOffset + row];
`
  });
  const readStatus = scope.status(queryStatusWithoutRequiredCount(samples.status));
  const approximate = !samplePoints && (!Number.isInteger(point.x) || !Number.isInteger(point.y));
  return {
    words,
    frame: metricFrame,
    point: queryPixel(media, point.x, point.y),
    readStatus: approximate ? async () => ({...(await readStatus()), approximation: 1}) : readStatus
  };
}

function vector(values: Float32Array, offset: number) {
  return [values[offset], values[offset + 1], values[offset + 2]] as const;
}

function readFrameStamp(words: Uint32Array, frame: number) {
  const offset = frame * GPU_FRAME_STAMP_LAYOUT.wordCount;
  const read = (low: number, high: number) =>
    BigInt(words[offset + low]) | (BigInt(words[offset + high]) << 32n);
  const frameIndex = read(
    GPU_FRAME_STAMP_LAYOUT.frameIndexLow,
    GPU_FRAME_STAMP_LAYOUT.frameIndexHigh
  );
  const timestamp = BigInt.asIntN(
    64,
    read(
      GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsLow,
      GPU_FRAME_STAMP_LAYOUT.timestampMicrosecondsHigh
    )
  );
  const asNumberWhenSafe = (value: bigint) =>
    Number.isSafeInteger(Number(value)) ? Number(value) : value;
  return {
    frameIndex: asNumberWhenSafe(frameIndex),
    timestampMicroseconds: asNumberWhenSafe(timestamp)
  };
}

export function queryPointDistance(
  scope: GPUQueryScope,
  first: GPUQueryEndpoint,
  second: GPUQueryEndpoint
): SpatialQueryPublication<SpatialQueryPointDistance> {
  validateRequirement(
    scope.id,
    first.frame === second.frame,
    'measure endpoints must use the same metric frame'
  );
  const output = scope.output('metric-distance', 12);
  // Pixel endpoints carry sampling evidence separately and have no box completeness word.
  const firstFitComplete = first.point
    ? 'true'
    : `firstWords[firstWordsOffset + ${QUERY_OBJECT_CENTER_COMPLETE_WORD}u] == 1u`;
  const secondFitComplete = second.point
    ? 'true'
    : `secondWords[secondWordsOffset + ${QUERY_OBJECT_CENTER_COMPLETE_WORD}u] == 1u`;
  scope.kernel('measure-sampled-point-distance', {
    invocationCount: 1,
    bindings: [
      readWords('firstWords', first.words),
      readWords('secondWords', second.words),
      writeWords('answerWords', output.view)
    ],
    declarations: `
${IS_FINITE_VALUE_WGSL}
${CAMERA_POINT_DISTANCE_WGSL}
fn readFirstPosition() -> vec3f {
  return bitcast<vec3f>(vec3u(firstWords[firstWordsOffset], firstWords[firstWordsOffset + 1u],
    firstWords[firstWordsOffset + 2u]));
}
fn readSecondPosition() -> vec3f {
  return bitcast<vec3f>(vec3u(secondWords[secondWordsOffset], secondWords[secondWordsOffset + 1u],
    secondWords[secondWordsOffset + 2u]));
}
`,
    body: `
let firstValidity = firstWords[firstWordsOffset + 3u];
let secondValidity = secondWords[secondWordsOffset + 3u];
var distanceValue = 0x7fc00000u;
if (firstValidity != 0u && secondValidity != 0u) {
  let firstPosition = readFirstPosition();
  let secondPosition = readSecondPosition();
  if (isFiniteValue(firstPosition.x) && isFiniteValue(firstPosition.y) && isFiniteValue(firstPosition.z) &&
      isFiniteValue(secondPosition.x) && isFiniteValue(secondPosition.y) && isFiniteValue(secondPosition.z)) {
    let measured = getCameraPointDistance(firstPosition, secondPosition);
    if (isFiniteValue(measured)) { distanceValue = bitcast<u32>(measured); }
  }
}
answerWords[answerWordsOffset] = distanceValue;
for (var word = 0u; word < 5u; word++) {
  answerWords[answerWordsOffset + 1u + word] = firstWords[firstWordsOffset + 3u + word];
  answerWords[answerWordsOffset + 6u + word] = secondWords[secondWordsOffset + 3u + word];
}
answerWords[answerWordsOffset + 11u] = u32((${firstFitComplete}) && (${secondFitComplete}));
`
  });
  return {
    read: async () => {
      const words = await output.read();
      const floats = asFloatWords(words);
      const samples = [
        {point: first.point, offset: 1},
        {point: second.point, offset: 6}
      ];
      const depthPoints = samples.flatMap(({point, offset}) =>
        point
          ? [
              {
                ...point,
                depth:
                  words[offset] !== 0 && Number.isFinite(floats[offset + 1])
                    ? floats[offset + 1]
                    : -1
              }
            ]
          : []
      );
      const normalPoints = samples.flatMap<
        NonNullable<SpatialQueryPointDistance['normalPoints']>[number]
      >(({point, offset}) => {
        if (!point) return [];
        const [nx, ny, nz] = vector(floats, offset + 2);
        return words[offset] !== 0 && [nx, ny, nz].every(Number.isFinite)
          ? [{...point, nx, ny, nz}]
          : [{...point, nx: null, ny: null, nz: null}];
      });
      const status = combineQueryStatus(await first.readStatus(), await second.readStatus());
      return {
        value: {
          distanceMeters: Number.isFinite(floats[0]) ? floats[0] : null,
          depthPoints,
          normalPoints
        },
        status: words[11] === 0 || hasQueryCoverageLoss(status) ? {...status, complete: 0} : status
      };
    }
  };
}

const CROSS_VIEW_STATUS: Readonly<Partial<Record<number, SpatialQueryLocation['visibility']>>> = {
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.unavailable]: 'no-depth',
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.visible]: 'visible',
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.hidden]: 'hidden',
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.outsideImage]: 'outside',
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.predicted]: 'projected',
  [GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS.invalidInput]: 'invalid'
} satisfies Record<
  (typeof GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS)[keyof typeof GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS],
  SpatialQueryLocation['visibility']
>;
// Match the producer's caps for one bounded lookup and a compact track publication.
const MAXIMUM_TRACK_FRAMES = 256;
const MAXIMUM_TRACK_OBJECTS = 1024;

export function publishCrossView(
  scope: Pick<GPUQueryScope, 'check' | 'copyWords' | 'status'>,
  result: GPUQueryCrossViewOutput,
  media: SpatialQueryMedia & {readonly mediaIndex: number}
): SpatialQueryPublication<SpatialQueryLocation> {
  scope.check('crossView.pixels', result.pixels, 'float32x2', 1);
  scope.check('crossView.rowStatus', result.rowStatus, 'uint32', 1);
  const readPixels = scope.copyWords(result.pixels, 2);
  const readCode = scope.copyWords(result.rowStatus, 1);
  const status = scope.status(result.status);
  if (result.epipolarLines)
    scope.check('crossView.epipolarLines', result.epipolarLines, 'float32x3', 1);
  const readLine = result.epipolarLines && scope.copyWords(result.epipolarLines, 3);
  return {
    read: async () => {
      const [code] = await readCode();
      const [x, y] = asFloatWords(await readPixels());
      const line = readLine && vector(asFloatWords(await readLine()), 0);
      const visibility = CROSS_VIEW_STATUS[code] ?? 'invalid';
      const epipolarLine =
        visibility !== 'invalid' && line?.every(Number.isFinite) ? line : undefined;
      return {
        value: {
          visibility,
          point:
            visibility !== 'invalid' && Number.isFinite(x) && Number.isFinite(y)
              ? queryPixel(media, x, y)
              : null,
          epipolarLine
        },
        status: await status()
      };
    }
  };
}

export function publishQueryTrack(
  scope: GPUQueryScope,
  track: GPUQueryTrackOutput,
  objectId: number
): SpatialQueryPublication<SpatialQueryTrack> {
  const {frameCount, frame, projection} = track;
  // Match the producer's bounded frame count. Only one object track is published.
  validateCapacity(scope.id, 'tracks.frameCount', frameCount, 1, MAXIMUM_TRACK_FRAMES);
  const rowCount = track.objectId.length;
  const objectCount = rowCount / frameCount;
  validateCapacity(scope.id, 'tracks.objectCount', objectCount, 0, MAXIMUM_TRACK_OBJECTS);
  scope.check('tracks.objectId', track.objectId, 'uint32', rowCount);
  scope.check('tracks.frameStamps', track.frameStamps, 'uint32x4', frameCount);
  scope.check('tracks.xyz', track.xyz, 'float32x3', rowCount);
  scope.check('tracks.velocity', track.velocity, 'float32x3', rowCount);
  scope.check('tracks.validity', track.validity, 'uint32', rowCount);
  scope.check('tracks.velocityValidity', track.velocityValidity, 'uint32', rowCount);
  scope.check('tracks.occlusion', track.occlusion, 'uint32', rowCount);
  if (projection) scope.check('tracks.projection.pixels', projection.pixels, 'float32x2', rowCount);
  const status = scope.status(track.status);
  if (objectCount === 0)
    return {read: async () => ({value: {objectId, frame, samples: []}, status: await status()})};
  const readStamps = scope.copyWords(
    track.frameStamps,
    frameCount * GPU_FRAME_STAMP_LAYOUT.wordCount
  );

  const selected = createTransientView(scope.graph, scope.name('track-row'), 'uint32', 1);
  scope.kernel('resolve-track-id', {
    invocationCount: 1,
    constants: {OBJECT_COUNT: objectCount, FRAME_COUNT: frameCount, OBJECT_ID: objectId},
    declarations: 'override OBJECT_COUNT: u32; override FRAME_COUNT: u32; override OBJECT_ID: u32;',
    bindings: [readWords('objectIds', track.objectId), writeWords('selected', selected)],
    body: `
var row = ${GPU_BACKGROUND_LABEL}u;
for (var slot = 0u; slot < ${MAXIMUM_TRACK_OBJECTS}u; slot++) {
  if (slot >= OBJECT_COUNT) { break; }
  if (objectIds[objectIdsOffset + slot * FRAME_COUNT] == OBJECT_ID) {
    row = slot * FRAME_COUNT;
    break;
  }
}
selected[selectedOffset] = row;
`
  });
  const output = scope.output('track-frames', frameCount * 10);
  scope.kernel('gather-track-frames', {
    invocationCount: frameCount,
    bindings: [
      readWords('selected', selected),
      readWords('positions', track.xyz),
      readWords('velocities', track.velocity),
      readWords('validityWords', track.validity),
      readWords('velocityValidity', track.velocityValidity),
      readWords('occlusionWords', track.occlusion),
      writeWords('answerWords', output.view)
    ],
    body: `
let outputWord = answerWordsOffset + index * 10u;
let selectedRow = selected[selectedOffset];
answerWords[outputWord] = u32(selectedRow != ${GPU_BACKGROUND_LABEL}u);
if (selectedRow != ${GPU_BACKGROUND_LABEL}u) {
  let row = selectedRow + index;
  answerWords[outputWord + 1u] = validityWords[validityWordsOffset + row];
  answerWords[outputWord + 2u] = velocityValidity[velocityValidityOffset + row];
  answerWords[outputWord + 3u] = occlusionWords[occlusionWordsOffset + row];
  for (var axis = 0u; axis < 3u; axis++) {
    answerWords[outputWord + 4u + axis] = positions[positionsOffset + row * 3u + axis];
    answerWords[outputWord + 7u + axis] = velocities[velocitiesOffset + row * 3u + axis];
  }
}
`
  });
  const projected = projection && scope.output('track-video-pixels', frameCount * 2);
  if (projection && projected) {
    scope.kernel('gather-track-pixels', {
      invocationCount: frameCount,
      bindings: [
        readWords('selected', selected),
        readWords('pixels', projection.pixels),
        writeWords('answerWords', projected.view)
      ],
      body: `
let selectedRow = selected[selectedOffset];
let outputWord = answerWordsOffset + 2u * index;
if (selectedRow != ${GPU_BACKGROUND_LABEL}u) {
  let sourceWord = pixelsOffset + 2u * (selectedRow + index);
  answerWords[outputWord] = pixels[sourceWord];
  answerWords[outputWord + 1u] = pixels[sourceWord + 1u];
}
`
    });
  }
  return {
    read: async () => {
      const words = await output.read();
      const floats = asFloatWords(words);
      const samples: SpatialQueryTrack['samples'][number][] = [];
      if (words[0] === 0) return {value: {objectId, frame, samples}, status: await status()};
      const stamps = await readStamps();
      const pixels = projected && asFloatWords(await projected.read());
      for (let index = 0; index < frameCount; index++) {
        const base = index * 10;
        const {frameIndex, timestampMicroseconds} = readFrameStamp(stamps, index);
        const position = words[base + 1] ? vector(floats, base + 4) : null;
        const velocity = words[base + 2] ? vector(floats, base + 7) : null;
        const visibility = position ? 'observed' : words[base + 3] ? 'occluded' : 'missing';
        const point =
          projection &&
          pixels &&
          Number.isFinite(pixels[index * 2]) &&
          Number.isFinite(pixels[index * 2 + 1])
            ? queryPixel(
                {...projection.media, frameIndex, timestampMicroseconds},
                pixels[index * 2],
                pixels[index * 2 + 1]
              )
            : undefined;
        samples.push({frameIndex, timestampMicroseconds, position, velocity, visibility, point});
      }
      return {value: {objectId, frame, samples}, status: await status()};
    }
  };
}
