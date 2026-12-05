// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUFrameStamp,
  packGPUPinholeRecord,
  packGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';

type Position = readonly [number, number, number];
const STAMP = GPU_FRAME_STAMP_LAYOUT;

export function packTrackFixtureStamps(
  timestamps: readonly (number | bigint)[],
  firstFrameIndex: number | bigint = 0
): Uint32Array {
  return Uint32Array.from(
    timestamps.flatMap((timestampMicroseconds, index) => [
      ...packGPUFrameStamp({
        frameIndex: BigInt(firstFrameIndex) + BigInt(index),
        timestampMicroseconds
      })
    ])
  );
}

export type ObjectTracks3DReferenceInput = {
  width: number;
  height: number;
  frameStamps: Uint32Array;
  objectIds: Uint32Array;
  labels?: Uint32Array;
  labelEncoding?: 'slot' | 'object-id';
  labelSlotObjectIds?: Uint32Array;
  geometry: {
    validity?: Uint32Array;
  } & (
    | {kind: 'depth'; depth: Float32Array; intrinsics: Float32Array}
    | {kind: 'point-map'; pointMap: Float32Array}
  );
  pointTracks?: {
    objectIds: Uint32Array;
    positions: Float32Array;
    occlusion: Float32Array;
    validity: Uint32Array;
  };
  cameraToWorld?: {
    transform: Float32Array;
    validity?: Uint32Array;
  };
  inputComplete?: number;
};

const MISSING = [NaN, NaN, NaN] as const;

/** Independent clip oracle. Groups via ID equality and sorts small ordinary arrays in float64. */
export function computeObjectTracks3DReference(input: ObjectTracks3DReferenceInput) {
  const {
    width,
    height,
    frameStamps,
    objectIds,
    labels,
    labelEncoding,
    labelSlotObjectIds,
    geometry,
    pointTracks,
    cameraToWorld
  } = input;
  const frameCount = frameStamps.length / STAMP.wordCount;
  const frames = Array.from({length: frameCount}, (_, frame) => {
    const start = frame * STAMP.wordCount;
    const words = Array.from(frameStamps.subarray(start, start + STAMP.wordCount));
    const frameIndex =
      (BigInt(words[STAMP.frameIndexHigh]) << 32n) + BigInt(words[STAMP.frameIndexLow]);
    const timestamp = BigInt.asIntN(
      64,
      (BigInt(words[STAMP.timestampMicrosecondsHigh]) << 32n) +
        BigInt(words[STAMP.timestampMicrosecondsLow])
    );
    return {words, frameIndex, timestamp};
  });
  const pixelCount = width * height;
  const labelSlotCount = labelSlotObjectIds ? labelSlotObjectIds.length / frameCount : 0;
  const idsValid = objectIds.every(
    (id, slot) => id !== GPU_BACKGROUND_LABEL && (slot === 0 || objectIds[slot - 1] < id)
  );
  const timeValid = frames.every(
    ({frameIndex, timestamp}, frame) =>
      frame === 0 ||
      (frames[frame - 1].frameIndex < frameIndex && frames[frame - 1].timestamp < timestamp)
  );
  const rows = [];
  for (const objectId of objectIds) {
    let previous: {position: Position; timestamp: bigint} | undefined;
    for (const [frame, {words, timestamp}] of frames.entries()) {
      const observations: Position[] = [];
      let hidden = false;
      let visible = false;
      const collect = (column: number, row: number, x: number, y: number) => {
        const pixel = frame * pixelCount + row * width + column;
        if (geometry.validity?.[pixel] === 0 || cameraToWorld?.validity?.[frame] === 0) return;
        let camera: Position;
        if (geometry.kind === 'point-map') {
          const start = pixel * 3;
          camera = [
            geometry.pointMap[start],
            geometry.pointMap[start + 1],
            geometry.pointMap[start + 2]
          ];
        } else {
          const start = frame * GPU_PINHOLE_RECORD_LAYOUT.wordCount;
          const [focalX, focalY, centreX, centreY] = geometry.intrinsics.subarray(
            start,
            start + GPU_PINHOLE_RECORD_LAYOUT.wordCount
          );
          if (
            ![focalX, focalY, centreX, centreY].every(Number.isFinite) ||
            Math.min(focalX, focalY) < 2 ** -32 ||
            Math.max(Math.abs(centreX), Math.abs(centreY)) > 2 ** 24
          ) {
            return;
          }
          const depth = geometry.depth[pixel];
          camera = [(depth * (x - centreX)) / focalX, (depth * (y - centreY)) / focalY, depth];
        }
        if (!camera.every(Number.isFinite) || camera[2] <= 0) return;
        if (!cameraToWorld) {
          observations.push(camera);
          return;
        }
        const start = frame * GPU_POSE_RECORD_LAYOUT.wordCount;
        const matrix = cameraToWorld.transform.subarray(
          start,
          start + GPU_POSE_RECORD_LAYOUT.wordCount
        );
        const transformAxis = (axis: number) =>
          matrix[axis * 4 + 3] +
          camera.reduce((sum, value, component) => sum + matrix[axis * 4 + component] * value, 0);
        const world = [transformAxis(0), transformAxis(1), transformAxis(2)] as const;
        if (world.every(Number.isFinite)) observations.push(world);
      };

      if (idsValid && labels) {
        const frameSlotIds = labelSlotObjectIds?.subarray(
          frame * labelSlotCount,
          (frame + 1) * labelSlotCount
        );
        for (let row = 0; row < height; row++) {
          for (let column = 0; column < width; column++) {
            const label = labels[frame * pixelCount + row * width + column];
            const labeledObjectId =
              labelEncoding === 'object-id' ? label : (frameSlotIds ?? objectIds)[label];
            if (labeledObjectId === objectId) {
              collect(column, row, column, row);
            }
          }
        }
      }
      if (idsValid && pointTracks) {
        for (const [query, queryId] of pointTracks.objectIds.entries()) {
          if (queryId !== objectId) continue;
          const prediction = query * frameCount + frame;
          const logit = pointTracks.occlusion[prediction];
          if (!pointTracks.validity[prediction] || !Number.isFinite(logit)) continue;
          if (logit > 0) {
            hidden = true;
          } else {
            const x = pointTracks.positions[2 * prediction];
            const y = pointTracks.positions[2 * prediction + 1];
            if (x >= -0.5 && x < width - 0.5 && y >= -0.5 && y < height - 0.5) {
              visible = true;
              collect(Math.floor(x + 0.5), Math.floor(y + 0.5), x, y);
            }
          }
        }
      }
      const valid = observations.length > 0;
      const position = valid
        ? ([
            median(observations.map(point => point[0])),
            median(observations.map(point => point[1])),
            median(observations.map(point => point[2]))
          ] as const)
        : MISSING;
      let velocity: readonly number[] = MISSING;
      if (valid && timeValid) {
        if (previous) {
          const preceding = previous;
          const elapsed = Number(timestamp - preceding.timestamp) / 1_000_000;
          const rate = position.map(
            (coordinate, axis) => (coordinate - preceding.position[axis]) / elapsed
          );
          if (rate.every(value => Number.isFinite(Math.fround(value)))) velocity = rate;
        }
        previous = {position, timestamp};
      }
      rows.push({
        frameStamps: words,
        objectId: idsValid ? objectId : GPU_BACKGROUND_LABEL,
        xyz: position,
        velocity,
        velocityValidity: Number(Number.isFinite(velocity[0])),
        validity: Number(valid),
        gap: Number(!valid),
        occlusion: Number(!valid && hidden && !visible),
        pointCount: observations.length
      });
    }
  }
  return {
    rows,
    complete: Number(idsValid && timeValid && (input.inputComplete ?? 1) === 1)
  };
}

function median(values: number[]): number {
  values.sort((first, second) => first - second);
  const half = Math.floor(values.length / 2);
  return values.length % 2 ? values[half] : (values[half - 1] + values[half]) / 2;
}

/** Casts pinhole rays onto two finite front-facing planes at Z = 2 and a background at Z = 8. */
export function renderObjectTracks3DFixture() {
  const width = 13;
  const height = 4;
  const times = Float32Array.of(0, 0.5, 1.5, 3.5, 5);
  const objectIds = Uint32Array.of(7, 42, 99);
  const cameraOffsets = [0, -1, 1, 2, 3];
  const pixelCount = width * height;
  const depth = new Float32Array(pixelCount * times.length).fill(8);
  const labels = new Uint32Array(depth.length).fill(GPU_BACKGROUND_LABEL);
  const validity = new Uint32Array(depth.length).fill(1);
  const intrinsics = new Float32Array(GPU_PINHOLE_RECORD_LAYOUT.wordCount * times.length);
  const transform = new Float32Array(GPU_POSE_RECORD_LAYOUT.wordCount * times.length);
  const queryIds = Uint32Array.of(7, 7, 7, 42, 777);
  const predictions = queryIds.length * times.length;
  const queryPositions = new Float32Array(2 * predictions);
  const occlusion = new Float32Array(predictions).fill(-1);
  const stationaryLogits = [-1, -1, 0, 1, -1];
  const trackingValidity = new Uint32Array(predictions);
  const movingCentre = (time: number) => 2 * time - 2;

  const queryAt = (query: number, frame: number, x: number, y: number, logit = -1) => {
    const prediction = query * times.length + frame;
    queryPositions.set([x, y], prediction * 2);
    occlusion[prediction] = logit;
    trackingValidity[prediction] = 1;
  };

  for (const [frame, time] of times.entries()) {
    const cameraX = cameraOffsets[frame];
    const principalColumn = frame === 2 ? 6 : 4;
    intrinsics.set(
      packGPUPinholeRecord({fx: 2, fy: 2, cx: principalColumn, cy: 1}),
      frame * GPU_PINHOLE_RECORD_LAYOUT.wordCount
    );
    transform.set(
      packGPUPoseRecord([1, 0, 0, cameraX, 0, 1, 0, 0, 0, 0, 1, 0]),
      frame * GPU_POSE_RECORD_LAYOUT.wordCount
    );
    const centreX = movingCentre(time);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const worldX = column - principalColumn + cameraX;
        const worldY = row - 1;
        const pixel = frame * pixelCount + row * width + column;
        if (frame !== 1 && frame !== 4 && worldY === 0 && Math.abs(worldX - centreX) <= 1) {
          labels[pixel] = 7;
          depth[pixel] = 2;
        }
        if (worldY === 1 && Math.abs(worldX - 2) <= 1) {
          labels[pixel] = 42;
          depth[pixel] = 2;
        }
      }
    }
    const movingPixelX = centreX - cameraX + principalColumn;
    if (frame !== 4) {
      queryAt(0, frame, movingPixelX + (frame === 0 ? -0.25 : 0.25), 1, frame === 1 ? 1 : -1);
    }
    queryAt(3, frame, 2 - cameraX + principalColumn + 0.25, 2, stationaryLogits[frame]);
    queryAt(4, frame, 1, 0);
  }

  queryAt(1, 0, -0.75, 1);
  queryAt(1, 2, 4, 1, NaN);
  queryAt(1, 3, width - 0.5, 1);
  queryAt(1, 4, 9, 1);
  queryAt(2, 4, 9, 1, 1);
  occlusion[times.length + 1] = 1; // Invalid prediction cannot contribute hidden evidence.
  validity[4 * pixelCount + width + 9] = 0;

  labels[width + 4] = 7;
  depth[width + 4] = 40; // Deliberate bad depth inside the moving mask.
  labels[2 * pixelCount + 1] = 7;
  depth[2 * pixelCount + 1] = NaN;
  labels[2 * pixelCount + 2] = 7;
  depth[2 * pixelCount + 2] = 0;
  labels[2 * pixelCount + 3] = 7;
  validity[2 * pixelCount + 3] = 0;
  labels[2 * pixelCount + 4] = 777;
  labels[2 * pixelCount + 5] = 0xffffffff;

  return {
    width,
    height,
    frameStamps: packTrackFixtureStamps(Array.from(times, time => time * 1_000_000)),
    objectIds,
    labels,
    labelEncoding: 'object-id',
    geometry: {kind: 'depth', depth, intrinsics, validity},
    pointTracks: {
      positions: queryPositions,
      occlusion,
      validity: trackingValidity,
      objectIds: queryIds
    },
    cameraToWorld: {transform, validity: new Uint32Array(times.length).fill(1)},
    inputComplete: 1
  } satisfies ObjectTracks3DReferenceInput;
}

export function makeRotatedPointMapFixture(): ObjectTracks3DReferenceInput {
  const diagonal = Math.SQRT1_2;
  return {
    width: 4,
    height: 1,
    frameStamps: packTrackFixtureStamps([0]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(0, 0, 0, 0),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(-2, 0, 2, 0, 4, 2, 2, -2, 2, 999, 999, -1)
    },
    cameraToWorld: {
      transform: Float32Array.of(diagonal, -diagonal, 0, 10, diagonal, diagonal, 0, 20, 0, 0, 1, -5)
    }
  };
}

/** A mask-only gap with motion in all axes and uneven spacing on either side. */
export function makeGapPointMapFixture() {
  return {
    width: 1,
    height: 1,
    frameStamps: packTrackFixtureStamps([0, 250_000, 1_000_000]),
    objectIds: Uint32Array.of(7),
    labels: Uint32Array.of(7, GPU_BACKGROUND_LABEL, 7),
    labelEncoding: 'object-id',
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(1, 2, 4, 999, 999, 999, 3, -1, 5)
    },
    inputComplete: 1
  } satisfies ObjectTracks3DReferenceInput;
}

/** Both frames use fitter slots zero and one. The objects exchange slots in the second frame. */
export function makeSlottedLabelFixture() {
  return {
    width: 3,
    height: 1,
    frameStamps: packTrackFixtureStamps([0, 2_000_000]),
    objectIds: Uint32Array.of(7, 42),
    labels: Uint32Array.of(0, 1, 0xffffffff, 0, 1, 0xffffffff),
    labelSlotObjectIds: Uint32Array.of(42, 7, 7, 42),
    geometry: {
      kind: 'point-map',
      pointMap: Float32Array.of(10, 2, 4, 1, 3, 5, 990, 990, 990, 3, 4, 6, 13, 1, 8, 980, 980, 980)
    }
  } satisfies ObjectTracks3DReferenceInput;
}
