// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUMultiCameraAssociationSettings} from '../../../src/pointcloud-analysis/multi-camera-association/index';

export type Point = readonly [number, number, number];
export type Pixel = readonly [number, number];
export type Camera = {
  axes: readonly [Point, Point, Point];
  origin: Point;
  available: boolean | 2;
  width?: number;
  height?: number;
  intrinsics?: {fx: number; fy: number; cx: number; cy: number};
  occluders?: Readonly<Record<number, number>>;
};
export type Detection = {
  classId: number;
  score?: number;
  pixel?: Pixel;
  interior?: boolean;
  /** Independent metric evidence in the common frame, encoded as camera-local in GPU fixtures. */
  point?: Point;
  embedding?: readonly number[];
  boxFailure?:
    | 'tooFewPoints'
    | 'degenerate'
    | 'upUnavailable'
    | 'candidateOverflow'
    | 'invalidParameters'
    | 'uncertifiedGeometry';
  boxSupport?: number;
};
export type Scene = {
  cameras: readonly Camera[];
  rows: readonly (Detection | null)[];
  complete?: boolean;
};

export const IMAGE_SIZE = 32;
export const SLOTS_PER_CAMERA = 2;
export const EMBEDDING_DIMENSION = 2;
export const MISSING = 0xffffffff;
export const CENTER_TOLERANCE = 0.001;

const FOCAL = 16;
const PRINCIPAL = 16;
const IDENTICAL_AXES = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
] as const;
const TURNED_AXES = [
  [0, 0, 1],
  [0, 1, 0],
  [-1, 0, 0]
] as const;
const FIRST_POINT = [1, 0, 4] as const;
const SECOND_POINT = [-0.5, 1, 5] as const;
const HANDOVER_POINT = [1.25, 0.25, 4] as const;

const dot = (left: readonly number[], right: readonly number[]) =>
  left.reduce((sum, value, axis) => sum + value * right[axis], 0);
const subtract = (left: Point, right: Point): Point => [
  left[0] - right[0],
  left[1] - right[1],
  left[2] - right[2]
];
const cross = (left: Point, right: Point): Point => [
  left[1] * right[2] - left[2] * right[1],
  left[2] * right[0] - left[0] * right[2],
  left[0] * right[1] - left[1] * right[0]
];
const mean = (points: readonly Point[]): Point => [
  points.reduce((sum, point) => sum + point[0], 0) / points.length,
  points.reduce((sum, point) => sum + point[1], 0) / points.length,
  points.reduce((sum, point) => sum + point[2], 0) / points.length
];

export function toCamera(camera: Camera, point: Point): Point {
  const offset = subtract(point, camera.origin);
  return [dot(camera.axes[0], offset), dot(camera.axes[1], offset), dot(camera.axes[2], offset)];
}

function project(camera: Camera, local: Point): Pixel {
  const {fx, fy, cx, cy} = camera.intrinsics ?? {
    fx: FOCAL,
    fy: FOCAL,
    cx: PRINCIPAL,
    cy: PRINCIPAL
  };
  return [(fx * local[0]) / local[2] + cx, (fy * local[1]) / local[2] + cy];
}

function rayDirection(camera: Camera, pixel: Pixel): Point {
  const {fx, fy, cx, cy} = camera.intrinsics ?? {
    fx: FOCAL,
    fy: FOCAL,
    cx: PRINCIPAL,
    cy: PRINCIPAL
  };
  const scaledX = (pixel[0] - cx) / fx;
  const scaledY = (pixel[1] - cy) / fy;
  const norm = Math.hypot(scaledX, scaledY, 1);
  const [right, down, forward] = camera.axes;
  return [
    (right[0] * scaledX + down[0] * scaledY + forward[0]) / norm,
    (right[1] * scaledX + down[1] * scaledY + forward[1]) / norm,
    (right[2] * scaledX + down[2] * scaledY + forward[2]) / norm
  ];
}

function cameraIndexOf(scene: Scene, row: number): number {
  return Math.floor(row / (scene.rows.length / scene.cameras.length));
}

function cameraOf(scene: Scene, row: number): Camera {
  return scene.cameras[cameraIndexOf(scene, row)];
}

/**
 * Independent float64 intersection minimizes the squared perpendicular distances to viewing rays.
 * This shares the noiseless solution with homogeneous DLT. The fixtures stay away from gates
 * where the two different objectives might accept different noisy intersections.
 */
function intersectRays(scene: Scene, rows: readonly number[]): Point | undefined {
  if (rows.length < 2) return undefined;
  const origins = rows.map(row => cameraOf(scene, row).origin);
  const baseline = Math.max(
    ...origins.flatMap(left => origins.map(right => Math.hypot(...subtract(left, right))))
  );
  if (baseline < 1e-5) {
    return undefined;
  }
  const equations: [number[], number[], number[]] = [[], [], []];
  const rightSide = [0, 0, 0];
  for (let axis = 0; axis < 3; axis++) {
    for (let otherAxis = 0; otherAxis < 3; otherAxis++) equations[axis].push(0);
  }
  for (const row of rows) {
    const camera = cameraOf(scene, row);
    const direction = rayDirection(camera, scene.rows[row]!.pixel!);
    for (let axis = 0; axis < 3; axis++) {
      for (let otherAxis = 0; otherAxis < 3; otherAxis++) {
        const coefficient = Number(axis === otherAxis) - direction[axis] * direction[otherAxis];
        equations[axis][otherAxis] += coefficient;
        rightSide[axis] += coefficient * camera.origin[otherAxis];
      }
    }
  }
  const [firstRow, secondRow, thirdRow] = equations.map((row): Point => [row[0], row[1], row[2]]);
  const firstCross = cross(secondRow, thirdRow);
  const secondCross = cross(thirdRow, firstRow);
  const thirdCross = cross(firstRow, secondRow);
  const determinant = dot(firstRow, firstCross);
  if (Math.abs(determinant) < 1e-10) return undefined;
  const coordinate = (axis: number) =>
    (rightSide[0] * firstCross[axis] +
      rightSide[1] * secondCross[axis] +
      rightSide[2] * thirdCross[axis]) /
    determinant;
  return [coordinate(0), coordinate(1), coordinate(2)];
}

type Track = {
  id: number;
  classId: number;
  point: Point;
  embedding?: readonly number[];
  missed: number;
};
type WorkingGroup = {
  rows: number[];
  point?: Point;
  classId: number;
  embedding?: readonly number[];
};
type Edge = {left: number; right: number; cost: number};

function compatible(leftClass: number, rightClass: number): boolean {
  return leftClass === rightClass || leftClass === MISSING || rightClass === MISSING;
}

function ordered(edges: Edge[]): Edge[] {
  return edges.sort(
    (left, right) => left.cost - right.cost || left.left - right.left || left.right - right.right
  );
}

export function createAssociationReference(
  trackCapacity: number,
  initialSettings: GPUMultiCameraAssociationSettings = {}
) {
  let lastId = -1;
  const tracks: (Track | undefined)[] = Array(trackCapacity).fill(undefined);
  return (frame: Scene, updateSettings: GPUMultiCameraAssociationSettings = {}) => {
    const {
      maximumDistance = 0.75,
      maximumReprojectionError = 3,
      minimumCosineSimilarity = 0.6,
      minimumScore = 0,
      appearanceWeight = 1,
      maximumMissedFrames = 2,
      occlusionTolerance = 0.1,
      reset = 0,
      frameGap = 1
    } = {...initialSettings, ...updateSettings};
    if (reset) {
      tracks.fill(undefined);
      lastId = -1;
    }
    const availableRows = frame.rows.filter(
      (row, index) => row && cameraOf(frame, index).available === true
    );
    const candidateOverflow = availableRows.some(row => row?.boxFailure === 'candidateOverflow');
    const incompleteBoxes = availableRows.some(
      row =>
        row?.boxFailure === 'invalidParameters' ||
        row?.boxFailure === 'uncertifiedGeometry' ||
        (row?.boxFailure && (row.boxSupport ?? 0) > 0)
    );
    let invalidCount = 0;
    const rows = frame.rows.map((supplied, index) => {
      const camera = cameraOf(frame, index);
      if (!supplied || camera.available !== true) return null;
      const score = supplied.score ?? 1;
      if (!Number.isFinite(score) || score < 0 || score > 1) {
        invalidCount++;
        return null;
      }
      if (score < minimumScore) return null;
      const row = supplied.boxFailure || score === 0 ? {...supplied, point: undefined} : supplied;
      if (!row.point) return row.pixel ? row : null;
      const local = toCamera(camera, row.point);
      const projected =
        local.every(Number.isFinite) && local[2] > 0 ? project(camera, local) : undefined;
      const conflict =
        row.pixel &&
        (!projected ||
          Math.hypot(projected[0] - row.pixel[0], projected[1] - row.pixel[1]) >
            maximumReprojectionError);
      if (!projected || conflict) {
        invalidCount++;
        return row.pixel ? {...row, point: undefined} : null;
      }
      return row;
    });
    const scene: Scene = {...frame, rows};
    const liveRows = rows.flatMap((row, index) => (row ? [index] : []));
    const appearance = (
      left: readonly number[] | undefined,
      right: readonly number[] | undefined
    ) => {
      if (!left || !right || !Math.hypot(...left) || !Math.hypot(...right)) return 0;
      const cosine = dot(left, right) / (Math.hypot(...left) * Math.hypot(...right));
      return cosine < minimumCosineSimilarity ? Infinity : (appearanceWeight * (1 - cosine)) / 2;
    };
    const bearingCost = (row: number, point: Point) => {
      const camera = cameraOf(scene, row);
      const local = toCamera(camera, point);
      if (local[2] <= 0) return Infinity;
      const pixel = project(camera, local);
      const observed = scene.rows[row]!.pixel!;
      return Math.hypot(pixel[0] - observed[0], pixel[1] - observed[1]) / maximumReprojectionError;
    };
    const fit = (rows: number[]) => {
      const points = rows.flatMap(row => (scene.rows[row]?.point ? [scene.rows[row]!.point!] : []));
      const point = points.length ? mean(points) : intersectRays(scene, rows);
      if (!point) return 'uninformative' as const;
      const cost = Math.max(
        ...rows.map(row => {
          const observation = scene.rows[row]!;
          return Math.max(
            observation.pixel ? bearingCost(row, point) : 0,
            observation.point
              ? Math.hypot(...subtract(point, observation.point)) / maximumDistance
              : 0
          );
        })
      );
      return cost <= 1 ? {point, cost} : undefined;
    };

    const edges: Edge[] = [];
    const compatiblePairs = new Set<number>();
    for (const left of liveRows) {
      for (const right of liveRows) {
        const leftDetection = scene.rows[left]!;
        const rightDetection = scene.rows[right]!;
        if (
          left >= right ||
          cameraIndexOf(scene, left) === cameraIndexOf(scene, right) ||
          !compatible(leftDetection.classId, rightDetection.classId)
        )
          continue;
        const distanceCost =
          leftDetection.point && rightDetection.point
            ? Math.hypot(...subtract(leftDetection.point, rightDetection.point)) / maximumDistance
            : 0;
        const appearanceCost = appearance(leftDetection.embedding, rightDetection.embedding);
        const result = fit([left, right]);
        if (distanceCost > 1 || !Number.isFinite(appearanceCost) || result === undefined) continue;
        compatiblePairs.add(left * scene.rows.length + right);
        if (result !== 'uninformative') {
          edges.push({left, right, cost: Math.max(distanceCost, result.cost) + appearanceCost});
        }
      }
    }

    const groups = new Map<number, WorkingGroup>(
      liveRows.map(row => [
        row,
        {
          rows: [row],
          point: scene.rows[row]!.point,
          classId: scene.rows[row]!.classId,
          embedding: scene.rows[row]!.embedding
        }
      ])
    );
    const owner = scene.rows.map((_, index) => index);
    function mergedRows(left: WorkingGroup, right: WorkingGroup): number[] | undefined {
      if (
        !left.rows.every(leftRow =>
          right.rows.every(rightRow =>
            compatiblePairs.has(
              Math.min(leftRow, rightRow) * scene.rows.length + Math.max(leftRow, rightRow)
            )
          )
        )
      )
        return undefined;
      return [...left.rows, ...right.rows].sort((leftRow, rightRow) => leftRow - rightRow);
    }

    function merge(first: number, second: number, rows: number[], point: Point): void {
      const classId =
        rows.map(row => scene.rows[row]!.classId).find(value => value !== MISSING) ?? MISSING;
      const descriptor = rows
        .map(row => scene.rows[row]!)
        .filter(observation => observation.embedding && Math.hypot(...observation.embedding) > 0)
        .sort(
          (leftDetection, rightDetection) =>
            (rightDetection.score ?? 1) - (leftDetection.score ?? 1)
        )[0];
      const root = Math.min(first, second);
      groups.set(root, {rows, point, classId, embedding: descriptor?.embedding});
      groups.delete(Math.max(first, second));
      rows.forEach(row => {
        owner[row] = root;
      });
    }

    for (const {left, right} of ordered(edges)) {
      const first = owner[left];
      const second = owner[right];
      if (first === second) continue;
      const rows = mergedRows(groups.get(first)!, groups.get(second)!);
      if (!rows) continue;
      const result = fit(rows);
      if (result && result !== 'uninformative') merge(first, second, rows, result.point);
    }
    for (const row of liveRows) {
      const singleton = groups.get(row);
      if (!singleton || singleton.rows.length !== 1 || singleton.point) continue;
      const candidates = [...groups]
        .flatMap(([root, group]) => {
          if (!group.point) return [];
          const cost = bearingCost(row, group.point);
          return cost <= 1 ? [{root, group, cost}] : [];
        })
        .sort((left, right) => left.cost - right.cost || left.root - right.root);
      for (const candidate of candidates) {
        const rows = mergedRows(singleton, candidate.group);
        if (!rows) continue;
        const result = fit(rows);
        if (!result || result === 'uninformative') continue;
        merge(row, candidate.root, rows, result.point);
        break;
      }
    }

    const temporalEdges: Edge[] = [];
    for (const [root, group] of groups) {
      for (const [slot, track] of tracks.entries()) {
        if (
          !track ||
          track.missed + frameGap - 1 > maximumMissedFrames ||
          !compatible(group.classId, track.classId)
        )
          continue;
        const cost = group.point
          ? Math.hypot(...subtract(group.point, track.point)) / maximumDistance
          : bearingCost(root, track.point);
        const appearanceCost = appearance(group.embedding, track.embedding);
        if (cost <= 1 && Number.isFinite(appearanceCost))
          temporalEdges.push({
            left: root,
            right: slot,
            cost: cost + appearanceCost
          });
      }
    }
    const matches = new Map<number, WorkingGroup>();
    const assigned = new Set<number>();
    for (const {left, right} of ordered(temporalEdges)) {
      if (assigned.has(left) || matches.has(right)) continue;
      const group = groups.get(left)!;
      const track = tracks[right]!;
      matches.set(right, group);
      assigned.add(left);
      tracks[right] = {
        id: track.id,
        classId: group.classId === MISSING ? track.classId : group.classId,
        point: group.point ?? track.point,
        embedding: group.embedding ?? track.embedding,
        missed: 0
      };
    }
    for (const [slot, track] of tracks.entries()) {
      if (!track || matches.has(slot)) continue;
      const missed = track.missed + frameGap;
      tracks[slot] = missed > maximumMissedFrames ? undefined : {...track, missed};
    }
    let dropped = 0;
    for (const [root, group] of groups) {
      if (assigned.has(root) || !group.point) continue;
      const slot = tracks.indexOf(undefined);
      if (slot < 0 || lastId >= MISSING - 1) {
        dropped++;
        continue;
      }
      tracks[slot] = {
        id: ++lastId,
        classId: group.classId,
        point: group.point,
        embedding: group.embedding,
        missed: 0
      };
      matches.set(slot, group);
    }

    const ids = scene.rows.map(() => MISSING);
    const membership: number[] = [];
    const visibility: number[] = [];
    const outputTracks = tracks.map((track, slot) => {
      const group = matches.get(slot);
      if (group && track)
        group.rows.forEach(row => {
          ids[row] = track.id;
        });
      for (const [cameraIndex, camera] of scene.cameras.entries()) {
        const member =
          group?.rows.find(row => cameraIndexOf(scene, row) === cameraIndex) ?? MISSING;
        membership.push(member);
        if (member !== MISSING) {
          visibility.push(1);
        } else if (!track || camera.available !== true) {
          visibility.push(0);
        } else {
          const local = toCamera(camera, track.point);
          const [column, row] = project(camera, local);
          const {width = IMAGE_SIZE, height = IMAGE_SIZE} = camera;
          if (
            local[2] <= 0 ||
            column < -0.5 ||
            column >= width - 0.5 ||
            row < -0.5 ||
            row >= height - 0.5
          ) {
            visibility.push(3);
          } else {
            const cell = Math.floor(row + 0.5) * width + Math.floor(column + 0.5);
            const depth = camera.occluders?.[cell];
            visibility.push(
              depth !== undefined &&
                Number.isFinite(depth) &&
                depth > 0 &&
                local[2] - depth > occlusionTolerance
                ? 2
                : 4
            );
          }
        }
      }
      return (
        track && {
          id: track.id,
          classId: track.classId,
          point: track.point,
          missed: track.missed,
          observationCount: group?.rows.length ?? 0,
          centerUpdated: Number(Boolean(group?.point))
        }
      );
    });
    const count = tracks.filter(Boolean).length;
    const unresolvedCount = liveRows.filter(row => ids[row] === MISSING).length;
    return {
      ids,
      membership,
      visibility,
      tracks: outputTracks,
      status: {
        count,
        requiredCount: count + dropped,
        overflow: Number(dropped > 0),
        invalidCount,
        unresolvedCount,
        iterationLimitReached: 0,
        converged: 1,
        candidateOverflow: Number(candidateOverflow),
        complete: Number(
          !unresolvedCount &&
            !invalidCount &&
            !candidateOverflow &&
            !incompleteBoxes &&
            scene.complete !== false &&
            scene.cameras.every(camera => camera.available === true || camera.available === false)
        )
      }
    };
  };
}

function ray(camera: Camera, point: Point, classId: number, interior = false): Detection {
  return {classId, pixel: project(camera, toCamera(camera, point)), interior};
}

export function makeHandoverScenes(): Scene[] {
  const cameras: Camera[] = [
    {axes: IDENTICAL_AXES, origin: [0, 0, 0], available: true},
    {axes: IDENTICAL_AXES, origin: [2, 0, 0], available: true},
    {
      axes: TURNED_AXES,
      origin: [5, 0, 4],
      available: true,
      // A 3×3 foreground patch tolerates the fractional round-off at the projected pixel edge.
      occluders: Object.fromEntries(
        [15, 16, 17].flatMap(row => [15, 16, 17].map(column => [row * IMAGE_SIZE + column, 2]))
      )
    },
    {axes: IDENTICAL_AXES, origin: [0, 1, 0], available: true}
  ];
  const rotatedOnly = cameras.map((camera, cameraIndex) => ({
    ...camera,
    available: cameraIndex === 2
  }));
  const empty = Array<null>(8).fill(null);
  return [
    {
      cameras,
      rows: [
        ray(cameras[0], FIRST_POINT, 3, true),
        {classId: 7, point: SECOND_POINT},
        ray(cameras[1], FIRST_POINT, 3),
        null,
        null,
        {classId: 7, point: SECOND_POINT},
        ray(cameras[3], FIRST_POINT, 3),
        ray(cameras[3], SECOND_POINT, 7)
      ]
    },
    {
      cameras: rotatedOnly,
      rows: empty.map((_, row) => (row === 4 ? {classId: 3, point: HANDOVER_POINT} : null))
    },
    {
      cameras: rotatedOnly,
      rows: empty.map((_, row) => (row === 4 ? ray(cameras[2], HANDOVER_POINT, 3) : null))
    },
    {cameras, rows: empty, complete: false},
    {cameras, rows: empty.map((_, row) => (row === 0 ? {classId: 9, point: SECOND_POINT} : null))}
  ];
}

export function makeGateScenes(): Scene[] {
  const cameras = makeHandoverScenes()[0].cameras.slice(0, 2);
  return [
    {
      cameras,
      rows: [
        {classId: 3, point: FIRST_POINT, embedding: [1, 0]},
        {classId: 3, point: FIRST_POINT, embedding: [1, 0]},
        {classId: 3, point: FIRST_POINT, embedding: [4, 0]},
        {classId: 3, point: FIRST_POINT, embedding: [-2, 0]}
      ]
    },
    {
      cameras,
      rows: [
        {classId: 4, pixel: [14, 16]},
        {classId: 8, pixel: [20, 8]},
        {classId: 4, pixel: [18, 16]},
        {classId: 8, pixel: [12, 24]}
      ]
    },
    {
      cameras: [cameras[0], {...cameras[1], origin: cameras[0].origin}],
      rows: [{classId: 3, pixel: [20, 16]}, null, {classId: 3, pixel: [20, 16]}, null]
    },
    {
      cameras,
      rows: [
        {classId: 3, point: FIRST_POINT},
        {classId: 7, point: FIRST_POINT},
        {classId: 8, point: FIRST_POINT},
        {classId: 3, point: [2, 0, 4]}
      ]
    }
  ];
}

/** First two exact rays imply Y = 0. The third supplies a 0.5 pixel positive residual. */
export function makeRefitScene(): Scene {
  const cameras = [
    {axes: IDENTICAL_AXES, origin: [0, 0, 0] as const, available: true},
    {axes: IDENTICAL_AXES, origin: [2, 0, 0] as const, available: true},
    {axes: IDENTICAL_AXES, origin: [-2, 0, 0] as const, available: true}
  ];
  return {
    cameras,
    rows: [
      {classId: 3, pixel: [16, 16]},
      null,
      {classId: 3, pixel: [12, 16]},
      null,
      {classId: 3, pixel: [20, 16.5]},
      null
    ]
  };
}

export function makeUninformativePairScene(): Scene {
  const point = [0, 0, 4] as const;
  const cameras: Camera[] = [
    {axes: IDENTICAL_AXES, origin: [0, 0, 0], available: true},
    {axes: IDENTICAL_AXES, origin: [0, 0, 1], available: true},
    {axes: IDENTICAL_AXES, origin: [2, 0, 0], available: true}
  ];
  return {cameras, rows: cameras.flatMap(camera => [ray(camera, point, 3), null])};
}

export function makeDiagonalBaselineScene(): Scene {
  const point = [0, 0, 0.00004] as const;
  const cameras: Camera[] = [
    {axes: IDENTICAL_AXES, origin: [0, 0, 0], available: true},
    {axes: IDENTICAL_AXES, origin: [0.000008, 0.000008, 0], available: true}
  ];
  return {cameras, rows: cameras.flatMap(camera => [ray(camera, point, 3), null])};
}

export function makeMixedConflictScene(conflict: boolean): Scene {
  const cameras = makeHandoverScenes()[0].cameras.slice(0, 1);
  return {
    cameras,
    rows: [{classId: 3, point: [0, 0, 4], pixel: [conflict ? 28 : 16, 16], interior: true}, null]
  };
}

export function makeAppearanceHandoverScenes(): Scene[] {
  const cameras = makeHandoverScenes()[0].cameras.slice(0, 3);
  const closerPoint = [1.25, 0, 4] as const;
  return [
    {
      cameras,
      rows: [
        {classId: 3, point: FIRST_POINT, embedding: [1, 0], score: 0.4},
        {classId: 3, point: closerPoint, embedding: [-1, 0]},
        {classId: 3, point: FIRST_POINT, embedding: [4, 3], score: 0.9},
        null,
        null,
        null
      ]
    },
    {
      cameras,
      rows: [null, null, null, null, {classId: 3, point: closerPoint, embedding: [7, 24]}, null]
    }
  ];
}

/** The middle camera cannot seed with either outer camera, even though all bearings agree. */
export function makeShortBaselineAttachmentScene(): Scene {
  const point = [0, 0, 0.00004] as const;
  const cameras: Camera[] = [0, -0.000008, 0.000008].map(x => ({
    axes: IDENTICAL_AXES,
    origin: [x, 0, 0],
    available: true
  }));
  return {cameras, rows: cameras.flatMap(camera => [ray(camera, point, 3), null])};
}

export function makeNearestCentreScene(pixel: number, occluderColumn: number): Scene {
  const origin = [0, 0, 0] as const;
  const cameras: Camera[] = [
    {axes: IDENTICAL_AXES, origin, available: true},
    {
      axes: IDENTICAL_AXES,
      origin,
      available: true,
      occluders: {[16 * IMAGE_SIZE + occluderColumn]: 2}
    }
  ];
  return {
    cameras,
    rows: [
      {
        classId: 3,
        point: [((pixel - PRINCIPAL) * 4) / FOCAL, 0, 4],
        pixel: pixel === -0.5 ? [pixel, PRINCIPAL] : undefined
      },
      null,
      null,
      null
    ]
  };
}

/** Two independently labelled points viewed by translated and quarter-turned cameras. */
export function makeSeededAssociationScenes(): Scene[] {
  let seed = 0x715ba721;
  const next = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  return Array.from({length: 24}, () => {
    const cameras: Camera[] = [
      {
        axes: IDENTICAL_AXES,
        origin: [next(4) / 8, -1 / 4, 0],
        available: true
      },
      {
        axes: [
          [0, 1, 0],
          [-1, 0, 0],
          [0, 0, 1]
        ],
        origin: [1 / 2, next(4) / 8, 1 / 4],
        available: true
      }
    ];
    const first: Detection = {
      classId: 11,
      point: [next(9) / 16, -(1 + next(5)) / 8, 3 + next(11) / 8]
    };
    const second: Detection = {
      classId: 17,
      point: [-(1 + next(7)) / 8, (1 + next(5)) / 8, 5 + next(7) / 8]
    };
    return {cameras, rows: [first, second, second, first]};
  });
}
