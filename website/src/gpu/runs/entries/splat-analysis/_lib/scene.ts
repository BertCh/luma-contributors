// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The scene every splat run reads: a synthetic mountain survey generated in code, the same
// construction as `examples/splat/analysis-lab` at a size a catalog card can run. It is not a
// capture. Terrain is a jittered grid of flat discs that follow an analytic surface; forest crowns
// are loose translucent blobs, a cliff line is a row of thin needles, and three huts and a summit
// mast are nearly opaque. Coordinates are metres in a local east, north, up frame with the origin
// at the middle of the map, so float32 keeps millimetres.
//
// The map is as wide as the drawing world: `halfNorth` is 480 m and `halfEast` is 480 m times the
// canvas aspect ratio, so a north-up product fills the picture without stretching.

export type SplatPosition = readonly [number, number, number];

/** Land cover class of each splat (`semanticIds`), in the order of {@link SPLAT_CLASS_NAMES}. */
export const SPLAT_CLASS = {
  water: 0,
  meadow: 1,
  forest: 2,
  rock: 3,
  snow: 4,
  building: 5,
  mast: 6
} as const;

export const SPLAT_CLASS_NAMES = [
  'water',
  'meadow',
  'forest',
  'rock',
  'snow',
  'building',
  'mast'
] as const;

/** Linear RGB of each class; also the categories of a class raster. */
export const SPLAT_CLASS_COLORS: readonly SplatPosition[] = [
  [0.08, 0.34, 0.42],
  [0.49, 0.56, 0.27],
  [0.17, 0.36, 0.23],
  [0.53, 0.47, 0.41],
  [0.84, 0.89, 0.91],
  [0.66, 0.35, 0.24],
  [0.77, 0.65, 0.44]
];

export type SplatSceneData = {
  /** Number of splats (rows of every column). */
  count: number;
  /** float32x3 centres: east, north, up in metres. */
  positions: Float32Array;
  /** float32x3 linear one-sigma lengths in metres. */
  scales: Float32Array;
  /** float32x4 quaternions, `[w, x, y, z]`. */
  rotations: Float32Array;
  /** float32 linear opacity. */
  opacities: Float32Array;
  /** float32x4 linear RGBA. */
  colors: Float32Array;
  /** uint32 land cover class ({@link SPLAT_CLASS}). */
  semanticIds: Uint32Array;
  /** The map rectangle and the elevation interval that holds every splat. */
  extent: {halfEast: number; halfNorth: number; bottom: number; top: number};
  /** A point four metres above the summit mast: the default observer, scanner and sensor. */
  station: SplatPosition;
  summit: readonly [number, number];
  lake: readonly [number, number];
  huts: readonly (readonly [number, number])[];
  forests: readonly (readonly [number, number])[];
  /** The analytic bare-earth surface the terrain discs were laid on. */
  getGroundElevation: (east: number, north: number) => number;
};

const HALF_NORTH = 480;
const LAKE_ELEVATION = 12;
const LAKE = [237, -221] as const;
const SUMMIT = [-86, 61] as const;
const MAST_HEIGHT = 25;
const TERRAIN_ROWS = 96;
const CROWN_COUNT = 420;
const CROWN_BLOBS = 4;
const CLIFF_NEEDLES = 220;
const HUTS = [
  [-245, -212],
  [-214, -219],
  [-223, -175]
] as const;
const FORESTS = [
  [-240, -92],
  [-307, 101],
  [74, -125],
  [202, 91],
  [-65, -212]
] as const;
const IDENTITY_ROTATION = [1, 0, 0, 0] as const;
const SCENE_SEED = 20261127;

function squared(value: number): number {
  return value * value;
}

function smoothStep(lower: number, upper: number, value: number): number {
  const fraction = Math.max(0, Math.min(1, (value - lower) / (upper - lower)));
  return fraction * fraction * (3 - 2 * fraction);
}

function getLakeDistance(east: number, north: number): number {
  return Math.hypot((east - LAKE[0]) / 186, (north - LAKE[1]) / 118);
}

/** Analytic bare-earth elevation in metres: a ridge with a cliffed south face, a valley, a lake. */
export function getGroundElevation(east: number, north: number): number {
  const summitEast = east - SUMMIT[0];
  const summitNorth = north - SUMMIT[1];
  const alongRidge = summitEast + 0.31 * summitNorth;
  const acrossRidge = summitNorth - 0.32 * summitEast;
  const shoulder = 126 * Math.exp(-squared((east + 241) / 243) - squared((north - 122) / 209));
  const ridge = 196 * Math.exp(-squared(alongRidge / 283) - squared(acrossRidge / 122));
  const peak = 108 * Math.exp(-squared(summitEast / 109) - squared(summitNorth / 94));
  const cliff =
    65 *
    smoothStep(-89, -70, acrossRidge) *
    Math.exp(-squared(alongRidge / 247) - squared((acrossRidge + 35) / 137));
  const valley = 21 * Math.exp(-squared((north + 186 + 0.16 * east) / 58));
  const relief = 8 * Math.sin(east / 47 + north / 62) + 4 * Math.cos(north / 29 - east / 66);
  const shore = smoothStep(0.84, 1.22, getLakeDistance(east, north));
  return (
    LAKE_ELEVATION +
    shore * (Math.max(8, 34 + shoulder + ridge + peak + cliff + relief - valley) - LAKE_ELEVATION)
  );
}

/** Quaternion that tilts a disc's local z axis onto the terrain normal. */
function getTerrainRotation(
  east: number,
  north: number
): readonly [number, number, number, number] {
  const eastSlope = (getGroundElevation(east + 1, north) - getGroundElevation(east - 1, north)) / 2;
  const northSlope =
    (getGroundElevation(east, north + 1) - getGroundElevation(east, north - 1)) / 2;
  const inverseLength = 1 / Math.hypot(eastSlope, northSlope, 1);
  const real = Math.sqrt((1 + inverseLength) / 2);
  return [
    real,
    (northSlope * inverseLength) / (2 * real),
    (-eastSlope * inverseLength) / (2 * real),
    0
  ];
}

function makeSceneRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

const sceneCache = new Map<string, SplatSceneData>();

/**
 * The scene for a canvas of this aspect ratio (about 18,000 splats at 16:9). The same aspect
 * always gives the same arrays, and runs must not write to them: copy a column before changing it.
 */
export function createSplatSceneData(aspect: number): SplatSceneData {
  const terrainColumns = Math.max(8, Math.round(TERRAIN_ROWS * aspect));
  const key = String(terrainColumns);
  const cached = sceneCache.get(key);
  if (cached) return cached;

  const halfEast = (HALF_NORTH * terrainColumns) / TERRAIN_ROWS;
  const spacing = (2 * HALF_NORTH) / TERRAIN_ROWS;
  const hutRows = 7 * 6 * 5 - 5 * 4 * 4;
  const mastRows = 50 * 4 + 17;
  const count =
    terrainColumns * TERRAIN_ROWS +
    CROWN_COUNT * CROWN_BLOBS +
    CLIFF_NEEDLES +
    HUTS.length * hutRows +
    mastRows;
  const positions = new Float32Array(3 * count);
  const scales = new Float32Array(3 * count);
  const rotations = new Float32Array(4 * count);
  const opacities = new Float32Array(count);
  const colors = new Float32Array(4 * count);
  const semanticIds = new Uint32Array(count);
  const random = makeSceneRandom(SCENE_SEED);
  let row = 0;

  function add(
    position: SplatPosition,
    scale: SplatPosition,
    landCover: number,
    opacity: number,
    rotation: readonly [number, number, number, number] = IDENTITY_ROTATION,
    shade = 1
  ): void {
    positions.set(position, 3 * row);
    scales.set(scale, 3 * row);
    rotations.set(rotation, 4 * row);
    opacities[row] = opacity;
    const color = SPLAT_CLASS_COLORS[landCover];
    colors.set([...color.map(channel => Math.min(1, channel * shade)), 1], 4 * row);
    semanticIds[row++] = landCover;
  }

  for (let northIndex = 0; northIndex < TERRAIN_ROWS; northIndex++) {
    for (let eastIndex = 0; eastIndex < terrainColumns; eastIndex++) {
      const east = -halfEast + (eastIndex + 0.5 + 0.28 * (random() - 0.5)) * spacing;
      const north = -HALF_NORTH + (northIndex + 0.5 + 0.28 * (random() - 0.5)) * spacing;
      const elevation = getGroundElevation(east, north);
      const rotation = getTerrainRotation(east, north);
      const slope = Math.hypot(rotation[1], rotation[2]);
      let landCover: number = SPLAT_CLASS.meadow;
      if (getLakeDistance(east, north) < 0.88) landCover = SPLAT_CLASS.water;
      else if (elevation > 354 + 13 * Math.sin(east / 26)) landCover = SPLAT_CLASS.snow;
      else if (slope > 0.34 || elevation > 227 + 32 * Math.sin(north / 35))
        landCover = SPLAT_CLASS.rock;
      const lighting = Math.max(
        0.58,
        Math.min(1.16, 0.88 + 0.48 * rotation[2] - 0.62 * rotation[1])
      );
      add(
        [east, north, elevation],
        [spacing * 0.75, spacing * 0.76, spacing * 0.13],
        landCover,
        0.86,
        rotation,
        lighting * (0.88 + 0.22 * random())
      );
    }
  }

  for (let crown = 0; crown < CROWN_COUNT; crown++) {
    const patch = FORESTS[crown % FORESTS.length];
    const angle = random() * 2 * Math.PI;
    const radius = Math.sqrt(random());
    const east = patch[0] + 70 * radius * Math.cos(angle);
    const north = patch[1] + 45 * radius * Math.sin(angle);
    const height = 9 + 10 * random();
    const elevation = getGroundElevation(east, north);
    for (let blob = 0; blob < CROWN_BLOBS; blob++) {
      const direction = (blob * Math.PI) / 2 + angle;
      const width = 3.4 + 1.4 * random();
      add(
        [
          east + 2.6 * Math.cos(direction),
          north + 2.6 * Math.sin(direction),
          elevation + height - blob * 1.1
        ],
        [width, width * 0.93, width * 0.83],
        SPLAT_CLASS.forest,
        0.24 + random() * 0.15,
        IDENTITY_ROTATION,
        0.73 + 0.55 * random()
      );
    }
  }

  for (let needle = 0; needle < CLIFF_NEEDLES; needle++) {
    const east = -284 + needle * 2.2;
    const north = SUMMIT[1] + 0.32 * (east - SUMMIT[0]) - 79 + 1.6 * Math.sin(needle);
    add(
      [east, north, getGroundElevation(east, north) + 0.7],
      [4.3, 0.47, 0.38],
      SPLAT_CLASS.rock,
      0.79,
      getTerrainRotation(east, north),
      0.83 + 0.19 * random()
    );
  }

  for (const [east, north] of HUTS) {
    const foundation = getGroundElevation(east, north) - 1;
    for (let level = 0; level < 5; level++) {
      for (let length = 0; length < 6; length++) {
        for (let width = 0; width < 7; width++) {
          const isRoof = level === 4;
          if (!isRoof && length > 0 && length < 5 && width > 0 && width < 6) continue;
          add(
            [east + (width - 3) * 3, north + (length - 2.5) * 3, foundation + level * 3],
            [2.04, 2.04, 2],
            SPLAT_CLASS.building,
            0.98,
            IDENTITY_ROTATION,
            isRoof ? 1.13 : 0.83
          );
        }
      }
    }
  }

  const summitElevation = getGroundElevation(SUMMIT[0], SUMMIT[1]);
  for (let level = 0; level < 50; level++) {
    for (const eastOffset of [-0.65, 0.65]) {
      for (const northOffset of [-0.65, 0.65]) {
        add(
          [SUMMIT[0] + eastOffset, SUMMIT[1] + northOffset, summitElevation + level * 0.5],
          [0.24, 0.24, 0.52],
          SPLAT_CLASS.mast,
          0.97
        );
      }
    }
  }
  for (let antenna = 0; antenna < 17; antenna++) {
    add(
      [SUMMIT[0] + (antenna - 8) * 0.24, SUMMIT[1], summitElevation + MAST_HEIGHT],
      [0.25, 0.18, 0.18],
      SPLAT_CLASS.mast,
      0.96
    );
  }

  const data: SplatSceneData = {
    count,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    semanticIds,
    extent: {halfEast, halfNorth: HALF_NORTH, bottom: 0, top: 590},
    station: [SUMMIT[0], SUMMIT[1], summitElevation + MAST_HEIGHT + 4],
    summit: SUMMIT,
    lake: LAKE,
    huts: HUTS,
    forests: FORESTS,
    getGroundElevation
  };
  sceneCache.set(key, data);
  return data;
}

/** Metres per drawing-world unit: the world is one unit tall and the map 960 m north to south. */
export function getMetresPerWorldUnit(data: SplatSceneData): number {
  return 2 * data.extent.halfNorth;
}

/** Drawing-world position (x right, y up) of a map position in metres. */
export function getWorldOfMap(data: SplatSceneData, east: number, north: number): [number, number] {
  const scale = getMetresPerWorldUnit(data);
  return [(east + data.extent.halfEast) / scale, (north + data.extent.halfNorth) / scale];
}

/** Map position in metres (east, north) of a drawing-world position. */
export function getMapOfWorld(data: SplatSceneData, x: number, y: number): [number, number] {
  const scale = getMetresPerWorldUnit(data);
  return [x * scale - data.extent.halfEast, y * scale - data.extent.halfNorth];
}
