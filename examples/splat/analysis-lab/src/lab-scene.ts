// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** East, north and up, in metres relative to the fictional survey datum. */
export type LabPosition = readonly [number, number, number];

export type LabScene = {
  kind: 'small' | 'default' | 'worked';
  positions: Float32Array;
  scales: Float32Array;
  rotations: Float32Array;
  opacities: Float32Array;
  colors: Float32Array;
  semanticIds: Uint32Array;
  extent: {east: number; north: number; halfWidth: number; bottom: number; top: number};
  station: LabPosition;
  groundElevation: (east: number, north: number) => number;
};

/** Local (0, 0, 0) has fictional survey coordinates (500000 E, 200000 N, 100 H). */
export const LAB_FALSE_ORIGIN = [500000, 200000, 100] as const;
export const MOUNTAIN_HALF_WIDTH = 480;
export const LAKE_ELEVATION = 12;
export const LAKE_TEST_POSITION = [237, -221] as const;
export const LAB_SEED = 20261127;

const SCENE_RESOLUTION = {
  small: {terrainAxis: 132, crownCount: 550},
  default: {terrainAxis: 374, crownCount: 2340}
} as const;

export const LAB_LAND_COVER = {
  water: 0,
  meadow: 1,
  forest: 2,
  rock: 3,
  snow: 4,
  building: 5,
  tower: 6
} as const;

const LAND_COLORS: readonly LabPosition[] = [
  [0.08, 0.34, 0.42],
  [0.49, 0.56, 0.27],
  [0.17, 0.36, 0.23],
  [0.53, 0.47, 0.41],
  [0.84, 0.89, 0.91],
  [0.66, 0.35, 0.24],
  [0.77, 0.65, 0.44]
];
const IDENTITY_ROTATION = [1, 0, 0, 0] as const;
const SUMMIT = [-86, 61] as const;
const TOWER_HEIGHT = 25;
const CROWN_BLOBS = 4;
const CLIFF_NEEDLES = 220;
const BUILDING_LOCATIONS = [
  [-245, -212],
  [-214, -219],
  [-223, -175]
] as const;
const BUILDING_WIDTH_STEPS = 7;
const BUILDING_LENGTH_STEPS = 6;
const BUILDING_HEIGHT_STEPS = 5;
const BUILDING_SHELL_ROWS =
  BUILDING_WIDTH_STEPS * BUILDING_LENGTH_STEPS * BUILDING_HEIGHT_STEPS -
  (BUILDING_WIDTH_STEPS - 2) * (BUILDING_LENGTH_STEPS - 2) * (BUILDING_HEIGHT_STEPS - 1);
const TOWER_LEVELS = 50;
const TOWER_ROWS = TOWER_LEVELS * 4 + 17;

function squared(value: number): number {
  return value * value;
}

function smoothStep(lower: number, upper: number, value: number): number {
  const fraction = Math.max(0, Math.min(1, (value - lower) / (upper - lower)));
  return fraction * fraction * (3 - 2 * fraction);
}

function lakeDistance(east: number, north: number): number {
  return Math.hypot((east - LAKE_TEST_POSITION[0]) / 186, (north - LAKE_TEST_POSITION[1]) / 118);
}

/** Analytic bare-earth surface used to seed the discs and locate viewshed targets. */
export function getMountainElevation(east: number, north: number): number {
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
  const shore = smoothStep(0.84, 1.22, lakeDistance(east, north));
  return (
    LAKE_ELEVATION +
    shore * (Math.max(8, 34 + shoulder + ridge + peak + cliff + relief - valley) - LAKE_ELEVATION)
  );
}

function getTerrainRotation(
  east: number,
  north: number
): readonly [number, number, number, number] {
  const eastSlope =
    (getMountainElevation(east + 1, north) - getMountainElevation(east - 1, north)) / 2;
  const northSlope =
    (getMountainElevation(east, north + 1) - getMountainElevation(east, north - 1)) / 2;
  const inverseLength = 1 / Math.hypot(eastSlope, northSlope, 1);
  const real = Math.sqrt((1 + inverseLength) / 2);
  return [
    real,
    (northSlope * inverseLength) / (2 * real),
    (-eastSlope * inverseLength) / (2 * real),
    0
  ];
}

function makeRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

/** Generates the same packed scene columns for the same scene size and seed. */
export function makeMountainScene(kind: 'small' | 'default', seed = LAB_SEED): LabScene {
  const {terrainAxis, crownCount} = SCENE_RESOLUTION[kind];
  const capacity =
    terrainAxis ** 2 +
    crownCount * CROWN_BLOBS +
    CLIFF_NEEDLES +
    BUILDING_LOCATIONS.length * BUILDING_SHELL_ROWS +
    TOWER_ROWS;
  const positions = new Float32Array(3 * capacity);
  const scales = new Float32Array(3 * capacity);
  const rotations = new Float32Array(4 * capacity);
  const opacities = new Float32Array(capacity);
  const colors = new Float32Array(4 * capacity);
  const semanticIds = new Uint32Array(capacity);
  const random = makeRandom(seed);
  const spacing = (2 * MOUNTAIN_HALF_WIDTH) / terrainAxis;
  let row = 0;

  function add(
    position: LabPosition,
    scale: LabPosition,
    landCover: number,
    opacity: number,
    rotation: readonly [number, number, number, number] = IDENTITY_ROTATION,
    shade = 1
  ): void {
    positions.set(position, 3 * row);
    scales.set(scale, 3 * row);
    rotations.set(rotation, 4 * row);
    opacities[row] = opacity;
    colors.set(
      [...LAND_COLORS[landCover].map(channel => Math.min(1, channel * shade)), 1],
      4 * row
    );
    semanticIds[row++] = landCover;
  }

  for (let northIndex = 0; northIndex < terrainAxis; northIndex++) {
    for (let eastIndex = 0; eastIndex < terrainAxis; eastIndex++) {
      const east = -MOUNTAIN_HALF_WIDTH + (eastIndex + 0.5 + 0.28 * (random() - 0.5)) * spacing;
      const north = -MOUNTAIN_HALF_WIDTH + (northIndex + 0.5 + 0.28 * (random() - 0.5)) * spacing;
      const elevation = getMountainElevation(east, north);
      const rotation = getTerrainRotation(east, north);
      const slope = Math.hypot(rotation[1], rotation[2]);
      let landCover: number = LAB_LAND_COVER.meadow;
      if (lakeDistance(east, north) < 0.88) landCover = LAB_LAND_COVER.water;
      else if (elevation > 354 + 13 * Math.sin(east / 26)) landCover = LAB_LAND_COVER.snow;
      else if (slope > 0.34 || elevation > 227 + 32 * Math.sin(north / 35))
        landCover = LAB_LAND_COVER.rock;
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

  const forestPatches = [
    [-240, -92],
    [-307, 101],
    [74, -125],
    [202, 91],
    [-65, -212]
  ] as const;
  for (let crown = 0; crown < crownCount; crown++) {
    const patch = forestPatches[crown % forestPatches.length];
    const angle = random() * 2 * Math.PI;
    const radius = Math.sqrt(random());
    const east = patch[0] + 70 * radius * Math.cos(angle);
    const north = patch[1] + 45 * radius * Math.sin(angle);
    const height = 5 + 8 * random();
    const elevation = getMountainElevation(east, north);
    for (let blob = 0; blob < CROWN_BLOBS; blob++) {
      const direction = (blob * Math.PI) / 2 + angle;
      const width = (kind === 'small' ? 2.2 : 1.65) + 0.8 * random();
      add(
        [
          east + 1.6 * Math.cos(direction),
          north + 1.6 * Math.sin(direction),
          elevation + height - blob * 0.7
        ],
        [width, width * 0.93, width * 0.83],
        LAB_LAND_COVER.forest,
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
      [east, north, getMountainElevation(east, north) + 0.7],
      [4.3, 0.47, 0.38],
      LAB_LAND_COVER.rock,
      0.79,
      getTerrainRotation(east, north),
      0.83 + 0.19 * random()
    );
  }

  for (const [east, north] of BUILDING_LOCATIONS) {
    const foundation = getMountainElevation(east, north) - 1;
    for (let level = 0; level < BUILDING_HEIGHT_STEPS; level++) {
      for (let length = 0; length < BUILDING_LENGTH_STEPS; length++) {
        for (let width = 0; width < BUILDING_WIDTH_STEPS; width++) {
          const roof = level === BUILDING_HEIGHT_STEPS - 1;
          if (
            !roof &&
            length > 0 &&
            length < BUILDING_LENGTH_STEPS - 1 &&
            width > 0 &&
            width < BUILDING_WIDTH_STEPS - 1
          )
            continue;
          add(
            [east + (width - 3) * 1.5, north + (length - 2.5) * 1.5, foundation + level * 1.5],
            [1.02, 1.02, 1],
            LAB_LAND_COVER.building,
            0.98,
            IDENTITY_ROTATION,
            roof ? 1.13 : 0.83
          );
        }
      }
    }
  }

  const summitElevation = getMountainElevation(...SUMMIT);
  for (let level = 0; level < TOWER_LEVELS; level++) {
    for (const eastOffset of [-0.65, 0.65]) {
      for (const northOffset of [-0.65, 0.65]) {
        add(
          [SUMMIT[0] + eastOffset, SUMMIT[1] + northOffset, summitElevation + level * 0.5],
          [0.24, 0.24, 0.52],
          LAB_LAND_COVER.tower,
          0.97
        );
      }
    }
  }
  for (let antenna = 0; antenna < 17; antenna++) {
    add(
      [SUMMIT[0] + (antenna - 8) * 0.24, SUMMIT[1], summitElevation + TOWER_HEIGHT],
      [0.25, 0.18, 0.18],
      LAB_LAND_COVER.tower,
      0.96
    );
  }

  return {
    kind,
    positions,
    scales,
    rotations,
    opacities,
    colors,
    semanticIds,
    extent: {east: 0, north: 0, halfWidth: MOUNTAIN_HALF_WIDTH, bottom: 0, top: 590},
    station: [SUMMIT[0], SUMMIT[1], summitElevation + TOWER_HEIGHT + 4],
    groundElevation: getMountainElevation
  };
}
