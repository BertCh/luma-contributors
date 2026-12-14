// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterObjectClassificationOutput} from '../../../src/raster-analysis/object-classification/index';

export const MISSING = 0xffffffff;
export const FEATURE_COUNT = 4;
export const WIDTH = 6;
export const HEIGHT = 4;
export const CELL_COUNT = WIDTH * HEIGHT;
export const GRID: GPURasterMetadata = {
  width: WIDTH,
  height: HEIGHT,
  affine: [2, 0, 10, 0, -3, 30],
  pixelInterpretation: 'area'
};

// These IDs differ in uint32 but round to the same f32 value.
const DONUT_ID = 16777217;
const RIGHT_EDGE_ID = 16777216;
const INNER_RIGHT_ID = 7;
export const MARKERS = [
  DONUT_ID,
  0,
  0,
  0,
  INNER_RIGHT_ID,
  RIGHT_EDGE_ID,
  0,
  99,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0,
  0
];
export const SURFACE = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3];
export const SURFACE_VALIDITY = [
  1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0
];
export const FIRST_BAND = [
  1, 2, 3, 99, 2, 4, 4, 90, 5, 99, 4, 6, 6, 7, -99, 99, 6, 8, 99, 99, 99, 99, 99, 99
];
export const FIRST_BAND_VALIDITY = new Array<number>(CELL_COUNT).fill(1);
FIRST_BAND_VALIDITY[6] = 0;
export const SECOND_BAND = [
  4, 4, 4, 99, 10, 8, 4, 99, 4, 99, 10, 8, 4, 4, 4, 99, 10, 8, 99, 99, 99, 99, 99, 99
];
export const INNER_RIGHT_CELLS = [4, 10, 16];
export const SECOND_BAND_VALIDITY = new Array<number>(CELL_COUNT).fill(1);
export const SECOND_BAND_WITH_MISSING_SEGMENT = SECOND_BAND_VALIDITY.slice();
for (const cell of INNER_RIGHT_CELLS) SECOND_BAND_WITH_MISSING_SEGMENT[cell] = 0;
export const SECOND_BAND_ABOVE_THRESHOLD = SECOND_BAND.map((value, cell) =>
  INNER_RIGHT_CELLS.includes(cell) ? 11 : value
);

// Hand-checked expectations for the accompanying scikit-image / scikit-learn generator.
export const SEGMENT_LABELS = [
  DONUT_ID,
  DONUT_ID,
  DONUT_ID,
  0,
  INNER_RIGHT_ID,
  RIGHT_EDGE_ID,
  DONUT_ID,
  0,
  DONUT_ID,
  0,
  INNER_RIGHT_ID,
  RIGHT_EDGE_ID,
  DONUT_ID,
  DONUT_ID,
  DONUT_ID,
  0,
  INNER_RIGHT_ID,
  RIGHT_EDGE_ID,
  0,
  0,
  0,
  0,
  0,
  0
];
export const EXPECTED_SEGMENT_IDS = [7, 16777216, 16777217];
export const EXPECTED_FEATURES = [
  [9, 10, 3, 8],
  [13, 8, 3, 8],
  [9, 4, 8, 16]
];
export const EXPECTED_PREDICTIONS = [0, 0, 1];
export const EXPECTED_REGIONS = [
  {classId: 1, sourceRow: 0, cells: [0, 1, 2, 6, 8, 12, 13, 14]},
  {classId: 0, sourceRow: 4, cells: [4, 5, 10, 11, 16, 17]}
];
export const EXPECTED_ROUTED_PREDICTIONS = [1, 0, 1];
export const EXPECTED_ROUTED_REGIONS = [
  EXPECTED_REGIONS[0],
  {classId: 1, sourceRow: 4, cells: INNER_RIGHT_CELLS},
  {classId: 0, sourceRow: 5, cells: [5, 11, 17]}
];

/** One fitted tree. Node zero splits on band 2, node one on exposed face count. */
const TREE_WITHOUT_MISSING_ROUTING = {
  children_left: [1, 2, -1, -1, -1],
  children_right: [4, 3, -1, -1, -1],
  feature: [1, 3, -2, -2, -2],
  threshold: [10, 10, -2, -2, -2],
  // Training class counts are proportional to the generator's per-node class probabilities.
  value: [
    [4, 10],
    [4, 1],
    [4, 0],
    [0, 1],
    [0, 9]
  ]
};

export const SKLEARN_FOREST_WITHOUT_MISSING_ROUTING = {
  format: 'sklearn-forest',
  version: 1,
  estimator: 'RandomForestClassifier',
  n_features_in: FEATURE_COUNT,
  classes: ['short', 'large'],
  trees: [TREE_WITHOUT_MISSING_ROUTING]
};

export const SKLEARN_FOREST = {
  ...SKLEARN_FOREST_WITHOUT_MISSING_ROUTING,
  // Root children contain five and nine examples. The inner split has four versus one.
  trees: [{...TREE_WITHOUT_MISSING_ROUTING, missing_go_to_left: [0, 1, 0, 0, 0]}]
};

function neighbors(cell: number): number[] {
  const column = cell % WIDTH;
  const row = Math.floor(cell / WIDTH);
  return [
    ...(column > 0 ? [cell - 1] : []),
    ...(column + 1 < WIDTH ? [cell + 1] : []),
    ...(row > 0 ? [cell - WIDTH] : []),
    ...(row + 1 < HEIGHT ? [cell + WIDTH] : [])
  ];
}

function mean(cells: number[], lookup: (cell: number) => number): number {
  const values = cells.map(lookup).filter(Number.isFinite);
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** Independent grouped CPU reference. Uses supplied watershed labels and flood-fills class regions. */
export function computeObjectsOnCPU(
  labels: readonly number[],
  segmentCapacity: number,
  {
    secondBand = SECOND_BAND,
    secondBandValidity = SECOND_BAND_VALIDITY,
    routeMissing = true
  }: {
    secondBand?: readonly number[];
    secondBandValidity?: readonly number[];
    routeMissing?: boolean;
  } = {}
) {
  const groups = new Map<number, number[]>();
  labels.forEach((label, cell) => {
    if (label === 0 || label >= 0xfffffffe) return;
    const group = groups.get(label) ?? [];
    group.push(cell);
    groups.set(label, group);
  });
  const ids = [...groups.keys()].sort((first, second) => first - second).slice(0, segmentCapacity);
  const classIds = new Array<number>(CELL_COUNT).fill(MISSING);
  const features = ids.map(id => {
    const cells = groups.get(id)!;
    const first = mean(cells, cell =>
      FIRST_BAND_VALIDITY[cell] && FIRST_BAND[cell] !== -99 ? 2 * FIRST_BAND[cell] + 1 : NaN
    );
    const second = mean(cells, cell => (secondBandValidity[cell] ? secondBand[cell] : NaN));
    const perimeter = cells.reduce(
      (sum, cell) => sum + 4 - neighbors(cell).filter(neighbor => labels[neighbor] === id).length,
      0
    );
    return [first, second, cells.length, perimeter];
  });
  const predictions = features.map(([, second, , perimeter], row) => {
    if (Number.isNaN(second) && !routeMissing) return NaN;
    const prediction = Number(Number.isNaN(second) || second > 10 || perimeter > 10);
    for (const cell of groups.get(ids[row])!) classIds[cell] = prediction;
    return prediction;
  });
  const visited = new Set<number>();
  const regions = classIds.flatMap((classId, sourceRow) => {
    if (classId === MISSING || visited.has(sourceRow)) return [];
    const cells = [sourceRow];
    visited.add(sourceRow);
    for (let position = 0; position < cells.length; position++) {
      for (const neighbor of neighbors(cells[position])) {
        if (classIds[neighbor] !== classId || visited.has(neighbor)) continue;
        cells.push(neighbor);
        visited.add(neighbor);
      }
    }
    cells.sort((first, second) => first - second);
    return [{classId, sourceRow, cells}];
  });
  return {ids, features, predictions, classIds, regions, requiredCount: groups.size};
}

type FixtureFormat = 'uint32' | 'float32' | 'float32x2';
type AllocateOutput = <Format extends FixtureFormat>(
  name: string,
  length: number,
  format: Format
) => GraphDataView<Format>;

export function makeObjectClassificationOutput(
  allocate: AllocateOutput,
  segmentCapacity = 4,
  polygonCapacity = 4,
  cellCount = CELL_COUNT
): GPURasterObjectClassificationOutput {
  const word = (name: string) => allocate(name, 1, 'uint32');
  return {
    segmentLabels: allocate('segmentLabels', cellCount, 'uint32'),
    segmentIds: allocate('segmentIds', segmentCapacity, 'uint32'),
    features: allocate('features', segmentCapacity * FEATURE_COUNT, 'float32'),
    segmentPredictions: allocate('segmentPredictions', segmentCapacity, 'float32'),
    segmentValidity: allocate('segmentValidity', segmentCapacity, 'uint32'),
    classIds: allocate('classIds', cellCount, 'uint32'),
    validity: allocate('validity', cellCount, 'uint32'),
    polygons: {
      positions: allocate('positions', 60, 'float32x2'),
      polygonOffsets: allocate('polygonOffsets', polygonCapacity + 1, 'uint32'),
      ringOffsets: allocate('ringOffsets', 9, 'uint32'),
      polygonClassValue: allocate('polygonClassValue', polygonCapacity, 'uint32'),
      polygonArea: allocate('polygonArea', polygonCapacity, 'float32'),
      sourceFeatureRows: allocate('sourceFeatureRows', polygonCapacity, 'uint32'),
      status: {
        count: word('polygonCount'),
        requiredCount: word('requiredPolygonCount'),
        ringCount: word('ringCount'),
        requiredRingCount: word('requiredRingCount'),
        vertexCount: word('vertexCount'),
        requiredVertexCount: word('requiredVertexCount'),
        overflow: word('polygonOverflow'),
        complete: word('polygonComplete')
      }
    },
    status: {
      watershed: {
        converged: word('converged'),
        iterationLimitReached: word('iterationLimitReached')
      },
      segments: {
        count: word('segmentCount'),
        requiredCount: word('requiredSegmentCount'),
        overflow: word('segmentOverflow')
      },
      features: {invalidCount: word('featureInvalidCount')},
      classification: {invalidCount: word('invalidCount')},
      complete: word('complete')
    }
  };
}
