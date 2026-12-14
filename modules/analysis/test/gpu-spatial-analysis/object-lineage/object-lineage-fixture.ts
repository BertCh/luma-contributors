// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUFeatureConflationParameterValues,
  GPU_FEATURE_CONFLATION_CHANGE as CHANGE
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {
  GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW,
  type GPUObjectLineageOutput,
  type GPUObjectLineageProps,
  type GPUObjectLineageTransition
} from '../../../src/gpu-spatial-analysis/object-lineage/index';
import type {ReferenceLink, ReferenceMetrics} from './object-lineage-reference';

export type LineageTestFormat = 'uint32' | 'float32' | 'float32x2' | 'float32x3' | 'float32x4';
export type LineageTestView = <Format extends LineageTestFormat>(
  name: string,
  format: Format,
  length: number
) => GraphDataView<Format>;
export type LineageTestInput = <Format extends LineageTestFormat>(
  name: string,
  format: Format,
  length: number,
  values: Float32Array | Uint32Array
) => GraphDataView<Format>;

export const METRICS = [
  [
    [8, 12],
    [1, 4],
    [2, 6],
    [4, 8]
  ],
  [
    [1, 4],
    [5, 10],
    [3, 8],
    [9, 12],
    [6, 10]
  ],
  [
    [6, 10],
    [3, 8],
    [6, 10]
  ],
  [
    [5, 10],
    [4, 8],
    [6, 10]
  ]
] as const satisfies ReferenceMetrics;

// Independently selected lineage links. They exclude the incidental conflation candidates below.
export const LINKS = [
  [
    [0, 1, 0.5],
    [0, 2, 0.375],
    [1, 0, 0.75, 'move'],
    [3, 4, 0.875, 'modify']
  ],
  [
    [0, 0, 0.25],
    [1, 0, 0.625],
    [2, 1, 0.875],
    [4, 2, 0.875]
  ],
  [
    [0, 0, 0.5],
    [0, 1, 0.375],
    [1, 0, 0.25],
    [2, 2, 1]
  ]
] as const satisfies readonly (readonly ReferenceLink[])[];

type Evidence = readonly [match: number, component: number, change: number];
type TransitionFixture = {
  left: readonly Evidence[];
  right: readonly Evidence[];
  pairs: readonly (readonly [left: number, right: number, overlap: number, similarity: number])[];
};

const TRANSITIONS: readonly TransitionFixture[] = [
  {
    left: [
      [2, 0, CHANGE.split],
      [0, NO_ROW, CHANGE.moved],
      [NO_ROW, NO_ROW, CHANGE.removed],
      [4, 3, CHANGE.reshaped]
    ],
    right: [
      [1, NO_ROW, CHANGE.moved],
      [NO_ROW, 0, CHANGE.split],
      [0, 0, CHANGE.split],
      [NO_ROW, NO_ROW, CHANGE.added],
      [3, 3, CHANGE.reshaped]
    ],
    pairs: [
      [0, 1, 0.5, 0.625],
      [0, 2, 0.375, 0.75],
      [0, 4, 0.125, 0.25],
      [1, 0, 0, 0.75],
      [2, 0, 0, 0.125],
      [3, 4, 0.5, 0.875]
    ]
  },
  {
    left: [
      [NO_ROW, 0, CHANGE.merged],
      [0, 0, CHANGE.merged],
      [1, 2, CHANGE.unchanged],
      [NO_ROW, NO_ROW, CHANGE.removed],
      [2, 4, CHANGE.unchanged]
    ],
    right: [
      [1, 0, CHANGE.merged],
      [2, 2, CHANGE.unchanged],
      [4, 4, CHANGE.unchanged]
    ],
    pairs: [
      [0, 0, 0.25, 0.5],
      [1, 0, 0.625, 0.75],
      [2, 1, 1, 0.875],
      [4, 2, 1, 0.875]
    ]
  },
  {
    left: [
      [0, 0, CHANGE.reshaped],
      [NO_ROW, 0, CHANGE.reshaped],
      [2, 2, CHANGE.unchanged]
    ],
    right: [
      [0, 0, CHANGE.reshaped],
      [NO_ROW, 0, CHANGE.reshaped],
      [2, 2, CHANGE.unchanged]
    ],
    pairs: [
      [0, 0, 0.5, 0.875],
      [0, 1, 0.375, 0.625],
      [1, 0, 0.25, 0.75],
      // Inside the same component by transitivity, but below the group IoU threshold.
      [1, 1, 0.234375, 0.375],
      [2, 2, 1, 1]
    ]
  }
];

export function createLineageOutput(
  observations: number,
  capacity: number,
  view: LineageTestView
): GPUObjectLineageOutput {
  return {
    objectIds: view('objectIds', 'uint32', observations),
    history: {
      objectIds: view('history-objectIds', 'uint32', observations),
      observationRows: view('history-observationRows', 'uint32', observations),
      epochs: view('history-epochs', 'uint32', observations),
      geometryMetrics: view('history-geometryMetrics', 'float32x2', observations),
      validity: view('history-validity', 'uint32', observations)
    },
    events: {
      epochs: view('events-epochs', 'uint32', capacity),
      eventTypes: view('events-eventTypes', 'uint32', capacity),
      sourceObservationRows: view('events-sourceObservationRows', 'uint32', capacity),
      destinationObservationRows: view('events-destinationObservationRows', 'uint32', capacity),
      confidence: view('events-confidence', 'float32', capacity)
    },
    status: {
      count: view('count', 'uint32', 1),
      requiredCount: view('requiredCount', 'uint32', 1),
      overflow: view('overflow', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      invalidCount: view('invalidCount', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      inputIncomplete: view('inputIncomplete', 'uint32', 1)
    }
  };
}

export function createEpochs(epochs: ReferenceMetrics, input: LineageTestInput) {
  return epochs.map((rows, epoch) => ({
    areas: input(
      `epoch-${epoch}-areas`,
      'float32',
      rows.length,
      Float32Array.from(rows, row => row[0])
    ),
    lengths: input(
      `epoch-${epoch}-lengths`,
      'float32',
      rows.length,
      Float32Array.from(rows, row => row[1])
    )
  }));
}

export function createLineageProps(
  input: LineageTestInput,
  output: LineageTestView,
  capacity = 24
): GPUObjectLineageProps {
  const transitions: GPUObjectLineageTransition[] = TRANSITIONS.map(
    ({left, right, pairs}, index) => {
      const name = `transition-${index}`;
      const unsigned = (suffix: string, values: readonly number[]) =>
        input(`${name}-${suffix}`, 'uint32', values.length, Uint32Array.from(values));
      const features = (side: string, rows: readonly Evidence[]) => ({
        matchRows: unsigned(
          `${side}-matchRows`,
          rows.map(row => row[0])
        ),
        componentRows: unsigned(
          `${side}-componentRows`,
          rows.map(row => row[1])
        ),
        changeClasses: unsigned(
          `${side}-changeClasses`,
          rows.map(row => row[2])
        ),
        validity: unsigned(
          `${side}-validity`,
          rows.map(() => 1)
        )
      });
      // The trailing row is intentionally malformed and outside the live pair prefix.
      const parameters = getGPUFeatureConflationParameterValues(
        index === 2 ? {minimumGroupIoU: 0.25} : {}
      );
      return {
        parameters: input(`${name}-parameters`, 'float32', parameters.length, parameters),
        conflation: {
          leftRows: unsigned('leftRows', [...pairs.map(pair => pair[0]), NO_ROW]),
          rightRows: unsigned('rightRows', [...pairs.map(pair => pair[1]), NO_ROW]),
          scores: input(
            `${name}-scores`,
            'float32x3',
            pairs.length + 1,
            Float32Array.from([...pairs.flatMap(pair => [pair[2], 1, pair[3]]), NaN, NaN, NaN])
          ),
          left: features('left', left),
          right: features('right', right),
          status: {
            count: unsigned('count', [pairs.length]),
            requiredCount: unsigned('requiredCount', [pairs.length]),
            overflow: unsigned('overflow', [0]),
            complete: unsigned('complete', [1]),
            approximation: unsigned('approximation', [Number(index === 1)])
          }
        }
      };
    }
  );
  return {
    epochs: createEpochs(METRICS, input),
    transitions,
    output: createLineageOutput(METRICS.flat().length, capacity, output)
  };
}
