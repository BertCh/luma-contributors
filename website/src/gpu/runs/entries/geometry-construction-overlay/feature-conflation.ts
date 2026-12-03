// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFeatureConflationParameterValues,
  GPUFeatureConflation,
  GPU_FEATURE_CONFLATION_CHANGE,
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {clamp} from '../../interaction';
import {legend, parameters} from './feature-conflation.parameters';
import {
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  type PolygonSet,
  uploadPolygonSet
} from './shared/polygons';

type Footprint = readonly [number, number, number, number];
type Point = [number, number];

// The headless change scene arranged as two views of one synthetic site.
const BASELINE: readonly Footprint[] = [
  [1, 4.25, 3, 6],
  [4.25, 4.25, 6.25, 6],
  [7.75, 4.25, 10.75, 6],
  [1, 1.25, 2.25, 3],
  [2.25, 1.25, 3.5, 3],
  [4.25, 2, 6.25, 3.25],
  [7.75, 1.25, 10.75, 2.5]
];
const REVISED: readonly Footprint[] = [
  BASELINE[0],
  [4.75, 4.25, 6.75, 6],
  [7.75, 4.25, 9.25, 6],
  [9.25, 4.25, 10.75, 6],
  [1, 1.25, 3.5, 3],
  [7.75, 1.25, 9.75, 3],
  [4.25, 0.5, 6.25, 1.5]
];
const MOVING_ROW = 1;
const REVISION_OFFSET = 12;
const SITE_WIDTH = 24;
const SITE_HEIGHT = 8;
const MOVING_CENTER: Point = [5.75, 5.125];
const CHANGE_NAMES = Object.fromEntries(
  Object.entries(GPU_FEATURE_CONFLATION_CHANGE).map(([name, code]) => [code, name])
);
const CHANGE_COLORS = legend.map(({color}) => {
  const rgb = Number.parseInt(color.slice(1), 16);
  return [(rgb >> 16) / 255, ((rgb >> 8) & 255) / 255, (rgb & 255) / 255] as const;
});

function packFootprints(footprints: readonly Footprint[]): PolygonSet {
  const polygons = new PolygonBuilder();
  for (const [west, south, east, north] of footprints) {
    polygons.addFeature([
      [
        [west, south],
        [east, south],
        [east, north],
        [west, north]
      ]
    ]);
  }
  return polygons.build();
}

function placeOnCanvas(set: PolygonSet, offset: number, scale: Point): PolygonSet {
  const positions = set.positions.map((coordinate, index) =>
    index % 2 === 0 ? (coordinate + offset) * scale[0] : coordinate * scale[1]
  );
  return {...set, positions};
}

function addFootprintLayer(builder: RunBuilder, name: string, set: PolygonSet) {
  const indices = new Uint32Array(set.featureCount * 6);
  for (let row = 0; row < set.featureCount; row++) {
    const vertex = row * 4;
    indices.set([vertex, vertex + 1, vertex + 2, vertex, vertex + 2, vertex + 3], row * 6);
  }
  const uint = (field: string) => builder.allocate(`${name}-${field}`, 'uint32', set.featureCount);
  const changeClasses = uint('change-classes');
  return {
    output: {
      matchRows: uint('match-rows').view,
      componentRows: uint('component-rows').view,
      changeClasses: changeClasses.view,
      validity: uint('validity').view
    },
    color: changeClasses,
    positions: builder.upload(`${name}-display-positions`, 'float32x2', set.positions),
    outlines: builder.upload(`${name}-outlines`, 'float32x4', createRingSegments(set)),
    indices: builder.upload(`${name}-indices`, 'uint32', indices),
    owners: builder.upload(
      `${name}-owners`,
      'uint32',
      Uint32Array.from({length: set.featureCount * 2}, (_, triangle) => Math.floor(triangle / 2))
    ),
    triangleCount: set.featureCount * 2
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Colors show GPU change classes for the same synthetic site, before and after revision.',
  createInputs: ({world}) => ({
    left: packFootprints(BASELINE),
    right: packFootprints(REVISED),
    scale: [world.width / SITE_WIDTH, world.height / SITE_HEIGHT] as Point,
    shift: [0, 0] as Point
  }),
  build(builder, inputs) {
    const left = uploadPolygonSet(builder, 'baseline', inputs.left);
    const right = uploadPolygonSet(builder, 'revised', inputs.right);
    const baseline = addFootprintLayer(
      builder,
      'baseline',
      placeOnCanvas(inputs.left, 0, inputs.scale)
    );
    const revised = addFootprintLayer(
      builder,
      'revised',
      placeOnCanvas(inputs.right, REVISION_OFFSET, inputs.scale)
    );
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
    );
    const capacity = inputs.left.featureCount * inputs.right.featureCount;
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const movedPositions = inputs.right.positions.slice();
    builder.graph.add(
      new GPUFeatureConflation({
        left: getPolygonPort(left),
        right: getPolygonPort(right),
        parameters: settings.view,
        maximumVerticesPerFeature: 4,
        maximumIterations: 8,
        output: {
          leftRows: builder.allocate('left-rows', 'uint32', capacity).view,
          rightRows: builder.allocate('right-rows', 'uint32', capacity).view,
          scores: builder.allocate('scores', 'float32x3', capacity).view,
          distances: builder.allocate('distances', 'float32x4', capacity).view,
          left: baseline.output,
          right: revised.output,
          status: {
            count: status('count'),
            requiredCount: status('required-count'),
            overflow: status('overflow'),
            invalidCount: status('invalid-count'),
            unresolvedCount: status('unresolved-count'),
            complete: status('complete'),
            approximation: status('approximation'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {baseline, revised},
      update({minimumMatchScore, minimumGroupIoU}) {
        settings.write(
          getGPUFeatureConflationParameterValues({
            searchDistance: 0.25,
            minimumMatchScore,
            minimumGroupIoU
          })
        );
        for (let component = MOVING_ROW * 8; component < (MOVING_ROW + 1) * 8; component++) {
          movedPositions[component] =
            inputs.right.positions[component] + inputs.shift[component % 2];
        }
        right.positions.write(movedPositions);
        const display = placeOnCanvas(
          {...inputs.right, positions: movedPositions},
          REVISION_OFFSET,
          inputs.scale
        );
        revised.positions.write(display.positions);
        revised.outlines.write(createRingSegments(display));
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move revised building',
    rest: [(REVISION_OFFSET + MOVING_CENTER[0]) / SITE_WIDTH, 1 - MOVING_CENTER[1] / SITE_HEIGHT],
    resolve(pointer, {inputs, outputs, peek}) {
      const shift: Point = [
        clamp(pointer.unitX * SITE_WIDTH - REVISION_OFFSET - MOVING_CENTER[0], -2.75, 2.75),
        clamp((1 - pointer.unitY) * SITE_HEIGHT - MOVING_CENTER[1], -2.5, 1.25)
      ];
      const rerun = shift[0] !== inputs.shift[0] || shift[1] !== inputs.shift[1];
      inputs.shift = shift;
      const classes = peek(outputs.revised.color);
      const change = classes ? CHANGE_NAMES[classes[MOVING_ROW]] : undefined;
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: [
              (REVISION_OFFSET + MOVING_CENTER[0] + shift[0]) * inputs.scale[0],
              (MOVING_CENTER[1] + shift[1]) * inputs.scale[1]
            ]
          }
        ],
        readout: `Revised building · ${change ?? 'checking'}`
      };
    }
  },
  draw: ({outputs}) => [
    ...[outputs.baseline, outputs.revised].flatMap(side => [
      {layer: 'lines' as const, context: true, segments: side.outlines, radius: 1.2},
      {
        layer: 'polygons' as const,
        positions: side.positions,
        indices: side.indices,
        owners: side.owners,
        values: side.color,
        triangleCount: side.triangleCount,
        range: [0, GPU_FEATURE_CONFLATION_CHANGE.merged] as const,
        categories: CHANGE_COLORS
      }
    ]),
    {
      layer: 'text',
      context: true,
      labels: [
        {text: 'Baseline', at: [0.25, 0.13], space: 'canvas', role: 'title'},
        {text: 'Revised', at: [0.75, 0.13], space: 'canvas', role: 'title'}
      ]
    }
  ]
});
