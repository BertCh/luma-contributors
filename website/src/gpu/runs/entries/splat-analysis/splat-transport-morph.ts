// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatOrthomosaic,
  GPUSplatTransportMorph,
  getGPUSplatTransportMorphParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatFrame, allocateSplatStatus, getSplatImageSize} from './_lib/graph';
import {parameters} from './splat-transport-morph.parameters';

type Splat = {
  centre: [number, number, number];
  scales: [number, number, number];
  angle: number;
  color: [number, number, number, number];
  opacity: number;
};

// The rectangular headless fixture has two source and three destination rows. Spread them
// vertically and vary the axes so the paths and changing Gaussian footprints read from above.
const SOURCE: Splat[] = [
  {
    centre: [-2.4, -1, 0],
    scales: [0.72, 0.27, 0.3],
    angle: 0.4,
    color: [0.02, 0.28, 0.95, 1],
    opacity: 0.85
  },
  {
    centre: [-0.6, 1.15, 0],
    scales: [0.65, 0.3, 0.3],
    angle: -0.4,
    color: [0.01, 0.66, 0.74, 1],
    opacity: 0.9
  }
];
const DESTINATION: Splat[] = [
  {
    centre: [0.7, -1.4, 0],
    scales: [0.73, 0.29, 0.35],
    angle: -0.7,
    color: [0.93, 0.12, 0.03, 1],
    opacity: 0.95
  },
  {
    centre: [1.6, 0.1, 0],
    scales: [0.51, 0.32, 0.35],
    angle: 0.9,
    color: [0.89, 0.31, 0.04, 1],
    opacity: 0.85
  },
  {
    centre: [2.4, 1.25, 0],
    scales: [0.65, 0.24, 0.35],
    angle: 0.65,
    color: [0.92, 0.55, 0.07, 1],
    opacity: 0.9
  }
];

function uploadScene(builder: RunBuilder, id: string, rows: Splat[]) {
  return {
    positions: builder.upload(
      `${id}-positions`,
      'float32x3',
      Float32Array.from(rows.flatMap(row => row.centre))
    ).view,
    scales: builder.upload(
      `${id}-scales`,
      'float32x3',
      Float32Array.from(rows.flatMap(row => row.scales))
    ).view,
    rotations: builder.upload(
      `${id}-rotations`,
      'float32x4',
      Float32Array.from(rows.flatMap(({angle}) => [Math.cos(angle / 2), 0, 0, Math.sin(angle / 2)]))
    ).view,
    colors: builder.upload(
      `${id}-colors`,
      'float32x4',
      Float32Array.from(rows.flatMap(row => row.color))
    ).view,
    opacities: builder.upload(
      `${id}-opacities`,
      'float32',
      Float32Array.from(rows, row => row.opacity)
    ).view
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Two synthetic blue splats morph into three orange splats. Dots mark the input centres.',
  createInputs({aspect, world}) {
    const {width, height} = getSplatImageSize(aspect, 96);
    const cellSize = Math.max(9 / width, 6 / height);
    const grid = {
      width,
      height,
      cellSize,
      westEdge: (-width * cellSize) / 2,
      northEdge: (height * cellSize) / 2
    };
    const displayCentres = (rows: Splat[]) =>
      Float32Array.from(
        rows.flatMap(({centre: [east, north]}) => [
          (world.width * (east - grid.westEdge)) / (grid.width * cellSize),
          world.height * (0.5 + north / (grid.height * cellSize))
        ])
      );
    return {
      grid,
      sourceCentres: displayCentres(SOURCE),
      destinationCentres: displayCentres(DESTINATION)
    };
  },
  build(builder, inputs) {
    const {grid} = inputs;
    const pairCount = SOURCE.length * DESTINATION.length;
    const source = uploadScene(builder, 'source', SOURCE);
    const destination = uploadScene(builder, 'destination', DESTINATION);
    const settings = builder.upload(
      'morph-settings',
      'float32',
      getGPUSplatTransportMorphParameterValues()
    );
    const scene = {
      positions: builder.allocate('morph-positions', 'float32x3', pairCount).view,
      scales: builder.allocate('morph-scales', 'float32x3', pairCount).view,
      rotations: builder.allocate('morph-rotations', 'float32x4', pairCount).view,
      opacities: builder.allocate('morph-opacities', 'float32', pairCount).view,
      colors: builder.allocate('morph-colors', 'float32x4', pairCount).view,
      mask: builder.allocate('morph-validity', 'uint32', pairCount).view
    };
    const status = allocateSplatStatus(builder, 'morph', [
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'invalidCount',
      'unresolvedCount',
      'complete',
      'approximation'
    ]);
    builder.graph.add(
      new GPUSplatTransportMorph({
        source,
        destination,
        search: 'exhaustive',
        parameters: settings.view,
        output: {
          positions: scene.positions,
          scales: scene.scales,
          rotations: scene.rotations,
          opacities: scene.opacities,
          colors: scene.colors,
          validity: scene.mask,
          transportMass: builder.allocate('morph-mass', 'float32', pairCount).view,
          sourceRows: builder.allocate('morph-source-rows', 'uint32', pairCount).view,
          destinationRows: builder.allocate('morph-destination-rows', 'uint32', pairCount).view,
          barycentricPositions: builder.allocate('morph-barycentres', 'float32x3', SOURCE.length)
            .view,
          maximumMarginalError: builder.allocate('morph-marginal-error', 'float32', 1).view,
          status: status.views
        }
      })
    );
    const {tileCount} = getSplatTileLayout(grid.width, grid.height, 8);
    const frame = addSplatFrame(builder, {
      id: 'morph-frame',
      scene,
      cameraKind: 'orthographic',
      ...grid,
      pairsPerRow: tileCount
    });
    frame.writeCamera(getSplatNadirCamera(grid, {topElevation: 2, bottomElevation: -2}));
    const image = builder.allocate('morph-image', 'float32x4', grid.width * grid.height);
    builder.graph.add(
      new GPUSplatOrthomosaic({
        frame: frame.port,
        scene,
        premultiplied: true,
        output: {
          colors: image.view,
          validity: builder.allocate('morph-image-validity', 'uint32', image.length).view,
          status: allocateSplatStatus(builder, 'morph-image', ['candidateOverflow']).views
        }
      })
    );
    return {
      outputs: {
        image,
        sourceCentres: builder.upload('source-centres', 'float32x2', inputs.sourceCentres),
        destinationCentres: builder.upload(
          'destination-centres',
          'float32x2',
          inputs.destinationCentres
        )
      },
      update: ({t, epsilon}) =>
        settings.write(getGPUSplatTransportMorphParameterValues({t, epsilon}))
    };
  },
  interaction: bindAxes(parameters, {kind: 'time', hint: 'scrub the morph', x: 't'}),
  draw: ({inputs: {grid}, outputs}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.sourceCentres,
      radius: 4,
      color: [0.12, 0.5, 0.95, 1]
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.destinationCentres,
      radius: 4,
      color: [0.95, 0.45, 0.18, 1]
    },
    {layer: 'image', colors: outputs.image, columns: grid.width, rows: grid.height, smoothing: true}
  ]
});
