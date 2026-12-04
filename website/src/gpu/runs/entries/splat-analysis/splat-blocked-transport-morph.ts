// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatBlockedTransportMorph,
  GPUSplatOrthomosaic,
  getGPUSplatTransportMorphParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  type GPUSplatTransportBlock
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatFrame, allocateSplatStatus, getSplatImageSize} from './_lib/graph';
import {parameters} from './splat-blocked-transport-morph.parameters';

type Splat = {
  position: [number, number, number];
  scales: [number, number, number];
  angle: number;
  color: [number, number, number, number];
};

type Grid = {width: number; height: number; cellSize: number; westEdge: number; northEdge: number};
type Inputs = {grid: Grid; sourceCentres: Float32Array; destinationCentres: Float32Array};
type Outputs = {
  image: RunBuffer<'float32x4'>;
  sourceCentres: RunBuffer<'float32x2'>;
  destinationCentres: RunBuffer<'float32x2'>;
  matchedMass: RunBuffer<'float32'>;
};

// Keep the headless fixture's 9×10 and 2×3 rectangles and its two one-sided blocks.
// Separate the rectangles by height and give the endpoints different shapes and colours.
const BLOCKS: readonly GPUSplatTransportBlock[] = [
  {sourceCount: 9, destinationCount: 10},
  {sourceCount: 2, destinationCount: 3},
  {sourceCount: 1, destinationCount: 0},
  {sourceCount: 0, destinationCount: 2}
];
const PAIR_COUNT = BLOCKS.reduce(
  (total, {sourceCount, destinationCount}) => total + sourceCount * destinationCount,
  0
);

const SOURCE: Splat[] = [
  ...Array.from(
    {length: 9},
    (_, row): Splat => ({
      position: [-3.2 + (row % 3) * 0.65, 0.55 + Math.floor(row / 3) * 0.65, 0],
      scales: [0.44, 0.2, 0.28],
      angle: -0.55 + row * 0.13,
      color: [0.025, 0.34, 0.95, 1]
    })
  ),
  {position: [-3.15, -1.4, 0], scales: [0.65, 0.23, 0.3], angle: 0.55, color: [0.02, 0.6, 0.73, 1]},
  {position: [-1.65, -0.9, 0], scales: [0.59, 0.27, 0.3], angle: -0.4, color: [0.02, 0.6, 0.73, 1]},
  {position: [-3.5, -2.1, 0], scales: [0.38, 0.22, 0.3], angle: 0, color: [0.025, 0.34, 0.95, 1]}
];
const DESTINATION: Splat[] = [
  ...Array.from(
    {length: 10},
    (_, row): Splat => ({
      position: [1.45 + (row % 4) * 0.73, 0.35 + Math.floor(row / 4) * 0.73 + (row % 2) * 0.3, 0],
      scales: [0.36 + (row % 3) * 0.11, 0.22, 0.28],
      angle: 0.85 - row * 0.14,
      color: [0.97, 0.17, 0.06, 1]
    })
  ),
  {position: [1.3, -1.45, 0], scales: [0.49, 0.24, 0.3], angle: -0.6, color: [0.97, 0.52, 0.05, 1]},
  {position: [2.35, -0.88, 0], scales: [0.56, 0.28, 0.3], angle: 0.4, color: [0.97, 0.52, 0.05, 1]},
  {position: [3.4, -1.4, 0], scales: [0.57, 0.22, 0.3], angle: -0.15, color: [0.97, 0.52, 0.05, 1]},
  {position: [2.7, -2.1, 0], scales: [0.38, 0.22, 0.3], angle: 0, color: [0.97, 0.17, 0.06, 1]},
  {position: [3.5, -2.1, 0], scales: [0.38, 0.22, 0.3], angle: 0, color: [0.97, 0.17, 0.06, 1]}
];

function uploadScene(builder: RunBuilder, id: string, rows: Splat[]) {
  return {
    positions: builder.upload(
      `${id}-positions`,
      'float32x3',
      Float32Array.from(rows.flatMap(row => row.position))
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
    opacities: builder.upload(`${id}-opacities`, 'float32', new Float32Array(rows.length).fill(0.9))
      .view,
    colors: builder.upload(
      `${id}-colors`,
      'float32x4',
      Float32Array.from(rows.flatMap(row => row.color))
    ).view
  };
}

export default defineOperationRun<Inputs, Outputs>({
  parameters,
  caption:
    'Two synthetic groups morph from blue to orange. Isolated input dots have no partner block.',
  createInputs({aspect, world}) {
    const {width, height} = getSplatImageSize(aspect, 80);
    const cellSize = Math.max(9 / width, 5.6 / height);
    const grid = {
      width,
      height,
      cellSize,
      westEdge: (-width * cellSize) / 2,
      northEdge: (height * cellSize) / 2
    };
    const displayCentres = (rows: Splat[]) =>
      Float32Array.from(
        rows.flatMap(({position: [east, north]}) => [
          world.width * (0.5 + east / (width * cellSize)),
          world.height * (0.5 + north / (height * cellSize))
        ])
      );
    return {
      grid,
      sourceCentres: displayCentres(SOURCE),
      destinationCentres: displayCentres(DESTINATION)
    };
  },
  build(builder, {grid, sourceCentres, destinationCentres}, {t, epsilon}) {
    const source = uploadScene(builder, 'source', SOURCE);
    const destination = uploadScene(builder, 'destination', DESTINATION);
    const settings = builder.upload(
      'morph-settings',
      'float32',
      getGPUSplatTransportMorphParameterValues({t, epsilon})
    );
    const scene = {
      positions: builder.allocate('morph-positions', 'float32x3', PAIR_COUNT).view,
      scales: builder.allocate('morph-scales', 'float32x3', PAIR_COUNT).view,
      rotations: builder.allocate('morph-rotations', 'float32x4', PAIR_COUNT).view,
      opacities: builder.allocate('morph-opacities', 'float32', PAIR_COUNT).view,
      colors: builder.allocate('morph-colors', 'float32x4', PAIR_COUNT).view,
      mask: builder.allocate('morph-validity', 'uint32', PAIR_COUNT).view
    };
    const matchedMass = builder.allocate('matched-mass', 'float32', BLOCKS.length);
    builder.graph.add(
      new GPUSplatBlockedTransportMorph({
        source,
        destination,
        blocks: BLOCKS,
        search: 'exhaustive',
        parameters: settings.view,
        output: {
          positions: scene.positions,
          scales: scene.scales,
          rotations: scene.rotations,
          opacities: scene.opacities,
          colors: scene.colors,
          validity: scene.mask,
          transportMass: builder.allocate('transport-mass', 'float32', PAIR_COUNT).view,
          sourceRows: builder.allocate('source-rows', 'uint32', PAIR_COUNT).view,
          destinationRows: builder.allocate('destination-rows', 'uint32', PAIR_COUNT).view,
          barycentricPositions: builder.allocate('barycentres', 'float32x3', SOURCE.length).view,
          blockDiagnostics: {
            sourceMass: builder.allocate('source-mass', 'float32', BLOCKS.length).view,
            destinationMass: builder.allocate('destination-mass', 'float32', BLOCKS.length).view,
            matchedMass: matchedMass.view,
            sourceUnmatchedMass: builder.allocate('source-unmatched-mass', 'float32', BLOCKS.length)
              .view,
            destinationUnmatchedMass: builder.allocate(
              'destination-unmatched-mass',
              'float32',
              BLOCKS.length
            ).view,
            maximumMarginalError: builder.allocate(
              'maximum-marginal-error',
              'float32',
              BLOCKS.length
            ).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', BLOCKS.length).view,
            converged: builder.allocate('converged', 'uint32', BLOCKS.length).view,
            iterationLimitReached: builder.allocate(
              'iteration-limit-reached',
              'uint32',
              BLOCKS.length
            ).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', BLOCKS.length).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', BLOCKS.length).view,
            complete: builder.allocate('complete', 'uint32', BLOCKS.length).view,
            approximation: builder.allocate('approximation', 'uint32', BLOCKS.length).view
          }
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
        matchedMass,
        sourceCentres: builder.upload('source-centres', 'float32x2', sourceCentres),
        destinationCentres: builder.upload('destination-centres', 'float32x2', destinationCentres)
      },
      update: ({t, epsilon}) =>
        settings.write(getGPUSplatTransportMorphParameterValues({t, epsilon}))
    };
  },
  interaction: bindAxes<Inputs, Outputs>(parameters, {
    kind: 'pad',
    hint: 'scrub the morph',
    x: 't',
    y: {parameter: 'epsilon', scale: 'logarithmic'},
    decorate(values, pointer, {outputs, peek}) {
      const matchedMass = peek(outputs.matchedMass);
      const matched = matchedMass?.reduce((total, mass) => total + mass, 0);
      const matchedLabel = matched === undefined ? '' : ` · ${Math.round(100 * matched)}% matched`;
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `t ${values.t.toFixed(2)} · ε ${values.epsilon}${matchedLabel}`
      };
    }
  }),
  draw: ({inputs: {grid}, outputs}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.sourceCentres,
      radius: 3,
      color: [0.12, 0.5, 0.95, 1]
    },
    {
      layer: 'dots',
      context: true,
      positions: outputs.destinationCentres,
      radius: 3,
      color: [0.95, 0.45, 0.18, 1]
    },
    {layer: 'image', colors: outputs.image, columns: grid.width, rows: grid.height, smoothing: true}
  ]
});
