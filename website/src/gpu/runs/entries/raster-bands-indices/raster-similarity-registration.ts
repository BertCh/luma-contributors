// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterSimilarityRegistration,
  type GPURasterSimilarityRegistrationTile,
  getGPURasterSimilarityRegistrationParameterValues,
  makeGPURasterBand,
  makeGPURasterMetadata,
  SIMILARITY_REGISTRATION_PARAMETER_COUNT
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {parameters} from './raster-similarity-registration.parameters';

const SIZE = 128;
const CELL_COUNT = SIZE ** 2;
const CENTER = (SIZE - 1) / 2;
const TILES: readonly GPURasterSimilarityRegistrationTile[] = [
  {id: 'Stable', column: 72, row: 24, width: 32, height: 32},
  {id: 'Shifted', column: 40, row: 48, width: 32, height: 32},
  {id: 'Changed intensity', column: 72, row: 80, width: 32, height: 32}
];

// First 32 synthetic landmarks from the headless rotation/scale fixture, rounded to 0.001.
const LANDMARKS = [
  [26.234, 34.195, 3.186, 3.295, 2.99],
  [18.743, 31.158, 1.471, 3.053, 0.417],
  [-14.161, -3.186, 1.749, 3.543, 1.591],
  [-15.21, 11.564, 1.155, 1.147, 2.194],
  [27.097, -11.48, 1.597, 1.842, -2.888],
  [22.439, 31.845, 2.805, 0.98, -0.289],
  [36.199, -33.144, 2.779, 2.339, 1.76],
  [13.573, -11.467, 1.844, 1.525, -2.278],
  [24.24, 0.356, 3.384, 2.619, -2.938],
  [9.933, -13.662, 1.9, 1.028, 2.297],
  [9.587, -6.856, 3.48, 2.927, -0.75],
  [-13.224, -16.756, 1.784, 3.528, -2.26],
  [-36.557, -34.891, 3.102, 3.45, -2.681],
  [-6.706, -29.709, 2.116, 3.581, -1.637],
  [19.053, 17.989, 1.989, 1.721, 0.298],
  [32.597, -33.337, 1.682, 2.502, 2.96],
  [-24.23, 31.323, 0.955, 1.283, -2.957],
  [17.914, 0.269, 2.249, 3.461, 2.462],
  [12.488, 34.846, 2.857, 3.176, -1.281],
  [-23.76, -32.541, 2.437, 2.877, 0.805],
  [20.008, 3.156, 3.021, 2.233, -0.299],
  [-8.17, -5.801, 3.478, 2.583, -2.529],
  [35.446, 25.641, 3.443, 1.428, 0.829],
  [-21.896, 26.646, 0.919, 3.565, 0.75],
  [5.218, 6.475, 3.556, 3.502, -1.954],
  [-16.123, 11.694, 2.907, 3.11, -0.483],
  [31.375, 30.561, 3.624, 3.082, -2.614],
  [22.574, -12.886, 1.578, 1.926, -0.922],
  [-1.135, 4.257, 3.209, 3.492, -0.923],
  [3.905, 20.264, 2.731, 2.022, -2.579],
  [34.242, -2.546, 1.494, 2.869, 0.381],
  [27.786, 14.543, 1.278, 2.157, 0.848]
];

function sampleBilinear(values: Float32Array, column: number, row: number): number {
  const left = Math.floor(column);
  const top = Math.floor(row);
  const horizontal = column - left;
  const vertical = row - top;
  const read = (sampleColumn: number, sampleRow: number) =>
    sampleColumn >= 0 && sampleColumn < SIZE && sampleRow >= 0 && sampleRow < SIZE
      ? values[sampleRow * SIZE + sampleColumn]
      : 0;
  return (
    (1 - vertical) * ((1 - horizontal) * read(left, top) + horizontal * read(left + 1, top)) +
    vertical * ((1 - horizontal) * read(left, top + 1) + horizontal * read(left + 1, top + 1))
  );
}

/** Draw a supplied forward similarity by sampling its inverse. Coordinates are row-down pixels. */
function resample(
  values: Float32Array,
  scale: number,
  radians: number,
  translationColumn: number,
  translationRow: number
): Float32Array {
  const cosine = Math.cos(radians) / scale;
  const sine = Math.sin(radians) / scale;
  return Float32Array.from(values, (_, index) => {
    const column = (index % SIZE) - CENTER - translationColumn;
    const row = Math.floor(index / SIZE) - CENTER - translationRow;
    return sampleBilinear(
      values,
      CENTER + cosine * column + sine * row,
      CENTER - sine * column + cosine * row
    );
  });
}

function joinImages(left: Float32Array, right: Float32Array): Float32Array {
  const pair = new Float32Array(2 * CELL_COUNT);
  for (let row = 0; row < SIZE; row++) {
    pair.set(left.subarray(row * SIZE, (row + 1) * SIZE), 2 * row * SIZE);
    pair.set(right.subarray(row * SIZE, (row + 1) * SIZE), (2 * row + 1) * SIZE);
  }
  return pair;
}

function tileBounds(tile: GPURasterSimilarityRegistrationTile, width: number) {
  const point = (column: number, row: number): [number, number] => [
    (width / 2) * (1 + column / SIZE),
    1 - row / SIZE
  ];
  return {
    minimum: point(tile.column, tile.row + tile.height),
    maximum: point(tile.column + tile.width, tile.row),
    center: point(tile.column + tile.width / 2, tile.row + tile.height / 2)
  };
}

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic landmarks rotate 17° and grow 1.25×. Tile colors show residual error after alignment.',
  createInputs({world}) {
    const reference = Float32Array.from({length: CELL_COUNT}, (_, index) => {
      const sampleColumn = (index % SIZE) - CENTER;
      const sampleRow = Math.floor(index / SIZE) - CENTER;
      return LANDMARKS.reduce((value, [column, row, spreadColumn, spreadRow, amplitude]) => {
        const deltaRow = sampleRow - row;
        const deltaColumn = sampleColumn - column + 0.25 * deltaRow;
        return (
          value +
          amplitude * Math.exp(-((deltaColumn / spreadColumn) ** 2) - (deltaRow / spreadRow) ** 2)
        );
      }, 0);
    });
    const latent = reference.slice();
    for (const tile of [TILES[1], TILES[2]]) {
      for (let row = tile.row; row < tile.row + tile.height; row++) {
        for (let column = tile.column; column < tile.column + tile.width; column++) {
          const index = row * SIZE + column;
          latent[index] =
            tile === TILES[1] ? reference[(row - 2) * SIZE + column + 2] : reference[index] + 0.42;
        }
      }
    }
    const moving = resample(latent, 1.25, (17 * Math.PI) / 180, -3, 2);
    const bounds = TILES.map(tile => tileBounds(tile, world.width));
    return {reference, moving, bounds};
  },
  build(builder, {reference, moving, bounds}) {
    const grid = makeGPURasterMetadata({width: SIZE, height: SIZE});
    const referenceBand = builder.upload('reference', 'float32', reference);
    const movingBand = builder.upload('moving', 'float32', moving);
    const settings = builder.allocate(
      'parameters',
      'float32',
      SIMILARITY_REGISTRATION_PARAMETER_COUNT
    );
    const transform = builder.allocate('transform', 'float32x4', 1);
    const confidence = builder.allocate('confidence', 'float32', 1);
    const displacement = builder.allocate('tile-displacement', 'float32x2', TILES.length);
    const residualError = builder.allocate('tile-residual-error', 'float32', TILES.length);
    const tileConfidence = builder.allocate('tile-confidence', 'float32', TILES.length);
    const overlap = builder.allocate('tile-overlap', 'uint32', TILES.length);
    const centers = builder.upload(
      'tile-centers',
      'float32x2',
      Float32Array.from(bounds.flatMap(tile => tile.center))
    );
    const images = builder.upload('moving-and-reference', 'float32', joinImages(moving, reference));
    builder.graph.add(
      new GPURasterSimilarityRegistration({
        grid,
        reference: makeGPURasterBand(referenceBand.view, grid, {id: 'reference'}),
        moving: makeGPURasterBand(movingBand.view, grid, {id: 'moving'}),
        tiles: TILES,
        parameters: settings.view,
        output: {
          transform: transform.view,
          affine: builder.allocate('affine', 'float32', 6).view,
          confidence: confidence.view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          tiles: {
            displacement: displacement.view,
            confidence: tileConfidence.view,
            overlap: overlap.view,
            residualError: residualError.view,
            validity: builder.allocate('tile-validity', 'uint32', TILES.length).view
          },
          status: {
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        images,
        centers,
        transform,
        confidence,
        displacement,
        tileConfidence,
        overlap,
        residualError
      },
      update: current => settings.write(getGPURasterSimilarityRegistrationParameterValues(current))
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.transform.buffer.readAsync();
    const [scale, radians, column, row] = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
    if (!(scale > 0)) return null;
    const aligned = resample(inputs.moving, scale, radians, column, row);
    return upload('aligned-display', 'float32', joinImages(inputs.moving, aligned));
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a tile',
    rest: [0.5, 0.05],
    resolve(pointer, {inputs, outputs, peek, world}) {
      const transform = peek(outputs.transform);
      const peak = peek(outputs.confidence)?.[0];
      const displacement = peek(outputs.displacement);
      const residual = peek(outputs.residualError);
      const confidence = peek(outputs.tileConfidence);
      const overlap = peek(outputs.overlap);
      const global = !transform
        ? 'Estimating alignment'
        : peak === undefined || !Number.isFinite(peak)
          ? 'Global fit unresolved'
          : `Scale ${transform[0].toFixed(2)}× · ${((transform[1] * 180) / Math.PI).toFixed(1)}° · shift (${transform[2].toFixed(1)}, ${transform[3].toFixed(1)}) px · peak ${peak.toFixed(2)}`;
      if (pointer.unitY < 0.11) return {readout: global, spotlight: null};
      const probeX = pointer.x < world.width / 2 ? pointer.x + world.width / 2 : pointer.x;
      let nearest = -1;
      let distance = Infinity;
      for (const [index, {center}] of inputs.bounds.entries()) {
        const separation = Math.hypot(
          (probeX - center[0]) / (world.width / 2),
          pointer.y - center[1]
        );
        if (separation < distance) {
          nearest = index;
          distance = separation;
        }
      }
      const {minimum, maximum, center} = inputs.bounds[nearest];
      const glyphs: RunGlyph[] = [{shape: 'box', minimum, maximum}];
      const label = TILES[nearest].id;
      if (!residual || !displacement || !confidence || !overlap) {
        return {glyphs, readout: `${label} · ${global}`};
      }
      if (!Number.isFinite(residual[nearest])) {
        return {
          glyphs,
          readout: `${label} · unresolved · ${overlap[nearest]} paired cells`
        };
      }
      const column = displacement[2 * nearest];
      const row = displacement[2 * nearest + 1];
      const showArrow = Math.hypot(column, row) >= 0.5;
      if (showArrow) {
        // Magnify the direction glyph so a subpixel shift remains visible on a catalog card.
        glyphs.push({
          shape: 'arrow',
          from: center,
          to: [center[0] + (column * world.width * 2) / SIZE, center[1] - (row * 4) / SIZE]
        });
      }
      return {
        glyphs,
        readout: `${label} · shift (${column.toFixed(1)}, ${row.toFixed(1)}) px${showArrow ? ' (arrow ×4)' : ''} · peak ${confidence[nearest].toFixed(2)} · residual ${residual[nearest].toFixed(2)}`
      };
    }
  },
  draw: ({world, outputs, extra}) => {
    const raster = {
      layer: 'raster',
      columns: SIZE * 2,
      rows: SIZE,
      ramp: 'grey',
      range: [-1.4, 1.4],
      smoothing: true
    } as const;
    return [
      {...raster, values: outputs.images, context: true},
      ...(extra
        ? [{...raster, values: extra, clip: {side: 'right' as const, x: world.width / 2}}]
        : []),
      {
        layer: 'dots',
        positions: outputs.centers,
        values: outputs.residualError,
        range: [0, 0.6],
        radius: 13
      },
      {
        layer: 'text',
        labels: [
          {text: 'Moving', at: [world.width / 4, 0.96], anchor: 'top', role: 'title'},
          {
            text: extra ? 'Globally aligned' : 'Reference',
            at: [(3 * world.width) / 4, 0.96],
            anchor: 'top',
            role: 'title'
          }
        ]
      }
    ];
  }
});
