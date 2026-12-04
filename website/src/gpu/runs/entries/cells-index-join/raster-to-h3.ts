// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterToH3,
  getGPURasterCellExchangeParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {findPolygonAt, type PickPoint} from '../../pick';
import {parameters} from './raster-to-h3.parameters';

const PROJECTED_ORIGIN = [-13578348.062073287, 4487416.15390408] as const;
const CRS = 'EPSG:3857';
const BOUNDS = [-34000, -29000, 34000, 26000] as const;
const COARSE_CELL_COUNT = 6;
const BOUNDARY_STRIDE = 6;

// The GPU fixture's H3 key, five of its gridDisk neighbors, and three resolution-7 cells.
// h3-js cellToLatLng/cellToBoundary, projected to Web Mercator and rounded to rebased meters.
const CELLS: readonly (readonly [string, PickPoint, readonly PickPoint[]])[] = [
  [
    '85283473fffffff',
    [0, 0],
    [
      [6823, -10418],
      [12707, 1139],
      [5881, 11565],
      [-6830, 10414],
      [-12696, -1153],
      [-5869, -11559]
    ]
  ],
  [
    '85283447fffffff',
    [19527, -9291],
    [
      [26340, -19726],
      [32242, -8179],
      [25426, 2263],
      [12707, 1139],
      [6823, -10418],
      [13640, -20840]
    ]
  ],
  [
    '8528347bfffffff',
    [18603, 12702],
    [
      [25426, 2263],
      [31336, 13824],
      [24509, 24271],
      [11772, 23136],
      [5881, 11565],
      [12707, 1139]
    ]
  ],
  [
    '85283477fffffff',
    [-19530, 9248],
    [
      [-12696, -1153],
      [-6830, 10414],
      [-13668, 20824],
      [-26371, 19646],
      [-32219, 8068],
      [-25381, -2321]
    ]
  ],
  [
    '8528340ffffffff',
    [-18551, -12715],
    [
      [-11728, -23112],
      [-5869, -11559],
      [-12696, -1153],
      [-25381, -2321],
      [-31221, -13885],
      [-24394, -24270]
    ]
  ],
  [
    '8528340bfffffff',
    [951, -21969],
    [
      [7763, -32383],
      [13640, -20840],
      [6823, -10418],
      [-5869, -11559],
      [-11728, -23112],
      [-4911, -33514]
    ]
  ],
  [
    '872834620ffffff',
    [-3337, 13885],
    [
      [-2360, 12397],
      [-1521, 14050],
      [-2497, 15539],
      [-4313, 15373],
      [-5152, 13720],
      [-4176, 12232]
    ]
  ],
  [
    '872834635ffffff',
    [2112, 14379],
    [
      [3088, 12891],
      [3929, 14543],
      [2953, 16032],
      [1136, 15868],
      [296, 14215],
      [1272, 12726]
    ]
  ],
  [
    '872834636ffffff',
    [7563, 14871],
    [
      [8539, 13381],
      [9380, 15034],
      [8404, 16524],
      [6587, 16360],
      [5746, 14707],
      [6722, 13218]
    ]
  ]
];

export const spatialContext = {
  coordinateSpace: 'planar',
  metric: 'native',
  frame: {id: CRS, kind: 'crs', crs: CRS}
} as const;

export function createH3ExchangeInputs(
  world: {width: number; height: number},
  width: number,
  height: number
) {
  const [west, south, east, north] = BOUNDS;
  const grid: GPURasterMetadata = {
    width,
    height,
    pixelInterpretation: 'area',
    coordinateReferenceSystem: {authority: CRS},
    affine: [
      (east - west) / width,
      0,
      PROJECTED_ORIGIN[0] + west,
      0,
      (south - north) / height,
      PROJECTED_ORIGIN[1] + north
    ]
  };
  const rings = CELLS.map(([, , ring]) =>
    Float32Array.from(
      ring.flatMap(([x, y]) => [
        ((x - west) / (east - west)) * world.width,
        ((y - south) / (north - south)) * world.height
      ])
    )
  );
  const indices: number[] = [];
  const owners: number[] = [];
  const segments: number[] = [];
  for (const [row, ring] of rings.entries()) {
    const first = row * BOUNDARY_STRIDE;
    for (let vertex = 1; vertex < BOUNDARY_STRIDE - 1; vertex++) {
      indices.push(first, first + vertex, first + vertex + 1);
      owners.push(row);
    }
    for (let vertex = 0; vertex < BOUNDARY_STRIDE; vertex++) {
      const next = (vertex + 1) % BOUNDARY_STRIDE;
      segments.push(ring[vertex * 2], ring[vertex * 2 + 1], ring[next * 2], ring[next * 2 + 1]);
    }
  }
  return {
    grid,
    rings,
    count: CELLS.length,
    keys: CELLS.map(([key]) => key),
    centers: Float32Array.from(CELLS.flatMap(([, center]) => [...center])),
    boundaries: Float32Array.from(CELLS.flatMap(([, , ring]) => ring.flat())),
    positions: Float32Array.from(rings.flatMap(ring => Array.from(ring))),
    indices: Uint32Array.from(indices),
    owners: Uint32Array.from(owners),
    segments: Float32Array.from(segments)
  };
}

export function uploadH3ExchangeInputs(
  builder: RunBuilder,
  inputs: ReturnType<typeof createH3ExchangeInputs>
) {
  const words = Uint32Array.from(
    inputs.keys.flatMap(key => {
      const bits = BigInt(`0x${key}`);
      return [Number(bits & 0xffffffffn), Number(bits >> 32n)];
    })
  );
  return {
    parameters: builder.upload(
      'affine',
      'float32',
      getGPURasterCellExchangeParameterValues(inputs.grid, PROJECTED_ORIGIN)
    ).view,
    geometry: {
      cells: builder.upload('h3-keys', 'uint32x2', words).view,
      boundaries: builder.upload('h3-boundaries', 'float32x2', inputs.boundaries).view,
      boundaryCounts: builder.upload(
        'boundary-counts',
        'uint32',
        new Uint32Array(inputs.count).fill(BOUNDARY_STRIDE)
      ).view,
      boundaryStride: BOUNDARY_STRIDE
    }
  };
}

export default defineOperationRun({
  parameters,
  caption: 'Projected H3 cells sample a synthetic band. Hover to inspect a cell value.',
  createInputs: ({world}) => createH3ExchangeInputs(world, 11, 8),
  build(builder, inputs, settings) {
    const {grid, count} = inputs;
    const source = builder.upload(
      'source',
      'float32',
      Float32Array.from({length: grid.width * grid.height}, (_, pixel) => {
        const column = pixel % grid.width;
        const row = Math.floor(pixel / grid.width);
        return 6 + column * 4 + row * 2 + ((column + row) % 2) * 17;
      })
    );
    const methodMask = builder.allocate('center-sampling-mask', 'uint32', count);
    const mean = builder.allocate('mean', 'float32', count);
    const validArea = builder.allocate('valid-area', 'float32', count);
    builder.graph.add(
      new GPURasterToH3({
        ...uploadH3ExchangeInputs(builder, inputs),
        grid,
        spatialContext,
        input: {
          id: 'synthetic-band',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view},
          scale: settings['input.scale']
        },
        centerSampling: {
          positions: builder.upload('h3-centers', 'float32x2', inputs.centers).view,
          mask: methodMask.view
        },
        tupleCapacity: count * grid.width * grid.height,
        output: {
          mean: mean.view,
          validArea: validArea.view,
          validity: builder.allocate('validity', 'uint32', count).view,
          cellArea: builder.allocate('cell-area', 'float32', count).view,
          coveredArea: builder.allocate('covered-area', 'float32', count).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        source,
        mean,
        validArea,
        positions: builder.upload('display-vertices', 'float32x2', inputs.positions),
        indices: builder.upload('display-triangles', 'uint32', inputs.indices),
        owners: builder.upload('display-rows', 'uint32', inputs.owners)
      },
      update: values => {
        const method = values['centerSampling.mask'];
        methodMask.write(
          Uint32Array.from(inputs.keys, (_, row) =>
            Number(method === 2 || (method === 1 && row >= COARSE_CELL_COUNT))
          )
        );
      }
    };
  },
  rebuildOn: ['input.scale'],
  interaction: {
    kind: 'probe',
    hint: 'inspect a cell',
    rest: [0.5, 0.47],
    resolve(pointer, {inputs, outputs, peek}) {
      const means = peek(outputs.mean);
      const areas = peek(outputs.validArea);
      const row = findPolygonAt(
        inputs.positions,
        inputs.indices,
        inputs.owners,
        pointer.x,
        pointer.y
      );
      if (row < 0) return {readout: 'Outside supplied H3 cells'};
      const value = means?.[row];
      const area = areas?.[row];
      const readout =
        value === undefined || area === undefined
          ? 'Cell value …'
          : !Number.isFinite(value)
            ? 'No valid value'
            : `${value.toFixed(1)} · ${Number.isNaN(area) ? 'center sample' : 'fractional mean'}`;
      return {glyphs: [{shape: 'polyline', points: inputs.rings[row], closed: true}], readout};
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.source,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 100]
    },
    {
      layer: 'polygons',
      positions: outputs.positions,
      indices: outputs.indices,
      owners: outputs.owners,
      values: outputs.mean,
      triangleCount: inputs.owners.length,
      range: [0, 100]
    }
  ]
});
