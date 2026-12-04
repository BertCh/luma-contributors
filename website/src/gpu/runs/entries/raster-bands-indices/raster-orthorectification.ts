// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterOrthorectificationParameterValues,
  GPURasterOrthorectification,
  makeGPURasterBand,
  type RPC00BModel
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-orthorectification.parameters';

const DEGREE = 2 ** -10;
const STEP = DEGREE / 8;
const IMAGE_ORIGIN = [40000, 41000] as const;
const IMAGE_GRID: GPURasterMetadata = {
  width: 72,
  height: 64,
  pixelInterpretation: 'point',
  affine: [1, 0, 0, 0, 1, 0]
};
const ELEVATION_GRID: GPURasterMetadata = {
  width: 64,
  height: 32,
  pixelInterpretation: 'area',
  affine: [STEP, 0, -120 - 4 * DEGREE, 0, -STEP, 40 + 2 * DEGREE]
};
const DESTINATION_GRID: GPURasterMetadata = {
  ...ELEVATION_GRID,
  affine: [STEP, 0, -120 - 3.5 * DEGREE, 0, -STEP, 40 + 1.5 * DEGREE]
};
const GEOID_GRID = {
  width: 2,
  height: 2,
  origin: [-120 - 4 * DEGREE, 40 - 2 * DEGREE],
  spacing: [8 * DEGREE, 4 * DEGREE]
} as const;
const ORTHOMETRIC_DATUM = 'EPSG:5773';
const GEOID_UNDULATION = 12;
const METHODS = ['nearest', 'bilinear', 'cubic'] as const;
const SOURCE_PANEL = [0, 0.08, 0.48, 0.92] as const;
const DESTINATION_PANEL = [0.52, 0.08, 1, 0.92] as const;

function coefficients(...linearTerms: number[]): number[] {
  return [...linearTerms, ...Array<number>(20 - linearTerms.length).fill(0)];
}

// The headless fixture's tilted rational camera, enlarged to show the resampling.
const CAMERA: RPC00BModel = {
  groundOffset: [-120, 40, 100],
  groundScale: [DEGREE, DEGREE, 32],
  imageOffset: [IMAGE_ORIGIN[0] + 31.5, IMAGE_ORIGIN[1] + 35.5],
  imageScale: [8, 8],
  lineNumerator: coefficients(0, 0.2, -1.2, 0.35),
  sampleNumerator: coefficients(0, 2, 0.125, 0.4),
  lineDenominator: coefficients(1, 1 / 32, 0, -1 / 16),
  sampleDenominator: coefficients(1, 1 / 32, 0, -1 / 16)
};

export default defineOperationRun({
  parameters,
  rebuildOn: ['method', 'elevationVerticalDatum'],
  caption: 'A synthetic sensor image at left, projected over a sloped DEM at right.',
  createInputs() {
    const image = Float32Array.from({length: IMAGE_GRID.width * IMAGE_GRID.height}, (_, index) => {
      const column = index % IMAGE_GRID.width;
      const row = Math.floor(index / IMAGE_GRID.width);
      const gridLine = column % 9 === 0 || row % 8 === 0;
      return gridLine ? 0.08 : 0.57 + 0.18 * Math.sin(column / 6) + 0.15 * Math.cos(row / 5);
    });
    const elevation = Float32Array.from(
      {length: ELEVATION_GRID.width * ELEVATION_GRID.height},
      (_, index) => {
        const column = index % ELEVATION_GRID.width;
        const row = Math.floor(index / ELEVATION_GRID.width);
        return 100 + 8 * ((column + 0.5) / 8 - 4) + 4 * (2 - (row + 0.5) / 8);
      }
    );
    return {image, elevation};
  },
  build(builder, inputs, values) {
    const source = builder.upload('sensor-image', 'float32', inputs.image);
    const sourceValidity = builder.upload(
      'sensor-validity',
      'uint32',
      new Uint32Array(inputs.image.length).fill(1)
    );
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const elevationValidity = builder.upload(
      'elevation-validity',
      'uint32',
      new Uint32Array(inputs.elevation.length).fill(1)
    );
    const packed = getGPURasterOrthorectificationParameterValues({
      model: CAMERA,
      elevationGrid: ELEVATION_GRID,
      destinationGrid: DESTINATION_GRID,
      imageOrigin: IMAGE_ORIGIN
    });
    const isOrthometric = values.elevationVerticalDatum === 1;
    const geoid = isOrthometric
      ? {
          grid: GEOID_GRID,
          sourceVerticalDatum: ORTHOMETRIC_DATUM,
          samples: builder.upload(
            'geoid-undulation',
            'float32x3',
            new Float32Array([
              0,
              0,
              GEOID_UNDULATION,
              0,
              0,
              GEOID_UNDULATION,
              0,
              0,
              GEOID_UNDULATION,
              0,
              0,
              GEOID_UNDULATION
            ])
          ).view,
          validity: builder.upload('geoid-validity', 'uint32', new Uint32Array(4).fill(1)).view
        }
      : undefined;
    const cellCount = DESTINATION_GRID.width * DESTINATION_GRID.height;
    const result = builder.allocate('ortho-values', 'float32', cellCount);
    const validity = builder.allocate('ortho-validity', 'uint32', cellCount);
    builder.graph.add(
      new GPURasterOrthorectification({
        input: makeGPURasterBand(source.view, IMAGE_GRID, {
          id: 'sensor',
          validity: sourceValidity.view
        }),
        imageWidth: IMAGE_GRID.width,
        imageHeight: IMAGE_GRID.height,
        elevation: makeGPURasterBand(elevation.view, ELEVATION_GRID, {
          id: 'dem',
          validity: elevationValidity.view
        }),
        elevationGrid: ELEVATION_GRID,
        elevationVerticalDatum: isOrthometric ? ORTHOMETRIC_DATUM : 'ellipsoidal',
        geoid,
        destinationGrid: DESTINATION_GRID,
        method: METHODS[values.method],
        parameters: builder.upload('parameters', 'float32', packed).view,
        output: {values: result.view, validity: validity.view}
      })
    );
    return {outputs: {source, result, validity}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe output cells',
    rest: [0.75, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {width, height} = DESTINATION_GRID;
      const [left, bottom, right, top] = DESTINATION_PANEL;
      const bounds = [
        left * world.width,
        bottom * world.height,
        right * world.width,
        top * world.height
      ] as const;
      const {column, row, index} = getRasterCell(width, height, bounds, pointer.x, pointer.y);
      const valid = peek(outputs.validity)?.[index];
      const sample = peek(outputs.result)?.[index];
      let readout = 'Reading sample…';
      if (valid !== undefined && sample !== undefined) {
        readout = valid === 1 ? `Intensity ${sample.toFixed(2)}` : 'Outside support or nodata';
      }
      return {
        glyphs: [{shape: 'crosshair', at: getRasterCellCenter(width, height, bounds, column, row)}],
        readout
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.source,
      columns: IMAGE_GRID.width,
      rows: IMAGE_GRID.height,
      panel: SOURCE_PANEL,
      range: [0, 1]
    },
    {
      layer: 'raster',
      values: outputs.result,
      columns: DESTINATION_GRID.width,
      rows: DESTINATION_GRID.height,
      panel: DESTINATION_PANEL,
      range: [0, 1]
    }
  ]
});
