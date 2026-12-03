// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUVegetationStandModelParameterValues,
  getGPUVegetationStandSpeciesParameterValues,
  GPU_VEGETATION_STAND_PARAMETER_LENGTH,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  GPUVegetationStandModel,
  type GPUVegetationStandSpeciesSettings
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './vegetation-stand-model.parameters';

const COLUMNS = 64;
const ROWS = 36;
const CELL_COUNT = COLUMNS * ROWS;
const dimensions = {columns: COLUMNS, rows: ROWS};

// Extend the headless mixed-stand fixture to a valley with two overlapping illustrative niches.
const SPECIES: [GPUVegetationStandSpeciesSettings, GPUVegetationStandSpeciesSettings] = [
  {
    elevation: {minimum: 0, optimum: 8, maximum: 29},
    insolation: {minimum: 500, optimum: 2600, maximum: 6400},
    moisture: {minimum: -2, optimum: 6, maximum: 10},
    recruitmentCover: 0.55,
    annualGrowthRate: 0.65,
    annualMortalityRate: 0.12,
    shadeSensitivity: 0.35,
    maximumBiomass: 20
  },
  {
    elevation: {minimum: 4, optimum: 24, maximum: 48},
    insolation: {minimum: 500, optimum: 4500, maximum: 7500},
    moisture: {minimum: -7, optimum: -0.5, maximum: 8},
    recruitmentCover: 0.48,
    annualGrowthRate: 0.7,
    annualMortalityRate: 0.08,
    shadeSensitivity: 0.7,
    maximumBiomass: 30
  }
];

export default defineOperationRun({
  parameters,
  caption: 'Species cover in a synthetic valley. Stronger color means more cover.',
  createInputs() {
    const elevation = new Float32Array(CELL_COUNT);
    const insolation = new Float32Array(CELL_COUNT);
    const moisture = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = (cell % COLUMNS) / (COLUMNS - 1);
      const row = Math.floor(cell / COLUMNS) / (ROWS - 1);
      const valleyCenter = 0.5 + 0.13 * Math.sin(column * 2 * Math.PI);
      const bank = Math.abs(row - valleyCenter);
      elevation[cell] = 5 + 44 * bank ** 1.15 + 4 * column;
      insolation[cell] = 3200 + 2100 * (row - valleyCenter) + 700 * Math.cos(column * 7 + row * 4);
      moisture[cell] = 7 - 17 * bank + Math.sin(column * 13 + row * 9);
    }
    return {elevation, insolation, moisture};
  },
  build(builder, inputs) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: 4,
      origin: [0, ROWS * 4]
    });
    const elevation = builder.upload('elevation', 'float32', inputs.elevation);
    const insolation = builder.upload('insolation', 'float32', inputs.insolation);
    const moisture = builder.upload('moisture', 'float32', inputs.moisture);
    const controls = builder.allocate(
      'parameters',
      'uint32',
      GPU_VEGETATION_STAND_PARAMETER_LENGTH
    );
    const speciesParameters = builder.allocate(
      'species-parameters',
      'float32',
      SPECIES.length * GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH
    );
    const validity = builder.allocate('validity', 'uint32', CELL_COUNT);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1).view;
    const valleyCover = builder.allocate('valley-cover', 'float32', CELL_COUNT);
    const uplandCover = builder.allocate('upland-cover', 'float32', CELL_COUNT);
    builder.graph.add(
      new GPUVegetationStandModel({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid),
        insolation: makeGPURasterBand(insolation.view, grid),
        moisture: makeGPURasterBand(moisture.view, grid),
        parameters: controls.view,
        speciesParameters: speciesParameters.view,
        output: {
          species: [valleyCover, uplandCover].map((cover, index) => ({
            biomass: builder.allocate(`biomass-${index}`, 'float32', CELL_COUNT).view,
            cover: cover.view
          })),
          validity: validity.view,
          status: {
            validity: statusWord('status-validity'),
            iterationCount: statusWord('iteration-count'),
            converged: statusWord('converged'),
            iterationLimitReached: statusWord('iteration-limit-reached')
          }
        }
      })
    );
    const colors = builder.allocate('stand-colors', 'float32x4', CELL_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'color-stand-cover',
          operation: 'VegetationStandRunDisplay',
          invocationCount: CELL_COUNT,
          bindings: [
            {name: 'valleyCover', view: valleyCover.view, type: 'f32', access: 'read'},
            {name: 'uplandCover', view: uplandCover.view, type: 'f32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'colors', view: colors.view, type: 'f32', access: 'read_write'}
          ],
          body: `
var color = vec4f(0.0);
if (validity[validityOffset + index] != 0u) {
  let valley = valleyCover[valleyCoverOffset + index];
  let upland = uplandCover[uplandCoverOffset + index];
  let total = valley + upland;
  if (total > 0.0) {
    let opacity = sqrt(min(total, 1.0));
    let pigment = (valley * vec3f(0.06, 0.665, 0.342) + upland * vec3f(0.939, 0.497, 0.095)) / total;
    color = vec4f(pigment * opacity, opacity);
  }
}
let colorOffset = colorsOffset + index * 4u;
colors[colorOffset] = color.r;
colors[colorOffset + 1u] = color.g;
colors[colorOffset + 2u] = color.b;
colors[colorOffset + 3u] = color.a;`
        })
      ]
    });
    return {
      outputs: {elevation, colors},
      update({yearCount, crowdingMortalityRate}) {
        controls.write(getGPUVegetationStandModelParameterValues({yearCount, seed: 1}));
        speciesParameters.write(
          getGPUVegetationStandSpeciesParameterValues(
            SPECIES.map(species => ({...species, crowdingMortalityRate}))
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'years and crowding',
    x: 'yearCount',
    y: 'crowdingMortalityRate',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      ...dimensions,
      values: outputs.elevation,
      context: true,
      ramp: 'grey',
      range: [5, 35],
      hillshade: 0.65,
      elevation: 4,
      smoothing: true
    },
    {layer: 'image', ...dimensions, colors: outputs.colors}
  ]
});
