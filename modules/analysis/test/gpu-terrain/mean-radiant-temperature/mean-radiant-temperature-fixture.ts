// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import * as terrain from '../../../src/gpu-terrain/index';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/index';

export function createMeanRadiantTemperatureRecipeProps(
  graph: GPUCommandGraph,
  source: terrain.GPUMeanRadiantTemperatureSolarSource = 'solar-irradiance'
): terrain.GPUMeanRadiantTemperatureRecipeProps {
  const grid = makeGPURasterMetadata({width: 4, height: 4});
  const cellCount = grid.width * grid.height;
  const solar: terrain.GPUMeanRadiantTemperatureRecipeProps['solar'] =
    source === 'solar-irradiance'
      ? {
          source,
          parameters: createTransientView(
            graph,
            'solar-parameters',
            'float32',
            terrain.GPU_SOLAR_IRRADIANCE_PARAMETER_LENGTH
          ),
          sunTable: createTransientView(graph, 'sun-table', 'float32', 4)
        }
      : {
          source,
          parameters: createTransientView(
            graph,
            'solar-parameters',
            'float32',
            source === 'solar-shadow-mask'
              ? terrain.GPU_SOLAR_SHADOW_MASK_PARAMETER_LENGTH
              : terrain.GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH
          )
        };
  return {
    grid,
    elevation: makeGPURasterBand(
      createTransientView(graph, 'elevation', 'float32', cellCount),
      grid
    ),
    buildingMask: {
      id: 'buildings',
      format: 'uint32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'buildings', 'uint32', cellCount)
      }
    },
    maximumRadius: 2,
    parameters: createTransientView(
      graph,
      'mrt-parameters',
      'float32',
      terrain.GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH
    ),
    horizonParameters: createTransientView(
      graph,
      'horizon-parameters',
      'float32',
      terrain.GPU_TERRAIN_HORIZON_PARAMETER_LENGTH
    ),
    solar,
    output: {
      temperature: createTransientView(graph, 'temperature', 'float32', cellCount),
      validity: createTransientView(graph, 'validity', 'uint32', cellCount),
      status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
    }
  };
}
