// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUTransportMorphOutput} from '../../../src/gpu-spatial-analysis/transport-morph/gpu-transport-morph';

export type MorphTestFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32';

export function makeMorphOutput(
  view: <Format extends MorphTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  capacity: number,
  sourceCount: number,
  raster = false
): GPUTransportMorphOutput {
  return {
    positions: view('positions', 'float32x2', capacity),
    mass: view('mass', 'float32', capacity),
    sourceRows: view('source-rows', 'uint32', capacity),
    targetRows: view('target-rows', 'uint32', capacity),
    barycentricPositions: view('barycentric', 'float32x2', sourceCount),
    projectedPositions: view('projected', 'float32x2', sourceCount),
    validity: view('validity', 'uint32', sourceCount),
    massDiagnostics: view('mass-diagnostics', 'float32x4', 1),
    ...(raster
      ? {
          raster: {
            density: view('density', 'float32', sourceCount),
            validity: view('raster-validity', 'uint32', sourceCount)
          }
        }
      : {}),
    status: {
      count: view('count', 'uint32', 1),
      requiredCount: view('required-count', 'uint32', 1),
      overflow: view('overflow', 'uint32', 1),
      invalidCount: view('invalid-count', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1)
    }
  };
}
