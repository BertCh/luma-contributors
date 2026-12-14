// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  type GPUFeatureConflationFeatureOutput,
  type GPUFeatureConflationProps
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {CONFLATION_STATUS_KEYS} from '../../../src/gpu-spatial-analysis/feature-conflation/gpu-feature-conflation';
import {flattenConflationGeometry, type Feature} from './feature-conflation-reference';

export type ConflationTestFormat = 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32';

export function createConflationProps(
  left: readonly Feature[],
  right: readonly Feature[],
  capacity: number,
  input: <Format extends ConflationTestFormat>(
    name: string,
    format: Format,
    length: number,
    values: Float32Array | Uint32Array
  ) => GraphDataView<Format>,
  output: <Format extends ConflationTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  parameters: () => GraphDataView<'float32'> = () =>
    output('parameters', 'float32', GPU_FEATURE_CONFLATION_PARAMETER_LENGTH)
): GPUFeatureConflationProps {
  const geometry = (name: string, features: readonly Feature[]) => {
    const {positions, featureOffsets, polygonOffsets, ringOffsets} =
      flattenConflationGeometry(features);
    return {
      kind: 'polygons' as const,
      positions: input(`${name}-positions`, 'float32x2', positions.length / 2, positions),
      featureOffsets: input(
        `${name}-feature-offsets`,
        'uint32',
        featureOffsets.length,
        featureOffsets
      ),
      polygonOffsets: input(
        `${name}-polygon-offsets`,
        'uint32',
        polygonOffsets.length,
        polygonOffsets
      ),
      ringOffsets: input(`${name}-ring-offsets`, 'uint32', ringOffsets.length, ringOffsets)
    };
  };
  const features = (name: string, count: number): GPUFeatureConflationFeatureOutput => ({
    matchRows: output(`${name}-matchRows`, 'uint32', count),
    componentRows: output(`${name}-componentRows`, 'uint32', count),
    changeClasses: output(`${name}-changeClasses`, 'uint32', count),
    validity: output(`${name}-validity`, 'uint32', count)
  });
  const scalars = CONFLATION_STATUS_KEYS.map(key => [key, output(key, 'uint32', 1)] as const);
  return {
    left: geometry('left', left),
    right: geometry('right', right),
    parameters: parameters(),
    output: {
      leftRows: output('leftRows', 'uint32', capacity),
      rightRows: output('rightRows', 'uint32', capacity),
      scores: output('scores', 'float32x3', capacity),
      distances: output('distances', 'float32x4', capacity),
      left: features('left', left.length),
      right: features('right', right.length),
      status: Object.fromEntries(scalars) as GPUFeatureConflationProps['output']['status']
    }
  };
}
