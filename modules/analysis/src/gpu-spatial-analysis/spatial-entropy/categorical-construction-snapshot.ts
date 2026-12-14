// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';

/** @internal Capture categorical statistics metadata without cloning GPU data views. */
export function snapshotCategoricalStatisticsProps<
  Props extends {
    id?: string;
    weights: GPUSpatialWeights;
    categories: GraphDataView<'uint32'>;
    categoryCount: number;
    output: object;
  },
  const Keys extends readonly (keyof Props['output'])[]
>(input: Props, outputFields: Keys & (number extends Keys['length'] ? never : unknown)) {
  const props = captureConstructionFields(input, [
    'id',
    'weights',
    'categories',
    'categoryCount',
    'output'
  ]);
  const output: Props['output'] = props.output;
  return Object.freeze({
    ...props,
    weights: snapshotWeightsPort(props.weights),
    output: captureConstructionFields<Props['output'], Keys>(output, outputFields)
  });
}
