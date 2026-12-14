// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Matches the dimensions of the existing flow texture operators. */
const MAXIMUM_FIELD_DIMENSION = 65_535;
/** At most 128 MiB of packed velocity words before device-specific binding preflight. */
const MAXIMUM_FIELD_CELL_COUNT = 2 ** 24;

export type FlowSamplingInput = {
  id?: string;
  /** Packed, row-major velocity pairs (u, v) in planar axis order. */
  velocities: GraphDataView<'float32x2'>;
  /** Optional row-major uint32 grid. Zero makes any footprint containing that cell invalid. */
  fieldValidity?: GraphDataView<'uint32'>;
  fieldWidth: number;
  fieldHeight: number;
  positions: GraphDataView<'float32x2'>;
  /** Defaults to planar/native. Positions and field placement use the same units and origin. */
  spatialContext?: GPUSpatialContext;
  parameters: GraphDataView<'float32'>;
};

export function validateFlowSamplingInput(
  id: string,
  props: FlowSamplingInput,
  maximumPositionCount: number,
  parameterLength: number
): void {
  const identity = {id, contributor: 'FlowSamplingInput'};
  validateCapacity(id, 'fieldWidth', props.fieldWidth, 1, MAXIMUM_FIELD_DIMENSION);
  validateCapacity(id, 'fieldHeight', props.fieldHeight, 1, MAXIMUM_FIELD_DIMENSION);
  const cellCount = props.fieldWidth * props.fieldHeight;
  validateCapacity(id, 'fieldWidth * fieldHeight', cellCount, 1, MAXIMUM_FIELD_CELL_COUNT);
  validateSinglePackedView(props.velocities, ['float32x2'], identity, 'velocities');
  validateViewLength(id, 'velocities', props.velocities, cellCount);
  if (props.fieldValidity !== undefined) {
    validateSinglePackedView(props.fieldValidity, ['uint32'], identity, 'fieldValidity');
    validateViewLength(id, 'fieldValidity', props.fieldValidity, cellCount);
  }
  validateSinglePackedView(props.positions, ['float32x2'], identity, 'positions');
  validateCapacity(id, 'positions.length', props.positions.length, 1, maximumPositionCount);
  validateSinglePackedView(props.parameters, ['float32'], identity, 'parameters');
  validateViewLength(id, 'parameters', props.parameters, parameterLength);
}

export function getFlowSamplingInputViews(props: FlowSamplingInput) {
  const {velocities, fieldValidity, positions, parameters} = props;
  return {velocities, fieldValidity, positions, parameters};
}
