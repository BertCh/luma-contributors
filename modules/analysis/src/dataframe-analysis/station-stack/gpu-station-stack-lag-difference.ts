// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_STATION_STACK_LAG_PARAMETER_LENGTH} from './station-stack-lag-parameters';

const CONTRIBUTOR = 'GPUStationStackLagDifference';
/** Dense slot indices and dispatch counts are uint32. */
const MAXIMUM_SLOT_COUNT = 0xfffffffe;

/** Caller-owned packed columns, in the layout of the input stack. */
export type GPUStationStackLagDifferenceOutput = {
  /** Value at t - lag, or NaN if that period is unavailable. */
  lag: GraphDataView<'float32'>;
  /** Value at t minus value at t - lag, or NaN for missing or nonfinite differences. */
  difference: GraphDataView<'float32'>;
  /** 1 for a usable difference, 0 otherwise. The lag can be usable independently. */
  validity: GraphDataView<'uint32'>;
};

export type GPUStationStackLagDifferenceProps = {
  id?: string;
  stationCount: number;
  periodCount: number;
  /** The uint32 lag in periods, packed by getGPUStationStackLagParameterValues. */
  parameters: GraphDataView<'uint32'>;
  values: GraphDataView<'float32'>;
  /** Optional dense mask, e.g. the input stack's validity view. */
  mask?: GraphDataView<'uint32'>;
  output: GPUStationStackLagDifferenceOutput;
};

/**
 * Computes a lag and signed difference within each station, using dense chronological periods.
 * Gaps consume periods. Lags outside [1, periodCount) yield entirely missing outputs.
 * Differences whose exact magnitude exceeds the largest finite float32 publish NaN and
 * validity 0. The lag value is still usable.
 * Per-frame props are the input view contents including lag. Shapes and mask presence are static.
 */
export class GPUStationStackLagDifference implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<GPUStationStackLagDifferenceProps>;

  constructor(input: GPUStationStackLagDifferenceProps) {
    const props = captureConstructionFields(input, [
      'id',
      'stationCount',
      'periodCount',
      'parameters',
      'values',
      'mask',
      'output'
    ]);
    const id = props.id ?? 'station-stack-lag-difference';
    this.id = id;
    const identity = {id, contributor: CONTRIBUTOR};
    validateRequirement(
      id,
      typeof props.output === 'object' && props.output !== null,
      'output must be an object'
    );
    const output = captureConstructionFields(props.output, ['lag', 'difference', 'validity']);
    this.props = Object.freeze({...props, output});
    validateCapacity(id, 'stationCount', props.stationCount, 1, MAXIMUM_SLOT_COUNT);
    validateCapacity(id, 'periodCount', props.periodCount, 1, MAXIMUM_SLOT_COUNT);
    const slotCount = props.stationCount * props.periodCount;
    validateCapacity(id, 'stationCount * periodCount', slotCount, 1, MAXIMUM_SLOT_COUNT);
    const {values, mask, parameters} = props;
    const destinations = {
      'output.lag': output.lag,
      'output.difference': output.difference,
      'output.validity': output.validity
    };
    for (const [name, view, format] of [
      ['values', values, 'float32'],
      ['output.lag', output.lag, 'float32'],
      ['output.difference', output.difference, 'float32'],
      ['output.validity', output.validity, 'uint32'],
      ...(mask ? [['mask', mask, 'uint32'] as const] : [])
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, slotCount);
    }
    validateSinglePackedView(parameters, ['uint32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_STATION_STACK_LAG_PARAMETER_LENGTH);
    validateGraphOutputsDisjointFromInputs(id, destinations, {values, mask, parameters});
    validateDisjointWritableViews(id, destinations);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {periodCount, parameters, values, mask, output} = props;
    validateGraphChunkBindingRanges(graph, id, {
      values,
      mask,
      parameters,
      'output.lag': output.lag,
      'output.difference': output.difference,
      'output.validity': output.validity
    });
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-lag-difference`,
        operation: CONTRIBUTOR,
        invocationCount: values.length,
        declarations: `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn differenceExceedsFloat32(current: f32, earlier: f32) -> bool {
  let currentBits = bitcast<u32>(current);
  let earlierBits = bitcast<u32>(earlier);
  if (((currentBits ^ earlierBits) & 0x80000000u) == 0u) { return false; }
  let currentMagnitude = currentBits & 0x7fffffffu;
  let earlierMagnitude = earlierBits & 0x7fffffffu;
  let largerMagnitude = max(currentMagnitude, earlierMagnitude);
  if (largerMagnitude < 0x7f000000u) { return false; }
  // All finite floats in this exponent bin have spacing 2^104. Find the exact room left
  // below float32 maximum before evaluating the potentially overflowing subtraction.
  let remainingUnits = 0x7f7fffffu - largerMagnitude;
  let remainingMagnitude = bitcast<u32>(ldexp(f32(remainingUnits), 104));
  return min(currentMagnitude, earlierMagnitude) > remainingMagnitude;
}`,
        bindings: [
          {name: 'values', view: values, type: 'f32', access: 'read'},
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          ...(mask ? [{name: 'valueMask', view: mask, type: 'u32', access: 'read'} as const] : []),
          {name: 'lagValues', view: output.lag, type: 'f32', access: 'read_write'},
          {name: 'difference', view: output.difference, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        body: `var earlierValue = getNaN();
  var delta = getNaN();
  var validDifference = false;
  let lagInPeriods = parameters[parametersOffset];
  if (lagInPeriods > 0u && index % ${periodCount}u >= lagInPeriods) {
    let earlierSlot = index - lagInPeriods;
    let earlier = values[valuesOffset + earlierSlot];
    if (isFiniteValue(earlier) ${mask ? '&& valueMask[valueMaskOffset + earlierSlot] != 0u' : ''}) {
      earlierValue = earlier;
      let current = values[valuesOffset + index];
      if (isFiniteValue(current) ${mask ? '&& valueMask[valueMaskOffset + index] != 0u' : ''}) {
        if (!differenceExceedsFloat32(current, earlier)) {
          delta = current - earlier;
          validDifference = true;
        }
      }
    }
  }
  lagValues[lagValuesOffset + index] = earlierValue;
  difference[differenceOffset + index] = delta;
  validity[validityOffset + index] = u32(validDifference);`
      })
    ];
  }
}
