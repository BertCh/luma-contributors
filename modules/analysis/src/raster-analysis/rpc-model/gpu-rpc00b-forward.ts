// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RPC00B_LOCAL_WGSL} from './rpc-model-kernels';
import {GPU_RPC00B_PARAMETER_LENGTH, RPC00B_FORWARD_ID} from './rpc-model-parameters';

// One packed float32x3 row uses 12 bytes. Reserve 256 bytes for a storage binding's aligned prefix.
export const GPU_RPC00B_MAXIMUM_POSITION_COUNT = Math.floor(
  (GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE - 256) / 12
);

export type GPURPC00BForwardOutput = {
  /** Tile-relative line, sample. Both components are NaN for an invalid row. */
  lineSample: GraphDataView<'float32x2'>;
  /** One for a finite evaluation with two usable denominators, zero otherwise. */
  validity: GraphDataView<'uint32'>;
};

export type GPURPC00BForwardProps = {
  id?: string;
  /** Packed normalized longitude, latitude, ellipsoidal height. */
  positions: GraphDataView<'float32x3'>;
  /** Coordinate space of the camera ground coordinates before normalization. */
  spatialContext?: GPUSpatialContext;
  /** Camera parameters from getGPURPC00BParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURPC00BForwardOutput;
};

/**
 * Evaluates one RPC00B camera per submission and publishes caller-owned dense results.
 *
 * Compile-time: ID, spatial context and view layouts. Per-frame: the contents of positions
 * and parameters. Positions must already use the camera's geographic datum, longitude and
 * latitude in degrees and ellipsoidal height in meters before normalization. No clamping
 * is applied to normalized positions or image coordinates. Validity certifies the numeric
 * evaluation. Raster coverage and the calibration envelope are checked by the consumer.
 */
export class GPURPC00BForward implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  private readonly positions: GPURPC00BForwardProps['positions'];
  private readonly parameters: GPURPC00BForwardProps['parameters'];
  private readonly output: Readonly<GPURPC00BForwardOutput>;

  constructor(inputProps: GPURPC00BForwardProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const output = {
      lineSample: props.output?.lineSample,
      validity: props.output?.validity
    };
    this.id = props.id ?? RPC00B_FORWARD_ID;
    const identity = {id: this.id, contributor: 'GPURPC00BForward'};
    validateSinglePackedView(props.positions, ['float32x3'], identity, 'positions');
    validateSinglePackedView(props.parameters, ['float32'], identity, 'parameters');
    validateSinglePackedView(output.lineSample, ['float32x2'], identity, 'output.lineSample');
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateCapacity(
      identity,
      'positions.length',
      props.positions.length,
      0,
      GPU_RPC00B_MAXIMUM_POSITION_COUNT
    );
    validateViewLength(identity, 'parameters', props.parameters, GPU_RPC00B_PARAMETER_LENGTH);
    validateViewLength(identity, 'output.lineSample', output.lineSample, props.positions.length);
    validateViewLength(identity, 'output.validity', output.validity, props.positions.length);
    const outputViews = {
      'output.lineSample': output.lineSample,
      'output.validity': output.validity
    };
    validateGraphOutputsDisjointFromInputs(this.id, outputViews, {
      positions: props.positions,
      parameters: props.parameters
    });
    validateDisjointWritableViews(this.id, outputViews, {strictAlignedBindings: true});
    this.spatialContext = resolveGPUSpatialContext(
      `${this.id} spatialContext`,
      props.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
      GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
    );
    this.positions = props.positions;
    this.parameters = props.parameters;
    this.output = Object.freeze(output);
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, positions, parameters, output} = this;
    const views = {
      positions,
      parameters,
      'output.lineSample': output.lineSample,
      'output.validity': output.validity
    };
    if (positions.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, Object.values(views));
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, views);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-evaluate`,
        operation: 'GPURPC00BForward',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'lineSampleOut', view: output.lineSample, type: 'f32', access: 'read_write'},
          {name: 'validityOut', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        invocationCount: positions.length,
        declarations: `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn readRPC00BParameter(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}
${RPC00B_LOCAL_WGSL}`,
        body: `let groundStart = positionsOffset + 3u * index;
let result = evaluateRPC00BLocal(vec3f(
  positions[groundStart], positions[groundStart + 1u], positions[groundStart + 2u]
));
let imageStart = lineSampleOutOffset + 2u * index;
lineSampleOut[imageStart] = result.lineSample.x;
lineSampleOut[imageStart + 1u] = result.lineSample.y;
validityOut[validityOutOffset + index] = result.validity;`
      })
    ];
  }
}
