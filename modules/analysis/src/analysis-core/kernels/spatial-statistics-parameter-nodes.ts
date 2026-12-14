// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getTypedArrayName, GPUParameterBuffer} from './gpu-contributor-utils';

/**
 * Uses a borrowed runtime parameter view, or uploads validated numeric defaults with the same
 * GPUParameterBuffer layout. The compiled copy node owns the defaults and releases them on
 * destruction. Copying on every encoding respects transient aliasing and command ordering.
 * @internal
 */
export function createSpatialStatisticsParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'float32'> | Float32Array
): {parameters: GraphDataView<'float32'>; nodes: GPUCommandNode<Parameters>[]};
export function createSpatialStatisticsParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'uint32'> | Uint32Array
): {parameters: GraphDataView<'uint32'>; nodes: GPUCommandNode<Parameters>[]};
export function createSpatialStatisticsParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'float32' | 'uint32'> | Float32Array | Uint32Array
): {parameters: GraphDataView<'float32' | 'uint32'>; nodes: GPUCommandNode<Parameters>[]} {
  const arrayName = getTypedArrayName(values);
  if (arrayName !== 'Float32Array' && arrayName !== 'Uint32Array') {
    return {parameters: values as GraphDataView<'float32' | 'uint32'>, nodes: []};
  }
  const hostValues = values as Float32Array | Uint32Array;
  const format = arrayName === 'Uint32Array' ? 'uint32' : 'float32';
  const parameters = createTransientView(
    graph,
    id,
    format,
    hostValues.length,
    Buffer.STORAGE | Buffer.COPY_DST
  );
  return {
    parameters,
    nodes: [
      {
        type: 'copy',
        id: `${id}-upload`,
        resources: [{buffer: parameters, usage: 'copy-destination'}],
        compile: ({device}) => {
          const copyByteLength = hostValues.byteLength;
          const defaults = new GPUParameterBuffer(device, {
            id: `${id}-defaults`,
            format,
            length: hostValues.length,
            values: hostValues
          });
          return {
            encode: ({commandEncoder, getBuffer}) => {
              commandEncoder.copyBufferToBuffer({
                sourceBuffer: defaults.buffer,
                sourceOffset: 0,
                destinationBuffer: getBuffer(parameters),
                destinationOffset: parameters.byteOffset,
                size: copyByteLength
              });
            },
            destroy: () => defaults.destroy()
          };
        }
      } satisfies GPUCommandGraphCopyNode<Parameters>
    ]
  };
}
