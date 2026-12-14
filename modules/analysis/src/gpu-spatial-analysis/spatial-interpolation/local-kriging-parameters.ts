// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUParameterBuffer,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Packed parameter settings retained independently of any compiled graph's lifetime. @internal */
export type LocalKrigingParameterState = {
  values: Float32Array;
  buffers: Set<GPUParameterBuffer<'float32'>>;
};

/**
 * Upload the convenience covariance through the same runtime layout as caller-owned parameters.
 * A kriging contributor can supply its own packed destination and diagnostic labels.
 * Each compiled executable owns its parameter buffer. Graph destruction frees it; failed
 * compilation also destroys the executable. Rebuilding requires a new command graph.
 * @internal
 */
export function createLocalKrigingParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  state: LocalKrigingParameterState,
  upload?: {
    destination: GraphDataView<'float32'>;
    operation: string;
    nodeId: string;
    sourceId: string;
  }
): {parameters: GraphDataView<'float32'>; nodes: GPUCommandNode<Parameters>[]} {
  const parameters =
    upload?.destination ??
    createTransientView(
      graph,
      `${id}-covariance`,
      'float32',
      state.values.length,
      Buffer.STORAGE | Buffer.COPY_DST
    );
  if (upload) {
    validateViewLength(id, 'parameter upload destination', parameters, state.values.length);
  }
  const sourceId = upload?.sourceId ?? `${id}-covariance-source`;
  return {
    parameters,
    nodes: [
      {
        id: upload?.nodeId ?? `${id}-upload-covariance`,
        type: 'copy',
        resources: [{buffer: parameters, usage: 'copy-destination'}],
        workload: {
          operation: upload?.operation ?? 'GPULocalKriging',
          commandCount: 1,
          writeByteLength: state.values.byteLength
        },
        compile: ({device}) => {
          const buffer = new GPUParameterBuffer(device, {
            id: sourceId,
            format: 'float32',
            length: state.values.length,
            values: state.values
          });
          state.buffers.add(buffer);
          return {
            encode: ({commandEncoder, getBuffer}) => {
              commandEncoder.copyBufferToBuffer({
                sourceBuffer: buffer.buffer,
                destinationBuffer: getBuffer(parameters),
                destinationOffset: parameters.byteOffset,
                size: parameters.length * Float32Array.BYTES_PER_ELEMENT
              });
            },
            destroy: () => {
              state.buffers.delete(buffer);
              buffer.destroy();
            }
          };
        }
      }
    ]
  };
}
