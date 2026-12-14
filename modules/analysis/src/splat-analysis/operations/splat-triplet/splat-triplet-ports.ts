// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {AnalysisValidationIdentity} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';

/** One row of identifiers per Gaussian. Every uint32 word is copied verbatim. */
export type GPUSplatTripletIdentity = {
  /** Caller-defined reference to material data, including opacity or colour held externally. */
  materialIds: GraphDataView<'uint32'>;
  /** Caller-defined source identity, independent of the packed row number. */
  sourceIds: GraphDataView<'uint32'>;
};

/** Packed input geometry and metadata for triplet reconstruction. */
export type GPUSplatTripletInput = GPUSplatTripletIdentity & {
  /** Three ordered positions per source ID: centre, first endpoint, second endpoint. */
  positions: GraphDataView<'float32x3'>;
  /** Optional per-triplet mask. Zero skips the Gaussian, including validity checks. */
  mask?: GraphDataView<'uint32'>;
};

type TripletViews = Readonly<Record<string, GraphDataView | undefined>>;

export function validateSplatTripletView(
  identity: Exclude<AnalysisValidationIdentity, string>,
  name: string,
  view: GraphDataView,
  format: 'float32x3' | 'float32x4' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], identity, name);
  if (length !== undefined) {
    validateViewLength(identity, name, view, length);
  }
}

export function validateSplatTripletOutputBuffers(
  identifier: string,
  inputs: TripletViews,
  outputs: TripletViews
): void {
  validateGraphOutputsDisjointFromInputs(identifier, outputs, inputs);
  const previousOutputs: Record<string, GraphDataView | undefined> = {};
  for (const [name, view] of Object.entries(outputs)) {
    validateGraphOutputsDisjointFromInputs(identifier, {[name]: view}, previousOutputs);
    previousOutputs[name] = view;
  }
}

export function preflightSplatTripletBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  identifier: string,
  inputs: TripletViews,
  outputs: TripletViews,
  status: TripletViews,
  rowCount: number,
  kernelStorageBindings: number
): void {
  validateGraphViewsBelongToGraph(identifier, graph, [
    ...Object.values(inputs),
    ...Object.values(outputs),
    ...Object.values(status)
  ]);
  validateGraphChunkBindingRanges(
    graph,
    identifier,
    rowCount > 0 ? {...inputs, ...outputs, ...status} : status
  );
  if (rowCount > 0) {
    validateMaximumCount(
      identifier,
      'storage bindings per triplet kernel',
      kernelStorageBindings,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      identifier,
      'invalid row scratch',
      rowCount * Uint32Array.BYTES_PER_ELEMENT,
      'reduce the number of splats per batch'
    );
  }
}

/** Copies all IDs and optionally seeds the motion status with source ID equality. */
export function createSplatTripletIdentityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  identifier: string,
  operation: string,
  input: GPUSplatTripletIdentity,
  output: GPUSplatTripletIdentity,
  motion?: {referenceSourceIds: GraphDataView<'uint32'>; rowStatus: GraphDataView<'uint32'>}
) {
  return createWGSLKernelNode(graph, {
    id: `${identifier}-copy-identities`,
    operation,
    invocationCount: input.sourceIds.length,
    bindings: [
      {name: 'inputMaterialIds', view: input.materialIds, type: 'u32', access: 'read'},
      {name: 'inputSourceIds', view: input.sourceIds, type: 'u32', access: 'read'},
      {name: 'outputMaterialIds', view: output.materialIds, type: 'u32', access: 'read_write'},
      {name: 'outputSourceIds', view: output.sourceIds, type: 'u32', access: 'read_write'},
      ...(motion
        ? ([
            {
              name: 'referenceSourceIds',
              view: motion.referenceSourceIds,
              type: 'u32',
              access: 'read'
            },
            {name: 'motionRowStatus', view: motion.rowStatus, type: 'u32', access: 'read_write'}
          ] as const)
        : [])
    ],
    body: `outputMaterialIds[outputMaterialIdsOffset + index] = inputMaterialIds[inputMaterialIdsOffset + index];
outputSourceIds[outputSourceIdsOffset + index] = inputSourceIds[inputSourceIdsOffset + index];${
      motion
        ? `
motionRowStatus[motionRowStatusOffset + index] = u32(inputSourceIds[inputSourceIdsOffset + index]
  == referenceSourceIds[referenceSourceIdsOffset + index]);`
        : ''
    }`
  });
}
