// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateDisjointWritableViews,
  validateGraphOutputsDisjointFromInputs
} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterBlockCodec,
  GPURasterNeuralTileCodec,
  GPURepresentationErrorReport,
  type GPURasterBlockCodecDecodeOutput,
  type GPURasterBlockCodecEncodeOutput,
  type GPURasterNeuralTileCodecEncodeProps,
  type GPURepresentationErrorReportOutput
} from '@luma-contributors/analysis/raster-analysis';

type ReconstructionErrorExampleProps = {
  grid: GPURasterMetadata;
  band: GPURasterBufferBand<'float32'>;
  tileSize: number;
  errorParameters: GraphDataView<'float32'>;
  block: {
    encoded: GPURasterBlockCodecEncodeOutput;
    reconstruction: GPURasterBlockCodecDecodeOutput;
    error: GPURepresentationErrorReportOutput;
  };
  neural: Omit<
    GPURasterNeuralTileCodecEncodeProps,
    'id' | 'mode' | 'grid' | 'band' | 'tileSize' | 'errorParameters'
  >;
};

/** Adds both codec round trips and common evaluation to a graph with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph,
  props: ReconstructionErrorExampleProps
): Promise<void> {
  validateComparisonDestinations(props);
  const {grid, band, tileSize, errorParameters, block, neural} = props;
  const blockEncode = new GPURasterBlockCodec({mode: 'encode', grid, band, output: block.encoded});
  const blockDecode = new GPURasterBlockCodec({
    mode: 'decode',
    grid,
    compressed: block.encoded.compressed,
    output: block.reconstruction
  });
  const reconstructed: GPURasterBufferBand<'float32'> = {
    id: 'block-reconstruction',
    format: 'float32',
    validity: block.reconstruction.validity,
    storage: {kind: 'buffer', values: block.reconstruction.values}
  };
  // #region example
  const blockReport = new GPURepresentationErrorReport({
    id: 'block-reconstruction-error',
    grid,
    tileSize,
    parameters: errorParameters,
    reference: band,
    reconstructed,
    output: block.error
  });
  // The neural encoder publishes its quantized reconstruction and evaluates it with the same report.
  const neuralEncode = new GPURasterNeuralTileCodec({
    ...neural,
    mode: 'encode',
    grid,
    band,
    tileSize,
    errorParameters
  });
  graph.add(blockEncode);
  graph.add(blockDecode);
  graph.add(blockReport);
  graph.add(neuralEncode);
  // #endregion example
}

function validateComparisonDestinations({
  band,
  errorParameters,
  block,
  neural
}: ReconstructionErrorExampleProps): void {
  const id = 'representation-error-report-comparison';
  const output = neural.output;
  const destinations = {
    'block.encoded.compressed': block.encoded.compressed,
    'block.encoded.maximumError': block.encoded.maximumError,
    'block.encoded.status.approximation': block.encoded.status?.approximation,
    'block.reconstruction.values': block.reconstruction.values,
    'block.reconstruction.validity': block.reconstruction.validity,
    ...getReportDestinations('block.error', block.error),
    'neural.output.encoded.models': output.encoded.models,
    'neural.output.encoded.validity': output.encoded.validity,
    'neural.output.reconstruction.values': output.reconstruction.values,
    'neural.output.reconstruction.validity': output.reconstruction.validity,
    'neural.output.status.complete': output.status.complete,
    'neural.output.status.approximation': output.status.approximation,
    'neural.output.status.iterationCount': output.status.iterationCount,
    'neural.output.status.converged': output.status.converged,
    'neural.output.status.iterationLimitReached': output.status.iterationLimitReached,
    'neural.output.status.invalidCount': output.status.invalidCount,
    ...getReportDestinations('neural.output.error', output.error)
  };
  validateGraphOutputsDisjointFromInputs(id, destinations, {
    'band.storage.values': band.storage.values,
    'band.validity': band.validity,
    errorParameters,
    'neural.denseControls': neural.denseControls,
    'neural.frequencies': neural.frequencies,
    'neural.initialWeights': neural.initialWeights,
    'neural.minibatchParameters': neural.minibatchParameters,
    'neural.adamParameters': neural.adamParameters,
    'neural.warmStart.models':
      neural.warmStart?.kind === 'previous' ? neural.warmStart.models : undefined
  });
  // Individual contributors check their own co-bound views. Here protect all retained results.
  validateDisjointWritableViews(id, destinations, {separateDispatches: true});
}

function getReportDestinations(
  prefix: string,
  {tiles, global, status}: GPURepresentationErrorReportOutput
): Record<string, GraphDataView> {
  return Object.fromEntries(
    Object.entries({tiles, global, status}).flatMap(([table, columns]) =>
      Object.entries(columns).map(([column, view]) => [`${prefix}.${table}.${column}`, view])
    )
  );
}
