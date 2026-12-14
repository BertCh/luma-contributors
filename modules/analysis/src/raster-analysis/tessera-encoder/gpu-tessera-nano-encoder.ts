// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  buildTesseraNanoNodes,
  getTesseraNanoViewMaps,
  TESSERA_NANO_COMMAND_NODE_BUDGET
} from './tessera-nano-nodes';
import {
  captureTesseraNanoConfiguration,
  TESSERA_NANO_EMBEDDING_DIMENSIONS,
  type TesseraNanoWeightLayout
} from './tessera-nano-parameters';

/** Packed observations in pixel-major, acquisition-major order. */
export type TesseraNanoObservationStream = {
  /** Number of acquisition slots per pixel. Omit an empty stream. */
  observationCount: number;
  /** One scalar row per band, followed by one raw integer day-of-year (1–365) as float32. */
  observations: GraphDataView<'float32'>;
  /**
   * One flag per pixel and acquisition slot (0 = missing, nonzero = observed).
   * When omitted, optical slots are all observed and radar slots with two zero bands are missing.
   */
  mask?: GraphDataView<'uint32'>;
};

/** Optical observation stream. Set the mask to zero for cloudy or missing slots. */
export type TesseraNanoSentinel2Stream = TesseraNanoObservationStream;

export type GPUTesseraNanoEncoderOutput = {
  /** Pixel-major [pixelCount, 128] float32, NaN throughout an invalid pixel. */
  vectors: GraphDataView<'float32'>;
  /** One flag per pixel. One means a finite vector was produced from at least one observation. */
  validity: GraphDataView<'uint32'>;
  /** Number of pixels with zero validity for this submission. */
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
  /**
   * Optional signed int8 components, packed four per word, lowest byte first.
   * Pass output.validity as the decoder mask. Use different buffers from vectors and validity.
   */
  quantized?: {
    /** [pixelCount, 32] uint32. Invalid pixels are filled with -128 bytes. */
    words: GraphDataView<'uint32'>;
    /** One float32 max(abs(vector), 1e-12) / 127 per pixel. Invalid pixels have zero scale. */
    scales: GraphDataView<'float32'>;
  };
};

export type GPUTesseraNanoEncoderProps = {
  id?: string;
  pixelCount: number;
  /** L2A DN in B04, B02, B03, B08, B8A, B05, B06, B07, B11, B12 order, then day-of-year. */
  sentinel2?: TesseraNanoSentinel2Stream;
  /** RTC VV, VH, then day-of-year. Supply a mask to retain observed zero pairs. */
  sentinel1Ascending?: TesseraNanoObservationStream;
  /** RTC VV, VH, then day-of-year. Appended after ascending before temporal binning. */
  sentinel1Descending?: TesseraNanoObservationStream;
  /** Set false for prestandardized bands. Use radar masks when observed bands can both be zero. */
  standardize?: boolean;
  /** One packed graph view over the caller's float32 weight buffer. */
  weights: GraphDataView<'float32'>;
  weightLayout: TesseraNanoWeightLayout;
  output: GPUTesseraNanoEncoderOutput;
};

/**
 * Encodes independent, co-registered pixel rows with the TESSERA v2 Nano architecture.
 * Day-of-year is an annual model feature, in a fixed ordinal encoding; no spatial coordinates
 * or time-axis arithmetic participate. Input rows follow the containing raster's pixel order.
 * Every vector contains all 128 coordinates. Matryoshka prefixes preserve that row stride.
 *
 * Per-frame: input, mask and weight view contents.
 * Compile-time: ID, pixel count, acquisition capacities, weight layout, standardization and ports.
 */
export class GPUTesseraNanoEncoder implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly options: GPUTesseraNanoEncoderProps;

  constructor(props: GPUTesseraNanoEncoderProps) {
    const construction = captureTesseraNanoConfiguration(props);
    const {
      id,
      pixelCount,
      sentinel2,
      sentinel1Ascending,
      sentinel1Descending,
      weightLayout,
      output
    } = construction;
    this.id = id;
    validateStreamView(id, 'sentinel2', sentinel2, pixelCount, 11);
    validateStreamView(id, 'sentinel1Ascending', sentinel1Ascending, pixelCount, 3);
    validateStreamView(id, 'sentinel1Descending', sentinel1Descending, pixelCount, 3);
    validateView(id, 'weights', construction.weights, 'float32', weightLayout.elementCount);
    const {status, quantized} = output;
    validateView(
      id,
      'output.vectors',
      output.vectors,
      'float32',
      pixelCount * TESSERA_NANO_EMBEDDING_DIMENSIONS
    );
    validateView(id, 'output.validity', output.validity, 'uint32', pixelCount);
    validateView(id, 'output.status.invalidCount', status.invalidCount, 'uint32', 1);
    if (quantized !== undefined) {
      validateView(
        id,
        'output.quantized.words',
        quantized.words,
        'uint32',
        (pixelCount * TESSERA_NANO_EMBEDDING_DIMENSIONS) / 4
      );
      validateView(id, 'output.quantized.scales', quantized.scales, 'float32', pixelCount);
    }

    this.options = construction;
    const {inputs, outputs} = getTesseraNanoViewMaps(this.options);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    if (quantized) {
      // Quantization reads the encoder outputs and writes the codec outputs in the same dispatch.
      validateGraphOutputsDisjointFromInputs(
        id,
        {
          'output.quantized.words': quantized.words,
          'output.quantized.scales': quantized.scales
        },
        {'output.vectors': output.vectors, 'output.validity': output.validity}
      );
    }
    this.estimatedCommandNodeCount = pixelCount === 0 ? 1 : TESSERA_NANO_COMMAND_NODE_BUDGET;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {inputs, outputs} = getTesseraNanoViewMaps(this.options);
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    return buildTesseraNanoNodes(graph, this.id, this.options);
  }
}

function validateStreamView(
  id: string,
  name: string,
  stream: TesseraNanoObservationStream | undefined,
  pixelCount: number,
  rowWidth: number
): void {
  if (stream === undefined) return;
  validateView(
    id,
    `${name}.observations`,
    stream.observations,
    'float32',
    pixelCount * stream.observationCount * rowWidth
  );
  if (stream.mask !== undefined) {
    validateView(id, `${name}.mask`, stream.mask, 'uint32', pixelCount * stream.observationCount);
  }
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}
