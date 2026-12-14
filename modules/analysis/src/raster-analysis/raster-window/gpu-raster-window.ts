// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import type {NumericRasterData} from '@loaders.gl/core/loader-utils';
import {Buffer} from '@luma.gl/core/api';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {captureWritableStatusFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {packRasterWindow} from './raster-window-data';
import {
  planRasterWindow,
  RASTER_WINDOW_ID,
  RASTER_WINDOW_WORD_BYTES,
  type RasterWindowDescription,
  type RasterWindowOptions
} from './raster-window-parameters';

export type GPURasterWindowBandOutput = {
  values: GraphDataView<GPURasterScalarFormat>;
  validity: GraphDataView<'uint32'>;
};

/** Caller-owned, exact-length packed views in the selected band order. */
export type GPURasterWindowOutput = {
  bands: readonly GPURasterWindowBandOutput[];
  /** `complete = 1` certifies publication of this clipped window, including invalid cells. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPURasterWindowProps = {
  id?: string;
  raster: NumericRasterData;
  window?: RasterWindowOptions;
  output: GPURasterWindowOutput;
};

/**
 * Maps one decoded loaders.gl raster window to buffer-backed `GPURaster` bands.
 * Compile-time: payload contents and metadata, window options, all destination views.
 * Per-frame: none. Every encoding copies the same snapshot into the graph's current buffers.
 * Integer samples retain their signedness and bits. Float64 rounds once to float32. Raw samples
 * and calibration remain separate; validity records nodata, masks, alpha and nonfinite samples.
 * Add this producer before the consumers of its bands. The compiled graph owns the copy source.
 */
export class GPURasterWindow implements GPUCommandNodeProducer {
  readonly id: string;
  readonly description: RasterWindowDescription;
  readonly raster: GPURaster;
  readonly status: Readonly<GPURasterWindowOutput['status']>;

  private readonly staging: ArrayBuffer;
  private readonly destinations: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPURasterWindowProps) {
    const {id = RASTER_WINDOW_ID, raster, window = {}, output} = props;
    const {description, alphaBand, uploadBytes, payload} = planRasterWindow(raster, window, id);
    const {bands, grid, pixelCount} = description;
    const bandDestinations = output?.bands;
    validateRequirement(
      id,
      Array.isArray(bandDestinations),
      'output.bands must be an array of destinations'
    );
    const outputBands: GPURasterWindowBandOutput[] = [...bandDestinations];
    const status = output.status;
    validateRequirement(
      id,
      outputBands.length === bands.length,
      `output.bands must provide ${bands.length} band destinations in selected order`
    );
    validateRequirement(
      id,
      status != null && typeof status === 'object',
      'output.status must provide the complete destination'
    );
    const capturedStatus = captureWritableStatusFields(id, status, ['complete']);
    const {complete} = capturedStatus;
    validateDestination(id, 'output.status.complete', complete, 'uint32', 1);
    const destinations: Record<string, GraphDataView> = {};
    const rasterBands = bands.map(({id: bandId, format, scale, offset}, index) => {
      const bandOutput = outputBands[index];
      validateRequirement(
        id,
        bandOutput != null,
        `output.bands[${index}] must provide values and validity`
      );
      const {values, validity} = bandOutput;
      const valuesName = `output.bands[${index}].values`;
      const validityName = `output.bands[${index}].validity`;
      validateDestination(id, valuesName, values, format, pixelCount);
      validateDestination(id, validityName, validity, 'uint32', pixelCount);
      destinations[valuesName] = values;
      destinations[validityName] = validity;
      // The value view was checked against the band's exact scalar format above.
      return Object.freeze({
        id: bandId,
        format,
        scale,
        offset,
        validity,
        storage: Object.freeze({kind: 'buffer', values})
      }) as GPURasterBufferBand;
    });
    destinations['output.status.complete'] = complete;
    for (const [name, view] of Object.entries(destinations)) {
      validateRequirement(
        id,
        view.buffer.graph === complete.buffer.graph,
        `${name} must belong to the same graph as output.status.complete`
      );
    }
    validateDisjointWritableViews(id, destinations, {separateDispatches: true});
    validateWritableImportHandles(id, destinations, {});

    this.id = id;
    this.description = description;
    this.raster = new GPURaster({id, metadata: grid, bands: Object.freeze(rasterBands)});
    this.status = capturedStatus;
    this.destinations = Object.freeze(destinations);
    this.staging = packRasterWindow(payload, description, alphaBand, uploadBytes);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, destinations, staging} = this;
    validateGraphChunkBindingRanges(graph, id, destinations);
    validateMaximumCount(
      id,
      'staging byteLength',
      staging.byteLength,
      graph.device.limits.maxBufferSize
    );
    const views = Object.values(destinations);
    let sourceOffset = 0;
    const copies = views.map(view => {
      const size = view.length * RASTER_WINDOW_WORD_BYTES;
      const copy = {view, size, sourceOffset};
      sourceOffset += size;
      return copy;
    });
    return [
      {
        type: 'copy',
        id: `${id}-upload`,
        resources: views.map(buffer => ({buffer, usage: 'copy-destination'})),
        workload: {
          operation: 'GPURasterWindow',
          commandCount: copies.length,
          readByteLength: staging.byteLength,
          writeByteLength: staging.byteLength
        },
        compile: ({device}) => {
          const sourceBuffer = device.createBuffer({
            id: `${id}-internal-window-staging`,
            usage: Buffer.COPY_SRC,
            data: staging
          });
          return {
            encode: ({commandEncoder, getBuffer}) => {
              for (const {view, size, sourceOffset} of copies) {
                commandEncoder.copyBufferToBuffer({
                  sourceBuffer,
                  sourceOffset,
                  destinationBuffer: getBuffer(view),
                  destinationOffset: view.byteOffset,
                  size
                });
              }
            },
            destroy: () => sourceBuffer.destroy()
          };
        }
      } satisfies GPUCommandGraphCopyNode<Parameters>
    ];
  }
}

function validateDestination(
  id: string,
  name: string,
  view: GraphDataView,
  format: GPURasterScalarFormat,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  validateRequirement(
    id,
    (view.buffer.usage & usage) === usage,
    `${name} buffer usage must include Buffer.STORAGE and Buffer.COPY_DST`
  );
}
