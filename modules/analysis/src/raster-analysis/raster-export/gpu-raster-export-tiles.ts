// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPURasterCategoricalOverview,
  GPURasterOverview,
  type GPURasterBufferBand,
  type GPURasterMetadata,
  type GPURasterPixelBounds,
  type GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import {importGraphBuffer} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {RasterWindow} from '../raster-window-planning/index';
import {createRasterExportPreparationNode} from './raster-export-kernels';
import {
  planRasterExport,
  RASTER_EXPORT_STATUS_COMPLETE,
  RASTER_EXPORT_STATUS_OVERFLOW,
  RASTER_EXPORT_SUM_MAGNITUDE_LIMIT,
  RASTER_EXPORT_WORD_BYTES,
  type GPURasterExportTilesProps
} from './raster-export-parameters';

type RasterExportTileGeometry = {
  readonly level: number;
  /** Level-space half-open rectangle [left, top, right, bottom]. */
  readonly corePixelBounds: GPURasterPixelBounds;
  /** Pixel-to-world affine with its origin at this tile's first pixel. */
  readonly affine: GPURasterMetadata['affine'];
  /** Packed row-major 0/1 validity mask, with one word for each value. */
  readonly validity: Uint32Array;
};

export type GPURasterExportLevel = Readonly<GPURasterMetadata> & {
  readonly level: number;
  /** Planned dimensions before clipping the final column or row. */
  readonly coreWidth: number;
  readonly coreHeight: number;
  readonly tileCount: number;
};

export type GPURasterExportTile = RasterExportTileGeometry &
  (
    | {readonly format: 'float32'; readonly values: Float32Array}
    | {readonly format: 'uint32'; readonly values: Uint32Array}
    | {readonly format: 'sint32'; readonly values: Int32Array}
  );

/**
 * Yields a resident result band's tiles in level order, row-major within each level.
 * Construction fixes the band layout, grid, tiling budget and policies. Buffer contents are
 * read at iteration time. The caller submits the source producers first and keeps the source
 * buffers alive and stable through iteration. A completed iteration exports every planned tile.
 *
 * The iterator owns no GPU resources across a yield. The consumer owns the returned CPU snapshots.
 * The budget covers one tile's buffers and snapshot. Retained snapshots and the borrowed source
 * buffers are outside the budget. One iteration may be active on an instance.
 */
export class GPURasterExportTiles implements AsyncIterable<GPURasterExportTile> {
  readonly id: string;
  /** Global metadata in level order, including affine, dimensions and CRS. */
  readonly levels: readonly GPURasterExportLevel[];
  /** Maximum compute pass count for one tile submission. */
  readonly estimatedCommandNodeCount: number;
  /** Conservative maximum accounted bytes for one tile over the planned levels. */
  readonly reservedByteLength: number;

  private readonly plan: ReturnType<typeof planRasterExport>;
  private iterating = false;

  constructor(props: GPURasterExportTilesProps) {
    this.plan = planRasterExport(props);
    this.id = this.plan.id;
    this.levels = Object.freeze(
      this.plan.levels.map(({windows}, level) =>
        Object.freeze({
          ...windows.grid,
          level,
          coreWidth: windows.coreWidth,
          coreHeight: windows.coreHeight,
          tileCount: windows.windowCount
        })
      )
    );
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    this.reservedByteLength = Math.max(
      ...this.plan.levels.map(({windows}) => windows.reservedByteLength)
    );
  }

  async *[Symbol.asyncIterator](): AsyncGenerator<GPURasterExportTile, void, unknown> {
    if (this.iterating) {
      throw new Error(`${this.id} permits one active iterator at a time`);
    }
    this.iterating = true;
    try {
      for (const [level, {windows}] of this.plan.levels.entries()) {
        for (let windowIndex = 0; windowIndex < windows.windowCount; windowIndex++) {
          yield await this.readWindow(level, windows.getWindow(windowIndex));
        }
      }
    } finally {
      this.iterating = false;
    }
  }

  private async readWindow(level: number, window: RasterWindow): Promise<GPURasterExportTile> {
    const {band, device, grid, levels, policy, valuesBuffer, validityBuffer} = this.plan;
    const {scaleFromBase} = levels[level];
    const [left, top, right, bottom] = window.corePixelBounds;
    const sourceLeft = left * scaleFromBase[0];
    const sourceTop = top * scaleFromBase[1];
    const sourceWidth = Math.min(grid.width, right * scaleFromBase[0]) - sourceLeft;
    const sourceHeight = Math.min(grid.height, bottom * scaleFromBase[1]) - sourceTop;

    const graph = new GPUCommandGraph(device, {id: this.id});
    const buffers: Buffer[] = [];
    let compiled: ReturnType<typeof graph.compile> | undefined;
    let encoder: CommandEncoder | undefined;

    function allocate(name: string, byteLength: number, usage: number): Buffer {
      const buffer = device.createBuffer({id: `${graph.id}-internal-${name}`, byteLength, usage});
      buffers.push(buffer);
      return buffer;
    }

    function createView<Format extends GPURasterScalarFormat>(
      name: string,
      format: Format,
      length: number,
      extraUsage = 0
    ) {
      const buffer = allocate(name, length * RASTER_EXPORT_WORD_BYTES, Buffer.STORAGE | extraUsage);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
    }

    try {
      const sourceCellCount = sourceWidth * sourceHeight;
      const source = createView('source-values', band.format, sourceCellCount, Buffer.COPY_DST);
      const sourceValidity =
        band.format === 'float32' || validityBuffer
          ? createView('source-validity', 'uint32', sourceCellCount, Buffer.COPY_DST)
          : undefined;
      const status = device.createBuffer({
        id: `${this.id}-internal-status`,
        data: Uint32Array.of(RASTER_EXPORT_STATUS_COMPLETE),
        usage: Buffer.COPY_SRC | (band.format === 'float32' ? Buffer.STORAGE : 0)
      });
      buffers.push(status);
      // Each destination view keeps the captured native band format.
      let input = {
        ...band,
        storage: {kind: 'buffer', values: source.view},
        validity: sourceValidity?.view
      } as GPURasterBufferBand;
      const maximumCoverage = scaleFromBase[0] * scaleFromBase[1];
      if (band.format === 'float32' && sourceValidity) {
        const sourceWords = graph.createDataView(source.view.buffer, {
          format: 'uint32',
          length: sourceCellCount
        });
        graph.add(
          createRasterExportPreparationNode(
            graph,
            this.id,
            band,
            sourceWords,
            sourceValidity.view,
            importGraphBuffer(graph, 'tile-status', status, 'uint32'),
            maximumCoverage
          )
        );
        // The packed copy now contains calibrated, finite words and a canonical mask.
        input = {
          ...input,
          noDataValue: undefined,
          scale: undefined,
          offset: undefined
        };
      }
      // The cropped source starts on the coarsest tile's lattice. Its origin is an exact multiple
      // of every intervening scale. Kernels use local indices, and the planner supplies the affine.
      let metadata: GPURasterMetadata = {...grid, width: sourceWidth, height: sourceHeight};
      let sum: GraphDataView<'float32'> | undefined;
      let validCount: GraphDataView<'uint32'> | undefined;
      let maximumInputValidCount = 1;
      const lastStage = Math.max(1, level);
      let tileValues: Buffer;
      let tileValidity: Buffer;

      for (let stage = 1; ; stage++) {
        const scale = levels[level === 0 ? 0 : stage].scaleFromPrevious;
        const width = Math.ceil(metadata.width / scale[0]);
        const height = Math.ceil(metadata.height / scale[1]);
        const cellCount = width * height;
        const finalStage = stage === lastStage;
        const usage = finalStage ? Buffer.COPY_SRC : 0;
        const validity = createView(`stage-${stage}-validity`, 'uint32', cellCount, usage);
        const pass = {
          id: `${this.id}-overview-${stage}`,
          metadata,
          scale,
          sourcePixelOrigin: [0, 0] as const,
          outputValidity: validity.view
        };
        let values: Buffer;
        let valueView: GraphDataView<GPURasterScalarFormat>;
        if (input.format === 'float32') {
          const output = createView(`stage-${stage}-values`, 'float32', cellCount, usage);
          const outputSum = createView(`stage-${stage}-sum`, 'float32', cellCount);
          const outputCount = createView(`stage-${stage}-valid-count`, 'uint32', cellCount);
          const overview = new GPURasterOverview({
            ...pass,
            input,
            inputSum: sum,
            inputValidCount: validCount,
            maximumInputValidCount,
            output: output.view,
            sum: outputSum.view,
            validCount: outputCount.view
          });
          overview.addToGraph(graph);
          metadata = overview.metadata;
          sum = outputSum.view;
          validCount = outputCount.view;
          maximumInputValidCount *= scale[0] * scale[1];
          values = output.buffer;
          valueView = output.view;
        } else {
          const output = createView(`stage-${stage}-values`, input.format, cellCount, usage);
          const overview = new GPURasterCategoricalOverview<'uint32' | 'sint32'>({
            ...pass,
            input,
            policy,
            output: output.view
          });
          overview.addToGraph(graph);
          metadata = overview.metadata;
          values = output.buffer;
          valueView = output.view;
        }
        if (finalStage) {
          tileValues = values;
          tileValidity = validity.buffer;
          break;
        }
        // Overviews are already calibrated and have their own validity. Raw nodata never
        // participates in a later pass, even if the calibrated result equals the old sentinel.
        input = {
          id: band.id,
          format: band.format,
          storage: {kind: 'buffer', values: valueView},
          validity: validity.view
        } as GPURasterBufferBand;
      }

      const tileCellCount = window.coreGrid.width * window.coreGrid.height;
      const planeByteLength = tileCellCount * RASTER_EXPORT_WORD_BYTES;
      const statusByteOffset = 2 * planeByteLength;
      const staging = allocate(
        'readback',
        statusByteOffset + RASTER_EXPORT_WORD_BYTES,
        Buffer.MAP_READ | Buffer.COPY_DST
      );

      compiled = graph.compile();
      const commandEncoder = device.createCommandEncoder({id: `${this.id}-tile`});
      encoder = commandEncoder;
      const copySource = (sourceBuffer: Buffer, byteOffset: number, destinationBuffer: Buffer) => {
        // Whole scanlines are contiguous. Otherwise copy precisely one span from each scanline.
        const contiguous = sourceWidth === grid.width;
        const rowStep = contiguous ? sourceHeight : 1;
        for (let row = 0; row < sourceHeight; row += rowStep) {
          const sourceElement = (sourceTop + row) * grid.width + sourceLeft;
          commandEncoder.copyBufferToBuffer({
            sourceBuffer,
            sourceOffset: byteOffset + sourceElement * RASTER_EXPORT_WORD_BYTES,
            destinationBuffer,
            destinationOffset: row * sourceWidth * RASTER_EXPORT_WORD_BYTES,
            size: rowStep * sourceWidth * RASTER_EXPORT_WORD_BYTES
          });
        }
      };
      copySource(valuesBuffer, band.storage.values.byteOffset, source.buffer);
      if (validityBuffer && band.validity && sourceValidity) {
        copySource(validityBuffer, band.validity.byteOffset, sourceValidity.buffer);
      }
      compiled.encode(commandEncoder, {parameters: undefined});
      commandEncoder.copyBufferToBuffer({
        sourceBuffer: tileValues,
        destinationBuffer: staging,
        size: planeByteLength
      });
      commandEncoder.copyBufferToBuffer({
        sourceBuffer: tileValidity,
        destinationBuffer: staging,
        destinationOffset: planeByteLength,
        size: planeByteLength
      });
      // A discarded command buffer leaves the zero-initialized staging tail untouched.
      commandEncoder.copyBufferToBuffer({
        sourceBuffer: status,
        destinationBuffer: staging,
        destinationOffset: statusByteOffset,
        size: RASTER_EXPORT_WORD_BYTES
      });
      device.submit(commandEncoder.finish());
      // readAsync copies mapped bytes, so the typed views survive destruction of all GPU buffers.
      const bytes = await staging.readAsync();
      const [statusWord] = new Uint32Array(bytes.buffer, bytes.byteOffset + statusByteOffset, 1);
      if (!(statusWord & RASTER_EXPORT_STATUS_COMPLETE)) {
        throw new Error(`${this.id} level ${level} tile submission did not complete`);
      }
      if (statusWord & RASTER_EXPORT_STATUS_OVERFLOW) {
        const maximumMagnitude = RASTER_EXPORT_SUM_MAGNITUDE_LIMIT / maximumCoverage;
        throw new Error(
          `${this.id} level ${level} tile overflow: calibrated input magnitude must be at most ${maximumMagnitude}`
        );
      }
      const geometry: RasterExportTileGeometry = {
        level,
        affine: window.coreGrid.affine,
        corePixelBounds: window.corePixelBounds,
        validity: new Uint32Array(bytes.buffer, bytes.byteOffset + planeByteLength, tileCellCount)
      };
      const {format} = band;
      switch (format) {
        case 'float32':
          return {
            ...geometry,
            format: 'float32',
            values: new Float32Array(bytes.buffer, bytes.byteOffset, tileCellCount)
          };
        case 'sint32':
          return {
            ...geometry,
            format: 'sint32',
            values: new Int32Array(bytes.buffer, bytes.byteOffset, tileCellCount)
          };
        case 'uint32':
          return {
            ...geometry,
            format: 'uint32',
            values: new Uint32Array(bytes.buffer, bytes.byteOffset, tileCellCount)
          };
        default:
          throw new Error(`${this.id} cannot export raster format ${format satisfies never}`);
      }
    } finally {
      try {
        encoder?.destroy();
      } finally {
        try {
          compiled?.destroy();
        } finally {
          for (const buffer of buffers) buffer.destroy();
        }
      }
    }
  }
}
