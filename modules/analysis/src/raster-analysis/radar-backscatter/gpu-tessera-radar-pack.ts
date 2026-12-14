// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  TESSERA_NANO_MAXIMUM_OBSERVATIONS,
  TESSERA_NANO_MAXIMUM_PIXEL_COUNT,
  type TesseraNanoObservationStream
} from '../tessera-encoder/index';
import {
  captureRadarBand,
  captureRadarComplete,
  captureRadarGrid,
  TESSERA_RADAR_PACK_ID,
  validateRadarView
} from './radar-backscatter-parameters';
import {getTesseraRadarPackWGSL} from './tessera-radar-pack-kernels';

export type TesseraRadarAcquisition = {
  verticalCopolarized: GPURasterBufferBand<'float32'>;
  verticalCrossPolarized: GPURasterBufferBand<'float32'>;
};

export type GPUTesseraRadarPackOutput = {
  /** Packed float32 [pixel, acquisition, (VV, VH, day-of-year)]. */
  observations: GraphDataView<'float32'>;
  /** Packed uint32 [pixel, acquisition]. One when both bands and the day are usable. */
  mask: GraphDataView<'uint32'>;
  /** One certifies every slot was packed, including masked observations. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUTesseraRadarPackProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Convert linear RTC power to TESSERA scaled dB, or pass model-ready values through. */
  encoding: 'linear-rtc' | 'prepared';
  /** Co-registered VV and VH, one record per slot of a single orbit. */
  acquisitions: readonly TesseraRadarAcquisition[];
  /** One uint32 day per acquisition. A day outside 1–365 masks the whole slot for every pixel. */
  dayOfYear: GraphDataView<'uint32'>;
  output: GPUTesseraRadarPackOutput;
};

const RADAR_OBSERVATION_WIDTH = 3;

/**
 * Packs resident, co-registered VV and VH bands into one TESSERA Nano radar stream.
 * Linear RTC power is encoded as clamp(10000 + 4000 log10(power), 0, 32767), with zero encoded
 * as zero. The prepared route preserves model-ready values, including prestandardized values.
 * Producer bands that have no usable result must carry zero validity. Both band masks and the
 * calendar are checked on the GPU and missing slots receive a zero triplet and zero mask.
 *
 * Compile-time: the grid, encoding, acquisition count, band metadata and view topology.
 * Per-frame: day-of-year, band values and validity contents.
 */
export class GPUTesseraRadarPack implements GPUCommandNodeProducer {
  readonly id: string;
  readonly stream: Readonly<Required<TesseraNanoObservationStream>>;
  readonly estimatedCommandNodeCount: number;
  private readonly encoding: GPUTesseraRadarPackProps['encoding'];
  private readonly pixelCount: number;
  private readonly acquisitions: readonly {
    vertical: ReturnType<typeof captureRadarBand>;
    cross: ReturnType<typeof captureRadarBand>;
  }[];
  private readonly dayOfYear: GraphDataView<'uint32'>;
  private readonly complete: GraphDataView<'uint32'>;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUTesseraRadarPackProps) {
    validateRequirement(
      TESSERA_RADAR_PACK_ID,
      props && typeof props === 'object',
      'props must supply grid, encoding, acquisitions, dayOfYear and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'encoding',
      'acquisitions',
      'dayOfYear',
      'output'
    ]);
    this.id = fields.id ?? TESSERA_RADAR_PACK_ID;
    validateRequirement(
      this.id,
      fields.encoding === 'linear-rtc' || fields.encoding === 'prepared',
      "encoding must be 'linear-rtc' or 'prepared'"
    );
    this.encoding = fields.encoding;
    const {pixelCount} = captureRadarGrid(this.id, fields.grid);
    validateCapacity(this.id, 'grid pixel count', pixelCount, 1, TESSERA_NANO_MAXIMUM_PIXEL_COUNT);
    this.pixelCount = pixelCount;
    validateRequirement(
      this.id,
      Array.isArray(fields.acquisitions),
      'acquisitions must be an array'
    );
    const observationCount = fields.acquisitions.length;
    validateCapacity(
      this.id,
      'acquisitions.length',
      observationCount,
      1,
      TESSERA_NANO_MAXIMUM_OBSERVATIONS
    );
    validateCommandNodeBudget(this.id, observationCount);
    this.estimatedCommandNodeCount = observationCount;
    this.dayOfYear = fields.dayOfYear;
    validateRadarView(this.id, 'dayOfYear', this.dayOfYear, 'uint32', observationCount);
    const inputs: Record<string, GraphDataView | undefined> = {dayOfYear: this.dayOfYear};
    this.acquisitions = Array.from(fields.acquisitions, (source, acquisition) => {
      const path = `acquisitions[${acquisition}]`;
      validateRequirement(
        this.id,
        source && typeof source === 'object',
        `${path} must supply verticalCopolarized and verticalCrossPolarized bands`
      );
      const {verticalCopolarized, verticalCrossPolarized} = captureConstructionFields(source, [
        'verticalCopolarized',
        'verticalCrossPolarized'
      ]);
      const verticalPath = `${path}.verticalCopolarized`;
      const crossPath = `${path}.verticalCrossPolarized`;
      const vertical = captureRadarBand(this.id, verticalPath, verticalCopolarized, pixelCount);
      const cross = captureRadarBand(this.id, crossPath, verticalCrossPolarized, pixelCount);
      inputs[`${verticalPath}.storage.values`] = vertical.values;
      inputs[`${verticalPath}.validity`] = vertical.validity;
      inputs[`${crossPath}.storage.values`] = cross.values;
      inputs[`${crossPath}.validity`] = cross.validity;
      return {vertical, cross};
    });

    validateRequirement(
      this.id,
      fields.output && typeof fields.output === 'object',
      'output must supply observations, mask and status.complete'
    );
    const {observations, mask, status} = captureConstructionFields(fields.output, [
      'observations',
      'mask',
      'status'
    ]);
    const slotCount = pixelCount * observationCount;
    validateRadarView(
      this.id,
      'output.observations',
      observations,
      'float32',
      slotCount * RADAR_OBSERVATION_WIDTH
    );
    validateRadarView(this.id, 'output.mask', mask, 'uint32', slotCount);
    this.complete = captureRadarComplete(this.id, status);
    const outputs = {
      'output.observations': observations,
      'output.mask': mask,
      'output.status.complete': this.complete
    };
    validateDisjointWritableViews(this.id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(this.id, outputs, inputs);
    this.views = {...inputs, ...outputs};
    this.stream = Object.freeze({observationCount, observations, mask});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    const {observationCount, observations, mask} = this.stream;
    return this.acquisitions.map(({vertical, cross}, acquisition) => {
      const lastAcquisition = acquisition === observationCount - 1;
      return createWGSLKernelNode(graph, {
        id: `${this.id}-acquisition-${acquisition}`,
        operation: 'GPUTesseraRadarPack',
        invocationCount: this.pixelCount,
        constants: {
          ACQUISITION_COUNT: observationCount,
          ACQUISITION_INDEX: acquisition,
          ...(vertical.noDataValue === undefined ? {} : {VERTICAL_NO_DATA: vertical.noDataValue}),
          ...(cross.noDataValue === undefined ? {} : {CROSS_NO_DATA: cross.noDataValue})
        },
        bindings: [
          getWGSLKernelBinding('calendar', this.dayOfYear),
          getWGSLKernelBinding('verticalValues', vertical.values),
          getWGSLKernelBinding('crossValues', cross.values),
          ...(vertical.validity
            ? [getWGSLKernelBinding('verticalValidity', vertical.validity)]
            : []),
          ...(cross.validity ? [getWGSLKernelBinding('crossValidity', cross.validity)] : []),
          getWGSLKernelBinding('observations', observations, 'read_write'),
          getWGSLKernelBinding('mask', mask, 'read_write'),
          ...(lastAcquisition
            ? [getWGSLKernelBinding('isComplete', this.complete, 'read_write')]
            : [])
        ],
        ...getTesseraRadarPackWGSL({
          convertLinearPower: this.encoding === 'linear-rtc',
          hasVerticalValidity: Boolean(vertical.validity),
          hasCrossValidity: Boolean(cross.validity),
          hasVerticalNoData: vertical.noDataValue !== undefined,
          hasCrossNoData: cross.noDataValue !== undefined,
          lastAcquisition
        })
      });
    });
  }
}
