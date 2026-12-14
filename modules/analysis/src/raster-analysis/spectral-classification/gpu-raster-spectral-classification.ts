// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getAutomaticWGSLKernelWorkgroupSize} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterBand, snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getSpectralClassificationNodes} from './spectral-classification-kernels';
import {
  getSpectralMeanDigitLength,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CELLS,
  MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES,
  needsSpectralBandCanonicalization,
  SPECTRAL_CLASSIFICATION_ID,
  SPECTRAL_CLASSIFICATION_STATUS_FIELDS,
  SPECTRAL_GROUP_WORKGROUP_SIZE,
  SPECTRAL_RASTER_WORKGROUP_SIDE,
  type GPURasterSpectralClassificationMethod
} from './spectral-classification-parameters';

export type GPURasterSpectralClassificationStatus = GPUInvalidStatusPort &
  Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>;

export type GPURasterSpectralClassificationOutput = {
  /** Dense class ID or 0xffffffff, one per cell. */
  labels: GraphDataView<'uint32'>;
  /** Euclidean distance in calibrated units, or angle in radians. NaN for unclassified cells. */
  distance: GraphDataView<'float32'>;
  /** One for a classified cell, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Class-major means at class ID * bands.length + band index. Absent classes get NaNs. */
  mean: GraphDataView<'float32'>;
  /** Complete labelled training spectra per class, one per class ID. */
  classCounts: GraphDataView<'uint32'>;
  /**
   * Optional one-row uint32 destinations. invalidCount counts cells with missing bands.
   * unresolvedCount counts complete spectra with no eligible class, including
   * zero-length query spectra in spectral-angle mode.
   */
  status?: GPURasterSpectralClassificationStatus;
};

export type GPURasterSpectralClassificationProps = {
  id?: string;
  /** A single resident grid. All bands and zone labels must already be aligned to it. */
  grid: GPURasterMetadata;
  /** Ordered bands. Each band's scale and offset convert its stored samples to spectral units. */
  bands: readonly GPURasterBand[];
  /** A packed training class ID per cell. Codes outside [0, classCount) mark unlabelled cells. */
  zones: GraphDataView<'uint32'>;
  /** Number of dense class rows. */
  classCount: number;
  method: GPURasterSpectralClassificationMethod;
  /** Separate caller-owned buffers, disjoint from the source bands and zones. */
  output: GPURasterSpectralClassificationOutput;
};

/**
 * Fits one arithmetic mean spectrum per labelled class and classifies every complete spectrum,
 * including training cells. A masked, raw NoData, or nonfinite calibrated band excludes the
 * entire spectrum from both fitting and prediction. Empty classes are skipped. Zero spectra and
 * zero class means participate in Euclidean distance; spectral angle is undefined for either.
 * Class means are rounded to float32 after exact sums and division. Angular directions can
 * lose subnormal components on the device. Equal computed scores select the smallest class ID.
 * Euclidean scores outside finite float32 range publish +Infinity while retaining the winning
 * label. Published distances alone cannot rank results once they reach +Infinity.
 *
 * Compile-time: method, grid, classCount, band order and metadata, and view layouts. Per-frame:
 * all view contents. This uses row-major cell order without reading world coordinates.
 */
export class GPURasterSpectralClassification implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterSpectralClassificationProps>;
  private readonly cellCount: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPURasterSpectralClassificationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'bands',
      'zones',
      'classCount',
      'method',
      'output'
    ]);
    const id = captured.id ?? SPECTRAL_CLASSIFICATION_ID;
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(
      id,
      'grid cell count',
      cellCount,
      1,
      MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CELLS
    );
    validateCapacity(
      id,
      'bands length',
      captured.bands.length,
      1,
      MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_BANDS
    );
    validateCapacity(
      id,
      'classCount',
      captured.classCount,
      1,
      MAXIMUM_RASTER_SPECTRAL_CLASSIFICATION_CLASSES
    );
    validateRequirement(
      id,
      captured.method === 'minimum-distance' || captured.method === 'spectral-angle',
      'method must be minimum-distance or spectral-angle'
    );
    const bands = Object.freeze(
      captured.bands.map(band => Object.freeze(snapshotRasterBand(band)))
    );
    const outputFields = captureConstructionFields(captured.output, [
      'labels',
      'distance',
      'validity',
      'mean',
      'classCounts',
      'status'
    ]);
    const output = Object.freeze({
      ...outputFields,
      status: outputFields.status
        ? captureWritableStatusFields(
            id,
            outputFields.status,
            SPECTRAL_CLASSIFICATION_STATUS_FIELDS
          )
        : undefined
    });
    const props = Object.freeze({...captured, grid, bands, output});
    validateSinglePackedView(props.zones, ['uint32'], `${id} zones`);
    validateViewLength(id, 'zones', props.zones, cellCount);
    for (const [bandIndex, band] of bands.entries()) {
      const name = `bands[${bandIndex}]`;
      for (const field of ['scale', 'offset', 'noDataValue'] as const) {
        const value = band[field];
        if (value === undefined || (field === 'noDataValue' && band.format !== 'float32')) continue;
        validateRequirement(
          id,
          (field === 'noDataValue' && Number.isNaN(value)) || Number.isFinite(Math.fround(value)),
          `${name}.${field} must fit in finite float32${field === 'noDataValue' ? ' or be NaN' : ''}`
        );
      }
      new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
      validateRequirement(
        id,
        band.storage.kind !== 'texture' ||
          Boolean(band.storage.view.texture.usage & Texture.SAMPLE),
        `${name}.storage.view.texture.usage must include Texture.SAMPLE`
      );
    }
    for (const [name, view, format, length] of [
      ['labels', output.labels, 'uint32', cellCount],
      ['distance', output.distance, 'float32', cellCount],
      ['validity', output.validity, 'uint32', cellCount],
      ['mean', output.mean, 'float32', captured.classCount * bands.length],
      ['classCounts', output.classCounts, 'uint32', captured.classCount]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, length);
    }
    for (const name of SPECTRAL_CLASSIFICATION_STATUS_FIELDS) {
      const view = output.status?.[name];
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
        validateViewLength(id, `output.status.${name}`, view, 1);
      }
    }
    const inputs = Object.fromEntries([
      ['zones', props.zones] as const,
      ...bands.flatMap((band, bandIndex) => [
        [
          `bands[${bandIndex}].storage.values`,
          band.storage.kind === 'buffer' ? band.storage.values : undefined
        ] as const,
        [`bands[${bandIndex}].validity`, band.validity] as const
      ])
    ]);
    const outputs = this.getOutputViews(output);
    const views = Object.freeze({...inputs, ...outputs});
    for (const [name, view] of Object.entries(views)) {
      if (!view) continue;
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const seenOutputs: Record<string, GraphDataView | undefined> = {};
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, seenOutputs);
      seenOutputs[name] = view;
    }

    // Per band: optional canonicalization, packing, and three exact-mean passes.
    // The grouped count and each optional status have two passes each.
    this.estimatedCommandNodeCount =
      4 +
      5 * bands.length +
      Number(captured.method === 'spectral-angle') +
      2 * SPECTRAL_CLASSIFICATION_STATUS_FIELDS.filter(name => output.status?.[name]).length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = props;
    this.cellCount = cellCount;
    this.views = views;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {limits} = graph.device;
    validateGraphChunkBindingRanges(graph, id, this.views);
    for (const [bandIndex, band] of props.bands.entries()) {
      validateRequirement(
        id,
        band.storage.kind !== 'texture' || band.storage.view.texture.graph === graph,
        `bands[${bandIndex}].storage.view must belong to the target graph`
      );
    }
    validateMaximumCount(
      id,
      'classification storage buffers',
      props.output.status?.unresolvedCount ? 8 : 7,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const maximumGroups = limits.maxComputeWorkgroupsPerDimension;
    if (props.bands.some(needsSpectralBandCanonicalization)) {
      for (const name of ['width', 'height'] as const) {
        validateMaximumCount(
          id,
          `grid.${name} raster calibration workgroups`,
          Math.ceil(props.grid[name] / SPECTRAL_RASTER_WORKGROUP_SIDE),
          maximumGroups,
          'maxComputeWorkgroupsPerDimension'
        );
      }
      validateMaximumCount(
        id,
        'raster calibration workgroup height',
        SPECTRAL_RASTER_WORKGROUP_SIDE,
        limits.maxComputeWorkgroupSizeY,
        'maxComputeWorkgroupSizeY'
      );
      if (
        props.bands.some(
          band => band.storage.kind === 'buffer' && needsSpectralBandCanonicalization(band)
        )
      ) {
        validateMaximumCount(
          id,
          'raster calibration workgroup storage',
          SPECTRAL_RASTER_WORKGROUP_SIDE ** 2 * 2 * Uint32Array.BYTES_PER_ELEMENT,
          limits.maxComputeWorkgroupStorageSize,
          'maxComputeWorkgroupStorageSize'
        );
      }
    }
    if (props.bands.some(band => band.storage.kind === 'texture')) {
      validateMaximumCount(
        id,
        'raster calibration sampled textures',
        1,
        limits.maxSampledTexturesPerShaderStage,
        'maxSampledTexturesPerShaderStage'
      );
    }
    for (const limit of [
      'maxComputeWorkgroupSizeX',
      'maxComputeInvocationsPerWorkgroup'
    ] as const) {
      validateMaximumCount(
        id,
        'classCounts grouped reduction workgroup size',
        SPECTRAL_GROUP_WORKGROUP_SIZE,
        limits[limit],
        limit
      );
    }
    validateMaximumCount(
      id,
      'classCounts grouped reduction workgroup storage',
      props.classCount * Uint32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize,
      'maxComputeWorkgroupStorageSize'
    );
    const meanDigitLength = getSpectralMeanDigitLength(props.classCount);
    const largestInvocationCount = Math.max(cellCount, meanDigitLength);
    validateMaximumCount(
      id,
      'classification linear dispatch workgroups',
      Math.ceil(
        largestInvocationCount / getAutomaticWGSLKernelWorkgroupSize(largestInvocationCount)
      ),
      maximumGroups ** 3,
      'three-dimensional maxComputeWorkgroupsPerDimension'
    );
    validateRasterStorageBindings(graph, id, [], {
      spectra: cellCount * props.bands.length * Float32Array.BYTES_PER_ELEMENT,
      'one cell plane': cellCount * Uint32Array.BYTES_PER_ELEMENT,
      'class mean digits': meanDigitLength * Int32Array.BYTES_PER_ELEMENT,
      'class directions': props.classCount * props.bands.length * Float32Array.BYTES_PER_ELEMENT
    });
    return getSpectralClassificationNodes(graph, `${id}-internal`, props, cellCount);
  }

  private getOutputViews(
    output: GPURasterSpectralClassificationOutput
  ): Record<string, GraphDataView | undefined> {
    return {
      'output.labels': output.labels,
      'output.distance': output.distance,
      'output.validity': output.validity,
      'output.mean': output.mean,
      'output.classCounts': output.classCounts,
      'output.status.invalidCount': output.status?.invalidCount,
      'output.status.unresolvedCount': output.status?.unresolvedCount
    };
  }
}
