// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  GPURasterNeighborhood,
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  captureGraphCommandNodes,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../raster-band-utils';
import {validateRasterExpansionBand} from '../raster-expansion-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {createRasterCountNodes} from '../remote-sensing/raster-kernel-utils';
import {
  resolveBandCalibration,
  type GPURasterBandCalibrationEncoding,
  type NativeBandCalibration
} from './band-calibration-encoding';
import {
  createNativeBandCalibrationNode,
  createSentinelReflectanceTextureNode
} from './band-calibration-kernels';

const OPERATION = 'GPURasterBandCalibration';

export type GPURasterBandCalibrationOutput = {
  /** Caller-owned packed float32 reflectance. Invalid cells contain quiet NaN. */
  values: GraphDataView<'float32'>;
  /** Caller-owned packed uint32 flags. One means usable reflectance, zero means missing. */
  validity: GraphDataView<'uint32'>;
  /** Optional invalidCount is the number of zero output flags in this submission. */
  status?: GPUInvalidStatusPort;
};

export type GPURasterBandCalibrationProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GPURasterBand;
  encoding: GPURasterBandCalibrationEncoding;
  output: GPURasterBandCalibrationOutput;
};

type BandConversion =
  | {kind: 'native'; calibration: NativeBandCalibration}
  | {
      kind: 'sentinel';
      producer: GPURasterNeighborhood | GPURasterTextureToBuffer;
      textureReflectanceGain: number;
    };

/**
 * Materializes dimensionless reflectance on the input grid. Native nodata and zero input
 * validity flags invalidate a cell before interpreting it as reflectance. Finite negative,
 * zero and above-one reflectance are preserved. The output band borrows the caller's two
 * destinations and carries no source scale, offset or raw nodata sentinel.
 *
 * Compile-time: grid, stored encoding and band metadata, view layouts and optional bindings.
 * Per-frame: contents of the input values and validity. Calibration coefficients belong to
 * the stored asset's band metadata and are captured once. Asset arithmetic requires the
 * GPU's float32 multiply and add intermediates to stay finite.
 */
export class GPURasterBandCalibration implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: Readonly<GPURasterMetadata>;
  readonly outputBand: GPURasterBufferBand<'float32'> & {validity: GraphDataView<'uint32'>};
  private readonly input: GPURasterBand;
  private readonly cellCount: number;
  private readonly invalidCount?: GraphDataView<'uint32'>;
  private readonly conversion: BandConversion;

  constructor(props: GPURasterBandCalibrationProps) {
    const captured = captureConstructionFields(props, [
      'grid',
      'input',
      'encoding',
      'output',
      'id'
    ]);
    const id = captured.id ?? 'raster-band-calibration';
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    const output = captureConstructionFields(captured.output, ['values', 'validity', 'status']);
    const status =
      output.status && captureWritableStatusFields(id, output.status, ['invalidCount']);
    const invalidCount = status?.invalidCount;

    const {
      band: input,
      postCalibrationGain,
      nativeCalibration
    } = resolveBandCalibration(id, snapshotRasterBand(captured.input), captured.encoding);
    validateRequirement(
      id,
      typeof input.id === 'string' && input.id.length > 0,
      'input.id must be nonempty'
    );
    validateRasterExpansionBand(id, 'input', input);
    if (input.storage.kind === 'buffer') {
      validateViewLength(id, 'input.storage.values', input.storage.values, cellCount);
    } else {
      validateRequirement(
        id,
        (input.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'input.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }
    if (input.validity) validateViewLength(id, 'input.validity', input.validity, cellCount);
    const raster = new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});
    validateSinglePackedView(output.values, ['float32'], `${id} output.values`);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.values', output.values, cellCount);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    validateRequirement(
      id,
      output.values.buffer.graph === raster.graph && output.validity.buffer.graph === raster.graph,
      'output.values and output.validity must belong to the same graph as input'
    );
    if (invalidCount !== undefined) {
      validateSinglePackedView(invalidCount, ['uint32'], `${id} output.status.invalidCount`);
      validateViewLength(id, 'output.status.invalidCount', invalidCount, 1);
      validateRequirement(
        id,
        invalidCount.buffer.graph === output.validity.buffer.graph,
        'output.status.invalidCount must belong to the same graph as output.validity'
      );
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.values': output.values,
        'output.validity': output.validity,
        'output.status.invalidCount': invalidCount
      },
      {
        'input.storage.values': input.storage.kind === 'buffer' ? input.storage.values : undefined,
        'input.validity': input.validity
      }
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.validity': output.validity, 'output.status.invalidCount': invalidCount},
      {'output.values': output.values}
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.status.invalidCount': invalidCount},
      {'output.validity': output.validity}
    );

    this.id = id;
    this.grid = grid;
    this.cellCount = cellCount;
    this.input = input;
    this.invalidCount = invalidCount;
    this.outputBand = Object.freeze({
      id: input.id,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer', values: output.values} as const),
      validity: output.validity
    });
    if (nativeCalibration) {
      this.conversion = {kind: 'native', calibration: nativeCalibration};
    } else {
      const destinations = {id, output: output.values, outputValidity: output.validity};
      this.conversion = {
        kind: 'sentinel',
        producer:
          input.storage.kind === 'buffer'
            ? new GPURasterNeighborhood({
                ...destinations,
                input: input as GPURasterBufferBand,
                width: grid.width,
                height: grid.height,
                radius: 0,
                kernel: [postCalibrationGain]
              })
            : new GPURasterTextureToBuffer({
                ...destinations,
                input: input as GPURasterTextureBand,
                applyCalibration: true
              }),
        textureReflectanceGain: input.storage.kind === 'texture' ? postCalibrationGain : 1
      };
    }
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, input, outputBand, invalidCount, cellCount, conversion} = this;
    const outputs = [...getRasterBandViews(outputBand), invalidCount];
    validateRasterBandBelongsToGraph(id, graph, input, []);
    validateGraphViewsBelongToGraph(id, graph, outputs);
    validateRasterStorageBindings(graph, id, [...getRasterBandViews(input), ...outputs]);
    const nodes =
      conversion.kind === 'native'
        ? [
            createNativeBandCalibrationNode(
              graph,
              id,
              input,
              this.grid.width,
              outputBand.storage.values,
              outputBand.validity,
              conversion.calibration
            )
          ]
        : captureGraphCommandNodes(graph, () => conversion.producer.addToGraph(graph));
    if (conversion.kind === 'sentinel' && conversion.textureReflectanceGain !== 1) {
      // The gather has rejected native nodata and removed the baseline offset. A texture gather
      // cannot apply a second factor, so convert its valid offset-corrected DN in place.
      nodes.push(
        createSentinelReflectanceTextureNode(
          graph,
          id,
          outputBand.storage.values,
          outputBand.validity,
          conversion.textureReflectanceGain
        )
      );
    }
    if (invalidCount) {
      nodes.push(
        ...createRasterCountNodes(graph, {
          id: `${id}-invalid`,
          operation: OPERATION,
          values: outputBand.validity,
          count: cellCount,
          condition: 'value == 0u',
          output: invalidCount
        })
      );
    }
    return nodes;
  }
}
