// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getRasterDeviceLimits,
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getDarkObjectCorrectionNodes} from './dark-object-correction-kernels';
import {
  DARK_OBJECT_CORRECTION_NODE_ALLOWANCE,
  DARK_OBJECT_STATISTICS_WORKGROUP_SIDE
} from './dark-object-correction-parameters';

const DEFAULT_DARK_OBJECT_CORRECTION_ID = 'raster-dark-object-correction';

export type GPURasterDarkObjectCorrectionOutput = {
  /** Corrected dimensionless reflectance in input cell order. Invalid cells contain quiet NaN. */
  values: GraphDataView<'float32'>;
  /** One for usable corrected reflectance, zero for missing. */
  validity: GraphDataView<'uint32'>;
  /** One float32 row. NaN if the selected population has no usable samples. */
  pathReflectance: GraphDataView<'float32'>;
  /** Optional approximation is one when the additive model produced an estimate, zero otherwise. */
  status?: GPUApproximationStatusPort;
};

export type GPURasterDarkObjectCorrectionProps = {
  /** Node ID prefix. Defaults to 'raster-dark-object-correction'. */
  id?: string;
  /** Shared grid for the calibrated band and mask. */
  grid: GPURasterMetadata;
  /** Dimensionless L1C TOA reflectance, such as GPURasterBandCalibration.outputBand. */
  input: GPURasterBufferBand<'float32'>;
  /** Nonzero selects a candidate dark pixel. The mask only affects the path estimate. */
  mask: GraphDataView<'uint32'>;
  /** Caller-owned outputs, using separate physical buffers disjoint from the inputs. */
  output: GPURasterDarkObjectCorrectionOutput;
};

/**
 * Assumes the darkest usable selected pixel has zero clear-surface reflectance and that haze
 * adds a spatially constant, nonnegative reflectance to the band. Takes the minimum over
 * finite selected pixels allowed by input validity, floors the path estimate at zero,
 * and subtracts it from every usable cell. Retains signed and above-one results within
 * the finite float32 range. An out-of-range difference writes NaN and validity zero.
 * With no usable dark pixel, writes NaN path and values and clears all output validity.
 *
 * Compile-time: grid, view layouts and presence of optional validity and status views.
 * Per-frame: contents of the input values, validity and mask. The zero reference is fixed.
 */
export class GPURasterDarkObjectCorrection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: Readonly<GPURasterMetadata>;
  readonly outputBand: GPURasterBufferBand<'float32'> & {validity: GraphDataView<'uint32'>};
  readonly estimatedCommandNodeCount = DARK_OBJECT_CORRECTION_NODE_ALLOWANCE;
  private readonly input: GPURasterBufferBand<'float32'>;
  private readonly mask: GraphDataView<'uint32'>;
  private readonly output: Readonly<GPURasterDarkObjectCorrectionOutput>;
  private readonly cellCount: number;
  private readonly commandNodesByGraph = new WeakMap<object, readonly GPUCommandNode<never>[]>();

  constructor(props: GPURasterDarkObjectCorrectionProps) {
    validateRequirement(
      DEFAULT_DARK_OBJECT_CORRECTION_ID,
      props !== null && typeof props === 'object',
      'props must be an object'
    );
    const captured = captureConstructionFields(props, ['id', 'grid', 'input', 'mask', 'output']);
    const id = captured.id ?? DEFAULT_DARK_OBJECT_CORRECTION_ID;
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object',
      'grid must be an object'
    );
    validateRequirement(
      id,
      captured.input !== null && typeof captured.input === 'object',
      'input must be an object'
    );
    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must be an object'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      typeof gridFields.affine?.[Symbol.iterator] === 'function',
      'grid affine must be six finite values'
    );
    validateRequirement(
      id,
      gridFields.levelZeroOrigin === undefined ||
        typeof gridFields.levelZeroOrigin?.[Symbol.iterator] === 'function',
      'grid.levelZeroOrigin must contain two finite coordinates when supplied'
    );
    validateRequirement(
      id,
      gridFields.coordinateReferenceSystem === undefined ||
        (gridFields.coordinateReferenceSystem !== null &&
          typeof gridFields.coordinateReferenceSystem === 'object'),
      'grid.coordinateReferenceSystem must be an object when supplied'
    );
    const grid = snapshotRasterGrid(gridFields);
    const input = captureConstructionFields(captured.input, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    validateRequirement(
      id,
      input.storage !== null && typeof input.storage === 'object',
      'input.storage must be an object'
    );
    const storage = captureConstructionFields(input.storage, ['kind', 'values']);
    const {mask} = captured;
    const destinations = captureConstructionFields(captured.output, [
      'values',
      'validity',
      'pathReflectance',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status === undefined ||
        (destinations.status !== null && typeof destinations.status === 'object'),
      'output.status must be an object when supplied'
    );
    const status =
      destinations.status &&
      captureWritableStatusFields(id, destinations.status, ['approximation']);
    const output = Object.freeze({...destinations, status});

    const cellCount = validateRasterGrid(id, grid);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    validateRequirement(
      id,
      typeof input.id === 'string' && input.id.length > 0,
      'input.id must be nonempty'
    );
    validateRequirement(id, input.format === 'float32', 'input.format must be float32');
    validateRequirement(id, storage.kind === 'buffer', 'input.storage.kind must be buffer');
    validateRequirement(id, (input.scale ?? 1) === 1, 'input.scale must be absent or 1');
    validateRequirement(id, (input.offset ?? 0) === 0, 'input.offset must be absent or 0');
    validateRequirement(
      id,
      input.noDataValue === undefined,
      'input.noDataValue must be absent; encode no-data as input.validity or NaN'
    );
    validateSinglePackedView(storage.values, ['float32'], `${id} input.storage.values`);
    validateViewLength(id, 'input.storage.values', storage.values, cellCount);
    if (input.validity !== undefined) {
      validateSinglePackedView(input.validity, ['uint32'], `${id} input.validity`);
      validateViewLength(id, 'input.validity', input.validity, cellCount);
    }
    const band: GPURasterBufferBand<'float32'> = Object.freeze({
      id: input.id,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer', values: storage.values} as const),
      validity: input.validity
    });
    const raster = new GPURaster({id: `${id} input`, metadata: grid, bands: [band]});
    validateSinglePackedView(mask, ['uint32'], `${id} mask`);
    validateViewLength(id, 'mask', mask, cellCount);
    validateSinglePackedView(output.values, ['float32'], `${id} output.values`);
    validateViewLength(id, 'output.values', output.values, cellCount);
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    validateSinglePackedView(output.pathReflectance, ['float32'], `${id} output.pathReflectance`);
    validateViewLength(id, 'output.pathReflectance', output.pathReflectance, 1);
    if (status?.approximation !== undefined) {
      validateSinglePackedView(
        status.approximation,
        ['uint32'],
        `${id} output.status.approximation`
      );
      validateViewLength(id, 'output.status.approximation', status.approximation, 1);
    }
    const writable = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.pathReflectance': output.pathReflectance,
      'output.status.approximation': status?.approximation
    };
    const bound: Record<string, GraphDataView | undefined> = {
      'input.storage.values': band.storage.values,
      'input.validity': band.validity,
      mask
    };
    for (const [name, view] of Object.entries({...bound, ...writable})) {
      if (!view) continue;
      validateRequirement(
        id,
        view.buffer.graph === raster.graph,
        `${name} must belong to the same graph as input`
      );
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    for (const [name, view] of Object.entries(writable)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, bound);
      bound[name] = view;
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    this.id = id;
    this.grid = grid;
    this.input = band;
    this.mask = mask;
    this.output = output;
    this.cellCount = cellCount;
    this.outputBand = Object.freeze({
      id: input.id,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer', values: output.values} as const),
      validity: output.validity
    });
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const cached = this.commandNodesByGraph.get(graph);
    // The map cannot tie each key's parameter type to its value. Only nodes built for this
    // exact graph are stored under it, so restore its parameter type on lookup.
    if (cached) return cached.slice() as GPUCommandNode<Parameters>[];

    const {id, grid, input, mask, output, cellCount} = this;
    const views = [
      input.storage.values,
      input.validity,
      mask,
      output.values,
      output.validity,
      output.pathReflectance,
      output.status?.approximation
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    const limits = getRasterDeviceLimits(graph.device);
    validateMaximumCount(id, 'grid cell count', cellCount, limits.maxDispatchElementCount);
    const maximumAxis =
      DARK_OBJECT_STATISTICS_WORKGROUP_SIDE * limits.maxComputeWorkgroupsPerDimension;
    validateMaximumCount(id, 'grid.width', grid.width, maximumAxis);
    validateMaximumCount(id, 'grid.height', grid.height, maximumAxis);
    validateMaximumCount(
      id,
      'grid statistics workgroup height',
      DARK_OBJECT_STATISTICS_WORKGROUP_SIDE,
      graph.device.limits.maxComputeWorkgroupSizeY
    );
    validateMaximumCount(
      id,
      'grid storage bindings per pass',
      input.validity ? 5 : 4,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateRasterStorageBindings(graph, id, views, {
      'grid dark-object planes': cellCount * Uint32Array.BYTES_PER_ELEMENT,
      'dark-object extent': 2 * Float32Array.BYTES_PER_ELEMENT
    });
    const nodes = getDarkObjectCorrectionNodes(graph, id, grid, input, mask, output);
    // Inspection declares graph-owned scratch, including that of the delegated statistics pass.
    this.commandNodesByGraph.set(graph, nodes);
    return nodes.slice();
  }
}
