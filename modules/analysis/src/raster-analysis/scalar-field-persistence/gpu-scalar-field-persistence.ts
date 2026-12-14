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
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getBoundedMergeTreeSpliceRoundCount} from '../../analysis-core/kernels/parallel-merge-tree';
import {snapshotRasterBand, validateRasterBandBelongsToGraph} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {getScalarFieldPersistenceNodes} from './scalar-field-persistence-nodes';
import {
  GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT,
  GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH,
  SCALAR_FIELD_PERSISTENCE_ID
} from './scalar-field-persistence-parameters';

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;

// At most 128 nodes per published 32-bit radix sort and 16 for the packed exclusive scan.
// Adds one canonicalization node and bounds the noniterating merge-tree and local passes.
const FIXED_COMMAND_NODE_ALLOWANCE = 300;
const RADIX_HISTOGRAM_MINIMUM_BYTES = 16 * Uint32Array.BYTES_PER_ELEMENT;

/** Per-submission status. Complete certifies the filtered list and labels with a usable threshold. */
export type GPUScalarFieldPersistenceStatus = Required<
  Pick<GPUCompactOutput['status'] & GPUCompletenessStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** A compact list of surviving births. Each row is live only below status.count. */
export type GPUScalarFieldPersistencePairs = Omit<GPUCompactOutput, 'status'> & {
  /** Same capacity as ids. A finite pair's death cell or 0xffffffff for an essential class. */
  deathCells: GraphDataView<'uint32'>;
  /** Same capacity as ids. Lanes are birth value and death value in calibrated float32 units. */
  values: GraphDataView<'float32x2'>;
  /** requiredCount is the exact number passing the filter, even when capacity is zero. */
  status: GPUScalarFieldPersistenceStatus;
};

/** Caller-owned outputs. */
export type GPUScalarFieldPersistenceOutput = {
  /** ids contains the row-major birth cell. Pair rows are ordered by ascending birth cell. */
  pairs: GPUScalarFieldPersistencePairs;
  /** One surviving birth cell index per input cell. Missing cells have label 0xffffffff. */
  labels: GraphDataView<'uint32'>;
};

/** The raster, filter view, and caller-owned destinations. */
export type GPUScalarFieldPersistenceProps = {
  id?: string;
  grid: GPURasterMetadata;
  scalarField: GPURasterBand;
  /** Four edge neighbors (default) or eight edge and corner neighbors, without wrapping. */
  connectivity?: 4 | 8;
  /** Sublevel (default) visits low values first; superlevel visits high values first. */
  filtration?: 'sublevel' | 'superlevel';
  /** One packed float32 cutoff from getGPUScalarFieldPersistenceParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUScalarFieldPersistenceOutput;
};

/**
 * Computes zero-dimensional elder-rule persistence on a raster's adjacency graph. Equal values
 * activate in increasing row-major cell order, including signed zeros. A birth has no earlier
 * neighbor. Zero-persistence pairs from index ties are included at cutoff zero. Missing and
 * nonfinite cells are barriers. Each connected valid component has one essential birth, with
 * death value +Infinity for sublevel and -Infinity for superlevel.
 *
 * Finite pairs whose float32 persistence is strictly below the cutoff are canceled. For labels,
 * retained births seed a rooted minimum spanning forest over the real raster edges. Edges enter
 * at the later endpoint rank, with ties in row-major source and canonical edge order (east,
 * southwest, south, southeast). An edge can join two regions only when at most one contains
 * a retained birth. Each label therefore has a path to its birth. Removing seeds joins regions
 * across admissible saddles. Pair truncation affects only the compact list. A malformed cutoff
 * written directly to the GPU view produces no pairs, all missing labels and complete = 0.
 *
 * The raster topology uses row and column adjacency only. Calibrated samples use float32, so
 * native integers that round to the same float32 sample are treated as ties. Calibration and
 * persistence subtraction follow the device's float32 handling of subnormals. Scratch is linear
 * in the grid cell count and bounded by the device's binding limits. Reconstruction rounds have
 * proven bounds and are GPU-gated. Atomic splice contention can increase total work.
 *
 * Per-frame: scalar field and validity contents, persistence cutoff.
 * Compile-time: id, grid and band metadata, connectivity, filtration, view layouts and capacity.
 */
export class GPUScalarFieldPersistence implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly grid: GPURasterMetadata;
  private readonly scalarField: GPURasterBand;
  private readonly connectivity: 4 | 8;
  private readonly filtration: 'sublevel' | 'superlevel';
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPUScalarFieldPersistenceOutput;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPUScalarFieldPersistenceProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'scalarField',
      'connectivity',
      'filtration',
      'parameters',
      'output'
    ]);
    this.id = props.id ?? SCALAR_FIELD_PERSISTENCE_ID;
    const {id} = this;
    const {grid, cellCount, connectivity, filtration} = snapshotPersistenceGrid(
      id,
      props.grid,
      props.connectivity,
      props.filtration
    );
    this.grid = grid;
    this.connectivity = connectivity;
    this.filtration = filtration;
    validateRequirement(
      id,
      props.scalarField !== null && typeof props.scalarField === 'object',
      'scalarField must be a raster band'
    );
    const band = captureConstructionFields(props.scalarField, [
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
      band.storage !== null && typeof band.storage === 'object',
      'scalarField.storage must be a buffer or texture'
    );
    // The capture keeps the band discriminator and its storage from the same input. GPURaster
    // checks the format of the captured view against that discriminator.
    this.scalarField = snapshotRasterBand(band as GPURasterBand);

    validateRequirement(id, Boolean(this.scalarField.id), 'scalarField.id must be nonempty');
    validatePersistenceBandMetadata(id, this.scalarField);
    new GPURaster({id, metadata: grid, bands: [{...this.scalarField, id: 'scalarField'}]});
    if (this.scalarField.storage.kind === 'texture') {
      validateRequirement(
        id,
        (this.scalarField.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'scalarField.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }

    this.parameters = props.parameters;
    validateSinglePackedView(this.parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      this.parameters,
      GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must provide pairs and labels'
    );
    const output = captureConstructionFields(props.output, ['pairs', 'labels']);
    validateRequirement(
      id,
      output.pairs !== null && typeof output.pairs === 'object',
      'output.pairs must provide ids, deathCells, values and status'
    );
    const pairs = captureConstructionFields(output.pairs, [
      'ids',
      'deathCells',
      'values',
      'status'
    ]);
    validatePersistenceStatusKeys(id, pairs.status);
    const status = captureConstructionFields(pairs.status, STATUS_FIELDS);
    const compact = {...pairs, status};
    validateCompactOutput(id, compact, 'output.pairs');
    validateCapacity(
      id,
      'output.pairs.ids.length',
      compact.ids.length,
      0,
      GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT
    );
    for (const [name, view, format, length] of [
      ['output.pairs.deathCells', compact.deathCells, 'uint32', compact.ids.length],
      ['output.pairs.values', compact.values, 'float32x2', compact.ids.length],
      ['output.labels', output.labels, 'uint32', cellCount],
      ...STATUS_FIELDS.map(
        name => [`output.pairs.status.${name}`, status[name], 'uint32', 1] as const
      )
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    this.output = {...output, pairs: compact};

    const inputs = {
      'scalarField.values':
        this.scalarField.storage.kind === 'buffer' ? this.scalarField.storage.values : undefined,
      'scalarField.validity': this.scalarField.validity,
      parameters: this.parameters
    };
    const outputs = {
      'output.labels': output.labels,
      'output.pairs.ids': compact.ids,
      'output.pairs.deathCells': compact.deathCells,
      'output.pairs.values': compact.values,
      'output.pairs.status.count': status.count,
      'output.pairs.status.requiredCount': status.requiredCount,
      'output.pairs.status.overflow': status.overflow,
      'output.pairs.status.complete': status.complete
    };
    // Empty pair views still have placeholder backing rows, but no kernel binds them.
    const writable = Object.fromEntries(
      Object.entries(outputs).filter(([, view]) => view.length > 0)
    );
    validateGraphOutputsDisjointFromInputs(id, writable, inputs);
    // Only the pair columns and the three compact-count words are co-bound. Labels and
    // completeness each have their own dispatch.
    validateRasterWritableDispatches(id, [], Object.values(writable), [
      {
        inputs: [],
        outputs: [compact.ids, compact.deathCells, compact.values].filter(view => view.length > 0)
      },
      {inputs: [], outputs: [status.count, status.requiredCount, status.overflow]}
    ]);
    this.bindingViews = {...inputs, ...outputs};

    const nodeCount = cellCount * (1 + connectivity / 2);
    const forestJumps = Math.ceil(Math.log2(cellCount));
    // Elder doubling uses a gate, compute, and copy per round. The rooted forest has three
    // fixed passes, then five passes plus its pointer jumps per Boruvka round.
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_ALLOWANCE +
      2 * getBoundedMergeTreeSpliceRoundCount(nodeCount) +
      3 * (Math.ceil(Math.log2(nodeCount)) + 1) +
      3 +
      (forestJumps + 1) * (5 + forestJumps);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, scalarField, connectivity, filtration, parameters, output, bindingViews} =
      this;
    // The child table dominates the row-proportional scratch. A radix histogram has
    // at least 16 buckets even for one workgroup (a 64-byte floor for a tiny grid).
    const childBytes =
      grid.width * grid.height * (1 + connectivity / 2) * 2 * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid merge-tree scratch',
      Math.max(childBytes, RADIX_HISTOGRAM_MINIMUM_BYTES),
      'reduce grid.width or grid.height'
    );
    validateRasterBandBelongsToGraph(id, graph, scalarField, []);
    validateGraphViewsBelongToGraph(id, graph, Object.values(bindingViews));
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(Object.entries(bindingViews).filter(([, view]) => view?.length))
    );
    return getScalarFieldPersistenceNodes(graph, {
      id,
      grid,
      scalarField,
      connectivity,
      filtration,
      parameters,
      output
    });
  }
}

/** @internal */
export function snapshotPersistenceGrid(
  id: string,
  input: GPURasterMetadata,
  connectivity: GPUScalarFieldPersistenceProps['connectivity'] = 4,
  filtration: GPUScalarFieldPersistenceProps['filtration'] = 'sublevel'
) {
  validateRequirement(id, input != null, 'grid must be raster metadata');
  const metadata = captureConstructionFields(input, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(metadata.affine) && metadata.affine.length === 6,
    'grid.affine must contain six finite coefficients'
  );
  // Coordinate reference metadata has no bearing on row/column adjacency.
  const grid = snapshotRasterGrid(metadata);
  const maximumCells = GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT;
  validateCapacity(id, 'grid.width', grid.width, 1, maximumCells);
  validateCapacity(id, 'grid.height', grid.height, 1, maximumCells);
  const cellCount = grid.width * grid.height;
  validateCapacity(id, 'grid.width * grid.height', cellCount, 1, maximumCells);
  validateRequirement(
    id,
    grid.affine.every(Number.isFinite),
    'grid.affine must contain six finite coefficients'
  );
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must be invertible (finite nonzero determinant)'
  );
  validateRequirement(id, connectivity === 4 || connectivity === 8, 'connectivity must be 4 or 8');
  validateRequirement(
    id,
    filtration === 'sublevel' || filtration === 'superlevel',
    'filtration must be sublevel or superlevel'
  );
  return {grid, cellCount, connectivity, filtration};
}

/** Validates scalar calibration and nodata before graph views are needed. @internal */
export function validatePersistenceBandMetadata(
  id: string,
  band: Pick<GPURasterBand, 'format' | 'scale' | 'offset' | 'noDataValue'>
): void {
  const {format, scale, offset, noDataValue} = band;
  if (scale !== undefined) validateFiniteNumber(id, 'scalarField.scale', scale);
  if (offset !== undefined) validateFiniteNumber(id, 'scalarField.offset', offset);
  if (noDataValue === undefined) return;
  if (format === 'float32') {
    if (!Number.isNaN(noDataValue))
      validateFiniteNumber(id, 'scalarField.noDataValue', noDataValue);
  } else {
    const signed = format === 'sint32';
    validateCapacity(
      id,
      'scalarField.noDataValue',
      noDataValue,
      signed ? -(2 ** 31) : 0,
      signed ? 2 ** 31 - 1 : 2 ** 32 - 1
    );
  }
}

/** @internal */
export function validatePersistenceStatusKeys(
  id: string,
  status: GPUScalarFieldPersistenceStatus | Record<string, string>
): void {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.pairs.status must provide count, requiredCount, overflow and complete'
  );
  for (
    let owner: object | null = status;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const name of Reflect.ownKeys(owner)) {
      if (owner !== status) {
        const property = Object.getOwnPropertyDescriptor(owner, name);
        if (name === 'constructor' || typeof property?.value === 'function') continue;
      }
      validateRequirement(
        id,
        STATUS_FIELDS.some(field => field === name),
        `output.pairs.status.${String(name)} is unsupported; use count, requiredCount, overflow or complete`
      );
    }
  }
}
