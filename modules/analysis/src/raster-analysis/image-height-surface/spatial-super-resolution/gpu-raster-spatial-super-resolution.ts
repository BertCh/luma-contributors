// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterBand, snapshotRasterGrid} from '../../raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  GPURepresentationErrorReport,
  type GPURepresentationErrorReportOutput
} from '../../representation-error/gpu-representation-error-report';
import {
  getSuperResolutionWGSL,
  SUPER_RESOLUTION_PREPARE_BODY,
  SUPER_RESOLUTION_PUBLISH_BODY
} from './spatial-super-resolution-kernels';
import {
  GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH,
  resolveSpatialSuperResolutionGrid,
  SPATIAL_SUPER_RESOLUTION_ID
} from './spatial-super-resolution-parameters';

export type GPURasterSpatialSuperResolutionOutput = {
  /** Source centers retain their raw float32 words. Invalid inserted cells contain a quiet NaN. */
  values: GraphDataView<'float32'>;
  /** One uint32 per refined cell. One marks a usable sample. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 per refined cell. One marks a usable inserted sample, even with zero residual. */
  synthesized: GraphDataView<'uint32'>;
  /**
   * complete certifies that the settings allowed every refined cell to be evaluated. Nodata
   * from missing support is classified by validity. Bad settings invalidate inserted cells.
   * approximation is one when settings are usable and the lattice inserts cells.
   */
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

export type GPURasterSpatialSuperResolutionProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Packed float32 buffer band in physical units, with optional validity or raw nodata. */
  source: GPURasterBufferBand<'float32'>;
  /** Live settings from getGPURasterSpatialSuperResolutionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned packed destinations, sized to the refined grid. */
  output: GPURasterSpatialSuperResolutionOutput;
  /** Optional error report against an independently supplied band on the exact refined grid. */
  reference?: {
    grid: GPURasterMetadata;
    band: GPURasterBand;
    tileSize: number;
    /** Live tolerance and data range from getGPURepresentationErrorReportParameterValues. */
    parameters: GraphDataView<'float32'>;
    output: GPURepresentationErrorReportOutput;
  };
};

/**
 * Fixed 3× center-preserving refinement of one raster band. It bilinearly interpolates from
 * usable contributing source samples, clamping to the source-center extent. On inserted cells
 * it optionally adds a phase-weighted local curvature residual. Missing support on an axis
 * suppresses only that axis's residual. A missing positive-weight tap invalidates the baseline.
 *
 * Compile-time: source grid and band metadata, reference grid and tile size, and view topology.
 * Per-frame: values, validity, residual settings and optional reference/report settings.
 */
export class GPURasterSpatialSuperResolution implements GPUCommandNodeProducer {
  readonly id: string;
  readonly outputGrid: Readonly<GPURasterMetadata>;
  readonly outputBand: Readonly<GPURasterSpatialSuperResolutionProps['source']>;
  readonly estimatedCommandNodeCount: number;
  private readonly sourceGrid: Readonly<GPURasterMetadata>;
  private readonly source: GPURasterSpatialSuperResolutionProps['source'];
  private readonly output: GPURasterSpatialSuperResolutionOutput;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly noDataWord: number | undefined;
  private readonly report: GPURepresentationErrorReport | undefined;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPURasterSpatialSuperResolutionProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'source',
      'parameters',
      'output',
      'reference'
    ]);
    const id = fields.id ?? SPATIAL_SUPER_RESOLUTION_ID;
    this.id = id;
    const {sourceGrid, sourceCellCount, outputGrid, outputCellCount} =
      resolveSpatialSuperResolutionGrid(id, fields.grid);
    this.sourceGrid = sourceGrid;
    this.outputGrid = outputGrid;
    this.source = snapshotSource(id, fields.source, sourceCellCount);
    const {noDataValue} = this.source;
    if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
      // Compare zero without its sign, and other finite sentinels by exact float32 word.
      const encoded = Math.fround(noDataValue);
      this.noDataWord = encoded === 0 ? 0 : new Uint32Array(Float32Array.of(encoded).buffer)[0];
    }
    this.parameters = fields.parameters;
    validatePackedRows(
      id,
      'parameters',
      this.parameters,
      'float32',
      GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH
    );
    validateRequirement(
      id,
      fields.output != null,
      'output must supply values, validity, synthesized and status'
    );
    const output = captureConstructionFields(fields.output, [
      'values',
      'validity',
      'synthesized',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null,
      'output.status must supply complete and approximation'
    );
    const status = captureWritableStatusFields(id, output.status, ['complete', 'approximation']);
    this.output = {...output, status};
    validatePackedRows(id, 'output.values', output.values, 'float32', outputCellCount);
    validatePackedRows(id, 'output.validity', output.validity, 'uint32', outputCellCount);
    validatePackedRows(id, 'output.synthesized', output.synthesized, 'uint32', outputCellCount);
    validatePackedRows(id, 'output.status.complete', status.complete, 'uint32', 1);
    validatePackedRows(id, 'output.status.approximation', status.approximation, 'uint32', 1);
    this.outputBand = Object.freeze({
      id: this.source.id,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer' as const, values: output.values}),
      validity: output.validity
    });

    const inputs = {
      'source.storage.values': this.source.storage.values,
      'source.validity': this.source.validity,
      parameters: this.parameters
    };
    const cellOutputs = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.synthesized': output.synthesized
    };
    const outputs = {
      ...cellOutputs,
      'output.status.complete': status.complete,
      'output.status.approximation': status.approximation
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    validateWritableBuffersDisjointFromReadOnly(id, cellOutputs, {
      'output.status.complete': status.complete
    });

    if (fields.reference !== undefined) {
      const reference = snapshotReference(id, fields.reference);
      const reportOutput = reference.output;
      const reportInputs = {
        ...inputs,
        'reference.band.storage.values':
          reference.band.storage.kind === 'buffer' ? reference.band.storage.values : undefined,
        'reference.band.validity': reference.band.validity,
        'reference.parameters': reference.parameters
      };
      const reportOutputs = {
        'reference.output.tiles.metrics': reportOutput.tiles.metrics,
        'reference.output.tiles.counts': reportOutput.tiles.counts,
        'reference.output.tiles.diagnostics': reportOutput.tiles.diagnostics,
        'reference.output.global.metrics': reportOutput.global.metrics,
        'reference.output.global.counts': reportOutput.global.counts,
        'reference.output.global.diagnostics': reportOutput.global.diagnostics,
        'reference.output.status.validity': reportOutput.status.validity,
        'reference.output.status.complete': reportOutput.status.complete,
        'reference.output.status.invalidCount': reportOutput.status.invalidCount
      };
      validateGraphOutputsDisjointFromInputs(id, {...outputs, ...reportOutputs}, reportInputs);
      validateDisjointWritableViews(id, {...outputs, ...reportOutputs});
      this.report = new GPURepresentationErrorReport({
        id: `${id} reference`,
        grid: outputGrid,
        reconstructed: this.outputBand,
        reference: reference.band,
        parameters: reference.parameters,
        tileSize: reference.tileSize,
        output: reportOutput
      });
      const reconstructed = new GPURaster({
        id: `${id} output`,
        metadata: outputGrid,
        bands: [this.outputBand]
      });
      const original = new GPURaster({
        id: `${id} reference`,
        metadata: reference.grid,
        bands: [reference.band]
      });
      validateRequirement(
        id,
        reconstructed.isCompatibleWith(original),
        'reference.grid dimensions, pixel interpretation, affine and CRS must match the refined grid'
      );
    }
    this.estimatedCommandNodeCount = 2 + (this.report?.estimatedCommandNodeCount ?? 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, sourceGrid, outputGrid, source, output, parameters} = this;
    const outputCellCount = outputGrid.width * outputGrid.height;
    const views = [
      source.storage.values,
      source.validity,
      parameters,
      output.values,
      output.validity,
      output.synthesized,
      output.status.complete,
      output.status.approximation
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views);
    const parametersBinding = {
      name: 'parameters',
      view: parameters,
      type: 'u32',
      access: 'read'
    } as const;
    const prepare = {
      id: `${id}-prepare`,
      operation: id,
      invocationCount: 1,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      declarations: 'override HAS_INSERTED_CELLS: u32;',
      constants: {
        HAS_INSERTED_CELLS: Number(outputCellCount > sourceGrid.width * sourceGrid.height)
      },
      body: SUPER_RESOLUTION_PREPARE_BODY
    };
    const publish = {
      id: `${id}-publish`,
      operation: id,
      invocationCount: outputCellCount,
      bindings: [
        {name: 'sourceValues', view: source.storage.values, type: 'u32', access: 'read'} as const,
        ...(source.validity ? [getWGSLKernelBinding('sourceValidity', source.validity)] : []),
        parametersBinding,
        getWGSLKernelBinding('complete', output.status.complete),
        {name: 'values', view: output.values, type: 'u32', access: 'read_write'} as const,
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('synthesized', output.synthesized, 'read_write')
      ],
      declarations: getSuperResolutionWGSL(source.validity !== undefined, this.noDataWord),
      constants: {
        SOURCE_WIDTH: sourceGrid.width,
        SOURCE_HEIGHT: sourceGrid.height,
        OUTPUT_WIDTH: outputGrid.width,
        PHASE_SHIFT: Number(sourceGrid.pixelInterpretation === 'point')
      },
      body: SUPER_RESOLUTION_PUBLISH_BODY
    };
    preflightWGSLKernelNode(graph, prepare);
    preflightWGSLKernelNode(graph, publish);
    const reportNodes = this.report?.getCommandNodes(graph) ?? [];
    const nodes = [
      createWGSLKernelNode(graph, prepare),
      createWGSLKernelNode(graph, publish),
      ...reportNodes
    ];
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

function validatePackedRows(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  count: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, count);
}

function snapshotSource(
  id: string,
  source: GPURasterSpatialSuperResolutionProps['source'],
  sourceCellCount: number
): GPURasterSpatialSuperResolutionProps['source'] {
  validateRequirement(id, source != null, 'source must supply a packed float32 buffer raster band');
  const band = captureConstructionFields(source, [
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
    band.format === 'float32' && band.storage != null,
    'source must supply a packed float32 buffer raster band'
  );
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(id, storage.kind === 'buffer', 'source.storage.kind must be buffer');
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    'source.id must be nonempty'
  );
  validatePackedRows(id, 'source.storage.values', storage.values, 'float32', sourceCellCount);
  if (band.validity !== undefined) {
    validatePackedRows(id, 'source.validity', band.validity, 'uint32', sourceCellCount);
  }
  validateRequirement(
    id,
    band.scale === undefined || band.scale === 1,
    'source.scale must be 1 for samples in physical units'
  );
  validateRequirement(
    id,
    band.offset === undefined || band.offset === 0,
    'source.offset must be 0 for samples in physical units'
  );
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, 'source.noDataValue', band.noDataValue);
  }
  return {...band, storage};
}

function snapshotReference(
  id: string,
  reference: NonNullable<GPURasterSpatialSuperResolutionProps['reference']>
) {
  validateRequirement(id, reference != null, 'reference must supply grid, band and report ports');
  const fields = captureConstructionFields(reference, [
    'grid',
    'band',
    'tileSize',
    'parameters',
    'output'
  ]);
  validateRequirement(id, fields.grid != null, 'reference.grid must supply raster metadata');
  const gridFields = captureConstructionFields(fields.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  validateRequirement(
    id,
    Array.isArray(gridFields.affine),
    'reference.grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(gridFields);
  validateRequirement(id, fields.band != null, 'reference.band must supply raster storage');
  // This captures all published band fields, including the correlated format/storage pair.
  const bandFields = captureConstructionFields(fields.band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]) as GPURasterBand;
  validateRequirement(id, bandFields.storage != null, 'reference.band must supply raster storage');
  const band = snapshotRasterBand(bandFields);
  validateRequirement(
    id,
    fields.output != null,
    'reference.output must supply tiles, global and status'
  );
  const {tiles, global, status} = captureConstructionFields(fields.output, [
    'tiles',
    'global',
    'status'
  ]);
  validateRequirement(
    id,
    tiles != null && global != null && status != null,
    'reference.output must supply tiles, global and status'
  );
  const output = {
    tiles: captureConstructionFields(tiles, ['metrics', 'counts', 'diagnostics']),
    global: captureConstructionFields(global, ['metrics', 'counts', 'diagnostics']),
    status: captureWritableStatusFields(
      id,
      status,
      ['validity', 'complete', 'invalidCount'],
      'reference.output.status'
    )
  };
  return {...fields, grid, band, output};
}
