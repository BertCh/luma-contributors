// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../../raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  DEFAULT_COMPONENT_ITERATIONS,
  getComponentCommandNodeEstimate,
  MAXIMUM_COMPONENT_CELL_COUNT,
  MAXIMUM_COMPONENT_ITERATIONS
} from '../connected-components-parameters';
import {preflightRasterConnectedComponents} from '../connected-components-preflight';
import {
  GPURasterConnectedComponents,
  type GPURasterComponentStatus
} from '../gpu-raster-connected-components';
import {
  createFrontierInformationGainNodes,
  preflightFrontierInformationGain
} from './occupancy-frontier-information-gain-kernels';
import {
  captureFrontierInformationGain,
  getFrontierGainCommandNodeEstimate,
  type FrontierInformationGain,
  type GPURasterFrontierInformationGainOptions,
  type GPURasterFrontierInformationGainOutput
} from './occupancy-frontier-information-gain-parameters';
import {
  createFrontierClassificationNode,
  createFrontierSourceIdsNode
} from './occupancy-frontiers-kernels';
import {GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH} from './occupancy-frontiers-parameters';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'componentCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;

/** Compact frontier rows in increasing representative-cell order. */
export type GPURasterFrontierTable = {
  /** Region IDs, equal to the representative cells' zero-based row-major indices. */
  ids: GraphDataView<'uint32'>;
  /** Number of frontier cells per region. */
  cellCount: GraphDataView<'uint32'>;
  /** Caller IDs at the representatives, or the representative indices when no IDs were supplied. */
  sourceIds: GraphDataView<'uint32'>;
  status: GPURasterComponentStatus;
};

export type GPURasterOccupancyFrontiersOutput = {
  /** Representative-cell index for each frontier cell, GPU_RASTER_COMPONENT_NO_LABEL elsewhere. */
  labels: GraphDataView<'uint32'>;
  /** One for every frontier cell, including regions dropped from the table, zero elsewhere. */
  validity: GraphDataView<'uint32'>;
  frontiers: GPURasterFrontierTable;
  /** Optional scoring destinations. Supply with the informationGain sensor options. */
  informationGain?: GPURasterFrontierInformationGainOutput;
};

export type GPURasterOccupancyFrontiersProps = {
  /** Prefix for graph resources and validation diagnostics. */
  id?: string;
  grid: GPURasterMetadata;
  /**
   * Packed occupancy with identity calibration. For uint32, zero is free and the reserved
   * 0xffffffff word or effective native nodata marks unknown. For sint32 log odds, negative
   * is free and zero or positive is occupied. Zero validity marks unknown in either format.
   */
  input: GPURasterBufferBand<'uint32' | 'sint32'>;
  /** Optional packed opaque uint32 identifiers, one per grid cell. */
  sourceIds?: GraphDataView<'uint32'>;
  /** Packed uint32 settings for uint32 occupancy. Override band nodata. */
  parameters?: GraphDataView<'uint32'>;
  /** Applies both to free/unknown adjacency and to connectivity between frontier cells. */
  connectivity: 4 | 8;
  /** Connected-component round budget, 1–1024. Defaults to 32. */
  maximumIterations?: number;
  /** Optional bounded rays shared by all published frontier representatives. */
  informationGain?: GPURasterFrontierInformationGainOptions;
  output: GPURasterOccupancyFrontiersOutput;
};

/**
 * Finds observed free cells touching in-bounds unknown space and labels their connected regions.
 * Four-connectivity uses shared edges and eight-connectivity adds shared corners. Cell indices
 * follow the input grid's row-major order, including on a negative or sheared affine.
 *
 * Per-frame: occupancy words, validity flags, source IDs, optional nodata settings and ray offsets.
 * Compile-time: ID, grid, connectivity, iteration budget, view shapes, optional ports, fallback
 * band metadata, sensor rule and maximum ray offset.
 *
 * The table's capacity is its common column length. Only its prefix [0, status.count) is live.
 * Overflow drops rows with the largest representative indices and leaves the label raster intact.
 * On exhaustion, the delegated component solver publishes its current partition, which can split
 * true regions. The mask remains exact. Status.complete certifies convergence and a whole table.
 * Optional information gain counts unique unknown cells per published representative, using rays
 * from the center of its cell to the centers of offset cells. Exact corner crossings advance
 * diagonally. Rays end at an occupied cell, the grid edge, the endpoint, or the first unknown
 * under the first-unknown rule. Scores and the winner are provisional if scoring is incomplete.
 */
export class GPURasterOccupancyFrontiers implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPURasterMetadata;
  private readonly input: GPURasterOccupancyFrontiersProps['input'];
  private readonly sourceIds: GraphDataView<'uint32'> | undefined;
  private readonly parameters: GraphDataView<'uint32'> | undefined;
  private readonly connectivity: 4 | 8;
  private readonly maximumIterations: number;
  private readonly output: Omit<GPURasterOccupancyFrontiersOutput, 'informationGain'>;
  private readonly informationGain: FrontierInformationGain | undefined;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPURasterOccupancyFrontiersProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'sourceIds',
      'parameters',
      'connectivity',
      'maximumIterations',
      'informationGain',
      'output'
    ]);
    const {id = 'raster-occupancy-frontiers', connectivity, sourceIds, parameters} = captured;
    const maximumIterations = captured.maximumIterations ?? DEFAULT_COMPONENT_ITERATIONS;
    const grid = captureFrontierGrid(id, captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_COMPONENT_CELL_COUNT);
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 8,
      'connectivity must be 4 or 8'
    );
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_COMPONENT_ITERATIONS);

    const occupancy = captureOccupancyBand(id, captured.input);
    new GPURaster({id: `${id} input`, metadata: grid, bands: [occupancy]});
    if (sourceIds !== undefined) validateFrontierView(id, 'sourceIds', sourceIds, cellCount);
    if (parameters !== undefined) {
      validateRequirement(id, occupancy.format === 'uint32', 'parameters require uint32 occupancy');
      validateFrontierView(
        id,
        'parameters',
        parameters,
        GPU_RASTER_OCCUPANCY_FRONTIERS_PARAMETER_LENGTH
      );
    }

    const output = captureFrontierOutput(id, captured.output);
    const {labels, validity, frontiers} = output;
    validateCompactOutput(id, frontiers, 'output.frontiers');
    const capacity = frontiers.ids.length;
    validateCapacity(id, 'output.frontiers capacity', capacity, 0, cellCount);
    validateFrontierView(id, 'output.labels', labels, cellCount);
    validateFrontierView(id, 'output.validity', validity, cellCount);
    validateFrontierView(id, 'output.frontiers.cellCount', frontiers.cellCount, capacity);
    validateFrontierView(id, 'output.frontiers.sourceIds', frontiers.sourceIds, capacity);
    const statusViews = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.frontiers.status.${name}`, frontiers.status[name]])
    );
    for (const [path, view] of Object.entries(statusViews)) validateFrontierView(id, path, view, 1);

    const informationGain = captureFrontierInformationGain(
      id,
      captured.informationGain,
      output.informationGain,
      frontiers
    );
    const inputs = {
      'input.storage.values': occupancy.storage.values,
      'input.validity': occupancy.validity,
      sourceIds,
      parameters,
      'informationGain.rayOffsets': informationGain?.rayOffsets
    };
    const outputs = {
      'output.labels': labels,
      'output.validity': validity,
      'output.frontiers.ids': frontiers.ids,
      'output.frontiers.cellCount': frontiers.cellCount,
      'output.frontiers.sourceIds': frontiers.sourceIds,
      ...statusViews,
      'output.informationGain.visibleUnknownCellCount':
        informationGain?.output.visibleUnknownCellCount,
      'output.informationGain.bestRepresentative': informationGain?.output.bestRepresentative,
      'output.informationGain.status.complete': informationGain?.output.status.complete,
      'output.informationGain.status.invalidCount': informationGain?.output.status.invalidCount
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateFrontierOutputBindings(id, output);

    this.id = id;
    this.grid = grid;
    this.input = occupancy;
    this.sourceIds = sourceIds;
    this.parameters = parameters;
    this.connectivity = connectivity;
    this.maximumIterations = maximumIterations;
    this.output = {labels, validity, frontiers};
    this.informationGain = informationGain;
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.estimatedCommandNodeCount =
      getComponentCommandNodeEstimate(cellCount, maximumIterations, capacity > 0, false) +
      1 +
      Number(capacity > 0) +
      (informationGain ? getFrontierGainCommandNodeEstimate(capacity) : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, input, sourceIds, parameters, output, connectivity, maximumIterations} = this;
    const {informationGain} = this;
    const {frontiers, labels, validity} = output;
    const cellCount = labels.length;
    const capacity = frontiers.ids.length;
    preflightRasterConnectedComponents(graph, id, grid, connectivity, this.views);
    validateRasterStorageBindings(graph, id, [], {
      'component measurement column': Math.max(1, capacity) * Uint32Array.BYTES_PER_ELEMENT
    });
    if (informationGain) {
      preflightFrontierInformationGain(graph, id, cellCount, capacity, informationGain);
    }

    const classes = createTransientView(graph, `${id}-classes`, 'uint32', cellCount);
    const occupancyStates =
      informationGain && capacity > 0
        ? createTransientView(graph, `${id}-internal-information-gain-states`, 'uint32', cellCount)
        : undefined;
    const column = (name: string) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', capacity);
    const components = new GPURasterConnectedComponents({
      id: `${id}-components`,
      grid,
      input: {id: 'frontier-classes', format: 'uint32', storage: {kind: 'buffer', values: classes}},
      connectivity,
      maximumIterations,
      output: {
        labels,
        validity,
        components: {
          ids: frontiers.ids,
          cellCount: frontiers.cellCount,
          status: frontiers.status,
          classValues: column('class-values'),
          minimumColumn: column('minimum-column'),
          minimumRow: column('minimum-row'),
          maximumColumn: column('maximum-column'),
          maximumRow: column('maximum-row'),
          touchesRasterEdge: column('touches-raster-edge')
        }
      }
    });
    const componentNodes = components.getCommandNodes(graph);
    return [
      createFrontierClassificationNode(
        graph,
        id,
        grid,
        input,
        connectivity,
        classes,
        parameters,
        occupancyStates
      ),
      ...componentNodes,
      ...(capacity > 0 ? [createFrontierSourceIdsNode(graph, id, frontiers, sourceIds)] : []),
      ...(informationGain
        ? createFrontierInformationGainNodes(
            graph,
            id,
            grid,
            frontiers,
            informationGain,
            occupancyStates
          )
        : [])
    ];
  }
}

function captureFrontierGrid(id: string, grid: GPURasterMetadata): GPURasterMetadata {
  validateRequirement(id, grid != null, 'grid must describe a positive raster extent');
  const captured = captureConstructionFields(grid, [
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
    Array.isArray(captured.affine) &&
      captured.affine.length === 6 &&
      captured.affine.every(Number.isFinite),
    'grid affine must be six finite values'
  );
  return snapshotRasterGrid(captured);
}

function captureOccupancyBand(
  id: string,
  input: GPURasterOccupancyFrontiersProps['input']
): GPURasterOccupancyFrontiersProps['input'] {
  validateRequirement(id, input != null, 'input must be a buffer-backed occupancy band');
  const captured = captureConstructionFields(input, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const kind = captured.storage?.kind;
  validateRequirement(id, kind === 'buffer', 'input.storage.kind must be buffer');
  validateRequirement(
    id,
    captured.format === 'uint32' || captured.format === 'sint32',
    'input.format must be uint32 or sint32'
  );
  validateRequirement(
    id,
    (captured.scale ?? 1) === 1 && (captured.offset ?? 0) === 0,
    'input.scale and input.offset must be identity (1 and 0)'
  );
  const {values} = captureConstructionFields(captured.storage, ['values']);
  validateRequirement(
    id,
    values != null,
    `input.storage.values must contain packed ${captured.format} samples`
  );
  if (captured.format === 'sint32') {
    validateRequirement(
      id,
      captured.noDataValue === undefined,
      'sint32 occupancy uses input.validity for nodata'
    );
    validateRequirement(id, values.format === 'sint32', 'sint32 occupancy requires sint32 samples');
    return {
      ...captured,
      format: 'sint32',
      storage: {kind, values: values as GraphDataView<'sint32'>}
    };
  }
  validateRequirement(id, values.format === 'uint32', 'uint32 occupancy requires uint32 samples');
  return {
    ...captured,
    format: 'uint32',
    storage: {kind, values: values as GraphDataView<'uint32'>}
  };
}

function captureFrontierOutput(
  id: string,
  output: GPURasterOccupancyFrontiersOutput
): GPURasterOccupancyFrontiersOutput {
  validateRequirement(id, output != null, 'output must contain labels, validity and frontiers');
  const captured = captureConstructionFields(output, [
    'labels',
    'validity',
    'frontiers',
    'informationGain'
  ]);
  validateRequirement(
    id,
    captured.frontiers != null,
    'output.frontiers must contain table columns and status'
  );
  const frontiers = captureConstructionFields(captured.frontiers, [
    'ids',
    'cellCount',
    'sourceIds',
    'status'
  ]);
  validateRequirement(
    id,
    frontiers.status != null,
    'output.frontiers.status must contain one-row uint32 views'
  );
  const status = captureWritableStatusFields(
    id,
    frontiers.status,
    STATUS_FIELDS,
    'output.frontiers.status'
  );
  return {...captured, frontiers: {...frontiers, status}};
}

function validateFrontierView(id: string, path: string, view: GraphDataView, length: number): void {
  validateSinglePackedView(
    view,
    ['uint32'],
    {id, contributor: 'GPURasterOccupancyFrontiers'},
    path
  );
  validateViewLength(id, path, view, length);
}

function validateFrontierOutputBindings(
  id: string,
  output: GPURasterOccupancyFrontiersOutput
): void {
  const {frontiers, validity} = output;
  const {
    count,
    requiredCount,
    overflow,
    componentCount,
    complete,
    converged,
    iterationCount,
    iterationLimitReached
  } = frontiers.status;
  // These are the co-bound borrowed destinations of the delegated component passes.
  const published = {
    'output.frontiers.status.count': count,
    'output.frontiers.status.overflow': overflow,
    'output.frontiers.status.componentCount': componentCount,
    'output.frontiers.status.complete': complete,
    'output.frontiers.status.iterationLimitReached': iterationLimitReached
  };
  const convergence = {'output.frontiers.status.converged': converged};
  const required = {'output.frontiers.status.requiredCount': requiredCount};
  validateDisjointWritableViews(id, published, {strictAlignedBindings: true});
  validateWritableBuffersDisjointFromReadOnly(id, published, {...convergence, ...required});
  validateWritableBuffersDisjointFromReadOnly(id, {'output.validity': validity}, required);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.frontiers.status.iterationCount': iterationCount},
    convergence
  );
  if (frontiers.ids.length > 0) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.frontiers.sourceIds': frontiers.sourceIds},
      {'output.frontiers.ids': frontiers.ids, 'output.frontiers.status.count': count}
    );
  }
}
