// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {getVegetationStandNodes} from './vegetation-stand-nodes';
import {
  GPU_VEGETATION_STAND_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT,
  GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS,
  GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT,
  GPU_VEGETATION_STAND_PARAMETER_LENGTH,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  VEGETATION_STAND_ID
} from './vegetation-stand-parameters';

export type GPUVegetationStandSpeciesOutput = {
  /** Biomass density in the same mass per unit area as the species' maximumBiomass. */
  biomass: GraphDataView<'float32'>;
  /** Canopy cover fraction in [0, 1], with positive cover at least 2^-20. */
  cover: GraphDataView<'float32'>;
};

/** Every field is one uint32 word and is rewritten on each execution. */
export type GPUVegetationStandModelStatus = Required<GPUIterationStatusPort> & {
  /** One if the per-frame species table was usable. Check output.validity for missing terrain. */
  validity: GraphDataView<'uint32'>;
  /** Number of years simulated in this execution, zero if the species table was invalid. */
  iterationCount: GraphDataView<'uint32'>;
  /** One if the requested horizon was reached, including a valid request for zero years. */
  converged: GraphDataView<'uint32'>;
  /** One if maximumIterations was below the requested horizon and the table was valid. */
  iterationLimitReached: GraphDataView<'uint32'>;
};

export type GPUVegetationStandModelOutput = {
  /** One pair of caller-owned rasters per row of speciesParameters, in the same order. */
  species: readonly GPUVegetationStandSpeciesOutput[];
  /** Nonzero if the cell and table are usable. Missing cells write NaN in every output band. */
  validity: GraphDataView<'uint32'>;
  status: GPUVegetationStandModelStatus;
};

export type GPUVegetationStandModelProps = {
  id?: string;
  /** All inputs and outputs share this affine grid and its row order. */
  grid: GPURasterMetadata;
  /** Aligned elevation band, calibrated to meters. */
  elevation: GPURasterBand;
  /** Aligned nonnegative energy band in Wh/m², for example GPUSolarIrradiance insolation. */
  insolation: GPURasterBand;
  /** Aligned moisture proxy, for example GPUTerrainHydrologicIndices wetnessIndex. */
  moisture: GPURasterBand;
  /** Values from getGPUVegetationStandModelParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Values from getGPUVegetationStandSpeciesParameterValues, with one row per output pair. */
  speciesParameters: GraphDataView<'float32'>;
  /** Maximum annual rounds per execution, including zero. Defaults to 32. */
  maximumIterations?: number;
  output: GPUVegetationStandModelOutput;
};

const INPUT_BANDS = ['elevation', 'insolation', 'moisture'] as const;
const SPECIES_OUTPUT_FIELDS = ['biomass', 'cover'] as const;
const STATUS_FIELDS = ['validity', 'iterationCount', 'converged', 'iterationLimitReached'] as const;

type Port = readonly [
  name: string,
  view: GraphDataView,
  format: GraphDataView['format'],
  length: number
];

/**
 * Generates a stand from bare ground over a bounded annual horizon and a fixed environment.
 * Each year uses one immutable previous state. Eligible species propose recruitment using
 * Philox priorities. Strict local maxima among the four edge-sharing cells recruit, with ties
 * resolved by lower species index within a cell and lower row-major pixel index between cells.
 * Prior neighbor cover shades growth and recruitment. Local crowding reduces survival even in a
 * single-species stand. A unit cover capacity scales excess total cover proportionally. Cover
 * below 2^-20 is treated as absent. Convergence reports horizon completion.
 *
 * Compile-time: ID, grid, input band metadata and representation, view bindings, species count,
 * and maximumIterations. Per-frame: predictor and validity samples, species and simulation
 * parameter view contents. The stencil uses cell adjacency, so it measures no ground distance or
 * area. Each execution starts at year zero and preserves the input affine in its raster output.
 */
export class GPUVegetationStandModel implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  /** Borrowed bands named biomass-0, cover-0, biomass-1, cover-1, and so on. */
  readonly raster: GPURaster;
  private readonly props: GPUVegetationStandModelProps & {maximumIterations: number};
  private readonly cellCount: number;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUVegetationStandModelProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      ...INPUT_BANDS,
      'parameters',
      'speciesParameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? VEGETATION_STAND_ID;
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    validateRequirement(
      id,
      Array.isArray(captured.grid.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, GPU_VEGETATION_STAND_MAXIMUM_CELL_COUNT);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    const maximumIterations =
      captured.maximumIterations ?? GPU_VEGETATION_STAND_DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS
    );

    validateRequirement(
      id,
      captured.output != null,
      'output must supply species, validity and status'
    );
    const destinations = captureConstructionFields(captured.output, [
      'species',
      'validity',
      'status'
    ]);
    validateRequirement(id, Array.isArray(destinations.species), 'output.species must be an array');
    const speciesCount = destinations.species.length;
    validateCapacity(
      id,
      'output.species.length',
      speciesCount,
      1,
      GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT
    );
    // Capture just the validated prefix before reading any getter on an output entry.
    const speciesEntries: GPUVegetationStandSpeciesOutput[] = [];
    for (let speciesIndex = 0; speciesIndex < speciesCount; speciesIndex++) {
      speciesEntries.push(destinations.species[speciesIndex]);
    }
    const species = Object.freeze(
      speciesEntries.map((entry, index) => {
        validateRequirement(
          id,
          entry != null,
          `output.species[${index}] must supply biomass and cover`
        );
        return captureConstructionFields(entry, SPECIES_OUTPUT_FIELDS);
      })
    );
    validateRequirement(id, destinations.status != null, 'output.status must supply status views');
    const status = captureWritableStatusFields(id, destinations.status, STATUS_FIELDS);
    const output = {...destinations, species, status};

    const inputPorts: Port[] = [
      ['parameters', captured.parameters, 'uint32', GPU_VEGETATION_STAND_PARAMETER_LENGTH],
      [
        'speciesParameters',
        captured.speciesParameters,
        'float32',
        speciesCount * GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH
      ]
    ];
    const captureBand = (name: (typeof INPUT_BANDS)[number]): GPURasterBand => {
      const band = captured[name];
      validateRequirement(id, band != null, `${name} must supply a raster band`);
      validateRequirement(
        id,
        band.storage?.kind === 'buffer' || band.storage?.kind === 'texture',
        `${name}.storage must supply buffer or texture storage`
      );
      const snapshot = snapshotRasterBand(band);
      validateRequirement(
        id,
        typeof snapshot.id === 'string' && snapshot.id.length > 0,
        `${name}.id must be nonempty`
      );
      validateRequirement(
        id,
        snapshot.format === 'float32' ||
          snapshot.format === 'uint32' ||
          snapshot.format === 'sint32',
        `${name}.format must be float32, sint32 or uint32`
      );
      if (snapshot.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, snapshot.scale);
      if (snapshot.offset !== undefined)
        validateFiniteNumber(id, `${name}.offset`, snapshot.offset);
      if (snapshot.validity !== undefined) {
        inputPorts.push([`${name}.validity`, snapshot.validity, 'uint32', cellCount]);
      }
      if (snapshot.storage.kind === 'buffer') {
        validateRequirement(
          id,
          snapshot.storage.values != null,
          `${name}.storage.values must be a view`
        );
        inputPorts.push([
          `${name}.storage.values`,
          snapshot.storage.values,
          snapshot.format,
          cellCount
        ]);
      } else {
        validateRequirement(
          id,
          snapshot.storage.view != null,
          `${name}.storage.view must be a texture view`
        );
        validateRasterTextureBand(`${id} ${name}`, snapshot, grid);
      }
      return snapshot;
    };
    const elevation = captureBand('elevation');
    const insolation = captureBand('insolation');
    const moisture = captureBand('moisture');
    const outputPorts: Port[] = [
      ...species.flatMap((entry, index) =>
        SPECIES_OUTPUT_FIELDS.map(
          field =>
            [`output.species[${index}].${field}`, entry[field], 'float32', cellCount] as const
        )
      ),
      ['output.validity', output.validity, 'uint32', cellCount],
      ...STATUS_FIELDS.map(field => [`output.status.${field}`, status[field], 'uint32', 1] as const)
    ];
    const owners = new Map<unknown, string>();
    for (const [name, view, format, length] of inputPorts) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      owners.set(getGraphViewBufferIdentity(view), name);
    }
    const inputBands = {elevation, insolation, moisture};
    for (const name of INPUT_BANDS) {
      const band = inputBands[name];
      if (band.storage.kind === 'buffer') {
        // The published raster contract also validates the nodata domain and graph ownership.
        new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [band]});
      }
    }
    for (const [name, view, format, length] of outputPorts) {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      validateRequirement(
        id,
        owner === undefined,
        `${name} must use a distinct physical buffer; conflicts with ${owner}`
      );
      owners.set(identity, name);
    }

    // Up to three band conversions, three setup nodes, three nodes per year, and publication.
    this.estimatedCommandNodeCount = 7 + 3 * maximumIterations + speciesCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.views = Object.fromEntries(
      [...inputPorts, ...outputPorts].map(([name, view]) => [name, view])
    );
    this.props = {...captured, grid, ...inputBands, maximumIterations, output};
    this.raster = new GPURaster({
      id: `${id}-output`,
      metadata: grid,
      bands: species.flatMap((entry, index) =>
        SPECIES_OUTPUT_FIELDS.map(field => ({
          id: `${field}-${index}`,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: entry[field]},
          validity: output.validity
        }))
      )
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    for (const name of INPUT_BANDS) {
      validateRasterBandBelongsToGraph(this.id, graph, this.props[name], []);
    }
    return getVegetationStandNodes(graph, this.id, this.props, this.cellCount, this.views);
  }
}
