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
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {getTerrainAdaptiveMeshNodes} from './terrain-adaptive-mesh-nodes';
import {
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  TERRAIN_ADAPTIVE_MESH_OPERATION,
  TERRAIN_ADAPTIVE_MESH_STATUS_WORDS,
  getTerrainAdaptiveMeshAffine
} from './terrain-adaptive-mesh-parameters';

/** All status words are exactly one uint32 row and overwritten on each submission. */
export type GPUTerrainAdaptiveMeshStatus = Required<
  Pick<
    GPUGeneratedGeometryStatusPort,
    Exclude<(typeof TERRAIN_ADAPTIVE_MESH_STATUS_WORDS)[number], 'validity'>
  >
> & {
  /** One when the parameters, DEM samples and selected triangles in rounded XY are usable. */
  validity: GraphDataView<'uint32'>;
};

export type GPUTerrainAdaptiveMeshOutput = {
  /** Float32 x, y, elevation at selected samples, compacted in row-major sample order. */
  vertices: GraphDataView<'float32x3'>;
  /** DEM sample row (row * width + column) for each compact vertex. Same capacity as vertices. */
  vertexSourceRows: GraphDataView<'uint32'>;
  /** Uint32 triples indexing compact vertices, counterclockwise in the published coordinates. */
  triangles: GraphDataView<'uint32x3'>;
  /** See the contributor for the meaning of counts, overflow and completeness. */
  status: GPUTerrainAdaptiveMeshStatus;
};

export type GPUTerrainAdaptiveMeshProps = {
  id?: string;
  /** Square raster metadata, with side 2^k + 1 and a nonsingular affine. */
  grid: GPURasterMetadata;
  /** Packed row-major float32 samples in elevation units, with optional validity and raw nodata. */
  elevation: GPURasterBufferBand<'float32'>;
  /** Values from getGPUTerrainAdaptiveMeshParameterValues. Only maxError changes on replay. */
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainAdaptiveMeshOutput;
};

const OUTPUT_KEYS = ['vertices', 'vertexSourceRows', 'triangles', 'status'] as const;
const BAND_KEYS = ['format', 'storage', 'validity', 'noDataValue', 'scale', 'offset'] as const;
// At most three hierarchy levels at the grid cap (and one final reduction copy, if needed).
const REDUCTION_NODE_ALLOWANCE = 4;
// Each of the two packed scans reaches at most three hierarchy levels and two offset passes.
const SCAN_NODE_ALLOWANCE = 5;

/**
 * A conforming right-triangle bintree mesh of a square DEM. The conservative bound on
 * absolute vertical error applies throughout the finest piecewise-linear DEM in sample-grid
 * space. X and y use the raster affine (pixel centers for area grids), rounded to float32.
 * The GPU checks winding on those exact stored coordinates. A collapsed, inverted or uncertified
 * triangle refuses the tile before any geometry is written. Source rows retain the lattice positions.
 *
 * Compile-time: ID, grid, view bindings and capacities, band format and missing-value metadata.
 * Per-frame: DEM and validity contents and maxError. Mask zero, a raw sentinel, or nonfinite
 * elevation anywhere refuses the whole tile. Nonidentity band calibration is unsupported.
 *
 * status.count / status.vertexCount count the published prefixes. Their corresponding required
 * counts describe the exact selected mesh before capacity limits. Triangle capacity clips a
 * deterministic prefix. If vertices overflow, no triangles are written so no index can dangle.
 * status.complete certifies a usable mesh with neither overflow. status.approximation marks
 * selection coarser than the finest triangulation even when its geometric error is zero.
 * status.invalidCount counts missing samples. status.iterationCount is the fixed number of
 * levels evaluated (2 * log2(width - 1)), or zero if input checks skipped the error passes.
 * Unused capacity stays untouched.
 */
export class GPUTerrainAdaptiveMesh implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly sampleCount: number;
  private readonly triangleSlots: number;
  private readonly splitLevelCount: number;
  private readonly affine: readonly number[];
  private readonly width: number;
  private readonly sampleOffset: number;
  private readonly elevation: GraphDataView<'float32'>;
  private readonly validity?: GraphDataView<'uint32'>;
  private readonly noDataValue?: number;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: GPUTerrainAdaptiveMeshOutput;

  constructor(props: GPUTerrainAdaptiveMeshProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'elevation',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'terrain-adaptive-mesh';
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    const grid = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const affine = getTerrainAdaptiveMeshAffine(id, grid);
    const sampleCount = grid.width * grid.height;
    const maximumTriangles = 2 * (grid.width - 1) ** 2;
    validateRequirement(
      id,
      captured.elevation != null,
      'elevation must supply a float32 buffer band'
    );
    const band = captureConstructionFields(captured.elevation, BAND_KEYS);
    const storage = band.storage && captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(
      id,
      band.format === 'float32' && storage?.kind === 'buffer',
      'elevation must have float32 buffer storage'
    );
    validateRequirement(
      id,
      (band.scale === undefined || band.scale === 1) &&
        (band.offset === undefined || band.offset === 0),
      'elevation.scale and elevation.offset must be identity (1 and 0)'
    );
    if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
      validateFiniteNumber(id, 'elevation.noDataValue', band.noDataValue);
    }
    validateRequirement(
      id,
      captured.output != null,
      'output must supply vertices, triangles and status'
    );
    const destinations = captureConstructionFields(captured.output, OUTPUT_KEYS);
    validateRequirement(
      id,
      destinations.status != null,
      'output.status must supply mesh status views'
    );
    validateStatusFields(
      id,
      destinations.status,
      TERRAIN_ADAPTIVE_MESH_STATUS_WORDS,
      name => `output.status.${String(name)} is unsupported; supply only mesh status fields`
    );
    const status = captureConstructionFields(
      destinations.status,
      TERRAIN_ADAPTIVE_MESH_STATUS_WORDS
    );
    const output = {...destinations, status};
    const inputs = [
      ['parameters', captured.parameters, 'float32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH],
      ['elevation.storage.values', storage.values, 'float32', sampleCount],
      ...(band.validity === undefined
        ? []
        : [['elevation.validity', band.validity, 'uint32', sampleCount] as const])
    ] as const;
    const outputs = [
      ['output.vertices', output.vertices, 'float32x3', undefined],
      ['output.vertexSourceRows', output.vertexSourceRows, 'uint32', output.vertices?.length],
      ['output.triangles', output.triangles, 'uint32x3', undefined],
      ...TERRAIN_ADAPTIVE_MESH_STATUS_WORDS.map(
        name => [`output.status.${name}`, status[name], 'uint32', 1] as const
      )
    ] as const;
    const owners = new Map<unknown, string>();
    for (const [access, views] of [
      ['read', inputs],
      ['write', outputs]
    ] as const) {
      for (const [name, view, format, length] of views) {
        validateSinglePackedView(view, [format], `${id} ${name}`);
        if (length !== undefined) validateViewLength(id, name, view, length);
        const identity = getGraphViewBufferIdentity(view);
        const owner = owners.get(identity);
        if (access === 'write') {
          validateRequirement(
            id,
            owner === undefined,
            `${name} must use a distinct physical buffer; conflicts with ${owner}`
          );
        }
        if (owner === undefined) owners.set(identity, name);
      }
    }
    validateCapacity(id, 'output.vertices capacity', output.vertices.length, 0, sampleCount);
    validateCapacity(id, 'output.triangles capacity', output.triangles.length, 0, maximumTriangles);

    this.id = id;
    this.sampleCount = sampleCount;
    this.triangleSlots = 2 * maximumTriangles;
    this.splitLevelCount = 2 * Math.log2(grid.width - 1);
    this.estimatedCommandNodeCount =
      10 + 2 * this.splitLevelCount + REDUCTION_NODE_ALLOWANCE + 2 * SCAN_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.affine = affine;
    this.width = grid.width;
    this.sampleOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
    this.elevation = storage.values;
    this.validity = band.validity;
    this.noDataValue = band.noDataValue;
    this.parameters = captured.parameters;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      sampleCount,
      triangleSlots,
      splitLevelCount,
      width,
      sampleOffset,
      affine,
      elevation,
      validity,
      parameters,
      noDataValue,
      output
    } = this;
    validateGraphViewsBelongToGraph(id, graph, [
      elevation,
      validity,
      parameters,
      output.vertices,
      output.vertexSourceRows,
      output.triangles,
      ...Object.values(output.status)
    ]);
    validateMaximumCount(
      id,
      'mesh storage bindings per shader stage',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateTerrainBindings(
      graph,
      id,
      {
        elevation,
        validity,
        parameters,
        output: {
          status: output.status,
          ...(output.vertices.length > 0
            ? {
                vertices: output.vertices,
                vertexSourceRows: output.vertexSourceRows,
                ...(output.triangles.length > 0 ? {triangles: output.triangles} : {})
              }
            : {})
        }
      },
      {
        'triangle selection and each triangle scan plane': triangleSlots * 4,
        'rounded sample XY': sampleCount * 8,
        'error level indirect arguments': splitLevelCount * 12
      }
    );
    // The largest dispatch and the published scan/reduction use 256-wide workgroups.
    preflightWGSLKernelNode(graph, {
      id,
      operation: TERRAIN_ADAPTIVE_MESH_OPERATION,
      bindings: [],
      invocationCount: triangleSlots,
      workgroupSize: 256
    });
    return getTerrainAdaptiveMeshNodes(graph, {
      id,
      sampleCount,
      triangleSlots,
      splitLevelCount,
      width,
      sampleOffset,
      affine,
      elevation,
      validity,
      parameters,
      noDataValue,
      output
    });
  }
}
