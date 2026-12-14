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
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph
} from '../raster-band-utils';
import {validateRasterExpansionBand} from '../raster-expansion-utils';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  createTopographicCorrectionNode,
  createTopographicIncidenceNode
} from './topographic-correction-kernels';
import {GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH} from './topographic-correction-parameters';

/** Default contributor ID shared with the named graph operation. @internal */
export const RASTER_TOPOGRAPHIC_CORRECTION_ID = 'raster-topographic-correction';

// The published raster canonicalization operators dispatch 8×8 workgroups.
const BAND_CONVERSION_WORKGROUP_SIZE = 8;

/** Caller-owned row-major outputs with exactly one row per pixel. */
export type GPURasterTopographicCorrectionOutput = {
  /** Signed cosine of local incidence in [-1, 1], or NaN for invalid angles or terrain. */
  incidenceCosine: GraphDataView<'float32'>;
  /** Corrected calibrated reflectance, or NaN where the correction is undefined. */
  values: GraphDataView<'float32'>;
  /** 1 where the corrected value is usable, 0 otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Bitmask defined by GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS, zero for a usable pixel. */
  status: GraphDataView<'uint32'>;
};

export type GPURasterTopographicCorrectionProps = {
  /** Distinct node and resource prefix. */
  id?: string;
  /** Shared raster grid, including its row order. */
  grid: GPURasterMetadata;
  /** Band of unitless reflectance after its scale and offset are applied. */
  input: GPURasterBand;
  /** Packed GPUTerrainDerivatives results with slopeUnits 'degrees'. */
  terrain: {
    /** One slope per pixel, in [0, 90] degrees. */
    slope: GraphDataView<'float32'>;
    /** One downslope bearing per pixel, clockwise from north in [0, 360); flat may use -1. */
    aspect: GraphDataView<'float32'>;
    /** Optional terrain mask; a zero marks a missing derivative. */
    validity?: GraphDataView<'uint32'>;
  };
  /** Packed GPUSolarPosition results, both scene-wide (one row) or both grid-sized. */
  sun: {
    /** Direction to the sun, degrees clockwise from the same north reference as aspect. */
    azimuth: GraphDataView<'float32'>;
    /** Altitude above the horizon in degrees, in [-90, 90]. Use geometric altitude. */
    altitude: GraphDataView<'float32'>;
  };
  /** Per-frame float32 settings from getGPURasterTopographicCorrectionParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned outputs with byte ranges disjoint from inputs and from each other. */
  output: GPURasterTopographicCorrectionOutput;
};

/**
 * Corrects one reflectance band by horizontal-to-local direct illumination, with optional C.
 *
 * Compile-time: grid and band metadata, view layouts, and presence of validity inputs. Per-frame:
 * all view contents, including sun, slope, aspect and both parameters. The derivative producer
 * supplies ground-corrected angles using its own cellSizeMode. Align the aspect and solar azimuth
 * bearing frames before passing them here (e.g. grid north versus true north on a projected or
 * rotated grid). The correction reads angles, so it uses neither distances nor cell areas.
 * Local self-shadow and night are reported from the angles. Distant terrain occlusion requires
 * a separate cast-shadow input mask on the reflectance band. No clamping to [0, 1] is performed.
 */
export class GPURasterTopographicCorrection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly correctedBand: Readonly<GPURasterBufferBand<'float32'>>;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: Readonly<GPURasterTopographicCorrectionProps>;
  private readonly cellCount: number;
  private readonly commandNodes = new WeakMap<object, readonly GPUCommandNode[]>();

  constructor(props: GPURasterTopographicCorrectionProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'terrain',
      'sun',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? RASTER_TOPOGRAPHIC_CORRECTION_ID;
    this.id = id;
    const grid = snapshotRasterGrid(fields.grid);
    const input = Object.freeze(snapshotRasterBand(fields.input));
    const terrain = captureConstructionFields(fields.terrain, ['slope', 'aspect', 'validity']);
    const sun = captureConstructionFields(fields.sun, ['azimuth', 'altitude']);
    const output = captureConstructionFields(fields.output, [
      'incidenceCosine',
      'values',
      'validity',
      'status'
    ]);

    validateRasterExpansionBand(id, 'input', input);
    validateFiniteNumber(id, 'input.scale', input.scale ?? 1);
    validateFiniteNumber(id, 'input.offset', input.offset ?? 0);
    const {pixelCount} = new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});
    if (input.storage.kind === 'texture') {
      validateRequirement(
        id,
        (input.storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'input.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }

    const identity = {id, contributor: 'GPURasterTopographicCorrection'};
    validateSinglePackedView(terrain.slope, ['float32'], identity, 'terrain.slope');
    validateSinglePackedView(terrain.aspect, ['float32'], identity, 'terrain.aspect');
    validateSinglePackedView(sun.azimuth, ['float32'], identity, 'sun.azimuth');
    validateSinglePackedView(sun.altitude, ['float32'], identity, 'sun.altitude');
    validateSinglePackedView(fields.parameters, ['float32'], identity, 'parameters');
    validateSinglePackedView(
      output.incidenceCosine,
      ['float32'],
      identity,
      'output.incidenceCosine'
    );
    validateSinglePackedView(output.values, ['float32'], identity, 'output.values');
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateSinglePackedView(output.status, ['uint32'], identity, 'output.status');
    if (terrain.validity !== undefined) {
      validateSinglePackedView(terrain.validity, ['uint32'], identity, 'terrain.validity');
      validateViewLength(id, 'terrain.validity', terrain.validity, pixelCount);
    }
    for (const [name, view] of Object.entries({
      'terrain.slope': terrain.slope,
      'terrain.aspect': terrain.aspect,
      'output.incidenceCosine': output.incidenceCosine,
      'output.values': output.values,
      'output.validity': output.validity,
      'output.status': output.status
    })) {
      validateViewLength(id, name, view, pixelCount);
    }
    validateRequirement(
      id,
      sun.azimuth.length === 1 || sun.azimuth.length === pixelCount,
      `sun.azimuth must have 1 or ${pixelCount} rows`
    );
    validateViewLength(id, 'sun.altitude', sun.altitude, sun.azimuth.length);
    validateViewLength(
      id,
      'parameters',
      fields.parameters,
      GPU_RASTER_TOPOGRAPHIC_CORRECTION_PARAMETER_LENGTH
    );
    const terrainAndSunViews = [
      terrain.slope,
      terrain.aspect,
      ...(terrain.validity ? [terrain.validity] : []),
      sun.azimuth,
      sun.altitude
    ];
    const inputBandViews = getRasterBandViews(input);
    const calibratedBuffer = isCalibratedBufferBand(input);
    validateRasterWritableDispatches(
      id,
      [...terrainAndSunViews, fields.parameters, ...inputBandViews],
      Object.values(output),
      [
        {inputs: terrainAndSunViews, outputs: [output.incidenceCosine]},
        {
          // The optional conversion stage only writes fresh graph-owned buffers.
          inputs: [
            fields.parameters,
            output.incidenceCosine,
            ...(calibratedBuffer ? inputBandViews : [])
          ],
          outputs: [output.values, output.validity, output.status]
        }
      ]
    );
    this.plan = Object.freeze({...fields, grid, input, terrain, sun, output});
    this.cellCount = pixelCount;
    this.correctedBand = Object.freeze({
      id: `${id}-reflectance`,
      format: 'float32',
      storage: Object.freeze({kind: 'buffer', values: output.values}),
      validity: output.validity
    });
    this.estimatedCommandNodeCount = calibratedBuffer ? 2 : 3;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];

    const {id, plan, cellCount} = this;
    const {input, grid, parameters, sun, terrain, output} = plan;
    validateRasterBandBelongsToGraph(id, graph, input, []);
    validateGraphChunkBindingRanges(graph, id, {
      'input.storage.values': input.storage.kind === 'buffer' ? input.storage.values : undefined,
      'input.validity': input.validity,
      'terrain.slope': terrain.slope,
      'terrain.aspect': terrain.aspect,
      'terrain.validity': terrain.validity,
      'sun.azimuth': sun.azimuth,
      'sun.altitude': sun.altitude,
      parameters,
      'output.incidenceCosine': output.incidenceCosine,
      'output.values': output.values,
      'output.validity': output.validity,
      'output.status': output.status
    });

    // Each scratch plane has one 32-bit word per pixel. Check its binding and allocation first.
    const scratchByteLength = cellCount * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'scratch plane',
      scratchByteLength,
      'use smaller raster tiles'
    );
    const limits = graph.device.limits;
    validateMaximumCount(id, 'scratch plane bytes', scratchByteLength, limits.maxBufferSize);
    const canonicalInput = isCalibratedBufferBand(input);
    validateMaximumCount(
      id,
      'correction storage bindings',
      canonicalInput && !input.validity ? 7 : 8,
      limits.maxStorageBuffersPerShaderStage
    );
    if (!canonicalInput) {
      const axes = [
        ['grid.width', grid.width],
        ['grid.height', grid.height]
      ] as const;
      for (const [name, length] of axes) {
        validateMaximumCount(
          id,
          `${name} conversion workgroups`,
          Math.ceil(length / BAND_CONVERSION_WORKGROUP_SIZE),
          limits.maxComputeWorkgroupsPerDimension
        );
      }
    }

    const horizontalCosine = createContributorTransientView(
      graph,
      `${id}-internal-horizontal-cosine`,
      'float32',
      cellCount
    );
    const source = canonicalInput
      ? {band: input, nodes: []}
      : getRasterBufferBandNodes(graph, `${id}-internal-band`, input, grid, true);
    // Canonicalization returns float32 for both texture and calibrated buffer sources.
    const band = source.band as GPURasterBufferBand<'float32'>;
    const nodes = Object.freeze([
      ...source.nodes,
      createTopographicIncidenceNode(
        graph,
        id,
        terrain,
        sun,
        output.incidenceCosine,
        horizontalCosine
      ),
      createTopographicCorrectionNode(
        graph,
        id,
        band.storage.values,
        band.validity,
        parameters,
        horizontalCosine,
        output
      )
    ]);
    this.commandNodes.set(graph, nodes as readonly GPUCommandNode[]);
    return nodes;
  }
}

function isCalibratedBufferBand(band: GPURasterBand): band is GPURasterBufferBand<'float32'> {
  return (
    band.storage.kind === 'buffer' &&
    band.format === 'float32' &&
    (band.scale ?? 1) === 1 &&
    (band.offset ?? 0) === 0 &&
    band.noDataValue === undefined
  );
}
