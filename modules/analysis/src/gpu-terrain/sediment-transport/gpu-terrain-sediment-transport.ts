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
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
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
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-band-utils';
import {getErosionReductionShapes} from '../hydraulic-erosion/terrain-hydraulic-erosion-nodes';
import type {GPUTerrainSurfaceRunoffStatus} from '../surface-runoff/gpu-terrain-surface-runoff';
import {getGPUTerrainSurfaceRunoffFaceCount} from '../surface-runoff/terrain-surface-runoff-parameters';
import {getSedimentTransportNodes} from './terrain-sediment-transport-nodes';
import {
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  SEDIMENT_EXTERNAL_MASS_FIELDS,
  SEDIMENT_MASS_FIELDS,
  SEDIMENT_OPERATION,
  SEDIMENT_SOURCE_VIEW_FIELDS,
  validateSedimentGrid
} from './terrain-sediment-transport-parameters';

/** Inputs for one accepted step of closed surface runoff with rain and/or infiltration. */
export type GPUTerrainSedimentTransportWaterSources = {
  /** Use 'after-advection' for Tier B. The default 'before-advection' matches Tier A. */
  sourceOrder?: 'before-advection' | 'after-advection';
  /** Resolved finite, nonnegative row-major rainfall rate in m/s. Omission means zero. */
  rainfall?: GraphDataView<'float32'>;
  /** Resolved finite, nonnegative row-major infiltration capacity in m/s. Omission means zero. */
  infiltration?: GraphDataView<'float32'>;
  /** Finite, nonnegative equivalent bed volume per unit of rainwater. Omission means clean rain. */
  rainfallConcentration?: GraphDataView<'float32'>;
  /** Signed runoff depth correction at the start of the step. Omission means zero. */
  depthRemainder?: GraphDataView<'float32'>;
  /** One closed runoff step must have completed and published its accepted discharge. */
  status: Pick<GPUTerrainSurfaceRunoffStatus, 'complete' | 'iterationCount'>;
};

export type GPUTerrainSedimentTransportFlow = {
  /** Unscaled donor depth in meters. Supply start depth for sourced runoff. Missing depths close faces. */
  depth: GPURasterBufferBand<'float32'>;
  /** Overrides the default duration. With waterSources, supply runoff status.lastTimeStep. */
  timeStep?: GraphDataView<'float32'>;
} & (
  | {
      /** Cell-centered velocity in m/s along increasing column and row, in that order. */
      velocity: GraphDataView<'float32x2'>;
      faceDischarge?: never;
      waterSources?: never;
    }
  | {
      velocity?: never;
      /** Signed volumetric discharge in m³/s in surface-runoff face order. */
      faceDischarge: GraphDataView<'float32'>;
      waterSources?: GPUTerrainSedimentTransportWaterSources;
    }
);

/** Float32 scalar volumes in m³ of equivalent bed material, relative to the input elevation datum. */
export type GPUTerrainSedimentTransportMassBalance = {
  initialMaterial: GraphDataView<'float32'>;
  storedMaterial: GraphDataView<'float32'>;
  /** Zero for this contributor's closed domain. */
  outflow: GraphDataView<'float32'>;
  /** Stored minus initial minus rainIn plus infiltrationLoss, evaluated before rounding. */
  residual: GraphDataView<'float32'>;
  /** External sediment added with rainfall, summed over accepted steps. */
  rainIn?: GraphDataView<'float32'>;
  /** External sediment removed with infiltrated water, summed over accepted steps. */
  infiltrationLoss?: GraphDataView<'float32'>;
  /** Net material transferred from bed to suspension. Positive means net erosion. */
  bedExchange?: GraphDataView<'float32'>;
};

export type GPUTerrainSedimentTransportStatus = Required<
  Pick<GPUCompletenessStatusPort, 'complete'> & Pick<GPUApproximationStatusPort, 'approximation'>
> & {
  /** One when initial state, forcing and the material ledger are usable. */
  validity: GraphDataView<'uint32'>;
  /** Number of accepted physical timesteps. */
  stepCount: GraphDataView<'uint32'>;
  /** One if a proposed step could export more than the donor water column. */
  cflExceeded: GraphDataView<'uint32'>;
  /** One if usable and absolute material residual exceeds the configured tolerance. */
  massBalanceExceeded: GraphDataView<'uint32'>;
  massBalance: GPUTerrainSedimentTransportMassBalance;
};

export type GPUTerrainSedimentTransportOutput = {
  /** Packed bed elevations in meters. Initialize the next batch by using this as a band. */
  elevation: GraphDataView<'float32'>;
  /** Packed suspended material as equivalent bed thickness in meters. */
  sediment: GraphDataView<'float32'>;
  /** One for a usable bed and sediment row. Missing rows publish NaN in both outputs. */
  validity: GraphDataView<'uint32'>;
  status: GPUTerrainSedimentTransportStatus;
};

export type GPUTerrainSedimentTransportProps = {
  id?: string;
  /** Orthogonal raster grid, axis-aligned when ground sizes vary with latitude. */
  grid: GPURasterMetadata;
  /** Defaults to uniform, with the affine axes measured in meters. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Initial unscaled bed elevations in meters. Masked or NaN cells are impermeable. */
  elevation: GPURasterBufferBand<'float32'>;
  /** Initial packed nonnegative suspended thickness in meters of equivalent bed material. */
  sediment: GraphDataView<'float32'>;
  /** One prescribed flow per physical step, in time order. Empty publishes the initial state. */
  flowSteps: readonly GPUTerrainSedimentTransportFlow[];
  /** Contents from getGPUTerrainSedimentTransportParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainSedimentTransportOutput;
};

export const SEDIMENT_STATUS_WORDS = [
  'complete',
  'approximation',
  'validity',
  'stepCount',
  'cflExceeded',
  'massBalanceExceeded'
] as const;
const STATUS_FIELDS = [...SEDIMENT_STATUS_WORDS, 'massBalance'] as const;

function captureSedimentBand(
  id: string,
  name: string,
  band: GPURasterBufferBand<'float32'>
): GPURasterBufferBand<'float32'> {
  validateRequirement(id, band != null, `${name} must supply a raster band`);
  const fields = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'scale',
    'offset',
    'noDataValue',
    'validity'
  ]);
  const storage = fields.storage && captureConstructionFields(fields.storage, ['kind', 'values']);
  validateRequirement(
    id,
    fields.format === 'float32' && storage?.kind === 'buffer',
    `${name} must use float32 buffer storage`
  );
  validateRequirement(
    id,
    typeof fields.id === 'string' && fields.id.length > 0,
    `${name}.id must be nonempty`
  );
  validateRequirement(
    id,
    (fields.scale === undefined || fields.scale === 1) &&
      (fields.offset === undefined || fields.offset === 0),
    `${name} scale and offset must be 1 and 0 when supplied`
  );
  if (fields.noDataValue !== undefined && !Number.isNaN(fields.noDataValue)) {
    validateFiniteNumber(
      id,
      `${name}.noDataValue`,
      fields.noDataValue,
      -3.4028234663852886e38,
      3.4028234663852886e38
    );
  }
  return {...fields, storage};
}

function captureWaterSources(
  id: string,
  step: string,
  sources: GPUTerrainSedimentTransportWaterSources,
  timeStep: GraphDataView<'float32'> | undefined
): GPUTerrainSedimentTransportWaterSources {
  const path = `${step}.waterSources`;
  validateRequirement(
    id,
    sources != null && typeof sources === 'object',
    `${path} must supply runoff inputs`
  );
  const fields = captureConstructionFields(sources, [
    'sourceOrder',
    'rainfall',
    'infiltration',
    'rainfallConcentration',
    'depthRemainder',
    'status'
  ]);
  validateRequirement(
    id,
    fields.sourceOrder === undefined ||
      fields.sourceOrder === 'before-advection' ||
      fields.sourceOrder === 'after-advection',
    `${path}.sourceOrder must be 'before-advection' or 'after-advection'`
  );
  validateRequirement(
    id,
    fields.rainfall !== undefined || fields.infiltration !== undefined,
    `${path} must supply rainfall or infiltration`
  );
  validateRequirement(
    id,
    fields.rainfallConcentration === undefined || fields.rainfall !== undefined,
    `${path}.rainfallConcentration requires rainfall`
  );
  validateRequirement(id, timeStep != null, `${step}.timeStep is required with waterSources`);
  validateRequirement(
    id,
    fields.status != null && typeof fields.status === 'object',
    `${path}.status must supply runoff complete and iterationCount views`
  );
  return {
    ...fields,
    status: captureConstructionFields(fields.status, ['complete', 'iterationCount'])
  };
}

/**
 * Evolves suspended sediment and bed elevation using prescribed runoff and a closed boundary.
 * Each accepted step does conservative upwind advection followed by capped local bed exchange.
 * Positive sediment face volumes below 2^-126 m³ reject the step to avoid float32 underflow.
 * For sourced runoff, supply the start depth and correction, resolved rates, accepted face
 * discharge, duration and status from the same closed, single-step encoding. Select
 * 'after-advection' for Tier B runoff. Tier A defaults to 'before-advection'. Rain adds material
 * to the mixture and infiltration removes a well-mixed share in either order. Supply all three
 * extra material outputs for sourced steps.
 * Outward water flux must fit the donor water column before face transport, up to roundoff.
 * Sourced material-bearing water fractions evaluated below 2^-126 reject the step as unusable.
 * A source-free runoff face-discharge handoff can use effective start depth with zero correction.
 *
 * Compile-time: ID, grid metadata and cellSizeMode, ordered flow list, flow representation, band
 * sentinel metadata, optional-view presence, and view identities. Per-frame: contents of every view.
 * A rejected step leaves the result at the last accepted step. Completeness certifies the whole
 * prescribed sequence with usable state and an in-tolerance material ledger.
 */
export class GPUTerrainSedimentTransport implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUTerrainSedimentTransportProps;
  private readonly cellCount: number;
  private readonly faceCount: number;
  private readonly views: Record<string, GraphDataView>;

  constructor(props: GPUTerrainSedimentTransportProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'elevation',
      'sediment',
      'flowSteps',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? SEDIMENT_OPERATION;
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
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
      Array.isArray(gridFields.affine),
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateSedimentGrid(id, grid, cellSizeMode);
    const faceCount = getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height);
    const elevation = captureSedimentBand(id, 'elevation', captured.elevation);

    const callerFlowSteps = captured.flowSteps;
    validateRequirement(
      id,
      Array.isArray(callerFlowSteps),
      'flowSteps must supply an ordered array'
    );
    const stepCount = callerFlowSteps.length;
    validateCapacity(
      id,
      'flowSteps.length',
      stepCount,
      0,
      GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT
    );
    const flowSteps: GPUTerrainSedimentTransportFlow[] = [];
    for (let step = 0; step < stepCount; step++) {
      const entry: GPUTerrainSedimentTransportFlow = callerFlowSteps[step];
      const name = `flowSteps[${step}]`;
      validateRequirement(id, entry != null, `${name} must supply a depth and flow field`);
      const fields = captureConstructionFields(entry, [
        'depth',
        'velocity',
        'faceDischarge',
        'timeStep',
        'waterSources'
      ]);
      const depth = captureSedimentBand(id, `${name}.depth`, fields.depth);
      const {velocity, faceDischarge, timeStep, waterSources} = fields;
      if (velocity !== undefined) {
        validateRequirement(
          id,
          faceDischarge === undefined,
          `${name} must supply exactly one of velocity and faceDischarge`
        );
        validateRequirement(
          id,
          waterSources === undefined,
          `${name}.waterSources requires faceDischarge forcing`
        );
        flowSteps.push({depth, velocity, timeStep});
      } else {
        validateRequirement(
          id,
          faceDischarge !== undefined,
          `${name} must supply exactly one of velocity and faceDischarge`
        );
        const sourced =
          waterSources === undefined
            ? undefined
            : captureWaterSources(id, name, waterSources, timeStep);
        flowSteps.push({depth, faceDischarge, timeStep, waterSources: sourced});
      }
    }

    validateRequirement(
      id,
      captured.output != null,
      'output must supply elevation, sediment, validity and status'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'elevation',
      'sediment',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must supply sediment status views'
    );
    const statusFields = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    validateRequirement(
      id,
      statusFields.massBalance != null && typeof statusFields.massBalance === 'object',
      'output.status.massBalance must supply material volume views'
    );
    const status = {
      ...statusFields,
      massBalance: captureWritableStatusFields(
        id,
        statusFields.massBalance,
        [...SEDIMENT_MASS_FIELDS, ...SEDIMENT_EXTERNAL_MASS_FIELDS],
        'output.status.massBalance'
      )
    };
    const output = {...outputFields, status};

    const views: Record<string, GraphDataView> = {};
    const owners = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    let graphOwner: GraphDataView['buffer']['graph'] | undefined;
    const validateView = (
      name: string,
      view: GraphDataView,
      format: 'float32' | 'float32x2' | 'uint32',
      length: number
    ) => {
      validateViewLength(id, name, view, length);
      validateSinglePackedView(view, [format], {id, contributor: SEDIMENT_OPERATION}, name);
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} must include Buffer.STORAGE`
      );
      graphOwner ??= view.buffer.graph;
      validateRequirement(
        id,
        view.buffer.graph === graphOwner,
        `${name} must belong to the same graph as elevation`
      );
      const identity = getGraphViewBufferIdentity(view);
      const owner = owners.get(identity);
      if (name.startsWith('output.')) {
        validateRequirement(
          id,
          owner === undefined,
          `${name} must use a distinct physical buffer; conflicts with ${owner}`
        );
      }
      owners.set(identity, name);
      views[name] = view;
    };
    const validateBandViews = (name: string, band: GPURasterBufferBand<'float32'>) => {
      validateView(`${name}.storage.values`, band.storage.values, 'float32', cellCount);
      if (band.validity !== undefined)
        validateView(`${name}.validity`, band.validity, 'uint32', cellCount);
    };
    validateBandViews('elevation', elevation);
    validateView('sediment', captured.sediment, 'float32', cellCount);
    validateView(
      'parameters',
      captured.parameters,
      'float32',
      GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH
    );
    for (const [step, flow] of flowSteps.entries()) {
      const name = `flowSteps[${step}]`;
      validateBandViews(`${name}.depth`, flow.depth);
      if (flow.velocity !== undefined) {
        validateView(`${name}.velocity`, flow.velocity, 'float32x2', cellCount);
      } else {
        validateView(`${name}.faceDischarge`, flow.faceDischarge, 'float32', faceCount);
      }
      if (flow.timeStep !== undefined)
        validateView(`${name}.timeStep`, flow.timeStep, 'float32', 1);
      const sources = flow.waterSources;
      if (sources) {
        for (const field of SEDIMENT_SOURCE_VIEW_FIELDS) {
          const view = sources[field];
          if (view !== undefined)
            validateView(`${name}.waterSources.${field}`, view, 'float32', cellCount);
        }
        for (const field of ['complete', 'iterationCount'] as const) {
          validateView(`${name}.waterSources.status.${field}`, sources.status[field], 'uint32', 1);
        }
      }
    }
    validateView('output.elevation', output.elevation, 'float32', cellCount);
    validateView('output.sediment', output.sediment, 'float32', cellCount);
    validateView('output.validity', output.validity, 'uint32', cellCount);
    for (const name of SEDIMENT_STATUS_WORDS)
      validateView(`output.status.${name}`, status[name], 'uint32', 1);
    for (const name of SEDIMENT_MASS_FIELDS)
      validateView(`output.status.massBalance.${name}`, status.massBalance[name], 'float32', 1);
    const sourcedStepCount = flowSteps.filter(flow => flow.waterSources).length;
    const postAdvectionStepCount = flowSteps.filter(
      flow => flow.waterSources?.sourceOrder === 'after-advection'
    ).length;
    let publishesExternalMass = false;
    for (const name of SEDIMENT_EXTERNAL_MASS_FIELDS) {
      const view = status.massBalance[name];
      const path = `output.status.massBalance.${name}`;
      validateRequirement(
        id,
        sourcedStepCount === 0 || view !== undefined,
        `${path} is required with waterSources`
      );
      if (view !== undefined) {
        validateView(path, view, 'float32', 1);
        publishesExternalMass = true;
      }
    }

    const reductionNodes = getErosionReductionShapes(cellCount).length;
    this.estimatedCommandNodeCount =
      6 +
      reductionNodes +
      flowSteps.length * (6 + reductionNodes) +
      sourcedStepCount +
      postAdvectionStepCount +
      Number(publishesExternalMass);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.faceCount = faceCount;
    this.views = views;
    this.props = {...captured, grid, cellSizeMode, elevation, flowSteps, output};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    return getSedimentTransportNodes(
      graph,
      this.id,
      this.props,
      this.cellCount,
      this.faceCount,
      this.views
    );
  }
}
