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
  getBodyInertia,
  GPUPhysicsEnsemble,
  type GPURigidBodyGPUCheckpoint
} from '@luma.gl/graph/gpu-physics';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  readPackedBuffer,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {validateReactionDiffusionGridUnits} from '../../raster-analysis/reaction-diffusion/reaction-diffusion-grid';
import {
  ROCKFALL_STATUS_FIELDS,
  getRockfallStateWordCount
} from './terrain-rockfall-ensemble-kernels';
import {getRockfallCommandNodes} from './terrain-rockfall-ensemble-nodes';
import {
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS,
  GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_VISITATION_BYTES,
  ROCKFALL_DEFAULT_RESIDENT_BYTES,
  ROCKFALL_ENSEMBLE_ID,
  ROCKFALL_MAXIMUM_RESIDENT_BYTES,
  ROCKFALL_PARAMETER_PREFIX,
  captureRockfallReleaseZones,
  captureRockfallSettings,
  cookRockfallDem,
  getRockfallBasis,
  getRockfallLaunchState,
  getRockfallParameterValues,
  type GPUTerrainRockfallEnsembleReleaseZone,
  type GPUTerrainRockfallEnsembleSettings
} from './terrain-rockfall-ensemble-parameters';
import {ROCKFALL_CELL_WORDS} from './terrain-rockfall-segments';

/** Scalar diagnostics for the observed trajectories, including any swept contact termination. */
export type GPUTerrainRockfallEnsembleStatus = Required<
  GPUApproximationStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUIterationStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
>;

export type GPUTerrainRockfallEnsembleOutput = {
  /** Distinct realizations reaching each cell divided by the number launched. */
  reachProbability: GraphDataView<'float32'>;
  /** Peak endpoint-interpolated translational plus rotational energy along observed segments, in joules. */
  maximumKineticEnergy: GraphDataView<'float32'>;
  /** Center-path cell entries, including release and re-entry. Dwell is counted once per entry. */
  passageCounts: GraphDataView<'uint32'>;
  /** Realizations that rested on a valid terrain face for the configured quiet time. */
  stoppingCounts: GraphDataView<'uint32'>;
  /** One for each usable DEM sample. Invalid cells carry NaN floats and zero counts. */
  validity: GraphDataView<'uint32'>;
  /** Required with sweptContact. One row per realization in launch order. A missing hit writes NaNs. */
  contact?: {
    /**
     * Terrain witness XYZ in local meters and attempted-slot time in seconds.
     * Time is (completed attempt slots + contact fraction) × timeStep from this encoding's
     * first sample. A rolled-back step occupies one slot, so this clock includes rejected attempts.
     */
    positionAndTime: GraphDataView<'float32x4'>;
    /** Interpolated endpoint kinetic energy at the contact, in joules. */
    kineticEnergy: GraphDataView<'float32'>;
  };
  status: GPUTerrainRockfallEnsembleStatus;
};

export type GPUTerrainRockfallEnsembleProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Uniform metric grids only. Defaults to uniform. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Defaults to native planar meters. Supply a locally metric frame for geographic sources. */
  spatialContext?: GPUSpatialContext;
  /** Fixed, already populated, packed float32 import with COPY_SRC usage and identity calibration. */
  elevation: GPURasterBufferBand<'float32'>;
  releaseZones: readonly GPUTerrainRockfallEnsembleReleaseZone[];
  settings: GPUTerrainRockfallEnsembleSettings;
  /** Fixed-step simulation budget. Zero publishes the release samples. */
  maximumIterations: number;
  /** Enable first swept terrain contact between moving poses. Omit for the discrete observer. */
  sweptContact?: {
    /** Half-grid intervals inspected per segment, 1–256. Defaults to 256. */
    maximumIterations?: number;
  };
  /** Solver, reset checkpoint and analysis scratch reservation. Defaults to 256 MiB. */
  maximumResidentBytes?: number;
  output: GPUTerrainRockfallEnsembleOutput;
};

const RASTER_OUTPUT_FIELDS = [
  'reachProbability',
  'maximumKineticEnergy',
  'passageCounts',
  'stoppingCounts',
  'validity'
] as const;
const DEFAULT_SPATIAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
} as const;

type RockfallExecutionPlan = {
  id: string;
  grid: GPURasterMetadata;
  realizationCount: number;
  maximumIterations: number;
  visitationWordsPerCell: number;
  scratchByteLengths: {
    visitation: number;
    cellLedger: number;
    trajectoryState: number;
  };
  output: GPUTerrainRockfallEnsembleOutput;
  sweptContact?: {
    maximumIterations: number;
    output: NonNullable<GPUTerrainRockfallEnsembleOutput['contact']>;
  };
};

/**
 * One independent solid sphere and one shared native DEM collider per upstream physics world.
 *
 * Static at preparation: grid and affine, DEM and mask contents, release zones, physical settings,
 * iteration and residency budgets, swept contact configuration, and graph view identities.
 * There are no per-frame controls.
 * Float and count outputs follow the input affine. The simulation uses local ground meters and
 * seconds, with the X/Y origin at the first DEM sample and the Z origin at the first usable height.
 *
 * Straight center segments between fixed-step poses are traced over the DEM's triangulated
 * footprint. An outer exit is terminal. A terrain gap, suspect surface crossing, numeric
 * stall, or traversal limit leaves that realization unresolved. Stopping requires terrain
 * support and a quiet interval. Terminal spheres are put to sleep so the upstream scheduler
 * drops their worlds after its next status update. The host still encodes the fixed budget.
 * Use readSolverStatus() after submission to identify native solver rollback or quarantine.
 * Swept contact retains the path through its first sphere/terrain touch and leaves later
 * runout unresolved. Exhausting its per-segment budget publishes the verified prefix and sets
 * iterationLimitReached. Both routes use approximate fixed-step trajectories.
 *
 * Each encoding starts from the current solver state. Submit it before calling reset(), then
 * encode again to replay the same seeded releases. Destroy the caller's compiled graph before
 * destroying this contributor.
 */
export class GPUTerrainRockfallEnsemble<Parameters = void>
  implements GPUCommandNodeProducer<Parameters>
{
  readonly id: string;
  readonly realizationCount: number;
  /** Includes the nested published solver nodes recorded by each advance command. */
  readonly estimatedCommandNodeCount: number;
  private resettingInstance = false;

  private constructor(
    private readonly graph: GPUCommandGraph<Parameters>,
    private readonly plan: RockfallExecutionPlan,
    private readonly ensemble: GPUPhysicsEnsemble,
    private readonly checkpoint: GPURigidBodyGPUCheckpoint,
    private readonly parameters: GPUParameterBuffer<'float32'>,
    private readonly launch: ReturnType<typeof getRockfallLaunchState>,
    private readonly motion: {
      positions: Buffer;
      velocities: Buffer;
      angularVelocities: Buffer;
      sleepStates: Buffer;
    },
    estimatedCommandNodeCount: number
  ) {
    this.id = plan.id;
    this.realizationCount = plan.realizationCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
  }

  /** Cooks the immutable DEM snapshot and compiles the upstream GPU solver once. */
  static async create<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPUTerrainRockfallEnsembleProps
  ): Promise<GPUTerrainRockfallEnsemble<Parameters>> {
    const plan = captureRockfallProps(graph, props);
    const {
      id,
      grid,
      cellCount,
      basis,
      settings,
      realizationCount,
      zones,
      elevation,
      source,
      maskSource,
      maximumIterations,
      maximumResidentBytes,
      analysisByteLength,
      output,
      sweptContact,
      visitationWordsPerCell,
      scratchByteLengths
    } = plan;
    const {device} = graph;
    const [heights, mask] = await Promise.all([
      readPackedBuffer(source, elevation.storage.values.byteOffset, 'float32', cellCount),
      maskSource && elevation.validity
        ? readPackedBuffer(maskSource, elevation.validity.byteOffset, 'uint32', cellCount)
        : undefined
    ]);
    const field = cookRockfallDem(id, grid, basis, heights, mask, elevation.noDataValue);
    const launch = getRockfallLaunchState(id, field, basis, zones, realizationCount, settings);
    const sphere = {type: 'sphere', radius: settings.radius} as const;
    const [inertiaX, inertiaY, inertiaZ] = getBodyInertia(settings.mass, sphere);
    const inertia = [Math.fround(inertiaX), Math.fround(inertiaY), Math.fround(inertiaZ)] as const;
    let ensemble: GPUPhysicsEnsemble | undefined;
    let checkpoint: GPURigidBodyGPUCheckpoint | undefined;
    let parameters: GPUParameterBuffer<'float32'> | undefined;
    try {
      ensemble = await GPUPhysicsEnsemble.create(device, {
        template: {
          id: `${id}-physics`,
          bodies: [
            {
              shape: sphere,
              position: [0, 0, 0],
              mass: settings.mass,
              inertiaDiagonal: inertia,
              friction: settings.friction,
              restitution: settings.restitution
            },
            {
              shape: {type: 'height-field', field: {width: grid.width, height: grid.height}},
              position: [0, 0, 0],
              mode: 'static',
              mass: 0,
              friction: settings.friction,
              restitution: settings.restitution
            }
          ],
          gravity: [0, 0, -settings.gravity],
          timeStep: settings.timeStep,
          linearDamping: settings.damping,
          angularDamping: settings.damping,
          // Rest is determined by the raster observer with a terrain support witness.
          sleepAfter: 0,
          maximumMeshTraversalTestsPerPair: settings.maximumTerrainTestsPerPair,
          eventCapacity: 0,
          enableQueries: false
        },
        instances: realizationCount,
        terrainSlots: [1],
        terrainAtlas: [{width: grid.width, height: grid.height, pages: 1}],
        // At most one collider pair per world. Give discovery spare slots for the sparse hash.
        maximumPairs: 2 ** Math.ceil(Math.log2(Math.max(64, 4 * realizationCount))),
        maximumPairsPerInstance: 4,
        maximumResidentBytes: maximumResidentBytes - analysisByteLength
      });
      const physicsCommands = ensemble.inspect().graph.stats.nodeOrder.length;
      const estimatedCommandNodeCount =
        6 + Number(sweptContact !== undefined) + maximumIterations * (3 + physicsCommands);
      validateCommandNodeBudget(id, estimatedCommandNodeCount);

      const stats = ensemble.getStats();
      // A full duplicate of the world buffers bounds the reusable GPU checkpoint's allocation.
      const requiredBytes = analysisByteLength + stats.residentBytes + stats.worldBufferBytes;
      validateRequirement(
        id,
        requiredBytes <= maximumResidentBytes,
        `maximumResidentBytes must allow ${requiredBytes} bytes for the solver, reset and analysis (got ${maximumResidentBytes})`
      );

      const preparedEnsemble = ensemble;
      const terrain = Array.from({length: realizationCount}, (_, instance) => ({
        // The atlas installs the shared field once when every fused slot is updated in one batch.
        collider: preparedEnsemble.getColliderIndex(instance, 1),
        field
      }));
      ensemble.world.setHeightFieldTiles(terrain);
      const {positions, velocities, angularVelocities, sleepStates} = ensemble.world;
      validateRequirement(
        id,
        positions !== null &&
          velocities !== null &&
          angularVelocities !== null &&
          sleepStates !== null,
        'physics ensemble must publish position, velocity, angular velocity and sleep buffers'
      );
      positions.write(launch.position);
      velocities.write(launch.velocity);
      checkpoint = ensemble.world.createGPUCheckpoint({includeRollbackScratch: false});
      checkpoint.save();
      parameters = new GPUParameterBuffer(device, {
        id: `${id}-parameters`,
        format: 'float32',
        length: ROCKFALL_PARAMETER_PREFIX + 2 * cellCount,
        values: getRockfallParameterValues(basis, settings, field, inertia[0])
      });
      return new GPUTerrainRockfallEnsemble(
        graph,
        {
          id,
          grid,
          realizationCount,
          maximumIterations,
          visitationWordsPerCell,
          scratchByteLengths,
          output,
          sweptContact
        },
        ensemble,
        checkpoint,
        parameters,
        launch,
        {positions, velocities, angularVelocities, sleepStates},
        estimatedCommandNodeCount
      );
    } catch (error) {
      try {
        parameters?.destroy();
        checkpoint?.destroy();
      } finally {
        ensemble?.destroy();
      }
      if (error instanceof Error && error.message.startsWith(id)) throw error;
      throw new Error(
        `${id} physics preparation failed for grid, releaseZones and maximumResidentBytes: ${String(error)}`,
        {cause: error}
      );
    }
  }

  getCommandNodes(graph: GPUCommandGraph<Parameters>): readonly GPUCommandNode<Parameters>[] {
    const {id, realizationCount, plan} = this;
    validateRequirement(
      id,
      graph === this.graph,
      'output views must belong to the preparation graph'
    );
    for (const {name, bytes} of [
      {name: 'visitation', bytes: plan.scratchByteLengths.visitation},
      {name: 'cell ledger', bytes: plan.scratchByteLengths.cellLedger},
      {name: 'trajectory state', bytes: plan.scratchByteLengths.trajectoryState}
    ]) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce grid or releaseZones sizes'
      );
    }
    const importMotion = (name: string, buffer: Buffer) =>
      importGraphBuffer(graph, `${id}-${name}`, buffer, 'float32x4', 2 * realizationCount);
    const physicsPreflight = this.ensemble.inspect().graph.preflight;
    return getRockfallCommandNodes(graph, {
      id,
      width: plan.grid.width,
      height: plan.grid.height,
      realizationCount,
      maximumIterations: plan.maximumIterations,
      visitationWordsPerCell: plan.visitationWordsPerCell,
      output: plan.output,
      sweptContact: plan.sweptContact,
      parameters: this.parameters.importToGraph(graph),
      motion: {
        positions: importMotion('positions', this.motion.positions),
        velocities: importMotion('velocities', this.motion.velocities),
        angularVelocities: importMotion('angular-velocities', this.motion.angularVelocities),
        sleepStates: importMotion('sleep-states', this.motion.sleepStates)
      },
      physicsStep: {
        workload: {
          commandCount: physicsPreflight.commandCount,
          maximumWorkgroupCount: physicsPreflight.maximumWorkgroupCount,
          maximumInvocationCount: physicsPreflight.maximumInvocationCount,
          readByteLength: physicsPreflight.readByteLength,
          writeByteLength: physicsPreflight.writeByteLength
        },
        encode: encoder => this.ensemble.encode(encoder)
      }
    });
  }

  /** Restore every realization's seeded launch and clear upstream solver state between submissions. */
  reset(): void {
    validateRequirement(
      this.id,
      !this.resettingInstance,
      'reset requires the pending resetInstance to finish'
    );
    this.checkpoint.restore();
  }

  /** Restore one seeded release between submissions, preserving the other worlds and their counters. */
  async resetInstance(instance: number): Promise<void> {
    validateCapacity(this.id, 'resetInstance instance', instance, 0, this.realizationCount - 1);
    validateRequirement(
      this.id,
      !this.resettingInstance,
      'resetInstance requires the pending resetInstance to finish'
    );
    this.resettingInstance = true;
    try {
      const bodyWord = 4 * this.ensemble.getBodyIndex(instance, 0);
      await this.ensemble.reset(instance);
      this.motion.positions.write(
        this.launch.position.subarray(bodyWord, bodyWord + 4),
        bodyWord * 4
      );
      this.motion.velocities.write(
        this.launch.velocity.subarray(bodyWord, bodyWord + 4),
        bodyWord * 4
      );
    } catch (error) {
      throw new Error(`${this.id} resetInstance ${instance} failed: ${String(error)}`, {
        cause: error
      });
    } finally {
      this.resettingInstance = false;
    }
  }

  /** Read native participation, accepted/rejected counts and fault flags after submitting a run. */
  readSolverStatus(): ReturnType<GPUPhysicsEnsemble['readStatus']> {
    return this.ensemble.readStatus();
  }

  destroy(): void {
    validateRequirement(
      this.id,
      !this.resettingInstance,
      'destroy requires the pending resetInstance to finish'
    );
    try {
      this.parameters.destroy();
    } finally {
      // The ensemble destroys its graph, world and any outstanding world-owned checkpoints.
      this.ensemble.destroy();
    }
  }
}

function captureRockfallProps<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUTerrainRockfallEnsembleProps
) {
  const captured = captureConstructionFields(props, [
    'id',
    'grid',
    'cellSizeMode',
    'spatialContext',
    'elevation',
    'releaseZones',
    'settings',
    'maximumIterations',
    'sweptContact',
    'maximumResidentBytes',
    'output'
  ]);
  const id = captured.id ?? ROCKFALL_ENSEMBLE_ID;
  validateRequirement(
    ROCKFALL_ENSEMBLE_ID,
    typeof id === 'string' && id.length > 0,
    'id must be nonempty'
  );
  validateRequirement(
    id,
    captured.grid != null && Array.isArray(captured.grid.affine),
    'grid.affine must contain six finite coefficients'
  );
  const grid = snapshotRasterGrid(captured.grid);
  const basis = getRockfallBasis(id, grid);
  const cellCount = grid.width * grid.height;
  validateRequirement(
    id,
    (captured.cellSizeMode ?? 'uniform') === 'uniform',
    'cellSizeMode must be uniform with horizontal ground coordinates in meters'
  );
  const spatialContext = resolveGPUSpatialContext(
    `${id} spatialContext`,
    captured.spatialContext ?? DEFAULT_SPATIAL_CONTEXT,
    {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
  );
  const frame = spatialContext.frame;
  const frameUnit =
    frame?.unit ?? (frame?.crs ? getKnownGPUSpatialFrameUnit(frame.crs) : undefined);
  validateRequirement(
    id,
    frameUnit === undefined || frameUnit.metersPerUnit === 1,
    'spatialContext.frame must use meters'
  );
  validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, {
    ...spatialContext,
    units: 'meters'
  });
  const settings = captureRockfallSettings(id, captured.settings, basis);
  const {zones, realizationCount} = captureRockfallReleaseZones(
    id,
    captured.releaseZones,
    cellCount
  );
  const {maximumIterations} = captured;
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_ITERATIONS
  );
  let maximumSweepIterations: number | undefined;
  if (captured.sweptContact !== undefined) {
    validateRequirement(
      id,
      captured.sweptContact !== null &&
        typeof captured.sweptContact === 'object' &&
        !Array.isArray(captured.sweptContact),
      `sweptContact must be an options object with maximumIterations in [1, ${GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS}]`
    );
    const sweep = captureConstructionFields(captured.sweptContact, ['maximumIterations']);
    maximumSweepIterations =
      sweep.maximumIterations === undefined
        ? GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS
        : sweep.maximumIterations;
    validateCapacity(
      id,
      'sweptContact.maximumIterations',
      maximumSweepIterations,
      1,
      GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_SEGMENT_INTERVALS
    );
  }

  validateRequirement(
    id,
    captured.elevation != null,
    'elevation must supply a packed float32 buffer band'
  );
  const band = captureConstructionFields(captured.elevation, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    'elevation.id must be nonempty'
  );
  validateRequirement(
    id,
    band.storage != null,
    'elevation.storage must supply a packed float32 buffer'
  );
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    id,
    band.format === 'float32' && storage.kind === 'buffer',
    'elevation must have float32 buffer storage'
  );
  validateRequirement(
    id,
    (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
    'elevation.scale and elevation.offset must be 1 and 0, respectively'
  );
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, 'elevation.noDataValue', band.noDataValue);
  }
  const elevation = {...band, storage};

  validateRequirement(
    id,
    captured.output != null,
    'output must supply the raster and status views'
  );
  const destinations = captureConstructionFields(captured.output, [
    ...RASTER_OUTPUT_FIELDS,
    'status',
    'contact'
  ]);
  let sweptContact: RockfallExecutionPlan['sweptContact'];
  if (maximumSweepIterations === undefined) {
    validateRequirement(
      id,
      destinations.contact === undefined,
      'output.contact requires sweptContact'
    );
  } else {
    validateRequirement(
      id,
      destinations.contact != null && typeof destinations.contact === 'object',
      'output.contact must supply positionAndTime and kineticEnergy for sweptContact'
    );
    sweptContact = {
      maximumIterations: maximumSweepIterations,
      output: captureConstructionFields(destinations.contact, ['positionAndTime', 'kineticEnergy'])
    };
  }
  validateRequirement(
    id,
    destinations.status != null,
    'output.status must supply the scalar status views'
  );
  validateStatusFields(
    id,
    destinations.status,
    ROCKFALL_STATUS_FIELDS,
    name => `output.status.${String(name)} is unsupported`
  );
  const status = captureConstructionFields(destinations.status, ROCKFALL_STATUS_FIELDS);
  const output = {...destinations, status, contact: sweptContact?.output};

  const readBandView = (
    name: string,
    view: GraphDataView,
    format: 'float32' | 'uint32'
  ): Buffer => {
    validateViewLength(id, name, view, cellCount);
    validateSinglePackedView(view, [format], `${id} ${name}`);
    validateGraphViewsBelongToGraph(`${id} ${name}`, graph, [view]);
    const physical = getGraphViewBufferIdentity(view);
    validateRequirement(
      id,
      'readAsync' in physical && (physical.usage & Buffer.COPY_SRC) !== 0,
      `${name} must be a fixed readable buffer import with COPY_SRC usage`
    );
    validateRequirement(
      id,
      physical.device === graph.device && physical.byteLength >= view.byteOffset + 4 * cellCount,
      `${name} must have ${cellCount} readable rows on the graph device`
    );
    return physical;
  };
  const source = readBandView('elevation.storage.values', storage.values, 'float32');
  const maskSource = elevation.validity
    ? readBandView('elevation.validity', elevation.validity, 'uint32')
    : undefined;
  const physicalInputs = new Set<unknown>([source, maskSource]);
  for (const [name, view, format, length] of [
    ['output.reachProbability', output.reachProbability, 'float32', cellCount],
    ['output.maximumKineticEnergy', output.maximumKineticEnergy, 'float32', cellCount],
    ['output.passageCounts', output.passageCounts, 'uint32', cellCount],
    ['output.stoppingCounts', output.stoppingCounts, 'uint32', cellCount],
    ['output.validity', output.validity, 'uint32', cellCount],
    ...ROCKFALL_STATUS_FIELDS.map(
      field => [`output.status.${field}`, status[field], 'uint32', 1] as const
    ),
    ...(sweptContact
      ? [
          [
            'output.contact.positionAndTime',
            sweptContact.output.positionAndTime,
            'float32x4',
            realizationCount
          ] as const,
          [
            'output.contact.kineticEnergy',
            sweptContact.output.kineticEnergy,
            'float32',
            realizationCount
          ] as const
        ]
      : [])
  ] as const) {
    validateViewLength(id, name, view, length);
    validateSinglePackedView(view, [format], `${id} ${name}`);
    validateGraphViewsBelongToGraph(`${id} ${name}`, graph, [view]);
    validateRequirement(
      id,
      (view.buffer.usage & Buffer.STORAGE) !== 0,
      `${name} must have STORAGE usage`
    );
    const physical = getGraphViewBufferIdentity(view);
    validateRequirement(id, !physicalInputs.has(physical), `${name} must use a distinct buffer`);
    physicalInputs.add(physical);
  }

  const visitationWordsPerCell = Math.ceil(realizationCount / 32);
  const visitationByteLength = 4 * cellCount * visitationWordsPerCell;
  validateCapacity(
    id,
    'grid cell count × releaseZones visitation bytes',
    visitationByteLength,
    4,
    GPU_TERRAIN_ROCKFALL_ENSEMBLE_MAXIMUM_VISITATION_BYTES
  );
  const ledgerByteLength = 4 * ROCKFALL_CELL_WORDS * cellCount;
  const stateByteLength =
    4 * getRockfallStateWordCount(realizationCount, sweptContact !== undefined);
  const parameterByteLength = 4 * (ROCKFALL_PARAMETER_PREFIX + 2 * cellCount);
  const analysisByteLength =
    visitationByteLength +
    ledgerByteLength +
    stateByteLength +
    parameterByteLength +
    (maximumIterations > 0 ? 12 : 0);
  const maximumResidentBytes = captured.maximumResidentBytes ?? ROCKFALL_DEFAULT_RESIDENT_BYTES;
  validateCapacity(
    id,
    'maximumResidentBytes',
    maximumResidentBytes,
    analysisByteLength + 1,
    ROCKFALL_MAXIMUM_RESIDENT_BYTES
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'terrain parameters',
    parameterByteLength,
    'reduce grid size'
  );
  return {
    id,
    grid,
    cellCount,
    basis,
    settings,
    zones,
    realizationCount,
    elevation,
    source,
    maskSource,
    output,
    sweptContact,
    visitationWordsPerCell,
    scratchByteLengths: {
      visitation: visitationByteLength,
      cellLedger: ledgerByteLength,
      trajectoryState: stateByteLength
    },
    maximumIterations,
    maximumResidentBytes,
    analysisByteLength
  };
}
