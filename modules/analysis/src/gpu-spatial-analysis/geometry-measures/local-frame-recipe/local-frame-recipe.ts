// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  compileProjectionPlan,
  GPUProjection,
  type ProjectionBounds
} from '@luma.gl/graph/gpu-project';
import {
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  getGPUDatumKey,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  validateGPURecipeStatusPort,
  type GPURecipeStageStatusPort,
  type GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  addPreparedRecipe,
  registerCommittedRecipeRollback
} from '../../../analysis-core/graph-support/prepared-recipe';
import {
  captureWritableStatusFields,
  validateWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {createFillNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getOrCreateView,
  RecipeBuilder,
  type GPURecipeResult,
  validateRecipeBoundary
} from '../../recipes/recipe-utils';
import {GPULocalFrameProjection} from '../gpu-local-frame-projection';
import {
  selectGPULocalFrame,
  type GPULocalFrameExtent,
  type GPULocalFrameObjective,
  type GPULocalFrameSelection
} from './local-frame-selection';
import {
  addLocalFrameForwardStatus,
  addLocalFrameInverseOutput,
  normalizeLocalFrameSeam
} from './local-frame-recipe-nodes';

// Four words per row; leave room in u32 indices for a 256-byte-aligned binding prefix.
const MAXIMUM_ROW_COUNT = 0x3ffffff0;
// Keep the inverse local and the inverse fitting domain away from the longitude singularity.
const MAXIMUM_INVERSE_RADIUS_METERS = 1_000_000;
const MAXIMUM_POLE_RADIUS_FRACTION = 0.9;
const INVERSE_TOLERANCE_DEGREES = 2e-7;

const PLANAR_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'complete',
  'overflow',
  'candidateOverflow',
  'uncertainCount',
  'unresolvedCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'antimeridianUncertainCount',
  'poleUncertainCount',
  'vertexCount',
  'requiredVertexCount',
  'ringCount',
  'requiredRingCount'
] as const satisfies readonly (keyof GPURecipeStageStatusPort['status'])[];

type OwnedProducer<Parameters> = GPUCommandNodeProducer<Parameters> & {destroy?(): void};

/** Input and destination of the caller's row-preserving planar contributor. */
export type GPULocalFramePlanarPorts = {
  id: string;
  spatialContext: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** Read-only source and projection validity. Neighbourhood stages must exclude zero rows. */
  mask: GraphDataView<'uint32'>;
  /** Caller-supplied contributor writes one frame position per source row, in source order. */
  output: {positions: GraphDataView<'float32x2'>};
};

/** Optional row validity and named stage status written by the planar stage. */
export type GPULocalFramePlanarStage<Parameters> = {
  contributor: OwnedProducer<Parameters>;
  /** A separate writable output, disjoint from the recipe's input ports. */
  validity?: GraphDataView<'uint32'>;
} & Partial<Pick<GPURecipeStageStatusPort, 'status' | 'code'>>;

type LocalFrameStatusDestinations = {
  forward?: {invalidCount?: GPUStatusScalar};
  inverse?: {invalidCount?: GPUStatusScalar};
  approximation?: GPUStatusScalar;
};

export type GPULocalFrameRecipeOutput = {
  /** Absolute degrees as [longitudeHigh, longitudeLow, latitudeHigh, latitudeLow].
   * Longitude uses the continuous branch around the extent midpoint. Invalid rows are zero. */
  positions: GraphDataView<'float32x4'>;
  /** One for a valid output coordinate, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** One-row destinations. Omitted words use graph-owned storage. */
  status?: LocalFrameStatusDestinations;
};

export type GPULocalFrameRecipeProps<Parameters = void> = {
  id?: string;
  objective: GPULocalFrameObjective;
  extent: GPULocalFrameExtent;
  /** Defaults to WGS84 longitude/latitude with metric 'none'. */
  spatialContext?: GPUSpatialContext;
  /** Canonical degrees by default. 'continuous' accepts [west, east + 360] on a wrapped extent. */
  longitudeConvention?: 'canonical' | 'continuous';
  /** Longitude then latitude in degrees, as floats or raw Float64Array words. */
  positions: GraphDataView<'float32x2'> | GraphDataView<'uint32x4'>;
  /** Optional packed source-aligned mask. Zero excludes the row and adds one to both invalid counts. */
  mask?: GraphDataView<'uint32'>;
  /** Inclusive [minimumX, minimumY, maximumX, maximumY] for the planar results, in frame metres. */
  planarBounds: ProjectionBounds;
  /**
   * Builds a fresh contributor against the supplied graph during both preflight and declaration.
   * Use that graph for any side views. The recipe owns the contributor's cleanup.
   */
  createPlanarStage: (
    ports: GPULocalFramePlanarPorts,
    graph: GPUCommandGraph<Parameters>
  ) => GPULocalFramePlanarStage<Parameters>;
  output: GPULocalFrameRecipeOutput;
};

export type GPULocalFrameRecipeResult = GPURecipeResult<
  Omit<GPULocalFrameRecipeOutput, 'status'> & {
    status: {
      forward: {invalidCount: GPUStatusScalar};
      inverse: {invalidCount: GPUStatusScalar};
      approximation: GPUStatusScalar;
    };
  },
  {
    projectedPositions: GraphDataView<'float32x2'>;
    projectedValidity: GraphDataView<'uint32'>;
    planarPositions: GraphDataView<'float32x2'>;
  }
> &
  GPULocalFrameSelection & {
    /** Release owned contributor resources after destroying the compiled graph. */
    destroy(): void;
  };

/** Selects a local frame, projects resident positions, runs a planar contributor and maps
 * its output back to geographic coordinates. Each submission refreshes all rows and status words.
 * Frame selection, views, bounds and stage topology are fixed at declaration. Only GPU view
 * contents vary on replay. The scale bound applies to the geographic input extent. */
export function addLocalFrameRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPULocalFrameRecipeProps<Parameters>
): GPULocalFrameRecipeResult {
  return addPreparedRecipe(graph, props, declareLocalFrameRecipe);
}

function declareLocalFrameRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPULocalFrameRecipeProps<Parameters>
): GPULocalFrameRecipeResult {
  const id = props.id ?? 'local-frame-recipe';
  const {positions, mask, createPlanarStage} = props;
  const output = {positions: props.output?.positions, validity: props.output?.validity};
  const statusDestinations = props.output?.status;
  if (statusDestinations) {
    validateWritableStatusFields(id, statusDestinations, ['forward', 'inverse', 'approximation']);
    if (statusDestinations.forward) {
      validateWritableStatusFields(
        id,
        statusDestinations.forward,
        ['invalidCount'],
        'output.status.forward'
      );
    }
    if (statusDestinations.inverse) {
      validateWritableStatusFields(
        id,
        statusDestinations.inverse,
        ['invalidCount'],
        'output.status.inverse'
      );
    }
  }
  const requested = {
    'output.status.forward.invalidCount': statusDestinations?.forward?.invalidCount,
    'output.status.inverse.invalidCount': statusDestinations?.inverse?.invalidCount,
    'output.status.approximation': statusDestinations?.approximation
  };
  const selection = selectGPULocalFrame(props.extent, props.objective, id);
  const {frame, continuousBounds} = selection;
  const spatialContext = props.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT;
  validateRequirement(
    id,
    spatialContext.coordinateSpace === 'longitude-latitude' && spatialContext.metric === 'none',
    "spatialContext must use longitude-latitude degrees with metric 'none'"
  );
  const resolved = resolveGPUSpatialContext(
    id,
    spatialContext,
    GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
  );
  validateRequirement(
    id,
    resolved.datum === undefined || getGPUDatumKey(resolved.datum) === 'EPSG:4326',
    'spatialContext.datum must be WGS84 (EPSG:4326) or omitted'
  );
  const longitudeConvention = props.longitudeConvention ?? 'canonical';
  validateRequirement(
    id,
    longitudeConvention === 'canonical' || longitudeConvention === 'continuous',
    "longitudeConvention must be 'canonical' or 'continuous'"
  );
  validateRequirement(
    id,
    typeof createPlanarStage === 'function',
    'createPlanarStage must be a function'
  );

  validateSinglePackedView(positions, ['float32x2', 'uint32x4'], `${id} positions`);
  validateRequirement(
    id,
    positions.format !== 'float32x2' || positions.byteOffset % 8 === 0,
    'positions float32x2 byteOffset must be a multiple of 8 bytes'
  );
  const rowCount = positions.length;
  validateCapacity(id, 'positions.length', rowCount, 1, MAXIMUM_ROW_COUNT);
  if (mask !== undefined) {
    validateSinglePackedView(mask, ['uint32'], `${id} mask`);
    validateViewLength(id, 'mask', mask, rowCount);
  }
  const {positions: outputPositions, validity: outputValidity} = output;
  validateSinglePackedView(outputPositions, ['float32x4'], `${id} output.positions`);
  validateSinglePackedView(outputValidity, ['uint32'], `${id} output.validity`);
  validateViewLength(id, 'output.positions', outputPositions, rowCount);
  validateViewLength(id, 'output.validity', outputValidity, rowCount);
  for (const [name, view] of Object.entries(requested)) {
    if (view === undefined) continue;
    validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
    validateViewLength(id, name, view, 1);
  }
  const callerOutputs = [outputPositions, outputValidity, ...Object.values(requested)];
  validateRecipeBoundary(graph, id, [positions, mask], callerOutputs);
  validateGraphChunkBindingRanges(graph, id, {
    positions,
    mask,
    'output.positions': outputPositions,
    'output.validity': outputValidity,
    ...requested
  });
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'inverse scratch',
    rowCount * 16,
    'reduce positions.length'
  );

  const planarBounds = props.planarBounds;
  validateRequirement(
    id,
    Array.isArray(planarBounds) && planarBounds.length === 4,
    'planarBounds must contain four frame-metre coordinates'
  );
  const [minimumX, minimumY, maximumX, maximumY] = planarBounds;
  const inverseBounds: ProjectionBounds = [minimumX, minimumY, maximumX, maximumY];
  validateRequirement(
    id,
    inverseBounds.every(Number.isFinite) && minimumX < maximumX && minimumY < maximumY,
    'planarBounds must be finite and strictly increasing on each axis'
  );
  const poleLatitude = frame.origin[1] < 0 ? -90 : 90;
  const poleRadius = Math.hypot(...frame.project(frame.origin[0], poleLatitude));
  const inverseRadiusLimit = Math.min(
    MAXIMUM_INVERSE_RADIUS_METERS,
    MAXIMUM_POLE_RADIUS_FRACTION * poleRadius
  );
  const inverseRadius = Math.hypot(
    Math.max(Math.abs(minimumX), Math.abs(maximumX)),
    Math.max(Math.abs(minimumY), Math.abs(maximumY))
  );
  validateRequirement(
    id,
    inverseRadius <= inverseRadiusLimit,
    `planarBounds corner radius must be at most ${inverseRadiusLimit} metres ` +
      "(1,000 km or 90% of the nearer pole's frame radius)"
  );

  const [west, south, east, north] = selection.extent;
  const continuousEast = continuousBounds[2];
  const midpointLongitude = west + (continuousEast - west) / 2;
  let inversePlan: ReturnType<typeof compileProjectionPlan>;
  try {
    inversePlan = compileProjectionPlan({
      projection: ([x, y]) => {
        const [longitude, latitude] = frame.unproject(x, y);
        // Evaluate on one smooth branch so a polynomial patch can cross longitude ±180.
        const turns = Math.round((midpointLongitude - longitude) / 360);
        return [longitude + 360 * turns, latitude];
      },
      bounds: inverseBounds,
      tolerance: INVERSE_TOLERANCE_DEGREES,
      precision: 'double-single'
    });
  } catch (error) {
    throw new Error(`${id} planarBounds must admit an inverse projection plan: ${String(error)}`, {
      cause: error
    });
  }

  const internal = `${id}-internal`;
  const builder = new RecipeBuilder(graph, true);
  const owned: OwnedProducer<Parameters>[] = [];
  const destroy = () => {
    const failures: unknown[] = [];
    for (const contributor of owned.splice(0).reverse()) {
      try {
        contributor.destroy?.();
      } catch (error) {
        failures.push(error);
      }
    }
    if (failures.length) throw new AggregateError(failures, `${id} resource cleanup failed`);
  };
  registerCommittedRecipeRollback(graph, destroy);
  const createProjectedRows = (name: string) => ({
    positions: createTransientView(graph, `${internal}-${name}-positions`, 'float32x2', rowCount),
    validity: createTransientView(graph, `${internal}-${name}-validity`, 'uint32', rowCount)
  });
  const addForward = (
    name: string,
    rows: ReturnType<typeof createProjectedRows>,
    bounds: ProjectionBounds,
    source = positions
  ) => {
    let projection: GPULocalFrameProjection;
    try {
      projection = new GPULocalFrameProjection({
        id: `${internal}-${name}`,
        frame,
        positions: source,
        output: rows.positions,
        validity: rows.validity,
        bounds,
        tolerance: selection.forwardToleranceMeters
      });
    } catch (error) {
      throw new Error(`${id} extent must admit a forward projection plan: ${String(error)}`, {
        cause: error
      });
    }
    owned.push(projection);
    builder.add(projection);
  };

  try {
    const forwardInvalidCount = getOrCreateView(
      graph,
      `${internal}-forward-invalid-count`,
      'uint32',
      1,
      requested['output.status.forward.invalidCount']
    );
    const inverseInvalidCount = getOrCreateView(
      graph,
      `${internal}-inverse-invalid-count`,
      'uint32',
      1,
      requested['output.status.inverse.invalidCount']
    );
    const approximation = getOrCreateView(
      graph,
      `${internal}-approximation`,
      'uint32',
      1,
      requested['output.status.approximation']
    );
    const projected = createProjectedRows('projected');
    if (continuousEast > 180 && longitudeConvention === 'canonical') {
      const westRows = createProjectedRows('west');
      const eastRows = createProjectedRows('east');
      addForward('west', westRows, [west, south, 180, north]);
      addForward('east', eastRows, [-180, south, east, north]);
      addLocalFrameForwardStatus(
        builder,
        id,
        projected,
        forwardInvalidCount,
        westRows,
        eastRows,
        mask
      );
    } else {
      const seam = west === -180 ? -180 : east === 180 ? 180 : undefined;
      const source =
        longitudeConvention === 'canonical' && seam !== undefined
          ? normalizeLocalFrameSeam(builder, id, positions, seam)
          : positions;
      const primary = mask ? createProjectedRows('unmasked') : projected;
      addForward('forward', primary, continuousBounds, source);
      addLocalFrameForwardStatus(
        builder,
        id,
        projected,
        forwardInvalidCount,
        primary,
        undefined,
        mask
      );
    }

    const planarPositions = createTransientView(
      graph,
      `${internal}-planar-positions`,
      'float32x2',
      rowCount
    );
    const planar = createPlanarStage(
      {
        id: `${id}-planar`,
        spatialContext: frame.spatialContext,
        positions: projected.positions,
        mask: projected.validity,
        output: {positions: planarPositions}
      },
      graph
    );
    validateRequirement(
      id,
      typeof planar?.contributor?.getCommandNodes === 'function',
      'createPlanarStage must return a contributor with getCommandNodes'
    );
    const {contributor, validity: planarValidity, status: planarStatus, code: planarCode} = planar;
    let planarDestroyed = false;
    const planarContributor: OwnedProducer<Parameters> = {
      getCommandNodes: target => contributor.getCommandNodes(target),
      destroy: () => {
        if (planarDestroyed) return;
        planarDestroyed = true;
        contributor.destroy?.();
      }
    };
    owned.push(planarContributor);
    if (planarValidity !== undefined) {
      validateSinglePackedView(planarValidity, ['uint32'], `${id} createPlanarStage validity`);
      validateViewLength(id, 'createPlanarStage validity', planarValidity, rowCount);
      validateGraphOutputsDisjointFromInputs(id, callerOutputs, {
        'planar validity': planarValidity
      });
      validateGraphChunkBindingRanges(graph, id, {'createPlanarStage validity': planarValidity});
    }
    const capturedPlanarStatus = planarStatus
      ? captureWritableStatusFields(
          id,
          planarStatus,
          PLANAR_STATUS_FIELDS,
          'createPlanarStage status'
        )
      : {};
    const status = {
      stages: [
        {stage: 'forward-projection', status: {invalidCount: forwardInvalidCount, approximation}},
        {stage: 'planar-operation', status: capturedPlanarStatus, code: planarCode},
        {stage: 'inverse-projection', status: {invalidCount: inverseInvalidCount, approximation}}
      ]
    };
    validateGPURecipeStatusPort(id, status);
    const planarStatusViews = {...capturedPlanarStatus, code: planarCode};
    validateGraphOutputsDisjointFromInputs(id, callerOutputs, planarStatusViews);
    validateGraphOutputsDisjointFromInputs(
      id,
      {'createPlanarStage validity': planarValidity, ...planarStatusViews},
      {
        positions,
        mask,
        'planar input positions': projected.positions,
        'planar input mask': projected.validity
      }
    );
    validateGraphChunkBindingRanges(graph, id, planarStatusViews);
    builder.add(planarContributor);

    const inversePositions = createTransientView(
      graph,
      `${internal}-inverse-positions`,
      'float32x4',
      rowCount
    );
    const inverseValidity = createTransientView(
      graph,
      `${internal}-inverse-validity`,
      'uint32',
      rowCount
    );
    const inverse = new GPUProjection({
      id: `${internal}-inverse`,
      plan: inversePlan,
      precision: 'double-single',
      positions: planarPositions,
      output: inversePositions,
      validity: inverseValidity
    });
    const inverseContributor: OwnedProducer<Parameters> = {
      getCommandNodes: target => captureGraphCommandNodes(target, () => inverse.addToGraph(target)),
      destroy: () => inverse.destroy()
    };
    owned.push(inverseContributor);
    builder.add(inverseContributor);
    addLocalFrameInverseOutput(builder, id, {
      inversePositions,
      inverseValidity,
      forwardValidity: projected.validity,
      planarValidity,
      positions: outputPositions,
      validity: outputValidity,
      invalidCount: inverseInvalidCount
    });
    builder.addGlue(
      'projection-approximation',
      createFillNode(graph, {
        id: `${internal}-mark-approximation`,
        operation: 'GPULocalFrameRecipe',
        view: approximation,
        type: 'u32',
        value: '1u'
      })
    );
    builder.addDeferredStages();

    return {
      ...selection,
      contributors: builder.contributors,
      outputs: {
        positions: outputPositions,
        validity: outputValidity,
        status: {
          forward: {invalidCount: forwardInvalidCount},
          inverse: {invalidCount: inverseInvalidCount},
          approximation
        }
      },
      intermediates: {
        projectedPositions: projected.positions,
        projectedValidity: projected.validity,
        planarPositions
      },
      status,
      destroy
    };
  } catch (error) {
    try {
      destroy();
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], `${id} declaration and cleanup failed`, {
        cause: error
      });
    }
    throw error;
  }
}
