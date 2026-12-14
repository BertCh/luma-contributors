// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createTwoViewTriangulationNodes} from './two-view-triangulation-nodes';
import {
  DIAGNOSTIC_WORDS,
  EXTRINSIC_WORDS,
  INTRINSIC_WORDS,
  MAXIMUM_CAMERA_COUNT,
  MAXIMUM_DLT_SWEEPS,
  MAXIMUM_MATCH_COUNT,
  MAXIMUM_PAIR_COUNT,
  PAIR_STATE_WORDS,
  PARAMETER_WORDS,
  TWO_VIEW_TRIANGULATION_ID
} from './two-view-triangulation-parameters';

export type GPUTwoViewTriangulationOutput = {
  /** Match-aligned world coordinates [X,Y,Z,0]. Unavailable positions have NaN in XYZ. */
  points: GraphDataView<'float32x4'>;
  /** Match-aligned signed left and right camera-space Z, in world units. NaN if unavailable. */
  depths: GraphDataView<'float32x2'>;
  /** Match-aligned acute angle between the two bearings in radians. NaN if unavailable. */
  parallax: GraphDataView<'float32'>;
  /** Match-aligned Euclidean pixel residuals [left,right]. NaN if unavailable. */
  reprojectionResiduals: GraphDataView<'float32x2'>;
  /** One for a seed-eligible match, including matches dropped by final capacity. Zero otherwise. */
  validity: GraphDataView<'uint32'>;
  cameraPair: {
    /** First accepted input pair row, or 0xffffffff when there is none. */
    pairRow: GraphDataView<'uint32'>;
    /** Left and right source camera rows. Both are 0xffffffff if the descriptor is unavailable. */
    cameraRows: GraphDataView<'uint32x2'>;
    /** 18 words, left then right. Bitwise copy, or canonical NaN words without a valid descriptor. */
    intrinsics: GraphDataView<'float32'>;
    /** 24 words, left then right. Bitwise copy, or canonical NaN words without a valid descriptor. */
    extrinsics: GraphDataView<'float32'>;
  };
  seed: {
    /** Original match row indices in ascending order. */
    ids: GPUCompactOutput['ids'];
    points: GraphDataView<'float32x4'>;
    /** Original left and right feature IDs. */
    sourceFeatureIds: GraphDataView<'uint32x2'>;
    /**
     * Complete is one for a usable pair and parameters when every DLT solve resolved and all
     * eligible seeds were written. A usable pair can have zero seeds. Only [0, count) of the
     * three seed columns is defined. Every supplied status word is written on each submission.
     * Optional iterationLimitReached is one if any DLT match exhausted its eigensolver budget.
     * Optional converged is one for a usable DLT pair with no exhausted matches.
     */
    status: Required<
      Pick<GPUBoundedResultStatusPort, 'count' | 'requiredCount' | 'overflow' | 'complete'>
    > &
      Pick<GPUBoundedResultStatusPort, 'converged' | 'iterationLimitReached'>;
  };
};

export type GPUTwoViewTriangulationProps = {
  id?: string;
  /** Common local Cartesian world frame for both extrinsics and the output positions. */
  spatialContext?: GPUSpatialContext;
  /** Point solver. Defaults to 'midpoint'. 'dlt' solves in a rig-centered frame scaled by the baseline. */
  method?: 'midpoint' | 'dlt';
  /** DLT eigensolver sweep budget from 0 to 12, default 12. Only used by 'dlt'. */
  maximumIterations?: number;
  cameraCount: number;
  pairCount: number;
  matchCount: number;
  capacity: number;
  /**
   * Row-major [cameraCount,3,3] calibrated intrinsics, in pixels. Focal lengths must be in
   * [2^-16, 2^24], and skew and principal point magnitudes are at most 2^24.
   */
  intrinsics: GraphDataView<'float32'>;
  /**
   * Row-major [cameraCount,3,4] rigid world-to-camera matrices. Axial depth increases along +Z.
   * In DLT mode, each translation component has magnitude at most 2^120.
   */
  extrinsics: GraphDataView<'float32'>;
  /** Rows [leftCameraRow,rightCameraRow,firstMatch,matchCount] in caller priority order. */
  pairs: GraphDataView<'uint32x4'>;
  /** One word per pair. The first nonzero word selects the pair on each submission. */
  mask: GraphDataView<'uint32'>;
  /** Undistorted [leftColumn,leftRow,rightColumn,rightRow] in integer-centered pixels, bounded by 2^24. */
  observations: GraphDataView<'float32x4'>;
  /** Match rows [leftFeatureId,rightFeatureId]. 0xffffffff marks a missing identity. */
  featureIds: GraphDataView<'uint32x2'>;
  /** Two words from getGPUTwoViewTriangulationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUTwoViewTriangulationOutput;
};

const SEED_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'converged',
  'iterationLimitReached'
] as const;
// Up to ten local passes, plus the published reduction and scan hierarchies and their final passes.
const COMMAND_NODE_ALLOWANCE = 32;
// The upstream portable reduction and scan use 256-lane groups.
const PRIMITIVE_WORKGROUP_SIZE = 256;

/**
 * Midpoint or normalized linear DLT for the first accepted calibrated pinhole pair. Each match is
 * solved independently, with positive-Z, parallax and pixel-residual checks for the compact seed.
 * A malformed first accepted pair withholds seeds. Pair acceptance is supplied in priority order.
 *
 * Compile-time: id, spatial context, method, maximumIterations, counts, capacity and view topology.
 * Per-frame: all input view contents, including pair acceptance, cameras and thresholds.
 */
export class GPUTwoViewTriangulation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = COMMAND_NODE_ALLOWANCE;
  private readonly plan: ReturnType<typeof resolveTwoViewTriangulationProps>;

  constructor(props: GPUTwoViewTriangulationProps) {
    this.plan = resolveTwoViewTriangulationProps(props);
    this.id = this.plan.id;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputPorts, outputPorts, pairCount, matchCount} = this.plan;
    const ports: Record<string, GraphDataView> = {...inputPorts, ...outputPorts};
    validateGraphChunkBindingRanges(graph, id, ports);
    const device = graph.device;
    validateRequirement(id, device.type === 'webgpu', 'graph.device must support WebGPU compute');
    const limits = device.limits;
    for (const [path, view] of Object.entries(ports)) {
      const prefixBytes = getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT;
      validateRequirement(
        id,
        (view.byteOffset - prefixBytes) % limits.minStorageBufferOffsetAlignment === 0,
        `${path} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
      );
    }
    const scratchBytes =
      Math.max(
        Math.max(1, matchCount) * DIAGNOSTIC_WORDS,
        Math.max(1, pairCount),
        PAIR_STATE_WORDS
      ) * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      'scratch',
      scratchBytes,
      'reduce matchCount or pairCount'
    );
    validateMaximumCount(
      id,
      'scratch byteLength',
      scratchBytes,
      limits.maxBufferSize,
      'maxBufferSize'
    );
    validateMaximumCount(id, 'storage bindings', 8, limits.maxStorageBuffersPerShaderStage);
    validateMaximumCount(id, 'bindings per group', 8, limits.maxBindingsPerBindGroup);
    // The portable upstream reduction has three 256-word workgroup arrays.
    validateMaximumCount(
      id,
      'workgroup storage bytes',
      3 * PRIMITIVE_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize
    );
    validateMaximumCount(
      id,
      'workgroupSize.x',
      PRIMITIVE_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(
      id,
      'workgroup invocations',
      PRIMITIVE_WORKGROUP_SIZE,
      limits.maxComputeInvocationsPerWorkgroup
    );
    validateMaximumCount(
      id,
      'dispatch workgroups',
      Math.ceil(Math.max(1, pairCount, matchCount) / PRIMITIVE_WORKGROUP_SIZE),
      Math.min(limits.maxComputeWorkgroupsPerDimension ** 3, Number.MAX_SAFE_INTEGER),
      'maxComputeWorkgroupsPerDimension cubed'
    );
    return createTwoViewTriangulationNodes(graph, this.plan);
  }
}

export function resolveTwoViewTriangulationShape(
  props: Pick<
    GPUTwoViewTriangulationProps,
    | 'id'
    | 'cameraCount'
    | 'pairCount'
    | 'matchCount'
    | 'capacity'
    | 'spatialContext'
    | 'method'
    | 'maximumIterations'
  >
) {
  const {
    id = TWO_VIEW_TRIANGULATION_ID,
    cameraCount,
    pairCount,
    matchCount,
    capacity,
    spatialContext,
    method = 'midpoint',
    maximumIterations = MAXIMUM_DLT_SWEEPS
  } = captureConstructionFields(props, [
    'id',
    'cameraCount',
    'pairCount',
    'matchCount',
    'capacity',
    'spatialContext',
    'method',
    'maximumIterations'
  ]);
  validateRequirement(
    id,
    method === 'midpoint' || method === 'dlt',
    "method must be 'midpoint' or 'dlt'"
  );
  validateCapacity(id, 'cameraCount', cameraCount, 0, MAXIMUM_CAMERA_COUNT);
  validateCapacity(id, 'pairCount', pairCount, 0, MAXIMUM_PAIR_COUNT);
  validateCapacity(id, 'matchCount', matchCount, 0, MAXIMUM_MATCH_COUNT);
  validateCapacity(id, 'capacity', capacity, 0, MAXIMUM_MATCH_COUNT);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_DLT_SWEEPS);
  return {
    id,
    cameraCount,
    pairCount,
    matchCount,
    capacity,
    method,
    maximumIterations,
    spatialContext: resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    })
  };
}

export function captureTwoViewOutput<View>(
  id: string,
  output: {
    points: View;
    depths: View;
    parallax: View;
    reprojectionResiduals: View;
    validity: View;
    cameraPair: {pairRow: View; cameraRows: View; intrinsics: View; extrinsics: View};
    seed: {
      ids: View;
      points: View;
      sourceFeatureIds: View;
      status: {
        count: View;
        requiredCount: View;
        overflow: View;
        complete: View;
        converged?: View;
        iterationLimitReached?: View;
      };
    };
  },
  destinations: 'views' | 'resource-names'
) {
  validateRequirement(id, Boolean(output), 'output must supply diagnostics, cameraPair and seed');
  const fields = captureConstructionFields(output, [
    'points',
    'depths',
    'parallax',
    'reprojectionResiduals',
    'validity',
    'cameraPair',
    'seed'
  ]);
  validateRequirement(
    id,
    Boolean(fields.cameraPair),
    'output.cameraPair must supply camera destinations'
  );
  validateRequirement(
    id,
    Boolean(fields.seed),
    'output.seed must supply compact seed destinations'
  );
  const cameraPair = captureConstructionFields(fields.cameraPair, [
    'pairRow',
    'cameraRows',
    'intrinsics',
    'extrinsics'
  ]);
  const seed = captureConstructionFields(fields.seed, [
    'ids',
    'points',
    'sourceFeatureIds',
    'status'
  ]);
  validateRequirement(
    id,
    seed.status !== null && typeof seed.status === 'object',
    'output.seed.status must supply count, requiredCount, overflow and complete'
  );
  const status = captureWritableStatusFields(
    id,
    seed.status,
    SEED_STATUS_FIELDS,
    'output.seed.status',
    destinations
  );
  return {
    ...fields,
    cameraPair,
    seed: {...seed, status}
  };
}

function resolveTwoViewTriangulationProps(props: GPUTwoViewTriangulationProps) {
  const shape = resolveTwoViewTriangulationShape(props);
  const {id, cameraCount, pairCount, matchCount, capacity} = shape;
  const {output: suppliedOutput, ...inputs} = captureConstructionFields(props, [
    'intrinsics',
    'extrinsics',
    'pairs',
    'mask',
    'observations',
    'featureIds',
    'parameters',
    'output'
  ]);
  const output = captureTwoViewOutput<GraphDataView>(id, suppliedOutput, 'views');
  // The capture utility shares the nested topology with the named operation. Capture the concrete
  // format types here through validation before passing views to any published primitive.
  const inputPorts = {
    intrinsics: checkView(
      id,
      'intrinsics',
      inputs.intrinsics,
      'float32',
      cameraCount * INTRINSIC_WORDS
    ),
    extrinsics: checkView(
      id,
      'extrinsics',
      inputs.extrinsics,
      'float32',
      cameraCount * EXTRINSIC_WORDS
    ),
    pairs: checkView(id, 'pairs', inputs.pairs, 'uint32x4', pairCount),
    mask: checkView(id, 'mask', inputs.mask, 'uint32', pairCount),
    observations: checkView(id, 'observations', inputs.observations, 'float32x4', matchCount),
    featureIds: checkView(id, 'featureIds', inputs.featureIds, 'uint32x2', matchCount),
    parameters: checkView(id, 'parameters', inputs.parameters, 'float32', PARAMETER_WORDS)
  };
  const cameraPair = output.cameraPair;
  const seed = output.seed;
  const status = seed.status;
  const outputPorts = {
    'output.points': checkView(id, 'output.points', output.points, 'float32x4', matchCount),
    'output.depths': checkView(id, 'output.depths', output.depths, 'float32x2', matchCount),
    'output.parallax': checkView(id, 'output.parallax', output.parallax, 'float32', matchCount),
    'output.reprojectionResiduals': checkView(
      id,
      'output.reprojectionResiduals',
      output.reprojectionResiduals,
      'float32x2',
      matchCount
    ),
    'output.validity': checkView(id, 'output.validity', output.validity, 'uint32', matchCount),
    'output.cameraPair.pairRow': checkView(
      id,
      'output.cameraPair.pairRow',
      cameraPair.pairRow,
      'uint32',
      1
    ),
    'output.cameraPair.cameraRows': checkView(
      id,
      'output.cameraPair.cameraRows',
      cameraPair.cameraRows,
      'uint32x2',
      1
    ),
    'output.cameraPair.intrinsics': checkView(
      id,
      'output.cameraPair.intrinsics',
      cameraPair.intrinsics,
      'float32',
      2 * INTRINSIC_WORDS
    ),
    'output.cameraPair.extrinsics': checkView(
      id,
      'output.cameraPair.extrinsics',
      cameraPair.extrinsics,
      'float32',
      2 * EXTRINSIC_WORDS
    ),
    'output.seed.ids': checkView(id, 'output.seed.ids', seed.ids, 'uint32', capacity),
    'output.seed.points': checkView(id, 'output.seed.points', seed.points, 'float32x4', capacity),
    'output.seed.sourceFeatureIds': checkView(
      id,
      'output.seed.sourceFeatureIds',
      seed.sourceFeatureIds,
      'uint32x2',
      capacity
    ),
    'output.seed.status.count': checkView(
      id,
      'output.seed.status.count',
      status.count,
      'uint32',
      1
    ),
    'output.seed.status.requiredCount': checkView(
      id,
      'output.seed.status.requiredCount',
      status.requiredCount,
      'uint32',
      1
    ),
    'output.seed.status.overflow': checkView(
      id,
      'output.seed.status.overflow',
      status.overflow,
      'uint32',
      1
    ),
    'output.seed.status.complete': checkView(
      id,
      'output.seed.status.complete',
      status.complete,
      'uint32',
      1
    ),
    ...(status.converged === undefined
      ? {}
      : {
          'output.seed.status.converged': checkView(
            id,
            'output.seed.status.converged',
            status.converged,
            'uint32',
            1
          )
        }),
    ...(status.iterationLimitReached === undefined
      ? {}
      : {
          'output.seed.status.iterationLimitReached': checkView(
            id,
            'output.seed.status.iterationLimitReached',
            status.iterationLimitReached,
            'uint32',
            1
          )
        })
  };
  validateGraphOutputsDisjointFromInputs(id, outputPorts, inputPorts);
  validateDisjointWritableViews(id, outputPorts, {strictAlignedBindings: true});
  const readOnlyValidity = {'output.validity': outputPorts['output.validity']};
  if (matchCount > 0) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.seed.status.count': outputPorts['output.seed.status.count'],
        'output.seed.status.requiredCount': outputPorts['output.seed.status.requiredCount'],
        'output.seed.status.overflow': outputPorts['output.seed.status.overflow'],
        'output.seed.status.complete': outputPorts['output.seed.status.complete']
      },
      readOnlyValidity
    );
  }
  if (matchCount > 0 && capacity > 0) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.seed.ids': outputPorts['output.seed.ids'],
        'output.seed.points': outputPorts['output.seed.points'],
        'output.seed.sourceFeatureIds': outputPorts['output.seed.sourceFeatureIds']
      },
      {...readOnlyValidity, 'output.points': outputPorts['output.points']}
    );
  }
  return {...shape, inputPorts, outputPorts};
}

export type TwoViewTriangulationPlan = ReturnType<typeof resolveTwoViewTriangulationProps>;

function checkView<
  Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x2' | 'uint32x4'
>(
  id: string,
  path: string,
  view: GraphDataView,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${path} buffer usage must include Buffer.STORAGE`
  );
  validateMaximumCount(
    id,
    `${path} byte range end`,
    view.byteOffset + Math.max(1, view.length) * view.rowByteLength,
    view.buffer.byteLength,
    'buffer byteLength (including one binding row for empty views)'
  );
  return view;
}
