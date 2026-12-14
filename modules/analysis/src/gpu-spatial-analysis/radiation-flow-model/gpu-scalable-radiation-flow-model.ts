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
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RADIATION_WEIGHT_VALIDITY_WGSL} from './radiation-flow-model-kernels';
import {
  getRadiationTileNodes,
  RADIATION_FLOW_STORAGE_BINDING_COUNT,
  RADIATION_MAXIMUM_SEGMENT_SORT_NODES,
  RADIATION_SORT_RUN_WIDTH,
  SCALABLE_RADIATION_OPERATION,
  type RadiationTileScratch
} from './radiation-flow-model-nodes';

/** Keeps the required dense float32 output at or below a 64 MiB storage binding. */
export const GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES = 4096;

/** WGSL's portable array-constructor limit is 2047; 127 origins times 16 runs is 2032. */
const RADIATION_ORIGINS_PER_TILE = 127;

export type GPUScalableRadiationFlowModelOutput = {
  /** Zone-count squared float32 rows, offset `origin * zoneCount + destination`. */
  flows: GraphDataView<'float32'>;
  status?: {
    /**
     * Optional per-origin uint32 flag. Any nonfinite position or invalid population sets all
     * flags to one. An invalid outflow sets only its own origin's flag. Flagged origins publish
     * NaN off the diagonal. The diagonal is always zero.
     */
    invalidInput: GraphDataView<'uint32'>;
  };
};

export type GPUScalableRadiationFlowModelProps = {
  /** Graph node ID prefix. Defaults to `scalable-radiation-flow-model`. */
  id?: string;
  /** Planar Euclidean or longitude/latitude great-circle. Defaults to planar. */
  spatialContext?: GPUSpatialContext;
  /** One float32x2 centroid per zone. The view length sets the zone count. */
  positions: GraphDataView<'float32x2'>;
  /** Finite nonnegative population or opportunity weight per zone. */
  populations: GraphDataView<'float32'>;
  /** Finite nonnegative trip weight leaving each zone, excluding trips to itself. */
  outflows: GraphDataView<'float32'>;
  /** Defaults to `none`. `finite-size` multiplies each flow by total / outside-origin population. */
  normalization?: 'none' | 'finite-size';
  output: GPUScalableRadiationFlowModelOutput;
};

/**
 * Expected OD flows under the Simini et al. (2012) radiation model. Each origin tile sorts the
 * destination distances, then uses the population prefix strictly before each equal-distance
 * group. Coincident destinations are valid, and the origin is excluded from every prefix.
 * Finite-size normalization assigns the full outflow in exact arithmetic for distinct
 * destination distances and positive origin and outside populations. Equal-distance groups
 * may change the corrected row sum.
 *
 * The dense output is limited to 4096 zones. Distance ranking uses float32, so sufficiently
 * close distances can tie. Planar distances below the normal float32 range can become zero,
 * and distances beyond the finite float32 range can compare as infinity. Prefixes use a fixed
 * tree with a wide exponent and a float32 significand. The final flow rounds the computed
 * estimate; earlier arithmetic can move it across a rounding boundary, including to zero
 * for an exact flow close to half the smallest positive float32.
 *
 * Per-frame: positions, populations and outflows contents. Compile-time: view layouts, zone
 * count, spatial context, normalization and presence of status. The caller owns all port buffers.
 */
export class GPUScalableRadiationFlowModel implements GPUCommandNodeProducer {
  readonly id: string;
  readonly zoneCount: number;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<ReturnType<typeof snapshotScalableRadiationFlowModelProps>>;

  constructor(originalProps: GPUScalableRadiationFlowModelProps) {
    const props = snapshotScalableRadiationFlowModelProps(originalProps);
    const {id, positions, populations, outflows, output} = props;
    const identity = {id, contributor: SCALABLE_RADIATION_OPERATION};
    const spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT
    );
    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    const zoneCount = positions.length;
    validateCapacity(id, 'zoneCount', zoneCount, 2);
    validateMaximumCount(
      id,
      'zoneCount',
      zoneCount,
      GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES
    );
    validateSinglePackedView(populations, ['float32'], identity, 'populations');
    validateViewLength(id, 'populations', populations, zoneCount);
    validateSinglePackedView(outflows, ['float32'], identity, 'outflows');
    validateViewLength(id, 'outflows', outflows, zoneCount);
    validateRequirement(
      id,
      props.normalization === 'none' || props.normalization === 'finite-size',
      "normalization must be 'none' or 'finite-size'"
    );
    validateSinglePackedView(output.flows, ['float32'], identity, 'output.flows');
    validateViewLength(id, 'output.flows', output.flows, zoneCount * zoneCount);
    if (output.status) {
      validateSinglePackedView(
        output.status.invalidInput,
        ['uint32'],
        identity,
        'output.status.invalidInput'
      );
      validateViewLength(id, 'output.status.invalidInput', output.status.invalidInput, zoneCount);
    }
    const destinations = {
      'output.flows': output.flows,
      'output.status.invalidInput': output.status?.invalidInput
    };
    validateDisjointWritableViews(id, destinations, {separateDispatches: true});
    const inputBuffers = new Set(
      [positions, populations, outflows].map(getGraphViewBufferIdentity)
    );
    for (const [name, view] of Object.entries(destinations)) {
      validateRequirement(
        id,
        !view || !inputBuffers.has(getGraphViewBufferIdentity(view)),
        `${name} must use a separate storage buffer from inputs`
      );
    }

    const tileCount = Math.ceil(zoneCount / RADIATION_ORIGINS_PER_TILE);
    const prefixPasses = Math.ceil(Math.log2(zoneCount));
    const mergePasses = Math.max(0, prefixPasses - Math.log2(RADIATION_SORT_RUN_WIDTH));
    // Global clear and validation, optional status, then keys, merge-sort, prefix seed/scan and scatter.
    const estimatedCommandNodeCount =
      2 +
      Number(Boolean(output.status)) +
      tileCount * (3 + RADIATION_MAXIMUM_SEGMENT_SORT_NODES + mergePasses + prefixPasses);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.zoneCount = zoneCount;
    this.spatialContext = spatialContext;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.props = Object.freeze({...props, spatialContext});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, zoneCount, props} = this;
    const {positions, populations, outflows, output} = props;
    const views = {
      positions,
      populations,
      outflows,
      'output.flows': output.flows,
      'output.status.invalidInput': output.status?.invalidInput
    };
    validateGraphChunkBindingRanges(graph, id, views);
    const handles = new Map<
      ReturnType<typeof getGraphViewBufferIdentity>,
      GraphDataView['buffer']
    >();
    for (const [name, view] of Object.entries(views)) {
      if (!view) continue;
      const identity = getGraphViewBufferIdentity(view);
      const previous = handles.get(identity);
      validateRequirement(
        id,
        !previous || previous === view.buffer,
        `${name} must import each physical buffer only once`
      );
      handles.set(identity, view.buffer);
    }

    const tileOriginCount = Math.min(zoneCount, RADIATION_ORIGINS_PER_TILE);
    const tilePairCount = tileOriginCount * zoneCount;
    const {limits} = graph.device;
    const sortWidth = 2 ** Math.ceil(Math.log2(Math.min(zoneCount, RADIATION_SORT_RUN_WIDTH)));
    const prefixByteLength = tilePairCount * 2 * Float32Array.BYTES_PER_ELEMENT;
    validateMaximumCount(
      id,
      'output.flows required storage bindings',
      RADIATION_FLOW_STORAGE_BINDING_COUNT,
      limits.maxStorageBuffersPerShaderStage
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'zoneCount-derived tile population prefix',
      prefixByteLength,
      'reduce zoneCount'
    );
    validateMaximumCount(
      id,
      'zoneCount-derived tile population prefix byteLength',
      prefixByteLength,
      limits.maxBufferSize
    );
    // The sorter uses one workgroup per run with two arrays of uint32 scratch.
    validateMaximumCount(
      id,
      'zoneCount-derived sort workgroup storage bytes',
      2 * sortWidth * Uint32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize
    );
    const shortRunWidth = zoneCount % RADIATION_SORT_RUN_WIDTH;
    const largestSortBucket = Math.max(
      1,
      Math.floor(zoneCount / RADIATION_SORT_RUN_WIDTH) +
        Number(shortRunWidth > RADIATION_SORT_RUN_WIDTH / 2)
    );
    preflightWGSLKernelNode(graph, {
      id: `${id} zoneCount-derived sort`,
      operation: id,
      bindings: [],
      invocationCount: tileOriginCount * largestSortBucket * sortWidth,
      workgroupSize: sortWidth
    });
    preflightWGSLKernelNode(graph, {
      id: `${id} zoneCount-derived tile`,
      operation: id,
      bindings: [],
      invocationCount: tilePairCount,
      workgroupSize: getAutomaticWGSLKernelWorkgroupSize(tilePairCount)
    });
    // Only distance order matters. A positive sphere radius does not change that order.
    const sphereRadius = this.spatialContext.metric === 'great-circle' ? 1 : undefined;
    const invalidGlobal = createTransientView(graph, `${id}-invalid-global`, 'uint32', 1);
    const createRun = (run: number) => ({
      distances: createTransientView(graph, `${id}-distances-${run}`, 'uint32', tilePairCount),
      destinations: createTransientView(graph, `${id}-destinations-${run}`, 'uint32', tilePairCount)
    });
    const scratch: RadiationTileScratch = {
      invalidGlobal,
      runs: [createRun(0), createRun(1)],
      prefixes: [
        createTransientView(graph, `${id}-prefix-first`, 'float32x2', tilePairCount),
        createTransientView(graph, `${id}-prefix-second`, 'float32x2', tilePairCount)
      ]
    };
    const operation = SCALABLE_RADIATION_OPERATION;
    const nodes = [
      createFillNode(graph, {
        id: `${id}-clear-invalid`,
        operation,
        view: invalidGlobal,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-validate-input`,
        operation,
        variant: 'validate-input',
        invocationCount: zoneCount,
        bindings: [
          {name: 'positionWords', view: positions, type: 'u32', access: 'read'},
          {name: 'populations', view: populations, type: 'u32', access: 'read'},
          getWGSLKernelBinding('invalidGlobal', invalidGlobal, 'atomic')
        ],
        declarations: RADIATION_WEIGHT_VALIDITY_WGSL,
        body: /* wgsl */ `
  let positionWord = positionWordsOffset + index * 2u;
  if ((positionWords[positionWord] & 0x7fffffffu) >= 0x7f800000u ||
      (positionWords[positionWord + 1u] & 0x7fffffffu) >= 0x7f800000u ||
      !isRadiationWeightValid(populations[populationsOffset + index])) {
    atomicOr(&invalidGlobal[invalidGlobalOffset], 1u);
  }`
      })
    ];

    if (output.status) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-status`,
          operation,
          variant: 'publish-status',
          invocationCount: zoneCount,
          bindings: [
            getWGSLKernelBinding('invalidGlobal', invalidGlobal),
            {name: 'outflows', view: outflows, type: 'u32', access: 'read'},
            getWGSLKernelBinding('invalidInput', output.status.invalidInput, 'read_write')
          ],
          declarations: RADIATION_WEIGHT_VALIDITY_WGSL,
          body: /* wgsl */ `
  let valid = invalidGlobal[invalidGlobalOffset] == 0u &&
    isRadiationWeightValid(outflows[outflowsOffset + index]);
  invalidInput[invalidInputOffset + index] = select(1u, 0u, valid);`
        })
      );
    }
    for (let firstOrigin = 0; firstOrigin < zoneCount; firstOrigin += RADIATION_ORIGINS_PER_TILE) {
      nodes.push(
        ...getRadiationTileNodes(graph, {
          id: `${id}-tile-${firstOrigin}`,
          props,
          zoneCount,
          firstOrigin,
          originCount: Math.min(RADIATION_ORIGINS_PER_TILE, zoneCount - firstOrigin),
          sphereRadius,
          scratch
        })
      );
    }
    return nodes;
  }
}

function snapshotScalableRadiationFlowModelProps(
  originalProps: GPUScalableRadiationFlowModelProps
) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'spatialContext',
    'positions',
    'populations',
    'outflows',
    'normalization',
    'output'
  ]);
  const id = props.id ?? 'scalable-radiation-flow-model';
  const output = captureConstructionFields(props.output, ['flows', 'status']);
  return Object.freeze({
    ...props,
    id,
    normalization: props.normalization ?? 'none',
    output: Object.freeze({
      flows: output.flows,
      status: output.status && captureWritableStatusFields(id, output.status, ['invalidInput'])
    })
  });
}
