// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DELTA_STEPPING_ADVANCE_WGSL,
  DELTA_STEPPING_BATCH_WORD_COUNT,
  DELTA_STEPPING_BUCKET_WGSL,
  DELTA_STEPPING_CHECK_PATH_LIMIT_WGSL,
  DELTA_STEPPING_COMMON_WGSL,
  DELTA_STEPPING_DISTANCE_WGSL,
  DELTA_STEPPING_INITIALIZE_BATCHES_WGSL,
  DELTA_STEPPING_INITIALIZE_VERTICES_WGSL,
  DELTA_STEPPING_PATH_WAVE_WGSL,
  DELTA_STEPPING_PENDING_WGSL,
  DELTA_STEPPING_PREPARE_EDGES_WGSL,
  DELTA_STEPPING_PREPARE_OFFSETS_WGSL,
  DELTA_STEPPING_PUBLISH_SOURCES_WGSL,
  DELTA_STEPPING_PUBLISH_VERTICES_WGSL,
  DELTA_STEPPING_RELAX_WGSL,
  DELTA_STEPPING_SNAPSHOT_WGSL,
  DELTA_STEPPING_TELEMETRY_WORD_COUNT
} from './delta-stepping-routing-kernels';
import {
  DELTA_STEPPING_STATUS_FIELDS,
  GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE,
  type GPUNetworkDeltaSteppingRoutingProps
} from './delta-stepping-routing-parameters';

const OPERATION = 'GPUNetworkDeltaSteppingRouting';
/** Batch initialization binds five storage buffers. Preparation can also use five. */
const NONEMPTY_ROUTING_STORAGE_BINDING_COUNT = 5;

export function getDeltaSteppingRoutingScratchLengths(
  nodeCount: number,
  edgeCount: number,
  batchCount: number
) {
  return {
    edges: edgeCount * 3,
    batches: batchCount * DELTA_STEPPING_BATCH_WORD_COUNT,
    labels: batchCount * nodeCount * 4,
    paths: batchCount * nodeCount * 2,
    segments: batchCount + 1,
    pending: batchCount * nodeCount,
    minimum: batchCount,
    telemetry: DELTA_STEPPING_TELEMETRY_WORD_COUNT,
    dispatch: 12
  };
}

export function getDeltaSteppingRoutingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUNetworkDeltaSteppingRoutingProps,
  nodeCount: number,
  edgeCount: number,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {topology, output, sources, parameters, bucketCount} = props;
  const batchCount = sources.length;
  const vertexRows = batchCount * nodeCount;
  const edgeRows = batchCount * edgeCount;
  const read = (name: string, view: GraphDataView): WGSLKernelBinding => ({
    name,
    view,
    type: 'u32',
    access: 'read'
  });
  const write = (name: string, view: GraphDataView): WGSLKernelBinding => ({
    name,
    view,
    type: 'u32',
    access: 'read_write'
  });
  const atomic = (name: string, view: GraphDataView): WGSLKernelBinding => ({
    name,
    view,
    type: 'atomic<u32>',
    access: 'read_write'
  });

  const declarations = /* wgsl */ `
const NODE_COUNT: u32 = ${nodeCount}u;
const EDGE_COUNT: u32 = ${edgeCount}u;
const BATCH_COUNT: u32 = ${batchCount}u;
const BUCKET_COUNT: u32 = ${bucketCount}u;
const ROUTING_COMPLETE: u32 = ${GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE.complete}u;
const ROUTING_INVALID: u32 = ${GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE.invalid}u;
const ROUTING_ITERATION_LIMIT: u32 = ${GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE.iterationLimitReached}u;
const ROUTING_OVERFLOW: u32 = ${GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE.bucketOverflow}u;
${DELTA_STEPPING_COMMON_WGSL}`;
  const kernel = (
    name: string,
    invocationCount: number,
    bindings: WGSLKernelBinding[],
    body: string,
    extraDeclarations = '',
    gate?: ReturnType<WGSLDispatchGate<Parameters>['getGate']>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${name}`,
      operation: OPERATION,
      invocationCount,
      bindings,
      declarations: declarations + extraDeclarations,
      body,
      ...gate
    });
  const diagnosticExpressions = {
    complete: 'completeFlag',
    converged: 'completeFlag',
    invalidCount: 'telemetry[telemetryOffset + INVALID_COUNT]',
    iterationCount: 'telemetry[telemetryOffset + ITERATION_COUNT]',
    iterationLimitReached: 'telemetry[telemetryOffset + ITERATION_LIMIT_REACHED]',
    candidateOverflow: 'telemetry[telemetryOffset + CANDIDATE_OVERFLOW]'
  };
  const diagnosticBindings = DELTA_STEPPING_STATUS_FIELDS.flatMap(name => {
    const view = output.status[name];
    return view ? [write(name, view)] : [];
  });
  const requiredBindingCount =
    batchCount === 0
      ? diagnosticBindings.length
      : Math.max(NONEMPTY_ROUTING_STORAGE_BINDING_COUNT, diagnosticBindings.length + 1);
  validateMaximumCount(
    id,
    'required storage bindings per shader stage',
    requiredBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const diagnosticStores = (empty: boolean) =>
    diagnosticBindings
      .map(({name}) => {
        const field = name as keyof typeof diagnosticExpressions;
        const value = empty
          ? field === 'complete' || field === 'converged'
            ? '1u'
            : '0u'
          : diagnosticExpressions[field];
        return `${name}[${name}Offset] = ${value};`;
      })
      .join('\n');
  if (batchCount === 0) {
    return [kernel('publish-empty', 1, diagnosticBindings, diagnosticStores(true))];
  }

  const scratch = getDeltaSteppingRoutingScratchLengths(nodeCount, edgeCount, batchCount);
  const transient = (name: keyof typeof scratch) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', scratch[name]);
  const batches = transient('batches');
  const labels = transient('labels');
  const paths = transient('paths');
  const telemetry = transient('telemetry');
  const segments = transient('segments');
  const edges = edgeCount > 0 ? transient('edges') : undefined;
  const nodes = [
    createFillNode(graph, {
      id: `${id}-reset`,
      operation: OPERATION,
      view: telemetry,
      type: 'u32',
      value: '0u'
    }),
    kernel(
      'prepare',
      Math.max(nodeCount + 1, edgeCount),
      [
        read('offsets', topology.offsets),
        atomic('telemetry', telemetry),
        ...(edges
          ? [
              read('neighbors', topology.neighbors),
              read('weights', topology.weights),
              write('edges', edges)
            ]
          : [])
      ],
      DELTA_STEPPING_PREPARE_OFFSETS_WGSL + (edges ? DELTA_STEPPING_PREPARE_EDGES_WGSL : ''),
      edges ? getBinarySearchWGSL('offsets') : ''
    ),
    kernel(
      'initialize-batches',
      batchCount + 1,
      [
        read('sources', sources),
        read('parameters', parameters),
        write('batches', batches),
        write('segments', segments),
        atomic('telemetry', telemetry)
      ],
      DELTA_STEPPING_INITIALIZE_BATCHES_WGSL
    ),
    kernel(
      'initialize-vertices',
      vertexRows,
      [read('batches', batches), write('labels', labels), write('paths', paths)],
      DELTA_STEPPING_INITIALIZE_VERTICES_WGSL
    )
  ];

  if (edges && maximumIterations > 0) {
    const pending = transient('pending');
    const minimum = transient('minimum');
    const reduce = (round: number) =>
      new GPUSegmentedReduction({
        id: `${id}-distance-${round}-minimum`,
        input: pending,
        segmentOffsets: segments,
        output: minimum,
        operation: 'min'
      }).getCommandNodes(graph);
    const firstReductionNodes = reduce(0);
    const firstReduction = firstReductionNodes[0];
    const workload = firstReduction?.workload;
    validateRequirement(
      id,
      firstReductionNodes.length === 1 &&
        firstReduction.type === 'compute' &&
        workload?.maximumWorkgroupCount !== undefined &&
        workload.maximumInvocationCount !== undefined,
      'segmented minimum must declare one compute node with its workgroup and invocation counts'
    );
    // A segmented reduction uses one workgroup per batch row. Derive its lane count from
    // the public workload descriptor so the indirect dispatch matches the upstream layout.
    const reductionWorkgroupSize = workload.maximumInvocationCount / workload.maximumWorkgroupCount;
    const distanceGate = createWGSLDispatchGate(graph, {
      id: `${id}-distance-dispatch`,
      operation: OPERATION,
      shapes: [
        [vertexRows],
        [edgeRows],
        [batchCount],
        [batchCount * reductionWorkgroupSize, reductionWorkgroupSize]
      ]
    });
    const pathGate = createWGSLDispatchGate(graph, {
      id: `${id}-path-dispatch`,
      operation: OPERATION,
      shapes: [[edgeRows]]
    });
    const arm = (
      name: string,
      gate: WGSLDispatchGate<Parameters>,
      activityWord: 'DISTANCE_ACTIVE' | 'PATH_ACTIVE'
    ) =>
      kernel(
        name,
        1,
        [write('telemetry', telemetry), gate.binding],
        /* wgsl */ `
if (telemetry[telemetryOffset + ${activityWord}] == 0u) {
  ${gate.disarmWGSL}
  return;
}
telemetry[telemetryOffset + ${activityWord}] = 0u;
telemetry[telemetryOffset + ITERATION_COUNT] += 1u;
${activityWord === 'PATH_ACTIVE' ? 'telemetry[telemetryOffset + PATH_DEPTH] += 1u;' : ''}
${gate.armWGSL}`
      );

    for (let round = 0; round < maximumIterations; round++) {
      const prefix = `distance-${round}`;
      // The producer returns the same node shape for every round; only its ID changes.
      const reduction = round === 0 ? firstReduction : (reduce(round)[0] as typeof firstReduction);
      const reductionGate = distanceGate.getGate(3);
      nodes.push(
        arm(`${prefix}-gate`, distanceGate, 'DISTANCE_ACTIVE'),
        kernel(
          `${prefix}-snapshot`,
          vertexRows,
          [read('batches', batches), write('labels', labels), read('parameters', parameters)],
          DELTA_STEPPING_SNAPSHOT_WGSL,
          DELTA_STEPPING_BUCKET_WGSL,
          distanceGate.getGate(0)
        ),
        kernel(
          `${prefix}-relax`,
          edgeRows,
          [
            read('edges', edges),
            atomic('batches', batches),
            atomic('labels', labels),
            read('parameters', parameters)
          ],
          DELTA_STEPPING_RELAX_WGSL,
          DELTA_STEPPING_DISTANCE_WGSL,
          distanceGate.getGate(1)
        ),
        kernel(
          `${prefix}-pending`,
          vertexRows,
          [read('labels', labels), write('pending', pending)],
          DELTA_STEPPING_PENDING_WGSL,
          '',
          distanceGate.getGate(0)
        ),
        {
          ...reduction,
          condition: reductionGate.condition,
          resources: [...(reduction.resources ?? []), ...reductionGate.extraResources]
        },
        kernel(
          `${prefix}-advance`,
          batchCount,
          [
            write('batches', batches),
            read('minimum', minimum),
            read('parameters', parameters),
            atomic('telemetry', telemetry)
          ],
          DELTA_STEPPING_ADVANCE_WGSL,
          DELTA_STEPPING_BUCKET_WGSL,
          distanceGate.getGate(2)
        )
      );
    }
    for (let round = 0; round < maximumIterations; round++) {
      const prefix = `path-${round}`;
      nodes.push(
        arm(`${prefix}-gate`, pathGate, 'PATH_ACTIVE'),
        kernel(
          `${prefix}-wave`,
          edgeRows,
          [
            read('edges', edges),
            read('labels', labels),
            atomic('paths', paths),
            atomic('telemetry', telemetry)
          ],
          DELTA_STEPPING_PATH_WAVE_WGSL,
          DELTA_STEPPING_DISTANCE_WGSL,
          pathGate.getGate(0)
        )
      );
    }
    nodes.push(
      kernel(
        'check-path-limit-gate',
        1,
        [read('telemetry', telemetry), pathGate.binding],
        /* wgsl */ `
if (telemetry[telemetryOffset + PATH_ACTIVE] == 0u) {
  ${pathGate.disarmWGSL}
} else {
  ${pathGate.armWGSL}
}`
      ),
      kernel(
        'check-path-limit',
        edgeRows,
        [
          read('edges', edges),
          read('labels', labels),
          read('paths', paths),
          atomic('batches', batches)
        ],
        DELTA_STEPPING_CHECK_PATH_LIMIT_WGSL,
        DELTA_STEPPING_DISTANCE_WGSL,
        pathGate.getGate(0)
      )
    );
  }
  nodes.push(
    kernel(
      'publish-vertices',
      vertexRows,
      [
        read('labels', labels),
        read('paths', paths),
        write('costs', output.costs),
        write('predecessorEdges', output.predecessorEdges)
      ],
      DELTA_STEPPING_PUBLISH_VERTICES_WGSL
    ),
    kernel(
      'publish-sources',
      batchCount,
      [
        read('batches', batches),
        atomic('telemetry', telemetry),
        write('routingStatus', output.routingStatus)
      ],
      DELTA_STEPPING_PUBLISH_SOURCES_WGSL
    ),
    kernel(
      'publish-diagnostics',
      1,
      [read('telemetry', telemetry), ...diagnosticBindings],
      /* wgsl */ `
let completeFlag = select(0u, 1u, (telemetry[telemetryOffset + INVALID_COUNT] |
  telemetry[telemetryOffset + CANDIDATE_OVERFLOW] |
  telemetry[telemetryOffset + ITERATION_LIMIT_REACHED]) == 0u);
${diagnosticStores(false)}`
    )
  );
  return nodes;
}
