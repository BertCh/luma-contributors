// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT,
  TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT,
  TRAFFIC_ASSIGNMENT_ROW_KIND_COUNT,
  TRAFFIC_ASSIGNMENT_STATUS_FIELDS,
  type GPUTrafficAssignmentProps
} from './traffic-assignment-parameters';

const OPERATION = 'GPUTrafficAssignment';

export type TrafficAssignmentSearch = {
  costs: GraphDataView<'float32'>;
  parents: GraphDataView<'uint32'>;
  parentEdges: GraphDataView<'uint32'>;
  converged: GraphDataView<'uint32'>;
  /** Number of words per origin in each node-aligned search column, including padding. */
  stride: number;
};

const PATH_WGSL = /* wgsl */ `
const PATH_WORD_COUNT: u32 = ${TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT}u;
const INFINITY_BITS: u32 = 0x7f800000u;
// Path records are [origin slot, destination node, source node, hop count or sentinel].
const PENDING: u32 = 0xffffffffu;
const IGNORED: u32 = 0xfffffffeu;
const INVALID: u32 = 0xfffffffdu;
const UNREACHABLE: u32 = 0xfffffffcu;
const LIMITED: u32 = 0xfffffffbu;
const UNRESOLVED: u32 = 0xfffffffau;
const INVALID_KIND: u32 = 3u;
const LIMITED_KIND: u32 = 4u;
const UNRESOLVED_KIND: u32 = 5u;
`;

export function createTrafficAssignmentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  configuration: {
    id: string;
    props: GPUTrafficAssignmentProps;
    nodeCount: number;
    edgeCount: number;
    maximumPathLength: number;
    search: TrafficAssignmentSearch | undefined;
  }
): GPUCommandNode<Parameters>[] {
  const {id, props, nodeCount, edgeCount, maximumPathLength, search} = configuration;
  const {output} = props;
  const rowCount = props.flows.length;
  const sumCellCount = edgeCount + TRAFFIC_ASSIGNMENT_DEMAND_CELL_COUNT;
  const headroomBits = getFixedPointHeadroomBits(rowCount);
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const scales = scratch('scales', sumCellCount);
  const sums = scratch('sums', sumCellCount * FIXED_POINT_WORD_COUNT);
  const counts = scratch('row-counts', TRAFFIC_ASSIGNMENT_ROW_KIND_COUNT);
  const numericalOverflow = scratch('numerical-overflow', 1);
  const clear = (name: string, view: GraphDataView<'uint32'>) =>
    createFillNode(graph, {
      id: `${id}-clear-${name}`,
      operation: OPERATION,
      view,
      type: 'u32',
      value: '0u'
    });
  const nodes = [
    clear('scales', scales),
    clear('sums', sums),
    clear('numerical-overflow', numericalOverflow)
  ];

  if (rowCount === 0) {
    nodes.push(clear('counts', counts));
  } else {
    const paths = scratch('path-rows', rowCount * TRAFFIC_ASSIGNMENT_PATH_WORD_COUNT);
    const kinds = scratch('row-kinds', rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare`,
        operation: OPERATION,
        variant: 'prepare-demand',
        invocationCount: rowCount,
        bindings: [
          {name: 'originNodes', view: props.originNodes, type: 'u32', access: 'read'},
          {name: 'origins', view: props.origins, type: 'u32', access: 'read'},
          {name: 'destinations', view: props.destinations, type: 'u32', access: 'read'},
          {name: 'flows', view: props.flows, type: 'f32', access: 'read'},
          {name: 'paths', view: paths, type: 'u32', access: 'read_write'}
        ],
        declarations: /* wgsl */ `
${PATH_WGSL}
const ORIGIN_COUNT: u32 = ${props.originNodes.length}u;
const NODE_COUNT: u32 = ${nodeCount}u;
const EMPTY_NETWORK: bool = ${edgeCount === 0};
`,
        body: /* wgsl */ `
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  let origin = origins[originsOffset + index];
  let destination = destinations[destinationsOffset + index];
  let flowBits = bitcast<u32>(flows[flowsOffset + index]);
  let magnitude = flowBits & 0x7fffffffu;
  paths[pathBase + 3u] = INVALID;
  if (origin >= ORIGIN_COUNT || destination >= NODE_COUNT) { return; }
  let source = originNodes[originNodesOffset + origin];
  if (source >= NODE_COUNT || (magnitude != 0u && flowBits >= INFINITY_BITS)) { return; }

  paths[pathBase] = origin;
  paths[pathBase + 1u] = destination;
  paths[pathBase + 2u] = source;
  if (magnitude == 0u) {
    paths[pathBase + 3u] = IGNORED;
  } else if (source == destination) {
    paths[pathBase + 3u] = 0u;
  } else {
    paths[pathBase + 3u] = select(PENDING, UNREACHABLE, EMPTY_NETWORK);
  }`
      })
    );
    if (search) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-measure`,
          operation: OPERATION,
          variant: 'measure-paths',
          invocationCount: rowCount,
          bindings: [
            {name: 'paths', view: paths, type: 'u32', access: 'read_write'},
            {name: 'costs', view: search.costs, type: 'f32', access: 'read'},
            {name: 'parents', view: search.parents, type: 'u32', access: 'read'},
            {name: 'parentEdges', view: search.parentEdges, type: 'u32', access: 'read'},
            {name: 'searchConverged', view: search.converged, type: 'u32', access: 'read'}
          ],
          declarations: /* wgsl */ `
${PATH_WGSL}
const NODE_COUNT: u32 = ${nodeCount}u;
const EDGE_COUNT: u32 = ${edgeCount}u;
const SEARCH_STRIDE: u32 = ${search.stride}u;
const MAXIMUM_PATH_LENGTH: u32 = ${maximumPathLength}u;
`,
          body: /* wgsl */ `
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  if (paths[pathBase + 3u] != PENDING) { return; }
  let origin = paths[pathBase];
  if (searchConverged[searchConvergedOffset + origin] == 0u) {
    paths[pathBase + 3u] = LIMITED;
    return;
  }

  let searchBase = origin * SEARCH_STRIDE;
  var node = paths[pathBase + 1u];
  let source = paths[pathBase + 2u];
  if (bitcast<u32>(costs[costsOffset + searchBase + node]) >= INFINITY_BITS) {
    paths[pathBase + 3u] = UNREACHABLE;
    return;
  }

  // Validate the whole chain before any volume is written. A bounded walk never leaks a suffix.
  var hopCount = 0u;
  for (var hop = 0u; hop < MAXIMUM_PATH_LENGTH; hop++) {
    let parent = parents[parentsOffset + searchBase + node];
    let edge = parentEdges[parentEdgesOffset + searchBase + node];
    if (parent >= NODE_COUNT || edge >= EDGE_COUNT) {
      paths[pathBase + 3u] = UNRESOLVED;
      return;
    }
    node = parent;
    hopCount++;
    if (node == source) { break; }
  }
  paths[pathBase + 3u] = select(LIMITED, hopCount, node == source);`
        })
      );
    }
    nodes.push(
      createAssignmentContributionNode(graph, {
        id,
        edgeCount,
        rowCount,
        paths,
        kinds,
        flows: props.flows,
        search,
        scales,
        sums,
        headroomBits,
        maximumPathLength,
        stage: 'scale'
      }),
      createAssignmentContributionNode(graph, {
        id,
        edgeCount,
        rowCount,
        paths,
        kinds,
        flows: props.flows,
        search,
        scales,
        sums,
        headroomBits,
        maximumPathLength,
        stage: 'load'
      }),
      ...new GPUHistogram({
        id: `${id}-internal-kind-histogram`,
        input: kinds,
        output: counts,
        domain: [0, TRAFFIC_ASSIGNMENT_ROW_KIND_COUNT]
      }).getCommandNodes(graph)
    );
  }

  const volumeBinding: WGSLKernelBinding[] =
    edgeCount > 0
      ? [{name: 'edgeVolumes', view: output.edgeVolumes, type: 'f32', access: 'read_write'}]
      : [];
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-decode`,
      operation: OPERATION,
      variant: 'decode-volumes',
      invocationCount: sumCellCount,
      bindings: [
        {name: 'scales', view: scales, type: 'u32', access: 'read'},
        {name: 'sums', view: sums, type: 'u32', access: 'read'},
        {name: 'sumOverflow', view: numericalOverflow, type: 'atomic<u32>', access: 'read_write'},
        ...volumeBinding,
        {name: 'loadedDemand', view: output.totalLoadedDemand, type: 'f32', access: 'read_write'},
        {
          name: 'unreachableDemand',
          view: output.unreachableDemand,
          type: 'f32',
          access: 'read_write'
        },
        {name: 'unresolvedDemand', view: output.unresolvedDemand, type: 'f32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
${FIXED_POINT_WGSL}
const EDGE_COUNT: u32 = ${edgeCount}u;
const HEADROOM_BITS: u32 = ${headroomBits}u;
`,
      body: /* wgsl */ `
  let sumBase = sumsOffset + index * ${FIXED_POINT_WORD_COUNT}u;
  let words = vec3u(sums[sumBase], sums[sumBase + 1u], sums[sumBase + 2u]);
  let value = getFixedPointFloat(words, getFixedPointUnitExponent(scales[scalesOffset + index], HEADROOM_BITS));
  if (bitcast<u32>(value) >= 0x7f800000u) { atomicOr(&sumOverflow[sumOverflowOffset], 1u); }
  ${edgeCount > 0 ? 'if (index < EDGE_COUNT) { edgeVolumes[edgeVolumesOffset + index] = value; return; }' : ''}
  switch index - EDGE_COUNT {
    case 0u: { loadedDemand[loadedDemandOffset] = value; }
    case 1u: { unreachableDemand[unreachableDemandOffset] = value; }
    default: { unresolvedDemand[unresolvedDemandOffset] = value; }
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        {name: 'counts', view: counts, type: 'u32', access: 'read'},
        {name: 'sumOverflow', view: numericalOverflow, type: 'u32', access: 'read'},
        ...TRAFFIC_ASSIGNMENT_STATUS_FIELDS.map(name => ({
          name,
          view: output.status[name],
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      declarations: PATH_WGSL,
      body: /* wgsl */ `
  let invalidRows = counts[countsOffset + INVALID_KIND];
  let limitedRows = counts[countsOffset + LIMITED_KIND];
  let unresolvedRows = limitedRows + counts[countsOffset + UNRESOLVED_KIND];
  let overflowed = sumOverflow[sumOverflowOffset];
  invalidCount[invalidCountOffset] = invalidRows;
  unresolvedCount[unresolvedCountOffset] = unresolvedRows;
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limitedRows != 0u);
  converged[convergedOffset] = select(0u, 1u, unresolvedRows == 0u);
  numericalOverflow[numericalOverflowOffset] = overflowed;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u && unresolvedRows == 0u && overflowed == 0u);`
    })
  );
  return nodes;
}

/** Both traversals visit the same certified prefix, first selecting units and then adding demand. */
function createAssignmentContributionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  configuration: {
    id: string;
    edgeCount: number;
    rowCount: number;
    maximumPathLength: number;
    paths: GraphDataView<'uint32'>;
    kinds: GraphDataView<'uint32'>;
    flows: GraphDataView<'float32'>;
    search: TrafficAssignmentSearch | undefined;
    scales: GraphDataView<'uint32'>;
    sums: GraphDataView<'uint32'>;
    headroomBits: number;
    stage: 'scale' | 'load';
  }
): GPUCommandNode<Parameters> {
  const {id, edgeCount, rowCount, paths, kinds, flows, search, scales, sums, headroomBits, stage} =
    configuration;
  const selectScale = stage === 'scale';
  const bindings: WGSLKernelBinding[] = [
    {name: 'paths', view: paths, type: 'u32', access: 'read'},
    {name: 'flows', view: flows, type: 'f32', access: 'read'},
    selectScale
      ? {name: 'scales', view: scales, type: 'atomic<u32>', access: 'read_write'}
      : {name: 'scales', view: scales, type: 'u32', access: 'read'}
  ];
  if (selectScale) {
    bindings.push({name: 'kinds', view: kinds, type: 'u32', access: 'read_write'});
  } else {
    bindings.push({name: 'sums', view: sums, type: 'atomic<u32>', access: 'read_write'});
  }
  if (search) {
    bindings.push(
      {name: 'parents', view: search.parents, type: 'u32', access: 'read'},
      {name: 'parentEdges', view: search.parentEdges, type: 'u32', access: 'read'}
    );
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-${stage}`,
    operation: OPERATION,
    variant: `demand-${stage}`,
    invocationCount: rowCount,
    bindings,
    declarations: /* wgsl */ `
${PATH_WGSL}
${FIXED_POINT_WGSL}
const EDGE_COUNT: u32 = ${edgeCount}u;
const HEADROOM_BITS: u32 = ${headroomBits}u;
const MAXIMUM_PATH_LENGTH: u32 = ${configuration.maximumPathLength}u;
const SEARCH_STRIDE: u32 = ${search?.stride ?? 0}u;
${selectScale ? '' : getFixedPointAtomicAddWGSL('sums')}
fn contribute(cell: u32, demand: f32) {
  ${
    selectScale
      ? 'atomicMax(&scales[scalesOffset + cell], getFixedPointExponentBits(demand));'
      : 'let unit = getFixedPointUnitExponent(scales[scalesOffset + cell], HEADROOM_BITS);\n  addFixedPointToSums(cell, quantizeFixedPoint(demand, unit));'
  }
}
`,
    body: /* wgsl */ `
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  let pathLength = paths[pathBase + 3u];
  var kind = 1u;
  var demandCell = EDGE_COUNT;
  switch pathLength {
    case IGNORED: { kind = 0u; }
    case INVALID: { kind = INVALID_KIND; }
    case UNREACHABLE: { kind = 2u; demandCell = EDGE_COUNT + 1u; }
    case LIMITED: { kind = LIMITED_KIND; demandCell = EDGE_COUNT + 2u; }
    case UNRESOLVED, PENDING: { kind = UNRESOLVED_KIND; demandCell = EDGE_COUNT + 2u; }
    default: {}
  }
  ${selectScale ? 'kinds[kindsOffset + index] = kind;' : ''}
  if (kind == 0u || kind == INVALID_KIND) { return; }
  let demand = flows[flowsOffset + index];
  contribute(demandCell, demand);
  ${
    search
      ? `
  if (kind != 1u) { return; }
  let searchBase = paths[pathBase] * SEARCH_STRIDE;
  var node = paths[pathBase + 1u];
  for (var hop = 0u; hop < MAXIMUM_PATH_LENGTH; hop++) {
    if (hop >= pathLength) { break; }
    let edge = parentEdges[parentEdgesOffset + searchBase + node];
    contribute(edge, demand);
    node = parents[parentsOffset + searchBase + node];
  }`
      : ''
  }`
  });
}
