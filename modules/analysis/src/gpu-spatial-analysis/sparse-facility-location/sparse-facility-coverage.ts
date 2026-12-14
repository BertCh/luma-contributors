// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_LOCATION_ALLOCATION_STATUS_LAYOUT,
  type GPULocationAllocationSparseCosts
} from '../location-allocation/gpu-location-allocation';
import type {GPUSparseFacilityLocationProps} from './gpu-sparse-facility-location';
import {
  FACILITY_CUTOFF_WGSL,
  FACILITY_DISTANCE_WGSL,
  getFacilityGridWalkWGSL,
  getFacilityLatticeWGSL
} from './sparse-facility-grid';
import {readBinding, writeBinding} from './sparse-facility-kernels';
import {
  SPARSE_FACILITY_LOCATION_OPERATION as OPERATION,
  SPARSE_FACILITY_MAXIMUM_WEIGHT,
  SPARSE_FACILITY_WORKGROUP_SIZE as WORKGROUP_SIZE
} from './sparse-facility-location-parameters';

export type SparseFacilityCoverage<Parameters> = {
  nodes: GPUCommandNode<Parameters>[];
  sparseCosts: GPULocationAllocationSparseCosts;
  edgeFacilities: GraphDataView<'uint32'>;
  allocationStatus: GraphDataView<'uint32'>;
  usableDemandWeights: GraphDataView<'float32'>;
};

export function createSparseFacilityCoverageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSparseFacilityLocationProps
): SparseFacilityCoverage<Parameters> {
  const {output, demandWeights, demandPositions, candidatePositions, parameters} = props;
  const {coverage} = output;
  const facilityCount = candidatePositions.length;
  const demandCount = demandPositions.length;
  const edgeCapacity = coverage.demandRows.length;
  const unsigned = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const unitDemand = createTransientView(graph, `${id}-unit-demand`, 'float32x2', demandCount);
  const invalidRows = unsigned('invalid-rows', demandCount + facilityCount);
  const invalidRowCount = unsigned('invalid-row-count', 1);
  const usableDemandWeights = floats('usable-demand-weights', demandCount);
  const allocationStatus = unsigned(
    'allocation-status',
    GPU_LOCATION_ALLOCATION_STATUS_LAYOUT.length
  );
  const counts = unsigned('coverage-counts', facilityCount);
  const starts = unsigned('coverage-starts', facilityCount);
  const total = unsigned('coverage-total', 1);
  const cursors = unsigned('coverage-cursors', facilityCount);
  const emittedDemands = unsigned('emitted-demands', edgeCapacity);
  const edgeFacilities = unsigned('edge-facilities', edgeCapacity);
  const sortedDemands = unsigned('sorted-demands', edgeCapacity);
  const facilitiesByDemand = unsigned('facilities-by-demand', edgeCapacity);
  const sortedFacilities = unsigned('sorted-facilities', edgeCapacity);
  const demandOffsets = unsigned('demand-offsets', demandCount + 1);
  const demandCosts = floats('demand-costs', edgeCapacity);

  const lattice = getFacilityLatticeWGSL(props.gridSize);
  const pointBindings = [
    {name: 'candidates', view: candidatePositions, type: 'f32', access: 'read'},
    {name: 'demands', view: demandPositions, type: 'f32', access: 'read'}
  ] as const;
  const normalize = createWGSLKernelNode(graph, {
    id: `${id}-map-demand-grid-and-count-invalid`,
    operation: OPERATION,
    variant: 'map-demand-grid-and-count-invalid',
    invocationCount: demandCount + facilityCount,
    bindings: [
      ...pointBindings,
      readBinding('parameters', parameters),
      readBinding('demandWeights', demandWeights),
      {name: 'unitDemand', view: unitDemand, type: 'f32', access: 'read_write'},
      writeBinding('usableWeights', usableDemandWeights),
      writeBinding('invalidRows', invalidRows)
    ],
    declarations: lattice,
    body: `let lattice = readLattice();
  var bad = 0u;
  if (index < ${demandCount}u) {
    let demand = vec2f(demands[demandsOffset + 2u * index], demands[demandsOffset + 2u * index + 1u]);
    let positionValid = isFinitePoint(demand) &&
      (!lattice.boundsValid || (all(demand >= lattice.minimum) && all(demand <= lattice.maximum)));
    let weight = demandWeights[demandWeightsOffset + index];
    let weightBits = bitcast<u32>(weight);
    let weightValid = (weightBits & 0x7fffffffu) <=
      bitcast<u32>(${getWGSLFloatLiteral(SPARSE_FACILITY_MAXIMUM_WEIGHT)}) &&
      (weightBits <= 0x7fffffffu || weightBits == 0x80000000u);
    bad = select(1u, 0u, positionValid) + select(1u, 0u, weightValid);
    var unit = vec2f(-1.0);
    if (positionValid && lattice.valid) {
      unit = getGridUnitPosition(lattice, demand.x, demand.y);
    }
    unitDemand[unitDemandOffset + 2u * index] = unit.x;
    unitDemand[unitDemandOffset + 2u * index + 1u] = unit.y;
    usableWeights[usableWeightsOffset + index] = select(0.0, weight, weightValid);
  } else {
    let row = index - ${demandCount}u;
    let candidate = vec2f(candidates[candidatesOffset + 2u * row], candidates[candidatesOffset + 2u * row + 1u]);
    bad = select(1u, 0u, isFinitePoint(candidate));
  }
  invalidRows[invalidRowsOffset + index] = bad;`
  });
  const grid = createPointNeighborGridIndexNodes(graph, {
    id: `${id}-grid`,
    positions: unitDemand,
    gridSize: props.gridSize,
    rowCount: demandCount
  });
  const walkBindings = [
    ...pointBindings,
    readBinding('parameters', parameters),
    readBinding('cellOffsets', grid.cellOffsets),
    readBinding('indexedRows', grid.sortedRows)
  ];
  const walkDeclarations = `${lattice}
${FACILITY_CUTOFF_WGSL}
const FACILITY_COUNT: u32 = ${facilityCount}u;
const WORKGROUP_SIZE: u32 = ${WORKGROUP_SIZE}u;`;
  const walkDispatch = {
    invocationCount: facilityCount * WORKGROUP_SIZE,
    workgroupSize: WORKGROUP_SIZE,
    guardIndex: false
  } as const;
  const clear = (name: string, view: GraphDataView<'uint32'>, value: string) =>
    createFillNode(graph, {id: `${id}-${name}`, operation: OPERATION, view, type: 'u32', value});

  const nodes: GPUCommandNode<Parameters>[] = [
    normalize,
    ...grid.nodes,
    ...new GPUReduction({
      id: `${id}-invalid-rows-sum`,
      input: invalidRows,
      output: invalidRowCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-count-edges`,
      operation: OPERATION,
      variant: 'count-edges',
      ...walkDispatch,
      bindings: [...walkBindings, writeBinding('counts', counts)],
      declarations: `${walkDeclarations}
var<workgroup> countsByLane: array<u32, ${WORKGROUP_SIZE}>;`,
      body: `var count = 0u;
${getFacilityGridWalkWGSL('count += 1u;')}
  countsByLane[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      countsByLane[localInvocationIndex] += countsByLane[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && workgroupIndex < FACILITY_COUNT) {
    counts[countsOffset + workgroupIndex] = countsByLane[0];
  }`
    }),
    ...createSaturatedCountScanNodes(graph, {
      id: `${id}-coverage-scan`,
      operation: OPERATION,
      counts,
      offsets: starts,
      rowCount: facilityCount,
      total
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-coverage-offsets`,
      operation: OPERATION,
      variant: 'publish-coverage-offsets',
      invocationCount: facilityCount + 1,
      bindings: [
        readBinding('starts', starts),
        readBinding('total', total),
        writeBinding('offsets', coverage.offsets),
        writeBinding('count', coverage.status.count),
        writeBinding('requiredCount', coverage.status.requiredCount),
        writeBinding('overflow', coverage.status.overflow)
      ],
      body: `if (index < ${facilityCount}u) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], ${edgeCapacity}u);
  } else {
    let required = total[totalOffset];
    let stored = min(required, ${edgeCapacity}u);
    offsets[offsetsOffset + index] = stored;
    count[countOffset] = stored;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, required > stored);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-coverage-status`,
      operation: OPERATION,
      variant: 'coverage-status',
      invocationCount: 1,
      bindings: [
        readBinding('parameters', parameters),
        readBinding('invalidRows', invalidRowCount),
        readBinding('overflow', coverage.status.overflow),
        writeBinding('invalidCount', output.status.invalidCount),
        writeBinding('allocationStatus', allocationStatus)
      ],
      declarations: lattice,
      body: `let invalid = invalidRows[invalidRowsOffset] + select(1u, 0u, readLattice().valid);
  invalidCount[invalidCountOffset] = invalid;
  allocationStatus[allocationStatusOffset + ${GPU_LOCATION_ALLOCATION_STATUS_LAYOUT.invalidCount}u] =
    select(0u, 1u, invalid != 0u || overflow[overflowOffset] != 0u);`
    }),
    clear('clear-coverage-cursors', cursors, '0u'),
    clear('initialize-demand-keys', emittedDemands, `${demandCount}u`),
    createWGSLKernelNode(graph, {
      id: `${id}-emit-edges`,
      operation: OPERATION,
      variant: 'emit-edges',
      ...walkDispatch,
      bindings: [
        ...walkBindings,
        readBinding('offsets', coverage.offsets),
        writeBinding('cursors', cursors, true),
        writeBinding('emittedDemands', emittedDemands)
      ],
      declarations: walkDeclarations,
      body: `if (workgroupIndex >= FACILITY_COUNT) { return; }
  let coverageBegin = offsets[offsetsOffset + workgroupIndex];
  let coverageEnd = offsets[offsetsOffset + workgroupIndex + 1u];
  if (coverageBegin == coverageEnd) { return; }
${getFacilityGridWalkWGSL(`let slot = atomicAdd(&cursors[cursorsOffset + workgroupIndex], 1u);
  if (slot < coverageEnd - coverageBegin) { emittedDemands[emittedDemandsOffset + coverageBegin + slot] = demandRow; }`)}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-edge-facility-keys`,
      operation: OPERATION,
      variant: 'edge-facility-keys',
      invocationCount: edgeCapacity,
      bindings: [
        readBinding('offsets', coverage.offsets),
        readBinding('count', coverage.status.count),
        writeBinding('edgeFacilities', edgeFacilities)
      ],
      declarations: getBinarySearchWGSL('offsets'),
      body: `var facility = ${facilityCount}u;
  if (index < count[countOffset]) {
    facility = upperBoundOffsets(1u, ${facilityCount + 1}u, index) - 1u;
  }
  edgeFacilities[edgeFacilitiesOffset + index] = facility;`
    }),
    // Emission groups by facility. Stable sort by demand gives a demand-major CSR whose
    // facility rows ascend. Sorting that result by facility gives the caller's CSR sorted by
    // demand. Neither sort depends on within-cell order or on a serial insertion sort.
    ...new GPUSort({
      id: `${id}-sort-by-demand`,
      keys: emittedDemands,
      values: edgeFacilities,
      outputKeys: sortedDemands,
      outputValues: facilitiesByDemand,
      algorithm: 'radix',
      keyBits: demandCount.toString(2).length
    }).getCommandNodes(graph),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-transpose-offsets`,
      operation: OPERATION,
      segmentCount: demandCount,
      sortedKeys: sortedDemands,
      segmentOffsets: demandOffsets
    }),
    ...new GPUSort({
      id: `${id}-sort-by-facility`,
      keys: facilitiesByDemand,
      values: sortedDemands,
      outputKeys: sortedFacilities,
      outputValues: coverage.demandRows,
      algorithm: 'radix',
      keyBits: facilityCount.toString(2).length
    }).getCommandNodes(graph)
  ];

  const distanceAt = (facility: string, demand: string) => `getFacilityDistance(
    vec2f(candidates[candidatesOffset + 2u * ${facility}],
      candidates[candidatesOffset + 2u * ${facility} + 1u]),
    vec2f(demands[demandsOffset + 2u * ${demand}],
      demands[demandsOffset + 2u * ${demand} + 1u]))`;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-demand-costs`,
      operation: OPERATION,
      variant: 'demand-costs',
      invocationCount: edgeCapacity,
      bindings: [
        ...pointBindings,
        readBinding('demandKeys', sortedDemands),
        readBinding('facilityKeys', facilitiesByDemand),
        readBinding('count', coverage.status.count),
        writeBinding('costs', demandCosts)
      ],
      declarations: FACILITY_DISTANCE_WGSL,
      body: `if (index >= count[countOffset]) { return; }
  let facility = facilityKeys[facilityKeysOffset + index];
  let demand = demandKeys[demandKeysOffset + index];
  costs[costsOffset + index] = ${distanceAt('facility', 'demand')};`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-coverage-values`,
      operation: OPERATION,
      variant: 'publish-coverage-values',
      invocationCount: edgeCapacity,
      bindings: [
        ...pointBindings,
        readBinding('demandRows', coverage.demandRows),
        readBinding('edgeFacilities', edgeFacilities),
        readBinding('demandWeights', demandWeights),
        readBinding('count', coverage.status.count),
        writeBinding('distances', coverage.distances),
        writeBinding('weights', coverage.weights)
      ],
      declarations: FACILITY_DISTANCE_WGSL,
      body: `if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  let demand = demandRows[demandRowsOffset + index];
  distances[distancesOffset + index] = ${distanceAt('facility', 'demand')};
  weights[weightsOffset + index] = demandWeights[demandWeightsOffset + demand];`
    })
  );
  return {
    nodes,
    sparseCosts: {offsets: demandOffsets, facilities: facilitiesByDemand, costs: demandCosts},
    edgeFacilities,
    allocationStatus,
    usableDemandWeights
  };
}
