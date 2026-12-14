// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  ALLOCATION_MASS_BINS_WGSL,
  ALLOCATION_MASS_DIGIT_COUNT,
  ALLOCATION_MASS_WGSL,
  ALLOCATION_MASS_WORDS_PER_GROUP
} from './capacity-allocation-mass-wgsl';
import {
  CAPACITY_ALLOCATION_MAXIMUM_COORDINATE,
  CAPACITY_ALLOCATION_MAXIMUM_MASS,
  CAPACITY_ALLOCATION_MAXIMUM_STEP_SIZE,
  CAPACITY_ALLOCATION_MINIMUM_NORMAL
} from './capacity-allocation-parameters';
import {ALLOCATION_POWER_WGSL} from './capacity-allocation-power-wgsl';
import type {GPUCapacityConstrainedAllocationProps} from './gpu-capacity-constrained-allocation';

const OPERATION = 'GPUCapacityConstrainedAllocation';
const WORKGROUP_SIZE = 64;
const STATE_WORD_COUNT = 5 + ALLOCATION_MASS_DIGIT_COUNT;

const STATE_WGSL = /* wgsl */ `
const VALID: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const MAXIMUM_RELATIVE_ERROR: u32 = 3u;
const ANCHOR_FACILITY: u32 = 4u;
const TOTAL_CAPACITY: u32 = 5u;

// Store non-finite float32 sentinels as words; WGSL constant evaluation rejects them as floats.
const POSITIVE_INFINITY_BITS: u32 = 0x7f800000u;
const NEGATIVE_INFINITY_BITS: u32 = 0xff800000u;
const QUIET_NAN_BITS: u32 = 0x7fc00000u;
const MISSING_FACILITY: u32 = 0xffffffffu;
`;

const MASS_READ_WGSL = /* wgsl */ `
fn readGroupedAllocationMass(facility: u32) -> AllocationMass {
  var mass: AllocationMass;
  let first = groupedMassOffset + facility * MASS_DIGIT_COUNT;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    mass[digit] = groupedMass[first + digit];
  }
  return mass;
}
`;

const CAPACITY_READ_WGSL = /* wgsl */ `
fn readTotalAllocationCapacity() -> AllocationMass {
  var mass: AllocationMass;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    mass[digit] = state[stateOffset + TOTAL_CAPACITY + digit];
  }
  return mass;
}
`;

const VALIDATION_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn validPosition(position: vec2f) -> bool {
  let limit = ${getWGSLFloatLiteral(CAPACITY_ALLOCATION_MAXIMUM_COORDINATE)};
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2f(limit));
}
fn validMass(mass: f32) -> bool {
  let magnitudeBits = bitcast<u32>(mass) & 0x7fffffffu;
  return magnitudeBits == 0u || (
    isFiniteValue(mass) && mass >= ${getWGSLFloatLiteral(CAPACITY_ALLOCATION_MINIMUM_NORMAL)} &&
    mass <= ${getWGSLFloatLiteral(CAPACITY_ALLOCATION_MAXIMUM_MASS)}
  );
}
`;

const INITIALIZE_WGSL = /* wgsl */ `
let stepSize = bitcast<f32>(parameterBits[parameterBitsOffset]);
let tolerance = parameterBits[parameterBitsOffset + 1u];
let validTolerance = tolerance <= 0x3f800000u || tolerance == 0x80000000u;
let validParameters = isFiniteValue(stepSize) && validTolerance &&
  stepSize >= ${getWGSLFloatLiteral(CAPACITY_ALLOCATION_MINIMUM_NORMAL)} &&
  stepSize <= ${getWGSLFloatLiteral(CAPACITY_ALLOCATION_MAXIMUM_STEP_SIZE)};
var valid = validParameters;
var totalCapacity: AllocationMass;
var anchor = MISSING_FACILITY;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let coordinateOffset = facilityPositionsOffset + facility * 2u;
  let position = vec2f(facilityPositions[coordinateOffset], facilityPositions[coordinateOffset + 1u]);
  let capacity = capacities[capacitiesOffset + facility];
  let usableCapacity = validMass(capacity);
  valid = valid && validPosition(position) && usableCapacity;
  let enabled = usableCapacity && capacity > 0.0;
  if (enabled) {
    if (anchor == MISSING_FACILITY) { anchor = facility; }
    totalCapacity = addAllocationMass(totalCapacity, getAllocationMass(bitcast<u32>(capacity)));
  }
  weightBits[weightBitsOffset + facility] = select(NEGATIVE_INFINITY_BITS, 0u, enabled);
}
state[stateOffset + VALID] = u32(valid && anchor != MISSING_FACILITY);
state[stateOffset + CONVERGED] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + MAXIMUM_RELATIVE_ERROR] = POSITIVE_INFINITY_BITS;
state[stateOffset + ANCHOR_FACILITY] = anchor;
for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
  state[stateOffset + TOTAL_CAPACITY + digit] = totalCapacity[digit];
}
`;

const VALIDATE_DEMAND_WGSL = /* wgsl */ `
let positionOffset = demandPositionsOffset + 2u * index;
let position = vec2f(demandPositions[positionOffset], demandPositions[positionOffset + 1u]);
let mass = demandMass[demandMassOffset + index];
if (!validPosition(position) || !validMass(mass)) {
  atomicOr(&massBins[massBinsOffset + MASS_DIGITS_PER_GROUP], 1u);
  return;
}
accumulateAllocationMass(0u, index, bitcast<u32>(mass));
`;

const ASSIGN_WGSL = /* wgsl */ `
let positionOffset = demandPositionsOffset + 2u * index;
let position = vec2u(demandPositions[positionOffset], demandPositions[positionOffset + 1u]);
var bestFacility = MISSING_FACILITY;
var bestPosition = vec2u(0u);
var bestWeight = 0u;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let encodedWeight = weightBits[weightBitsOffset + facility];
  if (encodedWeight == NEGATIVE_INFINITY_BITS) { continue; }
  let coordinateOffset = facilityPositionsOffset + facility * 2u;
  let site = vec2u(facilityPositions[coordinateOffset], facilityPositions[coordinateOffset + 1u]);
  if (bestFacility != MISSING_FACILITY &&
      !isAllocationPowerLower(position, site, bestPosition, encodedWeight, bestWeight)) {
    continue;
  }
  bestPosition = site;
  bestFacility = facility;
  bestWeight = encodedWeight;
}
labels[labelsOffset + index] = bestFacility;
accumulateAllocationMass(bestFacility, index, bitcast<u32>(demandMass[demandMassOffset + index]));
`;

const UPDATE_WGSL = /* wgsl */ `
let capacityBits = bitcast<u32>(capacities[capacitiesOffset + index]);
let anchor = state[stateOffset + ANCHOR_FACILITY];
if ((capacityBits & 0x7fffffffu) == 0u || index == anchor) { return; }
// Difference of the two capacity deficits, still in exact mass units.
let first = addAllocationMass(getAllocationMass(capacityBits), readGroupedAllocationMass(anchor));
let second = addAllocationMass(
  getAllocationMass(bitcast<u32>(capacities[capacitiesOffset + anchor])),
  readGroupedAllocationMass(index)
);
let sign = compareAllocationMass(first, second);
var magnitude: AllocationMass;
if (sign < 0) {
  magnitude = subtractAllocationMass(second, first);
} else {
  magnitude = subtractAllocationMass(first, second);
}
let deficit = scaleAllocationMass(magnitude);
let totalCapacity = scaleAllocationMass(readTotalAllocationCapacity());
let stepSize = decodeAllocationValue(parameterBits[parameterBitsOffset]);
let damping = sqrt(f32(state[stateOffset + ITERATION_COUNT] + 1u));
// The intermediate significands stay normal even if the normalized deficit alone underflows.
let change = getPlanarDistanceValue(
  f32(sign) * (deficit.significand * stepSize.significand) / (totalCapacity.significand * damping),
  deficit.exponent + stepSize.exponent - totalCapacity.exponent
);
let weight = decodeAllocationValue(weightBits[weightBitsOffset + index]);
weightBits[weightBitsOffset + index] = encodeAllocationValue(addPlanarDistanceValues(weight, change));
`;

const MEASURE_WGSL = /* wgsl */ `
let tolerance = parameterBits[parameterBitsOffset + 1u];
var maximumErrorBits = 0u;
var converged = true;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let capacityBits = bitcast<u32>(capacities[capacitiesOffset + facility]);
  if ((capacityBits & 0x7fffffffu) == 0u) { continue; }
  let capacity = getAllocationMass(capacityBits);
  let achieved = readGroupedAllocationMass(facility);
  var error: AllocationMass;
  if (compareAllocationMass(achieved, capacity) < 0) {
    error = subtractAllocationMass(capacity, achieved);
  } else {
    error = subtractAllocationMass(achieved, capacity);
  }
  let threshold = getAllocationErrorThreshold(capacity, tolerance);
  converged = converged && compareAllocationMass(error, threshold) <= 0;
  maximumErrorBits = max(maximumErrorBits, getAllocationErrorBits(error, capacityBits));
}
state[stateOffset + ITERATION_COUNT] += COUNT_UPDATE;
state[stateOffset + MAXIMUM_RELATIVE_ERROR] = maximumErrorBits;
state[stateOffset + CONVERGED] = u32(converged);
if (converged) {
  DISARM
} else {
  let iteration = state[stateOffset + ITERATION_COUNT];
  if (iteration < MAXIMUM_ITERATIONS) {
    let nextCommand = nextMeasureDispatchOffset + ((iteration + 1u) / 2u) * 3u;
    nextMeasureDispatch[nextCommand] = 1u;
    nextMeasureDispatch[nextCommand + 1u] = 1u;
    nextMeasureDispatch[nextCommand + 2u] = 1u;
  }
}
`;

/** Declares the one-time input balance check and the GPU-gated diagram evaluations. */
export function createCapacityAllocationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUCapacityConstrainedAllocationProps,
  maximumIterations: number
): readonly GPUCommandNode<Parameters>[] {
  const {demandPositions, demandMass, facilityPositions, capacities, parameters, output} = props;
  const pointCount = demandPositions.length;
  const facilityCount = facilityPositions.length;
  const facilityBinCount = facilityCount * ALLOCATION_MASS_WORDS_PER_GROUP;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'demandPositions assignment scratch',
    pointCount * Uint32Array.BYTES_PER_ELEMENT,
    'reduce demandPositions.length'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'facilityPositions exact mass bins',
    facilityBinCount * Uint32Array.BYTES_PER_ELEMENT,
    'reduce facilityPositions.length'
  );
  const limits = graph.device.limits;
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= WORKGROUP_SIZE &&
      limits.maxComputeInvocationsPerWorkgroup >= WORKGROUP_SIZE &&
      limits.maxStorageBuffersPerShaderStage >= 8,
    'demandPositions and facilityPositions require 64 workgroup invocations and eight storage bindings'
  );

  const weightBits = createTransientView(graph, `${id}-weight-bits`, 'uint32', facilityCount);
  const labels = createTransientView(graph, `${id}-labels`, 'uint32', pointCount);
  const facilityBins = createTransientView(
    graph,
    `${id}-facility-bins`,
    'uint32',
    facilityBinCount
  );
  const demandBins = createTransientView(
    graph,
    `${id}-demand-bins`,
    'uint32',
    ALLOCATION_MASS_WORDS_PER_GROUP + 1
  );
  const groupedMass = createTransientView(
    graph,
    `${id}-grouped-mass`,
    'uint32',
    facilityCount * ALLOCATION_MASS_DIGIT_COUNT
  );
  const state = createTransientView(graph, `${id}-state`, 'uint32', STATE_WORD_COUNT);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [
      [pointCount, WORKGROUP_SIZE],
      [facilityCount, WORKGROUP_SIZE],
      [facilityBinCount, WORKGROUP_SIZE]
    ]
  });
  // Separate even and odd commands let a measurement arm its successor without binding its own
  // indirect buffer for storage writes. Every round starts with a freshly cleared command.
  const measureGates = [0, 1].map(parity =>
    createWGSLDispatchGate(graph, {
      id: `${id}-measure-dispatch-${parity}`,
      operation: OPERATION,
      shapes: Array.from(
        {length: Math.max(1, Math.floor((maximumIterations + 2 - parity) / 2))},
        () => [1, 2] as const
      )
    })
  );
  const [evenMeasureGate, oddMeasureGate] = measureGates;
  const bind = getWGSLKernelBinding;
  const facilityDeclaration = 'override FACILITY_COUNT: u32;';
  const facilityConstants = {FACILITY_COUNT: facilityCount};
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: demandBins.length,
      workgroupSize: WORKGROUP_SIZE,
      constants: {
        ...facilityConstants,
        EVEN_DISPATCH_WORDS: evenMeasureGate.view.length,
        ODD_DISPATCH_WORDS: oddMeasureGate.view.length
      },
      declarations: `${facilityDeclaration}\noverride EVEN_DISPATCH_WORDS: u32;\noverride ODD_DISPATCH_WORDS: u32;\n${STATE_WGSL}\n${VALIDATION_WGSL}\n${ALLOCATION_MASS_WGSL}`,
      bindings: [
        bind('facilityPositions', facilityPositions),
        bind('capacities', capacities),
        {name: 'parameterBits', view: parameters, type: 'u32', access: 'read'},
        bind('weightBits', weightBits, 'read_write'),
        bind('state', state, 'read_write'),
        bind('evenMeasureDispatch', evenMeasureGate.view, 'read_write'),
        bind('oddMeasureDispatch', oddMeasureGate.view, 'read_write'),
        bind('massBins', demandBins, 'read_write')
      ],
      body: /* wgsl */ `
massBins[massBinsOffset + index] = 0u;
if (index < EVEN_DISPATCH_WORDS) {
  evenMeasureDispatch[evenMeasureDispatchOffset + index] = 0u;
}
if (index < ODD_DISPATCH_WORDS) {
  oddMeasureDispatch[oddMeasureDispatchOffset + index] = 0u;
}
if (index != 0u) { return; }
${INITIALIZE_WGSL}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-demand`,
      operation: OPERATION,
      invocationCount: pointCount,
      workgroupSize: WORKGROUP_SIZE,
      declarations: `${VALIDATION_WGSL}\n${ALLOCATION_MASS_WGSL}\n${ALLOCATION_MASS_BINS_WGSL}`,
      bindings: [
        bind('demandPositions', demandPositions),
        bind('demandMass', demandMass),
        bind('massBins', demandBins, 'atomic')
      ],
      body: VALIDATE_DEMAND_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-balance`,
      operation: OPERATION,
      // Demand rows have already been accumulated by the parallel validation pass.
      // contract-allow: single-invocation — one exact mass total over ALLOCATION_MASS_DIGIT_COUNT = 34 digits and ALLOCATION_MASS_SHARD_COUNT = 16 shards.
      invocationCount: 1,
      declarations: `${STATE_WGSL}\n${ALLOCATION_MASS_WGSL}\n${ALLOCATION_MASS_BINS_WGSL}\n${CAPACITY_READ_WGSL}`,
      bindings: [
        bind('state', state, 'read_write'),
        bind('massBins', demandBins, 'atomic'),
        gate.binding,
        bind('evenMeasureDispatch', evenMeasureGate.view, 'read_write')
      ],
      body: /* wgsl */ `
var valid = state[stateOffset + VALID] != 0u &&
  atomicLoad(&massBins[massBinsOffset + MASS_DIGITS_PER_GROUP]) == 0u;
if (valid) {
  let demand = foldAllocationMass(0u);
  let capacity = readTotalAllocationCapacity();
  var larger = demand;
  var smaller = capacity;
  if (compareAllocationMass(demand, capacity) < 0) {
    larger = capacity;
    smaller = demand;
  }
  let imbalance = subtractAllocationMass(larger, smaller);
  valid = compareAllocationMass(imbalance, getAllocationBalanceThreshold(larger)) <= 0;
}
state[stateOffset + VALID] = u32(valid);
if (valid) {
  ${gate.armWGSL}
  evenMeasureDispatch[evenMeasureDispatchOffset] = 1u;
  evenMeasureDispatch[evenMeasureDispatchOffset + 1u] = 1u;
  evenMeasureDispatch[evenMeasureDispatchOffset + 2u] = 1u;
} else {
  ${gate.disarmWGSL}
}
`
    })
  ];
  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    const roundId = `${id}-round-${iteration}`;
    if (iteration > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${roundId}-update`,
          operation: OPERATION,
          invocationCount: facilityCount,
          workgroupSize: WORKGROUP_SIZE,
          declarations: `${STATE_WGSL}\n${ALLOCATION_MASS_WGSL}\n${MASS_READ_WGSL}\n${CAPACITY_READ_WGSL}`,
          bindings: [
            bind('capacities', capacities),
            bind('groupedMass', groupedMass),
            {name: 'parameterBits', view: parameters, type: 'u32', access: 'read'},
            bind('state', state),
            bind('weightBits', weightBits, 'read_write')
          ],
          body: UPDATE_WGSL,
          ...gate.getGate(1)
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-clear-mass`,
        operation: OPERATION,
        invocationCount: facilityBinCount,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [bind('massBins', facilityBins, 'read_write')],
        body: 'massBins[massBinsOffset + index] = 0u;',
        ...gate.getGate(2)
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-assign`,
        operation: OPERATION,
        invocationCount: pointCount,
        workgroupSize: WORKGROUP_SIZE,
        constants: facilityConstants,
        declarations: `${facilityDeclaration}\n${STATE_WGSL}\n${ALLOCATION_MASS_WGSL}\n${ALLOCATION_MASS_BINS_WGSL}\n${ALLOCATION_POWER_WGSL}`,
        bindings: [
          {name: 'demandPositions', view: demandPositions, type: 'u32', access: 'read'},
          bind('demandMass', demandMass),
          {name: 'facilityPositions', view: facilityPositions, type: 'u32', access: 'read'},
          bind('weightBits', weightBits),
          bind('labels', labels, 'read_write'),
          bind('massBins', facilityBins, 'atomic')
        ],
        body: ASSIGN_WGSL,
        ...gate.getGate(0)
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-fold-mass`,
        operation: OPERATION,
        invocationCount: facilityCount,
        workgroupSize: WORKGROUP_SIZE,
        declarations: `${ALLOCATION_MASS_WGSL}\n${ALLOCATION_MASS_BINS_WGSL}`,
        bindings: [
          bind('massBins', facilityBins, 'atomic'),
          bind('groupedMass', groupedMass, 'read_write')
        ],
        body: /* wgsl */ `
let mass = foldAllocationMass(index);
for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
  groupedMass[groupedMassOffset + index * MASS_DIGIT_COUNT + digit] = mass[digit];
}
`,
        ...gate.getGate(1)
      })
    );
    const currentMeasureGate = measureGates[iteration % 2];
    const nextMeasureGate = measureGates[(iteration + 1) % 2];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-measure`,
        operation: OPERATION,
        invocationCount: 1,
        workgroupSize: 2,
        declarations: `${facilityDeclaration}
override COUNT_UPDATE: u32;
override MAXIMUM_ITERATIONS: u32;
${STATE_WGSL}
${ALLOCATION_MASS_WGSL}
${MASS_READ_WGSL}`,
        constants: {
          ...facilityConstants,
          COUNT_UPDATE: Number(iteration > 0),
          MAXIMUM_ITERATIONS: maximumIterations
        },
        bindings: [
          bind('capacities', capacities),
          bind('groupedMass', groupedMass),
          {name: 'parameterBits', view: parameters, type: 'u32', access: 'read'},
          bind('state', state, 'read_write'),
          gate.binding,
          bind('nextMeasureDispatch', nextMeasureGate.view, 'read_write')
        ],
        body: MEASURE_WGSL.replaceAll('DISARM', gate.disarmWGSL),
        ...currentMeasureGate.getGate(Math.floor(iteration / 2))
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-result`,
      operation: OPERATION,
      invocationCount: Math.max(pointCount, facilityCount),
      workgroupSize: WORKGROUP_SIZE,
      declarations: `${facilityDeclaration}\noverride POINT_COUNT: u32;\n${STATE_WGSL}\n${ALLOCATION_MASS_WGSL}\n${MASS_READ_WGSL}`,
      constants: {...facilityConstants, POINT_COUNT: pointCount},
      bindings: [
        bind('state', state),
        bind('labels', labels),
        bind('weightBits', weightBits),
        bind('groupedMass', groupedMass),
        bind('facilityIdsOut', output.facilityIds, 'read_write'),
        {name: 'weightsOut', view: output.weights, type: 'u32', access: 'read_write'},
        {name: 'massOut', view: output.achievedMass, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
let valid = state[stateOffset + VALID] != 0u;
if (index < POINT_COUNT) {
  facilityIdsOut[facilityIdsOutOffset + index] =
    select(MISSING_FACILITY, labels[labelsOffset + index], valid);
}
if (index < FACILITY_COUNT) {
  weightsOut[weightsOutOffset + index] =
    select(QUIET_NAN_BITS, weightBits[weightBitsOffset + index], valid);
  var mass = 0u;
  if (valid) { mass = encodeAllocationValue(scaleAllocationMass(readGroupedAllocationMass(index))); }
  massOut[massOutOffset + index] = mass;
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: STATE_WGSL,
      bindings: [
        bind('state', state),
        bind('iterationsOut', output.status.iterationCount, 'read_write'),
        bind('convergedOut', output.status.converged, 'read_write'),
        bind('limitOut', output.status.iterationLimitReached, 'read_write'),
        bind('approximationOut', output.status.approximation, 'read_write'),
        bind('validityOut', output.status.validity, 'read_write'),
        {
          name: 'errorOut',
          view: output.maximumRelativeCapacityError,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: /* wgsl */ `
let valid = state[stateOffset + VALID];
let converged = state[stateOffset + CONVERGED];
iterationsOut[iterationsOutOffset] = state[stateOffset + ITERATION_COUNT];
convergedOut[convergedOutOffset] = converged;
limitOut[limitOutOffset] = u32(valid != 0u && converged == 0u);
approximationOut[approximationOutOffset] = valid;
validityOut[validityOutOffset] = valid;
errorOut[errorOutOffset] =
  select(POSITIVE_INFINITY_BITS, state[stateOffset + MAXIMUM_RELATIVE_ERROR], valid != 0u);
`
    })
  );
  return nodes;
}
