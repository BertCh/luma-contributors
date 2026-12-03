// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUJacobiPCG,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {addGPUGraphAlgorithmsConnectedComponents} from '@luma.gl/graph/gpu-graph-algorithms';
import {
  captureGraphCommandNodes,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUMeshDifferentialOperatorsOutput,
  GPUMeshHeatGeodesicOptions,
  GPUMeshHeatGeodesicOutput
} from './gpu-mesh-differential-operators';
import {MESH_FIELD_GRADIENT_WGSL} from './mesh-differential-kernels';
import {
  buildMeshDivergenceNode,
  MESH_ASSEMBLY_STATUS_WGSL,
  MESH_OPERATION,
  type MeshDifferentialAssembly
} from './mesh-differential-nodes';
import {
  MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES,
  MESH_DIFFERENTIAL_MAXIMUM_TIME_STEP,
  MESH_DIFFERENTIAL_MINIMUM_TIME_STEP
} from './mesh-differential-parameters';

const COMPONENT_WORKGROUP_SIZE = 256;
const COMPONENT_PASSES = ['reset', 'hook', 'jump'] as const;
/** Fixed budget for weak topology labeling. The last round supplies a fixed-point check. */
const MESH_COMPONENT_MAXIMUM_ITERATIONS = 32;
/** Report a material undershoot below the source in units of sqrt(timeStep). */
const MESH_GEODESIC_UNDERSHOOT_TOLERANCE = 1e-5;

const HEAT_STATE_WGSL = /* wgsl */ `
const HEAT_CODE: u32 = 0u;
const SOURCE_VERTEX: u32 = 1u;
const SOURCE_COMPONENT: u32 = 2u;
const TIME_STEP: u32 = 3u;
const INVALID_PARAMETERS: u32 = 1u;
const INVALID_SOURCE: u32 = 2u;
const INVALID_MESH: u32 = 3u;
const COMPONENT_LIMIT_REACHED: u32 = 4u;
const HEAT_BREAKDOWN: u32 = 5u;
const POISSON_BREAKDOWN: u32 = 6u;
const DISTANCE_NONFINITE: u32 = 7u;
const HEAT_DIRECTION_UNRESOLVED: u32 = 8u;
const SOURCE_NOT_MINIMUM: u32 = 9u;
`;

const DISTANCE_STATUS_WGSL = /* wgsl */ `
const DISTANCE_CODE: u32 = 0u;
const DISTANCE_CONVERGED: u32 = 1u;
const DISTANCE_ITERATION_LIMIT_REACHED: u32 = 2u;
const DISTANCE_COMPLETE: u32 = 3u;
`;

const DISTANCE_EVIDENCE_WGSL = /* wgsl */ `
const UNRESOLVED_DIRECTION: u32 = 0u;
const NONFINITE_DISTANCE: u32 = 1u;
`;

function buildMeshComponents<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  laplacian: GPUMeshDifferentialOperatorsOutput['laplacian'],
  diagnostics: GraphDataView<'uint32'>,
  vertexCount: number
) {
  const labels = createTransientView(graph, `${id}-labels`, 'uint32', vertexCount);
  const reachedFixedPoint = createTransientView(graph, `${id}-components-converged`, 'uint32', 1);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-component-dispatch`,
    operation: MESH_OPERATION,
    shapes: [
      [1, COMPONENT_WORKGROUP_SIZE],
      [vertexCount, COMPONENT_WORKGROUP_SIZE]
    ]
  });
  const componentId = `${id}-components`;
  const [initialize, ...rounds] = captureGraphCommandNodes(graph, () =>
    addGPUGraphAlgorithmsConnectedComponents(graph, {
      id: componentId,
      offsets: laplacian.rowOffsets,
      neighbors: laplacian.columnIndices,
      output: labels,
      converged: reachedFixedPoint,
      iterations: MESH_COMPONENT_MAXIMUM_ITERATIONS
    })
  );
  validateRequirement(
    id,
    initialize?.id === `${componentId}-initialize` &&
      rounds.length === MESH_COMPONENT_MAXIMUM_ITERATIONS * COMPONENT_PASSES.length,
    'published mesh component labeling must supply one initializer and three passes per round'
  );
  nodes.push(
    initialize,
    createWGSLKernelNode(graph, {
      id: `${id}-arm-components`,
      operation: MESH_OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read'},
        gate.binding
      ],
      declarations: MESH_ASSEMBLY_STATUS_WGSL,
      body: `
  ${gate.armWGSL}
  if (diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] != 0u ||
      diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u) { ${gate.disarmWGSL} }`
    })
  );
  for (let iteration = 0; iteration < MESH_COMPONENT_MAXIMUM_ITERATIONS; iteration++) {
    for (const [pass, name] of COMPONENT_PASSES.entries()) {
      const node = rounds[iteration * COMPONENT_PASSES.length + pass];
      validateRequirement(
        id,
        node?.type === 'compute' &&
          !node.condition &&
          node.id === `${componentId}-iteration-${iteration}-${name}`,
        `published mesh component labeling must supply the ${name} pass in iteration ${iteration}`
      );
      const {condition, extraResources} = gate.getGate(pass === 0 ? 0 : 1);
      nodes.push({...node, condition, resources: [...(node.resources ?? []), ...extraResources]});
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-stop-components-${iteration}`,
        operation: MESH_OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'reachedFixedPoint', view: reachedFixedPoint, type: 'u32', access: 'read'},
          gate.binding
        ],
        body: `if (reachedFixedPoint[reachedFixedPointOffset] != 0u) { ${gate.disarmWGSL} }`
      })
    );
  }
  return {labels, reachedFixedPoint};
}

/** @internal Execute a backward Euler solve, normalized heat gradients and grounded Poisson. */
export function buildMeshHeatGeodesicNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  props: {
    id: string;
    assembly: MeshDifferentialAssembly;
    triangles: GraphDataView<'uint32x3'>;
    laplacian: GPUMeshDifferentialOperatorsOutput['laplacian'];
    mass: GraphDataView<'float32'>;
    options: GPUMeshHeatGeodesicOptions;
    output: GPUMeshHeatGeodesicOutput;
    maximumIterations: number;
    toleranceSquared: number;
  }
): void {
  const {
    id,
    assembly,
    triangles,
    laplacian,
    mass,
    options,
    output,
    maximumIterations,
    toleranceSquared
  } = props;
  const vertexCount = mass.length;
  const entryCapacity = laplacian.values.length;
  const {labels, reachedFixedPoint} = buildMeshComponents(
    graph,
    nodes,
    id,
    laplacian,
    assembly.diagnostics,
    vertexCount
  );
  const buildFloatView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const heatState = createTransientView(graph, `${id}-heat-state`, 'uint32', 4);
  const distanceStatus = createTransientView(graph, `${id}-distance-status`, 'uint32', 4);
  const distanceEvidence = createTransientView(graph, `${id}-distance-evidence`, 'uint32', 2);
  const heatMatrix = buildFloatView('heat-matrix', entryCapacity);
  const poissonMatrix = buildFloatView('poisson-matrix', entryCapacity);
  const heatRightHandSide = buildFloatView('heat-right-hand-side', vertexCount);
  const poissonRightHandSide = buildFloatView('poisson-right-hand-side', vertexCount);
  const heatSolution = buildFloatView('heat-solution', vertexCount);
  const poissonSolution = buildFloatView('poisson-solution', vertexCount);
  const gaugeCandidates = buildFloatView('gauge-candidates', vertexCount);
  const minimumPotential = buildFloatView('minimum-potential', 1);
  const heatDirections = createTransientView(
    graph,
    `${id}-heat-directions`,
    'float32x3',
    triangles.length
  );

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-check-heat-parameters`,
      operation: MESH_OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'parameters', view: options.parameters, type: 'f32', access: 'read'},
        {name: 'mass', view: mass, type: 'f32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {name: 'reachedFixedPoint', view: reachedFixedPoint, type: 'u32', access: 'read'},
        {name: 'diagnostics', view: assembly.diagnostics, type: 'u32', access: 'read'},
        {name: 'heatState', view: heatState, type: 'u32', access: 'read_write'}
      ],
      declarations: IS_FINITE_VALUE_WGSL + MESH_ASSEMBLY_STATUS_WGSL + HEAT_STATE_WGSL,
      body: /* wgsl */ `
  let source = parameters[parametersOffset];
  let timeStep = parameters[parametersOffset + 1u];
  var resultCode = 0u;
  var sourceVertex = 0u;
  var component = 0xffffffffu;
  if (!isFiniteValue(source) || source < 0.0 || source >= ${vertexCount}.0 ||
      floor(source) != source || !isFiniteValue(timeStep) ||
      timeStep < ${getWGSLFloatLiteral(MESH_DIFFERENTIAL_MINIMUM_TIME_STEP)} ||
      timeStep > ${getWGSLFloatLiteral(MESH_DIFFERENTIAL_MAXIMUM_TIME_STEP)}) {
    resultCode = INVALID_PARAMETERS;
  } else if (diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] != 0u ||
             diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u) {
    resultCode = INVALID_MESH;
  } else if (reachedFixedPoint[reachedFixedPointOffset] == 0u) {
    resultCode = COMPONENT_LIMIT_REACHED;
  } else {
    sourceVertex = u32(source);
    component = labels[labelsOffset + sourceVertex];
    if (mass[massOffset + sourceVertex] <= 0.0) { resultCode = INVALID_SOURCE; }
  }
  heatState[heatStateOffset + HEAT_CODE] = resultCode;
  heatState[heatStateOffset + SOURCE_VERTEX] = sourceVertex;
  heatState[heatStateOffset + SOURCE_COMPONENT] = component;
  heatState[heatStateOffset + TIME_STEP] = bitcast<u32>(timeStep);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-heat-matrices`,
      operation: MESH_OPERATION,
      invocationCount: entryCapacity,
      bindings: [
        {name: 'entryRows', view: assembly.entryRows, type: 'u32', access: 'read'},
        {name: 'columns', view: laplacian.columnIndices, type: 'u32', access: 'read'},
        {name: 'stiffness', view: laplacian.values, type: 'f32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {name: 'mass', view: mass, type: 'f32', access: 'read'},
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'heatMatrix', view: heatMatrix, type: 'f32', access: 'read_write'},
        {name: 'poissonMatrix', view: poissonMatrix, type: 'f32', access: 'read_write'}
      ],
      declarations: HEAT_STATE_WGSL,
      body: /* wgsl */ `
  let row = entryRows[entryRowsOffset + index];
  let column = columns[columnsOffset + index];
  var heatValue = 0.0;
  var poissonValue = 0.0;
  if (row < ${vertexCount}u) {
    let diagonal = row == column;
    heatValue = select(0.0, 1.0, diagonal);
    poissonValue = heatValue;
    if (heatState[heatStateOffset + HEAT_CODE] == 0u &&
        labels[labelsOffset + row] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
      let source = heatState[heatStateOffset + SOURCE_VERTEX];
      let cotangent = stiffness[stiffnessOffset + index];
      let timeStep = bitcast<f32>(heatState[heatStateOffset + TIME_STEP]);
      heatValue = cotangent;
      if (diagonal) { heatValue += mass[massOffset + row] / timeStep; }
      // Ground both the source row and column; the source diagonal becomes one.
      if (row != source && column != source) { poissonValue = cotangent; }
    }
  }
  heatMatrix[heatMatrixOffset + index] = heatValue;
  poissonMatrix[poissonMatrixOffset + index] = poissonValue;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-solves`,
      operation: MESH_OPERATION,
      invocationCount: vertexCount,
      bindings: [
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'heatRightHandSide', view: heatRightHandSide, type: 'f32', access: 'read_write'},
        {name: 'heatSolution', view: heatSolution, type: 'f32', access: 'read_write'},
        {name: 'poissonSolution', view: poissonSolution, type: 'f32', access: 'read_write'}
      ],
      declarations: HEAT_STATE_WGSL,
      body: /* wgsl */ `
  let source = index == heatState[heatStateOffset + SOURCE_VERTEX];
  heatRightHandSide[heatRightHandSideOffset + index] =
    select(0.0, 1.0, source && heatState[heatStateOffset + HEAT_CODE] == 0u);
  heatSolution[heatSolutionOffset + index] = 0.0;
  poissonSolution[poissonSolutionOffset + index] = 0.0;`
    })
  );

  const solve = (
    name: string,
    values: GraphDataView<'float32'>,
    rightHandSide: GraphDataView<'float32'>,
    solution: GraphDataView<'float32'>
  ) => {
    const solver = new GPUJacobiPCG({
      id: `${id}-${name}`,
      rowOffsets: laplacian.rowOffsets,
      columnIndices: laplacian.columnIndices,
      values,
      rhs: rightHandSide,
      solution,
      columns: vertexCount,
      iterations: maximumIterations,
      toleranceSquared,
      spmvStatistics: {maxNonZerosPerRow: 2 * MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES + 1}
    });
    nodes.push(...solver.getCommandNodes(graph));
    return solver.getResult();
  };
  const heat = solve('heat-pcg', heatMatrix, heatRightHandSide, heatSolution);

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-distance-evidence`,
      operation: MESH_OPERATION,
      view: distanceEvidence,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-negative-unit-gradient`,
      operation: MESH_OPERATION,
      invocationCount: triangles.length,
      bindings: [
        {name: 'triangles', view: triangles, type: 'u32', access: 'read'},
        {name: 'geometry', view: assembly.geometry, type: 'f32', access: 'read'},
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {name: 'vertexValues', view: heatSolution, type: 'f32', access: 'read'},
        {name: 'directions', view: heatDirections, type: 'f32', access: 'read_write'},
        {
          name: 'distanceEvidence',
          view: distanceEvidence,
          type: 'atomic<u32>',
          access: 'read_write'
        }
      ],
      declarations: HEAT_STATE_WGSL + DISTANCE_EVIDENCE_WGSL + MESH_FIELD_GRADIENT_WGSL,
      body: /* wgsl */ `
  var direction = vec3f(0.0);
  if (heatState[heatStateOffset + HEAT_CODE] == 0u && readArea(index) > 0.0) {
    let firstVertex = readTriangle(index).x;
    if (labels[labelsOffset + firstVertex] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
      let gradientValue = getGradient(index);
      var resolved = false;
      if (finiteVector(gradientValue)) {
        let scale = maximumComponentMagnitude(gradientValue);
        if (scale > 0.0) {
          let scaled = gradientValue / scale;
          let unitDirection = -scaled / length(scaled);
          resolved = finiteVector(unitDirection);
          if (resolved) { direction = unitDirection; }
        }
      }
      // The residual can pass before heat reaches a face. Keep the last estimate, but every
      // retained face in the source component needs a direction for completeness.
      if (!resolved) {
        atomicStore(&distanceEvidence[distanceEvidenceOffset + UNRESOLVED_DIRECTION], 1u);
      }
    }
  }
  let first = directionsOffset + 3u * index;
  directions[first] = direction.x;
  directions[first + 1u] = direction.y;
  directions[first + 2u] = direction.z;`
    }),
    buildMeshDivergenceNode(graph, {
      id: `${id}-integrated-heat-adjoint`,
      vertexCount,
      faceElementCount: triangles.length * 9,
      assembly,
      faceVectors: heatDirections,
      result: poissonRightHandSide
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-ground-poisson-right-hand-side`,
      operation: MESH_OPERATION,
      invocationCount: vertexCount,
      bindings: [
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {
          name: 'poissonRightHandSide',
          view: poissonRightHandSide,
          type: 'f32',
          access: 'read_write'
        }
      ],
      declarations: HEAT_STATE_WGSL,
      body: /* wgsl */ `
  let slot = poissonRightHandSideOffset + index;
  if (heatState[heatStateOffset + HEAT_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT] &&
      index != heatState[heatStateOffset + SOURCE_VERTEX]) {
    // Solve for distance in units of sqrt(timeStep), including in the residual criterion.
    poissonRightHandSide[slot] =
      poissonRightHandSide[slot] / sqrt(bitcast<f32>(heatState[heatStateOffset + TIME_STEP]));
  } else {
    poissonRightHandSide[slot] = 0.0;
  }`
    })
  );
  const poisson = solve('poisson-pcg', poissonMatrix, poissonRightHandSide, poissonSolution);

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-check-heat-solves`,
      operation: MESH_OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'diagnostics', view: assembly.diagnostics, type: 'u32', access: 'read'},
        {name: 'heatResidual', view: heat.residualSquared.view, type: 'f32', access: 'read'},
        {name: 'heatBreakdown', view: heat.breakdown.view, type: 'u32', access: 'read'},
        {name: 'poissonResidual', view: poisson.residualSquared.view, type: 'f32', access: 'read'},
        {name: 'poissonBreakdown', view: poisson.breakdown.view, type: 'u32', access: 'read'},
        {name: 'distanceStatus', view: distanceStatus, type: 'u32', access: 'read_write'}
      ],
      declarations:
        HEAT_STATE_WGSL + DISTANCE_STATUS_WGSL + MESH_ASSEMBLY_STATUS_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  let heatError = heatResidual[heatResidualOffset];
  let poissonError = poissonResidual[poissonResidualOffset];
  var resultCode = heatState[heatStateOffset + HEAT_CODE];
  if (resultCode == 0u) {
    if (heatBreakdown[heatBreakdownOffset] != 0u || !isFiniteValue(heatError) || heatError < 0.0) {
      resultCode = HEAT_BREAKDOWN;
    } else if (poissonBreakdown[poissonBreakdownOffset] != 0u ||
               !isFiniteValue(poissonError) || poissonError < 0.0) {
      resultCode = POISSON_BREAKDOWN;
    }
  }
  let toleranceSquared = ${getWGSLFloatLiteral(toleranceSquared)};
  let converged = resultCode == 0u && heatError <= toleranceSquared && poissonError <= toleranceSquared;
  let limited = resultCode == COMPONENT_LIMIT_REACHED || (resultCode == 0u && !converged);
  distanceStatus[distanceStatusOffset + DISTANCE_CODE] = resultCode;
  distanceStatus[distanceStatusOffset + DISTANCE_CONVERGED] = u32(converged);
  distanceStatus[distanceStatusOffset + DISTANCE_ITERATION_LIMIT_REACHED] = u32(limited);
  distanceStatus[distanceStatusOffset + DISTANCE_COMPLETE] =
    u32(converged && diagnostics[diagnosticsOffset + INVALID_TRIANGLES] == 0u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-gauge-candidates`,
      operation: MESH_OPERATION,
      invocationCount: vertexCount,
      bindings: [
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'distanceStatus', view: distanceStatus, type: 'u32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {name: 'solution', view: poissonSolution, type: 'f32', access: 'read'},
        {name: 'gaugeCandidates', view: gaugeCandidates, type: 'f32', access: 'read_write'}
      ],
      declarations: HEAT_STATE_WGSL + DISTANCE_STATUS_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  // Zero is the grounded potential at the source and a neutral candidate for inactive rows.
  var candidate = 0.0;
  if (distanceStatus[distanceStatusOffset + DISTANCE_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT] &&
      index != heatState[heatStateOffset + SOURCE_VERTEX]) {
    let potential = solution[solutionOffset + index];
    if (isFiniteValue(potential)) { candidate = min(0.0, potential); }
  }
  gaugeCandidates[gaugeCandidatesOffset + index] = candidate;`
    }),
    ...new GPUReduction({
      id: `${id}-minimum-potential`,
      input: gaugeCandidates,
      operation: 'min',
      output: minimumPotential
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-write-distances`,
      operation: MESH_OPERATION,
      invocationCount: vertexCount,
      bindings: [
        {name: 'heatState', view: heatState, type: 'u32', access: 'read'},
        {name: 'distanceStatus', view: distanceStatus, type: 'u32', access: 'read'},
        {name: 'labels', view: labels, type: 'u32', access: 'read'},
        {name: 'solution', view: poissonSolution, type: 'f32', access: 'read'},
        {name: 'minimumPotential', view: minimumPotential, type: 'f32', access: 'read'},
        {name: 'distance', view: output.distance, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {
          name: 'distanceEvidence',
          view: distanceEvidence,
          type: 'atomic<u32>',
          access: 'read_write'
        }
      ],
      declarations:
        HEAT_STATE_WGSL +
        DISTANCE_STATUS_WGSL +
        DISTANCE_EVIDENCE_WGSL +
        IS_FINITE_VALUE_WGSL +
        GET_NAN_WGSL,
      body: /* wgsl */ `
  var value = getNaN();
  var usable = false;
  if (distanceStatus[distanceStatusOffset + DISTANCE_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
    let lengthScale = sqrt(bitcast<f32>(heatState[heatStateOffset + TIME_STEP]));
    let potential = select(
      solution[solutionOffset + index], 0.0, index == heatState[heatStateOffset + SOURCE_VERTEX]
    );
    let shifted = (potential - minimumPotential[minimumPotentialOffset]) * lengthScale;
    usable = isFiniteValue(shifted);
    if (usable) {
      value = shifted;
    } else {
      atomicStore(&distanceEvidence[distanceEvidenceOffset + NONFINITE_DISTANCE], 1u);
    }
  }
  distance[distanceOffset + index] = value;
  validity[validityOffset + index] = u32(usable);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-geodesic-status`,
      operation: MESH_OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'distanceStatus', view: distanceStatus, type: 'u32', access: 'read'},
        {name: 'distanceEvidence', view: distanceEvidence, type: 'u32', access: 'read'},
        {name: 'minimumPotential', view: minimumPotential, type: 'f32', access: 'read'},
        {name: 'code', view: output.status.code, type: 'u32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {name: 'converged', view: output.status.converged, type: 'u32', access: 'read_write'},
        {
          name: 'iterationLimitReached',
          view: output.status.iterationLimitReached,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      declarations: HEAT_STATE_WGSL + DISTANCE_STATUS_WGSL + DISTANCE_EVIDENCE_WGSL,
      body: /* wgsl */ `
  let resultCode = distanceStatus[distanceStatusOffset + DISTANCE_CODE];
  let finite = distanceEvidence[distanceEvidenceOffset + NONFINITE_DISTANCE] == 0u;
  let resolved = distanceEvidence[distanceEvidenceOffset + UNRESOLVED_DIRECTION] == 0u;
  let undershoot = minimumPotential[minimumPotentialOffset] <
    -${getWGSLFloatLiteral(MESH_GEODESIC_UNDERSHOOT_TOLERANCE)};
  var publishedCode = resultCode;
  if (resultCode == 0u) {
    if (!finite) { publishedCode = DISTANCE_NONFINITE; }
    else if (!resolved) { publishedCode = HEAT_DIRECTION_UNRESOLVED; }
    else if (undershoot) { publishedCode = SOURCE_NOT_MINIMUM; }
  }
  code[codeOffset] = publishedCode;
  complete[completeOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_COMPLETE], publishedCode == 0u);
  converged[convergedOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_CONVERGED], finite && resolved);
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_ITERATION_LIMIT_REACHED], finite);
  approximation[approximationOffset] = u32(resultCode == 0u);`
    })
  );
}
