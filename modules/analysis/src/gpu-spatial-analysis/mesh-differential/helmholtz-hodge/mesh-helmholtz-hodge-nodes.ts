// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUJacobiPCG, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {addMeshComponentLabeling} from '../mesh-component-labeling';
import {buildMeshDifferentialNodes, buildMeshDivergenceNode} from '../mesh-differential-nodes';
import {
  getMeshDifferentialEntryCapacity,
  MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES
} from '../mesh-differential-parameters';
import type {GPUMeshHelmholtzHodgeProps} from './gpu-mesh-helmholtz-hodge';
import {
  MESH_HODGE_CLASSIFY_DECLARATIONS_WGSL,
  MESH_HODGE_CLASSIFY_WGSL,
  MESH_HODGE_CODES_WGSL,
  MESH_HODGE_EVIDENCE_WGSL,
  MESH_HODGE_GROUNDED_MATRIX_WGSL,
  MESH_HODGE_INITIALIZE_SOLVE_WGSL,
  MESH_HODGE_PROJECT_DECLARATIONS_WGSL,
  MESH_HODGE_PROJECT_WGSL,
  MESH_HODGE_PUBLISH_DECLARATIONS_WGSL,
  MESH_HODGE_PUBLISH_FACES_WGSL,
  MESH_HODGE_SQUARE_RESIDUAL_WGSL,
  MESH_HODGE_VALIDATE_RIGHT_HAND_SIDE_WGSL
} from './mesh-helmholtz-hodge-kernels';
import {
  MESH_HODGE_MAXIMUM_PCG_TOLERANCE_SQUARED,
  MESH_HODGE_OPERATION,
  MESH_HODGE_RIGHT_HAND_SIDE_NORM_BOUND
} from './mesh-helmholtz-hodge-parameters';

export function buildMeshHelmholtzHodgeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUMeshHelmholtzHodgeProps,
  maximumIterations: number,
  toleranceSquared: number
): readonly GPUCommandNode<Parameters>[] {
  const {positions, triangles, faceVectors, output} = props;
  const vertexCount = positions.length;
  const triangleCount = triangles.length;
  const capacity = getMeshDifferentialEntryCapacity(vertexCount, triangleCount);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const vectors = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'float32x3', triangleCount);
  const kernel = (name: string, options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    createWGSLKernelNode(graph, {...options, id: `${id}-${name}`, operation: MESH_HODGE_OPERATION});

  const laplacian = {
    rowOffsets: words('row-offsets', vertexCount + 1),
    columnIndices: words('column-indices', capacity),
    values: floats('stiffness', capacity)
  };
  const mass = floats('mass', vertexCount);
  const meshStatus = {
    code: words('mesh-code', 1),
    complete: words('mesh-complete', 1),
    invalidCount: words('mesh-invalid-count', 1)
  };
  const nodes: GPUCommandNode<Parameters>[] = [];
  const assembly = buildMeshDifferentialNodes(graph, nodes, `${id}-assembly`, {
    positions,
    triangles,
    output: {laplacian, mass, status: meshStatus}
  });
  const {labels, fixedPoint} = addMeshComponentLabeling(graph, nodes, {
    id,
    operation: MESH_HODGE_OPERATION,
    laplacian,
    fixedPoint: {resourceSuffix: 'component-fixed-point', bindingName: 'fixedPoint'},
    eligibility: {
      binding: getWGSLKernelBinding('meshComplete', meshStatus.complete),
      disableWhen: 'meshComplete[meshCompleteOffset] == 0u'
    },
    accountWorkload: true
  });

  const evidence = words('evidence', 3);
  const inputCode = words('input-code', 1);
  const solveCode = words('solve-code', 1);
  const summary = words('summary', 3);
  const rightHandSide = floats('right-hand-side', vertexCount);
  const solution = floats('solution', vertexCount);
  const groundedValues = floats('grounded-values', capacity);
  const gradientCandidate = vectors('gradient-candidate');
  const residualCandidate = vectors('residual-candidate');
  const residualAdjoint = floats('residual-adjoint', vertexCount);
  const squaredResiduals = floats('squared-residuals', vertexCount);
  const measuredResidualSquared = floats('measured-residual-squared', 1);
  // The exact weak residual at a root is minus the sum at the other vertices in its
  // component. Cauchy–Schwarz bounds the full squared norm by vertexCount times the
  // grounded squared norm. Leave a factor of four before measuring the actual residual.
  const solverToleranceSquared = Math.fround(
    Math.min(toleranceSquared / (4 * vertexCount), MESH_HODGE_MAXIMUM_PCG_TOLERANCE_SQUARED)
  );
  const maximumRightHandSide = MESH_HODGE_RIGHT_HAND_SIDE_NORM_BOUND / Math.sqrt(vertexCount);

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-evidence`,
      operation: MESH_HODGE_OPERATION,
      view: evidence,
      type: 'u32',
      value: '0u'
    }),
    // The integrated adjoint equals -M div(X); division and multiplication by M cancel.
    buildMeshDivergenceNode(graph, {
      id: `${id}-input-adjoint`,
      vertexCount,
      faceElementCount: triangleCount * 9,
      assembly,
      faceVectors,
      result: rightHandSide
    }),
    kernel('validate-right-hand-side', {
      invocationCount: vertexCount,
      bindings: [
        getWGSLKernelBinding('rightHandSide', rightHandSide),
        getWGSLKernelBinding('labels', labels),
        getWGSLKernelBinding('evidence', evidence, 'atomic')
      ],
      declarations:
        MESH_HODGE_EVIDENCE_WGSL +
        IS_FINITE_VALUE_WGSL +
        `const MAXIMUM_RIGHT_HAND_SIDE: f32 = ${getWGSLFloatLiteral(maximumRightHandSide)};\n`,
      body: MESH_HODGE_VALIDATE_RIGHT_HAND_SIDE_WGSL
    }),
    kernel('input-code', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('meshComplete', meshStatus.complete),
        getWGSLKernelBinding('fixedPoint', fixedPoint),
        getWGSLKernelBinding('evidence', evidence),
        getWGSLKernelBinding('inputCode', inputCode, 'read_write')
      ],
      declarations: MESH_HODGE_CODES_WGSL + MESH_HODGE_EVIDENCE_WGSL,
      body: /* wgsl */ `
  var resultCode = SUCCESS;
  if (meshComplete[meshCompleteOffset] == 0u) {
    resultCode = INCOMPLETE_MESH;
  } else if (fixedPoint[fixedPointOffset] == 0u) {
    resultCode = COMPONENT_LIMIT;
  } else if (evidence[evidenceOffset + INVALID_RIGHT_HAND_SIDE] != 0u) {
    resultCode = NONFINITE_RIGHT_HAND_SIDE;
  } else if (evidence[evidenceOffset + RIGHT_HAND_SIDE_OUT_OF_RANGE] != 0u) {
    resultCode = SOLVER_BREAKDOWN;
  }
  inputCode[inputCodeOffset] = resultCode;
`
    }),
    kernel('ground-matrix', {
      invocationCount: capacity,
      bindings: [
        getWGSLKernelBinding('entryRows', assembly.entryRows),
        getWGSLKernelBinding('columns', laplacian.columnIndices),
        getWGSLKernelBinding('stiffness', laplacian.values),
        getWGSLKernelBinding('labels', labels),
        getWGSLKernelBinding('inputCode', inputCode),
        getWGSLKernelBinding('groundedValues', groundedValues, 'read_write')
      ],
      declarations: MESH_HODGE_CODES_WGSL + `const VERTEX_COUNT: u32 = ${vertexCount}u;`,
      body: MESH_HODGE_GROUNDED_MATRIX_WGSL
    }),
    kernel('initialize-solve', {
      invocationCount: vertexCount,
      bindings: [
        getWGSLKernelBinding('labels', labels),
        getWGSLKernelBinding('mass', mass),
        getWGSLKernelBinding('inputCode', inputCode),
        getWGSLKernelBinding('rightHandSide', rightHandSide, 'read_write'),
        getWGSLKernelBinding('solution', solution, 'read_write')
      ],
      declarations: MESH_HODGE_CODES_WGSL,
      body: MESH_HODGE_INITIALIZE_SOLVE_WGSL
    })
  );

  const solver = new GPUJacobiPCG({
    id: `${id}-pcg`,
    rowOffsets: laplacian.rowOffsets,
    columnIndices: laplacian.columnIndices,
    values: groundedValues,
    rhs: rightHandSide,
    solution,
    columns: vertexCount,
    iterations: maximumIterations,
    toleranceSquared: solverToleranceSquared,
    spmvStatistics: {maxNonZerosPerRow: 2 * MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES + 1}
  });
  nodes.push(...solver.getCommandNodes(graph));
  const {
    residualSquared: solverResidualSquared,
    initialResidualSquared,
    breakdown
  } = solver.getResult();

  nodes.push(
    kernel('solve-code', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('inputCode', inputCode),
        getWGSLKernelBinding('solverResidualSquared', solverResidualSquared.view),
        getWGSLKernelBinding('initialResidualSquared', initialResidualSquared.view),
        getWGSLKernelBinding('breakdown', breakdown.view),
        getWGSLKernelBinding('solveCode', solveCode, 'read_write')
      ],
      declarations: MESH_HODGE_CODES_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
  var resultCode = inputCode[inputCodeOffset];
  let recursiveNorm = solverResidualSquared[solverResidualSquaredOffset];
  let startingNorm = initialResidualSquared[initialResidualSquaredOffset];
  if (resultCode == SUCCESS &&
      (breakdown[breakdownOffset] != 0u ||
       !isFiniteValue(recursiveNorm) || recursiveNorm < 0.0 ||
       !isFiniteValue(startingNorm) || startingNorm < 0.0)) {
    resultCode = SOLVER_BREAKDOWN;
  }
  solveCode[solveCodeOffset] = resultCode;
`
    }),
    kernel('project-faces', {
      invocationCount: triangleCount,
      bindings: [
        getWGSLKernelBinding('triangles', triangles),
        getWGSLKernelBinding('geometry', assembly.geometry),
        getWGSLKernelBinding('vertexValues', solution),
        getWGSLKernelBinding('faceVectors', faceVectors),
        getWGSLKernelBinding('solveCode', solveCode),
        getWGSLKernelBinding('gradientCandidate', gradientCandidate, 'read_write'),
        getWGSLKernelBinding('residualCandidate', residualCandidate, 'read_write'),
        getWGSLKernelBinding('evidence', evidence, 'atomic')
      ],
      declarations: MESH_HODGE_PROJECT_DECLARATIONS_WGSL,
      body: MESH_HODGE_PROJECT_WGSL
    }),
    buildMeshDivergenceNode(graph, {
      id: `${id}-residual-adjoint`,
      vertexCount,
      faceElementCount: triangleCount * 9,
      assembly,
      faceVectors: residualCandidate,
      result: residualAdjoint
    }),
    kernel('square-weak-residual', {
      invocationCount: vertexCount,
      bindings: [
        getWGSLKernelBinding('residualAdjoint', residualAdjoint),
        getWGSLKernelBinding('solution', solution),
        getWGSLKernelBinding('squaredResiduals', squaredResiduals, 'read_write'),
        getWGSLKernelBinding('evidence', evidence, 'atomic')
      ],
      declarations: MESH_HODGE_EVIDENCE_WGSL + IS_FINITE_VALUE_WGSL,
      body: MESH_HODGE_SQUARE_RESIDUAL_WGSL
    }),
    ...new GPUReduction({
      id: `${id}-weak-residual-norm`,
      input: squaredResiduals,
      operation: 'sum',
      output: measuredResidualSquared
    }).getCommandNodes(graph),
    kernel('classify', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('solveCode', solveCode),
        getWGSLKernelBinding('evidence', evidence),
        getWGSLKernelBinding('measuredResidualSquared', measuredResidualSquared),
        getWGSLKernelBinding('solverResidualSquared', solverResidualSquared.view),
        getWGSLKernelBinding('summary', summary, 'read_write')
      ],
      declarations:
        MESH_HODGE_CLASSIFY_DECLARATIONS_WGSL +
        `const TOLERANCE_SQUARED: f32 = ${getWGSLFloatLiteral(toleranceSquared)};\n` +
        `const SOLVER_TOLERANCE_SQUARED: f32 = ${getWGSLFloatLiteral(solverToleranceSquared)};\n`,
      body: MESH_HODGE_CLASSIFY_WGSL
    }),
    kernel('publish-potential', {
      invocationCount: vertexCount,
      bindings: [
        getWGSLKernelBinding('solution', solution),
        getWGSLKernelBinding('labels', labels),
        getWGSLKernelBinding('summary', summary),
        getWGSLKernelBinding('potential', output.potential, 'read_write')
      ],
      declarations: MESH_HODGE_PUBLISH_DECLARATIONS_WGSL,
      body: /* wgsl */ `
  let usable = summary[summaryOffset + RESULT_CODE] == SUCCESS;
  let value = select(solution[solutionOffset + index], 0.0, labels[labelsOffset + index] == index);
  potential[potentialOffset + index] = select(getNaN(), value, usable);
`
    }),
    kernel('publish-faces', {
      invocationCount: triangleCount,
      bindings: [
        getWGSLKernelBinding('summary', summary),
        getWGSLKernelBinding('gradientCandidate', gradientCandidate),
        getWGSLKernelBinding('residualCandidate', residualCandidate),
        getWGSLKernelBinding('gradient', output.gradient, 'read_write'),
        getWGSLKernelBinding('residual', output.residual, 'read_write')
      ],
      declarations: MESH_HODGE_PUBLISH_DECLARATIONS_WGSL,
      body: MESH_HODGE_PUBLISH_FACES_WGSL
    }),
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('summary', summary),
        getWGSLKernelBinding('code', output.status.code, 'read_write'),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('converged', output.status.converged, 'read_write'),
        getWGSLKernelBinding(
          'iterationLimitReached',
          output.status.iterationLimitReached,
          'read_write'
        ),
        getWGSLKernelBinding('residualSquared', output.residualSquared, 'read_write')
      ],
      declarations: MESH_HODGE_PUBLISH_DECLARATIONS_WGSL,
      body: /* wgsl */ `
  let resultCode = summary[summaryOffset + RESULT_CODE];
  let reachedTolerance = summary[summaryOffset + RESULT_CONVERGED];
  code[codeOffset] = resultCode;
  complete[completeOffset] = reachedTolerance;
  converged[convergedOffset] = reachedTolerance;
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(resultCode == COMPONENT_LIMIT || (resultCode == SUCCESS && reachedTolerance == 0u));
  residualSquared[residualSquaredOffset] = bitcast<f32>(summary[summaryOffset + RESULT_SQUARED_NORM]);
`
    })
  );
  return nodes;
}
