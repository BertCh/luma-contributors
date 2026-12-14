// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatVoxelGrid} from '../operations/splat-voxel-grid';
import type {
  GPUSplatMeasurementDistanceOutput,
  GPUSplatMeasurementQueries
} from './gpu-splat-measurement';
import {
  getSplatMeasurementTraversalWGSL,
  SPLAT_MEASUREMENT_GEOMETRY_WGSL,
  SPLAT_MEASUREMENT_OUTCOME_WGSL
} from './splat-measurement-kernels';
import type {MeasurementMesh} from './splat-measurement-nodes';
import {
  MEASUREMENT_INVALID_WORD,
  MEASUREMENT_UNRESOLVED_WORD,
  SPLAT_MEASUREMENT_LOCAL_COORDINATES_WGSL,
  SPLAT_MEASUREMENT_OPERATION
} from './splat-measurement-parameters';

type MeasurementHierarchy = {
  positions: GraphDataView<'float32x3'>;
  leafCapacity: number;
  nodeMinima: GraphDataView<'float32x3'>;
  nodeMaxima: GraphDataView<'float32x3'>;
  nodeChildren: GraphDataView<'uint32x2'>;
  leafIds: GraphDataView<'uint32'>;
};

type MeasurementRoute = {
  length: number;
  output: GPUSplatMeasurementDistanceOutput;
} & (
  | {kind: 'geometry'; queries: GPUSplatMeasurementQueries}
  | {
      kind: 'field';
      dimensions: GPUSplatVoxelGrid['dimensions'];
      density: GraphDataView<'float32'>;
      parameters: GraphDataView<'float32'>;
    }
  | {kind: 'comparison'; mesh: MeasurementMesh}
);

export function addSplatMeasurementDistanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  hierarchy: MeasurementHierarchy,
  visitLimit: number,
  diagnostics: GraphDataView<'uint32'>,
  route: MeasurementRoute
): void {
  const outcomes = createTransientView(graph, `${id}-outcomes`, 'uint32', route.length);
  const unresolved = createTransientView(graph, `${id}-unresolved-flags`, 'uint32', route.length);
  const unresolvedCount = createTransientView(graph, `${id}-unresolved-count`, 'uint32', 1);
  const invalid =
    route.kind === 'geometry'
      ? createTransientView(graph, `${id}-invalid-flags`, 'uint32', route.length)
      : undefined;
  const invalidCount = invalid
    ? createTransientView(graph, `${id}-invalid-count`, 'uint32', 1)
    : undefined;

  const query = getQueryProgram(route);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-nearest`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: route.length,
      bindings: [
        getWGSLKernelBinding('positions', hierarchy.positions),
        getWGSLKernelBinding('nodeMinima', hierarchy.nodeMinima),
        getWGSLKernelBinding('nodeMaxima', hierarchy.nodeMaxima),
        getWGSLKernelBinding('nodeChildren', hierarchy.nodeChildren),
        getWGSLKernelBinding('leafIds', hierarchy.leafIds),
        ...query.bindings,
        getWGSLKernelBinding('outcomes', outcomes, 'read_write')
      ],
      declarations:
        SPLAT_MEASUREMENT_GEOMETRY_WGSL +
        SPLAT_MEASUREMENT_LOCAL_COORDINATES_WGSL +
        getSplatMeasurementTraversalWGSL(hierarchy.leafCapacity, visitLimit, query.kind),
      body:
        query.body +
        /* wgsl */ `
      outcomes[outcomesOffset + index] = measureNearestTriangle(primitive);
    `
    })
  );

  const isComparison = route.kind === 'comparison';
  const {distance, validity} = route.output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-outcome-flags`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: route.length,
      bindings: [
        getWGSLKernelBinding('outcomes', outcomes),
        getWGSLKernelBinding('unresolved', unresolved, 'read_write'),
        ...(invalid ? [getWGSLKernelBinding('invalid', invalid, 'read_write')] : []),
        ...(!isComparison
          ? [
              getWGSLKernelBinding('distanceOut', distance, 'read_write'),
              getWGSLKernelBinding('validityOut', validity, 'read_write')
            ]
          : []),
        ...(route.kind === 'field'
          ? [
              getWGSLKernelBinding('density', route.density),
              getWGSLKernelBinding('parameters', route.parameters)
            ]
          : [])
      ],
      declarations: SPLAT_MEASUREMENT_OUTCOME_WGSL,
      body: /* wgsl */ `
        let outcome = outcomes[outcomesOffset + index];
        unresolved[unresolvedOffset + index] = select(0u, 1u, outcome == MEASUREMENT_UNRESOLVED);
        ${invalid ? 'invalid[invalidOffset + index] = select(0u, 1u, outcome == MEASUREMENT_INVALID_QUERY);' : ''}
        ${
          !isComparison
            ? /* wgsl */ `
          let valid = outcome < MEASUREMENT_NO_SURFACE;
          ${
            route.kind === 'field'
              ? /* wgsl */ `
            let inside = density[densityOffset + index] >= parameters[parametersOffset + 4u];
            let distance = outcome | select(0u, 0x80000000u, inside && outcome != 0u);
          `
              : 'let distance = outcome;'
          }
          distanceOut[distanceOutOffset + index] = bitcast<f32>(select(MEASUREMENT_MISSING, distance, valid));
          validityOut[validityOutOffset + index] = select(0u, 1u, valid);
        `
            : ''
        }
      `
    }),
    ...new GPUReduction({
      id: `${id}-sum-unresolved`,
      input: unresolved,
      output: unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  if (invalid && invalidCount) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-sum-invalid`,
        input: invalid,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }

  const minimum = isComparison
    ? createTransientView(graph, `${id}-minimum`, 'uint32', 1)
    : undefined;
  if (minimum) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-minimum-distance`,
        input: outcomes,
        output: minimum,
        operation: 'min'
      }).getCommandNodes(graph)
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: SPLAT_MEASUREMENT_OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
        getWGSLKernelBinding('unresolvedCount', unresolvedCount),
        ...(invalidCount ? [getWGSLKernelBinding('invalidCount', invalidCount)] : []),
        ...(minimum
          ? [
              getWGSLKernelBinding('minimum', minimum),
              getWGSLKernelBinding('distanceOut', distance, 'read_write'),
              getWGSLKernelBinding('validityOut', validity, 'read_write')
            ]
          : [])
      ],
      declarations: SPLAT_MEASUREMENT_OUTCOME_WGSL,
      body: /* wgsl */ `
      let unresolved = unresolvedCount[unresolvedCountOffset];
      diagnostics[diagnosticsOffset + ${MEASUREMENT_UNRESOLVED_WORD}u] += unresolved;
      ${invalidCount ? `diagnostics[diagnosticsOffset + ${MEASUREMENT_INVALID_WORD}u] += invalidCount[invalidCountOffset];` : ''}
      ${
        minimum
          ? /* wgsl */ `
        let best = minimum[minimumOffset];
        let valid = best == 0u || (unresolved == 0u && best < MEASUREMENT_NO_SURFACE);
        distanceOut[distanceOutOffset] = bitcast<f32>(select(MEASUREMENT_MISSING, best, valid));
        validityOut[validityOutOffset] = select(0u, 1u, valid);
      `
          : ''
      }
    `
    })
  );
}

function getQueryProgram(route: MeasurementRoute): {
  kind: GPUSplatMeasurementQueries['kind'] | 'triangle';
  bindings: WGSLKernelBinding[];
  body: string;
} {
  if (route.kind === 'comparison') {
    return {
      kind: 'triangle',
      bindings: [
        getWGSLKernelBinding('primaryPositions', route.mesh.positions),
        getWGSLKernelBinding('primaryCount', route.mesh.count)
      ],
      body: /* wgsl */ `
        if (index >= primaryCount[primaryCountOffset]) {
          outcomes[outcomesOffset + index] = MEASUREMENT_NO_SURFACE;
          return;
        }
        let base = primaryPositionsOffset + 9u * index;
        let primitive = MeasurementTriangle(
          vec3f(primaryPositions[base], primaryPositions[base + 1u], primaryPositions[base + 2u]),
          vec3f(primaryPositions[base + 3u], primaryPositions[base + 4u], primaryPositions[base + 5u]),
          vec3f(primaryPositions[base + 6u], primaryPositions[base + 7u], primaryPositions[base + 8u])
        );
      `
    };
  }
  if (route.kind === 'field') {
    const [columns, rows] = route.dimensions;
    return {
      kind: 'point',
      bindings: [getWGSLKernelBinding('parameters', route.parameters)],
      body: /* wgsl */ `
        let column = index % ${columns}u;
        let row = (index / ${columns}u) % ${rows}u;
        let layer = index / ${columns * rows}u;
        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let cellSize = parameters[parametersOffset + 3u];
        let position = fma(vec3f(vec3u(column, row, layer)) + vec3f(0.5), vec3f(cellSize), origin);
        let primitive = MeasurementTriangle(position, position, position);
      `
    };
  }

  const {queries} = route;
  const first =
    queries.kind === 'point'
      ? queries.positions
      : queries.kind === 'segment'
        ? queries.starts
        : queries.origins;
  const second =
    queries.kind === 'segment'
      ? queries.ends
      : queries.kind === 'plane'
        ? queries.normals
        : undefined;
  const invalidSecond =
    queries.kind === 'plane'
      ? `!isFiniteValue(second.x) || !isFiniteValue(second.y) || !isFiniteValue(second.z) ||
        measurementMaxComponent(second) < 0x1p-126f`
      : '!isMeasurementPosition(second)';
  return {
    kind: queries.kind,
    bindings: [
      getWGSLKernelBinding('queryFirst', first),
      ...(second ? [getWGSLKernelBinding('querySecond', second)] : [])
    ],
    body: /* wgsl */ `
      let firstBase = queryFirstOffset + 3u * index;
      let first = vec3f(queryFirst[firstBase], queryFirst[firstBase + 1u], queryFirst[firstBase + 2u]);
      if (!isMeasurementPosition(first)) {
        outcomes[outcomesOffset + index] = MEASUREMENT_INVALID_QUERY;
        return;
      }
      ${
        second
          ? /* wgsl */ `
        let secondBase = querySecondOffset + 3u * index;
        let second = vec3f(querySecond[secondBase], querySecond[secondBase + 1u], querySecond[secondBase + 2u]);
        if (${invalidSecond}) {
          outcomes[outcomesOffset + index] = MEASUREMENT_INVALID_QUERY;
          return;
        }
        let primitive = MeasurementTriangle(first, second, first);
      `
          : 'let primitive = MeasurementTriangle(first, first, first);'
      }
    `
  };
}
