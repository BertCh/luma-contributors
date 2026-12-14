// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT as PRODUCER_INCOMPLETE,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED as PRODUCER_TRUNCATED
} from '../../analysis-core/contracts/neighborhoods';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatClusteringProps} from './gpu-splat-clustering';
import {
  SPLAT_CLUSTERING_DISTANCE_WGSL,
  SPLAT_CLUSTERING_GEOMETRY_WGSL,
  SPLAT_CLUSTERING_LINK_DISTANCE_WGSL,
  SPLAT_CLUSTERING_ROW_FLAGS
} from './splat-clustering-link-wgsl';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  SPLAT_OVERLAP_COEFFICIENT_WGSL,
  SPLAT_OVERLAP_RESULT_WGSL
} from './splat-overlap-coefficient-wgsl';

const EMPTY_STATUS_NODE_COUNT = 6;
const NODES_PER_ROUND = 4;
// Bounds the published packed scan and reduction hierarchies at 524288 rows each.
const MAXIMUM_REDUCTION_NODES = 4;
const MAXIMUM_SCAN_NODES = 8;

const ROW_FLAGS_WGSL = /* wgsl */ `
const INVALID: u32 = ${SPLAT_CLUSTERING_ROW_FLAGS.invalid}u;
const MASKED: u32 = ${SPLAT_CLUSTERING_ROW_FLAGS.masked}u;
const TRUNCATED: u32 = ${SPLAT_CLUSTERING_ROW_FLAGS.truncated}u;
const INCOMPLETE_NEIGHBORHOOD: u32 = ${SPLAT_CLUSTERING_ROW_FLAGS.incompleteNeighborhood}u;`;
const NOISE_WGSL = 'const NOISE: u32 = 0xffffffffu;';

/** Upper bound for graph nodes, including published primitives. @internal */
export function getSplatClusteringNodeBudget(
  rowCount: number,
  maximumIterations: number,
  denseLabels: boolean
): number {
  if (rowCount === 0) return EMPTY_STATUS_NODE_COUNT;
  return (
    11 + // Includes the optional upload of literal settings.
    maximumIterations * NODES_PER_ROUND +
    3 * MAXIMUM_REDUCTION_NODES +
    (denseLabels ? MAXIMUM_SCAN_NODES : 0)
  );
}

/** Builds the row and slot kernels and the gated propagation rounds. @internal */
export function getSplatClusteringNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  props: GPUSplatClusteringProps,
  literals?: Float32Array
): GPUCommandNode<Parameters>[] {
  const {scene, neighbors, parameters, output} = props;
  const {positions, scales, rotations, opacities, mask} = scene;
  const {indices, counts, capacity, status: neighborStatus} = neighbors;
  const {labels, clusterSizes, denseLabels, rowStatus, status} = output;
  if (rowCount === 0) {
    return Object.entries(status).map(([name, view]) =>
      createFillNode(graph, {
        id: `${id}-empty-${name}`,
        operation: id,
        view,
        type: 'u32',
        value: name === 'converged' ? '1u' : '0u'
      })
    );
  }

  const settings = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    parameters ?? literals!
  );
  const parameterBinding = getWGSLKernelBinding('parameters', settings.parameters);
  const getSetting = (word: number) => `parameters[parametersOffset + ${word}u]`;
  const parent = createTransientView(graph, `${id}-parent`, 'uint32', rowCount);
  const next = createTransientView(graph, `${id}-next`, 'uint32', rowCount);
  const edges = createTransientView(graph, `${id}-edges`, 'uint32', rowCount * capacity);
  const state = createTransientView(graph, `${id}-state`, 'uint32', 2);
  const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', rowCount);
  const incompleteFlags = createTransientView(graph, `${id}-incomplete-flags`, 'uint32', rowCount);
  const sizes = createTransientView(graph, `${id}-label-populations`, 'uint32', rowCount);
  const kept = createTransientView(graph, `${id}-retained-label-flags`, 'uint32', rowCount);
  const positionBinding = getWGSLKernelBinding('positions', positions);
  const scaleBinding = getWGSLKernelBinding('scales', scales);
  const rotationBinding = getWGSLKernelBinding('rotations', rotations);
  const countBinding = getWGSLKernelBinding('neighborCounts', counts);
  const listDeclarations = /* wgsl */ `
    ${NOISE_WGSL}
    // Scene row IDs fit below this bit. A marked row keeps the link and records coefficient loss.
    const UNRESOLVED_EDGE_BIT: u32 = 0x80000000u;
    const UNRESOLVED_EDGE: u32 = 0xfffffffeu;
    const NEIGHBOR_CAPACITY: u32 = ${capacity}u;`;

  const classify = createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation: id,
    invocationCount: rowCount,
    bindings: [
      positionBinding,
      scaleBinding,
      rotationBinding,
      getWGSLKernelBinding('opacities', opacities),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      countBinding,
      ...(neighborStatus ? [getWGSLKernelBinding('neighborStatus', neighborStatus)] : []),
      getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
    ],
    declarations: `${listDeclarations}
      ${ROW_FLAGS_WGSL}
      ${SPLAT_COVARIANCE_WGSL}
      ${getGeometryReaders(true, true, true)}`,
    body: /* wgsl */ `
      var flags = select(0u, TRUNCATED, neighborCounts[neighborCountsOffset + index] > NEIGHBOR_CAPACITY);
      ${
        neighborStatus
          ? /* wgsl */ `
        let producerFlags = neighborStatus[neighborStatusOffset + index];
        flags |= select(0u, TRUNCATED, (producerFlags & ${PRODUCER_TRUNCATED}u) != 0u);
        flags |= select(0u, INCOMPLETE_NEIGHBORHOOD, (producerFlags & ${PRODUCER_INCOMPLETE}u) != 0u);
      `
          : ''
      }
      if (${mask ? 'mask[maskOffset + index] == 0u' : 'false'}) {
        flags |= MASKED;
      } else if (!isSplatRowValid(
        readPosition(index), readScale(index), readRotation(index), opacities[opacitiesOffset + index]
      )) {
        flags |= INVALID;
      }
      rowStatus[rowStatusOffset + index] = flags;`
  });

  const scaleAware = props.distanceMode === 'scale-aware';
  const buildEdges = createWGSLKernelNode(graph, {
    id: `${id}-distance-edges`,
    operation: id,
    invocationCount: rowCount * capacity,
    modules: [fp64arithmetic],
    bindings: [
      positionBinding,
      ...(scaleAware ? [scaleBinding] : []),
      countBinding,
      getWGSLKernelBinding('neighborRows', indices),
      getWGSLKernelBinding('rowStatus', rowStatus),
      parameterBinding,
      getWGSLKernelBinding('edges', edges, 'read_write')
    ],
    declarations: `${listDeclarations}
      ${ROW_FLAGS_WGSL}
      ${SPLAT_COVARIANCE_WGSL}
      ${SPLAT_CLUSTERING_DISTANCE_WGSL}
      ${SPLAT_CLUSTERING_LINK_DISTANCE_WGSL}
      ${getGeometryReaders(true, scaleAware, false)}`,
    body: /* wgsl */ `
      let row = index / NEIGHBOR_CAPACITY;
      let slot = index % NEIGHBOR_CAPACITY;
      edges[edgesOffset + index] = NOISE;
      if (slot >= neighborCounts[neighborCountsOffset + row]) { return; }
      let other = neighborRows[neighborRowsOffset + index];
      if (other >= ${rowCount}u || row == other) { return; }
      if (((rowStatus[rowStatusOffset + row] | rowStatus[rowStatusOffset + other]) &
        (INVALID | MASKED)) != 0u) { return; }
      let firstPosition = readPosition(row);
      let secondPosition = readPosition(other);
      if (${
        scaleAware
          ? `isWithinScaleAwareDistance(firstPosition, secondPosition, readScale(row), readScale(other), ${getSetting(1)})`
          : `isWithinClusteringLinkDistance(firstPosition, secondPosition, ${getSetting(0)})`
      }) {
        edges[edgesOffset + index] = other;
      }`
  });

  const nodes: GPUCommandNode<Parameters>[] = [...settings.nodes, classify, buildEdges];
  const {useOverlap, useColor, useSemanticIds, useNormals, overlaps} = props;
  if (useOverlap || useColor || useSemanticIds || useNormals) {
    const computeOverlap = Boolean(useOverlap && !overlaps);
    const readAxes = computeOverlap || Boolean(useNormals);
    const optionalBindings: WGSLKernelBinding[] = [
      ...(computeOverlap ? [positionBinding] : []),
      ...(readAxes ? [scaleBinding, rotationBinding] : []),
      ...(overlaps ? [getWGSLKernelBinding('overlaps', overlaps)] : [])
    ];
    const colors = useColor ? scene.colors! : undefined;
    const packedColors = colors?.format === 'unorm8x4';
    if (colors) {
      optionalBindings.push({
        name: 'colors',
        view: colors,
        type: packedColors ? 'u32' : 'f32',
        access: 'read'
      });
    }
    if (useSemanticIds) {
      optionalBindings.push(getWGSLKernelBinding('semanticIds', scene.semanticIds!));
    }
    const colorReaders = !colors
      ? ''
      : packedColors
        ? /* wgsl */ `fn readColor(row: u32) -> vec3f { return unpack4x8unorm(colors[colorsOffset + row]).xyz; }`
        : /* wgsl */ `fn readColor(row: u32) -> vec3f {
          let base = colorsOffset + row * 4u;
          return vec3f(colors[base], colors[base + 1u], colors[base + 2u]);
        }`;
    const readCoefficient = !useOverlap
      ? ''
      : overlaps
        ? 'let coefficient = overlaps[overlapsOffset + index];'
        : /* wgsl */ `
        let firstScale = readScale(row);
        let firstRotation = readRotation(row);
        let secondScale = readScale(other);
        let secondRotation = readRotation(other);
        let coefficient = getSplatBhattacharyyaCoefficient(
          readPosition(row) - readPosition(other),
          firstScale, firstRotation, getSplatOverlapAxes(firstScale, firstRotation),
          secondScale, secondRotation, getSplatOverlapAxes(secondScale, secondRotation)
        );
        `;
    const overlapTest = useOverlap
      ? /* wgsl */ `
        if (linked) {
          ${readCoefficient}
          let minimumOverlap = ${getSetting(2)};
          if (isSplatOverlapUnresolved(coefficient)) {
            // The producer's NaN means an unknown nonnegative coefficient. Either sign of
            // zero qualifies it, while infinities supplied by a caller still reject the link.
            let zeroCutoff = (bitcast<u32>(minimumOverlap) & 0x7fffffffu) == 0u;
            let missingCoefficient = (bitcast<u32>(coefficient) & 0x7fffffffu) > 0x7f800000u;
            edges[edgesOffset + index] = select(UNRESOLVED_EDGE, other | UNRESOLVED_EDGE_BIT,
              zeroCutoff && missingCoefficient);
            return;
          }
          linked = coefficient >= minimumOverlap && coefficient <= 1.0;
        }`
      : '';

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-filter-edges`,
        operation: id,
        invocationCount: rowCount * capacity,
        bindings: [
          getWGSLKernelBinding('edges', edges, 'read_write'),
          ...optionalBindings,
          parameterBinding
        ],
        declarations: `${listDeclarations}
        ${SPLAT_COVARIANCE_WGSL}
        ${colors || useNormals ? SPLAT_CLUSTERING_DISTANCE_WGSL : ''}
        ${getGeometryReaders(computeOverlap, readAxes, readAxes)}
        ${computeOverlap ? SPLAT_OVERLAP_COEFFICIENT_WGSL : overlaps ? SPLAT_OVERLAP_RESULT_WGSL : ''}
        ${colorReaders}`,
        body: /* wgsl */ `
        let other = edges[edgesOffset + index];
        if (other == NOISE) { return; }
        let row = index / NEIGHBOR_CAPACITY;
        var linked = true;
        ${useSemanticIds ? 'linked = semanticIds[semanticIdsOffset + row] == semanticIds[semanticIdsOffset + other];' : ''}
        ${colors ? `linked = linked && isWithinDistance(readColor(row) - readColor(other), ${getSetting(3)});` : ''}
        ${
          useNormals
            ? /* wgsl */ `
          let firstNormal = getSplatShortestAxis(readScale(row), readRotation(row));
          let secondNormal = getSplatShortestAxis(readScale(other), readRotation(other));
          let alignedSecond = select(secondNormal, -secondNormal, dot(firstNormal, secondNormal) < 0.0);
          let maximumChord = ${getSetting(4)};
          // sqrt(2) corresponds to 90 degrees and includes every unoriented axis pair.
          linked = linked && (maximumChord >= 1.41421356 ||
            isWithinDistance(firstNormal - alignedSecond, maximumChord));
        `
            : ''
        }
        ${overlapTest}
        if (!linked) { edges[edgesOffset + index] = NOISE; }`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-labels`,
      operation: id,
      // contract-allow: single-invocation: The unresolved-overlap check scans at most the construction-validated GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64 slots.
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('rowStatus', rowStatus),
        ...(useOverlap ? [getWGSLKernelBinding('edges', edges)] : []),
        getWGSLKernelBinding('parent', parent, 'read_write'),
        getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write'),
        getWGSLKernelBinding('incompleteFlags', incompleteFlags, 'read_write')
      ],
      declarations: listDeclarations + ROW_FLAGS_WGSL,
      body: /* wgsl */ `
        let flags = rowStatus[rowStatusOffset + index];
        parent[parentOffset + index] = select(index, NOISE, (flags & (MASKED | INVALID)) != 0u);
        invalidFlags[invalidFlagsOffset + index] = u32((flags & INVALID) != 0u);
        var incomplete = (flags & (TRUNCATED | INCOMPLETE_NEIGHBORHOOD)) != 0u;
        ${
          useOverlap
            ? /* wgsl */ `
              for (var slot = 0u; slot < NEIGHBOR_CAPACITY && !incomplete; slot++) {
                let edge = edges[edgesOffset + index * NEIGHBOR_CAPACITY + slot];
                incomplete = edge != NOISE && (edge & UNRESOLVED_EDGE_BIT) != 0u;
              }`
            : ''
        }
        incompleteFlags[incompleteFlagsOffset + index] = u32(incomplete);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-state`,
      operation: id,
      invocationCount: 1,
      bindings: [getWGSLKernelBinding('state', state, 'read_write')],
      body: /* wgsl */ `
        state[stateOffset] = 1u;
        state[stateOffset + 1u] = 0u;`
    })
  );
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-round-dispatch`,
    operation: id,
    shapes: [[rowCount]]
  });
  for (let round = 0; round < props.maximumIterations!; round++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-arm-${round}`,
        operation: id,
        invocationCount: 1,
        bindings: [getWGSLKernelBinding('state', state, 'read_write'), gate.binding],
        body: /* wgsl */ `
          if (state[stateOffset] == 0u) {
            ${gate.disarmWGSL}
          } else {
            state[stateOffset] = 0u;
            state[stateOffset + 1u]++;
            ${gate.armWGSL}
          }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-jump-${round}`,
        operation: id,
        invocationCount: rowCount,
        ...gate.getGate(0),
        bindings: [
          getWGSLKernelBinding('parent', parent),
          getWGSLKernelBinding('nextParent', next, 'read_write')
        ],
        declarations: NOISE_WGSL,
        body: /* wgsl */ `
          let previous = parent[parentOffset + index];
          var label = previous;
          if (previous != NOISE) { label = parent[parentOffset + previous]; }
          nextParent[nextParentOffset + index] = label;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-propagate-${round}`,
        operation: id,
        ...gate.getGate(0),
        // contract-allow: single-invocation: The retained-neighbor walk uses the construction-validated GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64.
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('edges', edges),
          countBinding,
          getWGSLKernelBinding('parent', parent),
          getWGSLKernelBinding('nextParent', next, 'atomic')
        ],
        declarations: listDeclarations,
        body: /* wgsl */ `
          let sourceLabel = parent[parentOffset + index];
          if (sourceLabel == NOISE) { return; }
          let listed = min(neighborCounts[neighborCountsOffset + index], NEIGHBOR_CAPACITY);
          var smallestLabel = sourceLabel;
          for (var slot = 0u; slot < listed; slot++) {
            let other = edges[edgesOffset + index * NEIGHBOR_CAPACITY + slot] & ~UNRESOLVED_EDGE_BIT;
            if (other >= ${rowCount}u) { continue; }
            let otherLabel = parent[parentOffset + other];
            smallestLabel = min(smallestLabel, otherLabel);
            // Hook the higher label so rows already pointing to that label
            // acquire the merger through the next grandparent jump.
            if (sourceLabel != otherLabel) {
              atomicMin(&nextParent[nextParentOffset + max(sourceLabel, otherLabel)],
                min(sourceLabel, otherLabel));
            }
            atomicMin(&nextParent[nextParentOffset + other], sourceLabel);
          }
          atomicMin(&nextParent[nextParentOffset + index], smallestLabel);`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-commit-${round}`,
        operation: id,
        invocationCount: rowCount,
        ...gate.getGate(0),
        bindings: [
          getWGSLKernelBinding('parent', parent, 'read_write'),
          getWGSLKernelBinding('nextParent', next),
          getWGSLKernelBinding('state', state, 'atomic')
        ],
        body: /* wgsl */ `
          let label = nextParent[nextParentOffset + index];
          if (label != parent[parentOffset + index]) {
            parent[parentOffset + index] = label;
            atomicStore(&state[stateOffset], 1u);
          }`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-iteration-status`,
      operation: id,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write')
      ],
      body: /* wgsl */ `
        let pending = state[stateOffset];
        iterationCount[iterationCountOffset] = state[stateOffset + 1u];
        converged[convergedOffset] = 1u - pending;
        iterationLimitReached[iterationLimitReachedOffset] = pending;`
    }),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: invalidFlags,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      input: incompleteFlags,
      output: status.candidateOverflow,
      operation: 'max'
    }).getCommandNodes(graph),
    createFillNode(graph, {
      id: `${id}-clear-label-populations`,
      operation: id,
      view: sizes,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-members`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('parent', parent),
        getWGSLKernelBinding('sizes', sizes, 'atomic')
      ],
      declarations: NOISE_WGSL,
      body: /* wgsl */ `
        let label = parent[parentOffset + index];
        if (label != NOISE) { atomicAdd(&sizes[sizesOffset + label], 1u); }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-keep-labels`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('sizes', sizes),
        parameterBinding,
        getWGSLKernelBinding('kept', kept, 'read_write')
      ],
      body: /* wgsl */ `
        kept[keptOffset + index] = u32(sizes[sizesOffset + index] >= u32(${getSetting(5)}));`
    }),
    ...new GPUReduction({
      id: `${id}-count-clusters`,
      input: kept,
      output: status.clusterCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  const ranks = denseLabels
    ? createTransientView(graph, `${id}-compact-ranks`, 'uint32', rowCount)
    : undefined;
  if (ranks) {
    nodes.push(
      ...new GPUScan({id: `${id}-rank-labels`, input: kept, output: ranks}).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: id,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('parent', parent),
        getWGSLKernelBinding('sizes', sizes),
        getWGSLKernelBinding('kept', kept),
        getWGSLKernelBinding('labels', labels, 'read_write'),
        getWGSLKernelBinding('clusterSizes', clusterSizes, 'read_write'),
        ...(ranks && denseLabels
          ? [
              getWGSLKernelBinding('ranks', ranks),
              // Keep the shader binding spelling stable for shader hashes.
              getWGSLKernelBinding('compactLabels', denseLabels, 'read_write')
            ]
          : [])
      ],
      declarations: NOISE_WGSL,
      body: /* wgsl */ `
        var label = parent[parentOffset + index];
        var size = 0u;
        ${ranks ? 'var rank = NOISE;' : ''}
        if (label != NOISE && kept[keptOffset + label] != 0u) {
          size = sizes[sizesOffset + label];
          ${ranks ? 'rank = ranks[ranksOffset + label];' : ''}
        } else {
          label = NOISE;
        }
        labels[labelsOffset + index] = label;
        clusterSizes[clusterSizesOffset + index] = size;
        ${ranks ? 'compactLabels[compactLabelsOffset + index] = rank;' : ''}`
    })
  );
  return nodes;
}

function getGeometryReaders(positions: boolean, scales: boolean, rotations: boolean): string {
  const readers = SPLAT_CLUSTERING_GEOMETRY_WGSL;
  return `
    ${positions ? readers.position : ''}
    ${scales ? readers.scale : ''}
    ${rotations ? readers.rotation : ''}`;
}
