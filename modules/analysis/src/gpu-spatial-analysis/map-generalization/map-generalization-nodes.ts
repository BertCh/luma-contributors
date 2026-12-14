// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUConvexStraightSkeleton} from '../geometry-refinement/gpu-convex-straight-skeleton';
import {
  GPUGroupConvexHull,
  validateGroupConvexHullScratch
} from '../group-geometry/gpu-group-convex-hull';
import {getReadPointWGSL} from '../shared/spatial-wgsl-point-helpers';
import type {GPUMapGeneralizationProps} from './gpu-map-generalization';
import {getMapGeneralizationComponents} from './map-generalization-components';
import {
  ASSIGN_GRID_PRIORITY_WGSL,
  CLASSIFY_RINGS_WGSL,
  COLLAPSE_SEGMENT_ORDER_WGSL,
  GEOMETRY_CONSTANTS,
  GRID_PRIORITY_WGSL,
  PROPOSED_GEOMETRY_WGSL,
  SELECT_COLLAPSE_SEGMENT_WGSL,
  SELECT_GRID_FEATURES_WGSL,
  SETTINGS_WGSL,
  SOURCE_GEOMETRY_WGSL,
  getFootprintPredicatesWGSL
} from './map-generalization-kernels';
import {MAXIMUM_MAP_GENERALIZATION_RING_VERTICES} from './map-generalization-parameters';

// At most two births per vertex over all convex edge events, including a terminal ridge.
const SEGMENT_CAPACITY = 2 * MAXIMUM_MAP_GENERALIZATION_RING_VERTICES;

const read = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
  name,
  view,
  type,
  access: 'read'
});
const write = (
  name: string,
  view: GraphDataView,
  type: 'u32' | 'f32' | 'atomic<u32>'
): WGSLKernelBinding => ({name, view, type, access: 'read_write'});

export function getMapGeneralizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  spatialContext: GPUSpatialContext,
  props: Readonly<GPUMapGeneralizationProps>
): GPUCommandNode<Parameters>[] {
  const {mode, positions, ringOffsets, parameters, output} = props;
  const featureCount = ringOffsets.length - 1;
  const vertexCount = positions.length;
  const maximumScratchByteLength = Math.max(
    16 * featureCount,
    mode === 'collapse' ? 16 * featureCount * SEGMENT_CAPACITY : 0,
    mode === 'aggregation' ? Math.max(8 * vertexCount, 4 * featureCount ** 2) : 0
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'map generalization scratch',
    maximumScratchByteLength,
    'reduce the number of features or vertices'
  );
  if (mode === 'aggregation') {
    validateGroupConvexHullScratch(graph.device, id, vertexCount, featureCount, 0, false);
  }

  const scratch = <Format extends 'uint32' | 'uint32x2' | 'uint32x4' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const kernel = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${variant}`,
      operation: 'GPUMapGeneralization',
      variant,
      workgroupSize: 64,
      ...options,
      declarations: `const FEATURE_COUNT = ${featureCount}u;
const VERTEX_COUNT = ${vertexCount}u;
${GEOMETRY_CONSTANTS}
${options.declarations ?? ''}`
    });

  const ringRanges = scratch('ring-ranges', 'uint32x2', featureCount);
  const measures = scratch('measures', 'float32x4', featureCount);
  // [all inputs and settings usable, invalid source count, offset table usable].
  const frame = scratch('frame', 'uint32', 3);
  const decisions = scratch('decisions', 'uint32', featureCount);
  const originalRead = read('positions', positions, 'f32');
  const offsetsRead = read('ringOffsets', ringOffsets, 'u32');
  const parameterRead = read('parameters', parameters, 'f32');
  const rangesRead = read('ringRanges', ringRanges, 'u32');
  const measuresRead = read('measures', measures, 'f32');
  const frameRead = read('frame', frame, 'u32');
  const nodes: GPUCommandNode<Parameters>[] = [
    kernel('classify-rings', {
      invocationCount: featureCount,
      bindings: [
        originalRead,
        offsetsRead,
        write('ringRanges', ringRanges, 'u32'),
        write('measures', measures, 'f32')
      ],
      declarations: `${getReadPointWGSL('readOriginal', 'positions')}
${IS_FINITE_FLOAT_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}`,
      body: CLASSIFY_RINGS_WGSL
    }),
    kernel('validate-frame', {
      // contract-allow: single-invocation — reference-tier offset and validity walk, MAXIMUM_MAP_GENERALIZATION_FEATURES = 32.
      invocationCount: 1,
      bindings: [offsetsRead, rangesRead, parameterRead, write('frame', frame, 'u32')],
      declarations: SETTINGS_WGSL,
      body: `var offsetsUsable = ringOffsets[ringOffsetsOffset] == 0u &&
  ringOffsets[ringOffsetsOffset + FEATURE_COUNT] == VERTEX_COUNT;
var invalidCount = 0u;
for (var row = 0u; row < FEATURE_COUNT; row++) {
  offsetsUsable = offsetsUsable &&
    ringOffsets[ringOffsetsOffset + row] <= ringOffsets[ringOffsetsOffset + row + 1u];
  invalidCount += select(0u, 1u, ringRanges[ringRangesOffset + row * 2u + 1u] == 0u);
}
frame[frameOffset] = select(0u, 1u, offsetsUsable && invalidCount == 0u && validSettings());
frame[frameOffset + 1u] = select(FEATURE_COUNT, invalidCount, offsetsUsable);
frame[frameOffset + 2u] = select(0u, 1u, offsetsUsable);`
    })
  ];

  const proposals =
    mode === 'typification' ? undefined : scratch('proposals', 'uint32x4', featureCount);
  const replacements =
    mode === 'typification'
      ? undefined
      : scratch('replacements', 'float32x2', mode === 'collapse' ? 2 * featureCount : vertexCount);
  const proposalRead = proposals && read('proposals', proposals, 'u32');
  const replacementRead = replacements && read('replacements', replacements, 'f32');
  const decisionWrite = write('decisions', decisions, 'u32');
  let componentLabels: GraphDataView<'uint32'> | undefined;
  let componentsConverged: GraphDataView<'uint32'> | undefined;

  if (mode === 'collapse' && proposals && replacements && proposalRead && replacementRead) {
    const safeOffsets = scratch('skeleton-offsets', 'uint32', featureCount + 1);
    const segments = scratch('skeleton-segments', 'float32x4', featureCount * SEGMENT_CAPACITY);
    const sourceEdges = scratch(
      'skeleton-source-edges',
      'uint32x2',
      featureCount * SEGMENT_CAPACITY
    );
    const skeletonStatus = scratch('skeleton-status', 'uint32x4', featureCount);
    nodes.push(
      kernel('prepare-skeleton', {
        invocationCount: featureCount + 1,
        bindings: [offsetsRead, frameRead, write('safeOffsets', safeOffsets, 'u32')],
        body: `safeOffsets[safeOffsetsOffset + index] =
  select(0u, ringOffsets[ringOffsetsOffset + index], frame[frameOffset] != 0u);`
      }),
      ...new GPUConvexStraightSkeleton({
        id: `${id}-skeleton`,
        spatialContext,
        positions,
        ringOffsets: safeOffsets,
        maximumVertices: MAXIMUM_MAP_GENERALIZATION_RING_VERTICES,
        maximumIterations: MAXIMUM_MAP_GENERALIZATION_RING_VERTICES,
        segmentCapacity: SEGMENT_CAPACITY,
        offsetDistance: 0,
        output: {
          segments,
          sourceEdges,
          offsetPositions: scratch(
            'skeleton-offset-positions',
            'float32x2',
            featureCount * MAXIMUM_MAP_GENERALIZATION_RING_VERTICES
          ),
          status: skeletonStatus
        }
      }).getCommandNodes(graph),
      kernel('propose-collapse', {
        invocationCount: featureCount,
        bindings: [
          frameRead,
          parameterRead,
          measuresRead,
          read('segments', segments, 'f32'),
          read('sourceEdges', sourceEdges, 'u32'),
          read('skeletonStatus', skeletonStatus, 'u32'),
          write('replacements', replacements, 'f32'),
          write('proposals', proposals, 'u32')
        ],
        declarations: `const SEGMENT_CAPACITY = ${SEGMENT_CAPACITY}u;
${IS_FINITE_FLOAT_WGSL}
${COLLAPSE_SEGMENT_ORDER_WGSL}`,
        body: SELECT_COLLAPSE_SEGMENT_WGSL
      }),
      kernel('screen-collapse', {
        invocationCount: featureCount,
        bindings: [
          originalRead,
          rangesRead,
          parameterRead,
          proposalRead,
          replacementRead,
          decisionWrite
        ],
        declarations:
          SOURCE_GEOMETRY_WGSL + PROPOSED_GEOMETRY_WGSL + getFootprintPredicatesWGSL(true),
        body: `decisions[decisionsOffset + index] = 0u;
if (proposals[proposalsOffset + index * 4u + 3u] == 0u) { return; }
decisions[decisionsOffset + index] = 2u;
let proposed = proposedFootprint(index);
if (proposed.vertexCount == 0u) { return; }
let original = originalFootprint(index);
for (var vertex = 0u; vertex < proposed.vertexCount; vertex++) {
  if (!containsVertex(original, footprintVertex(proposed, vertex)) || uncertainOrientation) { return; }
}
let clearance = parameters[parametersOffset + 1u];
for (var other = 0u; other < FEATURE_COUNT; other++) {
  if (other == index) { continue; }
  let neighbor = originalFootprint(other);
  let originalContact = withinClearance(original, neighbor, 0.0);
  let proposedConflict = withinClearance(proposed, neighbor, clearance);
  // A former contact is protected if lost. A surviving contact also fails clearance.
  if (originalContact || proposedConflict || uncertainOrientation) { return; }
}
decisions[decisionsOffset + index] = 1u;`
      })
    );
  }

  if (mode !== 'collapse') {
    const adjacency = scratch('adjacency', 'uint32', featureCount);
    const uncertainEdges = scratch('uncertain-edges', 'uint32', 1);
    nodes.push(
      kernel('initialize-adjacency', {
        invocationCount: featureCount,
        bindings: [
          write('adjacency', adjacency, 'u32'),
          write('uncertainEdges', uncertainEdges, 'u32')
        ],
        body: `adjacency[adjacencyOffset + index] = 1u << index;
if (index == 0u) { uncertainEdges[uncertainEdgesOffset] = 0u; }`
      }),
      kernel('compare-footprints', {
        invocationCount: featureCount ** 2,
        bindings: [
          originalRead,
          rangesRead,
          parameterRead,
          frameRead,
          write('adjacency', adjacency, 'atomic<u32>'),
          write('uncertainEdges', uncertainEdges, 'atomic<u32>')
        ],
        declarations: SOURCE_GEOMETRY_WGSL + getFootprintPredicatesWGSL(false),
        body: `let firstRow = index / FEATURE_COUNT;
let secondRow = index % FEATURE_COUNT;
if (frame[frameOffset] == 0u || firstRow >= secondRow) { return; }
let clearance = parameters[parametersOffset + ${mode === 'aggregation' ? 3 : 1}u];
let touches = withinClearance(originalFootprint(firstRow), originalFootprint(secondRow), clearance);
if (uncertainOrientation) { atomicOr(&uncertainEdges[uncertainEdgesOffset], 1u); }
if (touches || uncertainOrientation) {
  atomicOr(&adjacency[adjacencyOffset + firstRow], 1u << secondRow);
  atomicOr(&adjacency[adjacencyOffset + secondRow], 1u << firstRow);
}`
      })
    );
    if (mode === 'typification') {
      const priorities = scratch('typification-priorities', 'uint32', featureCount);
      nodes.push(
        kernel('grid-priorities', {
          invocationCount: featureCount,
          bindings: [
            frameRead,
            parameterRead,
            measuresRead,
            write('priorities', priorities, 'u32')
          ],
          declarations: GRID_PRIORITY_WGSL,
          body: ASSIGN_GRID_PRIORITY_WGSL
        }),
        kernel('select-grid-features', {
          // contract-allow: single-invocation — reference-tier greedy selection, MAXIMUM_MAP_GENERALIZATION_FEATURES = 32.
          invocationCount: 1,
          bindings: [
            frameRead,
            parameterRead,
            read('priorities', priorities, 'u32'),
            read('neighbors', adjacency, 'u32'),
            decisionWrite
          ],
          body: SELECT_GRID_FEATURES_WGSL
        })
      );
    } else if (proposals && replacements && proposalRead && replacementRead) {
      const components = getMapGeneralizationComponents(graph, id, adjacency, frame);
      componentLabels = components.labels;
      componentsConverged = components.converged;
      const componentRead = read('componentLabels', componentLabels, 'u32');
      const convergenceRead = read('componentsConverged', componentsConverged, 'u32');
      const groupSizes = scratch('group-sizes', 'uint32', featureCount);
      const groupSizeRead = read('groupSizes', groupSizes, 'u32');
      const labels = scratch('hull-labels', 'uint32', vertexCount);
      const hullCounts = scratch('hull-counts', 'uint32', featureCount);
      const hullOffsets = scratch('hull-offsets', 'uint32', featureCount + 1);
      const hullOverflow = scratch('hull-overflow', 'uint32', 1);
      const hullIndices = scratch('hull-indices', 'uint32', vertexCount);
      nodes.push(
        ...components.nodes,
        kernel('size-aggregation-groups', {
          invocationCount: featureCount,
          bindings: [convergenceRead, componentRead, write('groupSizes', groupSizes, 'u32')],
          body: `var memberCount = 0u;
if (componentsConverged[componentsConvergedOffset] != 0u &&
    componentLabels[componentLabelsOffset + index] == index) {
  for (var member = 0u; member < FEATURE_COUNT; member++) {
    memberCount += u32(componentLabels[componentLabelsOffset + member] == index);
  }
}
groupSizes[groupSizesOffset + index] = memberCount;`
        }),
        kernel('label-hull-vertices', {
          invocationCount: vertexCount,
          bindings: [
            offsetsRead,
            frameRead,
            componentRead,
            groupSizeRead,
            write('labels', labels, 'u32')
          ],
          body: `labels[labelsOffset + index] = MISSING;
if (frame[frameOffset] == 0u) { return; }
for (var row = 0u; row < FEATURE_COUNT; row++) {
  if (index < ringOffsets[ringOffsetsOffset + row + 1u]) {
    let root = componentLabels[componentLabelsOffset + row];
    if (root < FEATURE_COUNT && groupSizes[groupSizesOffset + root] > 1u) {
      labels[labelsOffset + index] = root;
    }
    break;
  }
}`
        }),
        ...new GPUGroupConvexHull({
          id: `${id}-hull`,
          spatialContext,
          positions,
          labels,
          groupCount: featureCount,
          maximumVerticesPerGroup: vertexCount,
          vertexCapacity: vertexCount,
          prefilterLevels: 0,
          extremePointFilter: false,
          output: {
            vertexIndices: hullIndices,
            vertexPositions: replacements,
            offsets: hullOffsets,
            counts: hullCounts,
            status: {overflow: hullOverflow}
          }
        }).getCommandNodes(graph),
        kernel('propose-aggregation', {
          invocationCount: featureCount,
          bindings: [
            groupSizeRead,
            read('hullOffsets', hullOffsets, 'u32'),
            read('hullCounts', hullCounts, 'u32'),
            read('hullOverflow', hullOverflow, 'u32'),
            write('proposals', proposals, 'u32')
          ],
          body: `let requested = groupSizes[groupSizesOffset + index] > 1u;
let emitted = hullCounts[hullCountsOffset + index];
let usable = requested && emitted >= 3u && hullOverflow[hullOverflowOffset] == 0u;
let offset = proposalsOffset + index * 4u;
proposals[offset] = hullOffsets[hullOffsetsOffset + index];
proposals[offset + 1u] = select(0u, emitted, usable);
proposals[offset + 2u] = POLYGON_KIND;
proposals[offset + 3u] = select(0u, 1u, requested);`
        }),
        kernel('screen-aggregation', {
          invocationCount: featureCount,
          bindings: [
            originalRead,
            rangesRead,
            parameterRead,
            proposalRead,
            replacementRead,
            componentRead,
            read('uncertainEdges', uncertainEdges, 'u32'),
            decisionWrite
          ],
          declarations:
            SOURCE_GEOMETRY_WGSL + PROPOSED_GEOMETRY_WGSL + getFootprintPredicatesWGSL(true),
          body: `decisions[decisionsOffset + index] = 0u;
if (proposals[proposalsOffset + index * 4u + 3u] == 0u) { return; }
decisions[decisionsOffset + index] = 2u;
let proposed = proposedFootprint(index);
if (proposed.vertexCount == 0u || uncertainEdges[uncertainEdgesOffset] != 0u) { return; }
let clearance = parameters[parametersOffset + 1u];
for (var other = 0u; other < FEATURE_COUNT; other++) {
  let source = originalFootprint(other);
  if (componentLabels[componentLabelsOffset + other] == index) {
    // The shared hull orders vertices on a lattice, then publishes original coordinates.
    // Require all source vertices to lie on the left of all original-coordinate hull edges.
    for (var vertex = 0u; vertex < source.vertexCount; vertex++) {
      let position = footprintVertex(source, vertex);
      var inside = false;
      for (var edge = 0u; edge < proposed.vertexCount; edge++) {
        let orientation = orient(footprintVertex(proposed, edge), boundaryEnd(proposed, edge), position);
        if (orientation < 0.0 || uncertainOrientation) { return; }
        inside = inside || orientation > 0.0;
      }
      if (!inside) { return; }
    }
  } else {
    if (withinClearance(proposed, source, clearance) || uncertainOrientation) { return; }
    let otherProposal = proposedFootprint(other);
    if (otherProposal.vertexCount > 0u) {
      if (withinClearance(proposed, otherProposal, clearance) || uncertainOrientation) { return; }
    }
  }
}
decisions[decisionsOffset + index] = 1u;`
        })
      );
    }
  }

  const plan = scratch('plan', 'uint32x4', featureCount);
  const featureFlags = scratch('feature-flags', 'uint32', featureCount + 1);
  const vertexCounts = scratch('vertex-counts', 'uint32', featureCount + 1);
  const featurePrefix = scratch('feature-prefix', 'uint32', featureCount + 1);
  const vertexPrefix = scratch('vertex-prefix', 'uint32', featureCount + 1);
  const planRead = read('plan', plan, 'u32');
  const featurePrefixRead = read('featurePrefix', featurePrefix, 'u32');
  const vertexPrefixRead = read('vertexPrefix', vertexPrefix, 'u32');
  const decisionRead = read('decisions', decisions, 'u32');
  const status = output.status;
  nodes.push(
    kernel('plan-output', {
      invocationCount: featureCount + 1,
      bindings: [
        frameRead,
        rangesRead,
        decisionRead,
        ...(componentLabels ? [read('componentLabels', componentLabels, 'u32')] : []),
        ...(proposalRead ? [proposalRead] : []),
        write('plan', plan, 'u32'),
        write('featureFlags', featureFlags, 'u32'),
        write('vertexCounts', vertexCounts, 'u32')
      ],
      body: `featureFlags[featureFlagsOffset + index] = 0u;
vertexCounts[vertexCountsOffset + index] = 0u;
if (index == FEATURE_COUNT) { return; }
let ringOffset = ringRangesOffset + index * 2u;
var vertexCount = ringRanges[ringOffset + 1u];
var firstVertex = ringRanges[ringOffset];
var representative = index;
var kind = POLYGON_KIND;
if (frame[frameOffset + 2u] == 0u || vertexCount == 0u) {
  representative = MISSING;
  vertexCount = 0u;
} else if (frame[frameOffset] != 0u) {
  ${
    mode === 'typification'
      ? `
  if (decisions[decisionsOffset + index] == 0u) {
    representative = MISSING;
    vertexCount = 0u;
  }`
      : `
  let proposedRoot = ${mode === 'aggregation' ? 'componentLabels[componentLabelsOffset + index]' : 'index'};
  if (proposedRoot < FEATURE_COUNT && decisions[decisionsOffset + proposedRoot] == 1u) {
    representative = proposedRoot;
    let proposalOffset = proposalsOffset + proposedRoot * 4u;
    firstVertex = proposals[proposalOffset];
    vertexCount = select(0u, proposals[proposalOffset + 1u], index == proposedRoot);
    kind = proposals[proposalOffset + 2u] | REPLACEMENT_BIT;
  }`
  }
}
let offset = planOffset + index * 4u;
plan[offset] = representative;
plan[offset + 1u] = firstVertex;
plan[offset + 2u] = vertexCount;
plan[offset + 3u] = kind;
featureFlags[featureFlagsOffset + index] = select(0u, 1u, vertexCount > 0u);
vertexCounts[vertexCountsOffset + index] = vertexCount;`
    }),
    ...new GPUScan({
      id: `${id}-scan-features`,
      input: featureFlags,
      output: featurePrefix
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexCounts,
      output: vertexPrefix
    }).getCommandNodes(graph),
    kernel('publish-features', {
      invocationCount: featureCount + 1,
      bindings: [
        planRead,
        featurePrefixRead,
        vertexPrefixRead,
        write('geometryOffsets', output.geometryOffsets, 'u32'),
        write('geometryTypes', output.geometryTypes, 'u32'),
        write('sourceFeatureRows', output.sourceFeatureRows, 'u32'),
        write('representativeRows', output.representativeRows, 'u32')
      ],
      body: `let destination = featurePrefix[featurePrefixOffset + index];
if (index == FEATURE_COUNT) {
  geometryOffsets[geometryOffsetsOffset + destination] = vertexPrefix[vertexPrefixOffset + index];
  return;
}
let offset = planOffset + index * 4u;
let representative = plan[offset];
var compactRepresentative = MISSING;
if (representative != MISSING) {
  compactRepresentative = featurePrefix[featurePrefixOffset + representative];
}
representativeRows[representativeRowsOffset + index] = compactRepresentative;
if (plan[offset + 2u] == 0u) { return; }
geometryOffsets[geometryOffsetsOffset + destination] = vertexPrefix[vertexPrefixOffset + index];
geometryTypes[geometryTypesOffset + destination] = plan[offset + 3u] & 3u;
sourceFeatureRows[sourceFeatureRowsOffset + destination] = index;`
    }),
    kernel('publish-vertices', {
      invocationCount: featureCount,
      bindings: [
        originalRead,
        planRead,
        vertexPrefixRead,
        ...(replacementRead ? [replacementRead] : []),
        write('outputPositions', output.positions, 'f32')
      ],
      declarations: `${getReadPointWGSL('readOriginal', 'positions')}
${replacementRead ? getReadPointWGSL('readReplacement', 'replacements') : ''}`,
      body: `let offset = planOffset + index * 4u;
let firstVertex = plan[offset + 1u];
let vertexCount = plan[offset + 2u];
let vertexDestination = vertexPrefix[vertexPrefixOffset + index];
for (var vertex = 0u; vertex < vertexCount; vertex++) {
  ${
    replacementRead
      ? `var position: vec2f;
  if ((plan[offset + 3u] & REPLACEMENT_BIT) != 0u) {
    position = readReplacement(firstVertex + vertex);
  } else {
    position = readOriginal(firstVertex + vertex);
  }`
      : 'let position = readOriginal(firstVertex + vertex);'
  }
  let destination = outputPositionsOffset + (vertexDestination + vertex) * 2u;
  outputPositions[destination] = position.x;
  outputPositions[destination + 1u] = position.y;
}`
    }),
    kernel('publish-cardinality', {
      invocationCount: 1,
      bindings: [
        featurePrefixRead,
        write('resultCount', status.count, 'u32'),
        write('requiredCount', status.requiredCount, 'u32'),
        write('overflow', status.overflow, 'u32')
      ],
      body: `let published = featurePrefix[featurePrefixOffset + FEATURE_COUNT];
resultCount[resultCountOffset] = published;
requiredCount[requiredCountOffset] = published;
overflow[overflowOffset] = 0u;`
    }),
    kernel('publish-diagnostics', {
      // contract-allow: single-invocation — reference-tier decision tally, MAXIMUM_MAP_GENERALIZATION_FEATURES = 32.
      invocationCount: 1,
      bindings: [
        frameRead,
        ...(mode === 'typification' ? [parameterRead, featurePrefixRead] : [decisionRead]),
        ...(componentsConverged ? [read('componentsConverged', componentsConverged, 'u32')] : []),
        write('invalidCount', status.invalidCount, 'u32'),
        write('unresolvedCount', status.unresolvedCount, 'u32'),
        write('approximation', status.approximation, 'u32'),
        write('complete', status.complete, 'u32')
      ],
      body: `let usable = frame[frameOffset] != 0u;
var unresolved = 0u;
if (usable) {
  ${
    mode === 'typification'
      ? `
  let desiredCount = min(FEATURE_COUNT, u32(parameters[parametersOffset + 4u]));
  unresolved = desiredCount - featurePrefix[featurePrefixOffset + FEATURE_COUNT];`
      : `
  for (var row = 0u; row < FEATURE_COUNT; row++) {
    unresolved += select(0u, 1u, decisions[decisionsOffset + row] == 2u);
  }`
  }
  ${componentsConverged ? 'unresolved += u32(componentsConverged[componentsConvergedOffset] == 0u);' : ''}
}
invalidCount[invalidCountOffset] = frame[frameOffset + 1u];
unresolvedCount[unresolvedCountOffset] = unresolved;
approximation[approximationOffset] = 1u;
complete[completeOffset] = select(0u, 1u, usable && unresolved == 0u);`
    })
  );
  return nodes;
}
