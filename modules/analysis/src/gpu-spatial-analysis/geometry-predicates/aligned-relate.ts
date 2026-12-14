// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSpatialRelateWGSL} from '../spatial-join/spatial-relate-wgsl';
import {
  getMinimumRingVertices,
  type SpatialPredicateSide
} from '../spatial-join/spatial-predicate-wgsl';
import {
  getPredicateRelatePatterns,
  getRelateMatchesWGSL,
  getSpatialKindDimension
} from '../spatial-join/spatial-relate-types';
import type {GPUGeometryPredicatesProps} from './gpu-geometry-predicates';

// Validate the raw offsets before calling the join's accessors, which can clamp a
// malformed window or turn it into an empty one. Here 0 is invalid, 1 empty, 2 nonempty.
function getAlignedFeatureLayout(side: SpatialPredicateSide): string {
  const {prefix, kind, partCount, vertexCount} = side;
  return `fn ${prefix}AlignedLayout(feature: u32) -> u32 {
    ${
      partCount === undefined
        ? ''
        : `let firstPart = ${prefix}FeatureOffsets[${prefix}FeatureOffsetsOffset + feature];
    let endPart = ${prefix}FeatureOffsets[${prefix}FeatureOffsetsOffset + feature + 1u];
    if (firstPart > endPart || endPart > ${partCount}u) { return 0u; }`
    }
    let first = ${prefix}RingStart(feature);
    let last = ${prefix}RingEnd(feature);
    // Polygon flattening emits a reversed range for an invalid feature.
    if (first > last) { return 0u; }
    var nonempty = false;
    for (var part = first; part < last; part++) {
      let start = ${prefix}RingVertexStart(part);
      let end = ${kind === 'points' ? 'part + 1u' : `${prefix}RingOffsets[${prefix}RingOffsetsOffset + part + 1u]`};
      if (start > end || end > ${vertexCount}u) { return 0u; }
      if (start == end) { continue; }
      if (end - start < ${getMinimumRingVertices(kind)}u) { return 0u; }
      nonempty = true;
    }
    return select(1u, 2u, nonempty);
  }`;
}

// For a pair with an empty operand, only the exterior cells can be nonempty.
function getAlignedFeatureDimensions(side: SpatialPredicateSide): string {
  const {prefix, kind} = side;
  return `fn ${prefix}AlignedDimensions(feature: u32, featureLayout: u32) -> vec3u {
    if (featureLayout == 1u) { return vec3u(1u, 0u, 0u); }
    if (${prefix}First(feature).z == 0.0) { return vec3u(0u); }
    var boundary = ${kind === 'polygons' ? '2u' : '0u'};
    ${
      kind === 'lines'
        ? `for (var part = ${prefix}RingStart(feature); part < ${prefix}RingEnd(feature); part++) {
      let start = ${prefix}RingVertexStart(part);
      let end = ${prefix}RingVertexEnd(part);
      if (start < end && (${prefix}IsBoundary(${prefix}Vertex(start), feature) ||
                          ${prefix}IsBoundary(${prefix}Vertex(end - 1u), feature))) {
        boundary = 1u;
        break;
      }
    }`
        : ''
    }
    return vec3u(1u, ${getSpatialKindDimension(kind) + 1}u, boundary);
  }`;
}
/** @internal Aligned pairs use precisely the join's feature-level relate implementation. */
export function createAlignedRelateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUGeometryPredicatesProps,
  featureCount: number
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const bindings: WGSLKernelBinding[] = [];
  const describe = (
    prefix: 'left' | 'right',
    geometry: GPUGeometryPredicatesProps['geometry']
  ): SpatialPredicateSide => {
    const positions = geometry.positions.length
      ? geometry.positions
      : createTransientView(graph, `${id}-${prefix}-empty-positions`, 'float32x2', 1);
    bindings.push({name: `${prefix}Positions`, view: positions, type: 'f32', access: 'read'});
    if (geometry.kind === 'lines')
      bindings.push({
        name: `${prefix}RingOffsets`,
        view: geometry.lineOffsets,
        type: 'u32',
        access: 'read'
      });
    if (geometry.kind === 'polygons') {
      const featureRings = createTransientView(
        graph,
        `${id}-${prefix}-feature-rings`,
        'uint32',
        featureCount * 2
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${prefix}-feature-rings`,
          operation: 'GPUGeometryPredicates',
          invocationCount: featureCount,
          bindings: [
            {name: 'features', view: geometry.featureOffsets, type: 'u32', access: 'read'},
            {name: 'polygons', view: geometry.polygonOffsets, type: 'u32', access: 'read'},
            {name: 'output', view: featureRings, type: 'u32', access: 'read_write'}
          ],
          body: `let destination = outputOffset + index * 2u;
          // Start with an invalid range so even a malformed empty feature is distinguishable.
          output[destination] = 1u;
          output[destination + 1u] = 0u;
          let first = features[featuresOffset + index];
          let last = features[featuresOffset + index + 1u];
          if (first > last || last >= ${geometry.polygonOffsets.length}u) { return; }
          let firstRing = polygons[polygonsOffset + first];
          if (firstRing >= ${geometry.ringOffsets.length}u) { return; }
          var previousRing = firstRing;
          for (var polygon = first; polygon < last; polygon++) {
            let nextRing = polygons[polygonsOffset + polygon + 1u];
            if (previousRing > nextRing || nextRing >= ${geometry.ringOffsets.length}u) { return; }
            previousRing = nextRing;
          }
          output[destination] = firstRing;
          output[destination + 1u] = previousRing;`
        })
      );
      bindings.push(
        {name: `${prefix}FeatureRings`, view: featureRings, type: 'u32', access: 'read'},
        {name: `${prefix}RingOffsets`, view: geometry.ringOffsets, type: 'u32', access: 'read'}
      );
    } else if (geometry.featureOffsets)
      bindings.push({
        name: `${prefix}FeatureOffsets`,
        view: geometry.featureOffsets,
        type: 'u32',
        access: 'read'
      });
    return {
      prefix,
      kind: geometry.kind,
      vertexCount: geometry.positions.length,
      ...(geometry.kind !== 'polygons' && geometry.featureOffsets
        ? {
            partCount:
              geometry.kind === 'points'
                ? geometry.positions.length
                : geometry.lineOffsets.length - 1
          }
        : {})
    };
  };
  const left = describe('left', props.geometry);
  const right = describe('right', props.other!);
  const matrix =
    props.output.relate ??
    createTransientView(graph, `${id}-aligned-matrix`, 'uint32', featureCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-aligned-relate`,
      operation: 'GPUGeometryPredicates',
      invocationCount: featureCount,
      bindings: [...bindings, {name: 'output', view: matrix, type: 'u32', access: 'read_write'}],
      declarations: `${getSpatialRelateWGSL(left, right)}
${getAlignedFeatureLayout(left)}
${getAlignedFeatureLayout(right)}
${getAlignedFeatureDimensions(left)}
${getAlignedFeatureDimensions(right)}`,
      body: `let leftLayout = leftAlignedLayout(index);
      let rightLayout = rightAlignedLayout(index);
      var matrix = 0u;
      if (leftLayout == 2u && rightLayout == 2u) {
        matrix = pairRelate(index, index);
      } else if (leftLayout != 0u && rightLayout != 0u) {
        let leftDimensions = leftAlignedDimensions(index, leftLayout);
        let rightDimensions = rightAlignedDimensions(index, rightLayout);
        if (leftDimensions.x != 0u && rightDimensions.x != 0u) {
          // EE has dimension 2. IE/BE and EI/EB inherit the nonempty operand's dimensions.
          matrix = 196608u | (leftDimensions.y << 4u) | (leftDimensions.z << 10u) | (rightDimensions.y << 12u) | (rightDimensions.z << 14u);
        }
      }
      output[outputOffset + index] = matrix;`
    })
  );
  for (const [name, output] of Object.entries(props.output.topological ?? {}))
    if (output)
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-aligned-${name}`,
          operation: 'GPUGeometryPredicates',
          invocationCount: featureCount,
          bindings: [
            {name: 'matrix', view: matrix, type: 'u32', access: 'read'},
            {name: 'output', view: output, type: 'u32', access: 'read_write'}
          ],
          declarations: getRelateMatchesWGSL(
            getPredicateRelatePatterns(
              name as keyof NonNullable<GPUGeometryPredicatesProps['output']['topological']>,
              getSpatialKindDimension(left.kind),
              getSpatialKindDimension(right.kind)
            )
          ),
          body: `let value=matrix[matrixOffset+index];output[outputOffset+index]=select(0u,1u,value!=0u && (value & 0x80000000u)==0u && (relateMatches(value)${name === 'equals' ? ' || value==196608u' : ''}));`
        })
      );
  return nodes;
}
