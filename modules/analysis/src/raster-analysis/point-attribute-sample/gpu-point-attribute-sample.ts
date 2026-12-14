// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getPointAttributeDistanceBody,
  getPointAttributeSampleBody,
  POINT_ATTRIBUTE_DEPTH_BODY,
  POINT_ATTRIBUTE_METRIC_WGSL,
  POINT_ATTRIBUTE_RANGE_BODY,
  POINT_ATTRIBUTE_SAMPLE_WGSL
} from './point-attribute-sample-kernels';
import {
  MAXIMUM_POINT_ATTRIBUTE_PAIRS,
  MAXIMUM_POINT_ATTRIBUTE_POINTS,
  resolvePointAttributeSampleShape,
  type PointAttributeSampleShape
} from './point-attribute-sample-parameters';

export type GPUPointAttributeSamplePairs = {
  /** Each row selects two zero-based rows of the supplied pixel points. */
  indices: GraphDataView<'uint32x2'>;
  /** Euclidean distance in metres for each requested pair, or NaN when invalid. */
  distance: GraphDataView<'float32'>;
  /** One for a finite rounded float32 distance, zero for invalid endpoints or overflow. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPointAttributeSampleOutput = {
  /** Camera-frame X right, Y down, Z forward, in metres. */
  positions: GraphDataView<'float32x3'>;
  /** Axial camera-frame Z in metres, copied from positions. */
  depth: GraphDataView<'float32'>;
  /** Optional straight-line camera distance in metres, or NaN for invalid geometry or overflow. */
  range?: GraphDataView<'float32'>;
  /** Unit camera-frame directions (Molmo 3 `points_normal`). */
  normals: GraphDataView<'float32x3'>;
  /** One for usable camera XYZ and normal, zero when all numeric attributes are NaN. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPointAttributeSampleProps = PointAttributeSampleShape & {
  /** Packed XY in integer-center pixel coordinates. Accepts text pointing's `pixelPoints` view. */
  points: GraphDataView<'float32x2'>;
  /** Packed MoGe-style camera-frame XYZ metres, one row per pixel, row-major. */
  pointMap: GraphDataView<'float32x3'>;
  /** Packed MoGe-style camera-frame normals, in point-map order. */
  normals: GraphDataView<'float32x3'>;
  /** Per-pixel MoGe-style validity. Nonzero admits a pixel for numeric filtering. */
  validity: GraphDataView<'uint32'>;
  /** Optional upstream completeness certificate. When supplied, only 1 admits sampling. */
  inputComplete?: GPUStatusScalar;
  output: GPUPointAttributeSampleOutput;
  /** Optional explicit pairs. Distance and validity are caller-owned outputs. */
  pairs?: GPUPointAttributeSamplePairs;
};

/**
 * Samples MoGe-style geometry at finite coordinates inside the half-open pixel footprint.
 * Every positive-weight bilinear corner must have usable XYZ and a normal. Outer half-pixels, holes and canceled
 * normals use the closest usable pixel inside the inclusive Euclidean search radius, with ties
 * resolved in row-major order. Depth is the Z component of positions. Range and pair
 * distance use all three camera axes.
 *
 * Compile-time: id, grid, spatialContext, pixelOrigin, searchRadius (the fallback loop bound)
 * and view topology.
 * Per-frame: the contents of points, pointMap, normals, validity, inputComplete and pairs.indices.
 */
export class GPUPointAttributeSample implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly plan: ReturnType<typeof resolvePointAttributeSampleProps>;

  constructor(props: GPUPointAttributeSampleProps) {
    this.plan = resolvePointAttributeSampleProps(props);
    this.id = this.plan.id;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      width,
      height,
      searchRadius,
      points,
      pointMap,
      normals,
      validity,
      inputComplete,
      output,
      pairs
    } = this.plan;
    const pointCount = points.length;
    const pairCount = pairs?.indices.length ?? 0;
    const operation = 'GPUPointAttributeSample';
    const nodes: GPUCommandNode<Parameters>[] = [];
    validateGraphViewsBelongToGraph(id, graph, [
      points,
      pointMap,
      normals,
      validity,
      inputComplete,
      output.positions,
      output.normals,
      output.validity,
      output.depth,
      output.range,
      pairs?.indices,
      pairs?.distance,
      pairs?.validity
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...(pointCount > 0 && {
        points,
        pointMap,
        normals,
        validity,
        inputComplete,
        'output.positions': output.positions,
        'output.normals': output.normals,
        'output.validity': output.validity,
        'output.depth': output.depth,
        'output.range': output.range
      }),
      ...(pairs &&
        pairCount > 0 && {
          'pairs.indices': pointCount > 0 ? pairs.indices : undefined,
          'pairs.distance': pairs.distance,
          'pairs.validity': pairs.validity
        })
    });
    if (pointCount > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-sample`,
          operation,
          invocationCount: pointCount,
          bindings: [
            {...getWGSLKernelBinding('positions', points), type: 'u32'},
            getWGSLKernelBinding('pointMap', pointMap),
            getWGSLKernelBinding('normals', normals),
            getWGSLKernelBinding('geometryValidity', validity),
            ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : []),
            getWGSLKernelBinding('positionRows', output.positions, 'read_write'),
            getWGSLKernelBinding('normalRows', output.normals, 'read_write'),
            getWGSLKernelBinding('validityRows', output.validity, 'read_write')
          ],
          constants: {WIDTH: width, HEIGHT: height, SEARCH_RADIUS: searchRadius},
          declarations: POINT_ATTRIBUTE_SAMPLE_WGSL,
          body: getPointAttributeSampleBody(Boolean(inputComplete))
        })
      );
      // A separate depth pass keeps sampling within eight storage bindings
      // including the optional completeness certificate.
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-depth`,
          operation,
          invocationCount: pointCount,
          bindings: [
            {...getWGSLKernelBinding('positionRows', output.positions), type: 'u32'},
            {...getWGSLKernelBinding('depthRows', output.depth, 'read_write'), type: 'u32'}
          ],
          body: POINT_ATTRIBUTE_DEPTH_BODY
        })
      );
      if (output.range) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-publish-range`,
            operation,
            invocationCount: pointCount,
            bindings: [
              getWGSLKernelBinding('positionRows', output.positions),
              getWGSLKernelBinding('rangeRows', output.range, 'read_write')
            ],
            declarations: GET_NAN_WGSL + POINT_ATTRIBUTE_METRIC_WGSL,
            body: POINT_ATTRIBUTE_RANGE_BODY
          })
        );
      }
    }
    if (pairs && pairCount > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-distance`,
          operation,
          invocationCount: pairCount,
          bindings: [
            ...(pointCount > 0
              ? [
                  getWGSLKernelBinding('pairIndices', pairs.indices),
                  getWGSLKernelBinding('positionRows', output.positions),
                  getWGSLKernelBinding('validityRows', output.validity)
                ]
              : []),
            getWGSLKernelBinding('distanceRows', pairs.distance, 'read_write'),
            getWGSLKernelBinding('pairValidityRows', pairs.validity, 'read_write')
          ],
          constants: pointCount > 0 ? {POINT_COUNT: pointCount} : undefined,
          declarations:
            GET_NAN_WGSL +
            (pointCount > 0 ? `${POINT_ATTRIBUTE_METRIC_WGSL}\noverride POINT_COUNT: u32;` : ''),
          body: getPointAttributeDistanceBody(pointCount > 0)
        })
      );
    }
    return nodes;
  }
}

function resolvePointAttributeSampleProps(props: GPUPointAttributeSampleProps) {
  const shape = resolvePointAttributeSampleShape(props);
  const {id, width, height} = shape;
  const {points, pointMap, normals, validity, inputComplete, output, pairs} =
    captureConstructionFields(props, [
      'points',
      'pointMap',
      'normals',
      'validity',
      'inputComplete',
      'output',
      'pairs'
    ]);
  validateRequirement(
    id,
    typeof output === 'object' && output !== null,
    'output must supply positions, depth, normals and validity'
  );
  const destination = captureConstructionFields(output, [
    'positions',
    'depth',
    'range',
    'normals',
    'validity'
  ]);
  validateRequirement(
    id,
    pairs === undefined || (typeof pairs === 'object' && pairs !== null),
    'pairs must supply indices, distance and validity when present'
  );
  const pairPorts = pairs && captureConstructionFields(pairs, ['indices', 'distance', 'validity']);

  const inputs: Record<string, GraphDataView> = {};
  const outputs: Record<string, GraphDataView> = {};
  function checkView<Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32' | 'uint32x2'>(
    ports: Record<string, GraphDataView>,
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length?: number
  ): void {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (length !== undefined) validateViewLength(id, name, view, length);
    ports[name] = view;
  }
  checkView(inputs, 'points', points, 'float32x2');
  validateCapacity(id, 'points row count', points.length, 0, MAXIMUM_POINT_ATTRIBUTE_POINTS);
  checkView(inputs, 'pointMap', pointMap, 'float32x3', width * height);
  checkView(inputs, 'normals', normals, 'float32x3', width * height);
  checkView(inputs, 'validity', validity, 'uint32', width * height);
  if (inputComplete !== undefined) checkView(inputs, 'inputComplete', inputComplete, 'uint32', 1);
  checkView(outputs, 'output.positions', destination.positions, 'float32x3', points.length);
  checkView(outputs, 'output.depth', destination.depth, 'float32', points.length);
  if (destination.range !== undefined) {
    checkView(outputs, 'output.range', destination.range, 'float32', points.length);
  }
  checkView(outputs, 'output.normals', destination.normals, 'float32x3', points.length);
  checkView(outputs, 'output.validity', destination.validity, 'uint32', points.length);
  if (pairPorts) {
    checkView(inputs, 'pairs.indices', pairPorts.indices, 'uint32x2');
    validateCapacity(
      id,
      'pairs.indices row count',
      pairPorts.indices.length,
      0,
      MAXIMUM_POINT_ATTRIBUTE_PAIRS
    );
    checkView(outputs, 'pairs.distance', pairPorts.distance, 'float32', pairPorts.indices.length);
    checkView(outputs, 'pairs.validity', pairPorts.validity, 'uint32', pairPorts.indices.length);
  }

  validateDisjointWritableViews(id, outputs, {separateDispatches: true});
  // Preserve input bytes for replay. Inputs may overlap one another, so check each co-located
  // input against the outputs on its buffer independently of the other inputs.
  const outputBuffers = new Set(Object.values(outputs).map(getGraphViewPhysicalBufferIdentity));
  for (const [name, view] of Object.entries(inputs)) {
    if (outputBuffers.has(getGraphViewPhysicalBufferIdentity(view))) {
      validateDisjointWritableViews(id, {...outputs, [name]: view}, {separateDispatches: true});
    }
  }
  if (points.length > 0) {
    const sampleOutputs = {
      'output.positions': destination.positions,
      'output.normals': destination.normals,
      'output.validity': destination.validity
    };
    validateDisjointWritableViews(id, sampleOutputs, {strictAlignedBindings: true});
    validateWritableBuffersDisjointFromReadOnly(id, sampleOutputs, {
      points,
      pointMap,
      normals,
      validity,
      inputComplete
    });
    validateWritableBuffersDisjointFromReadOnly(
      id,
      // Each publishes in its own dispatch, reading only positions.
      {'output.depth': destination.depth, 'output.range': destination.range},
      {'output.positions': destination.positions}
    );
  }
  if (pairPorts && pairPorts.indices.length > 0) {
    const pairOutputs = {
      'pairs.distance': pairPorts.distance,
      'pairs.validity': pairPorts.validity
    };
    validateDisjointWritableViews(id, pairOutputs, {strictAlignedBindings: true});
    if (points.length > 0) {
      validateWritableBuffersDisjointFromReadOnly(id, pairOutputs, {
        'pairs.indices': pairPorts.indices,
        'output.positions': destination.positions,
        'output.validity': destination.validity
      });
    }
  }
  return {
    ...shape,
    points,
    pointMap,
    normals,
    validity,
    inputComplete,
    output: destination,
    pairs: pairPorts
  };
}
