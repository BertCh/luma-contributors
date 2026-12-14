// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from './object-box-record';
import {
  getObjectBoxes3DNodes,
  getObjectBoxes3DScratchSizes,
  getObjectBoxes3DNodeBudget
} from './object-boxes-3d-nodes';
import {
  getGPUObjectBoxes3DParameterValues,
  GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS,
  GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS,
  GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH,
  OBJECT_BOXES_3D_ID,
  type GPUObjectBoxes3DSettings
} from './object-boxes-3d-parameters';

export type GPUObjectBoxes3DOutput = {
  /**
   * Packed uint32 view of exactly objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords.
   * A larger backing buffer can be reused by creating an exact-length view for each object count.
   */
  boxes: GraphDataView<'uint32'>;
};

export type GPUObjectBoxes3DProps = GPUObjectBoxes3DSettings & {
  id?: string;
  grid: {width: number; height: number};
  /** Number of zero-based label slots, 1–256. Every slot gets a record. */
  objectCount: number;
  /** Row-major slot indices or caller IDs according to labelEncoding. Missing is 0xffffffff. */
  labels: GraphDataView<'uint32'>;
  /** Defaults to 'slot'. 'object-id' permits direct labels from stable-ID producers. */
  labelEncoding?: 'slot' | 'object-id';
  /**
   * Strictly increasing caller IDs, one per slot, excluding 0xffffffff. Required for 'object-id'
   * labels. With 'slot' labels the optional table maps each slot to its published caller ID.
   */
  objectIds?: GraphDataView<'uint32'>;
  /** Packed metric XYZ from GPUImageGeometryEstimate, in camera right/down/forward axes. */
  pointMap: GraphDataView<'float32x3'>;
  /** One uint32 per pixel. A nonzero word permits a finite point. */
  validity: GraphDataView<'uint32'>;
  /** Optional object-slot class IDs, with 0xffffffff for missing. */
  classIds?: GraphDataView<'uint32'>;
  /** GPUPointCloudPlaneSegmentation output pair, in the same camera frame. */
  plane?: {coefficients: GraphDataView<'float32x4'>; validity: GraphDataView<'uint32'>};
  /** Scene-wide candidate up from camera-frame normals. Zero excludes a normal. Fits are partial. */
  normals?: GraphDataView<'float32x3'>;
  /** Packed runtime values from getGPUObjectBoxes3DParameterValues, overriding literal settings. */
  parameters?: GraphDataView<'float32'>;
  /** Local planar/native context in camera-frame meters. No georeferenced frame is accepted. */
  spatialContext?: GPUSpatialContext;
  output: GPUObjectBoxes3DOutput;
};

type ObjectBoxPorts = Pick<
  GPUObjectBoxes3DProps,
  | 'labels'
  | 'labelEncoding'
  | 'pointMap'
  | 'validity'
  | 'objectIds'
  | 'classIds'
  | 'plane'
  | 'normals'
  | 'output'
>;

/**
 * Fits gravity-aligned 3D boxes to visible, labeled camera-space geometry. Each object's
 * coordinatewise quantiles are taken in one common gravity frame. Retained camera points are
 * reprojected around a retained point, then the footprint hull edges give the minimum-area
 * rectangle. With cardinal up, a planar camera-axis origin can switch to zero if subtracting
 * the anchor loses at least `minimumExtent / 256`. The height axis and tilted frames keep the
 * retained-point anchor. No unseen support is extrapolated.
 *
 * Compile-time: grid, objectCount, labelEncoding, spatialContext, view shapes and optional port presence.
 * Per-frame: all view contents, including up, percentiles, invalidFractionThreshold,
 * minimumPointCount and minimumExtent through parameters. Scratch belongs to the graph.
 * A hull chain exceeding the fixed vertex capacity withholds the box and sets candidateOverflow.
 * Uncertified orientation or determinant arithmetic withholds the box and sets uncertifiedGeometry.
 */
export class GPUObjectBoxes3D implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly ports: ObjectBoxPorts;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly width: number;
  private readonly objectCount: number;
  private readonly frameParameters: Float32Array | GraphDataView<'float32'>;

  constructor(props: GPUObjectBoxes3DProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'objectCount',
      'labels',
      'labelEncoding',
      'pointMap',
      'validity',
      'objectIds',
      'classIds',
      'plane',
      'normals',
      'parameters',
      'spatialContext',
      'output',
      'up',
      'lowerPercentile',
      'upperPercentile',
      'invalidFractionThreshold',
      'minimumPointCount',
      'minimumExtent'
    ]);
    const id = captured.id ?? OBJECT_BOXES_3D_ID;
    const {
      grid,
      objectCount,
      labels,
      pointMap,
      validity,
      objectIds,
      classIds,
      plane,
      normals,
      parameters
    } = captured;
    const labelEncoding = captured.labelEncoding ?? 'slot';
    this.id = id;
    validateRequirement(
      id,
      typeof grid === 'object' && grid !== null,
      'grid must supply width and height'
    );
    const {width, height} = captureConstructionFields(grid, ['width', 'height']);
    this.width = width;
    this.objectCount = objectCount;
    validateCapacity(id, 'grid.width', width, 1, GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS);
    validateCapacity(id, 'grid.height', height, 1, GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS);
    const pixelCount = width * height;
    validateMaximumCount(
      id,
      'grid.width * grid.height',
      pixelCount,
      GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS
    );
    validateCapacity(id, 'objectCount', objectCount, 1);
    validateMaximumCount(id, 'objectCount', objectCount, GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS);
    validateRequirement(
      id,
      labelEncoding === 'slot' || labelEncoding === 'object-id',
      "labelEncoding must be 'slot' or 'object-id'"
    );
    validateRequirement(
      id,
      labelEncoding !== 'object-id' || objectIds !== undefined,
      "labelEncoding 'object-id' requires objectIds"
    );
    const declaredContext: GPUSpatialContext = captured.spatialContext ?? {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters'
    };
    const localContextRequirement =
      'spatialContext must be local planar with native metric and meter coordinates';
    validateRequirement(id, typeof declaredContext === 'object', localContextRequirement);
    const spatialContext = snapshotConstructionSpatialContext(declaredContext);
    validateRequirement(
      id,
      spatialContext.coordinateSpace === 'planar' &&
        spatialContext.metric === 'native' &&
        (spatialContext.units === undefined || spatialContext.units === 'meters') &&
        spatialContext.frame === undefined,
      localContextRequirement
    );
    this.spatialContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['meters']
    });
    validateRequirement(
      id,
      normals === undefined || plane === undefined,
      'plane and normals are mutually exclusive up sources'
    );
    validateRequirement(
      id,
      typeof captured.output === 'object' && captured.output !== null,
      'output must supply boxes'
    );
    const output = captureConstructionFields(captured.output, ['boxes']);
    validateRequirement(
      id,
      plane === undefined || (plane !== null && typeof plane === 'object'),
      'plane must supply coefficients and validity when present'
    );
    const planePorts =
      plane === undefined
        ? undefined
        : captureConstructionFields(plane, ['coefficients', 'validity']);
    const checkView = (
      path: string,
      view: GraphDataView,
      format: 'uint32' | 'float32' | 'float32x3' | 'float32x4',
      length: number
    ) => {
      validateSinglePackedView(view, [format], {id, contributor: 'GPUObjectBoxes3D'}, path);
      validateViewLength(id, path, view, length);
    };
    checkView('labels', labels, 'uint32', pixelCount);
    checkView('pointMap', pointMap, 'float32x3', pixelCount);
    checkView('validity', validity, 'uint32', pixelCount);
    if (objectIds !== undefined) checkView('objectIds', objectIds, 'uint32', objectCount);
    if (classIds !== undefined) checkView('classIds', classIds, 'uint32', objectCount);
    if (planePorts) {
      checkView('plane.coefficients', planePorts.coefficients, 'float32x4', 1);
      checkView('plane.validity', planePorts.validity, 'uint32', 1);
    }
    if (normals !== undefined) checkView('normals', normals, 'float32x3', pixelCount);
    if (parameters !== undefined) {
      checkView('parameters', parameters, 'float32', GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH);
    }
    checkView(
      'output.boxes',
      output.boxes,
      'uint32',
      objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords
    );

    const defaultValues = getGPUObjectBoxes3DParameterValues(captured, id);
    this.frameParameters = parameters ?? defaultValues;
    this.inputViews = {
      labels,
      pointMap,
      validity,
      objectIds,
      classIds,
      normals,
      parameters,
      'plane.coefficients': planePorts?.coefficients,
      'plane.validity': planePorts?.validity
    };
    validateGraphOutputsDisjointFromInputs(id, {'output.boxes': output.boxes}, this.inputViews);
    this.ports = {
      labels,
      labelEncoding,
      pointMap,
      validity,
      objectIds,
      classIds,
      normals,
      plane: planePorts,
      output
    };
    this.estimatedCommandNodeCount = getObjectBoxes3DNodeBudget(pixelCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.inputViews),
      this.ports.output.boxes
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {
      ...this.inputViews,
      'output.boxes': this.ports.output.boxes
    });
    const scratchSizes = getObjectBoxes3DScratchSizes(this.ports.labels.length, this.objectCount);
    for (const [name, byteLength] of Object.entries(scratchSizes)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        byteLength,
        'reduce the grid dimensions or objectCount'
      );
    }
    return getObjectBoxes3DNodes(
      graph,
      this.id,
      this.ports,
      this.width,
      this.objectCount,
      this.frameParameters
    );
  }
}
