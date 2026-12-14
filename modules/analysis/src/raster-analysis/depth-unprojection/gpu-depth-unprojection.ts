// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_BROWN_CONRADY_RECORD_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createDepthUnprojectionNodes} from './depth-unprojection-kernels';
import {
  GPU_DEPTH_UNPROJECTION_OPTIONS_LENGTH,
  GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH,
  resolveDepthUnprojectionRasterPort,
  resolveDepthUnprojectionShape,
  validateDepthUnprojectionCameraPorts,
  type DepthUnprojectionCameraPorts,
  type DepthUnprojectionRasterPort,
  type DepthUnprojectionRasterPorts,
  type GPUDepthUnprojectionDepthKind
} from './depth-unprojection-parameters';

type PointAttributes = {
  /** Packed RGBA in the same row order as the depth input or point output. */
  colors?: GraphDataView<'float32x4'>;
  /** Optional nonzero availability for the aligned colors. */
  colorValidity?: GraphDataView<'uint32'>;
  /** Packed XYZ directions, in the camera frame on input and the world frame on output. */
  normals?: GraphDataView<'float32x3'>;
  /** Optional nonzero availability for the aligned normals. */
  normalValidity?: GraphDataView<'uint32'>;
};

type DepthUnprojectionStatus = Required<
  GPUCompletenessStatusPort &
    GPUApproximationStatusPort &
    Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>
>;

/** Caller-owned fixed point columns with one row per subsampled pixel. */
export type GPUDepthUnprojectionOutput = PointAttributes & {
  /** World-frame XYZ. Exhausted inversions retain their best estimate. Other holes contain NaNs. */
  positions: GraphDataView<'float32x3'>;
  /** Original row-major indices in the supplied depth map, including holes. */
  pixelRows: GraphDataView<'uint32'>;
  /** One for a certified point. Zero excludes holes and exhausted estimates from point consumers. */
  validity: GraphDataView<'uint32'>;
  /**
   * complete and converged are one on an accepted frame with no unresolved rays.
   * No-data or out-of-range depths are classified holes. An optional attribute can be absent.
   * approximation is one on an accepted frame with nonzero Brown-Conrady coefficients.
   * iterationLimitReached is one when any accepted sample still needs a fixed-point update
   * after using the budget. An unsafe update can fail before the budget.
   */
  status: Readonly<DepthUnprojectionStatus>;
};

/** Optional attributes use source-sized RGBA and camera-frame XYZ views. */
export type GPUDepthUnprojectionProps = PointAttributes &
  DepthUnprojectionCameraPorts<GraphDataView<'float32'>> &
  DepthUnprojectionRasterPorts<GPURasterBufferBand<'float32'>> & {
    id?: string;
    /** Depth image dimensions. Intrinsics map the image lattice to rays. */
    grid: Pick<GPURasterMetadata, 'width' | 'height'>;
    /** Sample columns and rows 0, stride, 2 * stride, … . Defaults to 1. */
    stride?: number;
    /** Fixed-point updates per ray, 0 through 32. Defaults to 16. */
    maximumIterations?: number;
    /** Optional upstream certificate. Exactly one permits usable output points. */
    inputComplete?: GPUStatusScalar;
    /** Linear Cartesian world frame in metres. */
    spatialContext?: GPUSpatialContext;
    /** Optional RGBA and world-space unit normals are zero-filled when unavailable. */
    output: GPUDepthUnprojectionOutput;
  };

export const DEPTH_UNPROJECTION_STATUS_FIELDS = [
  'complete',
  'approximation',
  'converged',
  'iterationLimitReached'
] as const;

/**
 * Unproject resident depth into caller-owned fixed XYZ rows. Use output.positions as the
 * positions view and output.validity as the mask of a point-cloud consumer. XYZ remains relative
 * to the origin declared by the caller's pose and world frame.
 *
 * Accepts a standalone raster through depth, range or relativeDepth and gathers optional attributes.
 * The splat ray helper supplies the calibrated pinhole calculation.
 *
 * Compile-time: grid, stride, selected raster port, maximumIterations, spatialContext and view topology.
 * Per-frame: all input view contents, including the camera, depth mapping and distortion.
 */
export class GPUDepthUnprojection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly pointCount: number;
  readonly spatialContext: GPUSpatialContext;
  private readonly plan: DepthUnprojectionPlan;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(input: GPUDepthUnprojectionProps) {
    const shape = resolveDepthUnprojectionShape(input);
    const {id, pixelCount, pointCount, spatialContext} = shape;
    const props = captureConstructionFields(input, [
      'depth',
      'range',
      'relativeDepth',
      'depthKind',
      'parameters',
      'intrinsics',
      'distortion',
      'cameraToWorld',
      'unprojectionParameters',
      'inputComplete',
      'colors',
      'colorValidity',
      'normals',
      'normalValidity',
      'output'
    ]);
    const {sourcePort, depthKind} = resolveDepthUnprojectionRasterPort(id, props);
    const band = props[sourcePort];
    validateRequirement(
      id,
      band !== null && typeof band === 'object',
      `${sourcePort} must be a float32 buffer band`
    );
    const depth = captureConstructionFields(band, [
      'format',
      'storage',
      'scale',
      'offset',
      'noDataValue',
      'validity'
    ]);
    validateRequirement(
      id,
      depth.format === 'float32' && depth.storage?.kind === 'buffer',
      `${sourcePort} must be a float32 buffer band`
    );
    validateRequirement(
      id,
      depth.noDataValue === undefined,
      `${sourcePort}.noDataValue must be undefined; use ${sourcePort}.validity`
    );
    validateRequirement(
      id,
      (depth.scale === undefined || depth.scale === 1) &&
        (depth.offset === undefined || depth.offset === 0),
      `${sourcePort}.scale and ${sourcePort}.offset must be 1 and 0; use the relative depth mapping`
    );

    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must contain packed destinations'
    );
    const output = captureConstructionFields(props.output, [
      'positions',
      'pixelRows',
      'validity',
      'colors',
      'colorValidity',
      'normals',
      'normalValidity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain complete, approximation, converged and iterationLimitReached views'
    );
    const status = captureWritableStatusFields(id, output.status, DEPTH_UNPROJECTION_STATUS_FIELDS);
    validateDepthUnprojectionAttributePorts(id, props, output);
    validateDepthUnprojectionCameraPorts(id, props);
    const inputs = {
      depth: requireView(
        id,
        `${sourcePort}.storage.values`,
        depth.storage.values,
        'float32',
        pixelCount
      ),
      depthValidity: optionalView(
        id,
        `${sourcePort}.validity`,
        depth.validity,
        'uint32',
        pixelCount
      ),
      parameters: optionalView(
        id,
        'parameters',
        props.parameters,
        'float32',
        GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH
      ),
      intrinsics: optionalView(
        id,
        'intrinsics',
        props.intrinsics,
        'float32',
        GPU_PINHOLE_RECORD_LAYOUT.wordCount
      ),
      distortion: optionalView(
        id,
        'distortion',
        props.distortion,
        'float32',
        GPU_BROWN_CONRADY_RECORD_LAYOUT.wordCount
      ),
      cameraToWorld: optionalView(
        id,
        'cameraToWorld',
        props.cameraToWorld,
        'float32',
        GPU_POSE_RECORD_LAYOUT.wordCount
      ),
      unprojectionParameters: optionalView(
        id,
        'unprojectionParameters',
        props.unprojectionParameters,
        'float32',
        GPU_DEPTH_UNPROJECTION_OPTIONS_LENGTH
      ),
      inputComplete: optionalView(id, 'inputComplete', props.inputComplete, 'uint32', 1),
      colors: optionalView(id, 'colors', props.colors, 'float32x4', pixelCount),
      colorValidity: optionalView(id, 'colorValidity', props.colorValidity, 'uint32', pixelCount),
      normals: optionalView(id, 'normals', props.normals, 'float32x3', pixelCount),
      normalValidity: optionalView(id, 'normalValidity', props.normalValidity, 'uint32', pixelCount)
    };
    const outputs = {
      positions: requireView(id, 'output.positions', output.positions, 'float32x3', pointCount),
      pixelRows: requireView(id, 'output.pixelRows', output.pixelRows, 'uint32', pointCount),
      validity: requireView(id, 'output.validity', output.validity, 'uint32', pointCount),
      colors: optionalView(id, 'output.colors', output.colors, 'float32x4', pointCount),
      colorValidity: optionalView(
        id,
        'output.colorValidity',
        output.colorValidity,
        'uint32',
        pointCount
      ),
      normals: optionalView(id, 'output.normals', output.normals, 'float32x3', pointCount),
      normalValidity: optionalView(
        id,
        'output.normalValidity',
        output.normalValidity,
        'uint32',
        pointCount
      ),
      status: {
        complete: requireView(id, 'output.status.complete', status.complete, 'uint32', 1),
        approximation: requireView(
          id,
          'output.status.approximation',
          status.approximation,
          'uint32',
          1
        ),
        converged: requireView(id, 'output.status.converged', status.converged, 'uint32', 1),
        iterationLimitReached: requireView(
          id,
          'output.status.iterationLimitReached',
          status.iterationLimitReached,
          'uint32',
          1
        )
      }
    };
    const namedOutputs = getOutputViews(outputs);
    validateDisjointWritableViews(id, namedOutputs, {separateDispatches: true});
    for (const dispatchOutputs of [
      {
        'output.positions': outputs.positions,
        'output.pixelRows': outputs.pixelRows,
        'output.validity': outputs.validity
      },
      {'output.colors': outputs.colors, 'output.colorValidity': outputs.colorValidity},
      {'output.normals': outputs.normals, 'output.normalValidity': outputs.normalValidity},
      {
        'output.status.complete': outputs.status.complete,
        'output.status.approximation': outputs.status.approximation,
        'output.status.converged': outputs.status.converged,
        'output.status.iterationLimitReached': outputs.status.iterationLimitReached
      }
    ]) {
      validateDisjointWritableViews(id, dispatchOutputs, {strictAlignedBindings: true});
    }
    validateGraphOutputsDisjointFromInputs(id, namedOutputs, getInputViews(inputs, sourcePort));
    // The attribute passes read point validity and pixel rows while writing attribute destinations.
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.colors': outputs.colors,
        'output.colorValidity': outputs.colorValidity,
        'output.normals': outputs.normals,
        'output.normalValidity': outputs.normalValidity
      },
      {'output.validity': outputs.validity, 'output.pixelRows': outputs.pixelRows}
    );
    this.id = id;
    this.pointCount = pointCount;
    this.spatialContext = spatialContext;
    this.plan = {...shape, depthKind, sourcePort, inputs, output: outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, this.id, {
      ...getInputViews(this.plan.inputs, this.plan.sourcePort),
      ...getOutputViews(this.plan.output)
    });
    const nodes = createDepthUnprojectionNodes(graph, this.plan);
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

type DepthUnprojectionInputs = PointAttributes &
  DepthUnprojectionCameraPorts<GraphDataView<'float32'>> & {
    depth: GraphDataView<'float32'>;
    depthValidity?: GraphDataView<'uint32'>;
    inputComplete?: GPUStatusScalar;
  };

/** @internal Captured inputs and outputs used for node declaration. */
export type DepthUnprojectionPlan = ReturnType<typeof resolveDepthUnprojectionShape> & {
  sourcePort: DepthUnprojectionRasterPort;
  depthKind: GPUDepthUnprojectionDepthKind;
  inputs: DepthUnprojectionInputs;
  output: GPUDepthUnprojectionOutput;
};

/** @internal Match optional attribute destinations to the source topology. */
export function validateDepthUnprojectionAttributePorts(
  id: string,
  inputs: {colors?: unknown; colorValidity?: unknown; normals?: unknown; normalValidity?: unknown},
  output: {colors?: unknown; colorValidity?: unknown; normals?: unknown; normalValidity?: unknown}
): void {
  validateRequirement(
    id,
    (inputs.colors === undefined) === (output.colors === undefined),
    'colors and output.colors must be supplied together'
  );
  validateRequirement(
    id,
    (inputs.normals === undefined) === (output.normals === undefined),
    'normals and output.normals must be supplied together'
  );
  validateRequirement(
    id,
    inputs.colors !== undefined ||
      (inputs.colorValidity === undefined && output.colorValidity === undefined),
    'colorValidity and output.colorValidity require paired colors'
  );
  validateRequirement(
    id,
    inputs.normals !== undefined ||
      (inputs.normalValidity === undefined && output.normalValidity === undefined),
    'normalValidity and output.normalValidity require paired normals'
  );
}

function getInputViews(inputs: DepthUnprojectionInputs, sourcePort: DepthUnprojectionRasterPort) {
  const {depth, depthValidity, ...other} = inputs;
  return {
    [`${sourcePort}.storage.values`]: depth,
    [`${sourcePort}.validity`]: depthValidity,
    ...other
  };
}

function getOutputViews(output: GPUDepthUnprojectionOutput) {
  return {
    'output.positions': output.positions,
    'output.pixelRows': output.pixelRows,
    'output.validity': output.validity,
    'output.colors': output.colors,
    'output.colorValidity': output.colorValidity,
    'output.normals': output.normals,
    'output.normalValidity': output.normalValidity,
    'output.status.complete': output.status.complete,
    'output.status.approximation': output.status.approximation,
    'output.status.converged': output.status.converged,
    'output.status.iterationLimitReached': output.status.iterationLimitReached
  };
}

function requireView<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  return view;
}

function optionalView<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format> | undefined,
  format: Format,
  length: number
): GraphDataView<Format> | undefined {
  return view === undefined ? undefined : requireView(id, name, view, format, length);
}
