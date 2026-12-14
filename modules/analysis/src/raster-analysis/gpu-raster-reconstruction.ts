// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRasterStorageBindings,
  getRasterIterationSlotByteLength
} from './raster-grid/raster-storage-preflight';
import {validateGPUStatusPort} from '../analysis-core/contracts/status';
import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';
import {
  getGraphOutputViews,
  validateCommandNodeBudget,
  validateRequirement,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../analysis-core/kernels/gpu-contributor-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterAlgebraInputNodes,
  isRasterAlgebraBand,
  validateRasterAlgebraInput,
  validateRasterAlgebraInputBindings,
  getRasterAlgebraInputBindingViews
} from './raster-algebra/raster-algebra-input';
import {validateRasterFractionalWritableViews} from './fractional-coverage/raster-fractional-tile-kernel';
import {snapshotRasterBand, validateRasterGrid} from './raster-band-utils';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../analysis-core/kernels/wgsl-common';
import {
  createRasterJacobiLoopNodes,
  getRasterJacobiLoopNodeCount,
  requireRasterLength,
  validateRasterExpansionGraph,
  validateRasterExpansionViews,
  validateRasterExpansionPorts,
  RASTER_BAND_CANONICALIZATION_NODE_COUNT,
  type RasterIterationStatusOutputs
} from './raster-expansion-utils';

/** Default number of reconstruction rounds, each spreading the marker by one cell. */
const DEFAULT_MAXIMUM_ITERATIONS = 64;

export type GPURasterReconstructionProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Finite grayscale marker <= mask for dilation, >= mask for erosion; otherwise invalid. */
  marker: GraphDataView<'float32'> | GPURasterBand;
  /** Published constraint band, or legacy grayscale values; missing values are barriers. */
  mask: GraphDataView<'float32'> | GPURasterBand;
  method?: 'dilation' | 'erosion';
  /**
   * Neighbours a value spreads to in one round: `8` is the 3 x 3 square (edge and corner
   * neighbours), `4` the cross (edge neighbours only). Defaults to `8`, the default footprint of
   * `skimage.morphology.reconstruction` and of the published `GPURasterDilation` (`'square'`).
   * With `4`, a marker and a mask region that touch only at a corner stay unconnected. (The
   * default was `4` before 2026-11-10.)
   */
  connectivity?: 4 | 8;
  /** Rounds before the run stops unconverged. Default 64; at most 26,209 (the command node budget). */
  maximumIterations?: number;
  output: {
    values: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    /**
     * `converged` is 1 when the published iterate is a fixed point. The optional
     * `iterationLimitReached` and `iterationCount` words are published when present.
     * `iterationCount` includes the final verification pass, which never advances the output
     * beyond `maximumIterations` rounds (so the count can be maximumIterations + 1).
     */
    status: RasterIterationStatusOutputs;
  };
};

function snapshotReconstructionGrid(grid: GPURasterMetadata) {
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  return Object.freeze({
    ...captured,
    affine: Object.freeze([...captured.affine] as const)
  });
}

function snapshotRasterReconstructionProps(inputProps: GPURasterReconstructionProps) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'marker',
    'mask',
    'method',
    'connectivity',
    'maximumIterations',
    'output'
  ]);
  return Object.freeze({
    ...captured,
    grid: snapshotReconstructionGrid(captured.grid),
    marker: captureReconstructionInput(inputProps.marker),
    mask: captureReconstructionInput(inputProps.mask),
    output: Object.freeze({
      ...captureConstructionFields(inputProps.output, ['values', 'validity', 'status']),
      status: captureConstructionFields(inputProps.output.status, [
        'converged',
        'iterationLimitReached',
        'iterationCount'
      ])
    })
  });
}

/**
 * Geodesic reconstruction under an explicit mask, using synchronous bounded GPU rounds. One
 * round is a grey dilation (or erosion) over `connectivity` neighbours, 8 by default, clipped by
 * the mask; the fixed point is the reconstruction of `skimage.morphology.reconstruction`. Rounds
 * after convergence dispatch no work, and the current values are always published; check
 * `status.converged` to know whether they are final.
 * The grid, round budget, band metadata and output port maps are captured at construction;
 * GPU view identities are retained so their contents can change per frame.
 */
export class GPURasterReconstruction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotRasterReconstructionProps>;
  /** Command nodes `getCommandNodes` returns; checked against the node budget. */
  readonly estimatedCommandNodeCount: number;
  constructor(inputProps: GPURasterReconstructionProps) {
    const props = snapshotRasterReconstructionProps(inputProps);
    this.id = props.id ?? 'raster-reconstruction';
    this.props = props;
    const {id} = this;
    validateRequirement(
      id,
      props.method === undefined || props.method === 'dilation' || props.method === 'erosion',
      `method must be dilation or erosion; received ${props.method}`
    );
    const count = validateRasterGrid(id, props.grid);
    validateRasterExpansionPorts(
      id,
      props,
      {
        'output.values': ['float32'],
        'output.validity': ['uint32'],
        'output.status.converged': ['uint32'],
        'output.status.iterationLimitReached': ['uint32'],
        'output.status.iterationCount': ['uint32']
      },
      ['output.status.iterationLimitReached', 'output.status.iterationCount']
    );
    validateRasterAlgebraInput(id, 'marker', props.marker, props.grid, count);
    validateRasterAlgebraInput(id, 'mask', props.mask, props.grid, count);
    requireRasterLength(props.output.values, count, id, 'output.values');
    requireRasterLength(props.output.validity, count, id, 'output.validity');
    requireRasterLength(props.output.status.converged, 1, id, 'output.status.converged');
    requireRasterLength(
      props.output.status.iterationLimitReached,
      1,
      id,
      'output.status.iterationLimitReached'
    );
    requireRasterLength(props.output.status.iterationCount, 1, id, 'output.status.iterationCount');
    validateGPUStatusPort(id, props.output.status);
    const maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateRequirement(
      id,
      Number.isInteger(maximumIterations) && maximumIterations > 0,
      'maximumIterations must be a positive integer'
    );
    // Canonicalization is additive; legacy raw inputs retain their original command budget.
    this.estimatedCommandNodeCount =
      2 +
      (isRasterAlgebraBand(props.marker) ? RASTER_BAND_CANONICALIZATION_NODE_COUNT : 0) +
      (isRasterAlgebraBand(props.mask) ? RASTER_BAND_CANONICALIZATION_NODE_COUNT : 0) +
      getRasterJacobiLoopNodeCount(maximumIterations + 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRasterFractionalWritableViews(
      id,
      props.output,
      [
        ...getRasterAlgebraInputBindingViews(props.marker, count),
        ...getRasterAlgebraInputBindingViews(props.mask, count)
      ],
      [[props.output.values, props.output.validity], Object.values(props.output.status)]
    );
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {grid, output} = props;
    const count = grid.width * grid.height;
    const dilation = props.method !== 'erosion';
    validateRasterAlgebraInputBindings(graph, id, [props.marker, props.mask], grid);
    validateRasterStorageBindings(graph, id, getGraphOutputViews(output), {
      'reconstruction planes': count * 4,
      'iteration gates': getRasterIterationSlotByteLength(
        (props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS) + 1
      )
    });
    const marker = getRasterAlgebraInputNodes(graph, `${id}-marker`, props.marker, grid);
    const mask = getRasterAlgebraInputNodes(graph, `${id}-mask`, props.mask, grid);
    const first = createTransientView(graph, `${id}-first`, 'float32', count);
    const second = createTransientView(graph, `${id}-second`, 'float32', count);
    const nodes: GPUCommandNode<Parameters>[] = [
      ...marker.nodes,
      ...mask.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-init`,
        operation: 'GPURasterReconstruction',
        invocationCount: count,
        bindings: [
          {name: 'marker', view: marker.values, type: 'f32', access: 'read'},
          {name: 'mask', view: mask.values, type: 'f32', access: 'read'},
          {name: 'values', view: first, type: 'f32', access: 'read_write'}
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `let markerValue = marker[markerOffset + index];
  let maskValue = mask[maskOffset + index];
  let valid = isFiniteValue(markerValue) && isFiniteValue(maskValue)
    && markerValue ${dilation ? '<=' : '>='} maskValue;
  values[valuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), markerValue, valid);`
      })
    ];
    let previous = first;
    let next = second;
    // 8-connected (the 3 x 3 square) unless the cross is asked for.
    const connectivityWGSL =
      props.connectivity === 4 ? 'if (abs(rowOffset) + abs(columnOffset) > 1) { continue; }' : '';
    // One extra round tests whether the final iterate is a true fixed point.
    nodes.push(
      ...createRasterJacobiLoopNodes(graph, {
        id: `${id}-iterate`,
        operation: 'GPURasterReconstruction',
        invocationCount: count,
        roundCount: (props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS) + 1,
        status: output.status,
        createRound: (
          {nodeId, iteration, slotBinding, markChangedWGSL, condition, extraResources},
          status
        ) => {
          const verification =
            iteration === (props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS);
          const round = createWGSLKernelNode(graph, {
            id: nodeId,
            operation: 'GPURasterReconstruction',
            variant: verification ? 'reconstruction-verification' : 'reconstruction-round',
            invocationCount: count,
            bindings: [
              {name: 'previous', view: previous, type: 'f32', access: 'read'},
              {name: 'mask', view: mask.values, type: 'f32', access: 'read'},
              ...(!verification
                ? [{name: 'next', view: next, type: 'f32', access: 'read_write'} as const]
                : []),
              {name: 'status', view: status, type: 'atomic<u32>', access: 'read_write'},
              slotBinding
            ],
            declarations: `${IS_FINITE_VALUE_WGSL}
const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;`,
            body: `let original = previous[previousOffset + index];
  var value = original;
  if (isFiniteValue(original)) {
    let column = i32(index % WIDTH);
    let row = i32(index / WIDTH);
    for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
      for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
        ${connectivityWGSL}
        let neighborColumn = column + columnOffset;
        let neighborRow = row + rowOffset;
        if (neighborColumn < 0 || neighborRow < 0 || neighborColumn >= i32(WIDTH) || neighborRow >= i32(HEIGHT)) { continue; }
        let neighbor = previous[previousOffset + u32(neighborRow) * WIDTH + u32(neighborColumn)];
        if (isFiniteValue(neighbor)) { value = ${dilation ? 'max' : 'min'}(value, neighbor); }
      }
    }
    value = ${dilation ? 'min' : 'max'}(value, mask[maskOffset + index]);
  }
  ${verification ? '' : 'next[nextOffset + index] = value;'}
  if (isFiniteValue(original) && value != original) { ${markChangedWGSL} }`,
            condition,
            extraResources
          });
          if (!verification) [previous, next] = [next, previous];
          return round;
        }
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPURasterReconstruction',
        invocationCount: count,
        bindings: [
          {name: 'previous', view: previous, type: 'f32', access: 'read'},
          {name: 'values', view: output.values, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `// The current iterate is always published; status.converged says whether it is final.
  let value = previous[previousOffset + index];
  let valid = isFiniteValue(value);
  values[valuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), value, valid);
  validity[validityOffset + index] = u32(valid);`
      })
    );
    return nodes;
  }
}

export type GPURasterFillHolesProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GraphDataView<'uint32'>;
  /**
   * Connectivity of the background that is flooded from the boundary. Defaults to `4`, the rule
   * of `scipy.ndimage.binary_fill_holes`: background that reaches the boundary only through a
   * diagonal gap is a hole. With `8` a diagonal gap lets the flood through.
   */
  connectivity?: 4 | 8;
  /** Reconstruction rounds before the run stops unconverged. Default 64; at most 26,207 (the command node budget). */
  maximumIterations?: number;
  output: {values: GraphDataView<'uint32'>; status: RasterIterationStatusOutputs};
};

function snapshotRasterFillHolesProps(inputProps: GPURasterFillHolesProps) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'input',
    'connectivity',
    'maximumIterations',
    'output'
  ]);
  return Object.freeze({
    ...captured,
    grid: snapshotReconstructionGrid(captured.grid),
    output: Object.freeze({
      ...captureConstructionFields(inputProps.output, ['values', 'status']),
      status: captureConstructionFields(inputProps.output.status, [
        'converged',
        'iterationLimitReached',
        'iterationCount'
      ])
    })
  });
}

/**
 * Fills background components not connected to the boundary, using the selected background
 * connectivity. The current fill is always published. When `status.converged` is 0, background
 * the boundary flood has not reached yet is still reported as a hole.
 * The border flood preserves this partial output, and `status.iterationCount` includes the
 * verification pass. Published connected-component labeling in luma.gl 10.0.0 clears all
 * labels on exhaustion.
 */
export class GPURasterFillHoles implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotRasterFillHolesProps>;
  /** Command nodes `getCommandNodes` returns; checked against the node budget. */
  readonly estimatedCommandNodeCount: number;
  constructor(inputProps: GPURasterFillHolesProps) {
    const props = snapshotRasterFillHolesProps(inputProps);
    this.id = props.id ?? 'raster-fill-holes';
    this.props = props;
    const {id} = this;
    validateRasterExpansionPorts(
      id,
      props,
      {
        input: ['uint32'],
        'output.values': ['uint32'],
        'output.status.converged': ['uint32'],
        'output.status.iterationLimitReached': ['uint32'],
        'output.status.iterationCount': ['uint32']
      },
      ['output.status.iterationLimitReached', 'output.status.iterationCount']
    );
    const count = validateRasterExpansionViews(
      id,
      props.grid,
      [props.input],
      getGraphOutputViews(props.output)
    );
    requireRasterLength(props.input, count, id, 'input');
    requireRasterLength(props.output.values, count, id, 'output.values');
    requireRasterLength(props.output.status.converged, 1, id, 'output.status.converged');
    requireRasterLength(
      props.output.status.iterationLimitReached,
      1,
      id,
      'output.status.iterationLimitReached'
    );
    requireRasterLength(props.output.status.iterationCount, 1, id, 'output.status.iterationCount');
    validateGPUStatusPort(id, props.output.status);
    const maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    validateRequirement(
      id,
      Number.isInteger(maximumIterations) && maximumIterations > 0,
      'maximumIterations must be a positive integer'
    );
    // Prepare and publish, plus the reconstruction.
    this.estimatedCommandNodeCount = 2 + getRasterJacobiLoopNodeCount(maximumIterations + 1) + 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    const storageCellCount = storageProps.grid.width * storageProps.grid.height;
    validateRasterStorageBindings(
      graph,
      this.id,
      [storageProps.input, ...getRasterPreflightOutputViews(storageProps.output)],
      {
        'reconstruction planes': storageCellCount * 4,
        'iteration state': 16,
        'iteration gates': getRasterIterationSlotByteLength(
          (storageProps.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS) + 1
        )
      }
    );

    const {id, props} = this;
    const count = props.grid.width * props.grid.height;
    const marker = createTransientView(graph, `${id}-marker`, 'float32', count);
    const mask = createTransientView(graph, `${id}-mask`, 'float32', count);
    const reconstructed = createTransientView(graph, `${id}-reconstructed`, 'float32', count);
    const validity = createTransientView(graph, `${id}-validity`, 'uint32', count);
    validateRasterExpansionGraph(id, graph, [props.input, ...getGraphOutputViews(props.output)]);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-prepare`,
        operation: 'GPURasterFillHoles',
        invocationCount: count,
        bindings: [
          {name: 'input', view: props.input, type: 'u32', access: 'read'},
          {name: 'marker', view: marker, type: 'f32', access: 'read_write'},
          {name: 'mask', view: mask, type: 'f32', access: 'read_write'}
        ],
        body: `let background=input[inputOffset+index]==0u;let column=index%${props.grid.width}u;let row=index/${props.grid.width}u;let boundary=column==0u||row==0u||column==${props.grid.width - 1}u||row==${props.grid.height - 1}u;mask[maskOffset+index]=f32(background);marker[markerOffset+index]=f32(background&&boundary);`
      }),
      ...new GPURasterReconstruction({
        id: `${id}-reconstruct`,
        grid: props.grid,
        marker,
        mask,
        // Hole filling keeps the 4-connected background of scipy.ndimage.binary_fill_holes.
        connectivity: props.connectivity ?? 4,
        maximumIterations: props.maximumIterations,
        output: {
          values: reconstructed,
          validity,
          status: props.output.status
        }
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPURasterFillHoles',
        invocationCount: count,
        bindings: [
          {name: 'reconstructed', view: reconstructed, type: 'f32', access: 'read'},
          {name: 'validity', view: validity, type: 'u32', access: 'read'},
          {name: 'values', view: props.output.values, type: 'u32', access: 'read_write'}
        ],
        body: 'values[valuesOffset+index]=select(0xfffffffeu,u32(reconstructed[reconstructedOffset+index]==0.0),validity[validityOffset+index]!=0u);'
      })
    ];
  }
}

/** Captures band metadata while keeping GPU view identities and per-frame contents. */
function captureReconstructionInput(input: GraphDataView<'float32'> | GPURasterBand) {
  return isRasterAlgebraBand(input) ? Object.freeze(snapshotRasterBand(input)) : input;
}
