// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../../raster-grid/raster-view-validation';
import {validateSpectralPoissonPlanarCRS} from '../../spectral-poisson/spectral-poisson-parameters';
import {
  FLOW_RIBBON_APPROXIMATION_BODY,
  FLOW_RIBBON_EXTEND_SPANS_BODY,
  FLOW_RIBBON_INITIAL_SPANS_BODY,
  FLOW_RIBBON_INITIAL_TRANSPORT_BODY,
  FLOW_RIBBON_INITIAL_TRANSPORT_WGSL,
  FLOW_RIBBON_PUBLICATION_BODY,
  FLOW_RIBBON_PUBLICATION_WGSL,
  FLOW_RIBBON_READ_PARAMETERS_WGSL,
  FLOW_RIBBON_READ_TANGENT_WGSL,
  FLOW_RIBBON_SPAN_READ_WGSL,
  FLOW_RIBBON_SPAN_WRITE_WGSL,
  FLOW_RIBBON_TANGENTS_BODY,
  FLOW_RIBBON_TANGENTS_WGSL,
  FLOW_RIBBON_TRANSPORT_LAYOUT_WGSL,
  FLOW_RIBBON_TRANSPORT_READ_WGSL,
  FLOW_RIBBON_TRANSPORT_WRITE_WGSL,
  FLOW_RIBBON_VECTOR_WGSL,
  getFlowRibbonLayoutWGSL,
  getFlowRibbonMaskWGSL,
  getFlowRibbonPositionsWGSL,
  getFlowRibbonTransportPrefixBody
} from './flow-ribbon-frames-kernels';
import {
  FLOW_RIBBON_EDGE_VECTOR_COUNT,
  FLOW_RIBBON_FRAMES_OPERATION,
  FLOW_RIBBON_FRAME_VECTOR_COUNT,
  FLOW_RIBBON_TANGENT_WORD_COUNT,
  FLOW_RIBBON_TRANSPORT_WORD_COUNT,
  GPU_FLOW_RIBBON_FRAMES_MAXIMUM_VERTEX_COUNT,
  GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT
} from './flow-ribbon-frames-parameters';

const OPERATION = FLOW_RIBBON_FRAMES_OPERATION;
const VALIDATION_IDENTITY = {id: OPERATION, contributor: OPERATION};
const STATUS_FIELDS = ['uncertainCount', 'unresolvedCount', 'approximation'] as const;
const POSITION_FORMATS = ['float32x2', 'float32x3', 'float32x4'] as const;
const POSITION_COMPONENTS = {float32x2: 2, float32x3: 3, float32x4: 4};

/** At most three 256-way levels for one packed input under the vertex cap, plus publication headroom. */
const FLOW_RIBBON_REDUCTION_NODE_ALLOWANCE = 5;

/** Input rows can group trajectory samples or group the trajectories at each sample index. */
export type GPUFlowRibbonFramesInputLayout = 'trajectory-major' | 'sample-major';

/** Packed caller-owned destinations, always trajectory-major in the original sample order. */
export type GPUFlowRibbonFramesOutput = {
  /** Three consecutive XYZ rows per sample: unit tangent, unit width direction, and tangent × width. */
  frames: GraphDataView<'float32x3'>;
  /** Two consecutive XYZ rows per sample: center minus and plus half the width along the normal. */
  ribbonEdges: GraphDataView<'float32x3'>;
  /** One per sample. Zero denotes a gap and all corresponding frame and edge words are NaN. */
  validity: GraphDataView<'uint32'>;
  /**
   * uncertainCount counts near-antipodal transitions resolved by the cusp policy for a valid
   * parameter record. approximation is one when that count is nonzero. unresolvedCount counts
   * unmasked samples without a frame and edge pair, including subnormal edge displacements
   * and invalid parameter records. Each view has one uint32 row.
   */
  status: Required<GPUUncertaintyStatusPort & GPUApproximationStatusPort>;
};

export type GPUFlowRibbonFramesProps = {
  /** Graph-wide node prefix. Defaults to 'flow-ribbon-frames'. */
  id?: string;
  /** Cartesian XYZ, XY lifted with Z=0, or XYZW with W ignored. */
  positions: GraphDataView<(typeof POSITION_FORMATS)[number]>;
  /** Nonzero keeps a sample. Same order and length as positions. */
  mask?: GraphDataView<'uint32'>;
  /** Fixed number of slots per trajectory, including unused slots. Must divide positions.length. */
  samplesPerTrajectory: number;
  /** Defaults to 'trajectory-major'. Sample-major inputs place all trajectories at each time together. */
  inputLayout?: GPUFlowRibbonFramesInputLayout;
  /** Cartesian 3D with the same linear unit on all axes, declared with planar/native metadata. */
  spatialContext?: GPUSpatialContext;
  /** Four float32 words from getGPUFlowRibbonFramesParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUFlowRibbonFramesOutput;
};

type FlowRibbonFramesPorts = Pick<
  GPUFlowRibbonFramesProps,
  'positions' | 'mask' | 'parameters' | 'output'
>;

/**
 * Constructs parallel-transport frames and two fixed-width edges for Cartesian trajectories.
 * The tangent follows the next distinct position, or the incoming chord at the end of a run.
 * Consecutive duplicate positions share a frame. Masked samples and nonfinite coordinates split
 * runs. A stationary run has no frame. Near an antipodal turn, carry the width direction through
 * the flip before correcting the tangent. The default width direction uses the least-aligned
 * component of the anchor chord before normalization, with X, Y, Z order for unresolved ties.
 * Packed ranges are logically disjoint. Separate dispatches can write aligned ranges of one buffer.
 *
 * Compile-time: id, samplesPerTrajectory, inputLayout, spatialContext and view layouts/presence.
 * Per-frame: positions, mask and parameter words. All results are rewritten on every submission.
 */
export class GPUFlowRibbonFrames implements GPUCommandNodeProducer {
  readonly id: string;
  readonly trajectoryCount: number;
  readonly samplesPerTrajectory: number;
  readonly estimatedCommandNodeCount: number;
  private readonly ports: Readonly<FlowRibbonFramesPorts>;
  private readonly inputLayout: GPUFlowRibbonFramesInputLayout;
  private readonly spanRoundCount: number;
  private readonly transportRoundCount: number;

  constructor(inputProps: GPUFlowRibbonFramesProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'mask',
      'samplesPerTrajectory',
      'inputLayout',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const {
      positions,
      mask,
      parameters,
      samplesPerTrajectory,
      inputLayout = 'trajectory-major'
    } = props;
    const {frame} = resolveGPUSpatialContext(`${OPERATION} spatialContext`, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    if (frame?.crs) {
      validateSpectralPoissonPlanarCRS(`${OPERATION} spatialContext.frame.crs`, {
        authority: frame.crs
      });
    }
    validateRequirement(
      OPERATION,
      frame?.precision !== 'float64-split' && frame?.unit?.degreesPerUnit === undefined,
      'spatialContext.frame must describe float32 Cartesian linear coordinates'
    );
    validateRequirement(
      OPERATION,
      inputLayout === 'trajectory-major' || inputLayout === 'sample-major',
      "inputLayout must be 'trajectory-major' or 'sample-major'"
    );
    validateSinglePackedView(positions, POSITION_FORMATS, VALIDATION_IDENTITY, 'positions');
    const vertexCount = positions.length;
    validateCapacity(
      OPERATION,
      'positions.length',
      vertexCount,
      1,
      GPU_FLOW_RIBBON_FRAMES_MAXIMUM_VERTEX_COUNT
    );
    validateCapacity(OPERATION, 'samplesPerTrajectory', samplesPerTrajectory, 1, vertexCount);
    validateRequirement(
      OPERATION,
      vertexCount % samplesPerTrajectory === 0,
      'samplesPerTrajectory must divide positions.length exactly'
    );
    if (mask !== undefined) validatePackedLength('mask', mask, 'uint32', vertexCount);
    validatePackedLength(
      'parameters',
      parameters,
      'float32',
      GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT
    );

    validateRequirement(
      OPERATION,
      props.output != null,
      'output must supply caller-owned destinations'
    );
    const capturedOutput = captureConstructionFields(props.output, [
      'frames',
      'ribbonEdges',
      'validity',
      'status'
    ]);
    validateRequirement(
      OPERATION,
      capturedOutput.status != null,
      'output.status must supply uncertainCount, unresolvedCount and approximation'
    );
    const output = Object.freeze({
      ...capturedOutput,
      status: captureWritableStatusFields(VALIDATION_IDENTITY, capturedOutput.status, STATUS_FIELDS)
    });
    validatePackedLength(
      'output.frames',
      output.frames,
      'float32x3',
      vertexCount * FLOW_RIBBON_FRAME_VECTOR_COUNT
    );
    validatePackedLength(
      'output.ribbonEdges',
      output.ribbonEdges,
      'float32x3',
      vertexCount * FLOW_RIBBON_EDGE_VECTOR_COUNT
    );
    validatePackedLength('output.validity', output.validity, 'uint32', vertexCount);
    for (const name of STATUS_FIELDS) {
      validatePackedLength(`output.status.${name}`, output.status[name], 'uint32', 1);
    }
    this.ports = Object.freeze({positions, mask, parameters, output});
    const {uncertainCount, unresolvedCount, approximation} = output.status;
    validateRasterWritableDispatches(OPERATION, getInputViews(this.ports), getOutputViews(output), [
      {
        inputs: [positions, parameters],
        outputs: [output.frames, output.ribbonEdges, output.validity]
      },
      {inputs: [], outputs: [uncertainCount]},
      {inputs: [], outputs: [unresolvedCount]},
      {inputs: [uncertainCount], outputs: [approximation]}
    ]);

    // Initial span links already cover distance one. A one-slot trajectory needs neither scan.
    this.spanRoundCount = Math.ceil(Math.log2(Math.max(1, samplesPerTrajectory - 1)));
    this.transportRoundCount = Math.ceil(Math.log2(samplesPerTrajectory));
    this.estimatedCommandNodeCount =
      5 + this.spanRoundCount + this.transportRoundCount + 2 * FLOW_RIBBON_REDUCTION_NODE_ALLOWANCE;
    validateCommandNodeBudget(OPERATION, this.estimatedCommandNodeCount);
    this.id = props.id ?? 'flow-ribbon-frames';
    this.trajectoryCount = vertexCount / samplesPerTrajectory;
    this.samplesPerTrajectory = samplesPerTrajectory;
    this.inputLayout = inputLayout;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, ports, samplesPerTrajectory, trajectoryCount, spanRoundCount, transportRoundCount} =
      this;
    const {positions, mask, parameters, output} = ports;
    const invocationCount = positions.length;
    const views = [...getInputViews(ports), ...getOutputViews(output)];
    validateGraphViewsBelongToGraph(OPERATION, graph, views);
    validateRasterStorageBindings(graph, OPERATION, views, {
      spans: invocationCount * 8,
      tangents: invocationCount * FLOW_RIBBON_TANGENT_WORD_COUNT * 4,
      transport: invocationCount * FLOW_RIBBON_TRANSPORT_WORD_COUNT * 4,
      statusFlags: invocationCount * 4
    });

    const layout = getFlowRibbonLayoutWGSL(
      samplesPerTrajectory,
      trajectoryCount,
      this.inputLayout === 'sample-major'
    );
    const positionReader =
      layout + getFlowRibbonPositionsWGSL(POSITION_COMPONENTS[positions.format]);
    const selectedPositionReader = positionReader + getFlowRibbonMaskWGSL(mask !== undefined);
    const positionBindings = [
      getWGSLKernelBinding('positions', positions),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : [])
    ];
    const parameterBinding = getWGSLKernelBinding('parameters', parameters);
    const tangents = createTransientView(
      graph,
      `${id}-tangents`,
      'uint32',
      invocationCount * FLOW_RIBBON_TANGENT_WORD_COUNT
    );
    const fallbackFlags = createTransientView(
      graph,
      `${id}-fallback-flags`,
      'uint32',
      invocationCount
    );
    const unresolvedFlags = createTransientView(
      graph,
      `${id}-unresolved-flags`,
      'uint32',
      invocationCount
    );
    const nodes: GPUCommandNode<Parameters>[] = [];

    let spans = createTransientView(graph, `${id}-spans-a`, 'uint32x2', invocationCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-initial-spans`,
        operation: OPERATION,
        invocationCount,
        bindings: [
          ...positionBindings,
          getWGSLKernelBinding('destinationSpans', spans, 'read_write')
        ],
        declarations:
          FLOW_RIBBON_VECTOR_WGSL + selectedPositionReader + FLOW_RIBBON_SPAN_WRITE_WGSL,
        body: FLOW_RIBBON_INITIAL_SPANS_BODY
      })
    );
    if (spanRoundCount > 0) {
      let nextSpans = createTransientView(graph, `${id}-spans-b`, 'uint32x2', invocationCount);
      for (let round = 0; round < spanRoundCount; round++) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-extend-spans-${round}`,
            operation: OPERATION,
            invocationCount,
            bindings: [
              getWGSLKernelBinding('sourceSpans', spans),
              getWGSLKernelBinding('destinationSpans', nextSpans, 'read_write')
            ],
            declarations: FLOW_RIBBON_SPAN_READ_WGSL + FLOW_RIBBON_SPAN_WRITE_WGSL,
            body: FLOW_RIBBON_EXTEND_SPANS_BODY
          })
        );
        [spans, nextSpans] = [nextSpans, spans];
      }
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-tangents`,
        operation: OPERATION,
        invocationCount,
        bindings: [
          ...positionBindings,
          getWGSLKernelBinding('sourceSpans', spans),
          getWGSLKernelBinding('tangents', tangents, 'read_write')
        ],
        declarations:
          FLOW_RIBBON_VECTOR_WGSL +
          selectedPositionReader +
          FLOW_RIBBON_SPAN_READ_WGSL +
          FLOW_RIBBON_TANGENTS_WGSL,
        body: FLOW_RIBBON_TANGENTS_BODY
      })
    );

    const tangentBinding = getWGSLKernelBinding('tangents', tangents);
    const transportWordCount = invocationCount * FLOW_RIBBON_TRANSPORT_WORD_COUNT;
    let transport = createTransientView(graph, `${id}-transport-a`, 'uint32', transportWordCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-local-transport`,
        operation: OPERATION,
        invocationCount,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          tangentBinding,
          parameterBinding,
          getWGSLKernelBinding('destinationTransport', transport, 'read_write'),
          getWGSLKernelBinding('fallbackFlags', fallbackFlags, 'read_write')
        ],
        declarations:
          positionReader +
          FLOW_RIBBON_VECTOR_WGSL +
          FLOW_RIBBON_READ_TANGENT_WGSL +
          FLOW_RIBBON_READ_PARAMETERS_WGSL +
          FLOW_RIBBON_TRANSPORT_LAYOUT_WGSL +
          FLOW_RIBBON_TRANSPORT_WRITE_WGSL +
          FLOW_RIBBON_INITIAL_TRANSPORT_WGSL,
        body: FLOW_RIBBON_INITIAL_TRANSPORT_BODY
      })
    );
    if (transportRoundCount > 0) {
      let nextTransport = createTransientView(
        graph,
        `${id}-transport-b`,
        'uint32',
        transportWordCount
      );
      for (let round = 0; round < transportRoundCount; round++) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-prefix-transport-${round}`,
            operation: OPERATION,
            invocationCount,
            bindings: [
              getWGSLKernelBinding('sourceTransport', transport),
              getWGSLKernelBinding('destinationTransport', nextTransport, 'read_write')
            ],
            declarations:
              layout +
              FLOW_RIBBON_TRANSPORT_LAYOUT_WGSL +
              FLOW_RIBBON_TRANSPORT_READ_WGSL +
              FLOW_RIBBON_TRANSPORT_WRITE_WGSL,
            body: getFlowRibbonTransportPrefixBody(2 ** round)
          })
        );
        [transport, nextTransport] = [nextTransport, transport];
      }
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-ribbon`,
        operation: OPERATION,
        invocationCount,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          tangentBinding,
          parameterBinding,
          getWGSLKernelBinding('sourceTransport', transport),
          getWGSLKernelBinding('frames', output.frames, 'read_write'),
          getWGSLKernelBinding('ribbonEdges', output.ribbonEdges, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('unresolvedFlags', unresolvedFlags, 'read_write')
        ],
        declarations:
          FLOW_RIBBON_VECTOR_WGSL +
          positionReader +
          FLOW_RIBBON_READ_TANGENT_WGSL +
          FLOW_RIBBON_READ_PARAMETERS_WGSL +
          FLOW_RIBBON_TRANSPORT_LAYOUT_WGSL +
          FLOW_RIBBON_TRANSPORT_READ_WGSL +
          FLOW_RIBBON_PUBLICATION_WGSL,
        body: FLOW_RIBBON_PUBLICATION_BODY
      })
    );

    const {uncertainCount, unresolvedCount, approximation} = output.status;
    nodes.push(
      ...new GPUReduction({
        id: `${id}-count-fallbacks`,
        operation: 'sum',
        input: fallbackFlags,
        output: uncertainCount
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-count-unresolved`,
        operation: 'sum',
        input: unresolvedFlags,
        output: unresolvedCount
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-approximation`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('uncertainCount', uncertainCount),
          getWGSLKernelBinding('approximation', approximation, 'read_write')
        ],
        body: FLOW_RIBBON_APPROXIMATION_BODY
      })
    );
    return nodes;
  }
}

function validatePackedLength(
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x3' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], VALIDATION_IDENTITY, name);
  validateViewLength(OPERATION, name, view, length);
}

function getInputViews(ports: FlowRibbonFramesPorts): GraphDataView[] {
  return [ports.positions, ports.parameters, ...(ports.mask ? [ports.mask] : [])];
}

function getOutputViews(output: GPUFlowRibbonFramesOutput): GraphDataView[] {
  return [
    output.frames,
    output.ribbonEdges,
    output.validity,
    ...STATUS_FIELDS.map(name => output.status[name])
  ];
}
