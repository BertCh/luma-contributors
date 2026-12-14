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
import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkViewBindings,
  validateNetworkWritableViews
} from '../network-view-utils';
import {
  NORMALIZE_STREET_OFFSETS_WGSL,
  STREET_CIRCUITY_DECLARATIONS,
  STREET_CIRCUITY_WGSL,
  STREET_LAYOUT_INVALID_WGSL,
  STREET_LENGTH_DECLARATIONS,
  STREET_LENGTH_WGSL,
  STREET_SEGMENT_DECLARATIONS,
  STREET_SEGMENT_WGSL,
  VALIDATE_STREET_OFFSETS_WGSL
} from './street-statistics-kernels';

const OPERATION = 'GPUStreetStatistics';
/** Leaves u32 headroom for the trailing offset and the segmented reducer's lane index. */
const MAXIMUM_INDEXED_ROWS = 0x7fffffff;

/** Caller-owned columns with one row per street. */
export type GPUStreetStatisticsOutput = {
  /** Physical segment rows assigned to the street. */
  segmentCount: GraphDataView<'uint32'>;
  /** Segment rows with a usable length and endpoint distance. */
  validCount: GraphDataView<'uint32'>;
  /** Total usable segment length, zero for an empty set, NaN on layout failure or overflow. */
  sum: GraphDataView<'float32'>;
  /** Total usable length divided by validCount. NaN if no usable mean is available. */
  mean: GraphDataView<'float32'>;
  /** Sum of segment lengths divided by sum of endpoint distances. NaN when undefined or above 2^127. */
  circuity: GraphDataView<'float32'>;
  /** One when the street has a finite usable mean; may describe a partial street. */
  validity: GraphDataView<'uint32'>;
  /** One if the partition is valid, all supplied segments were accepted and published results fit the limits. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUStreetStatisticsProps = {
  /** Graph ID prefix, default `'street-statistics'`. */
  id?: string;
  /** Nondecreasing CSR offsets, from zero to segmentLengths.length, with one or more streets. */
  streetOffsets: GraphDataView<'uint32'>;
  /** Travel-independent geometric length, one row per physical segment, in a consistent unit. */
  segmentLengths: GraphDataView<'float32'>;
  /** Straight-line endpoint distance of each segment, in the same unit as segmentLengths. */
  segmentEndpointDistances: GraphDataView<'float32'>;
  output: GPUStreetStatisticsOutput;
};

/**
 * Summarizes pregrouped physical road segments, so a two-way street is counted once when supplied
 * once. Supply lengths and endpoint distances measured in the same spatial model. A segment's
 * endpoint distance must be in [0, segment length]. Measurements must be zero or normal float32
 * values, and segment lengths may be at most 2^95 in the supplied unit. Out-of-range segments are
 * excluded and clear completeness. Circuity uses the same usable population as length statistics.
 * Zero chord sum yields NaN. Ratios above 2^127 yield NaN and clear completeness. Malformed offsets
 * invalidate the entire partition.
 *
 * Compile-time: view formats and extents. Per-frame: street offsets, lengths and endpoint distances.
 */
export class GPUStreetStatistics implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: GPUStreetStatisticsProps;
  private readonly streetCount: number;
  private readonly segmentCount: number;

  constructor(props: GPUStreetStatisticsProps) {
    const {output, ...fields} = captureConstructionFields(props, [
      'id',
      'streetOffsets',
      'segmentLengths',
      'segmentEndpointDistances',
      'output'
    ]);
    const id = fields.id ?? 'street-statistics';
    validateRequirement(id, Boolean(output), 'output is required');
    const {status, ...outputViews} = captureConstructionFields(output, [
      'segmentCount',
      'validCount',
      'sum',
      'mean',
      'circuity',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status is required');
    this.props = Object.freeze({
      ...fields,
      output: Object.freeze({
        ...outputViews,
        status: captureWritableStatusFields(id, status, ['complete'])
      })
    });
    this.id = id;
    const captured = this.props;
    const identity = {id, contributor: OPERATION};
    validateSinglePackedView(captured.streetOffsets, ['uint32'], identity, 'streetOffsets');
    validateSinglePackedView(captured.segmentLengths, ['float32'], identity, 'segmentLengths');
    validateSinglePackedView(
      captured.segmentEndpointDistances,
      ['float32'],
      identity,
      'segmentEndpointDistances'
    );
    this.streetCount = captured.streetOffsets.length - 1;
    this.segmentCount = captured.segmentLengths.length;
    validateCapacity(
      id,
      'streetOffsets rows',
      captured.streetOffsets.length,
      2,
      MAXIMUM_INDEXED_ROWS
    );
    validateCapacity(id, 'segmentLengths rows', this.segmentCount, 0, MAXIMUM_INDEXED_ROWS);
    validateViewLength(
      id,
      'segmentEndpointDistances',
      captured.segmentEndpointDistances,
      this.segmentCount
    );
    for (const [name, view, format] of [
      ['output.segmentCount', captured.output.segmentCount, 'uint32'],
      ['output.validCount', captured.output.validCount, 'uint32'],
      ['output.sum', captured.output.sum, 'float32'],
      ['output.mean', captured.output.mean, 'float32'],
      ['output.circuity', captured.output.circuity, 'float32'],
      ['output.validity', captured.output.validity, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, this.streetCount);
    }
    validateSinglePackedView(
      captured.output.status.complete,
      ['uint32'],
      identity,
      'output.status.complete'
    );
    validateViewLength(id, 'output.status.complete', captured.output.status.complete, 1);
    validateNetworkWritableViews(id, captured.output, [
      {outputs: {validCount: captured.output.validCount}},
      {
        inputs: {validCount: captured.output.validCount},
        outputs: {
          segmentCount: captured.output.segmentCount,
          sum: captured.output.sum,
          mean: captured.output.mean,
          validity: captured.output.validity
        }
      },
      {inputs: {validity: captured.output.validity}, outputs: {circuity: captured.output.circuity}},
      {outputs: captured.output.status}
    ]);
    validateNetworkOutputsDisjointFromInputs(id, getOutputViews(captured.output), [
      captured.streetOffsets,
      captured.segmentLengths,
      captured.segmentEndpointDistances
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, streetCount, segmentCount} = this;
    const {output, streetOffsets, segmentLengths, segmentEndpointDistances} = props;
    const measurements = [segmentLengths, segmentEndpointDistances];
    if (segmentCount === 0) {
      // Empty measurements may be valid views at the end of a buffer with no bindable word.
      validateGraphViewsBelongToGraph(id, graph, measurements);
    }
    validateNetworkViewBindings(
      id,
      graph,
      [streetOffsets, ...(segmentCount === 0 ? [] : measurements), ...getOutputViews(output)],
      {
        'normalized street offsets': (streetCount + 1) * 4,
        'prepared segment values': segmentCount * 4,
        'street totals': streetCount * 4
      }
    );
    const flags = createTransientView(graph, `${id}-internal-flags`, 'uint32', 1);
    const safeOffsets = createTransientView(
      graph,
      `${id}-internal-offsets`,
      'uint32',
      streetCount + 1
    );
    const lengthSum = createTransientView(
      graph,
      `${id}-internal-length-sum`,
      'float32',
      streetCount
    );
    const chordSum = createTransientView(graph, `${id}-internal-chord-sum`, 'float32', streetCount);
    const nodes: GPUCommandNode<Parameters>[] = [
      createFillNode(graph, {
        id: `${id}-clear-flags`,
        operation: OPERATION,
        view: flags,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-validate-offsets`,
        operation: OPERATION,
        variant: 'validate-offsets',
        bindings: [
          getWGSLKernelBinding('streetOffsets', streetOffsets),
          getWGSLKernelBinding('flags', flags, 'atomic')
        ],
        invocationCount: streetCount + 1,
        declarations: `${STREET_LAYOUT_INVALID_WGSL}
const STREET_COUNT: u32 = ${streetCount}u;
const SEGMENT_COUNT: u32 = ${segmentCount}u;`,
        body: VALIDATE_STREET_OFFSETS_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-normalize-offsets`,
        operation: OPERATION,
        variant: 'normalize-offsets',
        bindings: [
          getWGSLKernelBinding('streetOffsets', streetOffsets),
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('safeOffsets', safeOffsets, 'read_write')
        ],
        invocationCount: streetCount + 1,
        declarations: STREET_LAYOUT_INVALID_WGSL,
        body: NORMALIZE_STREET_OFFSETS_WGSL
      })
    ];
    if (segmentCount === 0) {
      for (const [name, view, type] of [
        ['valid-count', output.validCount, 'u32'],
        ['length-sum', lengthSum, 'f32'],
        ['chord-sum', chordSum, 'f32']
      ] as const) {
        nodes.push(
          createFillNode(graph, {
            id: `${id}-empty-${name}`,
            operation: OPERATION,
            view,
            type,
            value: type === 'u32' ? '0u' : '0.0'
          })
        );
      }
    } else {
      const validSegments = createTransientView(
        graph,
        `${id}-internal-valid-segments`,
        'uint32',
        segmentCount
      );
      const validLengths = createTransientView(
        graph,
        `${id}-internal-valid-lengths`,
        'float32',
        segmentCount
      );
      const validChords = createTransientView(
        graph,
        `${id}-internal-valid-chords`,
        'float32',
        segmentCount
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-prepare-segments`,
          operation: OPERATION,
          variant: 'prepare-segments',
          bindings: [
            {name: 'segmentLengths', view: segmentLengths, type: 'u32', access: 'read'},
            {
              name: 'segmentEndpointDistances',
              view: segmentEndpointDistances,
              type: 'u32',
              access: 'read'
            },
            getWGSLKernelBinding('validSegments', validSegments, 'read_write'),
            getWGSLKernelBinding('validLengths', validLengths, 'read_write'),
            getWGSLKernelBinding('validChords', validChords, 'read_write')
          ],
          invocationCount: segmentCount,
          declarations: STREET_SEGMENT_DECLARATIONS,
          body: STREET_SEGMENT_WGSL
        }),
        ...new GPUSegmentedReduction({
          id: `${id}-reduce-valid-count`,
          operation: 'sum',
          segmentOffsets: safeOffsets,
          input: validSegments,
          output: output.validCount
        }).getCommandNodes(graph),
        ...new GPUSegmentedReduction({
          id: `${id}-reduce-length`,
          operation: 'sum',
          segmentOffsets: safeOffsets,
          input: validLengths,
          output: lengthSum
        }).getCommandNodes(graph),
        ...new GPUSegmentedReduction({
          id: `${id}-reduce-chord`,
          operation: 'sum',
          segmentOffsets: safeOffsets,
          input: validChords,
          output: chordSum
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-length`,
        operation: OPERATION,
        variant: 'publish-length',
        bindings: [
          getWGSLKernelBinding('flags', flags, 'atomic'),
          getWGSLKernelBinding('safeOffsets', safeOffsets),
          getWGSLKernelBinding('validCount', output.validCount),
          getWGSLKernelBinding('lengthSum', lengthSum),
          getWGSLKernelBinding('segmentCount', output.segmentCount, 'read_write'),
          getWGSLKernelBinding('sum', output.sum, 'read_write'),
          getWGSLKernelBinding('mean', output.mean, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write')
        ],
        invocationCount: streetCount,
        declarations: STREET_LENGTH_DECLARATIONS,
        body: STREET_LENGTH_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-circuity`,
        operation: OPERATION,
        variant: 'publish-circuity',
        bindings: [
          getWGSLKernelBinding('flags', flags, 'atomic'),
          getWGSLKernelBinding('validity', output.validity),
          getWGSLKernelBinding('lengthSum', lengthSum),
          getWGSLKernelBinding('chordSum', chordSum),
          getWGSLKernelBinding('circuity', output.circuity, 'read_write')
        ],
        invocationCount: streetCount,
        declarations: STREET_CIRCUITY_DECLARATIONS,
        body: STREET_CIRCUITY_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: 'publish-status',
        bindings: [
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('complete', output.status.complete, 'read_write')
        ],
        invocationCount: 1,
        body: 'complete[completeOffset] = select(0u, 1u, flags[flagsOffset] == 0u);'
      })
    );
    return nodes;
  }
}

function getOutputViews(output: GPUStreetStatisticsOutput) {
  return [
    output.segmentCount,
    output.validCount,
    output.sum,
    output.mean,
    output.circuity,
    output.validity,
    output.status.complete
  ];
}
