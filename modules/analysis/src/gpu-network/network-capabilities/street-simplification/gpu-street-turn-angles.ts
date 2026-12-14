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
import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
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
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateNetworkOutputsDisjointFromInputs,
  validateNetworkViewBindings,
  validateNetworkWritableViews
} from '../../network-view-utils';
import {
  NORMALIZE_STREET_OFFSETS_WGSL,
  STREET_LAYOUT_INVALID_WGSL,
  VALIDATE_STREET_OFFSETS_WGSL
} from '../street-statistics-kernels';
import type {GPUStreetSimplificationOutput} from './gpu-street-simplification';
import {
  MAXIMUM_STREET_EDGE_COUNT,
  MAXIMUM_STREET_TURN_COUNT
} from './street-simplification-parameters';
import {
  PREPARE_STREET_ANGLE_TOTALS_DECLARATIONS,
  PREPARE_STREET_ANGLE_TOTALS_WGSL,
  PUBLISH_STREET_ANGLE_TOTALS_DECLARATIONS,
  PUBLISH_STREET_ANGLE_TOTALS_WGSL,
  STREET_TURN_ANGLES_DECLARATIONS,
  STREET_TURN_ANGLES_WGSL
} from './street-turn-angles-kernels';

const OPERATION = 'GPUStreetTurnAngles';
const STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete'] as const;
const CHAIN_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'complete'
] as const;
/** Eight fixed nodes, two segmented reductions and three global reduction levels plus finalize. */
const TURN_COMMAND_NODE_ALLOWANCE = 14;

export type GPUStreetTurnAnglesOutput = {
  /** One signed radian angle per supplied pair, in [-pi, pi]. NaN marks an unusable pair. */
  signedAngles: GraphDataView<'float32'>;
  /** Number of usable pairs per turn group. */
  validCount: GraphDataView<'uint32'>;
  /** Sum of absolute radian angles per turn group. NaN when the partition is malformed. */
  sum: GraphDataView<'float32'>;
  /** Mean absolute radian angle per group. NaN when no usable pairs exist. */
  mean: GraphDataView<'float32'>;
  /** One when the group contains at least one usable pair. */
  validity: GraphDataView<'uint32'>;
  status: Required<GPUCompletenessStatusPort & GPUInvalidStatusPort> & {
    /** One if the upstream certificate, counts or loss diagnostics indicate incomplete chains. */
    inputIncomplete: GraphDataView<'uint32'>;
  };
};

export type GPUStreetTurnAnglesProps = {
  id?: string;
  /** The chain columns and status from GPUStreetSimplification. */
  streets: Pick<
    GPUStreetSimplificationOutput,
    'chainNodes' | 'chainCosts' | 'endpointBearings' | 'status'
  >;
  /** CSR partition of turnPairs with at least one group, from zero through turnPairs.length. */
  turnOffsets: GraphDataView<'uint32'>;
  /** Incoming and outgoing oriented chain rows (2 * chain row, plus 1 for reverse). */
  turnPairs: GraphDataView<'uint32x2'>;
  output: GPUStreetTurnAnglesOutput;
};

/**
 * Summarizes caller-grouped directed turns from the endpoint bearings of simplified chains.
 * A turn must share a retained junction, use two open directions and have two usable bearings.
 * Positive angles turn counterclockwise in XY. Straight is zero and exact reversal is +pi.
 * Supply whichever pairs matter, including U-turns if desired. A malformed partition suppresses
 * all pair results. For a well-formed partition, invalidCount counts rejected pairs.
 * A near reversal whose determinant sign exceeds the exact predicate's exponent span is
 * also rejected.
 * status.complete certifies the partition, all requested turns and the upstream chain result.
 * A partial chain input can still yield valid rows for pairs inside its available prefix.
 *
 * Compile-time: view extents. Per-frame: all contents, including the chain count and certificate.
 */
export class GPUStreetTurnAngles implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = TURN_COMMAND_NODE_ALLOWANCE;
  private readonly props: GPUStreetTurnAnglesProps;

  constructor(props: GPUStreetTurnAnglesProps) {
    const {
      id = 'street-turn-angles',
      turnOffsets,
      turnPairs,
      streets,
      output
    } = captureConstructionFields(props, ['id', 'turnOffsets', 'turnPairs', 'streets', 'output']);
    this.id = id;
    validateRequirement(id, Boolean(streets), 'streets is required');
    const {status: streetStatus, ...streetColumns} = captureConstructionFields(streets, [
      'chainNodes',
      'chainCosts',
      'endpointBearings',
      'status'
    ]);
    validateRequirement(id, Boolean(streetStatus), 'streets.status is required');
    const capturedStreetStatus = captureConstructionFields(streetStatus, CHAIN_STATUS_FIELDS);
    validateRequirement(id, Boolean(output), 'output is required');
    const {status, ...columns} = captureConstructionFields(output, [
      'signedAngles',
      'validCount',
      'sum',
      'mean',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(status), 'output.status is required');
    const capturedStatus = captureWritableStatusFields(id, status, STATUS_FIELDS);
    const identity = {id, contributor: OPERATION};
    for (const [path, view, format] of [
      ['turnOffsets', turnOffsets, 'uint32'],
      ['turnPairs', turnPairs, 'uint32x2'],
      ['streets.chainNodes', streetColumns.chainNodes, 'uint32x2'],
      ['streets.chainCosts', streetColumns.chainCosts, 'float32x2'],
      ['streets.endpointBearings', streetColumns.endpointBearings, 'float32x4'],
      ['output.signedAngles', columns.signedAngles, 'float32'],
      ['output.validCount', columns.validCount, 'uint32'],
      ['output.sum', columns.sum, 'float32'],
      ['output.mean', columns.mean, 'float32'],
      ['output.validity', columns.validity, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], identity, path);
    }
    const chainCapacity = streetColumns.chainNodes.length;
    const turnCount = turnPairs.length;
    const groupCount = turnOffsets.length - 1;
    validateCapacity(id, 'turnOffsets rows', turnOffsets.length, 2, MAXIMUM_STREET_TURN_COUNT + 1);
    validateCapacity(id, 'turnPairs rows', turnCount, 0, MAXIMUM_STREET_TURN_COUNT);
    validateCapacity(id, 'streets.chainNodes rows', chainCapacity, 0, MAXIMUM_STREET_EDGE_COUNT);
    validateViewLength(id, 'streets.chainCosts', streetColumns.chainCosts, chainCapacity);
    validateViewLength(
      id,
      'streets.endpointBearings',
      streetColumns.endpointBearings,
      chainCapacity
    );
    validateViewLength(id, 'output.signedAngles', columns.signedAngles, turnCount);
    validateViewLength(id, 'output.validCount', columns.validCount, groupCount);
    validateViewLength(id, 'output.sum', columns.sum, groupCount);
    validateViewLength(id, 'output.mean', columns.mean, groupCount);
    validateViewLength(id, 'output.validity', columns.validity, groupCount);
    for (const field of CHAIN_STATUS_FIELDS) {
      const path = `streets.status.${field}`;
      const view = capturedStreetStatus[field];
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }
    for (const field of STATUS_FIELDS) {
      const path = `output.status.${field}`;
      const view = capturedStatus[field];
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }

    this.props = {
      turnOffsets,
      turnPairs,
      streets: {...streetColumns, status: capturedStreetStatus},
      output: {...columns, status: capturedStatus}
    };
    validateNetworkWritableViews(id, this.props.output, [
      {outputs: {signedAngles: columns.signedAngles}},
      {outputs: {validCount: columns.validCount}},
      {
        inputs: {validCount: columns.validCount},
        outputs: {sum: columns.sum, mean: columns.mean, validity: columns.validity}
      },
      {outputs: {inputIncomplete: capturedStatus.inputIncomplete}},
      {
        inputs: {inputIncomplete: capturedStatus.inputIncomplete},
        outputs: {complete: capturedStatus.complete, invalidCount: capturedStatus.invalidCount}
      }
    ]);
    validateNetworkOutputsDisjointFromInputs(
      id,
      [...Object.values(columns), ...Object.values(capturedStatus)],
      [
        turnOffsets,
        turnPairs,
        ...Object.values(streetColumns),
        ...Object.values(capturedStreetStatus)
      ]
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {turnOffsets, turnPairs, streets, output} = this.props;
    const {chainNodes, chainCosts, endpointBearings, status: streetStatus} = streets;
    const {signedAngles, validCount, sum, mean, validity, status} = output;
    const chainCapacity = chainNodes.length;
    const turnCount = turnPairs.length;
    const groupCount = turnOffsets.length - 1;
    const views = [
      turnOffsets,
      turnPairs,
      chainNodes,
      chainCosts,
      endpointBearings,
      ...Object.values(streetStatus),
      signedAngles,
      validCount,
      sum,
      mean,
      validity,
      ...Object.values(status)
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateNetworkViewBindings(
      id,
      graph,
      views.filter(view => view.length !== 0),
      {
        'normalized turn offsets': turnOffsets.length * 4,
        'prepared turn values': turnCount * 4,
        'turn group sums': groupCount * 4
      }
    );

    const flags = createTransientView(graph, `${id}-flags`, 'uint32', 1);
    const safeOffsets = createTransientView(
      graph,
      `${id}-safe-offsets`,
      'uint32',
      turnOffsets.length
    );
    const angleSum = createTransientView(graph, `${id}-angle-sum`, 'float32', groupCount);
    const globalValid = createTransientView(graph, `${id}-global-valid`, 'uint32', 1);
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
          getWGSLKernelBinding('streetOffsets', turnOffsets),
          getWGSLKernelBinding('flags', flags, 'atomic')
        ],
        invocationCount: turnOffsets.length,
        declarations: `${STREET_LAYOUT_INVALID_WGSL}
const STREET_COUNT: u32 = ${groupCount}u;
const SEGMENT_COUNT: u32 = ${turnCount}u;`,
        body: VALIDATE_STREET_OFFSETS_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-normalize-offsets`,
        operation: OPERATION,
        variant: 'normalize-offsets',
        bindings: [
          getWGSLKernelBinding('streetOffsets', turnOffsets),
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('safeOffsets', safeOffsets, 'read_write')
        ],
        invocationCount: turnOffsets.length,
        declarations: STREET_LAYOUT_INVALID_WGSL,
        body: NORMALIZE_STREET_OFFSETS_WGSL
      })
    ];

    if (turnCount === 0 || chainCapacity === 0) {
      nodes.push(
        ...(
          [
            ['valid-count', validCount, 'u32', '0u'],
            ['angle-sum', angleSum, 'f32', '0.0'],
            ['global-valid', globalValid, 'u32', '0u']
          ] as const
        ).map(([name, view, type, value]) =>
          createFillNode(graph, {
            id: `${id}-empty-${name}`,
            operation: OPERATION,
            view,
            type,
            value
          })
        )
      );
      if (turnCount !== 0) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-empty-signed-angles`,
            operation: OPERATION,
            variant: 'empty-angles',
            bindings: [getWGSLKernelBinding('signedAngles', signedAngles, 'read_write')],
            invocationCount: turnCount,
            declarations: GET_NAN_WGSL,
            body: 'signedAngles[signedAnglesOffset + index] = getNaN();'
          })
        );
      }
    } else {
      const validPairs = createTransientView(graph, `${id}-valid-pairs`, 'uint32', turnCount);
      const absoluteAngles = createTransientView(
        graph,
        `${id}-absolute-angles`,
        'float32',
        turnCount
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-evaluate-turns`,
          operation: OPERATION,
          variant: 'evaluate-turns',
          bindings: [
            getWGSLKernelBinding('turnPairs', turnPairs),
            getWGSLKernelBinding('chainNodes', chainNodes),
            getWGSLKernelBinding('chainCosts', chainCosts),
            getWGSLKernelBinding('endpointBearings', endpointBearings),
            getWGSLKernelBinding('chainCount', streetStatus.count),
            getWGSLKernelBinding('flags', flags),
            getWGSLKernelBinding('signedAngles', signedAngles, 'read_write')
          ],
          invocationCount: turnCount,
          declarations: `const CHAIN_CAPACITY: u32 = ${chainCapacity}u;\n${STREET_TURN_ANGLES_DECLARATIONS}`,
          body: STREET_TURN_ANGLES_WGSL
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-prepare-totals`,
          operation: OPERATION,
          variant: 'prepare-totals',
          bindings: [
            getWGSLKernelBinding('signedAngles', signedAngles),
            getWGSLKernelBinding('validPairs', validPairs, 'read_write'),
            getWGSLKernelBinding('absoluteAngles', absoluteAngles, 'read_write')
          ],
          invocationCount: turnCount,
          declarations: PREPARE_STREET_ANGLE_TOTALS_DECLARATIONS,
          body: PREPARE_STREET_ANGLE_TOTALS_WGSL
        }),
        ...new GPUSegmentedReduction({
          id: `${id}-reduce-valid-count`,
          operation: 'sum',
          segmentOffsets: safeOffsets,
          input: validPairs,
          output: validCount
        }).getCommandNodes(graph),
        ...new GPUSegmentedReduction({
          id: `${id}-reduce-angle-sum`,
          operation: 'sum',
          segmentOffsets: safeOffsets,
          input: absoluteAngles,
          output: angleSum
        }).getCommandNodes(graph),
        ...new GPUReduction({
          id: `${id}-reduce-global-valid`,
          operation: 'sum',
          input: validPairs,
          output: globalValid
        }).getCommandNodes(graph)
      );
    }

    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-groups`,
        operation: OPERATION,
        variant: 'publish-groups',
        bindings: [
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('validCount', validCount),
          getWGSLKernelBinding('angleSum', angleSum),
          getWGSLKernelBinding('sum', sum, 'read_write'),
          getWGSLKernelBinding('mean', mean, 'read_write'),
          getWGSLKernelBinding('validity', validity, 'read_write')
        ],
        invocationCount: groupCount,
        declarations: PUBLISH_STREET_ANGLE_TOTALS_DECLARATIONS,
        body: PUBLISH_STREET_ANGLE_TOTALS_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-input-status`,
        operation: OPERATION,
        variant: 'publish-input-status',
        bindings: [
          getWGSLKernelBinding('chainCount', streetStatus.count),
          getWGSLKernelBinding('requiredCount', streetStatus.requiredCount),
          getWGSLKernelBinding('inputOverflow', streetStatus.overflow),
          getWGSLKernelBinding('inputInvalidCount', streetStatus.invalidCount),
          getWGSLKernelBinding('inputComplete', streetStatus.complete),
          getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write')
        ],
        invocationCount: 1,
        declarations: `const CHAIN_CAPACITY: u32 = ${chainCapacity}u;`,
        body: `
  let liveCount = chainCount[chainCountOffset];
  let incomplete = inputComplete[inputCompleteOffset] != 1u ||
    liveCount > CHAIN_CAPACITY || liveCount != requiredCount[requiredCountOffset] ||
    inputOverflow[inputOverflowOffset] != 0u || inputInvalidCount[inputInvalidCountOffset] != 0u;
  inputIncomplete[inputIncompleteOffset] = select(0u, 1u, incomplete);`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: 'publish-status',
        bindings: [
          getWGSLKernelBinding('flags', flags),
          getWGSLKernelBinding('globalValid', globalValid),
          getWGSLKernelBinding('inputIncomplete', status.inputIncomplete),
          getWGSLKernelBinding('complete', status.complete, 'read_write'),
          getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
        ],
        invocationCount: 1,
        declarations: `${STREET_LAYOUT_INVALID_WGSL}
const TURN_COUNT: u32 = ${turnCount}u;`,
        body: `
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  let rejected = select(0u, TURN_COUNT - globalValid[globalValidOffset], layoutValid);
  invalidCount[invalidCountOffset] = rejected;
  complete[completeOffset] = select(0u, 1u,
    layoutValid && inputIncomplete[inputIncompleteOffset] == 0u && rejected == 0u);`
      })
    );
    return nodes;
  }
}
