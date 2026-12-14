// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  getWatershedSeamEvidenceBody,
  WATERSHED_SEAM_STATUS_BODY,
  WATERSHED_SEAM_TABLE_VALIDATION_BODY
} from './watershed-seam-evidence-kernels';

const OPERATION = 'GPURasterWatershedSeamEvidence';
// The bounded search and raster dispatch both address rows with uint32 indices.
const MAXIMUM_CELL_COUNT = 0xffffffff;
// There are only this many distinct nonreserved, positive watershed labels.
const MAXIMUM_MARKER_COUNT = 0xfffffffd;
const STORAGE_BINDING_COUNT = 6;

export type GPURasterWatershedSeamEvidenceOutput = {
  /** Row-major global marker IDs. Zero is valid. 0xffffffff means no evidence. */
  keys: GraphDataView<'uint32'>;
  /** One for each resolved local basin cell, even if it has no known global marker. */
  validity: GraphDataView<'uint32'>;
  /** Complete certifies a converged input partition and a well-formed supplied marker table. */
  status: {complete: GPUStatusScalar};
};

export type GPURasterWatershedSeamEvidenceProps = {
  id?: string;
  /** Packed, halo-free tile-core watershed labels in row-major order. */
  labels: GraphDataView<'uint32'>;
  /** The watershed's one-word convergence status for these labels. */
  inputComplete: GPUStatusScalar;
  /**
   * Strictly increasing local watershed labels in [1, 0xfffffffd]. May be empty.
   * Each mapping applies to every occurrence of its label within the tile.
   */
  markerLabels: GraphDataView<'uint32'>;
  /** Parallel to markerLabels. Use 0xffffffff for an unknown identity or omit its table row. */
  globalMarkerIds: GraphDataView<'uint32'>;
  output: GPURasterWatershedSeamEvidenceOutput;
};

/**
 * Converts one marked watershed tile's resolved labels to globally comparable seam evidence.
 * The caller supplies the same identity for a shared marker wherever it appears. Assign distinct
 * local labels before flooding to markers in one tile that require different evidence, including a
 * known marker and an unknown marker. The lookup only sees the resulting label. Pass `keys` as
 * `seamEvidence.values` in `watershed-equivalence` mode, `validity` as the seam label band's
 * validity, and `status.complete` as the seam tile's `inputComplete`. Reuse the original labels.
 * Zero, 0xfffffffe (unresolved) and 0xffffffff (missing) are excluded as local labels. Fixed
 * marker pixels that the watershed resolves even on budget exit can still supply evidence, but
 * `complete` is zero. Unknown identities carry no evidence. A malformed marker table suppresses
 * the whole tile's keys and clears `complete`, while retaining the resolved local cells.
 *
 * Compile-time: ID, view shapes and layouts. Per-frame: contents of every input view.
 * Validates the sparse marker table in parallel, then looks up one key per cell.
 * Graph-owned scratch is one word for table validation.
 */
export class GPURasterWatershedSeamEvidence implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: GPURasterWatershedSeamEvidenceProps;
  private readonly views: readonly GraphDataView[];

  constructor(inputProps: GPURasterWatershedSeamEvidenceProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'labels',
      'inputComplete',
      'markerLabels',
      'globalMarkerIds',
      'output'
    ]);
    const id = captured.id ?? 'raster-watershed-seam-evidence';
    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must contain keys, validity and status'
    );
    const output = captureConstructionFields(captured.output, ['keys', 'validity', 'status']);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must contain a one-row uint32 complete view'
    );
    const status = captureWritableStatusFields(id, output.status, ['complete']);
    const {labels, inputComplete, markerLabels, globalMarkerIds} = captured;
    const inputs = {labels, inputComplete, markerLabels, globalMarkerIds};
    const keyOutputs = {
      'output.keys': output.keys,
      'output.validity': output.validity
    };
    const outputs = {...keyOutputs, 'output.status.complete': status.complete};
    const ports = {...inputs, ...outputs};
    for (const [path, view] of Object.entries(ports)) {
      validateSinglePackedView(view, ['uint32'], {id, contributor: OPERATION}, path);
    }
    validateCapacity(id, 'labels.length', labels.length, 1, MAXIMUM_CELL_COUNT);
    validateCapacity(id, 'markerLabels.length', markerLabels.length, 0, MAXIMUM_MARKER_COUNT);
    validateViewLength(id, 'globalMarkerIds', globalMarkerIds, markerLabels.length);
    validateViewLength(id, 'inputComplete', inputComplete, 1);
    validateViewLength(id, 'output.keys', output.keys, labels.length);
    validateViewLength(id, 'output.validity', output.validity, labels.length);
    validateViewLength(id, 'output.status.complete', status.complete, 1);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    // The status has its own dispatch and can share an alignment window with either result plane.
    validateDisjointWritableViews(id, keyOutputs, {strictAlignedBindings: true});

    this.id = id;
    this.props = Object.freeze({...captured, output: Object.freeze({...output, status})});
    this.views = Object.values(ports);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {labels, inputComplete, markerLabels, globalMarkerIds, output} = this.props;
    const cellCount = labels.length;
    const markerCount = markerLabels.length;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateRasterStorageBindings(graph, id, this.views, {
      'search errors': Uint32Array.BYTES_PER_ELEMENT
    });

    // Search and gather share a dispatch and use disjoint views of this allocation.
    const errors = createContributorTransientView(
      graph,
      `${id}-internal-search-errors`,
      'uint32',
      1
    );
    const tableValidation =
      markerCount > 0
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-validate-marker-table`,
              operation: OPERATION,
              invocationCount: markerCount,
              bindings: [
                {name: 'markerLabels', view: markerLabels, type: 'u32', access: 'read'},
                {name: 'errors', view: errors, type: 'atomic<u32>', access: 'read_write'}
              ],
              body: WATERSHED_SEAM_TABLE_VALIDATION_BODY
            })
          ]
        : [];
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-clear-search-errors`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [{name: 'errors', view: errors, type: 'u32', access: 'read_write'}],
        body: 'errors[errorsOffset] = 0u;'
      }),
      ...tableValidation,
      createWGSLKernelNode(graph, {
        id: `${id}-publish-keys`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          {name: 'labels', view: labels, type: 'u32', access: 'read'},
          {name: 'markerLabels', view: markerLabels, type: 'u32', access: 'read'},
          {name: 'globalMarkerIds', view: globalMarkerIds, type: 'u32', access: 'read'},
          {name: 'errors', view: errors, type: 'u32', access: 'read'},
          {name: 'keys', view: output.keys, type: 'u32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        declarations: getBinarySearchWGSL('markerLabels'),
        body: getWatershedSeamEvidenceBody(markerCount)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'inputComplete', view: inputComplete, type: 'u32', access: 'read'},
          {name: 'errors', view: errors, type: 'u32', access: 'read'},
          {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
        ],
        body: WATERSHED_SEAM_STATUS_BODY
      })
    ];
  }
}
