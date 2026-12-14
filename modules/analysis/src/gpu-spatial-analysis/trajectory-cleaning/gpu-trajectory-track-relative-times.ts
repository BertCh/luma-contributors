// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureContributorProps,
  snapshotConstructionTemporalContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateTrajectoryBindings,
  validateTrajectoryOutputRanges
} from '../trajectory-analysis/trajectory-binding-validation';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {resolveGPUTrajectoryTemporalContext} from '../trajectory-analysis/trajectory-common';
import {getTrackSearchSource} from '../trajectory-analysis/trajectory-metrics-kernels';
import type {GPUTemporalContext} from '../../analysis-core/contracts/index';
import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TIME_WORDS_WGSL} from '../../dataframe-analysis/time-window-filter/time-words';

const OPERATION = 'GPUTrajectoryTrackRelativeTimes';

/** Properties for {@link GPUTrajectoryTrackRelativeTimes}. */
export type GPUTrajectoryTrackRelativeTimesProps = {
  /** Prefix for generated node IDs. Defaults to `'trajectory-track-relative-times'`. */
  id?: string;
  /** Int64 word timestamps, `(low, high)` per row. */
  timestamps: GraphDataView<'uint32x2'>;
  /** Nondecreasing track-to-row offsets with one terminal entry. Clamped to the row count. */
  trackOffsets: GraphDataView<'uint32'>;
  /** Optional declaration of `timestamps`; must be `int64-words`. */
  temporalContext?: GPUTemporalContext;
  /** Caller-owned `float32` output: ticks after the first row of each track. */
  output: GraphDataView<'float32'>;
};

/**
 * Int64 word timestamps to `float32` ticks after each track's own first row. Differences are taken
 * exactly on the words, so a track is exact while it spans fewer than 2^24 ticks and has a relative
 * error below 2^-23 beyond. Its output is the float32 time column that time-ratio simplification
 * (`GPULineSimplification` `metric: 'time-ratio'`) and other float32 trajectory paths read.
 * Each row finds its track by binary search. Output rows outside the offset ranges stay untouched.
 */
export class GPUTrajectoryTrackRelativeTimes implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUTrajectoryTrackRelativeTimesProps;

  constructor(inputProps: GPUTrajectoryTrackRelativeTimesProps) {
    const {id, props} = captureContributorProps(inputProps, 'trajectory-track-relative-times', {
      timestamps: true,
      trackOffsets: true,
      temporalContext: snapshotConstructionTemporalContext,
      output: true
    });
    this.id = id;
    this.props = props;
    validateSinglePackedView(props.timestamps, ['uint32x2'], `${id} timestamps`);
    validateSinglePackedView(props.trackOffsets, ['uint32'], `${id} trackOffsets`);
    validateSinglePackedView(props.output, ['float32'], `${id} output`);
    validateViewLength(id, 'output', props.output, props.timestamps.length);
    validateRequirement(
      id,
      props.trackOffsets.length >= 1,
      'trackOffsets must contain at least one terminal row'
    );
    resolveGPUTrajectoryTemporalContext(id, props.timestamps, props.temporalContext);
    validateTrajectoryOutputRanges(this.id, this.props.output);
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output],
      [props.timestamps, props.trackOffsets]
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {timestamps, trackOffsets, output} = props;
    validateGraphViewsBelongToGraph(id, graph, [timestamps, trackOffsets, output]);
    const rowCount = timestamps.length;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'timestamps',
      rowCount * 8,
      'split the tracks over several graphs'
    );
    validateTrajectoryBindings(graph, this.id, this.props);
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-convert`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'timestamps', view: timestamps, type: 'u32', access: 'read'},
          {name: 'trackOffsets', view: trackOffsets, type: 'u32', access: 'read'},
          {name: 'relative', view: output, type: 'f32', access: 'read_write'}
        ],
        declarations: `${TIME_WORDS_WGSL}
${getTrackSearchSource(trackOffsets.length - 1)}
fn timeWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}`,
        body: `let track = findTrack(index);
  if (track == NO_TRACK) {
    return;
  }
  // The found start is <= index; offsets past rowCount cannot own a dispatched row.
  let first = trackOffsets[trackOffsetsOffset + track];
  relative[relativeOffset + index] = timeWordsDifferenceToF32(timeWords(index), timeWords(first));`
      })
    ];
  }
}
