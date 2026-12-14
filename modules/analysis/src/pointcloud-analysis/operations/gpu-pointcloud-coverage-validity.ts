// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateGraphPorts,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getPointCloudKernelNodes, validatePointCloudPackedViews} from './pointcloud-kernel-nodes';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';

/** Coverage mask for a canopy height above the finite float32 range. */
export const GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW = 4;

/**
 * Convert ground-coverage bit 2 to uint32 seed flags (0 or 1), in the coverage cell-row domain.
 * Writes every row, including zero-elevation ground. Only the caller's single output is needed;
 * use GPUPointCloudCoverageValidity when all three raster-validity outputs are wanted.
 */
export function createGroundSeedCoverageNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  coverage: GraphDataView<'uint32'>,
  output: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const id = 'pointcloud-ground-seed-coverage';
  validateGraphPorts(
    id,
    {coverage, output},
    {
      coverage: {required: true, viewType: 'data', formats: ['uint32']},
      output: {required: true, viewType: 'data', formats: ['uint32']}
    }
  );
  validateViewLength(id, 'output', output, coverage.length);
  validatePointCloudPackedViews(id, {coverage}, {output});
  validateGraphChunkBindingRanges(graph, id, {coverage, output});
  return createWGSLKernelNode(graph, {
    id: `${id}-${output.buffer.id}-${output.byteOffset}`,
    operation: 'GPUPointCloudCoverageValidity',
    invocationCount: coverage.length,
    bindings: [
      {name: 'coverage', view: coverage, type: 'u32', access: 'read'},
      {name: 'output', view: output, type: 'u32', access: 'read_write'}
    ],
    body: 'output[outputOffset + index] = select(0u, 1u, (coverage[coverageOffset + index] & 2u) != 0u);'
  });
}

export type GPUPointCloudCoverageValidityOutput = {
  surfaceValidity: GraphDataView<'uint32'>;
  terrainValidity: GraphDataView<'uint32'>;
  canopyValidity: GraphDataView<'uint32'>;
};
export type GPUPointCloudCoverageValidityProps = {
  id?: string;
  coverage: GraphDataView<'uint32'>;
  output: GPUPointCloudCoverageValidityOutput;
};

const CONSTRUCTION_FIELDS = [
  'id',
  'coverage',
  'output'
] as const satisfies readonly (keyof GPUPointCloudCoverageValidityProps)[];
const OUTPUT_FIELDS = [
  'surfaceValidity',
  'terrainValidity',
  'canopyValidity'
] as const satisfies readonly (keyof GPUPointCloudCoverageValidityProps['output'])[];

type GPUPointCloudCoverageValiditySnapshot = Readonly<
  Pick<
    GPUPointCloudCoverageValidityProps,
    Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output'>
  > & {
    output: Readonly<
      Pick<GPUPointCloudCoverageValidityProps['output'], (typeof OUTPUT_FIELDS)[number]>
    >;
  }
>;

/** Convert coverage bits to per-cell raster validity. Canopy requires ground and no overflow.
 * Every output has the coverage row domain. Zero ground elevation remains valid. All rows are written.
 */
export class GPUPointCloudCoverageValidity implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUPointCloudCoverageValiditySnapshot;
  constructor(inputProps: GPUPointCloudCoverageValidityProps) {
    const props = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = props.id ?? 'gpu-pointcloud-coverage-validity';
    validateGraphPorts(this.id, props, {
      coverage: {required: true, viewType: 'data', formats: ['uint32']},
      'output.surfaceValidity': {required: true, viewType: 'data', formats: ['uint32']},
      'output.terrainValidity': {required: true, viewType: 'data', formats: ['uint32']},
      'output.canopyValidity': {required: true, viewType: 'data', formats: ['uint32']}
    });
    this.props = Object.freeze({
      ...props,
      output: captureConstructionFields(props.output, OUTPUT_FIELDS)
    });
    for (const [name, view] of Object.entries(this.props.output))
      validateViewLength(this.id, name, view, props.coverage.length);
    validatePointCloudPackedViews(this.id, {coverage: props.coverage}, this.props.output);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getPointCloudKernelNodes(graph, {
      id: this.id,
      length: this.props.coverage.length,
      inputs: {coverage: this.props.coverage},
      outputs: this.props.output,
      body: `let flags = readCoverage(index);
writeSurfaceValidity(index, u32((flags & 1u) != 0u));
let hasGround = (flags & 2u) != 0u;
writeTerrainValidity(index, u32(hasGround));
writeCanopyValidity(index, u32(hasGround && (flags & ${GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW}u) == 0u));`
    });
  }
}
