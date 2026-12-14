// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createGPUComputationRecord,
  getGPUComputationAdapter,
  type GPUComputationAttributes,
  type GPUComputationRecord
} from '@luma-contributors/analysis/computation-record';
import {definePipeline, type Pipeline} from '../core/pipeline';

export type PipelineRecordOptions<Setup, Input> = {
  /** Stable identifier for the analysis operation. */
  id: string;
  domain: string;
  /** Change this whenever the pipeline's numerical implementation changes. */
  implementationRevision?: string;
  /** Return only reproducible scalar metadata. Never download columns here. */
  describe(
    setup: Setup,
    input: Input
  ): {
    datasetVersion: string;
    parameters: GPUComputationAttributes;
    seed?: number | string;
  };
};

export type RecordedPipelineResult<Output> = {
  /** The original live pipeline result, with unchanged ownership and lifetime. */
  output: Output;
  /** An independent, serializable intent record. */
  record: GPUComputationRecord;
};

/**
 * Define once above React. All subscribers to this definition share one intent record per run.
 * No GPU timing, capture or output inspection is performed.
 */
export function withPipelineRecord<Setup, Input, Output>(
  pipeline: Pipeline<Setup, Input, Output>,
  options: PipelineRecordOptions<Setup, Input>
): Pipeline<Setup, Input, RecordedPipelineResult<Output>> {
  const {id, domain, implementationRevision, describe} = options;
  if (!id.trim() || !domain.trim()) {
    throw new Error('Pipeline records require a nonempty id and domain');
  }
  const nodeId = JSON.stringify([domain, id]);
  return definePipeline({
    setupKey: setup => pipeline.setupKey?.(setup) ?? [setup],
    inputKey: input => pipeline.inputKey?.(input) ?? [input],
    async create(device, setup) {
      const adapter = getGPUComputationAdapter(device);
      const session = await pipeline.create(device, setup);
      return {
        async run(input) {
          // Snapshot metadata before submission, including when the operation is asynchronous.
          const {datasetVersion, parameters, seed} = describe(setup, input);
          const record = createGPUComputationRecord({
            id,
            domains: [domain],
            implementationRevision,
            datasetVersion,
            parameters,
            seed,
            adapter,
            graphs: [
              {
                id: 'intent',
                domain,
                form: 'intent',
                nodes: [
                  {
                    id: nodeId,
                    label: id,
                    namespace: '',
                    kind: 'operation',
                    op: id,
                    reads: [],
                    writes: [],
                    attrs: {}
                  }
                ],
                edges: []
              }
            ]
          });
          const output = await session.run(input);
          return {output, record};
        },
        destroy: () => session.destroy()
      };
    }
  });
}
