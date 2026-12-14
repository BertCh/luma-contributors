// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUVector, getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter,
  submitGPUCommandGraphWithTimings,
  type GPUAnalysisChoice,
  type GPUComputationCapture,
  type GPUComputationFormulaRef,
  type GPUComputationKeySpace
} from '@luma-contributors/analysis/computation-record';
import {mergeGPUCoreFormulaRefsForGraphs} from '../../computation-views/packs/gpu-core/formulas';
import {
  addLensViewSnapshot,
  destroyLensResources,
  getLensRecordSourceText,
  readLensRunMetrics,
  readLensViewSnapshot
} from '../lens-view-snapshot';
import type {LensScenarioResult, LensScenarioRunOptions} from '../types';
import {assertValidLensRecord, assertValidLensSidecars} from '../validate-lens-record';

type ColumnFormat = 'float32' | 'float32x3' | 'uint32';
type ColumnMetadata = Pick<GPUComputationCapture, 'meaning' | 'geometry'> & {
  keySpace: string;
};
type Column = ColumnMetadata & {buffer: Buffer; role: 'input' | 'output'};

export type SeamLensGraph = {
  graph: GPUCommandGraph<undefined>;
  views: Readonly<Record<string, GraphDataView>>;
  formulaNodeId: string;
  operator?: {nodeIds: ReadonlySet<string>; kernelOperation: string; element: string};
};

// Start with values outside either fixture's output range so skipped writes remain observable.
export const SEAM_LENS_FLOAT_SENTINEL = 12345.5;
export const SEAM_LENS_UINT_SENTINEL = 0xffffffff;

/** Owns the caller buffers and any operation resources for one scenario invocation. */
export class SeamLensSession {
  readonly columns = new Map<string, Column>();
  private readonly resources: {destroy(): void}[] = [];

  constructor(readonly device: Device) {}

  input<Format extends ColumnFormat>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array,
    metadata: ColumnMetadata
  ) {
    return this.allocate(name, format, data, 'input', metadata);
  }

  output<Format extends ColumnFormat>(
    name: string,
    format: Format,
    length: number,
    metadata: ColumnMetadata
  ) {
    const components = getGPUVectorFormatInfo(format).components;
    const data =
      format === 'uint32'
        ? new Uint32Array(length).fill(SEAM_LENS_UINT_SENTINEL)
        : new Float32Array(length * components).fill(SEAM_LENS_FLOAT_SENTINEL);
    return this.allocate(name, format, data, 'output', metadata);
  }

  own(resource: {destroy(): void}): void {
    this.resources.push(resource);
  }

  destroy(): void {
    destroyLensResources(this.resources.splice(0).reverse());
  }

  private allocate<Format extends ColumnFormat>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array,
    role: Column['role'],
    metadata: ColumnMetadata
  ): {format: Format; vector: GPUVector<Format>} {
    const buffer = this.device.createBuffer({
      id: name,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    this.own(buffer);
    this.columns.set(name, {...metadata, buffer, role});
    const vector = new GPUVector({
      type: 'buffer',
      name,
      format,
      buffer,
      length: data.length / getGPUVectorFormatInfo(format).components,
      ownsBuffer: false
    });
    return {format, vector};
  }
}

type SeamLensRecordLayout = {
  id: string;
  domain: string;
  datasetVersion: string;
  formula: GPUComputationFormulaRef;
  keySpaces: readonly GPUComputationKeySpace[];
  datum: GPUComputationKeySpace;
  choices: readonly GPUAnalysisChoice[];
};

/** Records a single observed submission, with the underlying buffers owned by the session. */
export async function runSeamLens(
  device: Device,
  layout: SeamLensRecordLayout,
  build: (session: SeamLensSession) => Promise<SeamLensGraph>,
  {signal}: LensScenarioRunOptions = {}
): Promise<LensScenarioResult> {
  signal?.throwIfAborted();
  const session = new SeamLensSession(device);
  try {
    const {graph, views, operator, formulaNodeId} = await build(session);
    const snapshot = addLensViewSnapshot(graph, device, {id: layout.id, views});
    let compiled: ReturnType<typeof graph.compile> | undefined;
    try {
      compiled = graph.compile();
      const graphId = `${layout.id}-compiled`;
      const description = describeGPUCommandGraph(compiled, {
        graphId,
        domain: layout.domain,
        graph,
        sourceText: getLensRecordSourceText(layout.id)
      });
      const recordedGraph = {
        ...description.graph,
        nodes: description.graph.nodes.map(node => ({
          ...node,
          ...(operator && operator.kernelOperation === node.op && operator.nodeIds.has(node.id)
            ? {op: operator.element}
            : {}),
          ...(node.id === formulaNodeId ? {formula: layout.formula.id} : {})
        }))
      };
      const {datum} = layout;
      const record = createGPUComputationRecord({
        id: layout.id,
        adapter: getGPUComputationAdapter(device),
        domains: [layout.domain],
        graphs: [{...description, graph: recordedGraph}],
        axes: {
          axes: [
            {id: 'entity', label: datum.label, kind: 'data', keySpace: datum.id, size: datum.size}
          ],
          keySpaces: layout.keySpaces,
          relations: []
        },
        formulas: mergeGPUCoreFormulaRefsForGraphs([description], [layout.formula]),
        choices: layout.choices,
        datasetVersion: layout.datasetVersion
      });
      assertValidLensRecord(record);
      signal?.throwIfAborted();
      const submission = submitGPUCommandGraphWithTimings(device, compiled, {
        parameters: undefined,
        coalesceComputePasses: false
      });
      const metrics = await readLensRunMetrics(submission, {
        runId: record.runId,
        executionId: record.executionId,
        graphId,
        taps: 1
      });
      const snapshots = await readLensViewSnapshot(snapshot, {graphId});
      signal?.throwIfAborted();
      const captures = createGPUComputationCaptures({
        runId: record.runId,
        executionId: record.executionId,
        snapshots: snapshots.map(capture => {
          const {keySpace, role, meaning, geometry} = session.columns.get(capture.name)!;
          return {...capture, keySpace, role, meaning, ...(geometry && {geometry})};
        })
      });
      assertValidLensSidecars(record, {metrics: [metrics], captures});
      return {...record, metrics: [metrics], captures};
    } finally {
      destroyLensResources(compiled ? [compiled, snapshot.arena] : [snapshot.arena]);
    }
  } finally {
    session.destroy();
  }
}
