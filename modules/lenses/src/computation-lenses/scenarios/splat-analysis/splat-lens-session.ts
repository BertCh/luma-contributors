// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter,
  submitGPUCommandGraphWithTimings,
  type GPUAnalysisChoice,
  type GPUComputationCapture,
  type GPUComputationKeySpace
} from '@luma-contributors/analysis/computation-record';
import {mergeGPUCoreFormulaRefsForGraphs} from '../../../computation-views/packs/gpu-core/formulas';
import {
  addLensViewSnapshot,
  destroyLensResources,
  getLensRecordSourceText,
  LensCommandGraph,
  readLensRunMetrics,
  readLensViewSnapshot
} from '../../lens-view-snapshot';
import type {LensScenarioResult, LensScenarioRunOptions} from '../../types';
import {assertValidLensRecord, assertValidLensSidecars} from '../../validate-lens-record';
import {getSplatLensFormula, SPLAT_COMPUTATION_PACK_ID, type SplatLensOperator} from './pack';

const SPLAT_LENS_COMPONENTS = {float32: 1, float32x3: 3, float32x4: 4, uint32: 1} as const;
type SplatLensFormat = keyof typeof SPLAT_LENS_COMPONENTS;
type LensValues = Float32Array | Uint32Array;
type ColumnMetadata = Pick<GPUComputationCapture, 'meaning' | 'geometry'> & {keySpace: string};
type Column = ColumnMetadata & {
  buffer: Buffer;
  view: GraphDataView;
  role: 'input' | 'output';
};

/** The fixture describes columns while the session owns their backing buffers. */
export class SplatLensSession {
  readonly columns = new Map<string, Column>();
  private readonly buffers: Buffer[] = [];

  constructor(readonly graph: GPUCommandGraph<undefined>) {}

  input<Format extends SplatLensFormat>(
    name: string,
    format: Format,
    values: LensValues,
    metadata: ColumnMetadata
  ): GraphDataView<Format> {
    return this.allocate(name, format, values, 'input', metadata);
  }

  output<Format extends SplatLensFormat>(
    name: string,
    format: Format,
    length: number,
    metadata: ColumnMetadata
  ): GraphDataView<Format> {
    const values =
      format === 'uint32'
        ? new Uint32Array(length)
        : new Float32Array(length * SPLAT_LENS_COMPONENTS[format]);
    return this.allocate(name, format, values, 'output', metadata);
  }

  destroy(): void {
    destroyLensResources(this.buffers.splice(0));
  }

  private allocate<Format extends SplatLensFormat>(
    name: string,
    format: Format,
    values: LensValues,
    role: Column['role'],
    metadata: ColumnMetadata
  ): GraphDataView<Format> {
    const buffer = this.graph.device.createBuffer({
      id: name,
      data: values,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    this.buffers.push(buffer);
    const handle = this.graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = this.graph.createDataView(handle, {
      format,
      length: values.length / SPLAT_LENS_COMPONENTS[format]
    });
    this.columns.set(name, {...metadata, role, view, buffer});
    return view;
  }
}

type SplatLensLayout = {
  keySpaces: readonly GPUComputationKeySpace[];
  datum: GPUComputationKeySpace;
  choices: readonly GPUAnalysisChoice[];
};

/** Compiles the fixture once and observes its caller-owned views at the end of one submission. */
export async function runSplatLens(
  device: Device,
  scenario: {id: string; operator: SplatLensOperator; datasetVersion: string},
  build: (session: SplatLensSession) => Promise<SplatLensLayout>,
  {signal}: LensScenarioRunOptions = {}
): Promise<LensScenarioResult> {
  signal?.throwIfAborted();
  const graph = new LensCommandGraph<undefined>(device, {id: scenario.id});
  const session = new SplatLensSession(graph);
  try {
    const {keySpaces, datum, choices} = await build(session);
    const snapshot = addLensViewSnapshot(graph, device, {
      id: graph.id,
      views: Object.fromEntries([...session.columns].map(([name, {view}]) => [name, view]))
    });
    let compiled: ReturnType<typeof graph.compile> | undefined;
    try {
      compiled = graph.compile();
      const graphId = `${scenario.id}-compiled`;
      const description = describeGPUCommandGraph(compiled, {
        graphId,
        domain: SPLAT_COMPUTATION_PACK_ID,
        graph,
        sourceText: getLensRecordSourceText(scenario.id)
      });
      const record = createGPUComputationRecord({
        id: scenario.id,
        adapter: getGPUComputationAdapter(device),
        domains: [SPLAT_COMPUTATION_PACK_ID],
        graphs: [description],
        axes: {
          axes: [
            {id: 'entity', label: datum.label, kind: 'data', keySpace: datum.id, size: datum.size}
          ],
          keySpaces,
          relations: []
        },
        formulas: mergeGPUCoreFormulaRefsForGraphs(
          [description],
          [getSplatLensFormula(scenario.operator)]
        ),
        choices,
        datasetVersion: scenario.datasetVersion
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
      const readback = await readLensViewSnapshot(snapshot, {graphId});
      signal?.throwIfAborted();
      const captures = createGPUComputationCaptures({
        runId: record.runId,
        executionId: record.executionId,
        snapshots: readback.map(capture => {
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
