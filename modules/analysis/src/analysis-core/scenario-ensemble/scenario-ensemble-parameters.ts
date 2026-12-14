// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUEnsembleFoldConfiguration} from '../ensemble-fold/ensemble-fold-parameters';
import type {
  GPUEnsembleFoldOutput,
  GPUEnsembleFoldState,
  GPUEnsembleFoldStatus
} from '../ensemble-fold/gpu-ensemble-fold';

export const SCENARIO_ENSEMBLE_ID = 'scenario-ensemble';
// The underlying fold bounds the signed sum and squared-sum accumulator at this capacity.
export const MAXIMUM_SCENARIO_COUNT = 65535;
export const SCENARIO_BATCH_WORD_COUNT = 2;
export const SCENARIO_SUMMARY_STATUS_FIELDS = [
  'iterationCount',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;

export function getScenarioEnsembleBatchParameterValues(
  firstScenario: number,
  activeScenarioCount: number
): Uint32Array {
  return Uint32Array.of(firstScenario, activeScenarioCount);
}

type BufferPorts<Ports> = {readonly [Field in keyof Ports]: Buffer};

/** All model ports start at byte zero and contain tightly packed 32-bit scalar words. */
export type GPUScenarioEnsembleLayout = {
  readonly format: 'float32' | 'uint32' | 'sint32';
  readonly length: number;
};

export type GPUScenarioEnsembleBatch = {
  /** Float32, with parameterCount words per scenario in lane-major order. */
  readonly parameters: Buffer;
  /** Mutable, initialized storage. Each named layout's length is the stride per scenario. */
  readonly state?: Readonly<Record<string, Buffer>>;
};

export type GPUScenarioEnsembleSummary = BufferPorts<Omit<GPUEnsembleFoldOutput, 'status'>> & {
  readonly status: BufferPorts<GPUEnsembleFoldStatus>;
};

export type GPUScenarioEnsembleOutput = {
  /** One float32 buffer per batch, indexed by lane * cellCount + cell. */
  readonly values: readonly Buffer[];
  /** Optional uint32 buffers with the same layout as values. Nonzero keeps the cell. */
  readonly validity?: readonly Buffer[];
  readonly summary: GPUScenarioEnsembleSummary;
};

/** The graph creates views and scratch. Return the commands instead of scheduling them on it. */
export type GPUScenarioEnsembleModelContext = {
  readonly graph: GPUCommandGraph;
  readonly cellCount: number;
  readonly scenariosPerBatch: number;
  /** Packed uint32 words [firstScenario, activeScenarioCount]. Ignore lanes beyond that count. */
  readonly batch: GraphDataView<'uint32'>;
  readonly seed: GraphDataView<'uint32'>;
  readonly parameters: GraphDataView<'float32'>;
  readonly shared: Readonly<Record<string, GraphDataView<GPUScenarioEnsembleLayout['format']>>>;
  readonly state: Readonly<Record<string, GraphDataView<GPUScenarioEnsembleLayout['format']>>>;
  readonly output: {
    readonly values: GraphDataView<'float32'>;
    readonly validity?: GraphDataView<'uint32'>;
  };
};

/** Return concrete compute or copy commands. Initialize any scratch read by each invocation. */
export type GPUScenarioEnsembleModel = (
  context: GPUScenarioEnsembleModelContext
) => readonly GPUCommandNode[];

export type GPUScenarioEnsembleFold = {
  readonly binCount: number;
  readonly thresholdCount: number;
  /** Buffer packed by getGPUEnsembleFoldParameterValues. */
  readonly parameters: Buffer;
  /** Optional buffer packed by getGPUEnsembleFoldPercentileValues. */
  readonly percentileParameters?: Buffer;
  /** Caller-owned scratch sized by getGPUEnsembleFoldStateLengths. Reset on every summary. */
  readonly state: BufferPorts<GPUEnsembleFoldState>;
};

export type ScenarioEnsembleSummaryPlan = {
  readonly cellCount: number;
  readonly scenarioCount: number;
  readonly scenariosPerBatch: number;
  readonly configuration: GPUEnsembleFoldConfiguration;
  readonly percentileCount: number;
  readonly fold: GPUScenarioEnsembleFold;
  readonly output: GPUScenarioEnsembleOutput;
};
