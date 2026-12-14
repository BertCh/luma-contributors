// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ResidentToolOutput} from '../resident-result';
import type {columnLink, ColumnLink} from './gpu/column-link';
import type {residentRasterLink, ResidentRasterPlan} from './gpu/resident-raster-plan';
import type {SurfaceLink, surfaceLink} from './gpu/surface';
import type {Device} from '@luma.gl/core/api';
import type {MapLayer, MapDataset} from '../session';
import type {createWorkflowBudget} from './workflow-model';

export type ToolValues = Record<string, string | number | boolean>;
export type ToolField = {
  key: string;
  label: string;
  type: 'field' | 'numeric' | 'date' | 'layer' | 'number' | 'select' | 'text' | 'boolean';
  /** For a field from a secondary layer, the layer parameter key. */
  from?: string;
  allowSelf?: boolean;
  /** Filter secondary layer choices. */
  kinds?: readonly MapLayer['kind'][];
  options?: readonly {label: string; value: string}[];
  default?: string | number | boolean;
  optional?: boolean;
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  /** Show only when a preceding field equals the given value. */
  when?: {key: string; value: string | boolean | number};
};
export type ToolInput = {
  layer: MapLayer;
  rows: readonly number[];
  kind: MapLayer['kind'];
  layers: readonly MapLayer[];
};
/** Every tool aims to offer both engines. WebGPU is preferred when it is available. */
export type ToolEngine = 'WebGPU' | 'CPU';
export type ToolRun = ToolInput & {
  values: ToolValues;
  signal: AbortSignal;
  [surfaceLink]?: SurfaceLink;
  [columnLink]?: ColumnLink;
  [residentRasterLink]?: {plan: ResidentRasterPlan; target: string};
  /** An explicit choice. Omit to prefer WebGPU and allow CPU fallback on device failure. */
  engine?: ToolEngine;
  /** A borrowed, live WebGPU device shared by the workspace. Never destroy it. */
  device?: Device;
  progress?: (fraction: number, message: string) => void;
  /** Remaining cumulative output capacity when invoked by a workflow or batch. */
  outputLimits?: Parameters<typeof createWorkflowBudget>[0];
};
/** One way to compute a tool's result. Both engines of a tool return the same dataset shape. */
export type ToolImplementation = {
  run: (input: ToolRun) => MapDataset | Promise<MapDataset>;
  /** Load deferred code before evaluating its admission checks. */
  load?: () => Promise<ToolImplementation>;
  /** Optional result kept on the GPU until the caller explicitly requests a host copy. */
  resident?: (input: ToolRun) => Promise<ResidentToolOutput>;
  /** Whether this engine implements the selected geometry and settings. */
  supports?: (input: ToolInput & {values: ToolValues}) => boolean;
  /** Analysis contributors or recipes this engine executes. */
  contributors?: readonly string[];
  /** How this engine's definition differs from the other engine. Omit when results agree. */
  difference?: string;
};
export type ProcessingTool = {
  id: string;
  name: string;
  group: string;
  question: string;
  description: string;
  output: string;
  /** The preferred engine: WebGPU whenever the tool has a WebGPU implementation. */
  engine: ToolEngine;
  /** Every available implementation, keyed by engine. Filled in when the registry is assembled. */
  engines?: Readonly<Partial<Record<ToolEngine, ToolImplementation>>>;
  kinds?: readonly MapLayer['kind'][];
  minimumRows?: number;
  fields: readonly ToolField[];
  /** Related public catalog exports for discovery. */
  contributors?: readonly string[];
  templates?: readonly string[];
  check?: (input: ToolInput) => string | undefined;
  validate?: (input: ToolInput, values: ToolValues) => string | undefined;
  run: (input: ToolRun) => MapDataset | Promise<MapDataset>;
};
