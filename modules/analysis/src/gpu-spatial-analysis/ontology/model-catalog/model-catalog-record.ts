// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUModelCapability,
  GPUModelTensorDtype,
  GPUModelTensorLayout
} from '../../../raster-analysis/model-tensor/model-capability';
import type {GPUAnalysisOperatorIdentity} from '../spatial-analysis-ontology';

type ModelPortFormat =
  | GPUModelTensorDtype
  | 'float32x2'
  | 'float32x3'
  | 'float32x4'
  | 'uint32'
  | 'uint32x4';

/**
 * Native, caller-facing model ports. The shared raster adapter's GPUModelCapability describes
 * a single batch-one tile and a dense prediction grid. Native models can also publish camera
 * parameters, compact detections and persistent state, or accept several views or acquisitions.
 */
export type GPUAnalysisModelCapability = Readonly<{
  operator: GPUAnalysisOperatorIdentity;
  task: GPUModelCapability['task'];
  variants: readonly string[];
  /** Coordinate conventions for every spatial input and output, including any CRS requirements. */
  coordinateFrame: string;
  /** Ordered channels by input or sensor group. An empty map means caller-defined features. */
  bands: Readonly<Record<string, readonly string[]>>;
  /** Per-band values and validity axes, packed in this order with the last axis contiguous. */
  bandAxes?: Readonly<Record<string, readonly ('row' | 'column' | 'time')[]>>;
  /** Paths are relative to contributor props. */
  input: readonly ModelPort[];
  /** Paths are relative to output, except for documented in-place state and auxiliary destinations. */
  output: readonly ModelPort[];
  /** Additional ports for a selected configuration. A port is required unless marked optional. */
  routes?: Readonly<Record<string, ModelRoute>>;
  /** Each named compact output is readable on [0, count), where the value names its count port. */
  livePrefix?: Readonly<Record<string, string>>;
  weights: Readonly<{
    /** The weight representation for routes with caller-provided parameters. */
    binding:
      | 'packed-float32'
      | 'float32-shards'
      | 'named-float32-views'
      | 'checkpoint-bytes'
      | 'packed-int8-tiles';
    /** Checkpoint format accepted by the contributor or its published weight loader. */
    checkpointFormat?: GPUModelCapability['weights']['format'];
    layout: string;
  }>;
  /** Named inclusive bounds. Conditional rules and steps appear in shapeRequirements. */
  shapeLimits: Readonly<Record<string, readonly [minimum: number, maximum: number]>>;
  shapeRequirements: string;
  memory: Readonly<{
    maximumScratchBytes?: number;
    maximumBindingBytes?: number;
    defaultWeightShardBytes?: number;
    /** Checked caller budget for specific allocations, when supported. */
    budgetProp?: string;
    /** Output-window bytes counted against the budget in addition to tile slots. */
    windowBytesPerCell?: number;
    /** Further checks depend on the selected shape, layout and WebGPU device. */
    checks: string;
  }>;
}>;

export type ModelPort = Readonly<{
  port: string;
  dtype: ModelPortFormat;
  shape: string;
  layout?: GPUModelTensorLayout;
  sampleRange?: readonly [minimum: number, maximum: number];
  wordOrder?: readonly string[];
  /** Learned conditioning state carried by a SAM 2 embedding at an encoder handoff. */
  featureSemantic?: 'sam2-image-no-memory' | 'sam2-video-raw';
  optional?: true;
}>;

type ModelRoute = Readonly<{
  selector: string;
  input: readonly ModelPort[];
  output: readonly ModelPort[];
}>;

export type ModelCatalogDefinitions = Readonly<
  Record<string, Omit<GPUAnalysisModelCapability, 'operator'>>
>;
