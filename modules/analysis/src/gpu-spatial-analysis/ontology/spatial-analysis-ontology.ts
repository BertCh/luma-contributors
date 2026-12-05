// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUAnalysisPackage,
  GPUAnalysisOperatorIdentity,
  GPUAnalysisRoute,
  GPUAnalysisTier
} from '../../analysis-core/contracts/analysis-execution-planning';
export type {
  GPUAnalysisPackage,
  GPUAnalysisOperatorIdentity,
  GPUAnalysisRoute,
  GPUAnalysisExecutionPlanner,
  GPUAnalysisTier
} from '../../analysis-core/contracts/analysis-execution-planning';

/** Canonical kinds of data exchanged by GPU spatial-analysis contributors. */
export const GPU_SPATIAL_ANALYSIS_DATA_KINDS = Object.freeze([
  'parameters',
  'attributes',
  'points',
  'lines',
  'polygons',
  'trajectories',
  'time-series',
  'cells',
  'spatial-weights',
  'pairs',
  'regions',
  'surface',
  'compressed-raster',
  'network',
  'summary',
  'render-geometry',
  'splat-scene',
  'splat-frame',
  'splat-ray-grid',
  'ray-batch',
  'voxel-grid',
  'triangle-mesh'
] as const);

/** A logical data shape, independent of its concrete `GraphDataView` storage. */
export type GPUSpatialAnalysisDataKind = (typeof GPU_SPATIAL_ANALYSIS_DATA_KINDS)[number];

/** Stable stages used to organize contributors by the role they play in an analysis. */
export const GPU_SPATIAL_ANALYSIS_STAGES = [
  'bridge',
  'construct',
  'transform',
  'index',
  'relate',
  'aggregate',
  'analyze',
  'infer',
  'orchestrate'
] as const;

/** The role of a capability in an analysis pipeline. */
export type GPUSpatialAnalysisStage = (typeof GPU_SPATIAL_ANALYSIS_STAGES)[number];

/** Subject areas used for capability discovery. */
export const GPU_SPATIAL_ANALYSIS_DOMAINS = [
  'execution',
  'geometry',
  'topology',
  'proximity',
  'discrete-global-grids',
  'density-and-interpolation',
  'regional-analysis',
  'spatial-statistics',
  'spatial-models',
  'movement',
  'workflow',
  // Added for the operators of the entry points other than `gpu-spatial-analysis`.
  'network-analysis',
  'raster-analysis',
  'terrain-analysis',
  'point-cloud-analysis',
  'dataframe-analysis',
  'splat-analysis'
] as const;

/** A subject area within the spatial-analysis ontology. */
export type GPUSpatialAnalysisDomain = (typeof GPU_SPATIAL_ANALYSIS_DOMAINS)[number];

/** Coordinate assumptions made by a capability family. */
export const GPU_SPATIAL_ANALYSIS_COORDINATE_MODELS = [
  'none',
  'planar',
  'local-cartesian',
  'spherical',
  'ellipsoidal',
  'grid',
  'topological',
  'mixed'
] as const;

/** Coordinate model used by an operation. */
export type GPUSpatialAnalysisCoordinateModel =
  (typeof GPU_SPATIAL_ANALYSIS_COORDINATE_MODELS)[number];

/** How a result's storage requirement relates to its input. */
export type GPUSpatialAnalysisOutputBound =
  | 'none'
  | 'source-sized'
  | 'fixed-sized'
  | 'capacity-bounded'
  | 'mixed';

/** Whether a capability exists in this package or is a deliberately recorded gap. */
export type GPUSpatialAnalysisCapabilityStatus = 'available' | 'opportunity';

/** Repeatable scale and execution evidence attached to an implemented capability family. */
export type GPUSpatialAnalysisCapabilityEvidence = Readonly<{
  /** Source rows exercised by the representative correctness/performance fixture. */
  representativeSourceRows: number;
  /** Capacity or fixed output rows exercised by that fixture when output is not source-sized. */
  representativeOutputRows?: number;
  /** Dominant temporary-storage growth, excluding caller-owned inputs and outputs. */
  transientMemory:
    | 'constant'
    | 'linear-source'
    | 'linear-output'
    | 'linear-source-and-output'
    | 'quadratic-source'
    | 'solver-matrix';
  /** Command-graph dispatch structure used by the representative operator. */
  dispatch:
    | 'single-pass'
    | 'source-parallel'
    | 'workgroup-reduction'
    | 'multi-pass'
    | 'bounded-iterative'
    | 'orchestrated';
  /** Repository-relative executable specification or independent oracle. */
  correctnessOracle: string;
}>;

/** One named concept in the data ontology. */
export type GPUSpatialAnalysisDataConcept = {
  id: GPUSpatialAnalysisDataKind;
  title: string;
  description: string;
};

/**
 * The shared nouns of the API. Contributors may use different physical views, but compatible
 * outputs and inputs should agree on one of these logical concepts.
 */
export const GPU_SPATIAL_ANALYSIS_DATA_ONTOLOGY: readonly GPUSpatialAnalysisDataConcept[] = [
  {
    id: 'parameters',
    title: 'Dynamic parameters',
    description: 'Small GPU-resident values that change without recompiling a command graph.'
  },
  {
    id: 'attributes',
    title: 'Feature attributes',
    description: 'Source-aligned scalar or vector columns, masks, labels and stable identifiers.'
  },
  {
    id: 'points',
    title: 'Point features',
    description: 'Coordinate rows with optional source-aligned attributes and feature identifiers.'
  },
  {
    id: 'lines',
    title: 'Line features',
    description: 'Flat coordinates plus offsets that preserve path and feature boundaries.'
  },
  {
    id: 'polygons',
    title: 'Polygon features',
    description: 'Flat coordinates with ring and polygon offsets, including holes.'
  },
  {
    id: 'trajectories',
    title: 'Trajectories',
    description: 'Ordered positions with track offsets and, when needed, a shared time coordinate.'
  },
  {
    id: 'time-series',
    title: 'Time series and space-time cubes',
    description:
      'Values indexed by a time coordinate or calendar period: per-entity series, event times, and dense cell by period cubes in either layout.'
  },
  {
    id: 'cells',
    title: 'Discrete global-grid cells',
    description: 'H3 or Quadbin keys and capacity-bounded cell tables across resolution levels.'
  },
  {
    id: 'spatial-weights',
    title: 'Spatial weights',
    description: 'A CSR neighborhood graph with aligned weights and optional distances.'
  },
  {
    id: 'pairs',
    title: 'Feature pairs',
    description: 'Capacity-bounded left/right row relationships produced by joins and encounters.'
  },
  {
    id: 'regions',
    title: 'Regions and partitions',
    description: 'Dense or sparse labels, masks and summaries that assign rows to spatial groups.'
  },
  {
    id: 'surface',
    title: 'Sampled surfaces',
    description: 'Regular grids or raster-like fields with explicit shape and spatial meaning.'
  },
  {
    id: 'compressed-raster',
    title: 'Compressed raster',
    description: 'Packed raster blocks that require decoding or a format-specific sampler.'
  },
  {
    id: 'network',
    title: 'Spatial networks',
    description:
      'Graph topology embedded in space; implemented by the related GPU Network entry point.'
  },
  {
    id: 'summary',
    title: 'Statistics and models',
    description: 'Per-row, per-group or global estimates, diagnostics, classifications and tests.'
  },
  {
    id: 'render-geometry',
    title: 'Render geometry',
    description: 'GPU-written vertices, indices or indirect counts intended for visualization.'
  },
  {
    id: 'splat-scene',
    title: 'Gaussian splat scene',
    description:
      'Packed Gaussian centers, scales, orientations and opacities with optional color, class and mask columns.'
  },
  {
    id: 'splat-frame',
    title: 'Gaussian splat frame',
    description: 'Projected or sectioned Gaussian records and ordered tile lists for one camera.'
  },
  {
    id: 'splat-ray-grid',
    title: 'Gaussian splat ray grid',
    description: 'Regular 3D cell lists that index Gaussian support for ray traversal.'
  },
  {
    id: 'ray-batch',
    title: 'Ray batch',
    description:
      'Parallel rows of ray origins and directions or endpoint pairs, with optional segment bounds.'
  },
  {
    id: 'voxel-grid',
    title: 'Voxel grid',
    description: 'A regular 3D lattice with optional cell-aligned scalar fields.'
  },
  {
    id: 'triangle-mesh',
    title: 'Triangle mesh',
    description:
      'A surface represented by 3D triangle positions and optional normals and source references.'
  }
];

/** Release stability for an analysis catalog record. */
export const GPU_ANALYSIS_STABILITY_VALUES = Object.freeze(['stable', 'experimental'] as const);
export type GPUAnalysisStability = (typeof GPU_ANALYSIS_STABILITY_VALUES)[number];

/** A discoverable family of related contributors or a named missing capability. */
export type GPUSpatialAnalysisCapability = Readonly<{
  /** Stable kebab-case identifier. */
  id: string;
  title: string;
  stability: GPUAnalysisStability;
  status: GPUSpatialAnalysisCapabilityStatus;
  domain: GPUSpatialAnalysisDomain;
  stage: GPUSpatialAnalysisStage;
  summary: string;
  inputs: readonly GPUSpatialAnalysisDataKind[];
  outputs: readonly GPUSpatialAnalysisDataKind[];
  coordinateModels: readonly GPUSpatialAnalysisCoordinateModel[];
  outputBound: GPUSpatialAnalysisOutputBound;
  /** Public runtime exports belonging to this family. Empty for an opportunity. */
  operators: readonly string[];
  /** Other capability IDs that commonly feed or consume this family. */
  relatedCapabilities?: readonly string[];
  /** Important boundary that prevents this descriptor from overclaiming support. */
  limitation?: string;
  /** Required executable evidence for available families; omitted for recorded opportunities. */
  evidence?: GPUSpatialAnalysisCapabilityEvidence;
}>;

/** Filters accepted by {@link queryGPUSpatialAnalysisCapabilities}. */
export type GPUSpatialAnalysisCapabilityQuery = {
  status?: GPUSpatialAnalysisCapabilityStatus;
  domain?: GPUSpatialAnalysisDomain;
  stage?: GPUSpatialAnalysisStage;
  input?: GPUSpatialAnalysisDataKind;
  output?: GPUSpatialAnalysisDataKind;
  coordinateModel?: GPUSpatialAnalysisCoordinateModel;
  /** Case-insensitive text matched against IDs, titles, summaries and public export names. */
  search?: string;
};

/** A capability plus its resolved, explicitly curated connections. */
export type GPUSpatialAnalysisCapabilityConnections = {
  capability: GPUSpatialAnalysisCapability;
  related: readonly GPUSpatialAnalysisCapability[];
};

/** Maturity of the evidence attached to one public operator descriptor. */
export type GPUSpatialAnalysisEvidenceStatus = 'proven' | 'partial' | 'opportunity';

/** Whether an operator's command topology can change between graph encodings. */
export type GPUSpatialAnalysisTopology = 'fixed' | 'dynamic-parameters' | 'unspecified';

/** Numerical contract advertised by an operator. */
export type GPUSpatialAnalysisSemantics =
  | 'exact'
  | 'robust-exact'
  | 'approximate'
  | 'stochastic'
  | 'model-based'
  | 'unspecified';

/** Readback behavior is explicit because contributors must not hide submissions or mapping. */
export type GPUSpatialAnalysisReadback = 'none' | 'explicit-adapter' | 'unknown';

/** Status fields that an operator may publish on GPU-resident one-row views. */
export type GPUSpatialAnalysisStatusKind =
  | 'complete'
  | 'unresolvedCount'
  | 'count'
  | 'matchedCount'
  | 'includedCount'
  | 'requiredCount'
  | 'overflow'
  | 'candidateOverflow'
  | 'inputIncomplete'
  | 'collapseCount'
  | 'errorLimitReached'
  | 'weightMismatch'
  | 'weightsOverflow'
  | 'neighborOverflow'
  | 'excludedLocationCount'
  | 'uncertainCount'
  | 'emptyCount'
  | 'invalidCount'
  | 'ineligibleCount'
  | 'invalidInput'
  | 'layoutInvalid'
  | 'converged'
  | 'contradiction'
  | 'crossingDetected'
  | 'iterationLimitReached'
  | 'iterationCount'
  | 'activeCellCount'
  | 'processedCellCount'
  | 'wholeGridIterationCount'
  | 'stepCount'
  | 'unstable'
  | 'cflExceeded'
  | 'rejectionCount'
  | 'retryLimitReached'
  | 'zeroWeightCycle'
  | 'approximation'
  | 'vertexCount'
  | 'requiredVertexCount'
  | 'lineCount'
  | 'polygonCount'
  | 'ringCount'
  | 'requiredRingCount'
  | 'nodedSegmentRequiredCount'
  | 'ambiguousCount'
  | 'appearanceCount'
  | 'changedCount'
  | 'clusterCount'
  | 'componentCount'
  | 'emptyComponentCount'
  | 'cursorLimitReached'
  | 'disappearanceCount'
  | 'escapedCount'
  | 'firstReturnCount'
  | 'flaggedCount'
  | 'gainCount'
  | 'gainVolume'
  | 'invalidParameters'
  | 'invalidDepthCount'
  | 'keptCount'
  | 'lossCount'
  | 'lossVolume'
  | 'maskedCount'
  | 'massBalanceExceeded'
  | 'massConserved'
  | 'massResidual'
  | 'nonfiniteDepthCount'
  | 'nonfinitePixelCount'
  | 'notPositiveDefinite'
  | 'numericalFailure'
  | 'numericalOverflow'
  | 'particleCount'
  | 'precisionCullCount'
  | 'propagationLimitReached'
  | 'restartCount'
  | 'stationOverflow'
  | 'sumOverflow'
  | 'unplacedCount'
  | 'validCount'
  | 'validity'
  | 'verdict'
  | 'visibleCount';

/** Catalog status kinds for the shared global and local permutation output contract. */
export const GLOBAL_PERMUTATION_STATUS = [
  'overflow',
  'candidateOverflow',
  'complete',
  'invalidCount',
  'weightsOverflow',
  'invalidInput'
] as const satisfies readonly GPUSpatialAnalysisStatusKind[];

export const LOCAL_PERMUTATION_STATUS = [
  ...GLOBAL_PERMUTATION_STATUS,
  'neighborOverflow',
  'ineligibleCount'
] as const satisfies readonly GPUSpatialAnalysisStatusKind[];

/** All-entry family membership, including identities when export names overlap. */
export type GPUAnalysisCapability = GPUSpatialAnalysisCapability &
  Readonly<{
    operatorIdentities: readonly GPUAnalysisOperatorIdentity[];
  }>;

/** One enforced maximum size of an operator. */
export type GPUAnalysisLimit = Readonly<{
  /** The prop or quantity that is bounded, for example `nodeCount`. */
  name: string;
  /** Largest accepted value (inclusive). */
  maximum: number;
  /** Why the limit exists, for example the size of a per-invocation array. */
  reason: string;
  /** Repository-relative source file where the check lives. */
  source?: string;
}>;

/** Public array signature and source-backed contract notes, without importing executable code. */
export type GPUAnalysisArrayForm = GPUAnalysisOperatorIdentity &
  Readonly<{
    contract?: GPUAnalysisFormContract;
    signature: string;
    supportedInputs: readonly string[];
    /** Source contract notes; unknown means no audited semantic comparison is available. */
    differences: readonly string[] | 'unknown';
  }>;

/** Source-backed invocation details, expressed as source rules rather than executable plans. */
export type GPUAnalysisFormContract = Readonly<{
  signature: string;
  supportedInputs: readonly string[];
  defaults: readonly string[] | 'unknown';
  limits: readonly string[] | 'unknown';
  optionHandling: readonly string[] | 'unknown';
  source: string;
}>;

export type GPUAnalysisOutputDeclaration = Readonly<{
  path: string;
  format: 'float32' | 'float32x2' | 'uint32';
  capacity: number;
  minimumCapacity: number;
  activeLength?: number;
  activeLengthRule: string;
  status: readonly string[];
  optional: boolean;
  tail: string;
  meaning?: string;
}>;

export type GPUAnalysisOutputDescription = Readonly<{
  declaration: 'declared' | 'absent';
  outputs: readonly GPUAnalysisOutputDeclaration[];
  /** Input-dependent admission constraints; unchecked entries require additional sizes. */
  constraints?: readonly Readonly<{expression: string; checked: boolean}>[];
}>;

/** Operator-level descriptor used for discovery and generated audits. */
export type GPUSpatialAnalysisOperator = Readonly<{
  /** Public export name. Constructors are deliberately not stored here. */
  exportName: string;
  stability: GPUAnalysisStability;
  /** Capability that owns this operator. */
  primaryCapability: string;
  /** Additional capability IDs that describe secondary roles. */
  tags: readonly string[];
  package: GPUAnalysisPackage;
  inputs: readonly GPUSpatialAnalysisDataKind[];
  outputs: readonly GPUSpatialAnalysisDataKind[];
  dimensionality: '2d' | '2d+time' | '3d' | 'topology' | 'mixed' | 'unspecified';
  coordinateModels: readonly (GPUSpatialAnalysisCoordinateModel | 'unspecified')[];
  topology: GPUSpatialAnalysisTopology;
  cardinality: GPUSpatialAnalysisOutputBound | 'unspecified';
  semantics: GPUSpatialAnalysisSemantics;
  deterministic: boolean | 'order-dependent' | 'unspecified';
  status: readonly GPUSpatialAnalysisStatusKind[];
  readback: GPUSpatialAnalysisReadback;
  /** One-line description from public documentation or an editorial override; populated for the original spatial catalog. */
  summary?: string;
  /**
   * `'operator'` (the default when absent) is a contributor or recipe. `'helper'` is an exported
   * building block that is listed so that its ID stays stable but is not an analysis operation.
   */
  role?: 'operator' | 'helper';
  /**
   * `'scale'`: the kernels are parallel over the data and sized by device limits.
   * `'reference'`: a single-invocation, exhaustive or small-dense design with a hard maximum size.
   */
  tier?: GPUAnalysisTier;
  /** Hard maximum sizes enforced at construction. Only limits confirmed in the source are listed. */
  limits?: readonly GPUAnalysisLimit[];
  /** A boundary on the size or cost that is not a numeric maximum, for example a serial step. */
  limitation?: string;
  evidence: Readonly<{
    status: GPUSpatialAnalysisEvidenceStatus;
    /** Repository-relative test root or focused specification. */
    tests: string;
    /** Other focused specifications for modes not covered by the primary test. */
    additionalTests?: readonly string[];
    /** Repository-relative documentation page. */
    documentation: string;
    /** Public contract implemented by the operator. */
    contract: string;
    /** Family representative scale inherited by this operator descriptor. */
    representativeSourceRows: number;
    representativeOutputRows?: number;
    transientMemory: GPUSpatialAnalysisCapabilityEvidence['transientMemory'];
    dispatch: GPUSpatialAnalysisCapabilityEvidence['dispatch'];
    correctnessOracle: string;
  }>;
}>;

/** Filters accepted by {@link queryGPUSpatialAnalysisOperators}. */
export type GPUSpatialAnalysisOperatorQuery = {
  primaryCapability?: string;
  tag?: string;
  input?: GPUSpatialAnalysisDataKind;
  output?: GPUSpatialAnalysisDataKind;
  coordinateModel?: GPUSpatialAnalysisCoordinateModel;
  status?: GPUSpatialAnalysisStatusKind;
  semantics?: GPUSpatialAnalysisSemantics;
  evidence?: GPUSpatialAnalysisEvidenceStatus;
  search?: string;
};

/** Filters accepted by `queryGPUAnalysisOperators`, which also covers the other entry points. */
export type GPUAnalysisOperatorQuery = Omit<GPUSpatialAnalysisOperatorQuery, 'status'> & {
  package?: GPUAnalysisPackage;
  tier?: GPUAnalysisTier;
  /** Unknown metadata is queryable and never interpreted as absence. */
  status?: GPUSpatialAnalysisStatusKind | 'unknown';
  readback?: GPUSpatialAnalysisReadback;
  /** Matches `dimensionality`. */
  dimensionality?: GPUSpatialAnalysisOperator['dimensionality'];
  /** Includes helpers when true; they are left out of operator counts by default. */
  includeHelpers?: boolean;
};

/**
 * An operator of any entry point. Operators added after the first catalog do not carry the
 * family-scale evidence figures (`representativeSourceRows` and the like), which were measured
 * per family for the original capabilities; their `evidence` records tests and documentation only.
 */
export type GPUAnalysisOperator = Omit<GPUSpatialAnalysisOperator, 'evidence' | 'status'> &
  Readonly<{
    /** `'unknown'` means unaudited; an empty array means no audited scalar under a catalog status name. */
    status: readonly GPUSpatialAnalysisStatusKind[] | 'unknown';
    /** The CPU graph replacement and its standalone computation, or no registered graph twin. */
    cpuTwin:
      | 'none'
      | Readonly<{
          operation: GPUAnalysisOperatorIdentity;
          compute: GPUAnalysisOperatorIdentity;
        }>;
    /** Optional public operation wrappers and CPU twins; these are not additional contributors. */
    forms?: Readonly<{
      cpu?: GPUAnalysisOperatorIdentity & Readonly<{contract?: GPUAnalysisFormContract}>;
      gpu?: GPUAnalysisOperatorIdentity & Readonly<{contract?: GPUAnalysisFormContract}>;
      arrays?: readonly GPUAnalysisArrayForm[];
      variants?: readonly (GPUAnalysisOperatorIdentity &
        Readonly<{
          relationship: string;
          differences: readonly string[] | 'unknown';
          contract?: GPUAnalysisFormContract;
        }>)[];
      recipeStages?: readonly (GPUAnalysisOperatorIdentity & Readonly<{appliesWhen?: string}>)[];
      /** Recipes with no analysis contributor stages may implement kernels directly. */
      recipeImplementation?: string;
      contractNotes?: readonly string[];
    }>;
    routes?: readonly GPUAnalysisRoute[];
    /** Audited mode IDs accepted by describeOutputs; absent means the layout is undisclosed. */
    outputDeclarations?: readonly string[];
    evidence: Omit<
      GPUSpatialAnalysisOperator['evidence'],
      'representativeSourceRows' | 'transientMemory' | 'dispatch' | 'correctnessOracle'
    > &
      Partial<
        Pick<
          GPUSpatialAnalysisOperator['evidence'],
          'representativeSourceRows' | 'transientMemory' | 'dispatch' | 'correctnessOracle'
        >
      >;
  }>;

/** Generated, machine-readable baseline for the public spatial-analysis surface. */
export type GPUSpatialAnalysisAudit = {
  capabilityFamilyCount: number;
  availableCapabilityFamilyCount: number;
  opportunityCount: number;
  operatorCount: number;
  provenOperatorCount: number;
  partialOperatorCount: number;
  fullySpecifiedCapabilityFamilyCount: number;
  operatorsByCapability: Readonly<Record<string, number>>;
  /** Operators with `role: 'helper'`, included in `operatorCount` so that counts stay stable. */
  helperOperatorCount?: number;
  /** Operators with `tier: 'reference'`. */
  referenceOperatorCount?: number;
};
