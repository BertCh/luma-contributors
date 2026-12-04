// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Table} from 'apache-arrow';
import type {
  GeoArrowPortFrame,
  GeoArrowPortPrecision
} from '../../geospatial-analysis/geoarrow-ports/index';

export const OVERTURE_TRANSPORTATION_SCHEMA_VERSION = 'v1.18.0';

export type OvertureHeading = 'forward' | 'backward';

export type OvertureTransportationExtractProps = {
  /** Schema version, separate from the per-feature version column. */
  schemaVersion: typeof OVERTURE_TRANSPORTATION_SCHEMA_VERSION;
  /** Loaders.gl Arrow output for the transportation segment and connector feature types. */
  segments: Table;
  connectors: Table;
  /** All Overture mode labels matching this profile, including any applicable ancestor labels. */
  travelModes: readonly string[];
  /** Application's policy for a road when no explicit access rule matches. */
  defaultAccess: 'allowed' | 'denied';
  /** Application's speed when the determining static speed rule supplies no maximum, floored at its minimum. */
  defaultSpeedMetersPerSecond: number;
  /** Shared source longitude/latitude storage origin for both GeoArrow geometry columns. */
  localOrigin?: readonly [number, number];
  /** Optional vecports precision bound in absolute degrees. */
  maximumAbsoluteError?: number;
};

export type OvertureTransportationEdge = {
  /** JSON tuple of segment ID, low- and high-reference connector IDs, and heading. */
  id: string;
  segmentId: string;
  segmentVersion: number;
  sourceFeatureRow: number;
  fromConnectorId: string;
  toConnectorId: string;
  heading: OvertureHeading;
  /** Increasing linear references regardless of heading. */
  between: readonly [number, number];
  lengthMeters: number;
  /** Length divided by the integrated time, including any scoped speed changes. */
  effectiveSpeedMetersPerSecond: number;
};

export type OvertureTransportationDiagnostic = {
  segmentId: string;
  sourceFeatureRow: number;
  rule: 'access_restrictions' | 'speed_limits' | 'prohibited_transitions';
  ruleIndex: number;
  reason: 'unsupported-condition' | 'variable-speed' | 'missing-segment' | 'disconnected-sequence';
  /** Condition fields or referenced identifiers associated with the diagnostic. */
  details: readonly string[];
};

export type OvertureTransportationExtract = {
  schemaVersion: typeof OVERTURE_TRANSPORTATION_SCHEMA_VERSION;
  nodeIds: readonly string[];
  /** Row indices into the supplied connector table, aligned with nodeIds. */
  connectorSourceFeatureRows: Uint32Array;
  /** Explicitly sized CSR in host memory. Upload these arrays as caller-owned views. */
  topology: {
    offsets: Uint32Array;
    neighbors: Uint32Array;
    /** Travel durations in seconds. Turn restrictions require the separate state expansion. */
    weights: Float32Array;
    /** Float32 local longitude/latitude offsets in degrees. */
    nodePositions: Float32Array;
  };
  /** Physical routable pieces in the layout expected by GPUNetworkAudit after upload. */
  auditInput: {
    network: {
      nodeCount: number;
      edges: {fromNodes: Uint32Array; toNodes: Uint32Array; lengths: Float32Array};
    };
    /** Direction mask in increasing segment reference order: forward 1 and backward 2. */
    edgeDirections: Uint32Array;
    /**
     * Dense exact-record keys, one per piece: equal keys mean identical segment geometry, rule
     * attributes and linear interval. Upload as `GPUNetworkAuditProps.edgeGroups`.
     */
    edgeGroups: Uint32Array;
    /** Packed [forward, backward] CSR edge slots per piece. 0xffffffff marks an absent arc. */
    csrEdgeRows: Uint32Array;
  };
  nodePositionFrame: GeoArrowPortFrame;
  precision: {segments: GeoArrowPortPrecision; connectors: GeoArrowPortPrecision};
  /** Edge provenance, aligned with both CSR edge columns. */
  edges: readonly OvertureTransportationEdge[];
  /** Ordered forbidden sequences of CSR edge slots. */
  restrictions: readonly (readonly number[])[];
  diagnostics: readonly OvertureTransportationDiagnostic[];
  status: {
    /** Every applicable rule was resolved for the supplied road extract and static profile. */
    complete: 0 | 1;
    /** Number of reported rules that could not be resolved. */
    unresolvedCount: number;
    /** Vecports rounded one or more input ordinates. */
    approximation: 0 | 1;
  };
};
