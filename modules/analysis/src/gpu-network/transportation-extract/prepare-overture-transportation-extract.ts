// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EllipsoidGeodesicExact} from '@math.gl/geospatial/geodesics';
import type {Table} from 'apache-arrow';
import {
  GPU_WGS84_FLATTENING,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from '../../analysis-core/contracts/earth';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {readTransportationGeometry} from './overture-transportation-geometry';
import {
  EXTRACT_ID,
  HEADINGS,
  MAXIMUM_TRAVEL_MODES,
  getTransportationDuration,
  readCellList,
  readCellRecord,
  readIdentifier,
  readLinearPosition,
  readTransportationRules,
  readTravelMode,
  validateTransportationRuleSchema
} from './overture-transportation-rules';
import {
  resolveTransportationRestrictions,
  type RoadSegment
} from './overture-transportation-restrictions';
import {
  OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
  type OvertureHeading,
  type OvertureTransportationDiagnostic,
  type OvertureTransportationEdge,
  type OvertureTransportationExtract,
  type OvertureTransportationExtractProps
} from './overture-transportation-types';

// Host memory bounds for sorting and Arrow materialization. Device binding limits apply on upload.
const MAXIMUM_FEATURE_COUNT = 1_000_000;
const MAXIMUM_EDGE_COUNT = 2_000_000;
const MAXIMUM_CONNECTORS_PER_SEGMENT = 4096;
// Overture calls out reference rounding on segments shorter than one meter.
const SHORT_SEGMENT_METERS = 1;
const ENDPOINT_REFERENCE_TOLERANCE = 1e-8;
const PARTITION_COLUMNS = ['theme', 'type'] as const;
const CONNECTOR_COLUMNS = ['id', 'version'] as const;
const SEGMENT_COLUMNS = [
  ...CONNECTOR_COLUMNS,
  'subtype',
  'connectors',
  'access_restrictions',
  'speed_limits',
  'prohibited_transitions'
] as const;
const RECORD_ATTRIBUTE_COLUMNS = [
  'subtype',
  'access_restrictions',
  'speed_limits',
  'prohibited_transitions'
] as const;

type NetworkEdge = {
  source: number;
  destination: number;
  duration: number;
  edge: OvertureTransportationEdge;
  piece: Record<OvertureHeading, number | undefined>;
  /** Exact record key: segment geometry, rule attributes and the linear interval of the piece. */
  equivalenceKey: string;
};

function readColumns<Name extends string>(table: Table, names: readonly Name[], label: string) {
  const columns = new Map<
    Name | (typeof PARTITION_COLUMNS)[number],
    NonNullable<ReturnType<Table['getChild']>>
  >();
  for (const name of names) {
    const column = table.getChild(name);
    validateRequirement(
      EXTRACT_ID,
      column !== null && table.schema.fields.filter(field => field.name === name).length === 1,
      label + '.' + name + ' must occur exactly once'
    );
    columns.set(name, column);
  }
  for (const name of PARTITION_COLUMNS) {
    const matches = table.schema.fields.filter(field => field.name === name);
    validateRequirement(
      EXTRACT_ID,
      matches.length <= 1,
      label + '.' + name + ' must occur at most once'
    );
    const column = table.getChild(name);
    if (column) columns.set(name, column);
  }
  return (name: Name | (typeof PARTITION_COLUMNS)[number], row: number): unknown =>
    columns.get(name)?.get(row);
}

function readVersion(value: unknown, path: string): number {
  const version = typeof value === 'bigint' ? Number(value) : value;
  validateRequirement(
    EXTRACT_ID,
    typeof version === 'number' && Number.isSafeInteger(version) && version >= 0,
    path + ' must be a nonnegative safe integer'
  );
  return version;
}

function validatePartition(theme: unknown, type: unknown, expectedType: string, path: string) {
  validateRequirement(
    EXTRACT_ID,
    theme === undefined || theme === 'transportation',
    path + '.theme must be transportation when present'
  );
  validateRequirement(
    EXTRACT_ID,
    type === undefined || type === expectedType,
    path + '.type must be ' + expectedType + ' when present'
  );
}

/**
 * Maps a decoded Overture GeoParquet road extract to a directed CSR and static turn sequences.
 * Junction identity comes from connector IDs. Geometry contributes only coordinates and length.
 * All array allocation and validation run on the host once per extract.
 */
export function prepareOvertureTransportationExtract(
  props: OvertureTransportationExtractProps
): OvertureTransportationExtract {
  validateRequirement(
    EXTRACT_ID,
    props?.schemaVersion === OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
    'schemaVersion must be ' + OVERTURE_TRANSPORTATION_SCHEMA_VERSION
  );
  validateRequirement(
    EXTRACT_ID,
    props.defaultAccess === 'allowed' || props.defaultAccess === 'denied',
    'defaultAccess must be allowed or denied'
  );
  validateRequirement(
    EXTRACT_ID,
    Number.isFinite(props.defaultSpeedMetersPerSecond) && props.defaultSpeedMetersPerSecond > 0,
    'defaultSpeedMetersPerSecond must be finite and positive'
  );
  validateRequirement(
    EXTRACT_ID,
    Array.isArray(props.travelModes),
    'travelModes must be an array of mode labels'
  );
  validateCapacity(
    EXTRACT_ID,
    'travelModes.length',
    props.travelModes.length,
    1,
    MAXIMUM_TRAVEL_MODES
  );
  const travelModes = new Set(props.travelModes.map(value => readTravelMode(value, 'travelModes')));
  validateRequirement(
    EXTRACT_ID,
    travelModes.size === props.travelModes.length,
    'travelModes must be unique'
  );
  const localOrigin: readonly [number, number] = props.localOrigin ?? [0, 0];
  validateRequirement(
    EXTRACT_ID,
    localOrigin.length === 2 && Math.abs(localOrigin[0]) <= 180 && Math.abs(localOrigin[1]) <= 90,
    'localOrigin must contain finite longitude/latitude in [-180, 180] × [-90, 90]'
  );
  validateRequirement(
    EXTRACT_ID,
    props.maximumAbsoluteError === undefined ||
      (Number.isFinite(props.maximumAbsoluteError) && props.maximumAbsoluteError >= 0),
    'maximumAbsoluteError must be finite and nonnegative'
  );

  const {segments, connectors} = props;
  validateRequirement(
    EXTRACT_ID,
    typeof segments?.getChild === 'function',
    'segments must be a decoded Arrow table'
  );
  validateRequirement(
    EXTRACT_ID,
    typeof connectors?.getChild === 'function',
    'connectors must be a decoded Arrow table'
  );
  validateCapacity(EXTRACT_ID, 'segments.numRows', segments.numRows, 0, MAXIMUM_FEATURE_COUNT);
  validateCapacity(EXTRACT_ID, 'connectors.numRows', connectors.numRows, 0, MAXIMUM_FEATURE_COUNT);
  const connectorCell = readColumns(connectors, CONNECTOR_COLUMNS, 'connectors');
  const segmentCell = readColumns(segments, SEGMENT_COLUMNS, 'segments');
  validateTransportationRuleSchema(segments);
  const geometryOptions = {localOrigin, maximumAbsoluteError: props.maximumAbsoluteError};
  const connectorPort = readTransportationGeometry(
    connectors,
    'connectors',
    'geoarrow.point',
    geometryOptions
  );
  const segmentPort = readTransportationGeometry(
    segments,
    'segments',
    'geoarrow.linestring',
    geometryOptions
  );
  const connectorGeometry = connectorPort.geometry;
  const segmentGeometry = segmentPort.geometry;
  validateRequirement(
    EXTRACT_ID,
    connectorGeometry.kind === 'points' && segmentGeometry.kind === 'lines',
    'connectors.geometry and segments.geometry must resolve to Point and LineString ports'
  );
  const connectorRows = new Map<string, number>();
  const connectorCoordinates = new Map<string, string>();
  for (let row = 0; row < connectors.numRows; row++) {
    const path = 'connectors[' + row + ']';
    const id = readIdentifier(connectorCell('id', row), path + '.id');
    validateRequirement(EXTRACT_ID, !connectorRows.has(id), path + '.id must be unique');
    validatePartition(connectorCell('theme', row), connectorCell('type', row), 'connector', path);
    readVersion(connectorCell('version', row), path + '.version');
    validateRequirement(
      EXTRACT_ID,
      connectorPort.validity[row] === 1,
      path + '.geometry must be nonnull'
    );
    connectorRows.set(id, row);
    connectorCoordinates.set(id, connectorPort.readPoint(row).join(','));
  }

  const nodeIds = [...connectorRows.keys()].sort();
  const nodeIndices = new Map(nodeIds.map((id, index) => [id, index] as const));
  const connectorSourceFeatureRows = Uint32Array.from(nodeIds, id => connectorRows.get(id)!);
  const nodePositions = new Float32Array(2 * nodeIds.length);
  connectorSourceFeatureRows.forEach((row, node) => {
    nodePositions[2 * node] = connectorGeometry.positions[2 * row];
    nodePositions[2 * node + 1] = connectorGeometry.positions[2 * row + 1];
  });

  const segmentRows = new Map<string, {row: number; version: number}>();
  const segmentIds = new Set<string>();
  for (let row = 0; row < segments.numRows; row++) {
    const path = 'segments[' + row + ']';
    const id = readIdentifier(segmentCell('id', row), path + '.id');
    validateRequirement(EXTRACT_ID, !segmentIds.has(id), path + '.id must be unique');
    segmentIds.add(id);
    validatePartition(segmentCell('theme', row), segmentCell('type', row), 'segment', path);
    const version = readVersion(segmentCell('version', row), path + '.version');
    const subtype = segmentCell('subtype', row);
    validateRequirement(
      EXTRACT_ID,
      subtype === 'road' || subtype === 'rail' || subtype === 'water',
      path + '.subtype must be road, rail or water'
    );
    if (subtype === 'road') segmentRows.set(id, {row, version});
  }

  const geodesic = new EllipsoidGeodesicExact({
    semiMajorAxis: GPU_WGS84_SEMI_MAJOR_AXIS_METERS,
    semiMinorAxis: GPU_WGS84_SEMI_MAJOR_AXIS_METERS * (1 - GPU_WGS84_FLATTENING)
  });
  const roads = new Map<string, RoadSegment>();
  const directedEdges: NetworkEdge[] = [];
  const diagnostics: OvertureTransportationDiagnostic[] = [];
  for (const id of [...segmentRows.keys()].sort()) {
    const {row, version} = segmentRows.get(id)!;
    const path = 'segments[' + row + ']';
    const line = segmentPort.readLine(row);
    const rawReferences = readCellList(
      segmentCell('connectors', row),
      path + '.connectors',
      MAXIMUM_CONNECTORS_PER_SEGMENT
    );
    validateCapacity(
      EXTRACT_ID,
      path + '.connectors.length',
      rawReferences.length,
      2,
      MAXIMUM_CONNECTORS_PER_SEGMENT
    );
    const missingByCoordinate = new Map<string, {distance?: number; ambiguous?: boolean}>();
    const seenConnectorIds = new Set<string>();
    const references = rawReferences.map((value, index) => {
      const referencePath = path + '.connectors[' + index + ']';
      const entry = readCellRecord(value, referencePath);
      const connectorId = readIdentifier(entry['connector_id'], referencePath + '.connector_id');
      validateRequirement(
        EXTRACT_ID,
        nodeIndices.has(connectorId),
        referencePath + '.connector_id must identify a row in connectors: ' + connectorId
      );
      validateRequirement(
        EXTRACT_ID,
        !seenConnectorIds.has(connectorId),
        referencePath + '.connector_id must be unique on the segment'
      );
      seenConnectorIds.add(connectorId);
      const at = entry['at'];
      if (at == null) missingByCoordinate.set(connectorCoordinates.get(connectorId)!, {});
      return {
        id: connectorId,
        at: at == null ? undefined : readLinearPosition(at, referencePath + '.at')
      };
    });

    let lengthMeters = 0;
    let prior = line[0];
    for (const current of line) {
      if (prior[0] !== current[0] || prior[1] !== current[1]) {
        lengthMeters += geodesic.inverse(prior[1], prior[0], current[1], current[0]).s12;
      }
      prior = current;
      if (missingByCoordinate.size) {
        const match = missingByCoordinate.get(current.join(','));
        if (match) {
          match.ambiguous ||= match.distance !== undefined && match.distance !== lengthMeters;
          match.distance = lengthMeters;
        }
      }
    }
    validateRequirement(
      EXTRACT_ID,
      Number.isFinite(lengthMeters) && lengthMeters > 0,
      path + '.geometry must have positive finite WGS84 length'
    );

    const startKey = line[0].join(',');
    const endKey = line[line.length - 1].join(',');
    const ordered = references
      .map(reference => {
        const key = connectorCoordinates.get(reference.id)!;
        if (reference.at !== undefined) {
          let at = reference.at;
          if (lengthMeters < SHORT_SEGMENT_METERS) {
            if (at < ENDPOINT_REFERENCE_TOLERANCE && key === startKey) at = 0;
            if (1 - at < ENDPOINT_REFERENCE_TOLERANCE && key === endKey) at = 1;
          }
          return {id: reference.id, at};
        }
        const match = missingByCoordinate.get(key);
        validateRequirement(
          EXTRACT_ID,
          match?.distance !== undefined && !match.ambiguous,
          path +
            '.connectors.at must be explicit or the connector must match one distance along the LineString'
        );
        return {id: reference.id, at: match.distance / lengthMeters};
      })
      .sort((left, right) => left.at - right.at);
    validateRequirement(
      EXTRACT_ID,
      ordered[0].at === 0 && ordered[ordered.length - 1].at === 1,
      path + '.connectors.at must include both endpoints 0 and 1'
    );

    const rules = readTransportationRules(
      id,
      row,
      travelModes,
      {
        access_restrictions: segmentCell('access_restrictions', row),
        speed_limits: segmentCell('speed_limits', row),
        prohibited_transitions: segmentCell('prohibited_transitions', row)
      },
      diagnostics
    );
    // Equal keys mean identical geometry and rule attributes, which the audit reports as redundant.
    const segmentKey = JSON.stringify(
      [line, ...RECORD_ATTRIBUTE_COLUMNS.map(name => segmentCell(name, row))],
      (_key, value) => (typeof value === 'bigint' ? value.toString() : value)
    );
    const pieces: RoadSegment['pieces'][number][] = [];
    for (let index = 1; index < ordered.length; index++) {
      const lower = ordered[index - 1];
      const upper = ordered[index];
      validateRequirement(
        EXTRACT_ID,
        lower.at < upper.at,
        path + '.connectors.at must contain distinct linear positions'
      );
      const between = [lower.at, upper.at] as const;
      const piece: NetworkEdge['piece'] = {forward: undefined, backward: undefined};
      pieces.push(piece);
      for (const heading of HEADINGS) {
        const duration = getTransportationDuration(
          lengthMeters,
          between,
          heading,
          rules,
          props.defaultAccess === 'allowed',
          props.defaultSpeedMetersPerSecond
        );
        if (duration === undefined) continue;
        const distance = (upper.at - lower.at) * lengthMeters;
        const weight = Math.fround(duration);
        validateRequirement(
          EXTRACT_ID,
          Number.isFinite(weight) && weight > 0,
          path + '.edge duration must be positive and finite in float32 seconds'
        );
        validateMaximumCount(EXTRACT_ID, 'edgeCount', directedEdges.length + 1, MAXIMUM_EDGE_COUNT);
        const [fromConnectorId, toConnectorId] =
          heading === 'forward' ? [lower.id, upper.id] : [upper.id, lower.id];
        directedEdges.push({
          source: nodeIndices.get(fromConnectorId)!,
          destination: nodeIndices.get(toConnectorId)!,
          duration: weight,
          edge: {
            id: JSON.stringify([id, lower.id, upper.id, heading]),
            segmentId: id,
            segmentVersion: version,
            sourceFeatureRow: row,
            fromConnectorId,
            toConnectorId,
            heading,
            between,
            lengthMeters: distance,
            effectiveSpeedMetersPerSecond: distance / duration
          },
          piece,
          equivalenceKey: segmentKey + JSON.stringify(between)
        });
      }
    }

    roads.set(id, {
      id,
      sourceFeatureRow: row,
      connectors: ordered,
      pieces,
      connectorIndices: new Map(ordered.map((connector, index) => [connector.id, index])),
      prohibitions: rules.prohibitions
    });
  }

  // Sorting anchors numeric edge slots to node IDs, then preserves deterministic parallel edges.
  directedEdges.sort(
    (left, right) =>
      left.source - right.source ||
      left.destination - right.destination ||
      (left.edge.id < right.edge.id ? -1 : Number(left.edge.id > right.edge.id))
  );
  const offsets = new Uint32Array(nodeIds.length + 1);
  const neighbors = new Uint32Array(directedEdges.length);
  const weights = new Float32Array(directedEdges.length);
  const edges = directedEdges.map(({source, destination, duration, edge, piece}, index) => {
    offsets[source + 1]++;
    neighbors[index] = destination;
    weights[index] = duration;
    piece[edge.heading] = index;
    return edge;
  });
  for (let node = 1; node < offsets.length; node++) offsets[node] += offsets[node - 1];
  const physicalEdges = directedEdges.filter(
    ({edge, piece}) => edge.heading === 'forward' || piece.forward === undefined
  );
  const fromNodes = new Uint32Array(physicalEdges.length);
  const toNodes = new Uint32Array(physicalEdges.length);
  const lengths = new Float32Array(physicalEdges.length);
  const edgeDirections = new Uint32Array(physicalEdges.length);
  const edgeGroups = new Uint32Array(physicalEdges.length);
  const groupIndices = new Map<string, number>();
  const csrEdgeRows = new Uint32Array(physicalEdges.length * 2);
  for (const [
    index,
    {source, destination, edge, piece, equivalenceKey}
  ] of physicalEdges.entries()) {
    edgeGroups[index] = groupIndices.get(equivalenceKey) ?? groupIndices.size;
    groupIndices.set(equivalenceKey, edgeGroups[index]);
    const forward = piece.forward !== undefined;
    const backward = piece.backward !== undefined;
    fromNodes[index] = forward ? source : destination;
    toNodes[index] = forward ? destination : source;
    lengths[index] = edge.lengthMeters;
    edgeDirections[index] = (forward ? 1 : 0) | (backward ? 2 : 0);
    csrEdgeRows[2 * index] = piece.forward ?? 0xffffffff;
    csrEdgeRows[2 * index + 1] = piece.backward ?? 0xffffffff;
  }
  const restrictions = resolveTransportationRestrictions(roads, diagnostics);
  return {
    schemaVersion: props.schemaVersion,
    nodeIds,
    connectorSourceFeatureRows,
    topology: {offsets, neighbors, weights, nodePositions},
    auditInput: {
      network: {nodeCount: nodeIds.length, edges: {fromNodes, toNodes, lengths}},
      edgeDirections,
      edgeGroups,
      csrEdgeRows
    },
    nodePositionFrame: connectorPort.frame,
    precision: {segments: segmentPort.precision, connectors: connectorPort.precision},
    edges,
    restrictions,
    diagnostics,
    status: {
      complete: diagnostics.length ? 0 : 1,
      unresolvedCount: diagnostics.length,
      approximation:
        segmentPort.precision.roundedCoordinateCount ||
        connectorPort.precision.roundedCoordinateCount
          ? 1
          : 0
    }
  };
}
