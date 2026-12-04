// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DataType, type Table} from 'apache-arrow';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  OvertureHeading,
  OvertureTransportationDiagnostic
} from './overture-transportation-types';

export const EXTRACT_ID = 'prepareOvertureTransportationExtract';

// Bound per-segment scoping work and rule materialization for this hosted adapter.
const MAXIMUM_RULE_COUNT = 256;
const MAXIMUM_SEQUENCE_LENGTH = 64;
// The pinned Overture SpeedValue schema specifies integer values from 1 to 350.
const MAXIMUM_SPEED_VALUE = 350;
const METERS_PER_MILE = 1609.344;
// Overture schema v1.18.0, Common / Scoping / TravelMode.
const TRAVEL_MODES: ReadonlySet<string> = new Set([
  'vehicle',
  'motor_vehicle',
  'car',
  'truck',
  'motorcycle',
  'foot',
  'bicycle',
  'bus',
  'hgv',
  'hov',
  'emergency'
]);
export const MAXIMUM_TRAVEL_MODES = TRAVEL_MODES.size;
const CONDITION_FIELDS = ['heading', 'during', 'mode', 'using', 'recognized', 'vehicle'] as const;

export const HEADINGS = ['forward', 'backward'] as const;
type RuleName = OvertureTransportationDiagnostic['rule'];
export type LinearRange = readonly [number, number];
export type CellRecord = Record<string, unknown>;

function isListCell(value: unknown): value is {length: number; get(index: number): unknown} {
  return (
    typeof value === 'object' &&
    value !== null &&
    'length' in value &&
    typeof value.length === 'number' &&
    Number.isSafeInteger(value.length) &&
    value.length >= 0 &&
    'get' in value &&
    typeof value.get === 'function'
  );
}

export function readCellRecord(value: unknown, path: string): CellRecord {
  validateRequirement(
    EXTRACT_ID,
    typeof value === 'object' && value !== null && !isListCell(value) && !Array.isArray(value),
    path + ' must be a nonnull Arrow struct'
  );
  return value as CellRecord;
}

export function readCellList(value: unknown, path: string, maximumCount: number): unknown[] {
  validateRequirement(
    EXTRACT_ID,
    isListCell(value) || Array.isArray(value),
    path + ' must be an Arrow list'
  );
  validateMaximumCount(EXTRACT_ID, path + '.length', value.length, maximumCount);
  return Array.isArray(value)
    ? value
    : Array.from({length: value.length}, (_, index) => value.get(index));
}

export function readIdentifier(value: unknown, path: string): string {
  validateRequirement(
    EXTRACT_ID,
    typeof value === 'string' && value.length > 0 && value.trim() === value,
    path + ' must be a nonempty trimmed identifier'
  );
  return value;
}

export function readTravelMode(value: unknown, path: string): string {
  const label = readIdentifier(value, path);
  validateRequirement(
    EXTRACT_ID,
    TRAVEL_MODES.has(label),
    path + ' must be a v1.18.0 travel mode; received ' + JSON.stringify(label)
  );
  return label;
}

function readListMemberType(type: DataType, path: string) {
  validateRequirement(
    EXTRACT_ID,
    DataType.isList(type) || DataType.isFixedSizeList(type),
    path + ' must be an Arrow list'
  );
  return type.children[0].type;
}

function readStructFields<Name extends string>(
  type: DataType,
  path: string,
  names: readonly Name[]
) {
  validateRequirement(EXTRACT_ID, DataType.isStruct(type), path + ' must be an Arrow struct');
  const fields = new Map<Name, DataType>();
  for (const name of names) {
    const matches = type.children.filter(field => field.name === name);
    validateRequirement(
      EXTRACT_ID,
      matches.length === 1,
      path + '.' + name + ' must occur exactly once in the Arrow schema; retain null fields'
    );
    fields.set(name, matches[0].type);
  }
  return (name: Name) => fields.get(name)!;
}

/** Refuses nested field projection before reading any rows. Arrow Null is explicit evidence. */
export function validateTransportationRuleSchema(table: Table): void {
  const typeOf = (name: string) => table.schema.fields.find(field => field.name === name)!.type;
  readStructFields(
    readListMemberType(typeOf('connectors'), 'segments.connectors'),
    'segments.connectors',
    ['connector_id', 'at']
  );
  const rules = [
    ['access_restrictions', ['access_type']],
    ['speed_limits', ['min_speed', 'max_speed', 'is_max_speed_variable']],
    ['prohibited_transitions', ['sequence', 'final_heading']]
  ] as const;
  for (const [rule, fields] of rules) {
    const path = 'segments.' + rule;
    const type = typeOf(rule);
    if (DataType.isNull(type)) continue;
    const members = readListMemberType(type, path);
    if (DataType.isNull(members)) continue;
    const fieldType = readStructFields(members, path, ['when', 'between', ...fields]);
    const when = fieldType('when');
    if (!DataType.isNull(when)) {
      const condition = readStructFields(when, path + '.when', CONDITION_FIELDS);
      if (!DataType.isNull(condition('mode')))
        readListMemberType(condition('mode'), path + '.when.mode');
    }
    const between = fieldType('between');
    if (!DataType.isNull(between)) readListMemberType(between, path + '.between');
    if (rule === 'speed_limits') {
      for (const name of ['min_speed', 'max_speed'] as const) {
        const speed = fieldType(name);
        if (!DataType.isNull(speed)) readStructFields(speed, path + '.' + name, ['unit', 'value']);
      }
    } else if (rule === 'prohibited_transitions') {
      readStructFields(
        readListMemberType(fieldType('sequence'), path + '.sequence'),
        path + '.sequence',
        ['connector_id', 'segment_id']
      );
    }
  }
}

function readHeading(value: unknown, path: string): OvertureHeading {
  validateRequirement(
    EXTRACT_ID,
    value === 'forward' || value === 'backward',
    path + ' must be forward or backward'
  );
  return value;
}

export function readLinearPosition(value: unknown, path: string): number {
  validateRequirement(
    EXTRACT_ID,
    typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1,
    path + ' must be a finite number in [0, 1]'
  );
  return value;
}

function readRange(value: unknown, path: string): LinearRange {
  if (value == null) return [0, 1];
  const range = readCellList(value, path, 2);
  validateRequirement(EXTRACT_ID, range.length === 2, path + ' must contain exactly two positions');
  const start = readLinearPosition(range[0], path + '[0]');
  const end = readLinearPosition(range[1], path + '[1]');
  validateRequirement(EXTRACT_ID, start < end, path + ' must have start < end');
  return [start, end];
}

type RuleScope = {heading?: OvertureHeading; between: LinearRange};
type ScopedRule<Value> = RuleScope & {value: Value};
export type ProhibitedTransition = RuleScope & {
  ruleIndex: number;
  sequence: readonly {connectorId: string; segmentId: string}[];
  finalHeading: OvertureHeading;
};

type EntryReader<Value> = (entry: CellRecord, path: string) => Value;

export function readTransportationRules(
  segmentId: string,
  sourceFeatureRow: number,
  travelModes: ReadonlySet<string>,
  columns: Record<RuleName, unknown>,
  diagnostics: OvertureTransportationDiagnostic[]
) {
  function readRules<Value>(name: RuleName, readEntry: EntryReader<Value>) {
    const cell = columns[name];
    if (cell == null) return [];
    const columnPath = 'segments.' + name + '[' + sourceFeatureRow + ']';
    const rules: (ScopedRule<Value> & {ruleIndex: number})[] = [];
    for (const [ruleIndex, rawEntry] of readCellList(
      cell,
      columnPath,
      MAXIMUM_RULE_COUNT
    ).entries()) {
      const path = columnPath + '[' + ruleIndex + ']';
      const entry = readCellRecord(rawEntry, path);
      const when = entry['when'] == null ? {} : readCellRecord(entry['when'], path + '.when');
      const heading =
        when['heading'] == null ? undefined : readHeading(when['heading'], path + '.when.heading');
      const between = readRange(entry['between'], path + '.between');
      if (when['mode'] != null) {
        const modes = readCellList(when['mode'], path + '.when.mode', MAXIMUM_TRAVEL_MODES);
        validateCapacity(
          EXTRACT_ID,
          path + '.when.mode.length',
          modes.length,
          1,
          MAXIMUM_TRAVEL_MODES
        );
        const matches = modes.map(mode => readTravelMode(mode, path + '.when.mode'));
        validateRequirement(
          EXTRACT_ID,
          new Set(matches).size === matches.length,
          path + '.when.mode must contain unique labels'
        );
        if (!matches.some(mode => travelModes.has(mode))) continue;
      }
      const unsupported = Object.keys(when).filter(
        key => key !== 'heading' && key !== 'mode' && when[key] != null
      );
      if (unsupported.length > 0) {
        diagnostics.push({
          segmentId,
          sourceFeatureRow,
          rule: name,
          ruleIndex,
          reason: 'unsupported-condition',
          details: unsupported.sort()
        });
        continue;
      }

      if (name === 'speed_limits') {
        const variable = entry['is_max_speed_variable'];
        validateRequirement(
          EXTRACT_ID,
          variable == null || typeof variable === 'boolean',
          path + '.is_max_speed_variable must be boolean or null'
        );
        if (variable) {
          diagnostics.push({
            segmentId,
            sourceFeatureRow,
            rule: name,
            ruleIndex,
            reason: 'variable-speed',
            details: ['is_max_speed_variable']
          });
          continue;
        }
      }
      rules.push({heading, between, ruleIndex, value: readEntry(entry, path)});
    }
    return rules;
  }

  const access = readRules('access_restrictions', (entry, path) => {
    const value = entry['access_type'];
    validateRequirement(
      EXTRACT_ID,
      value === 'allowed' || value === 'denied' || value === 'designated',
      path + '.access_type must be allowed, denied or designated'
    );
    return value !== 'denied';
  });

  const speed = readRules('speed_limits', (entry, path) => {
    const maximum = entry['max_speed'];
    const minimum = entry['min_speed'];
    validateRequirement(
      EXTRACT_ID,
      maximum != null || minimum != null,
      path + ' must provide max_speed or min_speed'
    );
    const minimumSpeed = minimum == null ? undefined : readSpeed(minimum, path + '.min_speed');
    const maximumSpeed = maximum == null ? undefined : readSpeed(maximum, path + '.max_speed');
    validateRequirement(
      EXTRACT_ID,
      minimumSpeed === undefined || maximumSpeed === undefined || minimumSpeed <= maximumSpeed,
      path + '.min_speed must not exceed max_speed in meters per second'
    );
    return {minimumSpeed, maximumSpeed};
  });

  const prohibitions: ProhibitedTransition[] = readRules(
    'prohibited_transitions',
    (entry, path) => {
      const sequencePath = path + '.sequence';
      const rawSequence = readCellList(entry['sequence'], sequencePath, MAXIMUM_SEQUENCE_LENGTH);
      validateCapacity(
        EXTRACT_ID,
        sequencePath + '.length',
        rawSequence.length,
        1,
        MAXIMUM_SEQUENCE_LENGTH
      );
      const sequence = rawSequence.map((value, index) => {
        const itemPath = sequencePath + '[' + index + ']';
        const pair = readCellRecord(value, itemPath);
        return {
          connectorId: readIdentifier(pair['connector_id'], itemPath + '.connector_id'),
          segmentId: readIdentifier(pair['segment_id'], itemPath + '.segment_id')
        };
      });
      validateRequirement(
        EXTRACT_ID,
        new Set(
          sequence.map(({connectorId, segmentId}) => JSON.stringify([connectorId, segmentId]))
        ).size === sequence.length,
        sequencePath + ' must have unique connector and segment pairs'
      );
      return {sequence, finalHeading: readHeading(entry['final_heading'], path + '.final_heading')};
    }
  ).map(({value, ...scope}) => ({...scope, ...value}));
  return {access, speed, prohibitions};
}

function readSpeed(speed: unknown, path: string): number {
  const record = readCellRecord(speed, path);
  const value = record['value'];
  const unit = record['unit'];
  validateRequirement(
    EXTRACT_ID,
    typeof value === 'number' &&
      Number.isInteger(value) &&
      value >= 1 &&
      value <= MAXIMUM_SPEED_VALUE,
    path + '.value must be an integer in [1, 350]'
  );
  validateRequirement(
    EXTRACT_ID,
    unit === 'mph' || unit === 'km/h',
    path + '.unit must be mph or km/h'
  );
  return value * (unit === 'mph' ? METERS_PER_MILE / 3600 : 1000 / 3600);
}

function getDeterminingValue<Value>(
  rules: readonly ScopedRule<Value>[],
  heading: OvertureHeading,
  start: number,
  end: number
): Value | undefined {
  for (let index = rules.length - 1; index >= 0; index--) {
    const {heading: ruleHeading, between, value} = rules[index];
    if ((!ruleHeading || ruleHeading === heading) && between[0] <= start && end <= between[1]) {
      return value;
    }
  }
  return undefined;
}

/** Integrates cost over constant-rule spans while retaining only published connector junctions. */
export function getTransportationDuration(
  lengthMeters: number,
  between: LinearRange,
  heading: OvertureHeading,
  rules: ReturnType<typeof readTransportationRules>,
  defaultAccess: boolean,
  defaultSpeed: number
): number | undefined {
  const [start, end] = between;
  const cuts = new Set([start, end]);
  for (const rule of [...rules.access, ...rules.speed]) {
    if (rule.heading && rule.heading !== heading) continue;
    for (const boundary of rule.between) {
      if (start < boundary && boundary < end) cuts.add(boundary);
    }
  }
  const ordered = [...cuts].sort((left, right) => left - right);
  let duration = 0;
  for (let index = 1; index < ordered.length; index++) {
    const lower = ordered[index - 1];
    const upper = ordered[index];
    if (!(getDeterminingValue(rules.access, heading, lower, upper) ?? defaultAccess))
      return undefined;
    const speedRule = getDeterminingValue(rules.speed, heading, lower, upper);
    const speed = speedRule?.maximumSpeed ?? Math.max(defaultSpeed, speedRule?.minimumSpeed ?? 0);
    duration += ((upper - lower) * lengthMeters) / speed;
  }
  return duration;
}
