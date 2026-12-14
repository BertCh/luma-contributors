// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFieldSubset,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

type InvalidSpatialContext<Props> = Props extends object
  ? 'spatialContext' extends keyof Props
    ? Props['spatialContext'] extends GPUSpatialContext | undefined
      ? never
      : Props
    : never
  : never;

type CellPropertyKeys<Props> = Props extends object ? keyof Props : never;
type CellPropertyValue<Props, Field extends PropertyKey> = Props extends object
  ? Field extends keyof Props
    ? Props[Field]
    : undefined
  : never;

type CellNestedFields<
  Props,
  Field extends CellPropertyKeys<Props> = CellPropertyKeys<Props>
> = Field extends unknown
  ? Exclude<CellPropertyValue<Props, Field>, undefined> extends infer Value
    ? [Value] extends [object]
      ? [Extract<Value, GraphDataView | GraphVectorView | Buffer>] extends [never]
        ? readonly [Field, CellConstructionFields<Value>]
        : never
      : never
    : never
  : never;

/** Explicit configuration fields; graph views are leaves and keep their live identity. @internal */
export type CellConstructionFields<Props> = [InvalidSpatialContext<Props>] extends [never]
  ? readonly (CellPropertyKeys<Props> | CellNestedFields<Props>)[]
  : never;

type FieldSelection = readonly (PropertyKey | readonly [PropertyKey, FieldSelection])[];

type SelectedKey<Selection> = Selection extends readonly [infer Key, FieldSelection]
  ? Key
  : Selection;

type SingleLiteralKey<Key extends PropertyKey, Whole = Key> = Key extends unknown
  ? [Whole] extends [Key]
    ? {} extends Record<Key, unknown>
      ? never
      : Key
    : never
  : never;

// Only a fixed tuple position with one literal key guarantees that key was selected.
type GuaranteedKeys<Fields extends FieldSelection> = [Fields] extends [
  readonly [infer Head extends FieldSelection[number], ...infer Tail extends FieldSelection]
]
  ? SingleLiteralKey<SelectedKey<Head>> | GuaranteedKeys<Tail>
  : never;

type NestedFields<Selection, Field> = Selection extends readonly [
  infer Key,
  infer Nested extends FieldSelection
]
  ? Field extends Key
    ? Nested
    : never
  : never;

type CellFieldSnapshot<Value, Field, Selection> = Field extends 'spatialContext'
  ? ReturnType<typeof snapshotConstructionSpatialContext> | Extract<Value, undefined>
  :
      | (Field extends Extract<Selection, PropertyKey> ? Value : never)
      | ([NestedFields<Selection, Field>] extends [never]
          ? never
          : CellConstructionSnapshot<Value, NestedFields<Selection, Field>>);

type CellSnapshotFields<Props, Fields extends FieldSelection> = {
  readonly [Field in keyof Props as Field extends GuaranteedKeys<Fields>
    ? Field
    : never]: CellFieldSnapshot<Props[Field], Field, Fields[number]>;
} & {
  readonly [Field in keyof Props as Field extends SelectedKey<Fields[number]>
    ? Field extends GuaranteedKeys<Fields>
      ? never
      : Field
    : never]?: CellFieldSnapshot<Props[Field], Field, Fields[number]>;
};

type MergeSnapshot<Snapshot> = {[Field in keyof Snapshot]: Snapshot[Field]};

type CellConstructionSnapshot<Props, Fields extends FieldSelection> = Props extends object
  ? MergeSnapshot<CellSnapshotFields<Props, Fields>>
  : Props;

/** Capture validated cell configuration, including nested options and output selections. @internal */
export function snapshotCellConstruction<
  Props extends object,
  const Fields extends CellConstructionFields<Props>
>(props: Props, fields: Fields): CellConstructionSnapshot<Props, Fields> {
  return captureCellFields(
    props as Record<PropertyKey, unknown>,
    fields
  ) as CellConstructionSnapshot<Props, Fields>;
}

function captureCellFields(props: Record<PropertyKey, unknown>, fields: FieldSelection) {
  const selectedKeys = new Set<string | symbol>();
  for (const field of fields) {
    const key = typeof field === 'object' ? field[0] : field;
    const propertyKey = typeof key === 'number' ? String(key) : key;
    if (selectedKeys.has(propertyKey)) {
      throw new Error(`snapshotCellConstruction: duplicate selection for "${String(propertyKey)}"`);
    }
    selectedKeys.add(propertyKey);
  }
  const captured = captureConstructionFieldSubset(props, [...selectedKeys]);
  const result = {...captured};
  for (const field of fields) {
    if (typeof field === 'object' && captured[field[0]] !== undefined) {
      result[field[0]] = captureCellFields(
        captured[field[0]] as Record<PropertyKey, unknown>,
        field[1]
      );
    }
  }
  if (captured['spatialContext'])
    result['spatialContext'] = snapshotConstructionSpatialContext(
      captured['spatialContext'] as GPUSpatialContext
    );
  return Object.freeze(result);
}
