// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GraphDataView, GraphVectorView} from '@luma.gl/graph/gpu-core';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  snapshotConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

type KeysOfUnion<Props> = Props extends object ? keyof Props : never;

type CellNestedFields<Props> = Props extends object
  ? {
      [Field in keyof Props]-?: NonNullable<Props[Field]> extends object
        ? NonNullable<Props[Field]> extends GraphDataView | GraphVectorView | Buffer
          ? never
          : readonly [Field, CellConstructionFields<NonNullable<Props[Field]>>]
        : never;
    }[keyof Props]
  : never;

/** Explicit configuration fields; graph views are leaves and keep their live identity. @internal */
export type CellConstructionFields<Props> = readonly (
  | KeysOfUnion<Props>
  | CellNestedFields<Props>
)[];

type FieldSelection = readonly (PropertyKey | readonly [PropertyKey, FieldSelection])[];

type SelectedKey<Selection> = Selection extends readonly [infer Key, FieldSelection]
  ? Key
  : Selection;

type NestedFields<Selection, Field> = Selection extends readonly [
  Field,
  infer Nested extends FieldSelection
]
  ? Nested
  : never;

type CellConstructionSnapshot<Props, Fields extends FieldSelection> = {
  readonly [Field in keyof Props as Extract<
    Field,
    SelectedKey<Fields[number]>
  >]: Field extends 'spatialContext'
    ? ReturnType<typeof snapshotConstructionSpatialContext> | Extract<Props[Field], undefined>
    : [NestedFields<Fields[number], Field>] extends [never]
      ? Props[Field]
      : CellConstructionSnapshot<Props[Field], NestedFields<Fields[number], Field>>;
};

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
  const captured = snapshotConstructionFields(props, [...selectedKeys]);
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
