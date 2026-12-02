// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Copies enumerable own fields in order, then includes declared fields missed by enumeration. */
export function snapshotEnumerableFields<Fields extends object>(
  input: Fields,
  declaredFields: readonly (keyof Fields)[],
  {
    captured = {},
    includeDeclaredData = false
  }: {
    captured?: Partial<Fields>;
    includeDeclaredData?: boolean;
  } = {}
): Fields {
  const fields = new Set(
    Reflect.ownKeys(input).filter(field =>
      Object.prototype.propertyIsEnumerable.call(input, field)
    ) as (keyof Fields)[]
  );
  for (const field of declaredFields) {
    if (fields.has(field)) continue;
    if (includeDeclaredData ? field in input : hasPropertyGetter(input, field)) fields.add(field);
  }
  return Object.fromEntries(
    Array.from(fields, field => [
      field,
      Object.hasOwn(captured, field) ? captured[field] : input[field]
    ])
  ) as Fields;
}

function hasPropertyGetter(input: object, field: PropertyKey): boolean {
  for (let current: object | null = input; current; current = Object.getPrototypeOf(current)) {
    const descriptor = Object.getOwnPropertyDescriptor(current, field);
    if (descriptor) return descriptor.get !== undefined;
  }
  return false;
}
