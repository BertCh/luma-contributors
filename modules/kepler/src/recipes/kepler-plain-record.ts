// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isPlainRecordPrototype} from '@luma-contributors/analysis/analysis-core';

export function isKeplerPlainRecord(value: unknown): value is Record<string, unknown> {
  return (
    value !== null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    isPlainRecordPrototype(Object.getPrototypeOf(value))
  );
}

/** Keep own fields and their original accessor receivers, without exposing inherited fields. */
export function copyKeplerOwnRecord(value: Record<string, unknown>): Record<string, unknown> {
  const descriptors = Object.getOwnPropertyDescriptors(value);
  for (const key of Reflect.ownKeys(descriptors)) {
    const descriptor = Reflect.get(descriptors, key) as PropertyDescriptor;
    const {get: getter, set: setter} = descriptor;
    if (getter) descriptor.get = () => Reflect.apply(getter, value, []);
    if (setter) descriptor.set = input => Reflect.apply(setter, value, [input]);
  }
  return Object.create(null, descriptors);
}

/** Apply the strict array checks to a foreign realm's Array.prototype as well. */
export function hasKeplerPlainArrayPrototype(prototype: object | null): boolean {
  if (prototype === Array.prototype) return true;
  if (!Array.isArray(prototype)) return false;
  const arrayConstructor = Object.getOwnPropertyDescriptor(prototype, 'constructor')?.value;
  return (
    typeof arrayConstructor === 'function' &&
    Function.prototype.toString.call(arrayConstructor) ===
      Function.prototype.toString.call(Array) &&
    arrayConstructor.prototype === prototype
  );
}
