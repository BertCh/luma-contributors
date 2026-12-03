// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ShaderModule} from '@luma.gl/shaders';
import {validateRequirement} from './analysis-validation-error';
import {UINT64_LESS_SHADER_MODULE} from './uint64-wgsl';
import {validateWGSLIdentifier} from './wgsl-identifiers';

/** Element type of the sorted storage array searched by {@link getBinarySearchWGSL}. @internal */
export type BinarySearchKeyType = 'u32' | 'f32' | 'u64';

const WGSL_IDENTIFIER_SUFFIX_PATTERN = /^[\p{XID_Continue}]+$/u;
type BinarySearchComparison = (left: string, right: string) => string;

/**
 * Returns WGSL for lower- and upper-bound binary search over a sorted storage binding declared
 * through `createWGSLKernelNode` (or `getWGSLKernelBinding`), so `${bindingName}` and
 * `${bindingName}Offset` exist. Contributor contract rule 11: use this instead of a local
 * `lowerBound`.
 *
 * Generated functions, with `Suffix` = `functionSuffix` (default: the binding name with its first
 * letter in upper case):
 * - `lowerBoundSuffix(first: u32, last: u32, key: K) -> u32`: the first element index `i` in
 *   `[first, last)` with `element(i) >= key`, or `last` when there is none.
 * - `upperBoundSuffix(first: u32, last: u32, key: K) -> u32`: the first `i` in `[first, last)` with
 *   `element(i) > key`, or `last`.
 *
 * `[first, last)` are element indices; the elements must be sorted ascending in the order below.
 * A reversed range (`first > last`) is empty and both functions return `first` without reading an
 * element, so the result is always in `[first, max(first, last)]`.
 * The count of keys equal to `key` is `upper - lower`, and the last element at most `key` (the
 * `lastAtMost` pattern) is `upper - 1` when `upper > first`. Each call runs at most 33 iterations.
 *
 * Key types:
 * - `'u32'`: `K = u32`, element `i` is `binding[offset + i]`.
 * - `'f32'`: `K = f32`, compared through the order-preserving key of `getOrderedKey` (negative
 *   NaNs, `-inf`, ..., `-0`, `+0`, ..., `+inf`, positive NaNs). That is the order of a `GPUSort`
 *   on ordered keys and agrees with `<` for non-NaN values except that `-0 < +0`. The generated
 *   module carries a private copy of the key function named `getBinarySearchOrderedKeySuffix`, so it
 *   does not depend on `GET_ORDERED_KEY_WGSL`.
 * - `'u64'`: `K = vec2<u32>` as `(high, low)` words, the in-shader order of `uint64-wgsl.ts`, of
 *   `CELL_KEY_WGSL` and of published luma.gl (`dggs_u64_*`). Storage keeps the low word first, as
 *   Arrow `Int64` and the time words do: element `i` is `binding[offset + 2i]` (low) and
 *   `binding[offset + 2i + 1]` (high), compared as unsigned 64-bit integers.
 *
 * @param bindingName WGSL name of the sorted `u32` (`'u32'`, `'u64'`) or `f32` (`'f32'`) binding.
 * @param keyType Element type. Defaults to `'u32'`.
 * @param functionSuffix Suffix of the generated function names; needed when one module searches
 *   the same binding with two key types.
 * @internal
 */
export function getBinarySearchWGSL(
  bindingName: string,
  keyType: BinarySearchKeyType = 'u32',
  functionSuffix: string = bindingName.charAt(0).toUpperCase() + bindingName.slice(1)
): string {
  validateWGSLIdentifier('getBinarySearchWGSL', 'bindingName', bindingName);
  validateWGSLIdentifier('getBinarySearchWGSL', 'binding offset', `${bindingName}Offset`);
  if (!WGSL_IDENTIFIER_SUFFIX_PATTERN.test(functionSuffix)) {
    throw new Error(
      `getBinarySearchWGSL bindingName and functionSuffix must be WGSL identifiers, got ${bindingName}, ${functionSuffix}`
    );
  }
  let declarations = '';
  let isBelow: BinarySearchComparison;
  let isAtMost: BinarySearchComparison;
  if (keyType === 'f32') {
    const orderedKey = `getBinarySearchOrderedKey${functionSuffix}`;
    declarations = `fn ${orderedKey}(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`;
    isBelow = (left, right) => `${orderedKey}(${left}) < ${orderedKey}(${right})`;
    isAtMost = (left, right) => `${orderedKey}(${left}) <= ${orderedKey}(${right})`;
  } else if (keyType === 'u64') {
    isBelow = (left, right) =>
      `(${left}.x < ${right}.x || (${left}.x == ${right}.x && ${left}.y < ${right}.y))`;
    isAtMost = (left, right) =>
      `(${left}.x < ${right}.x || (${left}.x == ${right}.x && ${left}.y <= ${right}.y))`;
  } else {
    isBelow = (left, right) => `${left} < ${right}`;
    isAtMost = (left, right) => `${left} <= ${right}`;
  }
  const lowerBound = getBinarySearchFunctionWGSL(
    bindingName,
    keyType,
    `lowerBound${functionSuffix}`,
    isBelow
  );
  const upperBound = getBinarySearchFunctionWGSL(
    bindingName,
    keyType,
    `upperBound${functionSuffix}`,
    isAtMost
  );
  return /* wgsl */ `
${declarations}${lowerBound}${upperBound}`;
}

/**
 * Module for `lowerBound<functionSuffix>(first, last, key)` over packed uint64 keys.
 * The kernel supplies `bindingName: array<u32>` and `bindingNameOffset` in uint32 words. Each
 * stored key is `(low, high)`. Pass the query as `vec2<u32>(high, low)` in the shader.
 * The insertion index is relative to the view, in `[first, last]`, and equals `first` for an
 * empty or reversed range. The caller bounds the range by the view's live key count.
 * Give each specialization in a shader a distinct function suffix. The assembler shares the
 * comparison dependency across specializations.
 * When also using raw `UINT64_WGSL` in the kernel, use the raw search generator instead.
 * @internal
 */
export function getUint64LowerBoundShaderModule(
  bindingName: string,
  functionSuffix: string
): ShaderModule {
  const id = 'getUint64LowerBoundShaderModule';
  validateWGSLIdentifier(id, 'bindingName', bindingName);
  validateRequirement(
    id,
    WGSL_IDENTIFIER_SUFFIX_PATTERN.test(functionSuffix),
    `functionSuffix must be a nonempty WGSL identifier suffix, received ${functionSuffix}`
  );
  const functionName = `lowerBound${functionSuffix}`;
  validateRequirement(
    id,
    !['max', 'bool', 'u32', 'vec2', 'isLessUint64', functionName].includes(bindingName) &&
      `${bindingName}Offset` !== functionName,
    `bindingName and its generated offset must be distinct from the search function, comparison helper and WGSL built-ins, received ${bindingName}`
  );
  return {
    name: `analysis-uint64-lower-bound-${bindingName}-${functionSuffix}`,
    source: getBinarySearchFunctionWGSL(
      bindingName,
      'u64',
      functionName,
      (left, right) => `isLessUint64(${left}, ${right})`
    ),
    dependencies: [UINT64_LESS_SHADER_MODULE]
  };
}

function getBinarySearchFunctionWGSL(
  bindingName: string,
  keyType: BinarySearchKeyType,
  functionName: string,
  comparison: BinarySearchComparison
): string {
  // A local or parameter takes precedence over the storage declaration with the same name.
  const getLocalName = (name: string) => (name === bindingName ? `${name}_` : name);
  const first = getLocalName('first');
  const last = getLocalName('last');
  const key = getLocalName('key');
  const low = getLocalName('low');
  const high = getLocalName('high');
  const middle = getLocalName('middle');
  const value = getLocalName('value');
  const elementIndex = `${bindingName}Offset + ${keyType === 'u64' ? `2u * ${middle}` : middle}`;
  const element =
    keyType === 'u64'
      ? `vec2<u32>(${bindingName}[${elementIndex} + 1u], ${bindingName}[${elementIndex}])`
      : `${bindingName}[${elementIndex}]`;
  const keyWGSL = keyType === 'u64' ? 'vec2<u32>' : keyType;
  return /* wgsl */ `
fn ${functionName}(${first}: u32, ${last}: u32, ${key}: ${keyWGSL}) -> u32 {
  var ${low} = ${first};
  var ${high} = max(${first}, ${last});
  while (${low} < ${high}) {
    let ${middle} = ${low} + (${high} - ${low}) / 2u;
    let ${value} = ${element};
    if (${comparison(value, key)}) {
      ${low} = ${middle} + 1u;
    } else {
      ${high} = ${middle};
    }
  }
  return ${low};
}
`;
}
