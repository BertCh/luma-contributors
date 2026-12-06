// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';

export function makeDecodeScoreProbe(kernelSource: string, queryRow = 0, valueWidth = 1) {
  // The interpreter has no cross-invocation barriers. Execute all lanes of each
  // original phase in order, running only the dot and reading its score directly.
  const [setup, partial, reduction, score] = kernelSource
    .slice(kernelSource.indexOf('  let lane = localInvocationIndex;'))
    .split('workgroupBarrier();');
  const reductionStart = reduction.indexOf('if (channelLane < distance)');
  const source = `
${kernelSource.slice(0, kernelSource.lastIndexOf('@compute'))}
@group(0) @binding(5) var<storage, read_write> observed: array<f32>;
fn probeLdexp(probeSignificand: f32, probeExponent: i32) -> f32 {
  return probeSignificand * pow(2.0, f32(probeExponent));
}
struct ProbeFraction { fract: f32, exp: i32 }
fn probeFrexp(probeInput: f32) -> ProbeFraction {
  let bits = bitcast<u32>(probeInput);
  return ProbeFraction(bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u),
  i32((bits >> 23u) & 255u) - 126);
}
@compute @workgroup_size(1, 1, 1)
fn probe() {
  let workgroupIndex = ${queryRow}u;
  for (var localInvocationIndex = 0u; localInvocationIndex < 64u; localInvocationIndex++) {
  ${setup}
  }
  let tileLength = 2u;
  let keyStart = 0u;
  let headBatch = 0u;
  let queryRow = ${queryRow}u;
  let queryBase = ${4 * queryRow}u;
  let scale = 0.5;
  let validParameters = true;
  for (var lane = 0u; lane < 64u; lane++) {
  ${partial}
  }
  ${reduction.slice(0, reductionStart)}
  for (var lane = 0u; lane < 64u; lane++) {
      let channelLane = lane % 32u;
      ${reduction.slice(reductionStart)}
  }
  }
  for (var lane = 0u; lane < 64u; lane++) {
  let channelLane = lane % 32u;
  let localKey = lane / 32u;
  let keyRow = localKey;
  let included = true;
  let adjustment = 0.0;
  ${score.slice(score.indexOf('if (channelLane == 0u'))}
  }
  for (var row = 0u; row < 2u; row++) {
    observed[2u * row] = bitcast<f32>(tileScores[row].x);
    observed[2u * row + 1u] = f32(tileScores[row].y);
  }
}`
    .replaceAll('ldexp(', 'probeLdexp(')
    .replaceAll('frexp(', 'probeFrexp(');
  const observed = new Float32Array(4);
  const arrays: Record<string, Float32Array> = {
    query: new Float32Array(4 * (queryRow + 1)),
    key: new Float32Array(8),
    inputValues: new Float32Array(2 * valueWidth),
    mask: queryRow ? Float32Array.of(0, -Infinity, 0, 0) : Float32Array.of(0, 0),
    destination: new Float32Array(queryRow + 1),
    observed
  };
  const bindings = Object.fromEntries(
    new WgslReflect(source).storage.map(binding => [binding.binding, arrays[binding.name]])
  );
  const statements = new WgslParser().parse(source.replace(/^override .*;$/gm, ''));
  return (query: readonly number[], keys: readonly number[]) => {
    arrays['query'].set(query, 4 * queryRow);
    arrays['key'].set(keys);
    observed.fill(NaN);
    new WgslExec(statements).dispatchWorkgroups('probe', 1, {0: bindings});
    return Array.from(observed);
  };
}
