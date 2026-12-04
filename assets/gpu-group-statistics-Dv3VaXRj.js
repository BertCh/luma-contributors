import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n,n as r,r as i,t as a}from"./construction-snapshot-DoJVhTks.js";import{n as o,t as s}from"./sum-overflow-nodes-CulFt17D.js";import{A as c,C as l,D as u,E as d,O as f,_ as p,f as m,j as h,u as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as y,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as x,n as S,r as C}from"./cell-key-wgsl-ZjNTwhE5.js";import{c as w,r as T,s as E}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as D}from"./finite-mean-wgsl-BLGvSKXq.js";import{t as O}from"./gpu-scan-DYqXBYCv.js";import{t as k}from"./gpu-sort-DJW-ayr2.js";import{t as A}from"./gpu-uint32-gather-BYA6opaB.js";import{t as j}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{r as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as N}from"./order-statistic-wgsl-q-L2t-35.js";import{i as P,n as F,r as I}from"./tiled-key-union-DLOuzB_Z.js";var L=4294967295;function R(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function z(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function B(e,t){return{name:e,view:t,type:`atomic<u32>`,access:`read_write`}}var V=`
fn isFiniteBits(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}

fn getValueKey(rawBits: u32) -> u32 {
  if (!isFiniteBits(rawBits)) {
    return 0xffffffffu;
  }
  var bits = rawBits;
  if ((bits & 0x7fffffffu) == 0u) {
    bits = 0u;
  }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`;function H(e,n){let{id:r,operation:i,structure:a,valueChunks:s,means:c,output:l}=n,{rowCount:u,positionGroups:d,permutation:f,offsets:p}=a,m=Array.from({length:4},(n,i)=>t(e,`${r}-moment-power-${i+1}`,`float32`,u)),h=[],g=t(e,`${r}-source-positions`,`uint32`,u);h.push(o(e,{id:`${r}-source-positions`,operation:i,variant:`source-positions`,bindings:[R(`permutation`,f),z(`sourcePositions`,g)],invocationCount:u,body:`sourcePositions[sourcePositionsOffset + permutation[permutationOffset + index]] = index;`}));for(let[t,{valueBits:n,rowOffset:l}]of s.entries())h.push(o(e,{id:s.length===1?`${r}-moment-terms`:`${r}-moment-terms-${t}`,operation:i,variant:`moment-terms`,bindings:[R(`rowGroups`,a.rowGroups),R(`sourcePositions`,g),R(`valueBits`,n),R(`means`,c,`f32`),...m.map((e,t)=>z(`power${t+1}`,e,`f32`))],invocationCount:n.length,rowOffset:l,declarations:V,body:`let sourceRow = index + GROUP_ROW_OFFSET;
  let position = sourcePositions[sourcePositionsOffset + sourceRow];
  let group = rowGroups[rowGroupsOffset + sourceRow];
  var deviation = 0.0;
  var scaledDeviation = 0.0;
  if (group != ${L}u) {
    let bits = valueBits[valueBitsOffset + index];
    if (isFiniteBits(bits)) {
      let value = bitcast<f32>(bits);
      let mean = means[meansOffset + 2u * group];
      let scaleExponent = i32(means[meansOffset + 2u * group + 1u]);
      deviation = value - mean;
      scaledDeviation = deviation;
      if (scaleExponent > 0) {
        // Scale before subtracting or cubing: either unscaled operation could overflow.
        scaledDeviation = ldexp(value, -scaleExponent) - ldexp(mean, -scaleExponent);
      }
    }
  }
  let squared = deviation * deviation;
  power1[power1Offset + position] = scaledDeviation;
  power2[power2Offset + position] = squared;
  power3[power3Offset + position] = scaledDeviation * scaledDeviation * scaledDeviation;
  power4[power4Offset + position] = squared * squared;`}));for(let t=1;t<u;t*=2)h.push(o(e,{id:`${r}-moment-merge-${t}`,operation:i,variant:`moment-merge`,bindings:[R(`positionGroups`,d),R(`offsets`,p),...m.map((e,t)=>z(`power${t+1}`,e,`f32`))],invocationCount:Math.ceil(u/(2*t)),halfWidth:t,body:`let blockBegin = index * GROUP_HALF_WIDTH * 2u;
  let midpoint = blockBegin + GROUP_HALF_WIDTH;
  if (midpoint >= arrayLength(&positionGroups) - positionGroupsOffset) {
    return;
  }
  let group = positionGroups[positionGroupsOffset + midpoint];
  if (group == ${L}u) {
    return;
  }
  let groupBegin = offsets[offsetsOffset + group];
  if (groupBegin >= midpoint) {
    return;
  }
  let root = max(groupBegin, blockBegin);
  ${m.map((e,t)=>{let n=`power${t+1}`;return`${n}[${n}Offset + root] += ${n}[${n}Offset + midpoint];`}).join(`
  `)}`}));return h.push(o(e,{id:`${r}-moments`,operation:i,variant:`moments`,bindings:[R(`positionGroups`,d),R(`means`,c,`f32`),...m.map((e,t)=>R(`power${t+1}`,e,`f32`)),z(`momentSums`,l,`f32`)],invocationCount:u,body:`let group = positionGroups[positionGroupsOffset + index];
  if (group == ${L}u) {
    return;
  }
  if (index > 0u && positionGroups[positionGroupsOffset + index - 1u] == group) {
    return;
  }
  let scaleExponent = i32(means[meansOffset + 2u * group + 1u]);
  momentSums[momentSumsOffset + 4u * group] = ${n.retainScaledOddMoments?`power1[power1Offset + index]`:`ldexp(power1[power1Offset + index], scaleExponent)`};
  momentSums[momentSumsOffset + 4u * group + 1u] = power2[power2Offset + index];
  // Three bounded exponent steps also handle a zero sum when 3 * scaleExponent exceeds 127.
  momentSums[momentSumsOffset + 4u * group + 2u] = ${n.retainScaledOddMoments?`power3[power3Offset + index]`:`ldexp(ldexp(ldexp(power3[power3Offset + index], scaleExponent), scaleExponent), scaleExponent)`};
  momentSums[momentSumsOffset + 4u * group + 3u] = power4[power4Offset + index];`})),h}var ee=30;function te(e){return`
const SAMPLE_VARIANCE: bool = ${e===`sample`};

fn getMomentM2(count: u32, sums: vec4f) -> f32 {
  let n = f32(count);
  let delta = sums.x / n;
  var m2 = sums.y - sums.x * delta;
  if (m2 <= 1.9073486e-6 * sums.y) {
    m2 = 0.0;
  }
  return max(m2, 0.0);
}

fn getMomentVariance(count: u32, m2: f32) -> f32 {
  if (SAMPLE_VARIANCE) {
    return select(getNaN(), m2 / f32(count - 1u), count >= 2u);
  }
  return m2 / f32(count);
}

fn getMomentSkewness(count: u32, sums: vec4f, m2: f32) -> f32 {
  if (m2 == 0.0) {
    return getNaN();
  }
  let n = f32(count);
  let delta = sums.x / n;
  let m3 = sums.z - 3.0 * delta * sums.y + 2.0 * n * delta * delta * delta;
  let scale = m2 / n;
  return (m3 / n) / (scale * sqrt(scale));
}

fn getMomentKurtosis(count: u32, sums: vec4f, m2: f32) -> f32 {
  if (m2 == 0.0) {
    return getNaN();
  }
  let n = f32(count);
  let delta = sums.x / n;
  let delta2 = delta * delta;
  let m4 = sums.w - 4.0 * delta * sums.z + 6.0 * delta2 * sums.y - 3.0 * n * delta2 * delta2;
  let scale = m2 / n;
  return (m4 / n) / (scale * scale) - 3.0;
}
`}var ne=256,U=256;function W(e,n){let{id:r,operation:i,structure:a,valueChunks:c,needs:l,output:u}=n,{capacity:d,rowCount:f}=a,p=[],m=(n,i)=>t(e,`${r}-${n}`,`uint32`,i),h=(n,i)=>t(e,`${r}-${n}`,`float32`,i),g=m(`finite-counts`,d),_=l.sum||l.moments||l.zScore,v=!!u.sum||!!u.mean||l.moments||l.zScore,y=_&&v?m(`sum-words`,3*d+(n.scaleMode===`per-group`?d:1)):void 0,b=u.fixedPointSum,x=`
const SUM_SCALE_INDEX: u32 = ${3*d}u;
const FIXED_POINT_HEADROOM_BITS: u32 = ${w(f)}u;
${T}`,O=l.moments||l.zScore,k=l.minimum||O?m(`minimum-keys`,d):void 0,A=l.maximum||O?m(`maximum-keys`,d):void 0,j=!!u.mean||O,M=O?h(`means`,2*d):void 0;if(p.push(o(e,{id:`${r}-clear`,operation:i,variant:`clear`,bindings:[z(`finiteCounts`,g),...y?[z(`sumWords`,y)]:[],...b?[z(`sums`,b)]:[],...k?[z(`minimumKeys`,k)]:[],...A?[z(`maximumKeys`,A)]:[]],invocationCount:d,body:`finiteCounts[finiteCountsOffset + index] = 0u;
  ${y?`for (var word = 0u; word < 3u; word++) {
    sumWords[sumWordsOffset + 3u * index + word] = 0u;
  }
  if (index == 0u) {
    sumWords[sumWordsOffset + ${3*d}u] = 0u;
  }`:``}
  ${b?`sums[sumsOffset + 2u * index] = 0u;
  sums[sumsOffset + 2u * index + 1u] = 0u;`:``}
  ${k?`minimumKeys[minimumKeysOffset + index] = 0xffffffffu;`:``}
  ${A?`maximumKeys[maximumKeysOffset + index] = 0u;`:``}`})),y&&n.scaleMode===`per-group`&&p.push(o(e,{id:`${r}-clear-group-scales`,operation:i,variant:`clear-group-scales`,bindings:[z(`sumWords`,y)],invocationCount:d,body:`sumWords[sumWordsOffset + ${3*d}u + index] = 0u;`})),y)for(let[t,{valueBits:s,rowOffset:l,rowGroups:u}]of c.entries())p.push(o(e,{id:c.length===1?`${r}-sum-scale`:`${r}-sum-scale-${t}`,operation:i,variant:`sum-scale`,bindings:[R(`rowGroups`,u??a.rowGroups),R(`valueBits`,s),B(`sumWords`,y),...n.scaleMode===`per-group`?[B(`finiteCounts`,g)]:[]],invocationCount:s.length,rowOffset:l,guardIndex:!1,declarations:`${x}
var<workgroup> workgroupExponentBits: atomic<u32>;`,body:n.scaleMode===`per-group`?`if (index < INVOCATION_COUNT) {
    let group = rowGroups[rowGroupsOffset + index + GROUP_ROW_OFFSET];
    let bits = valueBits[valueBitsOffset + index];
    if (group != ${L}u && (bits & 0x7fffffffu) < 0x7f800000u) {
      atomicAdd(&finiteCounts[finiteCountsOffset + group], 1u);
      atomicMax(&sumWords[sumWordsOffset + SUM_SCALE_INDEX + group], getFixedPointExponentBits(bitcast<f32>(valueBits[valueBitsOffset + index])));
    }
  }`:`if (localInvocationIndex == 0u) {
    atomicStore(&workgroupExponentBits, 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT && rowGroups[rowGroupsOffset + index + GROUP_ROW_OFFSET] != ${L}u) {
    // 0 for zero and for non-finite values, which step 3 skips.
    let exponentBits = getFixedPointExponentBits(bitcast<f32>(valueBits[valueBitsOffset + index]));
    if (exponentBits != 0u) {
      atomicMax(&workgroupExponentBits, exponentBits);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let workgroupMaximum = atomicLoad(&workgroupExponentBits);
    if (workgroupMaximum != 0u) {
      atomicMax(&sumWords[sumWordsOffset + SUM_SCALE_INDEX], workgroupMaximum);
    }
  }`}));let N=d<=ne,P=y?`${x}
${E(`sumWords`)}
fn getSumUnitExponent(group: u32) -> i32 {
  return getFixedPointUnitExponent(
    atomicLoad(&sumWords[sumWordsOffset + SUM_SCALE_INDEX${n.scaleMode===`per-group`?` + group`:``}]),
    ${n.scaleMode===`per-group`?`firstLeadingBit(max(atomicLoad(&finiteCounts[finiteCountsOffset + group]), 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`}
  );
}`:``;for(let[t,{valueBits:s,rowOffset:l,rowGroups:u}]of c.entries())p.push(o(e,{id:c.length===1?`${r}-accumulate`:`${r}-accumulate-${t}`,operation:i,variant:`accumulate`,bindings:[R(`rowGroups`,u??a.rowGroups),R(`valueBits`,s),B(`finiteCounts`,g),...y?[B(`sumWords`,y)]:[],...b?[B(`sums`,b)]:[],...k?[B(`minimumKeys`,k)]:[],...A?[B(`maximumKeys`,A)]:[]],invocationCount:s.length,rowOffset:l,...N?{guardIndex:!1,declarations:`${C(n.sumScale)}
${V}
${P}
const GROUP_CAPACITY: u32 = ${d}u;
var<workgroup> localCounts: array<atomic<u32>, ${d}>;
${y?`var<workgroup> localWords: array<atomic<u32>, ${3*d}>;
const localWordsOffset: u32 = 0u;
${E(`localWords`)}`:``}
${b?`var<workgroup> localSums: array<atomic<u32>, ${2*d}>;`:``}
${k?`var<workgroup> localMinimums: array<atomic<u32>, ${d}>;`:``}
${A?`var<workgroup> localMaximums: array<atomic<u32>, ${d}>;`:``}`,body:`for (var slot = localInvocationIndex; slot < GROUP_CAPACITY; slot += ${U}u) {
    atomicStore(&localCounts[slot], 0u);
    ${y?`for (var word = 0u; word < 3u; word++) {
      atomicStore(&localWords[3u * slot + word], 0u);
    }`:``}
    ${b?`atomicStore(&localSums[2u * slot], 0u);
    atomicStore(&localSums[2u * slot + 1u], 0u);`:``}
    ${k?`atomicStore(&localMinimums[slot], 0xffffffffu);`:``}
    ${A?`atomicStore(&localMaximums[slot], 0u);`:``}
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let group = rowGroups[rowGroupsOffset + index + GROUP_ROW_OFFSET];
    let bits = valueBits[valueBitsOffset + index];
    if (group != ${L}u && isFiniteBits(bits)) {
      atomicAdd(&localCounts[group], 1u);
      ${y?`addFixedPointToLocalWords(group, quantizeFixedPoint(bitcast<f32>(bits), getSumUnitExponent(group)));`:``}
      ${b?`let value = cellScaleValue(bitcast<f32>(bits));
      let previous = atomicAdd(&localSums[2u * group], value.y);
      let high = value.x + select(0u, 1u, previous + value.y < previous);
      if (high != 0u) {
        atomicAdd(&localSums[2u * group + 1u], high);
      }`:``}
      ${k?`atomicMin(&localMinimums[group], getValueKey(bits));`:``}
      ${A?`atomicMax(&localMaximums[group], getValueKey(bits));`:``}
    }
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot < GROUP_CAPACITY; slot += ${U}u) {
    let count = atomicLoad(&localCounts[slot]);
    if (count != 0u) {
      ${y&&n.scaleMode===`per-group`?``:`atomicAdd(&finiteCounts[finiteCountsOffset + slot], count);`}
      ${y?`addFixedPointToSumWords(slot, vec3<u32>(
        atomicLoad(&localWords[3u * slot]),
        atomicLoad(&localWords[3u * slot + 1u]),
        atomicLoad(&localWords[3u * slot + 2u])
      ));`:``}
      ${b?`let localLow = atomicLoad(&localSums[2u * slot]);
      let previous = atomicAdd(&sums[sumsOffset + 2u * slot], localLow);
      let high = atomicLoad(&localSums[2u * slot + 1u]) + select(0u, 1u, previous + localLow < previous);
      if (high != 0u) {
        atomicAdd(&sums[sumsOffset + 2u * slot + 1u], high);
      }`:``}
      ${k?`atomicMin(&minimumKeys[minimumKeysOffset + slot], atomicLoad(&localMinimums[slot]));`:``}
      ${A?`atomicMax(&maximumKeys[maximumKeysOffset + slot], atomicLoad(&localMaximums[slot]));`:``}
    }
  }`}:{declarations:`${C(n.sumScale)}
${V}
${P}`,body:`let group = rowGroups[rowGroupsOffset + index + GROUP_ROW_OFFSET];
  if (group == ${L}u) {
    return;
  }
  let bits = valueBits[valueBitsOffset + index];
  if (!isFiniteBits(bits)) {
    return;
  }
  ${y&&n.scaleMode===`per-group`?``:`atomicAdd(&finiteCounts[finiteCountsOffset + group], 1u);`}
  ${y?`addFixedPointToSumWords(group, quantizeFixedPoint(bitcast<f32>(bits), getSumUnitExponent(group)));`:``}
  ${b?`let value = cellScaleValue(bitcast<f32>(bits));
  let previous = atomicAdd(&sums[sumsOffset + 2u * group], value.y);
  let high = value.x + select(0u, 1u, previous + value.y < previous);
  if (high != 0u) {
    atomicAdd(&sums[sumsOffset + 2u * group + 1u], high);
  }`:``}
  ${k?`atomicMin(&minimumKeys[minimumKeysOffset + group], getValueKey(bits));`:``}
  ${A?`atomicMax(&maximumKeys[maximumKeysOffset + group], getValueKey(bits));`:``}`}}));if(u.status?.sumOverflow&&p.push(...s(e,{id:`${r}-sum-overflow`,capacity:d,sumScale:n.sumScale,useGroupDispatchUniforms:!0,chunks:c.map(e=>({values:e.valueBits,groups:e.rowGroups??a.rowGroups,rowOffset:e.rowOffset})),output:u.status.sumOverflow})),(u.validCount||y)&&p.push(o(e,{id:`${r}-finish-sums`,operation:i,variant:`finish-sums`,bindings:[R(`finiteCounts`,g),...y?[R(`sumWords`,y)]:[],...u.validCount?[z(`countsOut`,u.validCount)]:[],...u.sum?[z(`sumValuesOut`,u.sum,`f32`)]:[],...u.mean?[z(`meansOut`,u.mean,`f32`)]:[],...M&&k&&A?[z(`meanScratch`,M,`f32`),R(`minimumKeys`,k),R(`maximumKeys`,A)]:[]],invocationCount:d,declarations:`${S}
${y?`${x}\n${D}`:``}`,body:`let count = finiteCounts[finiteCountsOffset + index];
  ${u.validCount?`countsOut[countsOutOffset + index] = count;`:``}
  ${y?`let base = sumWordsOffset + 3u * index;
  // The exact integer sum, rounded once to the nearest float32.
  let words = vec3<u32>(sumWords[base], sumWords[base + 1u], sumWords[base + 2u]);
  let unitExponent = getFixedPointUnitExponent(sumWords[sumWordsOffset + SUM_SCALE_INDEX${n.scaleMode===`per-group`?` + index`:``}], ${n.scaleMode===`per-group`?`firstLeadingBit(max(count, 1u)) + 1u`:`FIXED_POINT_HEADROOM_BITS`});
  let total = getFixedPointFloat(words, unitExponent);
  ${u.sum?`sumValuesOut[sumValuesOutOffset + index] = total;`:``}
  ${j?`// Divide the exact integer total by the exact count before rounding to float32.
  let mean = getFiniteFixedPointMean(words, unitExponent, count);`:``}
  ${u.mean?`meansOut[meansOutOffset + index] = mean;`:``}
  ${M?`meanScratch[meanScratchOffset + 2u * index] = mean;
  let magnitudeBits = max(
    bitcast<u32>(decodeOrderedKey(minimumKeys[minimumKeysOffset + index])) & 0x7fffffffu,
    bitcast<u32>(decodeOrderedKey(maximumKeys[maximumKeysOffset + index])) & 0x7fffffffu
  );
  let scaleExponent = max(i32(magnitudeBits >> 23u) - 127 - ${ee}, 0);
  meanScratch[meanScratchOffset + 2u * index + 1u] = f32(select(0, scaleExponent, count > 0u));`:``}`:``}`})),(u.minimum||u.maximum)&&p.push(o(e,{id:`${r}-finish-extremes`,operation:i,variant:`finish-extremes`,bindings:[R(`finiteCounts`,g),...k?[R(`minimumKeys`,k)]:[],...A?[R(`maximumKeys`,A)]:[],...u.minimum?[z(`minimumsOut`,u.minimum,`f32`)]:[],...u.maximum?[z(`maximumsOut`,u.maximum,`f32`)]:[]],invocationCount:d,declarations:S,body:`let isEmpty = finiteCounts[finiteCountsOffset + index] == 0u;
  ${k&&u.minimum?`minimumsOut[minimumsOutOffset + index] = select(decodeOrderedKey(minimumKeys[minimumKeysOffset + index]), getNaN(), isEmpty);`:``}
  ${A&&u.maximum?`maximumsOut[maximumsOutOffset + index] = select(decodeOrderedKey(maximumKeys[maximumKeysOffset + index]), getNaN(), isEmpty);`:``}`})),!O||!M)return{nodes:p,finiteCounts:g};let F=h(`moment-sums`,4*d);if(p.push(...n.getMomentNodes?n.getMomentNodes(M,F):H(e,{id:r,operation:i,structure:a,valueChunks:c,means:M,output:F})),(u.variance||u.standardDeviation||u.skewness||u.kurtosis)&&p.push(o(e,{id:`${r}-finish-moments`,operation:i,variant:`finish-moments`,bindings:[R(`finiteCounts`,g),R(`momentSums`,F,`f32`),...u.variance?[z(`variancesOut`,u.variance,`f32`)]:[],...u.standardDeviation?[z(`deviationsOut`,u.standardDeviation,`f32`)]:[],...u.skewness?[z(`skewnessOut`,u.skewness,`f32`)]:[],...u.kurtosis?[z(`kurtosisOut`,u.kurtosis,`f32`)]:[]],invocationCount:d,declarations:`${S}
${te(n.variance)}`,body:`let count = finiteCounts[finiteCountsOffset + index];
  let nan = getNaN();
  var variance = nan;
  var skewness = nan;
  var kurtosis = nan;
  if (count > 0u) {
    let sums = vec4f(
      momentSums[momentSumsOffset + 4u * index],
      momentSums[momentSumsOffset + 4u * index + 1u],
      momentSums[momentSumsOffset + 4u * index + 2u],
      momentSums[momentSumsOffset + 4u * index + 3u]
    );
    let m2 = getMomentM2(count, sums);
    variance = getMomentVariance(count, m2);
    skewness = getMomentSkewness(count, sums, m2);
    kurtosis = getMomentKurtosis(count, sums, m2);
  }
  ${u.variance?`variancesOut[variancesOutOffset + index] = variance;`:``}
  ${u.standardDeviation?`deviationsOut[deviationsOutOffset + index] = select(nan, sqrt(variance), count > 0u && (!SAMPLE_VARIANCE || count >= 2u));`:``}
  ${u.skewness?`skewnessOut[skewnessOutOffset + index] = skewness;`:``}
  ${u.kurtosis?`kurtosisOut[kurtosisOutOffset + index] = kurtosis;`:``}`})),u.zScores)for(let[t,{valueBits:s,rowOffset:l,rowGroups:d}]of c.entries())p.push(o(e,{id:c.length===1?`${r}-z-scores`:`${r}-z-scores-${t}`,operation:i,variant:`z-scores`,bindings:[R(`rowGroups`,d??a.rowGroups),R(`valueBits`,s),R(`means`,M,`f32`),R(`finiteCounts`,g),R(`momentSums`,F,`f32`),z(`zScoresOut`,u.zScores,`f32`)],invocationCount:s.length,rowOffset:l,declarations:`${S}
${te(n.variance)}
fn isFiniteBits(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}`,body:`let group = rowGroups[rowGroupsOffset + index + GROUP_ROW_OFFSET];
  let bits = valueBits[valueBitsOffset + index];
  var z = getNaN();
  if (group != ${L}u && isFiniteBits(bits)) {
    let count = finiteCounts[finiteCountsOffset + group];
    let sums = vec4f(
      momentSums[momentSumsOffset + 4u * group],
      momentSums[momentSumsOffset + 4u * group + 1u],
      momentSums[momentSumsOffset + 4u * group + 2u],
      momentSums[momentSumsOffset + 4u * group + 3u]
    );
    let m2 = getMomentM2(count, sums);
    let variance = select(0.0, getMomentVariance(count, m2), count >= 2u || !SAMPLE_VARIANCE);
    // Centre on the mean the variance uses: the shift mean plus delta = S1 / n. delta is at most
    // half a float32 step of the mean, so it survives only when it is subtracted from the
    // deviation, never when it is added to the mean. A shader compiler may rewrite
    // (v - mean) - delta as v - (mean + delta) and lose it (measured on the test GPU: values
    // 1e7 .. 1e7 + 3 came out 0.39 off). The deviation therefore passes through a bit operation
    // with a runtime zero the compiler cannot see (a group index is below 2^31), which fixes
    // its rounding before delta is subtracted.
    let delta = sums.x / f32(count);
    let runtimeZero = group >> 31u;
    let deviation = bitcast<f32>(
      bitcast<u32>(bitcast<f32>(bits) - means[meansOffset + 2u * group]) | runtimeZero
    );
    let centered = deviation - delta;
    z = select(centered / sqrt(variance), 0.0, m2 == 0.0 || !(variance > 0.0));
  }
  zScoresOut[zScoresOutOffset + index + GROUP_ROW_OFFSET] = z;`}));return{nodes:p,finiteCounts:g}}function G(e,t){let{id:n,keyLow:r,keyHigh:i,rowIds:a}=t,o=j(e,{id:n,operation:`GPUGroupStatistics`,indices:t.initialRows??a,indicesAreIdentity:!t.initialRows,keys:[...i?[{view:i}]:[],{view:r,keyBits:t.lowKeyBits??32}]}),s=i||t.initialRows?void 0:o.sortedPrimaryKeys;return{nodes:[...o.nodes],permutation:o.sortedIndices,sortedKeyLow:s,sortedKeyHigh:i?o.sortedPrimaryKeys:void 0}}function K(e,n){let{id:r,operation:i,output:a}=n,s=n.keys.length,c=a.rowCount.length,l=n.keys.format===`uint32x2`,u=n.keyCount,d=u!==void 0,f=d?u:4294967295,p=d?Math.max(1,32-Math.clz32(u)):32,m=(n,i)=>t(e,`${r}-${n}`,`uint32`,i),h=[],_=m(`key-low`,s),v=l?m(`key-high`,s):void 0,y=m(`row-ids`,s),b=0,x=g(n.keys),S=n.mask?g(n.mask):void 0;for(let[t,n]of x.entries()){let a=S?.[t];n.length!==0&&(h.push(o(e,{id:x.length===1?`${r}-prepare`:`${r}-prepare-${t}`,operation:i,variant:`prepare`,bindings:[R(`keys`,n),...a?[R(`mask`,a)]:[],z(`keyLow`,_),...v?[z(`keyHigh`,v)]:[],z(`rowIds`,y)],invocationCount:n.length,rowOffset:b,body:`let sourceRow = index + GROUP_ROW_OFFSET;
  ${l?`var low = keys[keysOffset + 2u * index];
  var high = keys[keysOffset + 2u * index + 1u];
  var isValid = !(low == 0xffffffffu && high == 0xffffffffu);`:`var low = keys[keysOffset + index];
  var isValid = low != 0xffffffffu;`}
  ${a?`if (mask[maskOffset + index] == 0u) {
    isValid = false;
  }`:``}
  ${d?`if (low >= ${u}u) {\n    isValid = false;\n  }`:``}
  if (!isValid) {
    low = ${f}u;
    ${l?`high = 0xffffffffu;`:``}
  }
  keyLow[keyLowOffset + sourceRow] = low;
  ${l?`keyHigh[keyHighOffset + sourceRow] = high;`:``}
  rowIds[rowIdsOffset + sourceRow] = sourceRow;`})),b+=n.length)}let C=G(e,{id:`${r}-order`,keyLow:_,keyHigh:v,rowIds:y,lowKeyBits:p});h.push(...C.nodes);let w=C.permutation,T=C.sortedKeyLow;T||(T=m(`sorted-low`,s),h.push(...new A({id:`${r}-gather-sorted-low`,source:_,indices:w,output:T}).getCommandNodes(e)));let E=C.sortedKeyHigh,D=()=>[R(`sortedLow`,T),...E?[R(`sortedHigh`,E)]:[]],k=e=>l?`vec2u(sortedHigh[sortedHighOffset + ${e}], sortedLow[sortedLowOffset + ${e}])`:`vec2u(0u, sortedLow[sortedLowOffset + ${e}])`,j=`const TWO_WORDS: bool = ${l};
fn isInvalidKey(key: vec2u) -> bool {
  return key.y == ${f}u && (!TWO_WORDS || key.x == 0xffffffffu);
}`,N=m(`heads`,s),P=m(`valid-count`,1);h.push(o(e,{id:`${r}-heads`,operation:i,variant:`heads`,bindings:[...D(),z(`heads`,N),z(`validCount`,P)],invocationCount:s,declarations:`const ROW_COUNT: u32 = ${s}u;
${j}`,body:`let key = ${k(`index`)};
  let isValid = !isInvalidKey(key);
  var isHead = isValid;
  if (isValid && index > 0u) {
    isHead = any(key != ${k(`index - 1u`)});
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);
  let isLastValid = isValid && (index + 1u == ROW_COUNT || isInvalidKey(${k(`index + 1u`)}));
  if (isLastValid) {
    validCount[validCountOffset] = index + 1u;
  } else if (index == 0u && !isValid) {
    validCount[validCountOffset] = 0u;
  }`}));let F=m(`offsets`,c+1),I=m(`group-total`,1),B=m(`position-groups`,s);if(d)h.push(o(e,{id:`${r}-dense-offsets`,operation:i,variant:`dense-offsets`,bindings:[...D(),R(`validCount`,P),z(`offsets`,F),z(`groupTotal`,I)],invocationCount:c+1,body:`var low = 0u;
  var high = validCount[validCountOffset];
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedLow[sortedLowOffset + middle] < index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  offsets[offsetsOffset + index] = low;
  if (index == 0u) {
    groupTotal[groupTotalOffset] = ${c}u;
  }`}),o(e,{id:`${r}-dense-position-groups`,operation:i,variant:`dense-position-groups`,bindings:[...D(),R(`validCount`,P),z(`positionGroups`,B)],invocationCount:s,body:`positionGroups[positionGroupsOffset + index] =
    select(0xffffffffu, sortedLow[sortedLowOffset + index], index < validCount[validCountOffset]);`}));else{let t=m(`group-indices`,s);h.push(...new O({id:`${r}-scan`,input:N,output:t,mode:`exclusive`}).getCommandNodes(e)),h.push(o(e,{id:`${r}-offsets`,operation:i,variant:`offsets`,bindings:[R(`heads`,N),R(`groupIndices`,t),R(`validCount`,P),z(`offsets`,F),z(`groupTotal`,I),z(`positionGroups`,B)],invocationCount:s,declarations:`const ROW_COUNT: u32 = ${s}u;
const CAPACITY: u32 = ${c}u;`,body:`let isHead = heads[headsOffset + index] != 0u;
  let group = groupIndices[groupIndicesOffset + index] + select(0u, 1u, isHead) - 1u;
  let isValid = index < validCount[validCountOffset];
  positionGroups[positionGroupsOffset + index] = select(0xffffffffu, group, isValid && group < CAPACITY);
  if (isHead && group <= CAPACITY) {
    offsets[offsetsOffset + group] = index;
  }
  if (index == 0u) {
    let last = ROW_COUNT - 1u;
    let total = groupIndices[groupIndicesOffset + last] + heads[headsOffset + last];
    groupTotal[groupTotalOffset] = total;
    if (total <= CAPACITY) {
      offsets[offsetsOffset + total] = validCount[validCountOffset];
    }
  }`}))}let V=m(`row-groups`,s);return h.push(o(e,{id:`${r}-row-groups`,operation:i,variant:`row-groups`,bindings:[R(`permutation`,w),R(`positionGroups`,B),z(`rowGroups`,V)],invocationCount:s,body:`rowGroups[rowGroupsOffset + permutation[permutationOffset + index]] =
    positionGroups[positionGroupsOffset + index];`})),d?h.push(o(e,{id:`${r}-groups`,operation:i,variant:`dense-groups`,bindings:[R(`offsets`,F),z(`keysOut`,a.keys),z(`countsOut`,a.rowCount)],invocationCount:c,body:`keysOut[keysOutOffset + index] = index;
  countsOut[countsOutOffset + index] = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];`})):h.push(o(e,{id:`${r}-groups`,operation:i,variant:`groups`,bindings:[R(`offsets`,F),R(`groupTotal`,I),...D(),z(`keysOut`,a.keys),z(`countsOut`,a.rowCount)],invocationCount:c,declarations:`const CAPACITY: u32 = ${c}u;
const GROUP_NONE: u32 = ${L}u;`,body:`if (index >= min(groupTotal[groupTotalOffset], CAPACITY)) {
    ${l?`keysOut[keysOutOffset + 2u * index] = 0xffffffffu;
    keysOut[keysOutOffset + 2u * index + 1u] = 0xffffffffu;`:`keysOut[keysOutOffset + index] = 0xffffffffu;`}
    countsOut[countsOutOffset + index] = 0u;
    return;
  }
  let begin = offsets[offsetsOffset + index];
  let key = ${k(`begin`)};
  ${l?`keysOut[keysOutOffset + 2u * index] = key.y;
  keysOut[keysOutOffset + 2u * index + 1u] = key.x;`:`keysOut[keysOutOffset + index] = key.y;`}
  countsOut[countsOutOffset + index] = offsets[offsetsOffset + index + 1u] - begin;`})),h.push(M(e,{id:`${r}-publish`,operation:i,requiredCount:I,output:{ids:a.rowCount,status:a.status}})),{nodes:h,structure:{rowCount:s,capacity:c,twoWords:l,permutation:w,keyLow:_,lowKeyBits:p,keyHigh:v,rowIds:y,offsets:F,groupTotal:I,positionGroups:B,rowGroups:V}}}var re=`
${N}

fn getQuantile(begin: u32, count: u32, p: f32) -> f32 {
  if (count == 0u || !isOrderStatisticProbability(p)) {
    return getNaN();
  }
  if (p == 0.0) {
    return decodeOrderedKey(sortedKeys[sortedKeysOffset + begin]);
  }
  if (p == 1.0) {
    return decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + count - 1u]);
  }
  // Counts stay below 2^31, so this is a runtime zero that blocks multiply-add fusion.
  let zero = count >> 31u;
  let h = roundOrderStatisticStep(f32(count - 1u) * p, zero);
  let floorH = floor(h);
  let lowIndex = min(u32(floorH), count - 1u);
  let low = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lowIndex]);
  if (lowIndex + 1u >= count) {
    return low;
  }
  let high = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lowIndex + 1u]);
  return interpolateOrderStatistic(low, high, h - floorH, zero);
}
`;function ie(e,n){let{id:r,operation:i,structure:a,valueBits:s,finiteCounts:c,output:l}=n,{rowCount:u,capacity:d}=a,f=[],p=(n,i=u)=>t(e,`${r}-${n}`,`uint32`,i),m=p(`value-keys`);f.push(o(e,{id:`${r}-value-keys`,operation:i,variant:`value-keys`,bindings:[R(`valueBits`,s),z(`valueKeys`,m)],invocationCount:u,declarations:V,body:`valueKeys[valueKeysOffset + index] = getValueKey(valueBits[valueBitsOffset + index]);`}));let h=p(`rows-by-value`);f.push(...new k({id:`${r}-sort-value`,keys:m,values:a.rowIds,outputKeys:p(`sorted-value-scratch`),outputValues:h,keyBits:32}).getCommandNodes(e));let g=G(e,{id:`${r}-order`,keyLow:a.keyLow,keyHigh:a.keyHigh,rowIds:a.rowIds,initialRows:h,lowKeyBits:a.lowKeyBits});f.push(...g.nodes);let _=p(`sorted-keys`);f.push(...new A({id:`${r}-gather-sorted-keys`,source:m,indices:g.permutation,output:_}).getCommandNodes(e));let v=`${S}
${V}
${re}`;if(l.median&&f.push(o(e,{id:`${r}-medians`,operation:i,variant:`medians`,bindings:[R(`finiteCounts`,c),R(`offsets`,a.offsets),R(`sortedKeys`,_),z(`mediansOut`,l.median,`f32`)],invocationCount:d,declarations:v,body:`let count = finiteCounts[finiteCountsOffset + index];
  var begin = 0u;
  if (count > 0u) {
    begin = offsets[offsetsOffset + index];
  }
  mediansOut[mediansOutOffset + index] = getQuantile(begin, count, 0.5);`})),l.quantiles&&n.probabilities){let t=n.probabilities.length;f.push(o(e,{id:`${r}-percentiles`,operation:i,variant:`percentiles`,bindings:[R(`finiteCounts`,c),R(`offsets`,a.offsets),R(`sortedKeys`,_),R(`fractions`,n.probabilities,`f32`),z(`percentilesOut`,l.quantiles,`f32`)],invocationCount:d*t,declarations:`${v}
const PERCENTILE_COUNT: u32 = ${t}u;`,body:`let group = index / PERCENTILE_COUNT;
  let count = finiteCounts[finiteCountsOffset + group];
  var begin = 0u;
  if (count > 0u) {
    begin = offsets[offsetsOffset + group];
  }
  percentilesOut[percentilesOutOffset + index] =
    getQuantile(begin, count, fractions[fractionsOffset + index % PERCENTILE_COUNT]);`}))}let y=!!l.modes,b=!!l.uniqueCount;if(!y&&!b)return f;let x=p(`run-heads`);f.push(o(e,{id:`${r}-run-heads`,operation:i,variant:`run-heads`,bindings:[R(`sortedKeys`,_),R(`positionGroups`,a.positionGroups),R(`offsets`,a.offsets),z(`heads`,x)],invocationCount:u,body:`let group = positionGroups[positionGroupsOffset + index];
  let key = sortedKeys[sortedKeysOffset + index];
  var isHead = group != 0xffffffffu && key != 0xffffffffu;
  if (isHead && index != offsets[offsetsOffset + group]) {
    isHead = key != sortedKeys[sortedKeysOffset + index - 1u];
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);`}));let C=p(`unique-counts`,d),w=y?p(`maximum-run-lengths`,d):void 0,T=y?p(`mode-runs`,d):void 0;if(f.push(o(e,{id:`${r}-run-clear`,operation:i,variant:`run-clear`,bindings:[z(`uniqueCounts`,C),...w?[z(`maximumLengths`,w)]:[],...T?[z(`modeRuns`,T)]:[]],invocationCount:d,body:`uniqueCounts[uniqueCountsOffset + index] = 0u;
  ${w?`maximumLengths[maximumLengthsOffset + index] = 0u;`:``}
  ${T?`modeRuns[modeRunsOffset + index] = 0xffffffffu;`:``}`})),!y)f.push(o(e,{id:`${r}-count-runs`,operation:i,variant:`count-runs`,bindings:[R(`heads`,x),R(`positionGroups`,a.positionGroups),B(`uniqueCounts`,C)],invocationCount:u,body:`if (heads[headsOffset + index] != 0u) {
    atomicAdd(&uniqueCounts[uniqueCountsOffset + positionGroups[positionGroupsOffset + index]], 1u);
  }`}));else if(w&&T){let t=p(`run-indices`);f.push(...new O({id:`${r}-run-scan`,input:x,output:t,mode:`exclusive`}).getCommandNodes(e));let n=p(`run-starts`);f.push(o(e,{id:`${r}-run-starts`,operation:i,variant:`run-starts`,bindings:[R(`heads`,x),R(`runIndices`,t),z(`runStarts`,n)],invocationCount:u,body:`if (heads[headsOffset + index] != 0u) {
    runStarts[runStartsOffset + runIndices[runIndicesOffset + index]] = index;
  }`}));let s=()=>[R(`heads`,x),R(`runIndices`,t),R(`runStarts`,n),R(`positionGroups`,a.positionGroups),R(`offsets`,a.offsets),R(`finiteCounts`,c)],m=`const ROW_COUNT: u32 = ${u}u;`,h=`let run = runIndices[runIndicesOffset + index];
  let group = positionGroups[positionGroupsOffset + index];
  let totalRuns = runIndices[runIndicesOffset + ROW_COUNT - 1u] + heads[headsOffset + ROW_COUNT - 1u];
  var nextStart = ROW_COUNT;
  if (run + 1u < totalRuns) {
    nextStart = runStarts[runStartsOffset + run + 1u];
  }
  let runEnd = min(nextStart, offsets[offsetsOffset + group] + finiteCounts[finiteCountsOffset + group]);
  let runLength = runEnd - index;`;f.push(o(e,{id:`${r}-run-lengths`,operation:i,variant:`run-lengths`,bindings:[...s(),B(`maximumLengths`,w),...b?[B(`uniqueCounts`,C)]:[]],invocationCount:u,declarations:m,body:`if (heads[headsOffset + index] == 0u) {
    return;
  }
  ${h}
  atomicMax(&maximumLengths[maximumLengthsOffset + group], runLength);
  ${b?`atomicAdd(&uniqueCounts[uniqueCountsOffset + group], 1u);`:``}`})),f.push(o(e,{id:`${r}-mode-runs`,operation:i,variant:`mode-runs`,bindings:[...s(),B(`maximumLengths`,w),B(`modeRuns`,T)],invocationCount:u,declarations:m,body:`if (heads[headsOffset + index] == 0u) {
    return;
  }
  ${h}
  if (runLength == atomicLoad(&maximumLengths[maximumLengthsOffset + group])) {
    atomicMin(&modeRuns[modeRunsOffset + group], run);
  }`})),f.push(o(e,{id:`${r}-finish-modes`,operation:i,variant:`finish-modes`,bindings:[R(`finiteCounts`,c),R(`modeRuns`,T),R(`runStarts`,n),R(`sortedKeys`,_),z(`modesOut`,l.modes,`f32`)],invocationCount:d,declarations:S,body:`var mode = getNaN();
  if (finiteCounts[finiteCountsOffset + index] > 0u) {
    mode = decodeOrderedKey(
      sortedKeys[sortedKeysOffset + runStarts[runStartsOffset + modeRuns[modeRunsOffset + index]]]
    );
  }
  modesOut[modesOutOffset + index] = mode;`}))}return l.uniqueCount&&f.push(o(e,{id:`${r}-finish-unique`,operation:i,variant:`finish-unique`,bindings:[R(`uniqueCounts`,C),z(`uniqueOut`,l.uniqueCount)],invocationCount:d,body:`uniqueOut[uniqueOutOffset + index] = uniqueCounts[uniqueCountsOffset + index];`})),f}function ae(e,n,r,i,a,s){let c=[],l=n.output.keys.length,u=t=>{c.push(o(e,{...t,operation:`GPUGroupStatistics`}))},d=(n,a,o,s)=>{let c=t(e,`${r}-tile-${o}-${a}`,n.format,i),l=n.rowByteLength/4;u({id:`${r}-tile-${o}-${a}-pad`,invocationCount:i,bindings:[z(`destination`,c)],body:Array.from({length:l},(e,t)=>`destination[destinationOffset + ${l}u * index + ${t}u] = ${s}u;`).join(`
`)});let d=o*i,f=Math.min(d+i,n.length),p=0;for(let[t,i]of g(n).entries()){let n=p+i.length,s=Math.max(d,p),m=Math.min(f,n);if(s<m){let n=e.createDataView(i.buffer,{format:i.format,length:m-s,byteOffset:i.byteOffset+(s-p)*i.rowByteLength});u({id:`${r}-tile-${o}-${a}-gather-${t}`,invocationCount:m-s,rowOffset:s-d,bindings:[R(`source`,n),z(`destination`,c)],body:Array.from({length:l},(e,t)=>`destination[destinationOffset + ${l}u * (GROUP_ROW_OFFSET + index) + ${t}u] = source[sourceOffset + ${l}u * index + ${t}u];`).join(`
`)})}p=n}return c},f=Array.from({length:Math.ceil(n.keys.length/i)},(a,o)=>{let s=`${r}-tile-${o}`,l=d(n.keys,`keys`,o,4294967295),f=n.mask?d(n.mask,`mask`,o,0):void 0;n.keyCount!==void 0&&u({id:`${s}-dense-domain`,invocationCount:i,bindings:[z(`keys`,l)],body:`if (keys[keysOffset + index] >= ${n.keyCount}u) { keys[keysOffset + index] = 0xffffffffu; }`});let p={keys:t(e,`${s}-group-keys`,n.keys.format,i),rowCount:t(e,`${s}-group-counts`,`uint32`,i),status:{count:t(e,`${s}-count`,`uint32`,1),overflow:t(e,`${s}-overflow`,`uint32`,1)}},m=K(e,{id:s,operation:`GPUGroupStatistics`,keys:l,mask:f,output:p});c.push(...m.nodes);let h=t(e,`${s}-union-keys`,`uint32x2`,i);u({id:`${s}-union-keys`,invocationCount:i,bindings:[R(`keys`,p.keys),R(`counts`,p.rowCount),z(`cells`,h)],body:`let occupied = counts[countsOffset + index] != 0u;
  cells[cellsOffset + 2u * index] = keys[keysOffset + ${n.keys.format===`uint32x2`?`2u * index`:`index`}];
  cells[cellsOffset + 2u * index + 1u] = ${n.keys.format===`uint32x2`?`keys[keysOffset + 2u * index + 1u]`:`select(0xffffffffu, 0u, occupied)`};`});let g=n.columns.map((e,t)=>d(e.values,`column-${t}`,o,2143289344));return{structure:m.structure,cells:h,rowCount:p.rowCount,values:g}}),p=t(e,`${r}-union-keys`,`uint32x2`,l),m;if(n.keyCount===void 0){let t=F(e,`${r}-union`,f.map(e=>({keys:e.cells,counts:e.rowCount,count:e.structure.groupTotal})),{keys:p,counts:n.output.rowCount},n.output.status);c.push(...t.nodes),m=t.ranks}else u({id:`${r}-dense-clear`,invocationCount:l,bindings:[z(`cells`,p),z(`counts`,n.output.rowCount)],body:`cells[cellsOffset + 2u * index] = index; cells[cellsOffset + 2u * index + 1u] = 0u; counts[countsOffset + index] = 0u;`}),m=f.map((a,o)=>{let s=t(e,`${r}-rank-${o}`,`uint32`,i);return u({id:`${r}-dense-merge-${o}`,invocationCount:i,bindings:[R(`keys`,a.cells),R(`tileCounts`,a.rowCount),z(`rank`,s),z(`counts`,n.output.rowCount)],body:`let key = keys[keysOffset + 2u * index];
  rank[rankOffset + index] = key;
  if (tileCounts[tileCountsOffset + index] != 0u) { counts[countsOffset + key] += tileCounts[tileCountsOffset + index]; }`}),s}),u({id:`${r}-dense-status`,invocationCount:1,bindings:[z(`count`,n.output.status.count),z(`overflow`,n.output.status.overflow),...n.output.status.requiredCount?[z(`requiredCount`,n.output.status.requiredCount)]:[]],body:`count[countOffset] = ${l}u; overflow[overflowOffset] = 0u; ${n.output.status.requiredCount?`requiredCount[requiredCountOffset] = ${l}u;`:``}`});u({id:`${r}-keys-publish`,invocationCount:l,bindings:[R(`cells`,p),z(`keys`,n.output.keys)],body:n.keys.format===`uint32x2`?`keys[keysOffset + 2u * index] = cells[cellsOffset + 2u * index]; keys[keysOffset + 2u * index + 1u] = cells[cellsOffset + 2u * index + 1u];`:`keys[keysOffset + index] = cells[cellsOffset + 2u * index];`});let h=f.map((n,a)=>{let o=t(e,`${r}-row-groups-${a}`,`uint32`,i);return u({id:`${r}-row-groups-${a}`,invocationCount:i,bindings:[R(`localGroups`,n.structure.rowGroups),R(`rank`,m[a]),z(`groups`,o)],body:`let localGroup = localGroups[localGroupsOffset + index];
  var group = 0xffffffffu;
  if (localGroup != 0xffffffffu) { group = rank[rankOffset + localGroup]; }
  groups[groupsOffset + index] = select(0xffffffffu, group, group < ${l}u);`}),o});for(let[u,d]of n.columns.entries()){let p=`${r}-column-${u}`,g=new Set(d.statistics),_=f.map((t,n)=>({valueBits:e.createDataView(t.values[u].buffer,{format:`uint32`,length:i}),rowOffset:0,rowGroups:h[n]}));c.push(...W(e,{id:p,operation:`GPUGroupStatistics`,structure:{...f[0].structure,rowCount:n.keys.length,capacity:l,rowGroups:h[0]},valueChunks:_,sumScale:a,scaleMode:n.scaleMode,variance:s,needs:{sum:g.has(`sum`)||g.has(`mean`),minimum:g.has(`minimum`),maximum:g.has(`maximum`),moments:[`variance`,`standardDeviation`,`skewness`,`kurtosis`].some(e=>g.has(e)),zScore:!1},output:d.output,getMomentNodes:(n,r)=>{let a=[],s=t=>a.push(o(e,{...t,operation:`GPUGroupStatistics`}));s({id:`${p}-moments-clear`,invocationCount:l,bindings:[z(`moments`,r,`f32`)],body:`for (var component = 0u; component < 4u; component++) { moments[momentsOffset + 4u * index + component] = 0.0; }`});for(let[o,c]of f.entries()){let u=t(e,`${p}-means-${o}`,`float32`,i*2),d=t(e,`${p}-moments-${o}`,`float32`,i*4);s({id:`${p}-means-${o}`,invocationCount:i,bindings:[R(`rank`,m[o]),R(`means`,n,`f32`),z(`localMeans`,u,`f32`)],body:`let group = rank[rankOffset + index];
  var mean = 0.0; var exponent = 0.0;
  if (group < ${l}u) { mean = means[meansOffset + 2u * group]; exponent = means[meansOffset + 2u * group + 1u]; }
  localMeans[localMeansOffset + 2u * index] = mean;
  localMeans[localMeansOffset + 2u * index + 1u] = exponent;`}),a.push(...H(e,{id:`${p}-tile-${o}`,operation:`GPUGroupStatistics`,structure:c.structure,valueChunks:[{valueBits:_[o].valueBits,rowOffset:0}],means:u,output:d,retainScaledOddMoments:!0})),s({id:`${p}-moments-merge-${o}`,invocationCount:i,bindings:[R(`rank`,m[o]),R(`counts`,c.rowCount),R(`localMoments`,d,`f32`),z(`moments`,r,`f32`)],body:`let group = rank[rankOffset + index];
  if (group < ${l}u && counts[countsOffset + index] != 0u) {
    for (var component = 0u; component < 4u; component++) {
      moments[momentsOffset + 4u * group + component] += localMoments[localMomentsOffset + 4u * index + component];
    }
  }`})}return s({id:`${p}-moments-restore`,invocationCount:l,bindings:[R(`means`,n,`f32`),z(`moments`,r,`f32`)],body:`let exponent = i32(means[meansOffset + 2u * index + 1u]);
  let first = momentsOffset + 4u * index;
  let third = first + 2u;
  moments[first] = ldexp(moments[first], exponent);
  moments[third] = ldexp(ldexp(ldexp(moments[third], exponent), exponent), exponent);`}),a}}).nodes)}return c}var q=`GPUGroupStatistics`,oe=1e3,se=64,J=536870912,Y=4,ce=2**31,X=1073741823,le=4294967295,Z=4294967295,ue=512;function de(e){return Math.min(X,m(e,16))}function fe(e){return Math.min(Z,m(e,4))}var Q={count:[`validCount`],sum:[`fixedPointSum`,`sum`],mean:[`mean`],minimum:[`minimum`],maximum:[`maximum`],variance:[`variance`],standardDeviation:[`standardDeviation`],skewness:[`skewness`],kurtosis:[`kurtosis`],median:[`median`],percentiles:[`quantiles`],mode:[`modes`],uniqueCount:[`uniqueCount`],zScore:[`zScores`]},pe=[`sum`,`mean`,`minimum`,`maximum`,`variance`,`standardDeviation`,`skewness`,`kurtosis`,`median`,`quantiles`,`modes`,`zScores`],me=[`id`,`keys`,`mask`,`keyCount`,`columns`,`variance`,`probabilities`,`sumScale`,`scratchMode`,`scratchTileSize`,`scaleMode`,`output`],he=[`keys`,`rowCount`,`status`],$=[`count`,`overflow`,`requiredCount`],ge=[`values`,`statistics`,`output`],_e=[`validCount`,`fixedPointSum`,`status`,`sum`,`mean`,`minimum`,`maximum`,`variance`,`standardDeviation`,`skewness`,`kurtosis`,`median`,`quantiles`,`modes`,`uniqueCount`,`zScores`],ve=[`sumOverflow`],ye=class{id;scratchTileSize;usesTiledScratch;props;variance;sumScale;estimatedCommandNodeCount;constructor(t){let n=me,o=r(t,n),s=o.id??`group-statistics`;for(let r of Object.keys(t))e(s,n.some(e=>e===r),`unknown prop ${r}; accepted props: ${n.join(`, `)}`);let l=e=>typeof e==`object`&&!!e,u=new Map,f=(e,t,n)=>{if(!l(e))return a(e,t);let r=u.get(e);r||(r=new Map,u.set(e,r));let o=r.get(t);return o||(o={},r.set(t,o)),i(s,e,t,n,`views`,`supported-order`,{cache:o})},m=f(o.output,he,`output`),y={...o,output:{...m,status:f(m.status,$,`output.status`)}},b=y.columns,S={...y,columns:b.map((e,t)=>{let n=`columns[${t}]`,r=f(e,ge,n),{status:i,...a}=f(r.output,_e,`${n}.output`),o=i&&f(i,ve,`${n}.output.status`);return{...r,statistics:[...r.statistics],output:{...a,...o?{status:o}:{}}}})};this.id=S.id??`group-statistics`;let C=Object.freeze({...S,output:Object.freeze({...r(S.output,he),status:r(S.output.status,$)}),columns:Object.freeze(S.columns.map(e=>Object.freeze({...e,statistics:Object.freeze([...e.statistics]),output:Object.freeze({...e.output})})))});this.props=C;let w=this.id;if(this.variance=C.variance??`sample`,this.variance!==`sample`&&this.variance!==`population`)throw Error(`${w} variance must be 'sample' or 'population'`);e(w,C.scaleMode===void 0||C.scaleMode===`shared`||C.scaleMode===`per-group`,`scaleMode must be shared or per-group; received ${C.scaleMode}`),this.sumScale=C.sumScale??65536,x(w,this.sumScale);let{keys:T,mask:E,columns:D,output:O}=C;if(D.length>Y)throw Error(`${w} supports at most ${Y} columns`);for(let e of g(T))h(e,[`uint32`,`uint32x2`],`${w} keys`);e(w,T.format===`uint32`||T.format===`uint32x2`,`keys.format must be uint32 or uint32x2`);let k=T.length;if(p(w,`keys.length`,k,1,ce),E){for(let e of g(E))h(e,[`uint32`],`${w} mask`);if(E.length!==k)throw Error(`${w} mask must have the same length as keys`)}if(d(w,`mask`,T,E),C.keyCount!==void 0){if(!Number.isInteger(C.keyCount)||C.keyCount<1||C.keyCount>=4294967295)throw Error(`${w} keyCount must be an integer in [1, 2^32 - 2]`);if(T.format!==`uint32`)throw Error(`${w} keyCount needs uint32 keys`);if(O.keys.length!==C.keyCount)throw Error(`${w} output.keys must hold exactly keyCount rows`)}h(O.keys,[T.format],`${w} output.keys`);let A=O.keys.length;if(p(w,`output.keys.length`,A,1,X),h(O.rowCount,[`uint32`],`${w} output.rowCount`),O.rowCount.length!==A)throw Error(`${w} output.rowCount must have the same length as output.keys`);for(let t of[`count`,`overflow`,`requiredCount`]){let n=O.status[t];n?(h(n,[`uint32`],`${w} output.status.${t}`),e(w,n.length===1,`output.status.${t} must contain exactly one uint32 row (got ${n.length})`)):e(w,t===`requiredCount`,`output.status.${t} is required (one uint32 row)`)}let j=0;for(let[t,n]of D.entries()){let r=`columns[${t}]`;for(let e of g(n.values))h(e,[`float32`],`${w} ${r}.values`);if(n.values.length!==k)throw Error(`${w} ${r}.values must have the same length as keys`);e(w,n.values.format===`float32`,`${r}.values.format must be float32`);let i=new Set(n.statistics);for(let e of i)if(!(e in Q))throw Error(`${w} ${r} has unknown statistic '${e}'`);for(let e of i){let t=Q[e];if(!t.some(e=>n.output[e]))throw Error(`${w} ${r} statistic '${e}' needs output.${t.join(` or output.`)}`)}for(let[e,t]of Object.entries(n.output)){if(e===`status`||!t)continue;let n=Object.entries(Q).find(([,t])=>t.includes(e));if(!n)throw Error(`${w} ${r} has unknown output.${e}`);if(!i.has(n[0]))throw Error(`${w} ${r} output.${e} requires statistic '${n[0]}'`)}let a=n.output;for(let e of[`validCount`,`uniqueCount`]){let t=a[e];t&&h(t,[`uint32`],`${w} ${r}.output.${e}`)}let o=a.status?.sumOverflow;o&&(e(w,!!a.fixedPointSum,`${r}.output.status.sumOverflow requires output.fixedPointSum`),h(o,[`uint32`],`${w} ${r}.output.status.sumOverflow`),e(w,o.length===1,`${r}.output.status.sumOverflow must hold one uint32 row`)),a.fixedPointSum&&h(a.fixedPointSum,[`uint32x2`],`${w} ${r}.output.fixedPointSum`);for(let e of pe){let t=a[e];t&&h(t,[`float32`],`${w} ${r}.output.${e}`)}let s=[[`zScores`,k]];for(let e of[`validCount`,`fixedPointSum`,`sum`,`mean`,`minimum`,`maximum`,`variance`,`standardDeviation`,`skewness`,`kurtosis`,`median`,`modes`,`uniqueCount`])s.push([e,A]);for(let[e,t]of s){let n=a[e];if(n&&n.length!==t)throw Error(`${w} ${r}.output.${e} must have ${e===`zScores`?`the same length as keys`:`the same length as output.keys`}`)}if(i.has(`percentiles`)){if(j++,!C.probabilities)throw Error(`${w} ${r} statistic 'percentiles' needs the probabilities view`);let e=a.quantiles;if(e&&e.length!==A*C.probabilities.length)throw Error(`${w} ${r}.output.quantiles must hold output.keys.length * probabilities.length rows`)}}if(C.probabilities&&(h(C.probabilities,[`float32`],`${w} probabilities`),p(w,`probabilities.length`,C.probabilities.length,1,le),p(w,`output.keys.length * probabilities.length`,A*C.probabilities.length,1,Z),j===0))throw Error(`${w} probabilities is only used by the 'percentiles' statistic`);v(w,this.getOutputViews(),this.getInputViews()),e(w,C.scratchMode===void 0||C.scratchMode===`auto`||C.scratchMode===`packed`,`scratchMode must be auto or packed`);let M=g(T)[0].buffer.graph.device.limits,N=Math.min(M.maxStorageBufferBindingSize,M.maxBufferSize);this.scratchTileSize=C.scratchTileSize??2**Math.floor(Math.log2(Math.max(1,Math.min(J,N/16)))),p(w,`scratchTileSize`,this.scratchTileSize,1,J),c(w,`scratchTileSize`,this.scratchTileSize);let F=D.some(e=>e.statistics.some(e=>[`median`,`percentiles`,`mode`,`uniqueCount`,`zScore`].includes(e)));this.usesTiledScratch=!F&&C.scratchMode!==`packed`&&(C.scratchTileSize===void 0?k*4>N:k>this.scratchTileSize),this.validateOutputViews();let I=Math.ceil(k/this.scratchTileSize);this.usesTiledScratch&&C.keyCount===void 0&&P(w,I*this.scratchTileSize),this.estimatedCommandNodeCount=2576+g(T).length+D.reduce((e,t)=>{let n=t.statistics.some(e=>[`median`,`percentiles`,`mode`,`uniqueCount`].includes(e)),r=t.statistics.some(e=>[`variance`,`standardDeviation`,`skewness`,`kurtosis`,`zScore`].includes(e));return e+32+5*g(t.values).length+(n?9*ue:0)+(r?Math.ceil(Math.log2(k))+2:0)},0),this.usesTiledScratch&&(this.estimatedCommandNodeCount=(oe+se*D.length)*I+6*I*I+8*(g(T).length+D.reduce((e,t)=>e+g(t.values).length,0))),_(w,this.estimatedCommandNodeCount)}validateOutputViews(){let{id:e,props:t}=this;b(e,{"output.keys":t.output.keys,"output.rowCount":t.output.rowCount,"output.status.count":t.output.status.count,"output.status.overflow":t.output.status.overflow,"output.status.requiredCount":t.output.status.requiredCount,...Object.fromEntries(t.columns.flatMap((e,t)=>[[`columns[${t}].output.status.sumOverflow`,e.output.status?.sumOverflow],...Object.entries(e.output).filter(([e])=>e!==`status`).map(([e,n])=>[`columns[${t}].output.${e}`,n])]))},{separateDispatches:!0}),this.usesTiledScratch||b(e,{"output.keys":t.output.keys,"output.rowCount":t.output.rowCount}),b(e,{"output.status.count":t.output.status.count,"output.status.overflow":t.output.status.overflow,"output.status.requiredCount":t.output.status.requiredCount});for(let[n,r]of t.columns.entries()){let t=`columns[${n}].output`,i=r.output;for(let n of[[`validCount`,`sum`,`mean`],[`minimum`,`maximum`],[`variance`,`standardDeviation`,`skewness`,`kurtosis`]])b(e,Object.fromEntries(n.map(e=>[`${t}.${e}`,i[e]])))}}getInputViews(){let{props:e}=this;return[e.keys,e.mask,e.probabilities,...e.columns.map(e=>e.values)]}getOutputViews(){let{output:e}=this.props;return[e.keys,e.rowCount,e.status.count,e.status.overflow,e.status.requiredCount,...this.props.columns.flatMap(e=>[e.output.status?.sumOverflow,...Object.entries(e.output).filter(([e])=>e!==`status`).map(([,e])=>e)])]}getCommandNodes(r){let{id:i,props:a}=this,s=[...this.getInputViews(),...this.getOutputViews()].flatMap(e=>e?g(e).filter(e=>e.length>0):[]);l(r.device,i,`keys.length row scratch`,(this.usesTiledScratch?this.scratchTileSize:a.keys.length)*4,`reduce keys.length (exact order statistics and zScore retain the packed row-scratch limit)`);for(let e of s)l(r.device,i,`input/output chunk`,n(e).size,`reduce the chunk length or output capacity`);u(i,r,[...this.getInputViews(),...this.getOutputViews()]),y(r,i,Object.fromEntries(s.map((e,t)=>[`bound field ${t}`,e])));for(let e of s)p(i,`input/output buffer byteLength`,e.buffer.byteLength,0,r.device.limits.maxBufferSize);let c=a.output.keys.length;f(i,`output.keys rows`,c,de(r.device)),a.probabilities&&f(i,`output.keys rows x probabilities`,c*a.probabilities.length,fe(r.device));let d=[[`group offsets`,c+1],[`group counts`,c]];for(let[e,t]of a.columns.entries()){let n=t.statistics.some(e=>[`variance`,`standardDeviation`,`skewness`,`kurtosis`,`zScore`].includes(e)),r=!!(t.output.sum||t.output.mean)||n;t.output.status?.sumOverflow&&d.push([`columns[${e}] sum overflow guards`,c+1]),r&&d.push([`columns[${e}] fixed-point words`,3*c+(a.scaleMode===`per-group`?c:1)]),n&&d.push([`columns[${e}] mean scratch`,2*c],[`columns[${e}] moment sums`,4*c])}for(let[e,t]of d)l(r.device,i,e,t*4,`reduce output capacity`),p(i,`${e} byteLength`,t*4,0,r.device.limits.maxBufferSize);if(e(i,64<=r.device.limits.maxUniformBufferBindingSize,`dispatch parameters must fit maxUniformBufferBindingSize`),this.usesTiledScratch){for(let[e,t]of[[`tile moment scratch`,this.scratchTileSize*16],[`tile group offsets`,(this.scratchTileSize+1)*4],[`union keys`,c*8]])l(r.device,i,e,t,`reduce scratchTileSize or output capacity`),p(i,`${e} byteLength`,t,0,r.device.limits.maxBufferSize);return I(r,i),ae(r,a,i,this.scratchTileSize,this.sumScale,this.variance)}let{nodes:m,structure:h}=K(r,{id:i,operation:q,keys:a.keys,mask:a.mask,keyCount:a.keyCount,output:a.output}),_=[...m];for(let[e,n]of a.columns.entries()){let s=`${i}-c${e}`,c=new Set(n.statistics),l=n.output,u=0,d=g(n.values).flatMap(e=>{let t=u;return u+=e.length,e.length===0?[]:[{rowOffset:t,valueBits:r.createDataView(e.buffer,{format:`uint32`,length:e.length,byteOffset:e.byteOffset})}]}),f=[`variance`,`standardDeviation`,`skewness`,`kurtosis`].some(e=>c.has(e)),p=W(r,{id:s,operation:q,structure:h,valueChunks:d,needs:{sum:c.has(`sum`)||c.has(`mean`),minimum:c.has(`minimum`),maximum:c.has(`maximum`),moments:f,zScore:c.has(`zScore`)},variance:this.variance,sumScale:this.sumScale,scaleMode:a.scaleMode,output:l});if(_.push(...p.nodes),c.has(`median`)||c.has(`percentiles`)||c.has(`mode`)||c.has(`uniqueCount`)){let e=d.length===1?d[0].valueBits:t(r,`${s}-value-bits`,`uint32`,h.rowCount);if(d.length>1)for(let[t,n]of d.entries())_.push(o(r,{id:`${s}-gather-value-bits-${t}`,operation:q,variant:`gather-value-bits`,bindings:[R(`source`,n.valueBits),z(`valueBits`,e)],invocationCount:n.valueBits.length,rowOffset:n.rowOffset,body:`valueBits[valueBitsOffset + index + GROUP_ROW_OFFSET] = source[sourceOffset + index];`}));_.push(...ie(r,{id:s,operation:q,structure:h,valueBits:e,finiteCounts:p.finiteCounts,probabilities:a.probabilities,output:l}))}}return _}};export{de as n,ye as t};