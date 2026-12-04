import{t as e}from"./classification-kernel-node-B6qbDy_U.js";import{t}from"./common-BvC4CAOY.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{_ as r,u as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as a}from"./uint64-wgsl-j3I60ZlC.js";import{t as o}from"./column-classification-shared-BYgWGx4H.js";import{a as s,i as c,o as l,r as u,t as d}from"./order-statistic-wgsl-q-L2t-35.js";import{a as f,t as p}from"./column-classification-rows-Bksf58W8.js";var m={lower:0,higher:1,nearest:2,linear:3,midpoint:4};function h(e){return 4+e}function g(e,t){return r(`GPUColumnQuantiles`,`quantileCount`,e.quantileCount??e.quantiles.length,1,64),_(e,t)}function _(e,t){let n=e.quantileCount??e.quantiles.length;if(r(`GPUColumnQuantiles`,`quantileCount`,n,1),e.quantiles.length>n)throw Error(`GPUColumnQuantiles probabilities exceed quantileCount`);let i=h(n),a=t??new Float32Array(i);if(a.length<i)throw Error(`GPUColumnQuantiles parameter target must hold ${i} elements`);let o=e.interpolation??`linear`,s=m[o];if(!Object.hasOwn(m,o))throw Error(`GPUColumnQuantiles unknown interpolation ${String(o)}; interpolation must be lower, higher, nearest, linear or midpoint`);let c=Array.from(e.quantiles),[l,u]=e.filterRange??[0,1];a[0]=s,a[1]=l,a[2]=u,a[3]=0;for(let e=0;e<n;e++){let t=e<c.length?c[e]:NaN;a[4+e]=t>=0&&t<=1?t:NaN}return a}function v(e){return 2*e}var y=256,b=256,x=4,S=8,C=16,w=256;function T(r,m){let{id:h,operation:g,values:_,mask:v,parameters:T,quantileCount:E,output:D,gate:O}=m,{rationalProbabilities:k,largeClassBreaksRanks:A}=m;p(h,r,{values:_,mask:v,parameters:T,rationalProbabilities:k,gate:O?.view,"output.quantiles":D.quantiles,"output.validCount":D.validCount,"output.outputMask":D.outputMask,"output.filterBounds":D.filterBounds});let j=i(_),M=v?i(v):void 0,N=!!(D.outputMask||D.filterBounds),P=!!k&&N&&_.length>d,F=`validCount > ${d}u`,I=2*E+(N?2:0);f(r,h,{histogram:I*b,state:4*I+2});let L=n(r,`${h}-histogram`,`uint32`,I*b),R=4*I+2,z=n(r,`${h}-state`,`uint32`,R),B=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),V=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),H=O?[B(`gate`,O.view,`u32`)]:[],U=k?[B(`rationalProbabilities`,k,`u32`)]:[],W=O?`gate[gateOffset] == ${O.value>>>0}u`:`true`,G=`
const QUANTILE_COUNT: u32 = ${E}u;
const TARGET_COUNT: u32 = ${I}u;
const HEADER_LENGTH: u32 = 4u;
const STATE_PREFIX: u32 = 0u;
const STATE_RANK: u32 = ${I}u;
const STATE_SLOT: u32 = ${2*I}u;
const STATE_ACTIVE_PREFIX: u32 = ${3*I}u;
const STATE_ACTIVE_COUNT: u32 = ${4*I}u;
const STATE_VALID_COUNT: u32 = ${4*I+1}u;
${o}
${s}

fn isMissingValue(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}
`,K=`
${k||A?`${a}\n${l}`:``}
${P||A?c:``}
${A?u:``}

// Round half to even; the fraction h - floor(h) is exact in f32.
fn roundHalfEven(h: f32) -> f32 {
  let whole = floor(h);
  let fraction = h - whole;
  if (fraction < 0.5) {
    return whole;
  }
  if (fraction > 0.5) {
    return whole + 1.0;
  }
  return select(whole, whole + 1.0, (u32(whole) & 1u) == 1u);
}

// The product is correctly rounded in WGSL, so the CPU oracle matches it with Math.fround.
fn getQuantileHeight(validCount: u32, p: f32) -> f32 {
  return f32(validCount - 1u) * p;
}

fn getQuantileRanks(validCount: u32, p: f32) -> vec2<u32> {
  let h = getQuantileHeight(validCount, p);
  let lower = floor(h);
  let upper = ceil(h);
  let code = u32(params[paramsOffset]);
  var first = lower;
  var second = lower;
  if (code == 1u) {
    first = upper;
    second = upper;
  } else if (code == 2u) {
    first = roundHalfEven(h);
    second = first;
  } else if (code == 3u) {
    second = min(lower + 1.0, f32(validCount - 1u));
  } else if (code == 4u) {
    second = upper;
  }
  return vec2<u32>(u32(first), u32(second));
}${k?`

// The ranks of a probability numerator / denominator, exact at any row count.
fn getRationalQuantileRanks(validCount: u32, numerator: u32, denominator: u32) -> vec2<u32> {
  let rank = getRationalOrderStatisticRank(validCount, numerator, denominator);
  let upper = getRationalOrderStatisticUpperRank(rank);
  let code = u32(params[paramsOffset]);
  var first = rank.lower;
  var second = rank.lower;
  if (code == 1u) {
    first = upper;
    second = upper;
  } else if (code == 2u) {
    first = getRationalOrderStatisticNearestRank(rank, denominator);
    second = first;
  } else if (code == 3u) {
    second = min(rank.lower + 1u, validCount - 1u);
  } else if (code == 4u) {
    second = upper;
  }
  return vec2<u32>(first, second);
}`:``}

fn getTargetRank(targetIndex: u32, validCount: u32) -> u32 {
  if (validCount == 0u) {
    return 0u;
  }
  if (targetIndex < 2u * QUANTILE_COUNT) {
    ${k?`let slot = rationalProbabilitiesOffset + 2u * (targetIndex / 2u);
    let numerator = rationalProbabilities[slot];
    let denominator = rationalProbabilities[slot + 1u];
    if (!isRationalOrderStatisticProbability(numerator, denominator)) {
      return 0u;
    }
    let ranks = getRationalQuantileRanks(validCount, numerator, denominator);`:`let p = params[paramsOffset + HEADER_LENGTH + targetIndex / 2u];
    if (!isOrderStatisticProbability(p)) {
      return 0u;
    }
    ${A?`if (${F}) {
      let rank = getClassBreaksIntegerQuantileRank(validCount, targetIndex / 2u + 1u, u32(params[paramsOffset + 3u]), p);
      let upper = min(rank.lower + 1u, validCount - 1u);
      return select(rank.lower, upper, (targetIndex & 1u) == 1u);
    }`:``}
    let ranks = getQuantileRanks(validCount, p);`}
    return select(ranks.x, ranks.y, (targetIndex & 1u) == 1u);
  }
  let lastIndex = f32(validCount - 1u);
  if (targetIndex == 2u * QUANTILE_COUNT) {
    let lowerFraction = params[paramsOffset + 1u];
    let fraction = select(clamp(lowerFraction, 0.0, 1.0), 0.0, isNanBits(lowerFraction));
    ${P?`if (${F}) { return getExactPercentileFilterRank(validCount, fraction, false); }`:``}
    return u32(clamp(floor(f32(validCount) * fraction), 0.0, lastIndex));
  }
  let upperFraction = params[paramsOffset + 2u];
  let fraction = select(clamp(upperFraction, 0.0, 1.0), 1.0, isNanBits(upperFraction));
  ${P?`if (${F}) { return getExactPercentileFilterRank(validCount, fraction, true); }`:``}
  return u32(clamp(ceil(f32(validCount) * fraction) - 1.0, 0.0, lastIndex));
}
`,q=[];q.push(e(r,{id:`${h}-init`,operation:g,variant:`quantile-init`,bindings:[V(`histogram`,L),...H],invocationCount:L.length,body:`if (${W}) {
    histogram[histogramOffset + index] = 0u;
  }`}));for(let n=0;n<x;n++){let i=S*b;for(let a=0;a<j.length;a++){let o=j[a],s=M?.[a],c=o.length;if(c===0)continue;let l=t(Math.ceil(c/(y*C)),1,w);q.push(e(r,{id:j.length===1?`${h}-histogram-${n}`:`${h}-histogram-${n}-chunk-${a}`,operation:g,variant:`quantile-histogram-${n}`,parameterValues:[n],bindings:[B(`values`,o,`f32`),...s?[B(`rowMask`,s,`u32`)]:[],B(`state`,z,`u32`),V(`histogram`,L,`atomic<u32>`),...H],invocationCount:l*y,workgroupSize:y,workgroupCollective:!0,declarations:`${G}
const LOCAL_SLOT_COUNT: u32 = ${S}u;
const LOCAL_BIN_COUNT: u32 = ${i}u;
var<workgroup> localHistogram: array<atomic<u32>, ${i}>;`,body:`for (var bin = localInvocationIndex; bin < LOCAL_BIN_COUNT; bin = bin + ${y}u) {
    atomicStore(&localHistogram[bin], 0u);
  }
  workgroupBarrier();
  let isEnabled = ${W};
  if (isEnabled) {
    let phase = getChunkParameter(36u);
    let shift = 24u - 8u * phase;
    let activeCount = select(1u, state[stateOffset + STATE_ACTIVE_COUNT], phase > 0u);
    let rowCount = arrayLength(&values) - valuesOffset;
    for (var row = index; row < rowCount; row = row + getChunkParameter(1u)) {
      let value = values[valuesOffset + row];
      if (isMissingValue(value)) {
        continue;
      }
      ${s?`if (rowMask[rowMaskOffset + row] == 0u) {
        continue;
      }`:``}
      let key = getOrderStatisticKey(value);
      var slot = 0u;
      if (phase > 0u) {
        let prefixValue = key >> (shift + 8u);
        var low = 0u;
        var high = activeCount;
        while (low < high) {
          let middle = (low + high) / 2u;
          if (state[stateOffset + STATE_ACTIVE_PREFIX + middle] < prefixValue) { low = middle + 1u; }
          else { high = middle; }
        }
        if (low >= activeCount || state[stateOffset + STATE_ACTIVE_PREFIX + low] != prefixValue) { continue; }
        slot = low;
      }
      let digit = (key >> shift) & 255u;
      if (slot < LOCAL_SLOT_COUNT) {
        atomicAdd(&localHistogram[slot * 256u + digit], 1u);
      } else {
        atomicAdd(&histogram[histogramOffset + slot * 256u + digit], 1u);
      }
    }
  }
  workgroupBarrier();
  if (isEnabled) {
    for (var bin = localInvocationIndex; bin < LOCAL_BIN_COUNT; bin = bin + ${y}u) {
      let count = atomicLoad(&localHistogram[bin]);
      if (count != 0u && bin < ${I*b}u) {
        atomicAdd(&histogram[histogramOffset + bin], count);
      }
    }
  }`}))}q.push(e(r,{id:`${h}-select-${n}`,operation:g,variant:`quantile-select-${n}${k?`-rational`:``}`,parameterValues:[n],bindings:[V(`histogram`,L),V(`state`,z),B(`params`,T,`f32`),...U,...H],invocationCount:y,workgroupSize:y,workgroupCollective:!0,declarations:`${G}
${K}
var<workgroup> sharedPrefix: array<u32, ${I}>;
var<workgroup> sharedFirst: array<u32, ${I}>;
var<workgroup> sharedValidCount: u32;`,body:`let isEnabled = ${W};
  let phase = getChunkParameter(36u);
  let targetIndex = localInvocationIndex;
  if (phase == 0u && targetIndex == 0u) {
    var total = 0u;
    if (isEnabled) {
      for (var bin = 0u; bin < 256u; bin++) { total += histogram[histogramOffset + bin]; }
      state[stateOffset + STATE_VALID_COUNT] = total;
    }
    sharedValidCount = total;
  }
  workgroupBarrier();
  if (isEnabled && targetIndex < TARGET_COUNT) {
    var prefix = 0u;
    var remaining = 0u;
    var slot = 0u;
    if (phase == 0u) { remaining = getTargetRank(targetIndex, sharedValidCount); }
    else {
      prefix = state[stateOffset + STATE_PREFIX + targetIndex];
      remaining = state[stateOffset + STATE_RANK + targetIndex];
      slot = state[stateOffset + STATE_SLOT + targetIndex];
    }
    var digit = 255u;
    for (var bin = 0u; bin < 256u; bin++) {
      let count = histogram[histogramOffset + slot * 256u + bin];
      if (remaining < count) { digit = bin; break; }
      remaining -= count;
    }
    prefix = (prefix << 8u) | digit;
    sharedPrefix[targetIndex] = prefix;
    state[stateOffset + STATE_PREFIX + targetIndex] = prefix;
    state[stateOffset + STATE_RANK + targetIndex] = remaining;
  }
  workgroupBarrier();
  // Every lane must finish reading storage bins before their owners clear them.
  storageBarrier();
  if (isEnabled) {
    for (var cell = targetIndex; cell < ${I*b}u; cell += ${y}u) {
      histogram[histogramOffset + cell] = 0u;
    }
  }
  if (phase < 3u && isEnabled && targetIndex < TARGET_COUNT) {
    var first = 1u;
    for (var other = 0u; other < targetIndex; other++) {
      if (sharedPrefix[other] == sharedPrefix[targetIndex]) { first = 0u; break; }
    }
    sharedFirst[targetIndex] = first;
  }
  workgroupBarrier();
  if (phase < 3u && isEnabled && targetIndex < TARGET_COUNT) {
    let prefix = sharedPrefix[targetIndex];
    var slot = 0u;
    for (var other = 0u; other < TARGET_COUNT; other++) {
      if (sharedFirst[other] == 1u && sharedPrefix[other] < prefix) { slot++; }
    }
    state[stateOffset + STATE_SLOT + targetIndex] = slot;
    if (sharedFirst[targetIndex] == 1u) { state[stateOffset + STATE_ACTIVE_PREFIX + slot] = prefix; }
    if (targetIndex == 0u) {
      var distinct = 0u;
      for (var other = 0u; other < TARGET_COUNT; other++) { distinct += sharedFirst[other]; }
      state[stateOffset + STATE_ACTIVE_COUNT] = distinct;
    }
  }`}))}let J=[B(`state`,z,`u32`),B(`params`,T,`f32`),...U,V(`quantilesOut`,D.quantiles,`f32`),V(`validCountOut`,D.validCount,`u32`),...D.filterBounds?[V(`filterBoundsOut`,D.filterBounds,`f32`)]:[],...H],Y=`let h = getQuantileHeight(validCount, p);
        result = interpolateOrderStatistic(first, second, h - floor(h), zero);`;if(q.push(e(r,{id:`${h}-finish`,operation:g,variant:k?`quantile-finish-rational`:`quantile-finish`,bindings:J,invocationCount:E+1,declarations:`${G}
${K}`,body:`if (!(${W})) {
    return;
  }
  let validCount = state[stateOffset + STATE_VALID_COUNT];
  if (index < QUANTILE_COUNT) {
    var result = getNaN();
    ${k?`let numerator = rationalProbabilities[rationalProbabilitiesOffset + 2u * index];
    let denominator = rationalProbabilities[rationalProbabilitiesOffset + 2u * index + 1u];
    if (validCount > 0u && isRationalOrderStatisticProbability(numerator, denominator)) {`:`let p = params[paramsOffset + HEADER_LENGTH + index];
    if (validCount > 0u && isOrderStatisticProbability(p)) {`}
      let first = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * index]);
      let second = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * index + 1u]);
      result = first;
      let code = u32(params[paramsOffset]);
      // validCount is below 2^31, so this is a runtime zero that blocks multiply-add fusion.
      let zero = validCount >> 31u;
      if (code == 3u) {
        ${k?`let rank = getRationalOrderStatisticRank(validCount, numerator, denominator);
        result = interpolateOrderStatistic(first, second, getRationalOrderStatisticFraction(rank.remainder, denominator), zero);`:A?`if (${F}) {
          let rank = getClassBreaksIntegerQuantileRank(validCount, index + 1u, u32(params[paramsOffset + 3u]), p);
          result = interpolateOrderStatistic(first, second, rank.fraction, zero);
        } else {
          ${Y}
        }`:Y}
      } else if (code == 4u) {
        result = getOrderStatisticMidpoint(first, second, zero);
      }
    }
    quantilesOut[quantilesOutOffset + index] = result;
  } else {
    validCountOut[validCountOutOffset] = validCount;
    ${D.filterBounds?`let hasRows = validCount > 0u;
    let lowerBound = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT]);
    let upperBound = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT + 1u]);
    filterBoundsOut[filterBoundsOutOffset] = select(getNaN(), lowerBound, hasRows);
    filterBoundsOut[filterBoundsOutOffset + 1u] = select(getNaN(), upperBound, hasRows);`:``}
  }`})),D.outputMask){let t=i(D.outputMask);for(let n=0;n<j.length;n++){let i=j[n],a=M?.[n],o=i.length;o!==0&&q.push(e(r,{id:j.length===1?`${h}-filter-mask`:`${h}-filter-mask-chunk-${n}`,operation:g,variant:`quantile-filter-mask`,bindings:[B(`values`,i,`f32`),...a?[B(`rowMask`,a,`u32`)]:[],B(`state`,z,`u32`),V(`filterMaskOut`,t[n],`u32`),...H],invocationCount:o,declarations:G,body:`if (!(${W})) {
    return;
  }
  var inside = 0u;
  let value = values[valuesOffset + index];
  if (state[stateOffset + STATE_VALID_COUNT] > 0u && !isMissingValue(value)) {
    ${a?`if (rowMask[rowMaskOffset + index] != 0u) {`:`{`}
      let key = getOrderStatisticKey(value);
      let lowerKey = state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT];
      let upperKey = state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT + 1u];
      inside = select(0u, 1u, key >= lowerKey && key <= upperKey);
    }
  }
  filterMaskOut[filterMaskOutOffset + index] = inside;`}))}}return q}export{v as i,h as n,g as r,T as t};