import{t as e}from"./common-BvC4CAOY.js";import{l as t}from"./raster-band-utils-CSuUYOxG.js";import{d as n,h as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-scan-DYqXBYCv.js";import{s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as c,c as l,o as u,r as d,s as f}from"./raster-algebra-utils-Dg4-pR1C.js";import{_ as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as g,r as _}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{a as v}from"./raster-grid-metadata-DO6MhI3g.js";import{a as y,t as b}from"./wgsl-common-BKrfDSni.js";import{a as x,i as S,n as C,o as w,r as T,s as E}from"./raster-algebra-input-BHpCKD9G.js";import{t as D}from"./gpu-raster-grid-Czdi1kaA.js";import{n as O}from"./define-run-CmSjKmXo.js";import{i as k,p as A}from"./inputs-whB07slW.js";import{d as j,l as M,s as N,u as P}from"./pointer-overlay-BrluZLp7.js";import{ou as F}from"./entry-preview-BpX85BBF.js";import{t as I}from"./bands-B1XJ904f.js";var L=1<<24;function R(t,n){if(!Number.isFinite(t))throw Error(`getGPURasterStretchParameterValues window ${n} must be finite`);return e(Math.floor(t),0,L)}function z(e={},n=new Float32Array(16)){t(`getGPURasterStretchParameterValues`,n,16),n.fill(0,0,16);let r=e.window??[0,0,16777216,16777216];n[0]=R(r[0],`column0`),n[1]=R(r[1],`row0`),n[2]=R(r[2],`column1`),n[3]=R(r[3],`row1`);let i=e.domain??`auto`;if(i!==`auto`){let[e,t]=i;if(!Number.isFinite(e)||!Number.isFinite(t)||e>t)throw Error(`getGPURasterStretchParameterValues domain must be finite with min <= max`);if(!Number.isFinite(Math.fround(t-e))&&Number.isFinite(t-e))throw Error(`getGPURasterStretchParameterValues domain range must fit in float32`);n[4]=1,n[5]=e,n[6]=t}let a=e.mode??`linear`;if(a!==`linear`&&a!==`percentile`&&a!==`equalize`)throw Error(`getGPURasterStretchParameterValues mode ${String(a)} is not supported`);n[7]=a===`linear`?0:a===`percentile`?1:2;let[o,s]=e.percentiles??[2,98];if(!Number.isFinite(o)||!Number.isFinite(s)||o<0||s>100||o>s)throw Error(`getGPURasterStretchParameterValues percentiles must satisfy 0 <= low <= high <= 100`);n[8]=o/100,n[9]=s/100;let c=e.gamma??1;if(!Number.isFinite(c)||c<=0)throw Error(`getGPURasterStretchParameterValues gamma must be positive and finite`);n[10]=c;let l=e.sigmoidContrast??0;if(!Number.isFinite(l)||l<0||l>80)throw Error(`getGPURasterStretchParameterValues sigmoidContrast must be in [0, 80]`);n[11]=l;let u=e.sigmoidMidpoint??.5;if(!Number.isFinite(u)||u<=0||u>=1)throw Error(`getGPURasterStretchParameterValues sigmoidMidpoint must be in (0, 1)`);n[12]=u;let d=e.paletteInterpolation??`nearest`;if(d!==`nearest`&&d!==`linear`)throw Error(`getGPURasterStretchParameterValues paletteInterpolation ${String(d)} is not supported`);return n[13]=+(d===`linear`),n}var B=`GPURasterStretch`,V=1024,H=256,U=65536,W=2**16,G=256,K=16,q=`
${h}
fn getStretchDomainFraction(value: f32, lower: f32, upper: f32) -> f32 {
  if (!(upper > lower) || value <= lower) { return 0.0; }
  if (value >= upper) { return 1.0; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  let scaledValue = ldexp(value, -exponent);
  return getScaledQuotient(scaledValue - scaledLower, scaledUpper - scaledLower, 1.0, 0);
}
fn getStretchDomainStep(lower: f32, upper: f32, divisor: f32) -> f32 {
  if (!(upper > lower)) { return 0.0; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  return getScaledQuotient(scaledUpper - scaledLower, divisor, 1.0, exponent);
}
fn getStretchDomainValue(fraction: f32, lower: f32, upper: f32) -> f32 {
  if (fraction <= 0.0) { return lower; }
  if (fraction >= 1.0) { return upper; }
  let exponent = frexp(max(abs(lower), abs(upper))).exp;
  let scaledLower = ldexp(lower, -exponent);
  let scaledUpper = ldexp(upper, -exponent);
  return ldexp(mix(scaledLower, scaledUpper, fraction), exponent);
}
`;function J(e,t){if(!t.output||Object.values(t.output).every(e=>!e))throw Error(`${e} needs at least one output`)}var Y=class{id;props;binCount;lutSize;constructor(e){let t=i(e,[`id`,`values`,`grid`,`noDataValue`,`mask`,`regionMask`,`parameters`,`palette`,`binCount`,`lutSize`,`output`]),n=Object.freeze({...t,output:i(t.output??{},[`stretched`,`colors`,`lut`,`lutColors`,`histogram`,`statistics`,`validCount`])});this.id=n.id??`raster-stretch`;let{id:r}=this,{output:a}=n,o=v(r,n.grid);for(let[e,t]of[[`width`,n.grid.width],[`height`,n.grid.height]])p(r,`grid ${e}`,t,1,L);if(this.binCount=n.binCount??V,this.lutSize=n.lutSize??H,c(r,`binCount`,this.binCount,16,W),c(r,`lutSize`,this.lutSize,2,65536),f(r,n.noDataValue),w(r,`values`,n.values,n.grid,o),l(r,`mask`,n.mask,`uint32`,o),l(r,`regionMask`,n.regionMask,`uint32`,o),l(r,`parameters`,n.parameters,`float32`,16),!n.parameters)throw Error(`${r} needs parameters`);if(l(r,`palette`,n.palette,`uint32`,1),n.palette&&n.palette.length>U)throw Error(`${r} palette must hold at most ${U} colors`);if(J(r,n),this.props=n,(a.colors||a.lutColors)&&!n.palette)throw Error(`${r} output.colors and output.lutColors require palette`);if(l(r,`output.stretched`,a.stretched,`float32`,o),l(r,`output.colors`,a.colors,`uint32`,o),l(r,`output.lut`,a.lut,`float32`,this.lutSize),l(r,`output.lutColors`,a.lutColors,`uint32`,this.lutSize),l(r,`output.histogram`,a.histogram,`uint32`,this.binCount),a.histogram&&a.histogram.length!==this.binCount)throw Error(`${r} output.histogram must hold exactly binCount (${this.binCount}) rows`);l(r,`output.statistics`,a.statistics,`float32`,8),l(r,`output.validCount`,a.validCount,`uint32`,1);let s=a.colors||a.lutColors?n.palette:void 0,u=x(n.values)?void 0:n.values;_(r,a,[...C(n.values,o),n.mask,n.regionMask,n.parameters,s],[{writes:[a.stretched,a.colors],reads:[u,n.mask,n.parameters,a.colors?s:void 0]},{writes:[a.lut,a.lutColors],reads:[n.parameters,a.lutColors?s:void 0]},{writes:[a.statistics],reads:[n.parameters]},{writes:[a.validCount],reads:[n.parameters]},{writes:[a.histogram],reads:[u,n.mask,n.regionMask,n.parameters]}])}getCommandNodes(t){let{id:i,props:c,binCount:l,lutSize:f}=this,{output:p}=c,{width:h,height:_}=c.grid,v=h*_;E(t,i,[c.values],c.grid);let C=[c.mask,c.regionMask,c.parameters,...p.colors||p.lutColors?[c.palette]:[],...Object.values(p)];m(t,i,Object.fromEntries(C.map((e,t)=>[`view.${t}`,e])));for(let e of C)e&&g(t.device,i,e.buffer.id,r(e).size,`reduce the packed view length`,e.buffer.byteLength);for(let[e,n]of[[`canonical band`,x(c.values)?v*4:0],[`histogram/CDF`,l*4],[`statistics state`,40],[`statistics keys`,16]])g(t.device,i,e,n,`reduce grid dimensions or binCount`);u(i,t,[...S(c.values),c.mask,c.regionMask,c.parameters,p.colors||p.lutColors?c.palette:void 0,p.stretched,p.colors,p.lut,p.lutColors,p.histogram,p.statistics,p.validCount]);let w=T(t,`${i}-input`,c.values,c.grid),D=[...w.nodes],O=n(t,`${i}-keys`,`uint32`,4),k=n(t,`${i}-state`,`float32`,10),A=p.histogram??n(t,`${i}-histogram`,`uint32`,l),j=n(t,`${i}-cdf`,`uint32`,l),M=!!(p.stretched||p.colors),N=!!(p.lut||p.lutColors),P=!!(p.colors||p.lutColors),F=P?c.palette.length:0,I=l*4<=t.device.limits.maxComputeWorkgroupStorageSize,L=e(Math.ceil(l/32),8,64),R=[{name:`values`,view:w.values,type:`f32`,access:`read`}];c.mask&&R.push({name:`validity`,view:c.mask,type:`u32`,access:`read`});let z=[...R];c.regionMask&&z.push({name:`regionMask`,view:c.regionMask,type:`u32`,access:`read`});let V={name:`params`,view:c.parameters,type:`f32`,access:`read`},H=`const WIDTH: u32 = ${h}u;
const HEIGHT: u32 = ${_}u;
const BIN_COUNT: u32 = ${l}u;
const LUT_SIZE: u32 = ${f}u;
const PALETTE_SIZE: u32 = ${F}u;`,U=`${H}
${d(x(c.values)?void 0:c.noDataValue)}
fn readCellValue(index: u32, value: ptr<function, f32>) -> bool {
  let sample = values[valuesOffset + index];
  *value = sample;
  var isValid = !isNoDataValue(sample);
  ${c.mask?`isValid = isValid && validity[validityOffset + index] != 0u;`:``}
  return isValid;
}`,W=`${U}
${q}
// Statistics include cells inside the window, in the region mask, valid and finite.
fn readStatisticsValue(index: u32, value: ptr<function, f32>) -> bool {
  let column = index % WIDTH;
  let row = index / WIDTH;
  let column0 = min(u32(params[paramsOffset]), WIDTH);
  let row0 = min(u32(params[paramsOffset + 1u]), HEIGHT);
  let column1 = min(u32(params[paramsOffset + 2u]), WIDTH);
  let row1 = min(u32(params[paramsOffset + 3u]), HEIGHT);
  if (column < column0 || column >= column1 || row < row0 || row >= row1) {
    return false;
  }
  ${c.regionMask?`if (regionMask[regionMaskOffset + index] == 0u) { return false; }`:``}
  var sample = 0.0;
  if (!readCellValue(index, &sample)) {
    return false;
  }
  *value = sample;
  return isFiniteValue(sample);
}`;D.push(o(t,{id:`${i}-clear-keys`,operation:B,variant:`clear-keys`,bindings:[{name:`keys`,view:O,type:`u32`,access:`read_write`}],invocationCount:1,body:`keys[keysOffset] = 0xffffffffu;
  keys[keysOffset + 1u] = 0u;
  keys[keysOffset + 2u] = 0u;
  keys[keysOffset + 3u] = 0u;`}),o(t,{id:`${i}-reduce`,operation:B,variant:`reduce`,bindings:[...z,V,{name:`keys`,view:O,type:`atomic<u32>`,access:`read_write`}],invocationCount:Math.ceil(v/K),guardIndex:!1,workgroupSize:G,declarations:`${W}
const CELL_COUNT: u32 = ${v}u;
const CELLS_PER_THREAD: u32 = ${K}u;
var<workgroup> tileMinimum: array<u32, ${G}>;
var<workgroup> tileMaximum: array<u32, ${G}>;
var<workgroup> tileCount: array<u32, ${G}>;
${y}`,body:`var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  var includedCount = 0u;
  let tileStart = (index - localInvocationIndex) * CELLS_PER_THREAD;
  for (var step = 0u; step < CELLS_PER_THREAD; step++) {
    let cell = tileStart + step * ${G}u + localInvocationIndex;
    var value = 0.0;
    if (cell < CELL_COUNT) {
      if (readStatisticsValue(cell, &value)) {
        let key = getOrderedKey(value);
        minimumKey = min(minimumKey, key);
        maximumKey = max(maximumKey, key);
        includedCount++;
      }
    }
  }
  tileMinimum[localInvocationIndex] = minimumKey;
  tileMaximum[localInvocationIndex] = maximumKey;
  tileCount[localInvocationIndex] = includedCount;
  workgroupBarrier();
  for (var stride = ${G/2}u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      tileMinimum[localInvocationIndex] = min(tileMinimum[localInvocationIndex], tileMinimum[localInvocationIndex + stride]);
      tileMaximum[localInvocationIndex] = max(tileMaximum[localInvocationIndex], tileMaximum[localInvocationIndex + stride]);
      tileCount[localInvocationIndex] = tileCount[localInvocationIndex] + tileCount[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && tileCount[0] > 0u) {
    atomicAdd(&keys[keysOffset + 2u], tileCount[0]);
    if (params[paramsOffset + 4u] == 0.0) {
      atomicMin(&keys[keysOffset], tileMinimum[0]);
      atomicMax(&keys[keysOffset + 1u], tileMaximum[0]);
    }
  }`}),o(t,{id:`${i}-domain`,operation:B,variant:`domain`,bindings:[V,{name:`keys`,view:O,type:`u32`,access:`read`},{name:`state`,view:k,type:`f32`,access:`read_write`},...p.validCount?[{name:`validCountOut`,view:p.validCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`const BIN_COUNT: u32 = ${l}u;
${b}
${q}`,body:`let count = keys[keysOffset + 2u];
  var domainMinimum = 0.0;
  var domainMaximum = 0.0;
  if (params[paramsOffset + 4u] != 0.0) {
    domainMinimum = params[paramsOffset + 5u];
    domainMaximum = params[paramsOffset + 6u];
  } else if (count > 0u) {
    domainMinimum = decodeOrderedKey(keys[keysOffset]);
    domainMaximum = decodeOrderedKey(keys[keysOffset + 1u]);
  }
  state[stateOffset] = domainMinimum;
  state[stateOffset + 1u] = domainMaximum;
  // Do not store the reciprocal bin scale: it can overflow for normal tiny domains.
  state[stateOffset + 2u] = 0.0;
  state[stateOffset + 3u] = getStretchDomainStep(domainMinimum, domainMaximum, f32(BIN_COUNT));
  state[stateOffset + 4u] = domainMinimum;
  state[stateOffset + 5u] = domainMaximum;
  state[stateOffset + 6u] = 0.0;
  state[stateOffset + 7u] = 0.0;
  ${p.validCount?`validCountOut[validCountOutOffset] = count;`:``}`}),s(t,{id:`${i}-clear-histogram`,operation:B,view:A,type:`u32`,value:`0u`}),o(t,{id:`${i}-histogram`,operation:B,variant:I?`histogram-private`:`histogram`,bindings:[...z,V,{name:`state`,view:k,type:`f32`,access:`read`},{name:`histogram`,view:A,type:`atomic<u32>`,access:`read_write`}],invocationCount:I?Math.ceil(v/L):v,guardIndex:!I,workgroupSize:I?G:void 0,declarations:I?`${W}
const CELL_COUNT: u32 = ${v}u;
const CELLS_PER_THREAD: u32 = ${L}u;
var<workgroup> localHistogram: array<atomic<u32>, ${l}>;`:W,body:I?`for (var bin = localInvocationIndex; bin < BIN_COUNT; bin += ${G}u) {
    atomicStore(&localHistogram[bin], 0u);
  }
  workgroupBarrier();
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let tileStart = (index - localInvocationIndex) * CELLS_PER_THREAD;
  for (var step = 0u; step < CELLS_PER_THREAD; step++) {
    let cell = tileStart + step * ${G}u + localInvocationIndex;
    var value = 0.0;
    if (cell < CELL_COUNT) {
      if (readStatisticsValue(cell, &value) && value >= domainMinimum && value <= domainMaximum) {
        let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
        let bin = min(u32(position), BIN_COUNT - 1u);
        atomicAdd(&localHistogram[bin], 1u);
      }
    }
  }
  workgroupBarrier();
  for (var bin = localInvocationIndex; bin < BIN_COUNT; bin += ${G}u) {
    let partial = atomicLoad(&localHistogram[bin]);
    if (partial != 0u) {
      atomicAdd(&histogram[histogramOffset + bin], partial);
    }
  }`:`var value = 0.0;
  if (!readStatisticsValue(index, &value)) {
    return;
  }
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  if (value < domainMinimum || value > domainMaximum) {
    return;
  }
  let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
  let bin = min(u32(position), BIN_COUNT - 1u);
  atomicAdd(&histogram[histogramOffset + bin], 1u);`}),...new a({id:`${i}-cdf-scan`,input:A,output:j,mode:`inclusive`}).getCommandNodes(t));let J=[V,{name:`state`,view:k,type:`f32`,access:`read_write`},{name:`keys`,view:O,type:`u32`,access:`read`},{name:`cdf`,view:j,type:`u32`,access:`read`}];if(p.statistics&&J.push({name:`statisticsOut`,view:p.statistics,type:`f32`,access:`read_write`}),D.push(o(t,{id:`${i}-finalize`,operation:B,variant:`finalize`,bindings:J,invocationCount:1,declarations:`${H}
${q}
${d(void 0)}
// Smallest bin whose cumulative count exceeds rank. The last bin holds the total, so any rank
// below the total is found.
fn getRankBin(rank: u32) -> u32 {
  var low = 0u;
  var high = BIN_COUNT - 1u;
  loop {
    if (low >= high) {
      break;
    }
    let middle = (low + high) / 2u;
    if (cdf[cdfOffset + middle] > rank) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return low;
}
// The rank rule of the published GPURasterGlobalPercentile: the bin that holds order statistic
// floor((total - 1) * fraction), reported at its centre. With an automatic domain the fractions 0
// and 1 are the exact observed minimum and maximum. Needs total > 0.
fn getPercentileValue(fraction: f32, total: u32) -> f32 {
  let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let isAutomatic = params[paramsOffset + 4u] == 0.0;
  if (isAutomatic && fraction <= 0.0) {
    return domainMinimum;
  }
  if (isAutomatic && fraction >= 1.0) {
    return domainMaximum;
  }
  if (!(domainMaximum > domainMinimum)) {
    return domainMinimum;
  }
  let rank = min(u32(floor(f32(total - 1u) * fraction)), total - 1u);
  return getStretchDomainValue((f32(getRankBin(rank)) + 0.5) / f32(BIN_COUNT), domainMinimum, domainMaximum);
}`,body:`let domainMinimum = state[stateOffset];
  let domainMaximum = state[stateOffset + 1u];
  let validCount = keys[keysOffset + 2u];
  let total = cdf[cdfOffset + BIN_COUNT - 1u];
  let mode = u32(params[paramsOffset + 7u]);
  var lo = domainMinimum;
  var hi = domainMaximum;
  if (mode != 0u && total == 0u) {
    hi = lo;
  } else if (mode == 1u) {
    lo = getPercentileValue(params[paramsOffset + 8u], total);
    hi = getPercentileValue(params[paramsOffset + 9u], total);
  }
  // Cumulative count of the first occupied bin (rank 0 lives there); 0 without data.
  var firstCount = 0u;
  if (total > 0u) {
    firstCount = cdf[cdfOffset + getRankBin(0u)];
  }
  state[stateOffset + 4u] = lo;
  state[stateOffset + 5u] = hi;
  state[stateOffset + 6u] = 0.0;
  state[stateOffset + 8u] = f32(firstCount & 0xffffu);
  state[stateOffset + 9u] = f32(firstCount >> 16u);
  ${p.statistics?`let isEmpty = params[paramsOffset + 4u] == 0.0 && validCount == 0u;
  let nan = getNaN();
  statisticsOut[statisticsOutOffset] = select(domainMinimum, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 1u] = select(domainMaximum, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 2u] = select(lo, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 3u] = select(hi, nan, isEmpty);
  statisticsOut[statisticsOutOffset + 4u] = f32(validCount);
  statisticsOut[statisticsOutOffset + 5u] = select(state[stateOffset + 3u], nan, isEmpty);
  statisticsOut[statisticsOutOffset + 6u] = 0.0;
  statisticsOut[statisticsOutOffset + 7u] = 0.0;`:``}`})),!M&&!N)return D;let Y=`${ee()}
${P?te():``}`,X=[V,{name:`state`,view:k,type:`f32`,access:`read`},{name:`cdf`,view:j,type:`u32`,access:`read`}],Z=P?[{name:`palette`,view:c.palette,type:`u32`,access:`read`}]:[];if(N){let e=[...X];p.lut&&e.push({name:`lutOut`,view:p.lut,type:`f32`,access:`read_write`}),p.lutColors&&e.push({name:`lutColorsOut`,view:p.lutColors,type:`u32`,access:`read_write`}),e.push(...Z),D.push(o(t,{id:`${i}-lut`,operation:B,variant:`lut`,bindings:e,invocationCount:f,declarations:`${H}
${Y}`,body:`let lo = state[stateOffset + 4u];
  let hi = state[stateOffset + 5u];
  let value = getStretchDomainValue((f32(index) + 0.5) / f32(LUT_SIZE), lo, hi);
  let t = getStretchedValue(value);
  ${p.lut?`lutOut[lutOutOffset + index] = t;`:``}
  ${p.lutColors?`lutColorsOut[lutColorsOutOffset + index] = getPaletteColor(t);`:``}`}))}if(M){let e=[...R,...X];p.stretched&&e.push({name:`stretchedOut`,view:p.stretched,type:`f32`,access:`read_write`}),p.colors&&e.push({name:`colorsOut`,view:p.colors,type:`u32`,access:`read_write`}),e.push(...Z),D.push(o(t,{id:`${i}-apply`,operation:B,variant:`apply`,bindings:e,invocationCount:v,declarations:`${U}
${Y}`,body:`var value = 0.0;
  if (!readCellValue(index, &value)) {
    ${p.stretched?`stretchedOut[stretchedOutOffset + index] = getNaN();`:``}
    ${p.colors?`colorsOut[colorsOutOffset + index] = 0u;`:``}
    return;
  }
  let t = getStretchedValue(value);
  ${p.stretched?`stretchedOut[stretchedOutOffset + index] = t;`:``}
  ${p.colors?`colorsOut[colorsOutOffset + index] = getPaletteColor(t);`:``}`}))}return D}};function ee(){return`
${q}
fn applyCurve(unit: f32) -> f32 {
  var t = unit;
  let gamma = params[paramsOffset + 10u];
  if (gamma != 1.0 && t > 0.0 && t < 1.0) {
    t = pow(t, 1.0 / gamma);
  }
  let contrast = params[paramsOffset + 11u];
  if (contrast > 0.0) {
    let midpoint = params[paramsOffset + 12u];
    let lowEnd = 1.0 / (1.0 + exp(contrast * midpoint));
    let highEnd = 1.0 / (1.0 + exp(contrast * (midpoint - 1.0)));
    let denominator = highEnd - lowEnd;
    if (denominator > 0.0) {
      t = (1.0 / (1.0 + exp(contrast * (midpoint - t))) - lowEnd) / denominator;
    }
    t = clamp(t, 0.0, 1.0);
  }
  return t;
}

fn getStretchedValue(value: f32) -> f32 {
  let lo = state[stateOffset + 4u];
  let hi = state[stateOffset + 5u];
  if (hi <= lo) {
    return select(select(0.5, 1.0, value > hi), 0.0, value < lo);
  }
  var unit = 0.0;
  if (u32(params[paramsOffset + 7u]) == 2u) {
    // The rule of the published GPURasterContrast (and OpenCV equalizeHist):
    // (cdf[bin] - cdfFirst) / (total - cdfFirst), where cdfFirst is the cumulative count of the
    // first occupied bin. It depends only on ranks, so three equally frequent values map to 0,
    // 0.5 and 1. When every counted cell is in one bin the mapping is the linear one.
    let domainMinimum = state[stateOffset];
    let domainMaximum = state[stateOffset + 1u];
    let total = cdf[cdfOffset + BIN_COUNT - 1u];
    let firstCount = u32(state[stateOffset + 8u]) | (u32(state[stateOffset + 9u]) << 16u);
    let cumulativeWidth = total - min(total, firstCount);
    if (cumulativeWidth > 0u) {
      // The bin the histogram counted this value in; values outside the domain use an end bin.
      let position = getStretchDomainFraction(value, domainMinimum, domainMaximum) * f32(BIN_COUNT);
      let cumulative = cdf[cdfOffset + min(u32(position), BIN_COUNT - 1u)];
      unit = f32(cumulative - min(cumulative, firstCount)) / f32(cumulativeWidth);
    } else {
      unit = getStretchDomainFraction(value, domainMinimum, domainMaximum);
    }
  } else {
    unit = getStretchDomainFraction(value, lo, hi);
  }
  return applyCurve(unit);
}`}function te(){return`
fn unpackColor(color: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(color & 255u),
    f32((color >> 8u) & 255u),
    f32((color >> 16u) & 255u),
    f32((color >> 24u) & 255u)
  );
}

fn getPaletteColor(t: f32) -> u32 {
  if (params[paramsOffset + 13u] == 0.0 || PALETTE_SIZE == 1u) {
    let index = min(u32(t * f32(PALETTE_SIZE)), PALETTE_SIZE - 1u);
    return palette[paletteOffset + index];
  }
  let position = t * f32(PALETTE_SIZE - 1u);
  let lower = min(u32(position), PALETTE_SIZE - 2u);
  let fraction = position - f32(lower);
  let first = unpackColor(palette[paletteOffset + lower]);
  let second = unpackColor(palette[paletteOffset + lower + 1u]);
  let channels = vec4<u32>(clamp(floor(mix(first, second, fraction) + 0.5), vec4<f32>(0.0), vec4<f32>(255.0)));
  return channels.x | (channels.y << 8u) | (channels.z << 16u) | (channels.w << 24u);
}`}var X=[`linear`,`percentile`,`equalize`],Z=128,ne=.16,Q=N(F,`percentileLow`),re=N(F,`percentileHigh`),$=N(F,`gamma`),ie=O({parameters:F,caption:`A flat-looking raster in (left strip); the contrast-stretched raster and its curve against the identity line out.`,createInputs:async e=>{let t=await k(e.world,A(e,131072)),n=t.values.map(e=>.3+.25*e);for(let t=0;t<12;t++)n[Math.floor(e.random()*n.length)]=1;return{...t,dull:n}},build(e,t){let n=e.upload(`source`,`float32`,t.dull),r=e.allocate(`parameters`,`float32`,16),i=e.allocate(`stretched`,`float32`,t.dull.length),a=e.allocate(`lut`,`float32`,Z),o=e.upload(`identity`,`float32`,Float32Array.from({length:Z},(e,t)=>t/127));return e.graph.add(new Y({values:n.view,grid:D({width:t.columns,height:t.rows}),parameters:r.view,binCount:256,lutSize:Z,output:{stretched:i.view,lut:a.view}})),{outputs:{source:n,stretched:i,lut:a,identity:o},update:e=>r.write(z({mode:X[Math.round(e.mode)],percentiles:[e.percentileLow,Math.max(e.percentileHigh,e.percentileLow)],gamma:e.gamma}))}},interaction:{kind:`level`,hint:`clip tails and gamma`,rest:()=>[M(Q,Q.default),1-M($,$.default,`logarithmic`)],resolve:(e,{world:t,values:n})=>{let r=P(Q,e.unitX),i=P($,1-e.unitY,`logarithmic`),a=j(re,100-r);return{values:{percentileLow:r,percentileHigh:a,gamma:i},glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`percentiles [${r}, ${a}] | gamma ${i.toFixed(1)}${n.mode===1?``:` (percentile mode only)`}`}}},draw:({inputs:e,outputs:t,world:n})=>{let r=n.width*ne;return[I(e,t.source,{range:[0,1],clip:{side:`left`,x:r}}),I(e,t.stretched,{range:[0,1],ramp:`sequential`,clip:{side:`right`,x:r}}),{layer:`chart`,kind:`line`,context:!0,values:t.identity,range:[0,1],rectangle:[.62,.05,.96,.4]},{layer:`chart`,kind:`line`,values:t.lut,range:[0,1],rectangle:[.62,.05,.96,.4]}]}});export{ie as default};