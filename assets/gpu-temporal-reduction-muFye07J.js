import{n as e,t}from"./sorted-range-bounds-Cx7yvsP7.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-visibility-workflow-5ECo4x4A.js";import{a,r as o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as c,O as l,_ as u,f as d,j as f,w as p,y as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as h,t as g}from"./time-words-C7J95AWO.js";import{t as _}from"./temporal-reduction-word-division-DIM5475u.js";import{a as v,m as y,r as b,t as x}from"./wgsl-common-BKrfDSni.js";import{a as S,i as C}from"./graph-chunk-dispatch-DLy3DHz3.js";function w(t,n){let r=n.timestamps.format===`uint32x2`,i=n.timestamps.length;e(i);let a=r?`${g}
${_}
override BUCKET_COUNT: u32;
override ROW_COUNT: u32;

fn getRowTime(row: u32) -> vec2<u32> {
  return vec2<u32>(rowTimes[rowTimesOffset + 2u * row], rowTimes[rowTimesOffset + 2u * row + 1u]);
}

fn isQuotientAtLeastBucketCount(difference: vec2<u32>, width: vec2<u32>) -> bool {
  let division = divideTimeDifference(difference, width);
  return division.overflow || division.quotient >= BUCKET_COUNT;
}

fn isRowBelowRange(row: u32, origin: vec2<u32>) -> bool {
  return timeWordsCompare(getRowTime(row), origin) < 0i;
}

// Only called for rows at or after the lower bound, which are not before the origin.
fn isRowAboveRange(row: u32, origin: vec2<u32>, width: vec2<u32>) -> bool {
  return isQuotientAtLeastBucketCount(timeWordsSubtract(getRowTime(row), origin), width);
}`:`${y}
override BUCKET_COUNT: u32;
override ROW_COUNT: u32;

fn isRowBelowRange(row: u32, origin: f32) -> bool {
  return rowTimes[rowTimesOffset + row] - origin < 0.0;
}

fn isRowAboveRange(row: u32, origin: f32, limit: f32) -> bool {
  return !(rowTimes[rowTimesOffset + row] - origin < limit);
}`,o=r?`let origin = vec2<u32>(params[paramsOffset], params[paramsOffset + 1u]);
  let width = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let isValid = width.x != 0u || width.y != 0u;`:`let origin = params[paramsOffset];
  let width = params[paramsOffset + 1u];
  let isValid = !isNanBits(origin) && !isNanBits(width) && width > 0.0 &&
    (bitcast<u32>(width) & 0x7fffffffu) != 0x7f800000u;
  let limit = f32(BUCKET_COUNT) * width;`,c=r?`isRowAboveRange(middle, origin, width)`:`isRowAboveRange(middle, origin, limit)`;return s(t,{id:n.id,operation:`GPUTemporalReduction`,variant:r?`range-search-words`:`range-search`,bindings:[{name:`rowTimes`,view:n.timestamps,type:r?`u32`:`f32`,access:`read`},{name:`params`,view:n.parameters,type:r?`u32`:`f32`,access:`read`},{name:`rowSlots`,view:n.rowSlots,type:`u32`,access:`read_write`}],invocationCount:1,workgroupSize:32,declarations:a,constants:{BUCKET_COUNT:n.bucketCount,ROW_COUNT:i},body:`
  ${o}
  var firstRow = 0u;
  var endRow = 0u;
  if (isValid) {
    // Lower bound: the first row that is not below the range.
    var low = 0u;
    var high = ROW_COUNT;
    loop {
      if (low >= high) { break; }
      let middle = low + (high - low) / 2u;
      if (isRowBelowRange(middle, origin)) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    firstRow = low;
    // Upper bound: the first row above the range, searched from the lower bound.
    high = ROW_COUNT;
    loop {
      if (low >= high) { break; }
      let middle = low + (high - low) / 2u;
      if (${c}) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    endRow = low;
  }
  rowSlots[rowSlotsOffset] = firstRow;
  rowSlots[rowSlotsOffset + 1u] = endRow - firstRow;`})}function T(e,t,n=new Float32Array(2)){if(n.length<2)throw Error(`Temporal reduction parameter target must hold 2 elements`);return n[0]=e,n[1]=t,n}function E(e,t,n=new Uint32Array(4)){if(n.length<4)throw Error(`Temporal reduction word parameter target must hold 4 elements`);if(typeof e==`number`&&!Number.isInteger(e))throw Error(`Temporal reduction word origin must be an integer`);let r=typeof t==`bigint`?t:Number.isInteger(t)?BigInt(t):-1n;if(r<1n||r>18446744073709551615n)throw Error(`Temporal reduction word width must be an integer in [1, 2^64 - 1]`);let i=h(e);return n[0]=i.low,n[1]=i.high,n[2]=Number(r&4294967295n),n[3]=Number(r>>32n),n}var D=`GPUTemporalReduction`,O=256,k=`0xffffffffu`,A=256,j=4294967294,M=t,N=2**20,P=class{id;props;slotCount;constructor(e){e=r(e,[`id`,`cellIds`,`timestamps`,`values`,`mask`,`parameters`,`cellCount`,`bucketCount`,`output`,`sorted`]);let t=r(e.output,[`validCount`,`minimum`,`maximum`,`first`,`last`,`occupiedSlots`]),n=r(t.occupiedSlots,[`ids`,`status`]);e=Object.freeze({...e,output:Object.freeze({...t,occupiedSlots:Object.freeze({...n,status:r(n.status,[`count`,`overflow`,`candidateOverflow`,`requiredCount`])})})}),this.id=e.id??`temporal-reduction`,this.props=e;let i=this.id,{cellCount:a,bucketCount:o,output:s}=e;if(u(i,`cellCount`,a),u(i,`bucketCount`,o),this.slotCount=a*o,this.slotCount>j)throw Error(`${i} cellCount * bucketCount must not exceed ${j}`);let c=e.values.length;u(i,`values length`,c,1,M);let l=e.timestamps.format===`uint32x2`;f(e.cellIds,[`uint32`],`${i} cellIds`),f(e.timestamps,[l?`uint32x2`:`float32`],`${i} timestamps`),f(e.values,[`float32`],`${i} values`),e.mask&&f(e.mask,[`uint32`],`${i} mask`);for(let[t,n]of[[`cellIds`,e.cellIds],[`timestamps`,e.timestamps],[`mask`,e.mask]])if(n&&n.length!==c)throw Error(`${i} ${t} length must equal values length`);if(l){if(f(e.parameters,[`uint32`],`${i} parameters`),e.parameters.length<4)throw Error(`${i} parameters must hold 4 uint32 values`)}else{if(f(e.parameters,[`float32`],`${i} parameters`),e.parameters.length<2)throw Error(`${i} parameters must hold 2 float32 values`);if(o>N)throw Error(`${i} float32 times support at most ${N} buckets`)}f(s.validCount,[`uint32`],`${i} output.validCount`);for(let e of[`minimum`,`maximum`,`first`,`last`])f(s[e],[`float32`],`${i} output.${e}`);for(let e of[`validCount`,`minimum`,`maximum`,`first`,`last`])if(s[e].length<this.slotCount)throw Error(`${i} output.${e} must hold cellCount * bucketCount rows`);m(i,s.occupiedSlots);{let e={validCount:s.validCount,minimum:s.minimum,maximum:s.maximum,first:s.first,last:s.last,ids:s.occupiedSlots.ids,count:s.occupiedSlots.status.count,overflow:s.occupiedSlots.status.overflow,candidateOverflow:s.occupiedSlots.status.candidateOverflow,requiredCount:s.occupiedSlots.status.requiredCount},t=[[s.validCount,s.first,s.last],[s.validCount,s.minimum,s.maximum],[s.occupiedSlots.status.count,s.occupiedSlots.status.overflow,s.occupiedSlots.status.candidateOverflow,s.occupiedSlots.status.requiredCount,...s.occupiedSlots.ids.length<this.slotCount?[s.occupiedSlots.ids]:[]]];C(i,e,{separateDispatches:!0});for(let n of t)C(i,Object.fromEntries(n.map((t,n)=>[Object.entries(e).find(([,e])=>e===t)?.[0]??String(n),t])))}p(i,[s.validCount,s.minimum,s.maximum,s.first,s.last,s.occupiedSlots.ids,s.occupiedSlots.status.count,s.occupiedSlots.status.overflow,s.occupiedSlots.status.candidateOverflow,s.occupiedSlots.status.requiredCount],[e.cellIds,e.timestamps,e.values,e.mask,e.parameters])}getCommandNodes(e){let{props:t,id:r,slotCount:u}=this,{output:f,cellCount:p,bucketCount:m}=t;S(e,r,{cellIds:t.cellIds,timestamps:t.timestamps,values:t.values,mask:t.mask,parameters:t.parameters,validCount:f.validCount,minimum:f.minimum,maximum:f.maximum,first:f.first,last:f.last,occupiedIds:f.occupiedSlots.ids,count:f.occupiedSlots.status.count,overflow:f.occupiedSlots.status.overflow,candidateOverflow:f.occupiedSlots.status.candidateOverflow,requiredCount:f.occupiedSlots.status.requiredCount});let h=t.values.length,v=t.timestamps.format===`uint32x2`;if(c(e.device,r,`timestamps`,h*t.timestamps.rowByteLength,`reduce values.length or process the rows in several calls`),v||c(e.device,r,`slot columns`,u*4,`reduce cellCount * bucketCount`),v){let t=d(e.device,8);if(u>t)throw Error(`${r} cellCount * bucketCount must be at most ${t} with uint32x2 times`)}let y=Math.max(1,h+(t.sorted?2:0),h*(v?2:1),u*(v?2:1));c(e.device,r,`temporal scratch`,y*4,`reduce rows or slot count`),l(r,`temporal scratch byteLength`,y*4,e.device.limits.maxBufferSize);let b=(t,i)=>n(e,`${r}-${t}`,`uint32`,i),x=t.sorted===!0,C=x?`2u + `:``,T=b(`row-slots`,h+(x?2:0)),E=v?2:1,j=b(`row-time-keys`,E*h),M=x?b(`row-value-keys`,h):void 0,N=b(`min-keys`,u),P=b(`max-keys`,u),R=b(`first-time-keys`,E*u),z=b(`last-time-keys`,E*u),B=b(`first-rows`,u),V=b(`last-rows`,u),H=b(`occupied`,u),{validCount:U}=f,W=M?`rowValueKeys[rowValueKeysOffset + index]`:`getOrderedKey(values[valuesOffset + index])`,G=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),K=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),q=[],J;x&&(q.push(w(e,{id:`${r}-range-search`,timestamps:t.timestamps,parameters:t.parameters,rowSlots:T,bucketCount:m})),J=a(e,{id:`${r}-range-dispatch`,operation:D,count:T,countRow:1,maximumItemCount:h,workgroupSize:A}),q.push(J.updateNode)),q.push(s(e,{id:`${r}-init`,operation:D,variant:`init`,bindings:[K(`counts`,U),K(`minKeys`,N),K(`maxKeys`,P),K(`firstTimeKeys`,R),K(`lastTimeKeys`,z),K(`firstRows`,B),K(`lastRows`,V)],invocationCount:u,body:`counts[countsOffset + index] = 0u;
  minKeys[minKeysOffset + index] = 0xffffffffu;
  maxKeys[maxKeysOffset + index] = 0u;
  firstTimeKeys[firstTimeKeysOffset + index] = 0xffffffffu;
  lastTimeKeys[lastTimeKeysOffset + index] = 0u;${v?`
  firstTimeKeys[firstTimeKeysOffset + ${u}u + index] = 0xffffffffu;
  lastTimeKeys[lastTimeKeysOffset + ${u}u + index] = 0u;`:``}
  firstRows[firstRowsOffset + index] = 0xffffffffu;
  lastRows[lastRowsOffset + index] = 0xffffffffu;`})),q.push(s(e,{id:`${r}-classify`,operation:D,variant:v?`classify-words`:`classify`,bindings:[G(`cellIds`,t.cellIds,`u32`),G(`timestamps`,t.timestamps,v?`u32`:`f32`),G(`values`,t.values,`f32`),...t.mask?[G(`rowMask`,t.mask,`u32`)]:[],G(`params`,t.parameters,v?`u32`:`f32`),K(`rowSlots`,T),K(`rowTimeKeys`,j),...M?[K(`rowValueKeys`,M)]:[]],invocationCount:h,...x?{workgroupSize:A,condition:J.condition}:{},declarations:`const CELL_COUNT: u32 = ${p}u;
const BUCKET_COUNT: u32 = ${m}u;
${F}
${v?`${g}\n${_}`:``}`,body:`${x?`let rangeFirstRow = rowSlots[rowSlotsOffset];
  let rangeRowCount = rowSlots[rowSlotsOffset + 1u];
  rowSlots[rowSlotsOffset + 2u + index] = ${k};
  if (index >= rangeRowCount) {
    return;
  }
  let row = rangeFirstRow + index;`:`rowSlots[rowSlotsOffset + index] = ${k};
  let row = index;`}
  let cell = cellIds[cellIdsOffset + row];
  let value = values[valuesOffset + row];
  if (cell >= CELL_COUNT || isNanBits(value)) {
    return;
  }
  ${t.mask?`if (rowMask[rowMaskOffset + row] == 0u) {
    return;
  }`:``}
  var bucket: u32;
  var timeKey: u32;
  var timeKeyLow = 0u;
  ${v?L:I}
  rowSlots[rowSlotsOffset + ${C}index] = cell * BUCKET_COUNT + bucket;
  rowTimeKeys[rowTimeKeysOffset + index] = timeKey;${v?`\n  rowTimeKeys[rowTimeKeysOffset + ${h}u + index] = timeKeyLow;`:``}${M?`
  rowValueKeys[rowValueKeysOffset + index] = getOrderedKey(value);`:``}`})),q.push(s(e,{id:`${r}-extremes`,operation:D,variant:`extremes`,bindings:[G(`rowSlots`,T,`u32`),G(`rowTimeKeys`,j,`u32`),M?G(`rowValueKeys`,M,`u32`):G(`values`,t.values,`f32`),K(`counts`,U,`atomic<u32>`),K(`minKeys`,N,`atomic<u32>`),K(`maxKeys`,P,`atomic<u32>`),K(`firstTimeKeys`,R,`atomic<u32>`),K(`lastTimeKeys`,z,`atomic<u32>`)],invocationCount:h,...x?{condition:J.condition}:{},...u<=O?{guardIndex:!1,declarations:`${F}
const SLOT_COUNT: u32 = ${u}u;
var<workgroup> localCounts: array<atomic<u32>, ${u}>;
var<workgroup> localMinimums: array<atomic<u32>, ${u}>;
var<workgroup> localMaximums: array<atomic<u32>, ${u}>;
var<workgroup> localFirstTimes: array<atomic<u32>, ${u}>;
var<workgroup> localLastTimes: array<atomic<u32>, ${u}>;`,body:`for (var slot = localInvocationIndex; slot < SLOT_COUNT; slot += 256u) {
    atomicStore(&localCounts[slot], 0u);
    atomicStore(&localMinimums[slot], 0xffffffffu);
    atomicStore(&localMaximums[slot], 0u);
    atomicStore(&localFirstTimes[slot], 0xffffffffu);
    atomicStore(&localLastTimes[slot], 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let slot = rowSlots[rowSlotsOffset + ${C}index];
    if (slot != ${k}) {
      let valueKey = ${W};
      let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
      atomicAdd(&localCounts[slot], 1u);
      atomicMin(&localMinimums[slot], valueKey);
      atomicMax(&localMaximums[slot], valueKey);
      atomicMin(&localFirstTimes[slot], timeKey);
      atomicMax(&localLastTimes[slot], timeKey);
    }
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot < SLOT_COUNT; slot += 256u) {
    let count = atomicLoad(&localCounts[slot]);
    if (count != 0u) {
      atomicAdd(&counts[countsOffset + slot], count);
      atomicMin(&minKeys[minKeysOffset + slot], atomicLoad(&localMinimums[slot]));
      atomicMax(&maxKeys[maxKeysOffset + slot], atomicLoad(&localMaximums[slot]));
      atomicMin(&firstTimeKeys[firstTimeKeysOffset + slot], atomicLoad(&localFirstTimes[slot]));
      atomicMax(&lastTimeKeys[lastTimeKeysOffset + slot], atomicLoad(&localLastTimes[slot]));
    }
  }`}:{declarations:F,...x?{workgroupSize:A}:{},body:`let slot = rowSlots[rowSlotsOffset + ${C}index];
  if (slot == ${k}) {
    return;
  }
  let valueKey = ${W};
  let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
  atomicAdd(&counts[countsOffset + slot], 1u);
  atomicMin(&minKeys[minKeysOffset + slot], valueKey);
  atomicMax(&maxKeys[maxKeysOffset + slot], valueKey);
  atomicMin(&firstTimeKeys[firstTimeKeysOffset + slot], timeKey);
  atomicMax(&lastTimeKeys[lastTimeKeysOffset + slot], timeKey);`}})),v&&q.push(s(e,{id:`${r}-time-low-words`,operation:D,variant:`time-low-words`,bindings:[G(`rowSlots`,T,`u32`),G(`rowTimeKeys`,j,`u32`),K(`firstTimeKeys`,R,`atomic<u32>`),K(`lastTimeKeys`,z,`atomic<u32>`)],invocationCount:h,...x?{workgroupSize:A,condition:J.condition}:{},body:`let slot = rowSlots[rowSlotsOffset + ${C}index];
  if (slot == ${k}) {
    return;
  }
  let timeKeyHigh = rowTimeKeys[rowTimeKeysOffset + index];
  let timeKeyLow = rowTimeKeys[rowTimeKeysOffset + ${h}u + index];
  if (timeKeyHigh == atomicLoad(&firstTimeKeys[firstTimeKeysOffset + slot])) {
    atomicMin(&firstTimeKeys[firstTimeKeysOffset + ${u}u + slot], timeKeyLow);
  }
  if (timeKeyHigh == atomicLoad(&lastTimeKeys[lastTimeKeysOffset + slot])) {
    atomicMax(&lastTimeKeys[lastTimeKeysOffset + ${u}u + slot], timeKeyLow);
  }`})),q.push(s(e,{id:`${r}-tie-rows`,operation:D,variant:`tie-rows`,bindings:[G(`rowSlots`,T,`u32`),G(`rowTimeKeys`,j,`u32`),G(`firstTimeKeys`,R,`u32`),G(`lastTimeKeys`,z,`u32`),K(`firstRows`,B,`atomic<u32>`),K(`lastRows`,V,`atomic<u32>`)],invocationCount:h,...x?{workgroupSize:A,condition:J.condition}:{},body:`let slot = rowSlots[rowSlotsOffset + ${C}index];
  if (slot == ${k}) {
    return;
  }
  let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
  ${x?`let row = rowSlots[rowSlotsOffset] + index;`:`let row = index;`}
  ${v?`let timeKeyLow = rowTimeKeys[rowTimeKeysOffset + ${h}u + index];
  if (timeKey == firstTimeKeys[firstTimeKeysOffset + slot] &&
      timeKeyLow == firstTimeKeys[firstTimeKeysOffset + ${u}u + slot]) {
    atomicMin(&firstRows[firstRowsOffset + slot], row);
  }
  if (timeKey == lastTimeKeys[lastTimeKeysOffset + slot] &&
      timeKeyLow == lastTimeKeys[lastTimeKeysOffset + ${u}u + slot]) {
    atomicMin(&lastRows[lastRowsOffset + slot], row);
  }`:`if (timeKey == firstTimeKeys[firstTimeKeysOffset + slot]) {
    atomicMin(&firstRows[firstRowsOffset + slot], row);
  }
  if (timeKey == lastTimeKeys[lastTimeKeysOffset + slot]) {
    atomicMin(&lastRows[lastRowsOffset + slot], row);
  }`}`})),q.push(s(e,{id:`${r}-finish-values`,operation:D,variant:`finish-values`,bindings:[G(`values`,t.values,`f32`),G(`firstRows`,B,`u32`),G(`lastRows`,V,`u32`),K(`counts`,U,`u32`),K(`firstOut`,f.first,`f32`),K(`lastOut`,f.last,`f32`),K(`occupied`,H)],invocationCount:u,declarations:F,body:`let count = counts[countsOffset + index];
  if (count == 0u) {
    occupied[occupiedOffset + index] = 0u;
    firstOut[firstOutOffset + index] = getNaN();
    lastOut[lastOutOffset + index] = getNaN();
    return;
  }
  occupied[occupiedOffset + index] = 1u;
  firstOut[firstOutOffset + index] = values[valuesOffset + firstRows[firstRowsOffset + index]];
  lastOut[lastOutOffset + index] = values[valuesOffset + lastRows[lastRowsOffset + index]];`})),q.push(s(e,{id:`${r}-finish-extrema`,operation:D,variant:`finish-extrema`,bindings:[G(`minKeys`,N,`u32`),G(`maxKeys`,P,`u32`),K(`counts`,U,`u32`),K(`minOut`,f.minimum,`f32`),K(`maxOut`,f.maximum,`f32`)],invocationCount:u,declarations:F,body:`let isOccupied = counts[countsOffset + index] != 0u;
  let nan = getNaN();
  minOut[minOutOffset + index] = select(nan, decodeOrderedKey(minKeys[minKeysOffset + index]), isOccupied);
  maxOut[maxOutOffset + index] = select(nan, decodeOrderedKey(maxKeys[maxKeysOffset + index]), isOccupied);`}));let Y=f.occupiedSlots.ids.length>=u,X=b(`total`,1),Z=Y?f.occupiedSlots.ids:b(`compact-ids`,u);return q.push(...new i({id:`${r}-compact`,predicates:[{kind:`selection`,mask:H}],output:Z,count:X}).getCommandNodes(e)),q.push(o(e,{id:`${r}-publish`,operation:D,requiredCount:X,compactIds:Y?void 0:Z,output:f.occupiedSlots})),q}},F=`
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${b}

${y}

${v}

${x}
`,I=`let time = timestamps[timestampsOffset + row];
  let origin = params[paramsOffset];
  let width = params[paramsOffset + 1u];
  if (isNanBits(time) || isNanBits(origin) || isNanBits(width)) {
    return;
  }
  if (!(width > 0.0) || (bitcast<u32>(width) & 0x7fffffffu) == 0x7f800000u) {
    return;
  }
  let difference = time - origin;
  // A reciprocal of widths near 1e38 is subnormal and Metal may flush it to zero.
  // Shift exponents in integer bits: arithmetic scaling could be canceled by fast-math.
  var quotientNumerator = difference;
  var quotientDenominator = width;
  let widthBits = bitcast<u32>(width);
  let widthExponent = (widthBits >> 23u) & 255u;
  if (widthExponent >= 253u) {
    let differenceBits = bitcast<u32>(difference);
    let differenceMagnitude = differenceBits & 0x7fffffffu;
    if (differenceMagnitude >= 0x7f800000u) { return; }
    if ((differenceBits & 0x80000000u) != 0u && differenceMagnitude != 0u) { return; }
    let exponentShift = widthExponent - 127u;
    let differenceExponent = (differenceBits >> 23u) & 255u;
    quotientDenominator = bitcast<f32>((widthBits & 0x007fffffu) | 0x3f800000u);
    quotientNumerator = 0.0;
    if (differenceExponent > exponentShift) {
      quotientNumerator = bitcast<f32>((differenceBits & 0x807fffffu) | ((differenceExponent - exponentShift) << 23u));
    }
  }
  var bucketFloat = floor(quotientNumerator / quotientDenominator);
  if (isNanBits(bucketFloat) || bucketFloat < -1.0 || bucketFloat > f32(BUCKET_COUNT) + 1.0) {
    return;
  }
  // Correct the estimate with correctly rounded products: one step down, then one step up.
  if (difference < bucketFloat * width) {
    bucketFloat = bucketFloat - 1.0;
  } else if (difference >= (bucketFloat + 1.0) * width) {
    bucketFloat = bucketFloat + 1.0;
  }
  if (bucketFloat < 0.0 || bucketFloat >= f32(BUCKET_COUNT)) {
    return;
  }
  bucket = u32(bucketFloat);
  timeKey = getOrderedKey(select(time, 0.0, time == 0.0));`,L=`let origin = vec2<u32>(params[paramsOffset], params[paramsOffset + 1u]);
  let width = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  if (width.x == 0u && width.y == 0u) {
    return;
  }
  let time = vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
  // Exact signed order first: the sign of a wrapped difference is wrong when |time - origin| >=
  // 2^63. Past the check, time - origin is a non-negative value below 2^64 (unsigned words).
  if (timeWordsCompare(time, origin) < 0i) {
    return;
  }
  let difference = timeWordsSubtract(time, origin);
  // Exact 64-bit by 64-bit division; the remainder is the 64-bit offset inside the bucket.
  let division = divideTimeDifference(difference, width);
  if (division.overflow || division.quotient >= BUCKET_COUNT) {
    return;
  }
  bucket = division.quotient;
  timeKey = division.remainder.y;
  timeKeyLow = division.remainder.x;`;export{T as n,E as r,P as t};