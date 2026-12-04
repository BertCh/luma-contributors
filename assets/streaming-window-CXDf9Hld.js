import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n,t as r}from"./time-words-C7J95AWO.js";import{n as i}from"./temporal-context-xddVhAJD.js";import{d as a,n as o,r as s}from"./construction-snapshot-DoJVhTks.js";import{C as c,N as l,O as u,_ as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m,i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as g,d as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{f as y,i as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as S}from"./uint64-wgsl-j3I60ZlC.js";import{r as C}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{Im as E}from"./entry-preview-BpX85BBF.js";var D=18,O=`
${S}
${x(D)}

const FLOAT_SIGN_BIT: u32 = 0x80000000u;
const FLOAT_INFINITY_BITS: u32 = 0x7f800000u;
alias WindowAccumulator = array<u32, ${D}>;

fn accumulateObservation(
  sum: ptr<function, WindowAccumulator>,
  sumOfSquares: ptr<function, WindowAccumulator>,
  bits: u32
) {
  let significand = getExactFloat32Significand(bits);
  if (significand == 0u) { return; }
  // Promote the observation from units of 2^-149 to the shared accumulator's 2^-298.
  addExactShiftedMagnitude(sum, vec3u(significand, 0u, 0u),
    getExactFloat32Shift(bits) + 149u, (bits & FLOAT_SIGN_BIT) != 0u);
  addExactFloat32Product(sumOfSquares, bits, bits, 1u, false);
}

// Takes ownership of the local accumulator contents and returns one rounded binary32 bit pattern.
fn roundWindowAccumulator(accumulator: ptr<function, WindowAccumulator>) -> u32 {
  let signBit = (*accumulator)[17u] & FLOAT_SIGN_BIT;
  if (signBit != 0u) {
    var carry = 1u;
    for (var wordIndex = 0u; wordIndex < 18u; wordIndex++) {
      let word = (*accumulator)[wordIndex];
      (*accumulator)[wordIndex] = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
    }
  }

  var highestBit = 0u;
  var nonzero = false;
  // contract-allow: single-invocation highest set bit over 18 accumulator words.
  for (var wordLimit = 18u; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*accumulator)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      nonzero = true;
      break;
    }
  }
  if (!nonzero) { return 0u; }
  if (highestBit >= 426u) { return signBit | FLOAT_INFINITY_BITS; }

  // Keep at most 24 significant bits, with a minimum quantum of 2^-149 (149 accumulator bits).
  let shift = max(149u, max(highestBit, 23u) - 23u);
  let wordIndex = shift / 32u;
  let words = vec2<u32>((*accumulator)[wordIndex + 1u], (*accumulator)[wordIndex]);
  var significand = shiftRightUint64(words, shift % 32u).y;
  let guardPosition = shift - 1u;
  let guardWord = guardPosition / 32u;
  let guardBit = 1u << (guardPosition % 32u);
  var sticky = ((*accumulator)[guardWord] & (guardBit - 1u)) != 0u;
  // contract-allow: single-invocation the sticky bits occupy at most 18 accumulator words.
  for (var lowerWord = 0u; lowerWord < guardWord; lowerWord++) {
    sticky = sticky || (*accumulator)[lowerWord] != 0u;
  }
  let guard = ((*accumulator)[guardWord] & guardBit) != 0u;
  significand += u32(guard && (sticky || (significand & 1u) != 0u));

  // 2^-126 (smallest normal) is bit 172. A carry from subnormal rounding already has
  // the smallest normal encoding. A normal carry instead shifts the significand right.
  if (highestBit < 172u) { return signBit | significand; }
  if (significand == 0x1000000u) {
    highestBit++;
    significand >>= 1u;
  }
  return signBit | ((highestBit - 171u) << 23u) | (significand & 0x7fffffu);
}
`,k=`streaming-window-aggregation`;function A(t,r=new Uint32Array(5)){let{start:i,end:a,reset:o=!1}=t;e(k,typeof i==`bigint`&&BigInt.asIntN(64,i)===i,`start must be a signed Int64 bigint`),e(k,typeof a==`bigint`&&BigInt.asIntN(64,a)===a,`end must be a signed Int64 bigint`),e(k,a>=i,`end must be greater than or equal to start`),e(k,typeof o==`boolean`,`reset must be boolean`),e(k,r.length>=5,`destination must have at least 5 uint32 elements`);let s=n(i),c=n(a);return r.set([s.low,s.high,c.low,c.high,Number(o)]),r}var j=3,M=`GPUStreamingWindowAggregation`,N=`
const WINDOW_VALIDITY: u32 = 0u;
const BATCH_INVALID: u32 = 1u;
const RESIDENT_OVERFLOW: u32 = 2u;

fn isFrameInputValid() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 1u &&
    atomicLoad(&frameFlags[frameFlagsOffset + BATCH_INVALID]) == 0u;
}

fn hasResidentOverflow() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW]) != 0u;
}
`,P=`
fn getWindowStart() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}

fn getWindowEnd() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isReset() -> bool {
  return parameters[parametersOffset + 4u] == 1u;
}
`,F=`
const SUMMARY_WORD_COUNT: u32 = 11u;

struct GroupSummary {
  count: u32,
  sum: vec3<u32>,
  sumOfSquares: vec3<u32>,
  minimum: i32,
  maximum: i32,
  earliest: vec2<u32>,
}

fn getGroupSummary(groupIndex: u32) -> GroupSummary {
  let base = summaryWordsOffset + groupIndex * SUMMARY_WORD_COUNT;
  return GroupSummary(
    summaryWords[base],
    vec3<u32>(summaryWords[base + 1u], summaryWords[base + 2u], summaryWords[base + 3u]),
    vec3<u32>(summaryWords[base + 4u], summaryWords[base + 5u], summaryWords[base + 6u]),
    bitcast<i32>(summaryWords[base + 7u]),
    bitcast<i32>(summaryWords[base + 8u]),
    vec2<u32>(summaryWords[base + 9u], summaryWords[base + 10u])
  );
}
`,I=`
override BATCH_ROW_CAPACITY: u32;
override RESIDENT_ROW_CAPACITY: u32;

fn getBatchTime(rowIndex: u32) -> vec2<u32> {
  let base = timestampsOffset + rowIndex * 2u;
  return vec2<u32>(timestamps[base], timestamps[base + 1u]);
}

fn getRetainedTime(base: u32) -> vec2<u32> {
  return vec2<u32>(residentWords[base], residentWords[base + 1u]);
}
`,ee=`
fn addGroupExtrema(
  statistics: ptr<function, GroupSummary>,
  isFirst: bool,
  time: vec2<u32>,
  value: i32
) {
  (*statistics).minimum = select(min((*statistics).minimum, value), value, isFirst);
  (*statistics).maximum = select(max((*statistics).maximum, value), value, isFirst);
  if (isFirst || timeWordsCompare(time, (*statistics).earliest) < 0i) {
    (*statistics).earliest = time;
  }
}

fn putGroupSummary(groupIndex: u32, statistics: GroupSummary) {
  let base = summaryWordsOffset + groupIndex * SUMMARY_WORD_COUNT;
  summaryWords[base] = statistics.count;
  summaryWords[base + 1u] = statistics.sum.x;
  summaryWords[base + 2u] = statistics.sum.y;
  summaryWords[base + 3u] = statistics.sum.z;
  summaryWords[base + 4u] = statistics.sumOfSquares.x;
  summaryWords[base + 5u] = statistics.sumOfSquares.y;
  summaryWords[base + 6u] = statistics.sumOfSquares.z;
  summaryWords[base + 7u] = bitcast<u32>(statistics.minimum);
  summaryWords[base + 8u] = bitcast<u32>(statistics.maximum);
  summaryWords[base + 9u] = statistics.earliest.x;
  summaryWords[base + 10u] = statistics.earliest.y;
}

fn putRetainedRow(base: u32, time: vec2<u32>, value: i32) {
  residentWords[base] = time.x;
  residentWords[base + 1u] = time.y;
  residentWords[base + 2u] = bitcast<u32>(value);
}

fn toSignedSumWords(value: i32) -> vec3<u32> {
  let extension = select(0u, 0xffffffffu, value < 0i);
  return vec3<u32>(bitcast<u32>(value), extension, extension);
}

fn toSquareSumWords(value: i32) -> vec3<u32> {
  let bits = bitcast<u32>(value);
  // Use unsigned modular negation so the magnitude of INT32_MIN is representable.
  let magnitude = select(bits, 0u - bits, value < 0i);
  let wide = multiplyUint32Wide(magnitude, magnitude);
  // The multiply helper returns (high, low), while fixed-point words are low-first.
  return vec3<u32>(wide.y, wide.x, 0u);
}
`;function L(e,t,n){let{maxComputeInvocationsPerWorkgroup:r,maxComputeWorkgroupSizeX:i}=e.device.limits,a=Math.min(g(n),r,i);return u(t,`minimum workgroupSize`,2,a,`device workgroup limit`),2**Math.floor(Math.log2(a))}var R=`
let start = getWindowStart();
let end = getWindowEnd();
let resetWord = parameters[parametersOffset + 4u];
var usable = resetWord <= 1u && timeWordsCompare(start, end) <= 0i;
if (!isReset()) {
  let previousStart = vec2<u32>(windowState[windowStateOffset], windowState[windowStateOffset + 1u]);
  let previousEnd = vec2<u32>(windowState[windowStateOffset + 2u], windowState[windowStateOffset + 3u]);
  usable = usable && windowState[windowStateOffset + 4u] == 1u &&
    timeWordsCompare(start, previousStart) >= 0i && timeWordsCompare(end, previousEnd) >= 0i;
}
atomicStore(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY], u32(usable));
atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 0u);
atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 0u);
`,z=`
if (complete) {
  let start = getWindowStart();
  let end = getWindowEnd();
  windowState[windowStateOffset] = start.x;
  windowState[windowStateOffset + 1u] = start.y;
  windowState[windowStateOffset + 2u] = end.x;
  windowState[windowStateOffset + 3u] = end.y;
  windowState[windowStateOffset + 4u] = 1u;
}`;function B(e,t,n){let{groupCount:i,batchRowCapacity:o,residentRowCapacity:s,state:c,output:l}=n,u=L(e,t,i),d=a(e,`${t}-frame`,`uint32`,j),f=_(`frameFlags`,d,`atomic`),p=_(`parameters`,n.parameters),m=[_(`timestamps`,n.timestamps),_(`batchRowCounts`,n.batchRowCounts),...n.mask?[_(`batchMask`,n.mask)]:[]],h=n.mask?`if (batchMask[batchMaskOffset + batchIndex] == 0u) { continue; }`:``,g={BATCH_ROW_CAPACITY:o,RESIDENT_ROW_CAPACITY:s},y=N+P+r,b=y+F+I;return[v(e,{id:`${t}-prepare`,operation:M,bindings:[p,_(`windowState`,c.window),f],invocationCount:1,workgroupSize:2,declarations:y,body:R}),v(e,{id:`${t}-preflight`,operation:M,bindings:[...m,p,_(`residentWords`,c.rows),_(`summaryWords`,c.summary),f],invocationCount:i,workgroupSize:u,constants:g,declarations:b,body:`
// Every group checks the same stable window flag. A concurrent group marking a bad batch
// must not suppress this group's independent capacity and validity checks.
if (atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 0u) { return; }
let batchCount = batchRowCounts[batchRowCountsOffset + index];
if (batchCount > BATCH_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  return;
}

let start = getWindowStart();
let end = getWindowEnd();
var survivingCount = 0u;
if (!isReset()) {
  let previous = getGroupSummary(index);
  survivingCount = previous.count;
  if (previous.count != 0u && timeWordsCompare(previous.earliest, start) < 0i) {
    let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
    for (var slot = 0u; slot < previous.count; slot++) {
      let time = getRetainedTime(residentBase + slot * 3u);
      survivingCount -= u32(timeWordsCompare(time, start) < 0i);
    }
  }
}
var incomingCount = 0u;
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${h}
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, end) > 0i) {
    atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  } else if (timeWordsCompare(time, start) >= 0i) {
    incomingCount++;
  }
}
if (survivingCount + incomingCount > RESIDENT_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 1u);
}
`}),v(e,{id:`${t}-update`,operation:M,bindings:[...m,_(`inputValues`,n.values),p,_(`residentWords`,c.rows,`read_write`),_(`summaryWords`,c.summary,`read_write`),f],invocationCount:i,workgroupSize:u,constants:g,declarations:b+C+S+ee,body:`
if (!isFrameInputValid() || hasResidentOverflow()) { return; }

let start = getWindowStart();
let batchCount = batchRowCounts[batchRowCountsOffset + index];
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
var statistics = GroupSummary(0u, vec3<u32>(0u), vec3<u32>(0u), 0i, 0i, vec2<u32>(0u));

if (!isReset()) {
  statistics = getGroupSummary(index);
  let previousCount = statistics.count;
  let expires = previousCount != 0u && timeWordsCompare(statistics.earliest, start) < 0i;
  if (!expires && batchCount == 0u) { return; }
  if (expires) {
    // The retained prefix is in arrival order. Pack survivors to the left; the destination
    // cannot overtake the current read slot. Recompute extrema only for a group with expiration.
    statistics.count = 0u;
    for (var slot = 0u; slot < previousCount; slot++) {
      let sourceBase = residentBase + slot * 3u;
      let time = getRetainedTime(sourceBase);
      let value = bitcast<i32>(residentWords[sourceBase + 2u]);
      if (timeWordsCompare(time, start) < 0i) {
        statistics.sum = addFixedPoint(statistics.sum, negateFixedPoint(toSignedSumWords(value)));
        statistics.sumOfSquares = addFixedPoint(statistics.sumOfSquares, negateFixedPoint(toSquareSumWords(value)));
      } else {
        addGroupExtrema(&statistics, statistics.count == 0u, time, value);
        if (statistics.count != slot) {
          putRetainedRow(residentBase + statistics.count * 3u, time, value);
        }
        statistics.count++;
      }
    }
    if (statistics.count == 0u) {
      statistics.minimum = 0i;
      statistics.maximum = 0i;
      statistics.earliest = vec2<u32>(0u);
    }
  }
}

for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${h}
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, start) < 0i) { continue; }
  let value = inputValues[inputValuesOffset + batchIndex];
  putRetainedRow(residentBase + statistics.count * 3u, time, value);
  addGroupExtrema(&statistics, statistics.count == 0u, time, value);
  statistics.count++;
  statistics.sum = addFixedPoint(statistics.sum, toSignedSumWords(value));
  statistics.sumOfSquares = addFixedPoint(statistics.sumOfSquares, toSquareSumWords(value));
}
putGroupSummary(index, statistics);
`}),v(e,{id:`${t}-commit-window`,operation:M,bindings:[p,_(`windowState`,c.window,`read_write`),f,_(`statusComplete`,l.status.complete,`read_write`),_(`statusCandidateOverflow`,l.status.candidateOverflow,`read_write`),_(`statusValidity`,l.status.validity,`read_write`)],invocationCount:1,workgroupSize:2,declarations:y,body:`
let usable = isFrameInputValid();
let candidateOverflow = hasResidentOverflow();
let complete = usable && !candidateOverflow;
${z}
statusComplete[statusCompleteOffset] = u32(complete);
statusCandidateOverflow[statusCandidateOverflowOffset] = u32(candidateOverflow);
statusValidity[statusValidityOffset] = u32(usable);
`}),v(e,{id:`${t}-publish`,operation:M,bindings:[_(`windowState`,c.window),_(`summaryWords`,c.summary),_(`groupCountOut`,l.count,`read_write`),_(`groupSumOut`,l.sum,`read_write`),_(`groupSumOfSquaresOut`,l.sumOfSquares,`read_write`),_(`groupMinimumOut`,l.minimum,`read_write`),_(`groupMaximumOut`,l.maximum,`read_write`),_(`groupValidityOut`,l.validity,`read_write`)],invocationCount:i,workgroupSize:u,declarations:F,body:`
var statistics = GroupSummary(0u, vec3<u32>(0u), vec3<u32>(0u), 0i, 0i, vec2<u32>(0u));
if (windowState[windowStateOffset + 4u] == 1u) {
  statistics = getGroupSummary(index);
}
groupCountOut[groupCountOutOffset + index] = statistics.count;
let sumBase = groupSumOutOffset + index * 3u;
groupSumOut[sumBase] = statistics.sum.x;
groupSumOut[sumBase + 1u] = statistics.sum.y;
groupSumOut[sumBase + 2u] = statistics.sum.z;
let squareBase = groupSumOfSquaresOutOffset + index * 3u;
groupSumOfSquaresOut[squareBase] = statistics.sumOfSquares.x;
groupSumOfSquaresOut[squareBase + 1u] = statistics.sumOfSquares.y;
groupSumOfSquaresOut[squareBase + 2u] = statistics.sumOfSquares.z;
groupMinimumOut[groupMinimumOutOffset + index] = statistics.minimum;
groupMaximumOut[groupMaximumOutOffset + index] = statistics.maximum;
groupValidityOut[groupValidityOutOffset + index] = u32(statistics.count != 0u);
`})]}var V=10,H=`
const SUM_OVERFLOW: u32 = 3u;
const INVALID_COUNT: u32 = 4u;
const FRAME_START_LOW: u32 = 5u;
const FRAME_START_HIGH: u32 = 6u;
const FRAME_END_LOW: u32 = 7u;
const FRAME_END_HIGH: u32 = 8u;
const FRAME_RESET: u32 = 9u;

fn canCommitFrame() -> bool {
  return isFrameInputValid() && !hasResidentOverflow() &&
    atomicLoad(&frameFlags[frameFlagsOffset + SUM_OVERFLOW]) == 0u;
}
`,U=`
fn getWindowStart() -> vec2<u32> {
  return vec2<u32>(atomicLoad(&frameFlags[frameFlagsOffset + FRAME_START_LOW]),
                  atomicLoad(&frameFlags[frameFlagsOffset + FRAME_START_HIGH]));
}

fn getWindowEnd() -> vec2<u32> {
  return vec2<u32>(atomicLoad(&frameFlags[frameFlagsOffset + FRAME_END_LOW]),
                  atomicLoad(&frameFlags[frameFlagsOffset + FRAME_END_HIGH]));
}

fn isReset() -> bool {
  return atomicLoad(&frameFlags[frameFlagsOffset + FRAME_RESET]) == 1u;
}
`,W=`
const FLOAT_SUMMARY_WORD_COUNT: u32 = 7u;
const UNCHANGED_GROUP: u32 = 0xffffffffu;

fn hasExpiredRows(summaryBase: u32, start: vec2<u32>) -> bool {
  let earliest = vec2<u32>(summaryWords[summaryBase + 5u], summaryWords[summaryBase + 6u]);
  return summaryWords[summaryBase] != 0u && timeWordsCompare(earliest, start) < 0i;
}
`,G=`
struct FloatExtrema {
  count: u32,
  minimum: u32,
  maximum: u32,
  earliest: vec2<u32>,
}

fn includeObservation(extrema: ptr<function, FloatExtrema>, time: vec2<u32>, bits: u32) {
  let isFirst = (*extrema).count == 0u;
  if (isFirst || getOrderedKeyFromBits(bits) < getOrderedKeyFromBits((*extrema).minimum)) {
    (*extrema).minimum = bits;
  }
  if (isFirst || getOrderedKeyFromBits(bits) > getOrderedKeyFromBits((*extrema).maximum)) {
    (*extrema).maximum = bits;
  }
  if (isFirst || timeWordsCompare(time, (*extrema).earliest) < 0i) {
    (*extrema).earliest = time;
  }
  (*extrema).count++;
}
`;function K(e,t,n,i){let{groupCount:o,batchRowCapacity:s,residentRowCapacity:l,state:u,output:d}=n,f=L(e,t,o),p=o*7;c(e.device,t,`float trial summary`,p*Uint32Array.BYTES_PER_ELEMENT,`reduce groupCount`);let m=a(e,`${t}-frame`,`uint32`,V),h=a(e,`${t}-trial`,`uint32`,p),g=_(`frameFlags`,m,`atomic`),x=[_(`timestamps`,n.timestamps),_(`batchRowCounts`,n.batchRowCounts),{..._(`inputValues`,n.values),type:`u32`},...n.mask?[_(`batchMask`,n.mask)]:[]],S=n.mask?`if (batchMask[batchMaskOffset + batchIndex] == 0u) { continue; }`:``,C=N+H+r,w=C+U+W+I+y,T={operation:`GPUStreamingWindowAggregation`,variant:`float32`,invocationCount:o,workgroupSize:f,constants:{BATCH_ROW_CAPACITY:s,RESIDENT_ROW_CAPACITY:l}},E={operation:`GPUStreamingWindowAggregation`,variant:`float32`,invocationCount:1,workgroupSize:2};return[v(e,{...E,id:`${t}-prepare`,bindings:[_(`parameters`,n.parameters),_(`windowState`,u.window),g],declarations:C+P,body:`${R}
atomicStore(&frameFlags[frameFlagsOffset + SUM_OVERFLOW], 0u);
atomicStore(&frameFlags[frameFlagsOffset + INVALID_COUNT], 0u);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_START_LOW], start.x);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_START_HIGH], start.y);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_END_LOW], end.x);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_END_HIGH], end.y);
atomicStore(&frameFlags[frameFlagsOffset + FRAME_RESET], resetWord);
`}),v(e,{...T,id:`${t}-preflight`,bindings:[...x,_(`residentWords`,u.rows),_(`summaryWords`,u.summary),_(`trialSummary`,h,`read_write`),g],declarations:w+b+O+G,body:`
if (atomicLoad(&frameFlags[frameFlagsOffset + WINDOW_VALIDITY]) == 0u) { return; }
let batchCount = batchRowCounts[batchRowCountsOffset + index];
if (batchCount > BATCH_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
  return;
}

let start = getWindowStart();
let end = getWindowEnd();
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
let trialBase = trialSummaryOffset + index * FLOAT_SUMMARY_WORD_COUNT;
let reset = isReset();
if (!reset && batchCount == 0u && !hasExpiredRows(summaryBase, start)) {
  trialSummary[trialBase] = UNCHANGED_GROUP;
  return;
}

var extrema: FloatExtrema;
var sum: WindowAccumulator;
var sumOfSquares: WindowAccumulator;
if (!reset) {
  let previousCount = summaryWords[summaryBase];
  // contract-allow: single-invocation each group has at most 256 committed resident slots.
  for (var slot = 0u; slot < previousCount; slot++) {
    let rowBase = residentBase + slot * 3u;
    let time = getRetainedTime(rowBase);
    if (timeWordsCompare(time, start) < 0i) { continue; }
    let bits = residentWords[rowBase + 2u];
    includeObservation(&extrema, time, bits);
    accumulateObservation(&sum, &sumOfSquares, bits);
  }
}

var excludedCount = 0u;
// contract-allow: single-invocation each group has at most 256 checked batch slots.
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${S}
  let bits = inputValues[inputValuesOffset + batchIndex];
  if (!isFiniteValueBits(bits)) {
    excludedCount++;
    continue;
  }
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, end) > 0i) {
    atomicStore(&frameFlags[frameFlagsOffset + BATCH_INVALID], 1u);
    continue;
  }
  if (timeWordsCompare(time, start) < 0i) { continue; }
  if (extrema.count < RESIDENT_ROW_CAPACITY) {
    includeObservation(&extrema, time, bits);
    accumulateObservation(&sum, &sumOfSquares, bits);
  } else {
    // Continue validating the rest of the batch even though this group cannot commit.
    extrema.count++;
  }
}
if (excludedCount != 0u) {
  atomicAdd(&frameFlags[frameFlagsOffset + INVALID_COUNT], excludedCount);
}
if (extrema.count > RESIDENT_ROW_CAPACITY) {
  atomicStore(&frameFlags[frameFlagsOffset + RESIDENT_OVERFLOW], 1u);
  return;
}

let sumBits = roundWindowAccumulator(&sum);
let squareBits = roundWindowAccumulator(&sumOfSquares);
if (!isFiniteValueBits(sumBits) || !isFiniteValueBits(squareBits)) {
  atomicStore(&frameFlags[frameFlagsOffset + SUM_OVERFLOW], 1u);
  return;
}
trialSummary[trialBase] = extrema.count;
trialSummary[trialBase + 1u] = sumBits;
trialSummary[trialBase + 2u] = squareBits;
trialSummary[trialBase + 3u] = extrema.minimum;
trialSummary[trialBase + 4u] = extrema.maximum;
trialSummary[trialBase + 5u] = extrema.earliest.x;
trialSummary[trialBase + 6u] = extrema.earliest.y;
`}),v(e,{...T,id:`${t}-update`,bindings:[...x,_(`residentWords`,u.rows,`read_write`),_(`summaryWords`,u.summary,`read_write`),_(`trialSummary`,h),g],declarations:w,body:`
if (!canCommitFrame()) { return; }
let trialBase = trialSummaryOffset + index * FLOAT_SUMMARY_WORD_COUNT;
if (trialSummary[trialBase] == UNCHANGED_GROUP) { return; }

let start = getWindowStart();
let residentBase = residentWordsOffset + index * RESIDENT_ROW_CAPACITY * 3u;
let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
var writeSlot = 0u;
if (!isReset()) {
  let previousCount = summaryWords[summaryBase];
  if (hasExpiredRows(summaryBase, start)) {
    // contract-allow: single-invocation compact at most 256 committed resident slots per group.
    for (var slot = 0u; slot < previousCount; slot++) {
      let rowBase = residentBase + slot * 3u;
      let time = getRetainedTime(rowBase);
      if (timeWordsCompare(time, start) < 0i) { continue; }
      if (writeSlot != slot) {
        let writeBase = residentBase + writeSlot * 3u;
        residentWords[writeBase] = time.x;
        residentWords[writeBase + 1u] = time.y;
        residentWords[writeBase + 2u] = residentWords[rowBase + 2u];
      }
      writeSlot++;
    }
  } else {
    writeSlot = previousCount;
  }
}
let batchCount = batchRowCounts[batchRowCountsOffset + index];
// contract-allow: single-invocation append from at most 256 checked batch slots per group.
for (var slot = 0u; slot < batchCount; slot++) {
  let batchIndex = index * BATCH_ROW_CAPACITY + slot;
  ${S}
  let bits = inputValues[inputValuesOffset + batchIndex];
  if (!isFiniteValueBits(bits)) { continue; }
  let time = getBatchTime(batchIndex);
  if (timeWordsCompare(time, start) < 0i) { continue; }
  let writeBase = residentBase + writeSlot * 3u;
  residentWords[writeBase] = time.x;
  residentWords[writeBase + 1u] = time.y;
  residentWords[writeBase + 2u] = bits;
  writeSlot++;
}
// contract-allow: single-invocation copy the fixed seven summary words for this group.
for (var word = 0u; word < FLOAT_SUMMARY_WORD_COUNT; word++) {
  summaryWords[summaryBase + word] = trialSummary[trialBase + word];
}
`}),v(e,{...E,id:`${t}-commit-window`,bindings:[_(`windowState`,u.window,`read_write`),g,_(`statusComplete`,i.complete,`read_write`),_(`statusCandidateOverflow`,i.candidateOverflow,`read_write`),_(`statusValidity`,i.validity,`read_write`),_(`statusSumOverflow`,i.sumOverflow,`read_write`),_(`statusInvalidCount`,i.invalidCount,`read_write`)],declarations:C+U,body:`
let complete = canCommitFrame();${z}
statusComplete[statusCompleteOffset] = u32(complete);
statusCandidateOverflow[statusCandidateOverflowOffset] = u32(hasResidentOverflow());
statusValidity[statusValidityOffset] = u32(isFrameInputValid());
statusSumOverflow[statusSumOverflowOffset] = atomicLoad(&frameFlags[frameFlagsOffset + SUM_OVERFLOW]);
statusInvalidCount[statusInvalidCountOffset] = atomicLoad(&frameFlags[frameFlagsOffset + INVALID_COUNT]);
`}),v(e,{operation:T.operation,variant:T.variant,invocationCount:o,workgroupSize:f,id:`${t}-publish`,bindings:[_(`windowState`,u.window),_(`summaryWords`,u.summary),_(`groupCountOut`,d.count,`read_write`),{..._(`groupSumOut`,d.sum,`read_write`),type:`u32`},{..._(`groupSumOfSquaresOut`,d.sumOfSquares,`read_write`),type:`u32`},{..._(`groupMinimumOut`,d.minimum,`read_write`),type:`u32`},{..._(`groupMaximumOut`,d.maximum,`read_write`),type:`u32`},_(`groupValidityOut`,d.validity,`read_write`)],declarations:r+W,body:`
var count = 0u;
var sumBits = 0u;
var squareBits = 0u;
var minimumBits = 0u;
var maximumBits = 0u;
if (windowState[windowStateOffset + 4u] == 1u) {
  let summaryBase = summaryWordsOffset + index * FLOAT_SUMMARY_WORD_COUNT;
  count = summaryWords[summaryBase];
  sumBits = summaryWords[summaryBase + 1u];
  squareBits = summaryWords[summaryBase + 2u];
  minimumBits = summaryWords[summaryBase + 3u];
  maximumBits = summaryWords[summaryBase + 4u];
}
groupCountOut[groupCountOutOffset + index] = count;
groupSumOut[groupSumOutOffset + index] = sumBits;
groupSumOfSquaresOut[groupSumOfSquaresOutOffset + index] = squareBits;
groupMinimumOut[groupMinimumOutOffset + index] = minimumBits;
groupMaximumOut[groupMaximumOutOffset + index] = maximumBits;
groupValidityOut[groupValidityOutOffset + index] = u32(count != 0u);
`})]}var q=65536,te=256,ne=256,re=8,J=[`complete`,`candidateOverflow`,`validity`],ie=[...J,`sumOverflow`,`invalidCount`],ae=class{id;props;views;floatStatus;constructor(t){let n=o(t,[`id`,`groupCount`,`batchRowCapacity`,`residentRowCapacity`,`temporalContext`,`timestamps`,`values`,`batchRowCounts`,`mask`,`parameters`,`state`,`output`]),r=n.id??`streaming-window-aggregation`;this.id=r,d(r,`groupCount`,n.groupCount,1,q),d(r,`batchRowCapacity`,n.batchRowCapacity,1,te),d(r,`residentRowCapacity`,n.residentRowCapacity,1,ne),e(r,typeof n.temporalContext==`object`&&n.temporalContext!==null,`temporalContext must describe Int64 times`);let a=o(n.temporalContext,[`encoding`,`unit`,`epoch`,`timeZone`,`axis`]),c=a.axis,u=c?.kind,m=u===`regular`&&`step`in c?c.step:void 0,g=Object.freeze({...a,axis:Object.freeze(u===`regular`?{kind:u,step:typeof m==`object`&&m?o(m,[`calendarUnit`,`interval`]):m}:{kind:u})});i(r,g,{encodings:[`int64-words`]}),e(r,typeof n.state==`object`&&n.state!==null,`state must supply persistent rows, summary and window`),e(r,typeof n.output==`object`&&n.output!==null,`output must supply the statistics and status views`);let _=o(n.state,[`rows`,`summary`,`window`]),v=o(n.output,[`count`,`sum`,`sumOfSquares`,`minimum`,`maximum`,`validity`,`status`]),y=n.values?.format===`float32`;e(r,typeof v.status==`object`&&v.status!==null,y?`output.status must supply complete, candidateOverflow, validity, sumOverflow and invalidCount`:`output.status must supply complete, candidateOverflow and validity`);let b={id:r,contributor:`GPUStreamingWindowAggregation`},x=y?s(b,v.status,ie):void 0,S=x??s(b,v.status,J);this.floatStatus=x,this.props=Object.freeze({...n,temporalContext:g,state:_,output:Object.freeze({...v,status:S})});let{groupCount:C,batchRowCapacity:w,residentRowCapacity:T}=n,E=C*w,D=y?`float32`:`sint32`,O=y?`float32`:`uint32x3`,k=y?7:11,A=[[`timestamps`,n.timestamps,`uint32x2`,E],[`values`,n.values,D,E],[`batchRowCounts`,n.batchRowCounts,`uint32`,C],[`parameters`,n.parameters,`uint32`,5],[`state.rows`,_.rows,`uint32x3`,C*T],[`state.summary`,_.summary,`uint32`,C*k],[`state.window`,_.window,`uint32`,5],[`output.count`,v.count,`uint32`,C],[`output.sum`,v.sum,O,C],[`output.sumOfSquares`,v.sumOfSquares,O,C],[`output.minimum`,v.minimum,D,C],[`output.maximum`,v.maximum,D,C],[`output.validity`,v.validity,`uint32`,C],[`output.status.complete`,S.complete,`uint32`,1],[`output.status.candidateOverflow`,S.candidateOverflow,`uint32`,1],[`output.status.validity`,S.validity,`uint32`,1],...x?[[`output.status.sumOverflow`,x.sumOverflow,`uint32`,1],[`output.status.invalidCount`,x.invalidCount,`uint32`,1]]:[]];for(let[t,n,i,a]of A)f(n,[i],b,t),l(r,t,n,a),t.startsWith(`state.`)&&e(r,!n.buffer.transient,`${t} must use a persistent buffer`);n.mask!==void 0&&(f(n.mask,[`uint32`],b,`mask`),l(r,`mask`,n.mask,E));let j={timestamps:n.timestamps,values:n.values,batchRowCounts:n.batchRowCounts,parameters:n.parameters,...n.mask?{mask:n.mask}:{}},M={"state.rows":_.rows,"state.summary":_.summary,"state.window":_.window},N=Object.fromEntries(A.filter(([e])=>e.startsWith(`output.`)).map(([e,t])=>[e,t])),P={...M,...N};p(r,P,j),p(r,N,M),h(r,P),this.views={...j,...P}}getCommandNodes(e){return u(this.id,`storage bindings`,re,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),m(e,this.id,this.views),this.floatStatus?K(e,this.id,this.props,this.floatStatus):B(e,this.id,this.props)}},Y=8,X=12,Z=24,oe=Z,Q=[.08,.42,.94,.92],$=[.08,.23,.94,.35],se=w({parameters:E,caption:`Synthetic sensor readings in two batches. Blue bars count rows inside the marked window for each sensor group. The lower strip shows arrivals by hour.`,createInputs(){let e=new Uint32Array(Y),t=new Uint32Array(Z);return{batches:[0,X].map(n=>{let r=new BigInt64Array(96),i=new Int32Array(96),a=new Uint32Array(Y);for(let o=0;o<Y;o++)for(let s=n;s<n+X;s++){if((s*(o+1)+o)%7<1+Math.abs(s-3*o)/6)continue;let n=o*X+a[o]++;r[n]=BigInt(s)*3600n,i[n]=(s*19+o*11)%41-20,e[o]++,t[s]++}return{times:r,values:i,counts:a}}),groupTotals:e,hourlyTotals:t}},build(e,{batches:n,groupTotals:r,hourlyTotals:i}){let a=e.allocate(`count`,`uint32`,Y),o={rows:e.allocate(`state-rows`,`uint32x3`,192).view,summary:e.allocate(`state-summary`,`uint32`,Y*11).view,window:e.allocate(`state-window`,`uint32`,5).view},s={count:a.view,sum:e.allocate(`sum`,`uint32x3`,Y).view,sumOfSquares:e.allocate(`sum-of-squares`,`uint32x3`,Y).view,minimum:e.allocate(`minimum`,`sint32`,Y).view,maximum:e.allocate(`maximum`,`sint32`,Y).view,validity:e.allocate(`validity`,`uint32`,Y).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,candidateOverflow:e.allocate(`candidate-overflow`,`uint32`,1).view,validity:e.allocate(`status-validity`,`uint32`,1).view}},c=n.map((n,r)=>{let i=`streaming-window-${r}`,a=e.upload(`${i}-counts`,`uint32`,n.counts),c=e.allocate(`${i}-parameters`,`uint32`,5);return e.graph.add(new ae({id:i,groupCount:Y,batchRowCapacity:X,residentRowCapacity:oe,temporalContext:{encoding:`int64-words`,unit:`second`,epoch:`unix`,axis:{kind:`irregular`}},timestamps:e.upload(`${i}-timestamps`,`uint32x2`,t(n.times)).view,values:e.upload(`${i}-values`,`sint32`,n.values).view,batchRowCounts:a.view,parameters:c.view,state:o,output:s})),{batchRowCounts:a,window:c}});return{outputs:{count:a,groupTotals:e.upload(`group-totals`,`uint32`,r),hourlyTotals:e.upload(`hourly-totals`,`uint32`,i)},update({start:e,end:t}){let r=BigInt(t)*3600n,i=n[1];c[1].batchRowCounts.write(Uint32Array.from(i.counts,(e,t)=>{let n=t*X,a=i.times.subarray(n,n+e).findIndex(e=>e>r);return a<0?e:a})),c[0].window.write(A({start:0n,end:BigInt(11)*3600n,reset:!0})),c[1].window.write(A({start:BigInt(e)*3600n,end:r}))}}},interaction:T(E,{kind:`window`,hint:`move window edges`,x:`end`,y:`start`,decorate:({start:e,end:t},n,{world:r})=>{let i=e=>($[0]+($[2]-$[0])*e/Z)*r.width;return{glyphs:[{shape:`box`,minimum:[i(e),$[1]],maximum:[i(t+1),$[3]]}],readout:`start ${e} h · end ${t} h`}}}),draw:({outputs:e})=>[{layer:`chart`,kind:`bars`,context:!0,values:e.hourlyTotals,ramp:`sequential`,range:[0,Y],rectangle:$},{layer:`chart`,kind:`bars`,context:!0,values:e.groupTotals,ramp:`sequential`,range:[0,Z],rectangle:Q},{layer:`chart`,kind:`bars`,values:e.count,range:[0,Z],rectangle:Q,color:[.2,.55,.9,1]}]});export{se as default};