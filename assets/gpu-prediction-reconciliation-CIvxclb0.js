import{b as e,s as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{D as a,N as o,O as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as m,n as h,r as g,t as _}from"./gpu-feature-conflation-hQhXmmQ7.js";import{t as v}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{s as y}from"./spatial-join-geometry-C5G58gRF.js";import{s as ee,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as x,u as te}from"./wgsl-common-BKrfDSni.js";import{r as S,t as C}from"./analysis-validation-error-CvcPbFHS.js";import{a as ne,c as w,i as re,l as T,o as E,s as ie}from"./feature-conflation-types-zt-FtY8P.js";import{t as ae}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as D}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as O}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as k}from"./gpu-point-in-polygon-join-NiSydjPG.js";var A=`GPUPredictionReconciliation`,oe=16384,j=ie,M=j+1,N=M+1,P=4*w,F=2**60,I=2**40,L=2**-40;function R(e={}){let t=A,n=e.maximumUnshiftedDistance??.05,r=e.maximumUnreshapedDistance??.1;f(t,`maximumUnshiftedDistance`,n,0,P),f(t,`maximumUnreshapedDistance`,r,0,P);let i=new Float32Array(N);try{i.set(T(e.conflation))}catch(e){throw!(e instanceof C)||e.id!==`GPUFeatureConflation`?e:new C(t,`conflation.${e.message.slice(E.length+1)}`,{code:e.code,path:`conflation.${e.path}`,received:e.received,expected:e.expected})}return i[j]=n,i[M]=r,i}var z=Object.freeze({missing:1,extra:2,shifted:4,reshaped:8}),B=4294967295,V=[`complete`,`candidateOverflow`,`overflow`,`invalidCount`,`unresolvedCount`,`iterationLimitReached`,`converged`],se=`
const NO_ROW: u32 = ${B}u;
const MISSING: u32 = ${z.missing}u;
const EXTRA: u32 = ${z.extra}u;
const SHIFTED: u32 = ${z.shifted}u;
const RESHAPED: u32 = ${z.reshaped}u;
const RECORD_WORDS: u32 = 8u;
const COUNT_WORDS: u32 = 5u;
const GLOBAL_VALID: u32 = 0u;
const ZONES_VALID: u32 = 1u;
const INPUT_INCOMPLETE: u32 = 2u;
const NAN_BITS: u32 = 0x7fc00000u;
`;function ce(e){return`
const PREDICTION_LIVE_COUNT: u32 = 3u;
fn isInactivePrediction(row: u32) -> bool {
  return row < ${e}u && row >= control[controlOffset + PREDICTION_LIVE_COUNT];
}
`}var le=`
fn shiftThreshold() -> f32 { return parameters[parametersOffset + ${j}u]; }
fn shapeThreshold() -> f32 { return parameters[parametersOffset + ${M}u]; }
`,ue=`
${x}
${le}
fn validChangeThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 &&
    value <= ${b(Math.fround(P))};
}
`,de=`
fn writeResultWords(row: u32, opposite: u32, flags: u32, zone: u32, metrics: vec3u, deviation: vec2u) {
  let address = recordsOffset + row * RECORD_WORDS;
  records[address] = opposite;
  records[address + 1u] = flags;
  records[address + 2u] = zone;
  records[address + 3u] = metrics.x;
  records[address + 4u] = metrics.y;
  records[address + 5u] = metrics.z;
  records[address + 6u] = deviation.x;
  records[address + 7u] = deviation.y;
}
fn writeResult(row: u32, opposite: u32, flags: u32, zone: u32, metrics: vec3f, deviation: vec2f) {
  writeResultWords(row, opposite, flags, zone, bitcast<vec3u>(metrics), bitcast<vec2u>(deviation));
}
fn footprintMetrics(pair: u32, predictionRow: u32, referenceRow: u32, nan: f32) -> vec3f {
  let address = scoresOffset + pair * 3u;
  let quality = clamp(scores[address], 0.0, 1.0);
  let relativeArea = scores[address + 1u];
  // With r = smaller/larger and J = intersection/union, solve
  // intersection/larger = J * (1 + r) / (1 + J). Divide J by r first for the smaller footprint.
  let scale = (1.0 + relativeArea) / (1.0 + quality);
  let larger = clamp(quality * scale, 0.0, 1.0);
  var smaller = nan;
  if (bitcast<u32>(relativeArea) >= 0x00800000u) {
    smaller = clamp((quality / relativeArea) * scale, 0.0, 1.0);
  }
  let referenceIsLarger = areas[areasOffset + referenceRow] >= areas[areasOffset + predictionRow];
  return vec3f(select(smaller, larger, referenceIsLarger), select(larger, smaller, referenceIsLarger), quality);
}
`;function fe(e){return`
  ${e?`if (isInactivePrediction(index)) {
    writeResultWords(index, NO_ROW, NO_ROW, NO_ROW, vec3u(NAN_BITS), vec2u(NAN_BITS));
    return;
  }
  `:``}let nan = bitcast<f32>(NAN_BITS | (index & 0u));
  if (control[controlOffset + GLOBAL_VALID] == 0u) {
    writeResult(index, NO_ROW, NO_ROW, NO_ROW, vec3f(nan), vec2f(nan));
    return;
  }
  let isPrediction = index < PREDICTION_COUNT;
  let pair = pairRows[pairRowsOffset + index * 2u];
  let opposite = pairRows[pairRowsOffset + index * 2u + 1u];
  if (pair == NO_ROW) {
    let metrics = select(vec3f(0.0, nan, 0.0), vec3f(nan, 0.0, 0.0), isPrediction);
    writeResult(index, NO_ROW, select(MISSING, EXTRA, isPrediction), zoneForRow(index), metrics, vec2f(nan));
    return;
  }
  let address = pairDistancesOffset + pair * 4u;
  let deviation = vec2f(pairDistances[address + 1u], pairDistances[address + 3u]);
  let flags = select(0u, SHIFTED, deviation.x > shiftThreshold()) |
    select(0u, RESHAPED, deviation.y > shapeThreshold());
  let predictionRow = select(opposite, index, isPrediction);
  let referenceRow = select(index, PREDICTION_COUNT + opposite, isPrediction);
  writeResult(index, opposite, flags, zoneForRow(referenceRow),
    footprintMetrics(pair, predictionRow, referenceRow, nan), deviation);
`}var pe=`
fn writeKeys(address: u32, bucket: u32, event: u32, flags: u32) {
  let firstKey = bucket * COUNT_WORDS;
  keys[address] = firstKey + event;
  keys[address + 1u] = select(NO_ROW, firstKey + 3u, (flags & SHIFTED) != 0u);
  keys[address + 2u] = select(NO_ROW, firstKey + 4u, (flags & RESHAPED) != 0u);
}
fn clearKeys(address: u32) {
  keys[address] = NO_ROW;
  keys[address + 1u] = NO_ROW;
  keys[address + 2u] = NO_ROW;
}
`,me=`
fn ratio(numerator: u32, denominator: u32, nan: f32) -> f32 {
  if (denominator == 0u) { return nan; }
  return f32(numerator) / f32(denominator);
}
`;function he(e){let t=`control[controlOffset + GLOBAL_VALID]`,n=e?`select(${t}, 0u, isInactivePrediction(index))`:t,r=t=>{let n=`records[address + ${t}u]`;return e?n:`bitcast<f32>(${n})`};return`
  let address = recordsOffset + (ROW_BASE + index) * RECORD_WORDS;
  matchRows[matchRowsOffset + index] = records[address];
  changeFlags[changeFlagsOffset + index] = records[address + 1u];
  zoneRows[zoneRowsOffset + index] = records[address + 2u];
  metrics[metricsOffset + index * 3u] = ${r(3)};
  metrics[metricsOffset + index * 3u + 1u] = ${r(4)};
  metrics[metricsOffset + index * 3u + 2u] = ${r(5)};
  distances[distancesOffset + index * 2u] = ${r(6)};
  distances[distancesOffset + index * 2u + 1u] = ${r(7)};
  validity[validityOffset + index] = ${n};
`}function ge(e){return`
  let address = countTableOffset + (BUCKET_BASE + index) * COUNT_WORDS;
  let matched = countTable[address];
  let missing = countTable[address + 1u];
  let extra = countTable[address + 2u];
  counts[countsOffset + index * 3u] = matched;
  counts[countsOffset + index * 3u + 1u] = missing;
  counts[countsOffset + index * 3u + 2u] = extra;
  changeCounts[changeCountsOffset + index * 2u] = countTable[address + 3u];
  changeCounts[changeCountsOffset + index * 2u + 1u] = countTable[address + 4u];
  let nan = bitcast<f32>(NAN_BITS | (index & 0u));
  metrics[metricsOffset + index * 3u] = ratio(matched, matched + missing, nan);
  metrics[metricsOffset + index * 3u + 1u] = ratio(matched, matched + extra, nan);
  metrics[metricsOffset + index * 3u + 2u] = ratio(matched, matched + missing + extra, nan);
  validity[validityOffset + index] = control[controlOffset + ${e?`ZONES_VALID`:`GLOBAL_VALID`}];
`}var H=`
const BAD_ZONE_LAYOUT: u32 = 0u;
const UNCERTIFIED_ZONES: u32 = 1u;
`,U=`
${x}
${D}
struct LocalCoordinate {
  value: f32,
  exact: bool,
}
const MAXIMUM_LOCAL_COORDINATE: f32 = 1e20;
// An inactive centroid is outside every admitted zone bound, even under finite-math rules.
const INACTIVE_ZONE_QUERY: f32 = 2.0 * MAXIMUM_LOCAL_COORDINATE;

// The shared rounding-error routine deliberately declines corrections below this scale.
fn supportedLocalOperand(value: f32) -> bool {
  return isFiniteValue(value) &&
    ((bitcast<u32>(value) & 0x7fffffffu) == 0u ||
      (abs(value) >= 9.860761315262648e-32 && abs(value) <= MAXIMUM_LOCAL_COORDINATE));
}
fn translateCoordinate(high: f32, low: f32, origin: f32) -> LocalCoordinate {
  let shiftedHigh = high - origin;
  let shifted = shiftedHigh + low;
  if (!(supportedLocalOperand(high) && supportedLocalOperand(low) &&
      supportedLocalOperand(origin) && supportedLocalOperand(shiftedHigh) &&
      supportedLocalOperand(shifted))) {
    return LocalCoordinate(0.0, false);
  }
  let firstError = getAdditionRoundingError(high, -origin, shiftedHigh);
  let secondError = getAdditionRoundingError(shiftedHigh, low, shifted);
  return LocalCoordinate(shifted, firstError == -secondError);
}
`,W=`
${O}
${D}
const MINIMUM_NORMAL: f32 = 1.175494351e-38;
const MINIMUM_ROUNDING_OPERAND: f32 = 9.860761315262648e-32;

fn around(value: f32) -> vec2f {
  if (abs(value) < MINIMUM_NORMAL) { return vec2f(-MINIMUM_NORMAL, MINIMUM_NORMAL); }
  let bits = bitcast<u32>(value);
  let smallerMagnitude = bitcast<f32>(bits - 1u);
  let largerMagnitude = bitcast<f32>(bits + 1u);
  let inner = select(0.0, smallerMagnitude, abs(smallerMagnitude) >= MINIMUM_NORMAL);
  return select(vec2f(largerMagnitude, inner), vec2f(inner, largerMagnitude), value > 0.0);
}
fn addPoints(first: f32, second: f32) -> vec2f {
  if (first == 0.0) { return vec2f(second); }
  if (second == 0.0) { return vec2f(first); }
  let sum = first + second;
  if (min(abs(first), abs(second)) >= MINIMUM_ROUNDING_OPERAND &&
      getAdditionRoundingError(first, second, sum) == 0.0) {
    return vec2f(sum);
  }
  return around(sum);
}
fn addIntervals(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(addPoints(first.x, second.x).x, addPoints(first.y, second.y).y);
}
fn negateInterval(value: vec2f) -> vec2f {
  return -value.yx;
}
fn splitWord(value: f32) -> vec2f {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude > 0u && magnitude < 0x00800000u) {
    return select(vec2f(-MINIMUM_NORMAL, 0.0), vec2f(0.0, MINIMUM_NORMAL),
      (bitcast<u32>(value) >> 31u) == 0u);
  }
  return vec2f(value);
}
fn multiplyPoints(first: f32, second: f32) -> vec2f {
  if (first == 0.0 || second == 0.0) { return vec2f(0.0); }
  let product = first * second;
  if (abs(product) >= MINIMUM_NORMAL) {
    let firstSignificand = (bitcast<u32>(first) & 0x7fffffu) | 0x800000u;
    let secondSignificand = (bitcast<u32>(second) & 0x7fffffu) | 0x800000u;
    let words = multiply24(firstSignificand, secondSignificand);
    let highest = 64u - countLeadingZeros(words.y);
    let lowest = select(countTrailingZeros(words.x), 32u + countTrailingZeros(words.y), words.x == 0u);
    if (highest - lowest <= 24u) { return vec2f(product); }
  }
  return around(product);
}
fn multiplyIntervals(first: vec2f, second: vec2f) -> vec2f {
  if (first.x == first.y && second.x == second.y) { return multiplyPoints(first.x, second.x); }
  var enclosure = vec2f(1e37, -1e37);
  // Four endpoint products enclose the product of two real intervals.
  for (var corner = 0u; corner < 4u; corner++) {
    let bounds = multiplyPoints(first[corner & 1u], second[corner >> 1u]);
    enclosure = vec2f(min(enclosure.x, bounds.x), max(enclosure.y, bounds.y));
  }
  return enclosure;
}
fn subtractProducts(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> vec2f {
  return addIntervals(multiplyIntervals(first, second), negateInterval(multiplyIntervals(third, fourth)));
}
fn affineCoefficient(word: u32) -> vec2f {
  let base = rasterParametersOffset + word;
  return addIntervals(splitWord(rasterParameters[base]),
    addIntervals(splitWord(rasterParameters[base + 6u]), splitWord(rasterParameters[base + 12u])));
}
fn affineWordsValid() -> bool {
  for (var word = 0u; word < 18u; word++) {
    let value = rasterParameters[rasterParametersOffset + word];
    let axis = word % 6u >= 2u;
    let maximum = select(${b(F)},
      ${b(I)}, axis);
    if (!isFiniteBits(value) || abs(value) > maximum ||
        (axis && word < 6u && value != 0.0 && abs(value) < ${b(L)})) {
      return false;
    }
  }
  return true;
}
fn rasterCell(numerator: vec2f, positiveDeterminant: vec2f, size: u32) -> i32 {
  // Find the first edge strictly after the centroid. At most 25 comparisons, including the
  // final edge, because each raster axis is capped at 2^24 cells.
  var lower = 0u;
  var upper = size + 1u;
  for (var step = 0u; step < 25u && lower < upper; step++) {
    let middle = lower + (upper - lower) / 2u;
    let edge = addPoints(f32(middle), -CELL_SHIFT);
    let product = multiplyIntervals(edge, positiveDeterminant);
    if (numerator.x >= product.y) {
      lower = middle + 1u;
    } else if (numerator.y < product.x) {
      upper = middle;
    } else {
      return -2;
    }
  }
  if (lower == 0u || lower > size) { return -1; }
  return i32(lower - 1u);
}
`;function G(e){return`
  rawZones[rawZonesOffset + index] = NO_ROW;
  if (${e?`isInactivePrediction(index) || `:``}control[controlOffset + GLOBAL_VALID] == 0u ||
      atomicLoad(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT]) != 0u) { return; }
  let address = centersOffset + index * 4u;
  let differenceX = addIntervals(addIntervals(splitWord(centers[address]),
    negateInterval(affineCoefficient(0u))), splitWord(centers[address + 2u]));
  let differenceY = addIntervals(addIntervals(splitWord(centers[address + 1u]),
    negateInterval(affineCoefficient(1u))), splitWord(centers[address + 3u]));
  let columnX = affineCoefficient(2u);
  let rowX = affineCoefficient(3u);
  let columnY = affineCoefficient(4u);
  let rowY = affineCoefficient(5u);
  let determinant = subtractProducts(columnX, rowY, rowX, columnY);
  let columnNumerator = subtractProducts(differenceX, rowY, rowX, differenceY);
  let rowNumerator = subtractProducts(columnX, differenceY, differenceX, columnY);
  let negative = determinant.y < 0.0;
  let positiveDeterminant = select(determinant, negateInterval(determinant), negative);
  let column = rasterCell(select(columnNumerator, negateInterval(columnNumerator), negative),
    positiveDeterminant, WIDTH);
  let row = rasterCell(select(rowNumerator, negateInterval(rowNumerator), negative),
    positiveDeterminant, HEIGHT);
  if (column == -1 || row == -1) { return; }
  if (column == -2 || row == -2) {
    atomicAdd(&zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES], 1u);
    return;
  }
  let cell = u32(row) * WIDTH + u32(column);
  let zone = labels[labelsOffset + cell];
  if (zone < ZONE_COUNT && zone != NO_DATA && cellIsValid(cell)) {
    rawZones[rawZonesOffset + index] = zone;
  }
`}function K(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function q(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function _e(e,{id:t,zones:r,spatialContext:i,centers:a,control:o,predictionCapacity:s}){let c=[],l=(n,r)=>c.push(ee(e,{id:`${t}-${n}`,operation:A,variant:n,...r})),u=a?.length??0,d=n(e,`${t}-zone-issues`,`uint32`,2),f=a?n(e,`${t}-raw-zone-rows`,`uint32`,u):void 0,p,m,h=se+H,g=s===void 0?``:ce(s);if(l(`initialize-zone-issues`,{invocationCount:2,bindings:[q(`zoneIssues`,d)],body:`zoneIssues[zoneIssuesOffset + index] = 0u;`}),r.kind===`raster`){let{grid:e,band:t,zoneCount:n}=r,i=K(`rasterParameters`,r.parameters,`f32`),c=h+`
const WIDTH: u32 = ${e.width}u;
const HEIGHT: u32 = ${e.height}u;
const ZONE_COUNT: u32 = ${n}u;
const CELL_SHIFT: f32 = ${e.pixelInterpretation===`point`?`0.5`:`0.0`};
const NO_DATA: u32 = ${t.noDataValue??4294967295}u;
${W}`;l(`check-raster-affine`,{invocationCount:1,bindings:[i,q(`zoneIssues`,d)],declarations:c,body:`if (!affineWordsValid()) {
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] = 1u;
    return;
  }
  let determinant = subtractProducts(
    affineCoefficient(2u), affineCoefficient(5u),
    affineCoefficient(3u), affineCoefficient(4u));
  if (determinant.x <= 0.0 && determinant.y >= 0.0) {
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] = 1u;
  }`}),a&&f&&l(`assign-raster-zones`,{invocationCount:u,bindings:[K(`centers`,a,`f32`),K(`control`,o),i,K(`labels`,t.storage.values),...t.validity?[K(`cellValidity`,t.validity)]:[],q(`rawZones`,f),q(`zoneIssues`,d,`atomic<u32>`)],declarations:c+g+`
fn cellIsValid(cell: u32) -> bool {
  return ${t.validity?`cellValidity[cellValidityOffset + cell] != 0u`:`true`};
}`,body:G(s!==void 0)})}else{let{geometry:s}=r;for(let[e,t,n,r]of[[`feature`,s.featureOffsets,s.polygonOffsets.length-1,1],[`polygon`,s.polygonOffsets,s.ringOffsets.length-1,1],[`ring`,s.ringOffsets,s.positions.length,3]]){let i=t.length;l(`validate-zone-${e}-offsets`,{invocationCount:i,bindings:[K(`offsets`,t),q(`zoneIssues`,d,`atomic<u32>`)],declarations:h,body:`let value = offsets[offsetsOffset + index];
  var valid = value <= ${n}u;
  if (index == 0u) {
    valid = valid && value == 0u;
  } else {
    let previous = offsets[offsetsOffset + index - 1u];
    valid = valid && value >= previous && value - previous >= ${r}u;
  }
  if (index == ${i-1}u) { valid = valid && value == ${n}u; }
  if (!valid) { atomicOr(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT], 1u); }`})}let _=n(e,`${t}-zone-local-vertices`,`float32x2`,s.positions.length);if(s.positions.length>0&&l(`translate-zone-vertices`,{invocationCount:s.positions.length,bindings:[K(`vertices`,s.positions,`f32`),q(`localPositions`,_,`f32`),q(`zoneIssues`,d,`atomic<u32>`)],declarations:h+U,body:`let address = verticesOffset + index * 2u;
  let localX = translateCoordinate(vertices[address], 0.0, vertices[verticesOffset]);
  let localY = translateCoordinate(vertices[address + 1u], 0.0, vertices[verticesOffset + 1u]);
  localPositions[localPositionsOffset + index * 2u] = localX.value;
  localPositions[localPositionsOffset + index * 2u + 1u] = localY.value;
  if (!localX.exact || !localY.exact) {
    atomicOr(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT], 1u);
  }`}),a&&f&&s.positions.length>0){let v=n(e,`${t}-zone-local-centroids`,`float32x2`,u);l(`translate-zone-centroids`,{invocationCount:u,bindings:[K(`centers`,a,`f32`),K(`vertices`,s.positions,`f32`),K(`control`,o),q(`positions`,v,`f32`),q(`zoneIssues`,d,`atomic<u32>`)],declarations:h+g+U,body:`${g?`if (isInactivePrediction(index)) {
    positions[positionsOffset + index * 2u] = INACTIVE_ZONE_QUERY;
    positions[positionsOffset + index * 2u + 1u] = INACTIVE_ZONE_QUERY;
    return;
  }
  `:``}let address = centersOffset + index * 4u;
  let localX = translateCoordinate(centers[address], centers[address + 2u], vertices[verticesOffset]);
  let localY = translateCoordinate(centers[address + 1u], centers[address + 3u], vertices[verticesOffset + 1u]);
  positions[positionsOffset + index * 2u] = localX.value;
  positions[positionsOffset + index * 2u + 1u] = localY.value;
  if (control[controlOffset + GLOBAL_VALID] != 0u && (!localX.exact || !localY.exact)) {
    atomicAdd(&zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES], 1u);
  }`});let y=n(e,`${t}-safe-zone-offsets`,`uint32`,s.featureOffsets.length);l(`gate-zone-offsets`,{invocationCount:y.length,bindings:[K(`offsets`,s.featureOffsets),K(`control`,o),K(`zoneIssues`,d),q(`safeOffsets`,y)],declarations:h,body:`let usable = control[controlOffset + GLOBAL_VALID] != 0u &&
    zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] == 0u &&
    zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES] == 0u;
  safeOffsets[safeOffsetsOffset + index] = select(0u, offsets[offsetsOffset + index], usable);`}),p=n(e,`${t}-zone-overflow`,`uint32`,1),m=n(e,`${t}-zone-unresolved`,`uint32`,1),c.push(...new k({id:`${t}-polygon-zones`,spatialContext:i,points:{kind:`points`,positions:v},polygons:{...s,positions:_,featureOffsets:y},candidateCapacity:r.candidateCapacity,candidateTileCapacity:r.candidateCapacity,boundaryRule:`closed`,querySort:!1,edgeSlabs:!1,output:{pointFeatureRows:f,status:{overflow:p,uncertainCount:m}}}).getCommandNodes(e))}else f&&l(`clear-zone-rows`,{invocationCount:u,bindings:[q(`rawZones`,f)],declarations:h,body:`rawZones[rawZonesOffset + index] = NO_ROW;`})}return{nodes:c,rawZones:f,overflow:p,unresolved:m,issues:d}}function J(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function Y(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function X(e,t,r){let{id:i,props:a,predictionCount:o,referenceCount:s,zoneCount:c,maximumVerticesPerFeature:l}=t,{output:u,zones:d,candidateCapacity:f,predictionCount:p}=a,v=o+s,y=Math.max(1,v),b=[],x=(t,r)=>n(e,`${i}-${t}`,`uint32`,r),S=e=>x(e,1),C=(t,n)=>{b.push(ee(e,{id:`${i}-${t}`,operation:A,variant:t,...n}))},w=se+`
const PREDICTION_COUNT: u32 = ${o}u;
`,T=p?ce(o):``,E=x(`control`,p?4:3),D=a.prediction;if(p){C(`read-prediction-count`,{invocationCount:1,bindings:[J(`predictionCount`,p),Y(`control`,E)],declarations:w+T,body:`let count = predictionCount[predictionCountOffset];
  let countValid = count <= PREDICTION_COUNT;
  control[controlOffset + PREDICTION_LIVE_COUNT] = select(0u, count, countValid);
  control[controlOffset + INPUT_INCOMPLETE] = u32(!countValid);`});let e=x(`masked-prediction-offsets`,o+1);C(`mask-prediction-offsets`,{invocationCount:e.length,bindings:[J(`sourceOffsets`,D.featureOffsets),J(`control`,E),Y(`featureOffsets`,e)],declarations:T,body:`let liveCount = control[controlOffset + PREDICTION_LIVE_COUNT];
  featureOffsets[featureOffsetsOffset + index] = sourceOffsets[sourceOffsetsOffset + min(index, liveCount)];`}),D={...D,featureOffsets:e}}let O=(e,t)=>({matchRows:x(`${e}-matches`,t),componentRows:x(`${e}-components`,t),changeClasses:x(`${e}-classes`,t),validity:x(`${e}-validity`,t)}),k={leftRows:x(`candidate-prediction-rows`,f),rightRows:x(`candidate-reference-rows`,f),scores:n(e,`${i}-candidate-scores`,`float32x3`,f),distances:n(e,`${i}-candidate-distances`,`float32x4`,f),left:O(`prediction-conflation`,o),right:O(`reference-conflation`,s),status:Object.fromEntries(_.map(e=>[e,S(`conflation-${e}`)]))},oe=new h({id:`${i}-conflation`,left:D,right:a.reference,spatialContext:t.spatialContext,maximumIterations:t.maximumIterations,maximumVerticesPerFeature:l,parameters:e.createDataView(a.parameters.buffer,{format:`float32`,byteOffset:a.parameters.byteOffset,length:ie}),output:k}),j=p?e.createDataView(E.buffer,{format:`uint32`,byteOffset:E.byteOffset+3*Uint32Array.BYTES_PER_ELEMENT,length:1}):void 0;b.push(...g(e,oe,j));let M=x(`matched-pair-rows`,2*y);C(`initialize-pair-rows`,{invocationCount:y,bindings:[Y(`pairRows`,M)],declarations:w,body:`let address = pairRowsOffset + index * 2u;
  pairRows[address] = NO_ROW;
  pairRows[address + 1u] = NO_ROW;`}),o>0&&s>0&&C(`index-mutual-pairs`,{invocationCount:f,bindings:[J(`candidateCount`,k.status.count),J(`predictionRows`,k.leftRows),J(`referenceRows`,k.rightRows),J(`predictionMatches`,k.left.matchRows),J(`referenceMatches`,k.right.matchRows),Y(`pairRows`,M)],declarations:w,body:`if (index >= candidateCount[candidateCountOffset]) { return; }
  let predictionRow = predictionRows[predictionRowsOffset + index];
  let referenceRow = referenceRows[referenceRowsOffset + index];
  if (predictionMatches[predictionMatchesOffset + predictionRow] != referenceRow ||
      referenceMatches[referenceMatchesOffset + referenceRow] != predictionRow) { return; }
  // A retained candidate occurs once, and mutual-best pairs have disjoint endpoints.
  let predictionAddress = pairRowsOffset + predictionRow * 2u;
  let referenceAddress = pairRowsOffset + (PREDICTION_COUNT + referenceRow) * 2u;
  pairRows[predictionAddress] = index;
  pairRows[predictionAddress + 1u] = referenceRow;
  pairRows[referenceAddress] = index;
  pairRows[referenceAddress + 1u] = predictionRow;`});let N=n(e,`${i}-areas`,`float32`,y),P=d&&v>0?n(e,`${i}-centers`,`float32x4`,v):void 0;if(v>0){let t=Math.max(o,s),c=n(e,`${i}-prepared`,`float32`,t*r),u=n(e,`${i}-minima`,`float32x2`,t),d=n(e,`${i}-maxima`,`float32x2`,t);for(let[e,t,n]of[[`prediction`,o,0],[`reference`,s,o]]){if(t===0)continue;let{positions:i,featureOffsets:o,polygonOffsets:s,ringOffsets:f}=e===`prediction`?D:a.reference;C(`measure-${e}`,{invocationCount:t,bindings:[J(`positions`,i,`f32`),J(`featureOffsets`,o),J(`polygonOffsets`,s),J(`ringOffsets`,f),Y(`prepared`,c,`f32`),Y(`minima`,u,`f32`),Y(`maxima`,d,`f32`)],declarations:`const FEATURE_HEADER: u32 = 12u;
const FEATURE_STRIDE: u32 = ${r}u;
const EDGE_WORDS: u32 = 7u;
const POSITION_COUNT: u32 = ${i.length}u;
const POLYGON_OFFSET_COUNT: u32 = ${s.length}u;
const RING_OFFSET_COUNT: u32 = ${f.length}u;
const MAXIMUM_VERTICES: u32 = ${l}u;
const MAXIMUM_RINGS: u32 = ${Math.floor(l/3)}u;
${m}`,body:`prepareFeature(index);`}),C(`pack-measures-${e}`,{invocationCount:t,bindings:[J(`prepared`,c,`f32`),Y(`areas`,N,`f32`),...P?[Y(`centers`,P,`f32`)]:[]],body:`let record = preparedOffset + index * ${r}u;
  let row = ${n}u + index;
  var area = 0.0;
  var center = vec4f(0.0);
  if (prepared[record] > 0.0) {
    area = prepared[record + 1u];
    center = vec4f(prepared[record + 2u], prepared[record + 3u],
      prepared[record + 4u], prepared[record + 5u]);
  }
  areas[areasOffset + row] = area;
  ${P?`let address = centersOffset + row * 4u;
  centers[address] = center.x;
  centers[address + 1u] = center.y;
  centers[address + 2u] = center.z;
  centers[address + 3u] = center.w;`:``}`})}}p||C(`initialize-input-certificates`,{invocationCount:1,bindings:[Y(`control`,E)],declarations:w,body:`control[controlOffset + INPUT_INCOMPLETE] = 0u;`});for(let e of[`prediction`,`reference`]){let t=e===`prediction`?a.predictionStatus:a.referenceStatus;if(!t)continue;let n=[],r=[];for(let e of V){let i=t[e];if(!i)continue;r.push(J(e,i));let a=e===`complete`||e===`converged`?`1u`:`0u`;n.push(`${e}[${e}Offset] == ${a}`)}n.length!==0&&C(`check-${e}-certificates`,{invocationCount:1,bindings:[...r,Y(`control`,E)],declarations:w,body:`if (!(${n.join(` && `)})) {
    control[controlOffset + INPUT_INCOMPLETE] = 1u;
  }`})}let F=J(`parameters`,a.parameters,`f32`),I=k.status,L=p?`PREDICTION_COUNT - control[controlOffset + PREDICTION_LIVE_COUNT]`:`0u`;C(`certify-correspondence`,{invocationCount:1,bindings:[J(`conflationOverflow`,I.overflow),J(`conflationInvalid`,I.invalidCount),J(`conflationUnresolved`,I.unresolvedCount),F,Y(`control`,E)],declarations:w+T+ue+te+re,body:`let globalValid = conflationOverflow[conflationOverflowOffset] == 0u &&
    conflationInvalid[conflationInvalidOffset] == ${L} &&
    conflationUnresolved[conflationUnresolvedOffset] == 0u &&
    control[controlOffset + INPUT_INCOMPLETE] == 0u &&
    (${ne}) &&
    validChangeThreshold(shiftThreshold()) && validChangeThreshold(shapeThreshold());
  control[controlOffset + GLOBAL_VALID] = u32(globalValid);`});let R=d&&_e(e,{id:i,zones:d,spatialContext:t.spatialContext,centers:P,control:E,predictionCapacity:p?o:void 0});R&&b.push(...R.nodes);let z=R?.rawZones,B=R?.overflow,U=R?.unresolved,W=R?.issues;C(`certify-zoning`,{invocationCount:1,bindings:[Y(`control`,E),...W?[J(`zoneIssues`,W)]:[],...B?[J(`zoneOverflow`,B)]:[],...U?[J(`zoneUnresolved`,U)]:[]],declarations:w+H,body:`let zoneValid = control[controlOffset + GLOBAL_VALID] == 1u
    ${W?`&& zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT] == 0u
    && zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES] == 0u`:``}
    ${B?`&& zoneOverflow[zoneOverflowOffset] == 0u`:``}
    ${U?`&& zoneUnresolved[zoneUnresolvedOffset] == 0u`:``};
  control[controlOffset + ZONES_VALID] = u32(zoneValid);`});let G=x(`feature-results`,y*8);v>0&&C(`classify`,{invocationCount:v,bindings:[J(`pairRows`,M),F,J(`areas`,N,`f32`),J(`scores`,k.scores,`f32`),J(`pairDistances`,k.distances,`f32`),J(`control`,E),...z?[J(`rawZones`,z)]:[],Y(`records`,G)],declarations:w+T+le+de+`
fn zoneForRow(row: u32) -> u32 {
  ${z?`if (control[controlOffset + ZONES_VALID] != 0u) {
    return rawZones[rawZonesOffset + row];
  }`:``}
  return NO_ROW;
}
`,body:fe(!!p)});let K=d?6:3,q=x(`summary-group-keys`,y*K),X=S(`coverage-unresolved`);C(`initialize-coverage-status`,{invocationCount:1,bindings:[Y(`coverageUnresolved`,X)],body:`coverageUnresolved[coverageUnresolvedOffset] = 0u;`}),C(`make-summary-keys`,{invocationCount:y,bindings:[...v>0?[J(`records`,G),Y(`coverageUnresolved`,X,`atomic<u32>`)]:[],Y(`keys`,q)],declarations:w+pe,body:`let keyAddress = keysOffset + index * ${K}u;
  clearKeys(keyAddress);
  ${d?`clearKeys(keyAddress + 3u);`:``}
  ${v>0?`let address = recordsOffset + index * RECORD_WORDS;
  let opposite = records[address];
  let flags = records[address + 1u];
  if (flags == NO_ROW || (opposite != NO_ROW && index < PREDICTION_COUNT)) { return; }
  let completenessBits = records[address + 3u] & 0x7fffffffu;
  let correctnessBits = records[address + 4u] & 0x7fffffffu;
  if (opposite != NO_ROW && max(completenessBits, correctnessBits) > 0x7f800000u) {
    atomicAdd(&coverageUnresolved[coverageUnresolvedOffset], 1u);
  }
  let event = select(select(0u, 1u, (flags & MISSING) != 0u), 2u, (flags & EXTRA) != 0u);
  writeKeys(keyAddress, 0u, event, flags);
  ${d?`let zone = records[address + 2u];
  if (zone != NO_ROW) { writeKeys(keyAddress + 3u, zone + 1u, event, flags); }`:``}`:``}`});let Z=x(`summary-count-table`,(c+1)*5);b.push(...new ae({id:`${i}-count-events`,keys:q,operation:`count`,output:Z}).getCommandNodes(e));for(let[e,t,n]of[[`prediction`,o,0],[`reference`,s,o]]){if(t===0)continue;let r=u[e],i=p!==void 0&&e===`prediction`;C(`publish-${e}`,{invocationCount:t,bindings:[J(`records`,G),J(`control`,E),Y(`matchRows`,r.matchRows),Y(`changeFlags`,r.changeFlags),Y(`metrics`,r.metrics,i?`u32`:`f32`),Y(`distances`,r.distances,i?`u32`:`f32`),Y(`zoneRows`,r.zoneRows),Y(`validity`,r.validity)],declarations:w+T+`const ROW_BASE: u32 = ${n}u;`,body:he(i)})}for(let[e,t,n,r]of[[`summary`,u.summary,1,0],[`zones`,u.zones,c,1]])t&&C(`publish-${e}`,{invocationCount:n,bindings:[J(`countTable`,Z),J(`control`,E),Y(`counts`,t.counts),Y(`changeCounts`,t.changeCounts),Y(`metrics`,t.metrics,`f32`),Y(`validity`,t.validity)],declarations:w+me+`const BUCKET_BASE: u32 = ${r}u;`,body:ge(e===`zones`)});return C(`publish-completeness`,{invocationCount:1,bindings:[J(`control`,E),J(`coverageUnresolved`,X),Y(`complete`,u.status.complete)],declarations:w,body:`complete[completeOffset] = u32(control[controlOffset + ZONES_VALID] == 1u &&
    coverageUnresolved[coverageUnresolvedOffset] == 0u);`}),C(`publish-loss`,{invocationCount:1,bindings:[J(`conflationOverflow`,I.overflow),J(`conflationUnresolved`,I.unresolvedCount),J(`coverageUnresolved`,X),...B?[J(`zoneOverflow`,B)]:[],...U?[J(`zoneUnresolved`,U)]:[],...W?[J(`zoneIssues`,W)]:[],Y(`candidateOverflow`,u.status.candidateOverflow),Y(`unresolvedCount`,u.status.unresolvedCount)],declarations:H,body:`candidateOverflow[candidateOverflowOffset] = conflationOverflow[conflationOverflowOffset]
    ${B?`| zoneOverflow[zoneOverflowOffset]`:``};
  unresolvedCount[unresolvedCountOffset] = conflationUnresolved[conflationUnresolvedOffset] +
    coverageUnresolved[coverageUnresolvedOffset]
    ${W?`+ zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT]
    + zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES]`:``}
    ${U?`+ zoneUnresolved[zoneUnresolvedOffset]`:``};`}),C(`publish-iterations`,{invocationCount:1,bindings:[J(`control`,E),J(`sourceIterations`,I.iterationCount),J(`sourceConverged`,I.converged),J(`sourceLimit`,I.iterationLimitReached),Y(`inputIncomplete`,u.status.inputIncomplete),Y(`iterationCount`,u.status.iterationCount),Y(`converged`,u.status.converged),Y(`iterationLimitReached`,u.status.iterationLimitReached)],declarations:w,body:`inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];
  iterationCount[iterationCountOffset] = sourceIterations[sourceIterationsOffset];
  converged[convergedOffset] = sourceConverged[sourceConvergedOffset];
  iterationLimitReached[iterationLimitReachedOffset] = sourceLimit[sourceLimitOffset];`}),C(`publish-diagnostics`,{invocationCount:1,bindings:[J(`sourceInvalid`,I.invalidCount),J(`sourceApproximation`,I.approximation),...p?[J(`control`,E)]:[],Y(`invalidCount`,u.status.invalidCount),Y(`approximation`,u.status.approximation)],declarations:p?w+T:void 0,body:`invalidCount[invalidCountOffset] = sourceInvalid[sourceInvalidOffset]${p?` - (${L})`:``};
  approximation[approximationOffset] = sourceApproximation[sourceApproximationOffset];`}),b}var Z=64,ve=262144,ye=256,be=16384,Q=2**24,xe=256,Se=6e3,Ce=256,we=[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`],Te={matchRows:`uint32`,changeFlags:`uint32`,metrics:`float32x3`,distances:`float32x2`,zoneRows:`uint32`,validity:`uint32`},Ee={counts:`uint32x3`,changeCounts:`uint32x2`,metrics:`float32x3`,validity:`uint32`},De=[`complete`,`candidateOverflow`,`invalidCount`,`unresolvedCount`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`,`inputIncomplete`];function Oe(e,t){if(t===void 0)return;let{kind:n}=t;if(S(e,n===`raster`||n===`polygons`,`zones.kind must be raster or polygons`),n===`polygons`){let e=r(t,[`geometry`,`candidateCapacity`]);return Object.freeze({kind:n,...e,geometry:r(e.geometry,we)})}let i=r(t,[`grid`,`band`,`zoneCount`,`parameters`]),a=r(i.band,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);return Object.freeze({kind:`raster`,...i,grid:r(i.grid,[`width`,`height`,`pixelInterpretation`]),band:Object.freeze({...a,storage:r(a.storage,[`kind`,`values`])})})}function ke(e){let t={parameters:e.parameters,predictionCount:e.predictionCount};for(let[n,r]of[[`prediction`,e.prediction],[`reference`,e.reference],[`zones.geometry`,e.zones?.kind===`polygons`?e.zones.geometry:void 0]])for(let e of[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`])t[`${n}.${e}`]=r?.[e];for(let n of[`predictionStatus`,`referenceStatus`])for(let r of V)t[`${n}.${r}`]=e[n]?.[r];return e.zones?.kind===`raster`&&(t[`zones.parameters`]=e.zones.parameters,t[`zones.band.storage.values`]=e.zones.band.storage.values,t[`zones.band.validity`]=e.zones.band.validity),t}function $(e,t,n,r,i){l(n,[r],`${e} ${t}`,e),o(e,t,n,i)}function Ae(e,t){if(!t)return 0;if(t.kind===`polygons`){S(e,t.geometry.kind===`polygons`,`zones.geometry.kind must be polygons`),y(e,`zones.geometry`,t.geometry),c(e,`zones.candidateCapacity`,t.candidateCapacity,1,ve);let n=t.geometry.featureOffsets.length-1;return c(e,`zones.geometry feature count`,n,1,be),n}let{grid:n,band:r,parameters:i,zoneCount:a}=t;c(e,`zones.grid.width`,n.width,1,Q),c(e,`zones.grid.height`,n.height,1,Q);let o=n.width*n.height;return s(e,`zones.grid cell count`,o,Q),S(e,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`zones.grid.pixelInterpretation must be area or point`),c(e,`zones.zoneCount`,a,1,be),S(e,r.format===`uint32`&&r.storage.kind===`buffer`,`zones.band must use a uint32 storage buffer`),S(e,typeof r.id==`string`&&r.id.length>0,`zones.band.id must be a nonempty string`),S(e,(r.scale??1)===1&&(r.offset??0)===0,`zones.band scale and offset must be 1 and 0 for dense zone labels`),r.noDataValue!==void 0&&c(e,`zones.band.noDataValue`,r.noDataValue,0,4294967295),$(e,`zones.band.storage.values`,r.storage.values,`uint32`,o),r.validity!==void 0&&$(e,`zones.band.validity`,r.validity,`uint32`,o),$(e,`zones.parameters`,i,`float32`,18),a}var je=class{id;props;spatialContext;predictionCount;referenceCount;zoneCount;maximumVerticesPerFeature;maximumIterations;estimatedCommandNodeCount;inputViews;outputViews;constructor(n){let a=r(n,[`id`,`spatialContext`,`prediction`,`predictionCount`,`reference`,`predictionStatus`,`referenceStatus`,`parameters`,`candidateCapacity`,`maximumVerticesPerFeature`,`maximumIterations`,`zones`,`output`]),o=a.id??`GPUPredictionReconciliation`;this.id=o,this.spatialContext=e(o,a.spatialContext,{...t,measure:`distance`});let s=r(a.output,[`prediction`,`reference`,`summary`,`zones`,`status`]),l=e=>r(e,[`matchRows`,`changeFlags`,`metrics`,`distances`,`zoneRows`,`validity`]),f=e=>r(e,[`counts`,`changeCounts`,`metrics`,`validity`]),m=Object.freeze({prediction:l(s.prediction),reference:l(s.reference),summary:f(s.summary),zones:s.zones&&f(s.zones),status:i(o,s.status,De)}),h=Oe(o,a.zones);this.props=Object.freeze({...a,prediction:r(a.prediction,we),reference:r(a.reference,we),predictionStatus:a.predictionStatus&&r(a.predictionStatus,V),referenceStatus:a.referenceStatus&&r(a.referenceStatus,V),spatialContext:this.spatialContext,zones:h,output:m});for(let e of[`prediction`,`reference`]){let t=this.props[e];S(o,t.kind===`polygons`,`${e}.kind must be polygons`),y(o,e,t,{allowEmpty:!0}),c(o,`${e} feature count`,t.featureOffsets.length-1,0,oe)}this.predictionCount=this.props.prediction.featureOffsets.length-1,this.referenceCount=this.props.reference.featureOffsets.length-1,this.zoneCount=Ae(o,h),S(o,!!h==!!m.zones,`output.zones must be supplied exactly when zones is supplied`),c(o,`candidateCapacity`,a.candidateCapacity,1,ve),this.maximumVerticesPerFeature=a.maximumVerticesPerFeature??Z,c(o,`maximumVerticesPerFeature`,this.maximumVerticesPerFeature,3,Z),this.maximumIterations=a.maximumIterations??32,c(o,`maximumIterations`,this.maximumIterations,0,ye),this.estimatedCommandNodeCount=xe+4*this.maximumIterations+(h?.kind===`polygons`?Se:0),u(o,this.estimatedCommandNodeCount),$(o,`parameters`,a.parameters,`float32`,N),a.predictionCount!==void 0&&$(o,`predictionCount`,a.predictionCount,`uint32`,1);for(let e of[`predictionStatus`,`referenceStatus`]){let t=this.props[e];for(let n of V){let r=t?.[n];r!==void 0&&$(o,`${e}.${n}`,r,`uint32`,1)}}this.outputViews={};for(let[e,t]of[[`prediction`,this.predictionCount],[`reference`,this.referenceCount]])for(let n of Object.keys(Te)){let r=`output.${e}.${n}`,i=m[e][n];$(o,r,i,Te[n],t),this.outputViews[r]=i}for(let[e,t,n]of[[`summary`,m.summary,1],[`zones`,m.zones,this.zoneCount]])if(t!==void 0)for(let r of Object.keys(Ee)){let i=`output.${e}.${r}`,a=t[r];$(o,i,a,Ee[r],n),this.outputViews[i]=a}for(let e of De){let t=`output.status.${e}`,n=m.status[e];$(o,t,n,`uint32`,1),this.outputViews[t]=n}this.inputViews=ke(this.props),d(o,this.outputViews,this.inputViews),p(o,this.outputViews,{strictAlignedBindings:!0})}getCommandNodes(e){let{id:t,predictionCount:n,referenceCount:r,zoneCount:i,props:o}=this,c={...this.inputViews,...this.outputViews};a(t,e,Object.values(c)),s(t,`storage bindings per pass`,8,e.device.limits.maxStorageBuffersPerShaderStage),s(t,`summary count workgroup size`,Ce,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup));let l=Math.max(1,n+r),u=12+7*this.maximumVerticesPerFeature;return v(e,t,c,{"feature preparation":Math.max(1,n,r)*u*4,"candidate pair distances":o.candidateCapacity*16,"prepared centroids":l*16,"feature results":l*8*4,"summary keys":l*(i?6:3)*4,"summary counts":(i+1)*5*4,...o.predictionCount?{"masked prediction feature offsets":(n+1)*4}:{},...o.zones?.kind===`polygons`?{"polygon zone candidate page":o.zones.candidateCapacity*8,"local polygon zone positions":o.zones.geometry.positions.length*8}:{}}),X(e,this,u)}};export{R as i,z as n,N as r,je as t};