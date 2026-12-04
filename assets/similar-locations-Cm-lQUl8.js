import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,O as n,_ as r,f as i,j as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c}from"./construction-snapshot-DoJVhTks.js";import{t as l}from"./gpu-sort-DJW-ayr2.js";import{t as u}from"./statistics-kernel-node-DbH0yRV-.js";import{p as d,r as f}from"./wgsl-common-BKrfDSni.js";import{t as p}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as g}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as _}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{n as v}from"./define-run-CmSjKmXo.js";import{u as y}from"./inputs-whB07slW.js";import{a as b,i as x,t as S}from"./tract-rates-BoIrwtYg.js";import{Er as C}from"./entry-preview-BpX85BBF.js";function w(e){return r(`getGPUSimilarLocationsParameterLength`,`columnCount`,e,1,16777215),4+e}function T(t,n,r=new Float32Array(w(n))){let i=w(n);if(r.length<i)throw Error(`Similar locations parameter target must hold ${i} elements`);if(!Number.isSafeInteger(t.resultCount)||t.resultCount<0)throw Error(`Similar locations resultCount must be a non-negative integer`);if(e(`getGPUSimilarLocationsParameterValues`,Math.fround(t.resultCount)===t.resultCount,`resultCount must be exactly representable in float32; choose a representable integer`),t.weights&&t.weights.length!==n)throw Error(`Similar locations weights must have one entry per attribute`);e(`getGPUSimilarLocationsParameterValues`,t.direction===void 0||t.direction===`most`||t.direction===`least`,`direction must be 'most' or 'least'; received ${t.direction}`),r[0]=t.resultCount,r[1]=+(t.direction===`least`),r[2]=t.excludeReference===!1?0:1,r[3]=0;for(let e=0;e<n;e++){let n=t.weights?t.weights[e]:1;if(!Number.isFinite(n)||n<0)throw Error(`Similar locations weights must be finite and non-negative`);s(`getGPUSimilarLocationsParameterValues`,`weights[${e}]`,n,0),r[4+e]=n}return r}var E=`GPUSimilarLocations`,D=256,O=Math.floor(4294967295/D);function k(e){return i(e,4)}var A=4096,j=`
const LANES: u32 = ${D}u;
var<workgroup> floatScratch: array<f32, ${D}>;
var<workgroup> errorScratch: array<f32, ${D}>;
var<workgroup> countScratch: array<u32, ${D}>;
fn addReferenceSum(total: vec2<f32>, value: f32, zero: u32) -> vec2<f32> {
  let next = getRoundedDifference(total.x + value, 0.0, zero);
  let remainder = total.y + getAdditionRoundingError(total.x, value, next);
  let high = getRoundedDifference(next + remainder, 0.0, zero);
  return vec2<f32>(high, getAdditionRoundingError(next, remainder, high));
}
fn reduceReferenceSum(value: vec2<f32>, lane: u32, zero: u32) -> vec2<f32> {
  workgroupBarrier();
  floatScratch[lane] = value.x; errorScratch[lane] = value.y;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      var total = addReferenceSum(vec2<f32>(floatScratch[lane], errorScratch[lane]), floatScratch[lane + stride], zero);
      total = addReferenceSum(total, errorScratch[lane + stride], zero);
      floatScratch[lane] = total.x; errorScratch[lane] = total.y;
    }
    workgroupBarrier();
  }
  return vec2<f32>(floatScratch[0], errorScratch[0]);
}
fn reduceMaximum(value: f32, lane: u32) -> f32 {
  workgroupBarrier();
  floatScratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) { floatScratch[lane] = max(floatScratch[lane], floatScratch[lane + stride]); }
    workgroupBarrier();
  }
  return floatScratch[0];
}
fn reduceSum(value: f32, lane: u32) -> f32 {
  workgroupBarrier();
  floatScratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      floatScratch[lane] += floatScratch[lane + stride];
    }
    workgroupBarrier();
  }
  return floatScratch[0];
}
fn reduceCount(value: u32, lane: u32) -> u32 {
  workgroupBarrier();
  countScratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      countScratch[lane] += countScratch[lane + stride];
    }
    workgroupBarrier();
  }
  return countScratch[0];
}
fn reduceFirstRow(value: u32, lane: u32) -> u32 {
  workgroupBarrier();
  countScratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) { countScratch[lane] = min(countScratch[lane], countScratch[lane + stride]); }
    workgroupBarrier();
  }
  return countScratch[0];
}`,M=`
const INVALID_KEY: u32 = 0xffffffffu;
fn getOrderedKey(value: f32) -> u32 {
  // Integer test: a float compare of -0 against 0 can be folded away by the shader compiler.
  let raw = bitcast<u32>(value);
  let bits = select(raw, 0u, (raw & 0x7fffffffu) == 0u);
  return select(bits | 0x80000000u, ~bits, (bits >> 31u) == 1u);
}`,N=class{id;props;rowCount;resultCapacity;constructor(t){t={...t,output:{...t.output,status:{...t.output.status}}},this.id=t.id??`similar-locations`,this.props=t;let{id:n}=this;if(r(n,`columnCount`,t.columnCount,1,O),a(t.values,[`float32`],`${n} values`),t.values.length%t.columnCount!==0)throw Error(`${n} values length must be a multiple of columnCount`);if(this.rowCount=t.values.length/t.columnCount,this.rowCount<1)throw Error(`${n} needs at least one row`);if(e(n,t.standardization===void 0||[`z-score`,`rank`].includes(t.standardization),`standardization must be 'z-score' or 'rank'; received ${t.standardization}`),this.resultCapacity=t.resultCapacity??Math.min(this.rowCount,32),r(n,`resultCapacity`,this.resultCapacity,1,this.rowCount),t.mask&&(a(t.mask,[`uint32`],`${n} mask`),t.mask.length!==this.rowCount))throw Error(`${n} mask length must equal the row count`);if(a(t.referenceMask,[`uint32`],`${n} referenceMask`),t.referenceMask.length!==this.rowCount)throw Error(`${n} referenceMask length must equal the row count`);a(t.parameters,[`float32`],`${n} parameters`);let i=w(t.columnCount);if(t.parameters.length<i)throw Error(`${n} parameters must hold ${i} float32 values`);if(a(t.output.ranks,[`uint32`],`${n} output.ranks`),a(t.output.distances,[`float32`],`${n} output.distances`),a(t.output.topIds,[`uint32`],`${n} output.topIds`),a(t.output.status.count,[`uint32`],`${n} output.status.count`),t.output.ranks.length<this.rowCount||t.output.distances.length<this.rowCount)throw Error(`${n} output.ranks and output.distances must hold one row per input row`);if(t.output.topIds.length<this.resultCapacity)throw Error(`${n} output.topIds must hold resultCapacity rows`);if(t.output.status.count.length<1)throw Error(`${n} output.status.count must hold one row`);m(n,{...t.output,status:void 0,...t.output.status}),o(n,[t.output.ranks,t.output.distances,t.output.topIds,t.output.status.count],[t.values,t.mask,t.referenceMask,t.parameters])}getCommandNodes(e){let{id:r,props:i,rowCount:a,resultCapacity:o}=this;p(e,r,i,{...i.standardization===`rank`?{"standardized matrix":i.values.length*4,"rank reference":i.columnCount*4}:{"column moments":i.columnCount*16},"sort keys and IDs":a*4});let{output:s,columnCount:m}=i;t(r,e,[i.values,i.mask,i.referenceMask,i.parameters,s.ranks,s.distances,s.topIds,s.status.count]),n(r,`values rows`,i.values.length,k(e.device));let v=i.standardization===`rank`,y=a*m,b=c(e,`${r}-validity`,`uint32`,a),x=v?c(e,`${r}-standardized`,`float32`,y):void 0,S=c(e,`${r}-reference`,`float32`,m*(v?1:4)),C,w=c(e,`${r}-keys`,`uint32`,a),T=c(e,`${r}-row-ids`,`uint32`,a),O=c(e,`${r}-sorted-keys`,`uint32`,a),N=c(e,`${r}-sorted-ids`,`uint32`,a),P=`const ROW_COUNT: u32 = ${a}u;
const ATTRIBUTE_COUNT: u32 = ${m}u;
const MAX_RESULTS: u32 = ${o}u;
const NO_RANK: u32 = 0xffffffffu;
${d}
${f}
${h}
${g}
${_}`,F=[],I=(t,n,i,a,o={})=>F.push(u(e,{id:`${r}-${t}`,operation:E,variant:t,bindings:n,invocationCount:o.reduction?i*D:i,workgroupSize:o.reduction?D:64,guardIndex:!o.reduction&&void 0,declarations:`${P}\n${o.reduction?j:``}\n${o.declarations??``}`,body:a})),L=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),R=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});if(I(`validate`,[L(`attributes`,i.values,`f32`),...i.mask?[L(`rowMask`,i.mask,`u32`)]:[],R(`validity`,b,`u32`)],a,`var isValid = true;
  ${i.mask?`isValid = rowMask[rowMaskOffset + index] != 0u;`:``}
  for (var channel = 0u; channel < ATTRIBUTE_COUNT; channel++) {
    isValid = isValid && isFiniteValue(attributes[attributesOffset + index * ATTRIBUTE_COUNT + channel]);
  }
  validity[validityOffset + index] = select(0u, 1u, isValid);`),v&&a<A)I(`standardize-rank`,[L(`attributes`,i.values,`f32`),L(`validity`,b,`u32`),R(`standardized`,x,`f32`)],y,`let row = index / ATTRIBUTE_COUNT;
  let channel = index % ATTRIBUTE_COUNT;
  if (validity[validityOffset + row] == 0u) {
    standardized[standardizedOffset + index] = getNaN();
    return;
  }
  let value = attributes[attributesOffset + index];
  var less = 0u;
  var equal = 0u;
  var valid = 0u;
  for (var other = 0u; other < ROW_COUNT; other++) {
    if (validity[validityOffset + other] == 0u) {
      continue;
    }
    valid += 1u;
    let otherValue = attributes[attributesOffset + other * ATTRIBUTE_COUNT + channel];
    less += select(0u, 1u, otherValue < value);
    equal += select(0u, 1u, otherValue == value);
  }
  let denominator = max(f32(valid) - 1.0, 1.0);
  standardized[standardizedOffset + index] = (f32(less) + 0.5 * (f32(equal) - 1.0)) / denominator;`);else if(v){let t=c(e,`${r}-rank-keys`,`uint32`,a),n=c(e,`${r}-rank-row-ids`,`uint32`,a),o=c(e,`${r}-rank-sorted-keys`,`uint32`,a),s=c(e,`${r}-rank-sorted-ids`,`uint32`,a),d=c(e,`${r}-rank-column`,`uint32`,1);I(`rank-column-clear`,[R(`rankColumn`,d,`u32`)],1,`rankColumn[rankColumnOffset] = 0xffffffffu;`);for(let c=0;c<m;c++)F.push(u(e,{id:`${r}-rank-column-${c}`,operation:E,variant:`rank-column`,bindings:[R(`rankColumn`,d,`u32`)],invocationCount:1,body:`rankColumn[rankColumnOffset] = rankColumn[rankColumnOffset] + 1u;`})),I(`rank-keys-${c}`,[L(`attributes`,i.values,`f32`),L(`validity`,b,`u32`),R(`rankKeys`,t,`u32`),R(`rankRowIds`,n,`u32`),L(`rankColumn`,d,`u32`)],a,`let value = attributes[attributesOffset + index * ATTRIBUTE_COUNT + rankColumn[rankColumnOffset]];
  rankKeys[rankKeysOffset + index] =
    select(INVALID_KEY, getOrderedKey(value), validity[validityOffset + index] != 0u);
  rankRowIds[rankRowIdsOffset + index] = index;`,{declarations:M}),F.push(...new l({id:`${r}-rank-sort-${c}`,keys:t,values:n,outputKeys:o,outputValues:s,keyBits:32}).getCommandNodes(e)),I(`rank-assign-${c}`,[L(`sortedKeys`,o,`u32`),L(`sortedIds`,s,`u32`),R(`standardized`,x,`f32`),L(`rankColumn`,d,`u32`)],a,`let key = sortedKeys[sortedKeysOffset + index];
  let row = sortedIds[sortedIdsOffset + index];
  let column = rankColumn[rankColumnOffset];
  if (key == INVALID_KEY) {
    standardized[standardizedOffset + row * ATTRIBUTE_COUNT + column] = getNaN();
    return;
  }
  let below = lowerBound(key);
  let notAbove = lowerBound(key + 1u);
  let valid = lowerBound(INVALID_KEY);
  let denominator = max(f32(valid) - 1.0, 1.0);
  standardized[standardizedOffset + row * ATTRIBUTE_COUNT + column] =
    (f32(below) + 0.5 * (f32(notAbove - below) - 1.0)) / denominator;`,{declarations:`${M}
fn lowerBound(bound: u32) -> u32 {
  var low = 0u;
  var high = ROW_COUNT;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < bound) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`})}else{let t=c(e,`${r}-stats`,`float32`,4*m);C=t,I(`column-statistics`,[L(`attributes`,i.values,`f32`),L(`validity`,b,`u32`),R(`stats`,t,`f32`)],m,`let column = index / LANES;
  let lane = localInvocationIndex;
  var firstRow = ROW_COUNT;
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u) { firstRow = row; break; }
  }
  let anchorRow = min(reduceFirstRow(firstRow, lane), ROW_COUNT - 1u);
  let anchor = attributes[attributesOffset + anchorRow * ATTRIBUTE_COUNT + column];
  let runtimeZero = validity[validityOffset + anchorRow] - 1u;
  // A common binary frame keeps squares normal when attribute units are tiny or huge.
  var maximumPartial = 0.0;
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u) {
      maximumPartial = max(maximumPartial, abs(attributes[attributesOffset + row * ATTRIBUTE_COUNT + column]));
    }
  }
  let maximum = reduceMaximum(maximumPartial, lane);
  let exponent = (bitcast<u32>(maximum) >> 23u) & 255u;
  // Keep the exponent, not a tiny multiplier whose reciprocal/product can flush or be
  // reassociated into the final normalization on Metal. ldexp fixes the normalized frame.
  let scaleExponent = 127 - i32(clamp(exponent, 1u, 254u));
  var validPartial = 0u;
  var sumPartial = 0.0;
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u) {
      validPartial += 1u;
      sumPartial += getRoundedDifference(ldexp(attributes[attributesOffset + row * ATTRIBUTE_COUNT + column], scaleExponent), ldexp(anchor, scaleExponent), runtimeZero);
    }
  }
  let valid = reduceCount(validPartial, lane);
  let mean = select(0.0, reduceSum(sumPartial, lane) / f32(valid), valid > 0u);
  var squaresPartial = 0.0;
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u) {
      let centered = getRoundedDifference(ldexp(attributes[attributesOffset + row * ATTRIBUTE_COUNT + column], scaleExponent), ldexp(anchor, scaleExponent), runtimeZero);
      let delta = getRoundedDifference(centered, mean, runtimeZero);
      squaresPartial += delta * delta;
    }
  }
  let squares = reduceSum(squaresPartial, lane);
  if (lane == 0u) {
    let deviation = select(0.0, sqrt(squares / f32(valid)), valid > 0u);
    stats[statsOffset + 4u * column] = anchor;
    stats[statsOffset + 4u * column + 3u] = f32(scaleExponent);
    stats[statsOffset + 4u * column + 1u] = mean;
    stats[statsOffset + 4u * column + 2u] = select(0.0, 1.0 / deviation, deviation > 0.0);
  }`,{reduction:!0})}return I(`reference`,[v?L(`standardized`,x,`f32`):L(`attributes`,i.values,`f32`),...v?[]:[L(`stats`,C,`f32`)],L(`validity`,b,`u32`),L(`selection`,i.referenceMask,`u32`),R(`reference`,S,`f32`)],m,`let column = index / LANES;
  let lane = localInvocationIndex;
  ${v?``:`var firstRow = ROW_COUNT;
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u && selection[selectionOffset + row] != 0u) { firstRow = row; break; }
  }
  let anchorRow = min(reduceFirstRow(firstRow, lane), ROW_COUNT - 1u);
  let scaleExponent = i32(stats[statsOffset + 4u * column + 3u]);
  let anchor = ldexp(attributes[attributesOffset + anchorRow * ATTRIBUTE_COUNT + column], scaleExponent);
  let zero = validity[validityOffset + anchorRow] - 1u;`}
  var countPartial = 0u;
  var sumPartial = ${v?`0.0`:`vec2<f32>(0.0)`};
  for (var row = lane; row < ROW_COUNT; row += LANES) {
    if (validity[validityOffset + row] != 0u && selection[selectionOffset + row] != 0u) {
      countPartial += 1u;
      ${v?`sumPartial += standardized[standardizedOffset + row * ATTRIBUTE_COUNT + column];`:`let value = ldexp(attributes[attributesOffset + row * ATTRIBUTE_COUNT + column], scaleExponent);
      let centered = getRoundedDifference(value, anchor, zero);
      sumPartial = addReferenceSum(sumPartial, centered, zero);
      sumPartial = addReferenceSum(sumPartial, getAdditionRoundingError(value, -anchor, centered), zero);`}
    }
  }
  let count = reduceCount(countPartial, lane);
  let sum = ${v?`reduceSum(sumPartial, lane)`:`reduceReferenceSum(sumPartial, lane, zero)`};
  if (lane == 0u) {
    ${v?`reference[referenceOffset + column] = select(getNaN(), sum / f32(count), count > 0u);`:`let divisor = f32(max(count, 1u));
    let mean = sum.x / divisor;
    let product = getRoundedDifference(mean * divisor, 0.0, zero);
    let remainder = (getRoundedDifference(sum.x, product, zero) - getMultiplicationRoundingError(mean, divisor, product) + sum.y) / divisor;
    var center = addReferenceSum(vec2<f32>(anchor, 0.0), mean, zero);
    center = addReferenceSum(center, remainder, zero);
    reference[referenceOffset + 4u * column] = select(getNaN(), center.x, count > 0u);
    reference[referenceOffset + 4u * column + 1u] = center.y;
    reference[referenceOffset + 4u * column + 3u] = stats[statsOffset + 4u * column + 3u];
    reference[referenceOffset + 4u * column + 2u] = stats[statsOffset + 4u * column + 2u];`}
  }`,{reduction:!0}),I(`distance`,[v?L(`standardized`,x,`f32`):L(`attributes`,i.values,`f32`),L(`validity`,b,`u32`),L(`selection`,i.referenceMask,`u32`),L(`reference`,S,`f32`),L(`params`,i.parameters,`f32`),R(`keys`,w,`u32`),R(`rowIds`,T,`u32`),R(`distances`,s.distances,`f32`)],a,`rowIds[rowIdsOffset + index] = index;
  let isLeast = params[paramsOffset + 1u] > 0.5;
  let excludeReference = params[paramsOffset + 2u] > 0.5;
  var eligible = validity[validityOffset + index] != 0u &&
    !(excludeReference && selection[selectionOffset + index] != 0u);
  var distanceSquared = 0.0;
  for (var channel = 0u; channel < ATTRIBUTE_COUNT; channel++) {
    let weight = params[paramsOffset + 4u + channel];
    ${v?`let delta = standardized[standardizedOffset + index * ATTRIBUTE_COUNT + channel] -
      reference[referenceOffset + channel];`:`let value = ldexp(attributes[attributesOffset + index * ATTRIBUTE_COUNT + channel], i32(reference[referenceOffset + 4u * channel + 3u]));
    let center = reference[referenceOffset + 4u * channel];
    let centered = getRoundedDifference(value, center, validity[validityOffset + index] - 1u);
    let differenceError = getAdditionRoundingError(value, -center, centered);
    let delta = (getRoundedDifference(centered, reference[referenceOffset + 4u * channel + 1u], validity[validityOffset + index] - 1u) + differenceError) * reference[referenceOffset + 4u * channel + 2u];`}
    distanceSquared += weight * delta * delta;
  }
  eligible = eligible && isFiniteValue(distanceSquared);
  let distance = sqrt(distanceSquared);
  // Non-negative f32 bit patterns order like the values; the sentinel sorts after every key.
  let bits = bitcast<u32>(distance);
  keys[keysOffset + index] = select(NO_RANK, select(bits, 0xfffffffeu - bits, isLeast), eligible);
  distances[distancesOffset + index] = select(getNaN(), distance, eligible);`),F.push(...new l({id:`${r}-sort`,keys:w,values:T,outputKeys:O,outputValues:N,keyBits:32}).getCommandNodes(e)),s.topIds.length>o&&I(`top-ids-tail`,[R(`topIds`,s.topIds,`u32`)],s.topIds.length-o,`topIds[topIdsOffset + MAX_RESULTS + index] = NO_RANK;`),I(`rank`,[L(`sortedKeys`,O,`u32`),L(`sortedIds`,N,`u32`),L(`params`,i.parameters,`f32`),R(`ranks`,s.ranks,`u32`),R(`topIds`,s.topIds,`u32`),R(`resultCount`,s.status.count,`u32`)],a,`let key = sortedKeys[sortedKeysOffset + index];
  let isEligible = key != NO_RANK;
  let row = sortedIds[sortedIdsOffset + index];
  ranks[ranksOffset + row] = select(NO_RANK, index, isEligible);
  let requested = params[paramsOffset];
  let limit = min(u32(clamp(select(0.0, requested, isFiniteValue(requested)), 0.0, f32(MAX_RESULTS))), MAX_RESULTS);
  // Eligible rows sort first, so the boundary row owns the eligible count.
  let isLast = index + 1u == ROW_COUNT || sortedKeys[sortedKeysOffset + index + 1u] == NO_RANK;
  if (isEligible && isLast) {
    resultCount[resultCountOffset] = min(index + 1u, limit);
  }
  if (index == 0u && !isEligible) {
    resultCount[resultCountOffset] = 0u;
  }
  if (index < MAX_RESULTS) {
    topIds[topIdsOffset + index] = select(NO_RANK, row, isEligible && index < limit);
  }`),F}},P=4,F=40,I=12,L=[`z-score`,`rank`],R=v({parameters:C,caption:`Distance of every tract from the reference tract in attribute space.`,createInputs:({random:e,world:t})=>{let n=y(e,t),r=new Float32Array(n.count*P);for(let e=0;e<n.count;e++)r.set([n.povertyShare[e],n.unemploymentShare[e],n.age65[e]/n.population[e],n.population[e]],e*P);return{tracts:n,attributes:r}},build(e,{tracts:t,attributes:n},r){let i=e.upload(`attributes`,`float32`,n),a=e.allocate(`reference-mask`,`uint32`,t.count),o=e.allocate(`parameters`,`float32`,w(P)),s=e.allocate(`ranks`,`uint32`,t.count),c=e.allocate(`distances`,`float32`,t.count),l=e.allocate(`top-ids`,`uint32`,F),u=e.allocate(`count`,`uint32`,1);e.graph.add(new N({values:i.view,columnCount:P,referenceMask:a.view,parameters:o.view,standardization:L[r.standardization],resultCapacity:F,output:{ranks:s.view,distances:c.view,topIds:l.view,status:{count:u.view}}}));let d=new Uint32Array(t.count);return{outputs:{ranks:s,distances:c,topIds:l,referenceMask:a,...b(e,t)},update:e=>{let n=Math.min(Math.round(e.referenceTract),t.count-1);d.fill(0),d[n]=1,a.write(d),o.write(T({resultCount:I,weights:[e.firstWeight,e.secondWeight,1,1]},P))}}},rebuildOn:[`standardization`],interaction:{kind:`place`,hint:`pick the reference tract`,rest:({inputs:e,toUnit:t})=>t([e.tracts.centers[80],e.tracts.centers[81]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=x(t.tracts,e,r.referenceTract),o=i(n.topIds),s=i(n.distances),c=[S(t.tracts,a)],l=NaN;if(o)for(let e=0;e<I;e++){let n=o[e];n>=t.tracts.count||n===a||(c.push(S(t.tracts,n)),s&&(l=s[n]))}return{values:{referenceTract:a},glyphs:c,readout:`reference tract ${a} · ${I} most similar${Number.isFinite(l)?` within ${l.toFixed(1)}`:``} · weights ${r.firstWeight}, ${r.secondWeight}`}}},draw:({inputs:e,outputs:t})=>[{layer:`polygons`,positions:t.vertices,indices:t.meshIndices,owners:t.owners,values:t.ranks,ramp:`sequential`,range:[0,e.tracts.count],triangleCount:e.tracts.triangleCount},{layer:`lines`,context:!0,segments:t.outline,count:e.tracts.outlineCount}]});export{R as default};