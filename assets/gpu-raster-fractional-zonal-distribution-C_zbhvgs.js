import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{M as i,N as a,_ as o,j as s,l as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./raster-zonal-weight-denominators-CqKiavke.js";import{n as f}from"./uint64-wgsl-j3I60ZlC.js";import{n as p}from"./raster-grid-metadata-DO6MhI3g.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as h}from"./wgsl-common-BKrfDSni.js";import{t as g}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{t as _}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{b as y,c as b,d as x,i as S,p as C,r as w,v as T}from"./raster-band-utils-CSuUYOxG.js";import{u as E}from"./raster-grid-004g_EJ0.js";import{n as D,t as O}from"./raster-cell-area-scale-BihpbiON.js";import{a as k}from"./raster-expansion-utils-Cvwnu3CN.js";import{t as A}from"./gpu-raster-DyQ7IG51.js";import{n as j,r as M}from"./raster-fractional-tile-kernel-D4_JaGbn.js";var N={incompleteCoverage:1,invalidInput:2,noValidSupport:4,insufficientSampleSupport:8,nonFiniteResult:16},P=[`incompleteCoverage`,`invalidInput`,`noValidSupport`,`insufficientSampleSupport`,`nonFiniteResult`];function F(e){return P.flatMap(t=>{let n=e?.[t];return n===void 0?[]:[[t,n]]})}function I(t,n){let a=n.zoneStatus;a!==void 0&&(e(t,typeof a==`object`&&!!a,`output.zoneStatus must be a map of named diagnostic destinations`),i(t,a,P,e=>`output.zoneStatus.${String(e)} must be one of ${P.join(`, `)}`));let o={mean:n.mean,populationVariance:n.populationVariance,sampleVariance:n.sampleVariance,effectiveSampleSizes:n.effectiveSampleSizes,weightSum:n.weightSum,squaredWeightSum:n.squaredWeightSum,coveredArea:n.coveredArea,validArea:n.validArea,quantiles:n.quantiles,quantileValidity:n.quantileValidity,validity:n.validity,status:n.status};return Object.freeze({...o,...a===void 0?{}:{zoneStatus:r(a,P)}})}function L(e){let t=e.status;return Object.freeze({zoneIds:e.zoneIds,cellIds:e.cellIds,fractions:e.fractions,zoneValidity:e.zoneValidity,status:Object.freeze({count:t.count,requiredCount:t.requiredCount,overflow:t.overflow,candidateOverflow:t.candidateOverflow})})}var R=`
${f}
alias FractionalMomentWords = array<u32, 18>;

fn fractionalMomentSignificand(bits: u32, exponent: u32) -> u32 {
  return (bits & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
}

fn addFractionalMomentWords(words: ptr<function, FractionalMomentWords>, term: vec2<u32>, shift: u32) {
  let firstWord = shift / 32u;
  let shiftInWord = shift % 32u;
  let shifted = shiftLeftUint64(term, shiftInWord);
  var highestWord = 0u;
  if (shiftInWord != 0u) { highestWord = term.x >> (32u - shiftInWord); }
  var carry = 0u;
  for (var word = firstWord; word < 18u; word++) {
    var addend = 0u;
    switch (word - firstWord) {
      case 0u: { addend = shifted.y; }
      case 1u: { addend = shifted.x; }
      case 2u: { addend = highestWord; }
      default: {}
    }
    if (word - firstWord > 2u && carry == 0u) { break; }
    let partial = (*words)[word] + addend;
    let total = partial + carry;
    carry = u32(partial < addend || total < partial);
    (*words)[word] = total;
  }
}

fn fractionalMomentWordAtShift(
  words: ptr<function, FractionalMomentWords>, word: u32, shift: u32
) -> u32 {
  let offset = shift / 32u;
  if (word < offset) { return 0u; }
  let sourceWord = word - offset;
  let shiftInWord = shift % 32u;
  var result = (*words)[sourceWord] << shiftInWord;
  if (sourceWord > 0u && shiftInWord != 0u) {
    result |= (*words)[sourceWord - 1u] >> (32u - shiftInWord);
  }
  return result;
}

fn compareFractionalMomentWords(
  first: ptr<function, FractionalMomentWords>, firstShift: u32,
  second: ptr<function, FractionalMomentWords>, secondShift: u32
) -> i32 {
  for (var word = 17i; word >= 0i; word--) {
    let left = fractionalMomentWordAtShift(first, u32(word), firstShift);
    let right = fractionalMomentWordAtShift(second, u32(word), secondShift);
    if (left != right) { return select(-1i, 1i, left > right); }
  }
  return 0i;
}

// The caller has compared the magnitudes and guarantees the result is nonnegative.
fn subtractFractionalMomentWords(
  first: ptr<function, FractionalMomentWords>,
  second: ptr<function, FractionalMomentWords>, shift: u32
) {
  var borrow = 0u;
  for (var word = shift / 32u; word < 18u; word++) {
    let left = (*first)[word];
    let right = fractionalMomentWordAtShift(second, word, shift);
    let partial = left - right;
    (*first)[word] = partial - borrow;
    borrow = u32(left < right || partial < borrow);
  }
}

fn highestFractionalMomentBit(words: ptr<function, FractionalMomentWords>) -> i32 {
  for (var word = 17i; word >= 0i; word--) {
    let value = (*words)[word];
    if (value != 0u) { return word * 32i + i32(firstLeadingBit(value)); }
  }
  return -1i;
}

fn divideFractionalFirstMoment(
  numerator: ptr<function, FractionalMomentWords>,
  denominator: ptr<function, FractionalMomentWords>, signBits: u32
) -> u32 {
  var leading = highestFractionalMomentBit(numerator) - highestFractionalMomentBit(denominator);
  if (leading >= 0i && compareFractionalMomentWords(numerator, 0u, denominator, u32(leading)) < 0i) {
    leading--;
  }
  // Keep at most 24 quotient bits and retain the full remainder for round-to-nearest-even.
  let discarded = max(0i, leading - 23i);
  var significand = 0u;
  for (var bit = leading; bit >= discarded; bit--) {
    if (compareFractionalMomentWords(numerator, 0u, denominator, u32(bit)) >= 0i) {
      subtractFractionalMomentWords(numerator, denominator, u32(bit));
      significand |= 1u << u32(bit - discarded);
    }
  }
  let halfway = compareFractionalMomentWords(numerator, 1u, denominator, u32(discarded));
  if (halfway > 0i || (halfway == 0i && (significand & 1u) != 0u)) { significand++; }
  // A normal significand's high bit supplies the extra biased-exponent unit. A carry
  // from rounding advances that exponent, including the transition out of subnormals.
  let magnitudeBits = (u32(discarded) << 23u) + significand;
  return signBits | min(magnitudeBits, 0x7f800000u);
}

fn roundSignedFractionalFirstMoment(
  positive: ptr<function, FractionalMomentWords>, negative: ptr<function, FractionalMomentWords>,
  denominator: ptr<function, FractionalMomentWords>
) -> u32 {
  let order = compareFractionalMomentWords(positive, 0u, negative, 0u);
  if (order == 0i) { return 0u; }
  var magnitude: FractionalMomentWords;
  for (var word = 0u; word < 18u; word++) {
    magnitude[word] = select((*positive)[word], (*negative)[word], order < 0i);
  }
  if (order < 0i) {
    subtractFractionalMomentWords(&magnitude, positive, 0u);
    return divideFractionalFirstMoment(&magnitude, denominator, 0x80000000u);
  }
  subtractFractionalMomentWords(&magnitude, negative, 0u);
  return divideFractionalFirstMoment(&magnitude, denominator, 0u);
}

// Multiply the weight limbs by a single float32 anchor. Each 32 x 24-bit product fits
// the same three-word shifted addition as an observation product.
fn addFractionalMomentAnchor(
  words: ptr<function, FractionalMomentWords>,
  weights: ptr<function, FractionalMomentWords>, anchorBits: u32
) {
  let exponent = (anchorBits & 0x7fffffffu) >> 23u;
  let significand = fractionalMomentSignificand(anchorBits, exponent);
  let shift = max(1u, exponent) - 1u;
  for (var word = 0u; word < 18u; word++) {
    let weightLimb = (*weights)[word];
    if (weightLimb != 0u) {
      addFractionalMomentWords(words, multiplyUint32Wide(significand, weightLimb), shift + word * 32u);
    }
  }
}
`,z=6,B=65536,V={INCOMPLETE_COVERAGE:N.incompleteCoverage,INVALID_TUPLE:N.invalidInput,NO_VALID_SUPPORT:N.noValidSupport,INSUFFICIENT_SAMPLE_SUPPORT:N.insufficientSampleSupport,NON_FINITE_RESULT:N.nonFiniteResult},H=65536,U=`GPURasterFractionalZonalDistribution`,W=7,G=12,K=256,q=256,J=`${h}
fn missingValue(seed: u32) -> f32 { return bitcast<f32>(0x7fc00000u | (seed & 0u)); }`,Y=class{id;props;estimatedCommandNodeCount;constructor(t){let n=r(t,[`id`,`grid`,`input`,`zoneCount`,`observationWeights`,`cellAreas`,`parameters`,`cellSizeMode`,`quantileMethod`,`coverage`,`probabilities`,`output`]);this.id=n.id??`raster-fractional-zonal-distribution`;let i=Object.freeze({...n,grid:p(n.grid),input:b(n.input),output:I(this.id,n.output),coverage:L(n.coverage)});this.props=i,y(this.id,i.input,i.grid),u(this.id,`input.scale`,i.input.scale??1),u(this.id,`input.offset`,i.input.offset??0),new A({id:`${this.id} input`,metadata:i.grid,bands:[i.input]}),i.input.storage.kind===`buffer`&&s(i.input.storage.values,[i.input.format],`${this.id} input.storage.values`),i.input.validity&&s(i.input.validity,[`uint32`],`${this.id} input.validity`);for(let[e,t]of Object.entries({observationWeights:i.observationWeights,cellAreas:i.cellAreas}))t&&s(t,[`float32`],`${this.id} ${e}`);let{zoneStatus:c,...d}=i.output,f=F(c);this.estimatedCommandNodeCount=398+Number(!!(i.observationWeights||i.cellAreas))+f.length,l(this.id,this.estimatedCommandNodeCount);for(let[e,t]of f){let n=`output.zoneStatus.${e}`;s(t,[`uint32`],`${this.id} ${n}`),a(this.id,n,t,i.zoneCount)}let m={...d,...Object.fromEntries(f.map(([e,t])=>[`zoneStatus.${e}`,t]))};M(this.id,m,X(i),[[i.output.quantiles,i.output.quantileValidity,i.probabilities],[i.output.mean,i.output.populationVariance,i.output.sampleVariance,i.output.effectiveSampleSizes],[i.output.weightSum,i.output.squaredWeightSum,i.output.coveredArea,i.output.validArea],[i.output.validity,i.output.status]]);for(let[e,t]of Object.entries(d))s(t,e===`status`||e===`validity`||e===`quantileValidity`?[`uint32`]:[`float32`],`${this.id} output.${e}`);for(let[e,t]of Object.entries(i.coverage))e!==`status`&&s(t,e===`fractions`?[`float32`]:[`uint32`],`${this.id} coverage.${e}`);for(let[e,t]of Object.entries(i.coverage.status))(e!==`candidateOverflow`||t!==void 0)&&s(t,[`uint32`],`${this.id} coverage.status.${e}`);s(i.probabilities,[`float32`],`${this.id} probabilities`);for(let[t,n]of Object.entries({observationWeights:i.observationWeights,cellAreas:i.cellAreas}))e(this.id,!n||n.format===`float32`&&n.length===i.grid.width*i.grid.height,`${t} must be a float32 view with one entry per grid cell`);e(this.id,i.quantileMethod===void 0||[`exactextract`,`inverse-cdf`].includes(i.quantileMethod),`quantileMethod must be 'exactextract' or 'inverse-cdf'`);let h=i.coverage.zoneIds.length;o(this.id,`zoneCount`,i.zoneCount,0,H),o(this.id,`coverage.zoneIds length`,h,1,B),o(this.id,`probabilities length`,i.probabilities.length,1,32),e(this.id,i.coverage.cellIds.length===h&&i.coverage.fractions.length===h,`coverage.cellIds and coverage.fractions must match the length of coverage.zoneIds`),e(this.id,i.coverage.zoneValidity.length===i.zoneCount,`coverage.zoneValidity must hold zoneCount entries`);for(let[t,n]of Object.entries(i.coverage.status))n&&e(this.id,n.length>=1,`coverage.status.${t} must hold at least one entry`);for(let[t,n]of Object.entries(d)){let r=t===`quantiles`||t===`quantileValidity`?i.zoneCount*i.probabilities.length:i.zoneCount;e(this.id,n.length===r,`output.${t} must hold ${r} entries`)}i.parameters&&T(this.id,i.parameters,7),E(this.id,i.cellSizeMode),C(this.id,i.grid,i.cellSizeMode),e(this.id,!i.cellAreas||(i.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform when cellAreas is given (cellAreas already declares the areas)`);let g=i.grid.affine[0]*i.grid.affine[4]-i.grid.affine[1]*i.grid.affine[3];e(this.id,Number.isFinite(Math.fround(Math.abs(g)*h))&&Math.fround(Math.abs(g))>0,`grid.affine must have a finite nonzero determinant whose total area fits float32`)}getCommandNodes(e){let{id:r,props:i}=this;x(r,e,i.input,[]);let{coverage:a,output:o,zoneCount:s,probabilities:c}=i,{zoneStatus:l,...u}=o,f=F(l),p=[...X(i),...Object.values(u),...f.map(([,e])=>e)],h=a.zoneIds.length,y=i.grid.width*i.grid.height;v(e,r,Object.fromEntries(p.map((e,t)=>[`view.${t}`,e])));let b=i.parameters?`abs(georeference[georeferenceOffset + ${z}u])`:String(Math.abs(i.grid.affine[0]*i.grid.affine[4]-i.grid.affine[1]*i.grid.affine[3])),C=i.cellSizeMode??`uniform`,w=C===`uniform`?``:D(i.grid,C,i.parameters?`georeference`:void 0),T=C===`uniform`?`f32(${b})`:`f32(${b}) * select(1.0, getRowAreaScale(cell / ${i.grid.width}u), cell < ${y}u)`;k(r,e,p);for(let t of p)j(e.device,r,t.buffer.id,n(t).size,`reduce the packed input or output size`,t.buffer.byteLength);for(let[t,n]of[[`canonical raster band`,y*4],[`records`,h*W*4],[`tuple columns`,h*4],[`sort scratch`,(h<=q?2**Math.ceil(Math.log2(h)):h)*4],[`segment offsets`,(s+1)*4],[`summary`,s*G*4],[`control`,12]])j(e.device,r,t,n,`reduce tuple capacity, zoneCount or grid dimensions`);let E=S(e,r,i.input,i.grid,!0),A=t(e,`${r}-records`,`uint32`,h*W),M=t(e,`${r}-control`,`uint32`,3),P=t(e,`${r}-centered-values`,`float32`,h),I=t(e,`${r}-indices`,`uint32`,h),L=t(e,`${r}-zone-keys`,`uint32`,h),B=t(e,`${r}-value-keys`,`uint32`,h),V=t(e,`${r}-cell-keys`,`uint32`,h),H=t(e,`${r}-offsets`,`uint32`,s+1),Y=t(e,`${r}-summary`,`float32`,s*G),Z=g(e,{id:`${r}-sort`,operation:U,indices:I,keys:[{view:L},{view:B},{view:V}]}),Q=[...E.nodes,m(e,{id:`${r}-reset`,operation:U,invocationCount:1,bindings:[{name:`count`,view:a.status.count,type:`u32`,access:`read`},{name:`required`,view:a.status.requiredCount,type:`u32`,access:`read`},{name:`overflow`,view:a.status.overflow,type:`u32`,access:`read`},...a.status.candidateOverflow?[{name:`candidateOverflow`,view:a.status.candidateOverflow,type:`u32`,access:`read`}]:[],...C!==`uniform`&&i.parameters?[{name:`georeference`,view:i.parameters,type:`f32`,access:`read`}]:[],{name:`control`,view:M,type:`u32`,access:`read_write`}],body:`let countValue = count[countOffset];
  control[controlOffset] = min(countValue, ${h}u);
  control[controlOffset + 1u] = u32(countValue <= ${h}u && required[requiredOffset] == countValue && overflow[overflowOffset] == 0u ${a.status.candidateOverflow?`&&candidateOverflow[candidateOverflowOffset]==0u`:``} && (${O(i.grid,C,i.parameters?`georeference`:void 0)}));
  control[controlOffset + 2u] = 0u;`}),m(e,{id:`${r}-gather`,operation:U,invocationCount:h,bindings:[{name:`values`,view:E.band.storage.values,type:`f32`,access:`read`},{name:`validity`,view:E.band.validity,type:`u32`,access:`read`},{name:`zoneIds`,view:a.zoneIds,type:`u32`,access:`read`},{name:`cellIds`,view:a.cellIds,type:`u32`,access:`read`},{name:`fractions`,view:a.fractions,type:`f32`,access:`read`},{name:`control`,view:M,type:`atomic<u32>`,access:`read_write`},{name:`records`,view:A,type:`u32`,access:`read_write`},...i.parameters?[{name:`georeference`,view:i.parameters,type:`f32`,access:`read`}]:[]],declarations:`${J}${w}`,body:`let base = recordsOffset + index * ${W}u;
  var zone = ${s}u; var cell = 0xffffffffu; var value = missingValue(index); var fraction = 0.0; var flags = 0u;
  if (index < atomicLoad(&control[controlOffset])) {
    zone = zoneIds[zoneIdsOffset + index]; cell = cellIds[cellIdsOffset + index]; fraction = fractions[fractionsOffset + index];
    if (zone >= ${s}u) { atomicStore(&control[controlOffset + 2u], 1u); zone = ${s}u; }
    if (cell < ${y}u && validity[validityOffset + cell] != 0u) { value = values[valuesOffset + cell]; }
    if (cell >= ${y}u || !isFiniteValue(fraction) || fraction < 0.0 || fraction > 1.0) { flags = 2u; }
    else if (isFiniteValue(value) && fraction > 0.0) { flags = 1u; }
  }
  records[base] = zone; records[base + 1u] = cell;
  records[base + 2u] = select(bitcast<u32>(value), 0u, value == 0.0);
  records[base + 3u] = bitcast<u32>(fraction); records[base + 4u] = flags;
  records[base + 5u] = bitcast<u32>(fraction); records[base + 6u] = bitcast<u32>(${T});`}),...i.observationWeights||i.cellAreas?[m(e,{id:`${r}-observation-support`,operation:U,invocationCount:h,bindings:[{name:`records`,view:A,type:`u32`,access:`read_write`},...i.observationWeights?[{name:`observationWeights`,view:i.observationWeights,type:`f32`,access:`read`}]:[],...i.cellAreas?[{name:`cellAreas`,view:i.cellAreas,type:`f32`,access:`read`}]:[]],declarations:J,body:`let base = recordsOffset + index * ${W}u; let cell = records[base + 1u];
if (cell >= ${y}u) { return; }
let observationWeight = ${i.observationWeights?`observationWeights[observationWeightsOffset + cell]`:`1.0`};
let area: f32 = ${i.cellAreas?`cellAreas[cellAreasOffset + cell]`:i.parameters||C!==`uniform`?`bitcast<f32>(records[base + 6u])`:b};
let weight = bitcast<f32>(records[base + 3u]) * observationWeight;
if (!isFiniteValue(observationWeight) || observationWeight < 0.0 || !isFiniteValue(weight) || !isFiniteValue(area) || area <= 0.0) { records[base + 4u] = 2u; }
records[base + 5u] = bitcast<u32>(weight); records[base + 6u] = bitcast<u32>(area);`})]:[],m(e,{id:`${r}-keys`,operation:U,invocationCount:h,bindings:[{name:`records`,view:A,type:`u32`,access:`read`},{name:`indices`,view:I,type:`u32`,access:`read_write`},{name:`zoneKeys`,view:L,type:`u32`,access:`read_write`},{name:`valueKeys`,view:B,type:`u32`,access:`read_write`},{name:`cellKeys`,view:V,type:`u32`,access:`read_write`}],body:`let base = recordsOffset + index * ${W}u; let bits = records[base + 2u];
  indices[indicesOffset + index] = index; zoneKeys[zoneKeysOffset + index] = records[base];
  valueKeys[valueKeysOffset + index] = select(0xffffffffu, select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u), (bits & 0x7f800000u) != 0x7f800000u);
  cellKeys[cellKeysOffset + index] = records[base + 1u];`}),...Z.nodes,_(e,{id:`${r}-offsets`,operation:U,segmentCount:s,sortedKeys:Z.sortedPrimaryKeys,segmentOffsets:H}),m(e,{id:`${r}-center`,operation:U,invocationCount:s,bindings:[{name:`records`,view:A,type:`u32`,access:`read`},{name:`indices`,view:Z.sortedIndices,type:`u32`,access:`read`},{name:`offsets`,view:H,type:`u32`,access:`read`},{name:`centeredValues`,view:P,type:`f32`,access:`read_write`}],body:`let start = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
  var anchor = 0.0; var hasAnchor = false;
  for (var cursor = start; cursor < end; cursor++) {
    let originalIndex = indices[indicesOffset + cursor];
    let base = recordsOffset + originalIndex * ${W}u;
    var centered = 0.0;
    if (records[base + 4u] == 1u && bitcast<f32>(records[base + 5u]) > 0.0) {
      let value = bitcast<f32>(records[base + 2u]);
      if (!hasAnchor) { anchor = value; hasAnchor = true; }
      centered = value - anchor;
    }
    centeredValues[centeredValuesOffset + originalIndex] = centered;
  }`}),m(e,{id:`${r}-moments`,operation:U,invocationCount:s,bindings:[{name:`records`,view:A,type:`u32`,access:`read`},{name:`indices`,view:Z.sortedIndices,type:`u32`,access:`read`},{name:`offsets`,view:H,type:`u32`,access:`read`},{name:`control`,view:M,type:`u32`,access:`read`},{name:`zoneValidity`,view:a.zoneValidity,type:`u32`,access:`read`},{name:`centeredValues`,view:P,type:`f32`,access:`read`},{name:`summary`,view:Y,type:`u32`,access:`read_write`}],declarations:`${J}${d}${R}
struct MomentScale {
  fraction: f32,
  exponent: i32,
}
fn getMomentScale(value: f32) -> MomentScale {
  let bits = bitcast<u32>(value) & 0x7fffffffu;
  let biasedExponent = bits >> 23u;
  let significand = bits & 0x007fffffu;
  if (biasedExponent != 0u) {
    return MomentScale(bitcast<f32>(significand | 0x3f800000u), i32(biasedExponent) - 127i);
  }
  if (significand == 0u) { return MomentScale(0.0, -512i); }
  let shift = countLeadingZeros(significand) - 8u;
  let normalized = (significand << shift) & 0x007fffffu;
  return MomentScale(bitcast<f32>(normalized | 0x3f800000u), -126i - i32(shift));
}
fn getWeightedSquare(weight: f32, difference: f32) -> MomentScale {
  if (!isFiniteValue(difference)) { return MomentScale(abs(difference), 0i); }
  let differenceParts = getMomentScale(difference);
  if (differenceParts.fraction == 0.0) { return differenceParts; }
  let weightParts = getMomentScale(weight);
  let fraction = weightParts.fraction * differenceParts.fraction * differenceParts.fraction;
  let exponent = weightParts.exponent + differenceParts.exponent + differenceParts.exponent;
  return MomentScale(fraction, exponent);
}
struct FractionalFirstMoment {
  meanWord: u32,
  centeredMean: f32,
}
fn reduceExactFirstMoment(start: u32, end: u32, anchor: f32) -> FractionalFirstMoment {
  var positive: FractionalMomentWords;
  var negative: FractionalMomentWords;
  var denominator: FractionalMomentWords;
  // Same sorted zone segment and accepted records as the ordinary moments walk, bounded
  // by GPU_RASTER_FRACTIONAL_ZONAL_DISTRIBUTION_MAXIMUM_TUPLES.
  for (var cursor = start; cursor < end; cursor++) {
    let originalIndex = indices[indicesOffset + cursor];
    let record = recordsOffset + originalIndex * ${W}u;
    let weightBits = records[record + 5u];
    if (records[record + 4u] != 1u || bitcast<f32>(weightBits) <= 0.0) { continue; }
    let weightExponent = weightBits >> 23u;
    let weightSignificand = fractionalMomentSignificand(weightBits, weightExponent);
    let weightShift = max(1u, weightExponent) - 1u;
    addFractionalMomentWords(&denominator, vec2<u32>(0u, weightSignificand), weightShift);
    let valueBits = records[record + 2u];
    let valueExponent = (valueBits & 0x7fffffffu) >> 23u;
    let valueSignificand = fractionalMomentSignificand(valueBits, valueExponent);
    if (valueSignificand == 0u) { continue; }
    let product = multiplyUint32Wide(valueSignificand, weightSignificand);
    let shift = (max(1u, valueExponent) - 1u) + weightShift;
    if ((valueBits & 0x80000000u) == 0u) {
      addFractionalMomentWords(&positive, product, shift);
    } else {
      addFractionalMomentWords(&negative, product, shift);
    }
  }
  let meanWord = roundSignedFractionalFirstMoment(&positive, &negative, &denominator);
  let anchorBits = bitcast<u32>(anchor);
  if ((anchorBits & 0x7fffffffu) == 0u) { return FractionalFirstMoment(meanWord, bitcast<f32>(meanWord)); }
  // Recover mean - anchor before rounding. In a common-baseline zone this keeps a
  // fractional mean offset even when the mean itself rounds to one observed value.
  if ((anchorBits & 0x80000000u) == 0u) {
    addFractionalMomentAnchor(&negative, &denominator, anchorBits);
  } else {
    addFractionalMomentAnchor(&positive, &denominator, anchorBits);
  }
  let centeredMeanWord = roundSignedFractionalFirstMoment(&positive, &negative, &denominator);
  return FractionalFirstMoment(meanWord, bitcast<f32>(centeredMeanWord));
}
fn reduceScaledMoment(start: u32, end: u32, centeredMean: f32, mean: f32, useRecoveredMean: bool) -> MomentScale {
  var exponent = -512i; // Below the exponent of any three nonzero float32 factors.
  var partials: array<f32, ${K}>;
  // Find a shared scale, then sum in the same stripes and tree as the ordinary reduction.
  for (var reductionPass = 0u; reductionPass < 2u; reductionPass++) {
    for (var cursor = start; cursor < end; cursor++) {
      let originalIndex = indices[indicesOffset + cursor];
      let record = recordsOffset + originalIndex * ${W}u;
      let observationWeight = bitcast<f32>(records[record + 5u]);
      if (records[record + 4u] != 1u || observationWeight <= 0.0) { continue; }
      var difference = centeredValues[centeredValuesOffset + originalIndex] - centeredMean;
      if (useRecoveredMean) { difference = bitcast<f32>(records[record + 2u]) - mean; }
      let term = getWeightedSquare(observationWeight, difference);
      if (!isFiniteValue(term.fraction)) { return term; }
      if (term.fraction == 0.0) { continue; }
      if (reductionPass == 0u) {
        exponent = max(exponent, term.exponent);
      } else {
        let exponentGap = term.exponent - exponent;
        // Even combined, terms this far below the largest cannot affect the reduced float32.
        if (exponentGap < -126i) { continue; }
        let scale = bitcast<f32>(u32(exponentGap + 127i) << 23u);
        partials[(cursor - start) % ${K}u] += term.fraction * scale;
      }
    }
  }
  for (var stride = ${K/2}u; stride > 0u; stride /= 2u) {
    for (var partial = 0u; partial < stride; partial++) {
      partials[partial] += partials[partial + stride];
    }
  }
  return MomentScale(partials[0], exponent);
}
fn divideScaledMoment(moment: MomentScale, divisor: f32) -> f32 {
  if (moment.fraction == 0.0 || !isFiniteValue(moment.fraction)) { return moment.fraction; }
  let signBits = bitcast<u32>(moment.fraction) & 0x80000000u;
  let numerator = getMomentScale(moment.fraction);
  let denominator = getMomentScale(divisor);
  let exponent = moment.exponent + numerator.exponent - denominator.exponent;
  if (exponent < -150i) { return bitcast<f32>(signBits); }
  if (exponent < -126i || (exponent == -126i && numerator.fraction < denominator.fraction)) {
    // Divide in units of 2^-149. An integer remainder rounds ties to even without double
    // rounding the quotient or asking the device to perform subnormal arithmetic.
    let unitsExponent = exponent + 149i;
    let dividend = (bitcast<u32>(numerator.fraction) & 0x007fffffu) | 0x00800000u;
    let divisorBits = (bitcast<u32>(denominator.fraction) & 0x007fffffu) | 0x00800000u;
    let scaledDivisor = divisorBits << u32(max(0i, -unitsExponent));
    var quotient = dividend / scaledDivisor;
    var remainder = dividend % scaledDivisor;
    for (var bit = 0i; bit < unitsExponent; bit++) {
      quotient <<= 1u;
      remainder <<= 1u;
      if (remainder >= scaledDivisor) {
        quotient += 1u;
        remainder -= scaledDivisor;
      }
    }
    let twiceRemainder = 2u * remainder;
    let roundUp = twiceRemainder > scaledDivisor || (twiceRemainder == scaledDivisor && (quotient & 1u) != 0u);
    return bitcast<f32>(signBits | (quotient + select(0u, 1u, roundUp)));
  }
  let ratio = getMomentScale(numerator.fraction / denominator.fraction);
  let resultExponent = exponent + ratio.exponent;
  if (resultExponent > 127i) {
    var infinityBits = 0x7f800000u;
    return bitcast<f32>(signBits | infinityBits);
  }
  let significand = bitcast<u32>(ratio.fraction) & 0x007fffffu;
  return bitcast<f32>(signBits | significand | (u32(resultExponent + 127i) << 23u));
}`,body:`let start = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
  var status = select(1u, 0u, control[controlOffset + 1u] != 0u && zoneValidity[zoneValidityOffset + index] != 0u);
  if (control[controlOffset + 2u] != 0u) { status |= 2u; }
  var covered = 0.0; var validArea = 0.0; var weight = 0.0; var squaredWeight = 0.0; var centeredSum = 0.0; var centeredPartials: array<f32, ${K}>; var supportPartials: array<vec4<f32>, ${K}>; var anchor = 0.0;
  var firstMomentUnderflow = false;
  var centeringLostPrecision = false;
  var validCellCount = 0u; var uniqueCount = 0u; var previousValue = 0.0; var previousCell = 0xffffffffu;
  for (var cursor = start; cursor < end; cursor++) {
    let base = recordsOffset + indices[indicesOffset + cursor] * ${W}u;
    let cell = records[base + 1u]; let flags = records[base + 4u];
    if (flags == 2u || (cursor > start && cell == previousCell)) { status |= 2u; }
    previousCell = cell;
    if (flags == 2u) { continue; }
    let partial = (cursor - start) % ${K}u;
    let fraction = bitcast<f32>(records[base + 3u]); let area = bitcast<f32>(records[base + 6u]); supportPartials[partial].x += fraction * area;
    if (flags != 1u) { continue; }
    supportPartials[partial].y += fraction * area;
    let observationWeight = bitcast<f32>(records[base + 5u]);
    if (observationWeight <= 0.0) { continue; }
    let value = bitcast<f32>(records[base + 2u]);
    if (uniqueCount == 0u) { anchor = value; }
    if (uniqueCount == 0u || value != previousValue) { uniqueCount++; }
    previousValue = value; validCellCount++; supportPartials[partial].z += observationWeight; supportPartials[partial].w += observationWeight * observationWeight;
    let centered = centeredValues[centeredValuesOffset + indices[indicesOffset + cursor]];
    centeredPartials[partial] += observationWeight * centered;
    if (centered + anchor != value) { centeringLostPrecision = true; }
    if ((bitcast<u32>(centered) & 0x7fffffffu) != 0u &&
        (bitcast<u32>(observationWeight * centered) & 0x7fffffffu) < 0x00800000u) {
      firstMomentUnderflow = true;
    }
  }
  for (var stride = ${K/2}u; stride > 0u; stride /= 2u) { for (var partial = 0u; partial < stride; partial++) { centeredPartials[partial] += centeredPartials[partial + stride]; supportPartials[partial] += supportPartials[partial + stride]; } }
  centeredSum = centeredPartials[0]; covered = supportPartials[0].x; validArea = supportPartials[0].y; weight = supportPartials[0].z; squaredWeight = supportPartials[0].w;
  var centeredMean = 0.0; var mean = missingValue(index); var populationVariance = missingValue(index); var sampleVariance = missingValue(index); var effectiveSupport = 0.0;
  if (weight > 0.0) { centeredMean = centeredSum / weight; mean = anchor + centeredMean; }
  var meanWord = bitcast<u32>(mean);
  var useRecoveredMean = false;
  var recoveredCenteredMean = false;
  // Nonnegative sums avoid cancellation within each stripe. Bound their rounding by the
  // longest stripe plus the tree depth, with four extra steps for centering, the product
  // and division. Four unit roundoffs per step cover both sums and their ratio near zero.
  let stripeLength = (end - start + 255u) / ${K}u;
  let cancellationBound = f32(stripeLength + ${Math.log2(K)+4}u) * ${2**-22};
  let anchorCancellation = anchor != 0.0 && abs(mean) <= abs(anchor) * cancellationBound;
  if ((status & 3u) == 0u && isFiniteValue(weight) && weight > 0.0 && isFiniteValue(mean) &&
      (firstMomentUnderflow || anchorCancellation)) {
    let recoverCentered = firstMomentUnderflow && !anchorCancellation && anchor != 0.0;
    let recovered = reduceExactFirstMoment(start, end, select(0.0, anchor, recoverCentered));
    let exactMean = bitcast<f32>(recovered.meanWord);
    // A flushed weighted product can hide anchor cancellation in the ordinary estimate.
    // In that case subtract the recovered mean in the original coordinates so a rounded
    // centered mean cannot erase the dominant observation's residual.
    recoveredCenteredMean = recoverCentered && abs(exactMean) > abs(anchor) * cancellationBound;
    if (recoveredCenteredMean) {
      centeredMean = recovered.centeredMean;
    } else {
      useRecoveredMean = firstMomentUnderflow || centeringLostPrecision || recovered.meanWord != meanWord;
    }
    meanWord = recovered.meanWord;
    mean = exactMean;
  }
  var denominator = 0.0;
  if (weight > 0.0) { denominator = weight - squaredWeight / weight; }
  let usePairs = validCellCount >= 2u && needsWeightPairs(weight, squaredWeight, denominator);
  let weightSquare = weight * weight;
  let scaleEffectiveSupport = weight > 0.0 && isFiniteValue(weight) &&
    (!isFiniteValue(weightSquare) || bitcast<u32>(squaredWeight) < 0x00800000u);
  var momentPartials: array<f32, ${K}>;
  var momentUnderflow = false;
  // Reuse the support scratch for pair weight/denominator and normalized squared weights.
  if (usePairs || scaleEffectiveSupport) {
    for (var partial = 0u; partial < ${K}u; partial++) { supportPartials[partial] = vec4<f32>(0.0); }
  }
  for (var cursor = start; cursor < end; cursor++) {
    let base = recordsOffset + indices[indicesOffset + cursor] * ${W}u;
    let observationWeight = bitcast<f32>(records[base + 5u]);
    if (records[base + 4u] != 1u || observationWeight <= 0.0) { continue; }
    let value = bitcast<f32>(records[base + 2u]);
    var difference = centeredValues[centeredValuesOffset + indices[indicesOffset + cursor]] - centeredMean;
    if (useRecoveredMean) { difference = value - mean; }
    // An observation distinct from the rounded mean cannot have a zero exact residual.
    // Refuse this precision-limit case when the underflow path had to use anchored offsets.
    if (recoveredCenteredMean && difference == 0.0 && value != mean) { status |= 16u; }
    let partial = (cursor - start) % ${K}u;
    momentPartials[partial] += observationWeight * difference * difference;
    let weightedDifference = observationWeight * difference;
    let moment = weightedDifference * difference;
    if ((bitcast<u32>(difference) & 0x7fffffffu) != 0u &&
        ((bitcast<u32>(weightedDifference) & 0x7fffffffu) < 0x00800000u || bitcast<u32>(moment) < 0x00800000u)) {
      momentUnderflow = true;
    }
    if (usePairs) {
      let previous = WeightPairs(supportPartials[partial].x, supportPartials[partial].y);
      let merged = mergeWeightPairs(previous, WeightPairs(observationWeight, 0.0), weight);
      supportPartials[partial].x = merged.weight;
      supportPartials[partial].y = merged.denominator;
    }
    if (scaleEffectiveSupport) {
      let relativeWeight = observationWeight / weight;
      supportPartials[partial].z += relativeWeight * relativeWeight;
    }
  }
  for (var stride = ${K/2}u; stride > 0u; stride /= 2u) {
    for (var partial = 0u; partial < stride; partial++) {
      momentPartials[partial] += momentPartials[partial + stride];
      if (usePairs) {
        let first = supportPartials[partial];
        let second = supportPartials[partial + stride];
        let merged = mergeWeightPairs(WeightPairs(first.x, first.y), WeightPairs(second.x, second.y), weight);
        supportPartials[partial].x = merged.weight;
        supportPartials[partial].y = merged.denominator;
      }
      if (scaleEffectiveSupport) {
        supportPartials[partial].z += supportPartials[partial + stride].z;
      }
    }
  }
  let secondMoment = momentPartials[0];
  if (weight > 0.0) {
    populationVariance = secondMoment / weight;
    if (scaleEffectiveSupport) { effectiveSupport = 1.0 / supportPartials[0].z; }
    else { effectiveSupport = weightSquare / squaredWeight; }
    if (usePairs) { denominator = supportPartials[0].y; }
    let hasSampleSupport = validCellCount >= 2u && denominator > 0.0;
    if (hasSampleSupport) { sampleVariance = secondMoment / denominator; }
    if (momentUnderflow && isFiniteValue(weight)) {
      let scaledMoment = reduceScaledMoment(start, end, centeredMean, mean, useRecoveredMean);
      populationVariance = divideScaledMoment(scaledMoment, weight);
      if (hasSampleSupport && isFiniteValue(denominator)) {
        sampleVariance = divideScaledMoment(scaledMoment, denominator);
      }
    }
    if (!isFiniteValue(mean) || !isFiniteValue(populationVariance) || !isFiniteValue(effectiveSupport) || !isFiniteValue(weight) || !isFiniteValue(squaredWeight) || (validCellCount >= 2u && denominator > 0.0 && !isFiniteValue(sampleVariance))) { status |= 16u; }
  } else { status |= 4u; }
  if (validCellCount < 2u || denominator <= 0.0) { status |= 8u; }
  if (!isFiniteValue(covered) || !isFiniteValue(validArea)) { status |= 16u; }
  let complete = (status & 3u) == 0u;
  let valid = (status & 23u) == 0u;
  let base = summaryOffset + index * ${G}u;
  let missing = bitcast<u32>(missingValue(index));
  // Publish the float32 words verbatim, including any subnormal variances.
  summary[base] = select(missing, meanWord, valid);
  summary[base + 1u] = select(missing, bitcast<u32>(populationVariance), valid);
  summary[base + 2u] = select(missing, bitcast<u32>(sampleVariance), valid);
  summary[base + 3u] = select(missing, bitcast<u32>(effectiveSupport), complete && (status & 16u) == 0u);
  summary[base + 4u] = select(missing, bitcast<u32>(weight), complete);
  summary[base + 5u] = select(missing, bitcast<u32>(squaredWeight), complete);
  summary[base + 6u] = select(missing, bitcast<u32>(covered), complete);
  summary[base + 7u] = select(missing, bitcast<u32>(validArea), complete);
  summary[base + 8u] = bitcast<u32>(f32(valid)); summary[base + 9u] = bitcast<u32>(f32(status));
  summary[base + 10u] = bitcast<u32>(f32(uniqueCount)); summary[base + 11u] = bitcast<u32>(previousValue);`}),m(e,{id:`${r}-quantiles`,operation:U,invocationCount:s*c.length,bindings:[{name:`records`,view:A,type:`u32`,access:`read`},{name:`indices`,view:Z.sortedIndices,type:`u32`,access:`read`},{name:`offsets`,view:H,type:`u32`,access:`read`},{name:`summary`,view:Y,type:`f32`,access:`read`},{name:`probabilities`,view:c,type:`f32`,access:`read`},{name:`quantiles`,view:o.quantiles,type:`f32`,access:`read_write`},{name:`validity`,view:o.quantileValidity,type:`u32`,access:`read_write`}],declarations:J,body:`let zone = index / ${c.length}u; let probability = probabilities[probabilitiesOffset + index % ${c.length}u];
  let base = summaryOffset + zone * ${G}u;
  let valid = summary[base + 8u] != 0.0 && isFiniteValue(probability) && probability >= 0.0 && probability <= 1.0;
  var result = missingValue(index);
  if (valid && probability == 1.0) { result = summary[base + 11u]; } else if (valid) {
    let distinctCount = summary[base + 10u]; let totalWeight = summary[base + 4u];
    let quantilePosition = probability * (distinctCount - 1.0) * totalWeight;
    var cursor = offsets[offsetsOffset + zone]; let end = offsets[offsetsOffset + zone + 1u];
    var cumulativeWeight = 0.0; var distinctIndex = 0u; var previousPosition = 0.0; var previousValue = 0.0;
    while (cursor < end) {
      var record = recordsOffset + indices[indicesOffset + cursor] * ${W}u;
      if (records[record + 4u] != 1u || bitcast<f32>(records[record + 5u]) <= 0.0) { cursor++; continue; }
      let value = bitcast<f32>(records[record + 2u]); var groupWeight = 0.0;
      while (cursor < end) {
        record = recordsOffset + indices[indicesOffset + cursor] * ${W}u;
        if (bitcast<f32>(records[record + 2u]) != value) { break; }
        if (records[record + 4u] == 1u) { groupWeight += bitcast<f32>(records[record + 5u]); }
        cursor++;
      }
      ${i.quantileMethod===`inverse-cdf`?`if (cumulativeWeight + groupWeight >= probability * totalWeight) { result = value; break; }`:``}
      let position = f32(distinctIndex) * groupWeight + (distinctCount - 1.0) * cumulativeWeight;
      if (${i.quantileMethod===`inverse-cdf`?`false`:`true`} && distinctIndex > 0u && quantilePosition <= position) {
        result = previousValue + (value - previousValue) * ((quantilePosition - previousPosition) / (position - previousPosition)); break;
      }
      result = value; previousValue = value; previousPosition = position;
      cumulativeWeight += groupWeight; distinctIndex++;
    }
  }
  quantiles[quantilesOffset + index] = result; validity[validityOffset + index] = u32(valid && isFiniteValue(result));`})],$=[o.mean,o.populationVariance,o.sampleVariance,o.effectiveSampleSizes,o.weightSum,o.squaredWeightSum,o.coveredArea,o.validArea];for(let t=0;t<$.length;t+=4){let n=$.slice(t,t+4);Q.push(m(e,{id:`${r}-publish-${t}`,operation:U,invocationCount:s,bindings:[{name:`summary`,view:Y,type:`u32`,access:`read`},...n.map((e,t)=>({name:`column${t}`,view:e,type:`u32`,access:`read_write`}))],body:n.map((e,n)=>`column${n}[column${n}Offset + index] = summary[summaryOffset + index * ${G}u + ${t+n}u];`).join(`
`)}))}Q.push(m(e,{id:`${r}-publish-status`,operation:U,invocationCount:s,bindings:[{name:`summary`,view:Y,type:`f32`,access:`read`},{name:`validity`,view:o.validity,type:`u32`,access:`read_write`},{name:`status`,view:o.status,type:`u32`,access:`read_write`}],body:`validity[validityOffset + index] = u32(summary[summaryOffset + index * ${G}u + 8u]);
  status[statusOffset + index] = u32(summary[summaryOffset + index * ${G}u + 9u]);`}));for(let[t,n]of f){let i=N[t];Q.push(m(e,{id:`${r}-publish-${t}`,operation:U,invocationCount:s,bindings:[{name:`summary`,view:Y,type:`f32`,access:`read`},{name:`zoneFlag`,view:n,type:`u32`,access:`read_write`}],body:`let packedStatus = u32(summary[summaryOffset + index * ${G}u + 9u]);
  zoneFlag[zoneFlagOffset + index] = u32((packedStatus & ${i}u) != 0u);`}))}return Q}};function X(e){return[...w(e.input),...c(e.coverage),e.probabilities,e.observationWeights,e.cellAreas,e.parameters].filter(e=>!!e)}export{B as n,V as r,Y as t};