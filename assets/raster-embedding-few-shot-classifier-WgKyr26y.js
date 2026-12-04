const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=["assets/dist-DkmyNt-b.js","assets/rolldown-runtime-XKyaHtl9.js","assets/log-BMgvstbw.js","assets/stats-Cz9pXuAr.js","assets/webgpu-B_YcKYci.js","assets/preload-helper-Ehsq8Wa4.js","assets/wgsl-interface-scan-BrL43Z2M.js","assets/computation-pack-DrqF-gy8.js","assets/raster-utils-D69jkzq-.js","assets/construction-snapshot-DoJVhTks.js","assets/analysis-validation-error-CvcPbFHS.js","assets/model-tR2_a-vx.js","assets/gpu-contributor-utils-OuVhDNj4.js","assets/ladder-coordinator-5Xixc_cf.js","assets/packed-readback-DQonB8Q8.js","assets/common-BvC4CAOY.js"])))=>i.map(i=>d[i]);
import{n as e}from"./rolldown-runtime-XKyaHtl9.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{D as n,I as r,M as i,N as a,O as o,_ as s,i as c,j as l,v as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,c as p,t as m}from"./raster-embedding-common-D8pfdFa1.js";import{b as h}from"./spatial-context-DmS4L1rK.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{n as v}from"./raster-grid-metadata-DO6MhI3g.js";import{r as y}from"./raster-storage-preflight-7PdhsIKy.js";import{t as b}from"./gpu-sort-DJW-ayr2.js";import{t as ee}from"./gpu-similarity-search-PfFPTnbJ.js";import{C as x,o as S,s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as te}from"./binary-search-wgsl-KqEjkes6.js";import{s as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as T}from"./raster-kernel-utils-DFXVd3el.js";import{r as E}from"./fixed-point-accumulator-UHrsJ1AF.js";import{p as D,s as O}from"./wgsl-common-BKrfDSni.js";import{acquireGpuSlot as k}from"./device-t_w3Ljv7.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as j,N as ne,V as re}from"./pointer-overlay-BrluZLp7.js";import{Qo as M}from"./entry-preview-BpX85BBF.js";import{t as N}from"./preload-helper-Ehsq8Wa4.js";var P=2**20,F=1024,ie=2**28,I=`embedding-few-shot-classifier`,L=2**-126,R=2**126,z=8388608,B=2122317824;function V(e={}){let{temperature:n=.1,editCount:r=0,reset:i=!1}=e,a=Math.fround(n);d(I,`temperature`,n),t(I,a>=L&&a<=R,`temperature must round to float32 in [2^-126, 2^126]`),s(I,`editCount`,r,0,4294967295),t(I,typeof i==`boolean`,`reset must be boolean`);let o=new Uint32Array(3);return new Float32Array(o.buffer)[0]=a,o[1]=r,o[2]=Number(i),o}function ae(e,t,n,r){return oe(I,e,t,n,r).wordCount}function oe(e,t,n,r,i){s(e,`pixelCount`,t,1,P),p(e,t,n,m),s(e,`classCount`,r,1,32),s(e,`labelCapacity`,i,1,F);let a=2+r,o=a+r*n*9,c=o+i;return{sumsBase:a,slotPixelsBase:o,pixelOccupancyBase:c,wordCount:c+t}}function se(e,n){let{affine:r}=n;t(e,r.length===6&&r.every(Number.isFinite),`grid.affine must have six finite coefficients`);let[i,a,o,s,c,l]=r,u=i*c-a*s;t(e,u!==0&&Number.isFinite(u),`grid.affine must have a finite nonzero determinant`);let d=Math.fround(o),f=Math.fround(l),p=Float32Array.of(c/u,-a/u,-s/u,i/u,d,f,o-d,l-f);return t(e,p.every(Number.isFinite)&&p[0]*p[3]!==p[1]*p[2]&&p.subarray(0,4).every(e=>e===0||Math.abs(e)>=2**-126),`grid.affine inverse must have a nonsingular normal float32 linear part and finite float32 origin`),p}var ce=`
fn validTemperature(bits: u32) -> bool {
  return bits >= ${z}u && bits <= ${B}u;
}`,H=`
const MISSING: u32 = 0xffffffffu;
override EDIT_CAPACITY: u32;
fn getEditCount() -> u32 {
  return min(parameters[parametersOffset + 1u], EDIT_CAPACITY);
}`,le=`
${H}
${D}
override WIDTH: u32;
override HEIGHT: u32;
override DIMENSIONS: u32;
override PIXEL_CENTER_SHIFT: f32;

fn getPixelRow(position: vec2f) -> u32 {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return MISSING; }
  let originX = vec2f(affine[affineOffset + 4u], affine[affineOffset + 6u]);
  let originY = vec2f(affine[affineOffset + 5u], affine[affineOffset + 7u]);
  // The integer-backed split subtraction keeps the residual through cancellation at the origin.
  let worldOffset = vec2f(
    sub_fp64(vec2f(position.x, 0.0), originX).x,
    sub_fp64(vec2f(position.y, 0.0), originY).x
  );
  let pixel = vec2f(
    dot(vec2f(affine[affineOffset], affine[affineOffset + 1u]), worldOffset),
    dot(vec2f(affine[affineOffset + 2u], affine[affineOffset + 3u]), worldOffset)
  ) + vec2f(PIXEL_CENTER_SHIFT);
  if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return MISSING; }
  if (any(pixel < vec2f(0.0)) || any(pixel >= vec2f(f32(WIDTH), f32(HEIGHT)))) {
    return MISSING;
  }
  let cell = vec2u(floor(pixel));
  return cell.y * WIDTH + cell.x;
}`;function ue(e){return`
if (index >= getEditCount()) { return; }
var pixelRow = MISSING;
if (edits[editsOffset + index * 2u + 1u] != MISSING) {
  let positionBase = positionsOffset + index * 2u;
  pixelRow = getPixelRow(vec2f(positions[positionBase], positions[positionBase + 1u]));
  ${e?`if (pixelRow != MISSING && mask[maskOffset + pixelRow] == 0u) { pixelRow = MISSING; }`:``}
  if (pixelRow != MISSING) {
    let vectorBase = vectorsOffset + pixelRow * DIMENSIONS;
    for (var component = 0u; component < DIMENSIONS; component++) {
      if ((vectors[vectorBase + component] & 0x7f800000u) == 0x7f800000u) {
        pixelRow = MISSING;
        break;
      }
    }
  }
}
mappedPixels[mappedPixelsOffset + index] = pixelRow;`}var de=`
${H}
override LABEL_CAPACITY: u32;
override CLASS_COUNT: u32;
override SLOT_PIXELS_BASE: u32;
override PIXEL_OCCUPANCY_BASE: u32;
const CLASS_COUNTS_BASE: u32 = 2u;
`,fe=`
var invalidCount = 0u;
var dirtyClasses = select(0u, MISSING, parameters[parametersOffset + 2u] != 0u);
let pixelBase = stateWordsOffset + SLOT_PIXELS_BASE;
let occupancyBase = stateWordsOffset + PIXEL_OCCUPANCY_BASE;
let classBase = stateWordsOffset + CLASS_COUNTS_BASE;
for (var editIndex = 0u; editIndex < getEditCount(); editIndex++) {
  let editBase = editsOffset + editIndex * 2u;
  let slot = edits[editBase];
  let classIndex = edits[editBase + 1u];
  let newPixel = mappedPixels[mappedPixelsOffset + editIndex];
  let changeBase = changesOffset + editIndex * 4u;
  changes[changeBase] = 0u;
  changes[changeBase + 2u] = 0u;
  let remove = classIndex == MISSING;
  if (slot >= LABEL_CAPACITY || (!remove && (classIndex >= CLASS_COUNT || newPixel == MISSING))) {
    invalidCount++;
    continue;
  }

  let oldClassCode = memoryClasses[memoryClassesOffset + slot];
  let oldPixel = stateWords[pixelBase + slot];
  let newClassCode = select(classIndex + 1u, 0u, remove);
  if (oldClassCode == newClassCode && (remove || oldPixel == newPixel)) { continue; }

  if (oldClassCode != 0u) {
    let oldClass = oldClassCode - 1u;
    stateWords[classBase + oldClass]--;
    stateWords[occupancyBase + oldPixel]--;
    dirtyClasses |= 1u << oldClass;
    changes[changeBase] = oldClassCode;
    changes[changeBase + 1u] = oldPixel;
  }
  if (!remove) {
    stateWords[classBase + classIndex]++;
    stateWords[occupancyBase + newPixel]++;
    dirtyClasses |= 1u << classIndex;
    changes[changeBase + 2u] = newClassCode;
    changes[changeBase + 3u] = newPixel;
    stateWords[pixelBase + slot] = newPixel;
  }
  memoryClasses[memoryClassesOffset + slot] = newClassCode;
}
stateWords[stateWordsOffset + 0u] = dirtyClasses;
stateWords[stateWordsOffset + 1u] = invalidCount;`,pe=`
${H}
override DIMENSIONS: u32;
override SUMS_BASE: u32;
const SUM_WORD_COUNT: u32 = 9u;

fn updatePrototypeSum(classIndex: u32, component: u32, bits: u32, remove: bool) {
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }
  let shift = max(exponent, 1u) - 1u;
  let firstWord = shift / 32u;
  let firstBit = shift % 32u;
  let low = significand << firstBit;
  let high = (significand >> 1u) >> (31u - firstBit);
  let subtract = ((bits >> 31u) != 0u) != remove;
  let base = stateWordsOffset + SUMS_BASE + (classIndex * DIMENSIONS + component) * SUM_WORD_COUNT;
  var carry = 0u;
  for (var word = firstWord; word < SUM_WORD_COUNT; word++) {
    let magnitude = select(select(0u, high, word == firstWord + 1u), low, word == firstWord);
    let previous = stateWords[base + word];
    if (subtract) {
      let partial = previous - magnitude;
      stateWords[base + word] = partial - carry;
      carry = u32(previous < magnitude || partial < carry);
    } else {
      let partial = previous + magnitude;
      let sum = partial + carry;
      stateWords[base + word] = sum;
      carry = u32(partial < previous || sum < partial);
    }
    if (word >= firstWord + 1u && carry == 0u) { break; }
  }
}`,me=`
for (var editIndex = 0u; editIndex < getEditCount(); editIndex++) {
  let changeBase = changesOffset + editIndex * 4u;
  let oldClassCode = changes[changeBase];
  let newClassCode = changes[changeBase + 2u];
  if (oldClassCode != 0u) {
    let oldPixel = changes[changeBase + 1u];
    updatePrototypeSum(oldClassCode - 1u, index, vectors[vectorsOffset + oldPixel * DIMENSIONS + index], true);
  }
  if (newClassCode != 0u) {
    let newPixel = changes[changeBase + 3u];
    let value = vectors[vectorsOffset + newPixel * DIMENSIONS + index];
    let slot = edits[editsOffset + editIndex * 2u];
    updatePrototypeSum(newClassCode - 1u, index, value, false);
    memoryVectors[memoryVectorsOffset + slot * DIMENSIONS + index] = value;
  }
}`,he=`
${E}
override DIMENSIONS: u32;
override SUMS_BASE: u32;
const SUM_WORD_COUNT: u32 = 9u;

fn getPrototypeMeanBits(componentRow: u32, count: u32) -> u32 {
  let base = stateWordsOffset + SUMS_BASE + componentRow * SUM_WORD_COUNT;
  let negative = (stateWords[base + SUM_WORD_COUNT - 1u] >> 31u) != 0u;
  var firstNonzero = 0u;
  if (negative) {
    // Negation leaves the lower zero words alone and complements the words above this one.
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      if (stateWords[base + word] != 0u) {
        firstNonzero = word;
        break;
      }
    }
  }
  var highestWord = 0u;
  var high = 0u;
  var low = 0u;
  var sticky = false;
  var remainder = 0u;
  for (var wordsLeft = SUM_WORD_COUNT; wordsLeft > 0u; wordsLeft--) {
    let word = wordsLeft - 1u;
    var part = stateWords[base + word];
    if (negative) {
      if (word > firstNonzero) { part = ~part; }
      else if (word == firstNonzero) { part = 0u - part; }
    }

    // Long division with base-2^16 digits. Each dividend fits in u32 since count <= 1024.
    let upperDividend = (remainder << 16u) | (part >> 16u);
    let lowerDividend = ((upperDividend % count) << 16u) | (part & 0xffffu);
    let quotientWord = ((upperDividend / count) << 16u) | (lowerDividend / count);
    remainder = lowerDividend % count;

    if (high == 0u) {
      if (quotientWord != 0u) {
        highestWord = word;
        high = quotientWord;
      }
    } else if (word + 1u == highestWord) {
      low = quotientWord;
    } else {
      sticky = sticky || quotientWord != 0u;
    }
  }

  let sign = select(0u, 0x80000000u, negative);
  if (highestWord == 0u && high <= 0xffffffu) {
    let twiceRemainder = remainder * 2u;
    let roundUp = twiceRemainder > count || (twiceRemainder == count && (high & 1u) != 0u);
    // The integer quotient is already in float32 encoding through the first normal binade.
    return sign | (high + u32(roundUp));
  }

  let highestBit = firstLeadingBit(high);
  let shift = highestWord * 32u + highestBit - 23u;
  let compact = select(vec3u(high, 0u, 0u), vec3u(low, high, 0u), highestWord != 0u);
  let localShift = highestBit + select(0u, 32u, highestWord != 0u) - 23u;
  let significand = shiftFixedPointRight(compact, localShift);
  let roundBit = getFixedPointBit(compact, localShift - 1u) != 0u;
  let beyondHalf = sticky || remainder != 0u || hasFixedPointBitsBelow(compact, localShift - 1u);
  let roundUp = roundBit && (beyondHalf || (significand & 1u) != 0u);
  // Adding the leading bit sets the biased exponent. A rounded carry advances it as needed.
  return sign | ((shift << 23u) + significand + u32(roundUp));
}`,ge=`
let classIndex = index / DIMENSIONS;
let dirtyClasses = stateWords[stateWordsOffset + 0u];
if ((dirtyClasses & (1u << classIndex)) == 0u) { return; }
let count = stateWords[stateWordsOffset + 2u + classIndex];
if (index % DIMENSIONS == 0u) { classCounts[classCountsOffset + classIndex] = count; }
if (count == 0u) {
  prototypes[prototypesOffset + index] = 0x7fc00000u;
} else {
  prototypes[prototypesOffset + index] = getPrototypeMeanBits(index, count);
}`;function _e(e){return`
${O}
${ce}
const MISSING: u32 = 0xffffffffu;
const CLASS_COUNT: u32 = ${e}u;
override MATCH_COUNT: u32;

fn publishMissing(pixelRow: u32) {
  labels[labelsOffset + pixelRow] = MISSING;
  validity[validityOffset + pixelRow] = 0u;
  margin[marginOffset + pixelRow] = getQuietNaN();
  let probabilityBase = probabilitiesOffset + pixelRow * CLASS_COUNT;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    probabilities[probabilityBase + classIndex] = getQuietNaN();
  }
}`}function ve(e,t){return`
let temperatureBits = parameters[parametersOffset];
let matchBase = index * MATCH_COUNT;
if (!validTemperature(temperatureBits) || matchIds[matchIdsOffset + matchBase] == MISSING) {
  publishMissing(index);
  return;
}
let temperature = bitcast<f32>(temperatureBits);
let bestScore = clamp(matchScores[matchScoresOffset + matchBase], -1.0, 1.0);
var classWeights: array<f32, ${e}>;
var weightSum = 0.0;
for (var rank = 0u; rank < MATCH_COUNT; rank++) {
  let matchId = matchIds[matchIdsOffset + matchBase + rank];
  if (matchId == MISSING) { break; }
  let classIndex = ${t?`memoryClasses[memoryClassesOffset + matchId] - 1u`:`matchId`};
  let score = clamp(matchScores[matchScoresOffset + matchBase + rank], -1.0, 1.0);
  // -(1 - score) - (-(1 - bestScore)) = score - bestScore.
  let weight = exp((score - bestScore) / temperature);
  classWeights[classIndex] += weight;
  weightSum += weight;
}

var bestClass = MISSING;
var bestWeight = 0.0;
var secondWeight = 0.0;
let probabilityBase = probabilitiesOffset + index * CLASS_COUNT;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  let weight = classWeights[classIndex];
  probabilities[probabilityBase + classIndex] = weight / weightSum;
  if (weight > bestWeight) {
    secondWeight = bestWeight;
    bestWeight = weight;
    bestClass = classIndex;
  } else {
    secondWeight = max(secondWeight, weight);
  }
}
labels[labelsOffset + index] = ${t?`bestClass`:`matchIds[matchIdsOffset + matchBase]`};
validity[validityOffset + index] = 1u;
margin[marginOffset + index] = (bestWeight - secondWeight) / weightSum;`}var U=`GPUEmbeddingFewShotClassifier`,ye=64;function be(e,t,n,r,i,a){let{dimensions:o,classCount:s,labelCapacity:l,editCapacity:u,vectors:d,mask:p,state:m,output:h}=n,_=n.method===`knn`,v=n.neighborCount??s,y=T(`parameters`,n.parameters),E={...T(`vectors`,d),type:`u32`},D=T(`edits`,n.edits),O=m.words,k=m.memoryClasses,A=m.memoryVectors,j=g(e,`${t}-mapped-pixels`,`uint32`,u),ne=g(e,`${t}-changes`,`uint32`,u*4),re=w(e,`${t}-affine`,a),M=S(e,{id:`${t}-reset-dispatch`,operation:U,shapes:[[i.wordCount,ye]]}),N=[...re.nodes,C(e,{id:`${t}-select-reset`,operation:U,invocationCount:1,bindings:[y,M.binding],body:`
if (parameters[parametersOffset + 2u] != 0u) {
  ${M.armWGSL}
} else {
  ${M.disarmWGSL}
}`}),C(e,{id:`${t}-reset`,operation:U,invocationCount:i.wordCount,workgroupSize:ye,...M.getGate(0),bindings:[T(`stateWords`,O,!0),T(`memoryClasses`,k,!0)],declarations:`override LABEL_CAPACITY: u32;`,constants:{LABEL_CAPACITY:l},body:`
stateWords[stateWordsOffset + index] = 0u;
if (index < LABEL_CAPACITY) { memoryClasses[memoryClassesOffset + index] = 0u; }`}),C(e,{id:`${t}-map-edits`,operation:U,invocationCount:u,bindings:[y,T(`affine`,re.parameters),T(`positions`,n.positions),D,E,...p?[T(`mask`,p)]:[],T(`mappedPixels`,j,!0)],declarations:le,modules:[x],constants:{EDIT_CAPACITY:u,WIDTH:n.grid.width,HEIGHT:n.grid.height,DIMENSIONS:o,PIXEL_CENTER_SHIFT:n.grid.pixelInterpretation===`point`?.5:0},body:ue(p!==void 0)}),C(e,{id:`${t}-commit-edits`,operation:U,invocationCount:1,bindings:[y,D,T(`mappedPixels`,j),T(`stateWords`,O,!0),T(`memoryClasses`,k,!0),T(`changes`,ne,!0)],declarations:de,constants:{EDIT_CAPACITY:u,LABEL_CAPACITY:l,CLASS_COUNT:s,SLOT_PIXELS_BASE:i.slotPixelsBase,PIXEL_OCCUPANCY_BASE:i.pixelOccupancyBase},body:fe}),C(e,{id:`${t}-apply-deltas`,operation:U,invocationCount:o,bindings:[y,D,E,T(`changes`,ne),T(`stateWords`,O,!0),{...T(`memoryVectors`,A,!0),type:`u32`}],declarations:pe,constants:{EDIT_CAPACITY:u,DIMENSIONS:o,SUMS_BASE:i.sumsBase},body:me}),C(e,{id:`${t}-publish-prototypes`,operation:U,invocationCount:s*o,bindings:[T(`stateWords`,O),{...T(`prototypes`,h.prototypes,!0),type:`u32`},T(`classCounts`,h.classCounts,!0)],declarations:he,constants:{DIMENSIONS:o,SUMS_BASE:i.sumsBase},body:ge})],P=g(e,`${t}-match-ids`,`uint32`,r*v),F=g(e,`${t}-match-scores`,`float32`,r*v),ie=g(e,`${t}-match-counts`,`uint32`,r),I=new ee({id:`${t}-similarity`,dataset:_?f(A,l,o,k):f(h.prototypes,s,o,h.classCounts),queries:f(d,r,o,p),outputIds:P,outputScores:F,resultCounts:ie,k:v,metric:`cosine`,tileSize:256});N.push(...c(e,()=>I.addToGraph(e)),C(e,{id:`${t}-classify`,operation:U,invocationCount:r,bindings:[y,T(`matchIds`,P),T(`matchScores`,F),..._?[T(`memoryClasses`,k)]:[],T(`labels`,h.labels,!0),T(`probabilities`,h.probabilities,!0),T(`margin`,h.margin,!0),T(`validity`,h.validity,!0)],declarations:_e(s),constants:{MATCH_COUNT:v},body:ve(s,_)}));let L=g(e,`${t}-margin-keys`,`uint32`,r),R=g(e,`${t}-pixel-rows`,`uint32`,r),z=g(e,`${t}-sorted-keys`,`uint32`,r),B=g(e,`${t}-sorted-rows`,`uint32`,r),V=h.suggestions;return N.push(C(e,{id:`${t}-rank-keys`,operation:U,invocationCount:r,bindings:[T(`stateWords`,O),T(`margin`,h.margin),T(`validity`,h.validity),T(`keys`,L,!0),T(`pixelRows`,R,!0)],declarations:`override PIXEL_OCCUPANCY_BASE: u32;`,constants:{PIXEL_OCCUPANCY_BASE:i.pixelOccupancyBase},body:`
var key = 0xffffffffu;
if (validity[validityOffset + index] != 0u && stateWords[stateWordsOffset + PIXEL_OCCUPANCY_BASE + index] == 0u) {
  let value = margin[marginOffset + index];
  key = select(0u, bitcast<u32>(value), value > 0.0);
}
keys[keysOffset + index] = key;
pixelRows[pixelRowsOffset + index] = index;`}),...new b({id:`${t}-sort-uncertainty`,keys:L,values:R,outputKeys:z,outputValues:B}).getCommandNodes(e),C(e,{id:`${t}-publish-suggestions`,operation:U,invocationCount:V.ids.length,bindings:[T(`sortedKeys`,z),T(`sortedRows`,B),T(`suggestionIds`,V.ids,!0),T(`suggestionCount`,V.status.count,!0),T(`requiredCount`,V.status.requiredCount,!0),T(`overflow`,V.status.overflow,!0)],declarations:`override PIXEL_COUNT: u32;
override SUGGESTION_CAPACITY: u32;
${te(`sortedKeys`)}`,constants:{PIXEL_COUNT:r,SUGGESTION_CAPACITY:V.ids.length},body:`
let eligible = sortedKeys[sortedKeysOffset + index] != 0xffffffffu;
suggestionIds[suggestionIdsOffset + index] = select(0xffffffffu, sortedRows[sortedRowsOffset + index], eligible);
if (index == 0u) {
  let available = lowerBoundSortedKeys(0u, PIXEL_COUNT, 0xffffffffu);
  suggestionCount[suggestionCountOffset] = min(available, SUGGESTION_CAPACITY);
  requiredCount[requiredCountOffset] = available;
  overflow[overflowOffset] = u32(available > SUGGESTION_CAPACITY);
}`}),C(e,{id:`${t}-publish-status`,operation:U,invocationCount:1,bindings:[y,T(`stateWords`,O),T(`suggestionOverflow`,V.status.overflow),T(`invalidCount`,h.status.invalidCount,!0),T(`candidateOverflow`,h.status.candidateOverflow,!0),T(`complete`,h.status.complete,!0)],declarations:`override EDIT_CAPACITY: u32;
${ce}`,constants:{EDIT_CAPACITY:u},body:`
let rejected = stateWords[stateWordsOffset + 1u];
let lost = parameters[parametersOffset + 1u] > EDIT_CAPACITY;
let suggestionsLost = suggestionOverflow[suggestionOverflowOffset] != 0u;
invalidCount[invalidCountOffset] = rejected;
candidateOverflow[candidateOverflowOffset] = u32(lost);
complete[completeOffset] = u32(rejected == 0u && !lost && !suggestionsLost &&
  validTemperature(parameters[parametersOffset]));`})),N}var W=[`invalidCount`,`candidateOverflow`,`complete`],G=[`count`,`requiredCount`,`overflow`],xe=class{id;pixelCount;estimatedCommandNodeCount=171;props;inverseAffine;layout;views;commandNodes=new WeakMap;constructor(e){let n=_(e,[`id`,`grid`,`spatialContext`,`dimensions`,`classCount`,`labelCapacity`,`editCapacity`,`method`,`neighborCount`,`vectors`,`mask`,`positions`,`edits`,`parameters`,`state`,`output`]),i=n.id??`embedding-few-shot-classifier`;this.id=i,t(i,n.grid!=null,`grid must supply raster metadata`);let a=_(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);t(i,Array.isArray(a.affine),`grid.affine must have six finite coefficients`),t(i,a.levelZeroOrigin===void 0||Array.isArray(a.levelZeroOrigin),`grid.levelZeroOrigin must contain two finite coordinates`);let c=v(a);t(i,c.level===void 0||Number.isSafeInteger(c.level)&&c.level>=0,`grid.level must be a nonnegative safe integer`),t(i,c.levelZeroOrigin===void 0||c.levelZeroOrigin.length===2&&c.levelZeroOrigin.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`),s(i,`grid.width`,c.width,1,P),s(i,`grid.height`,c.height,1,P),t(i,c.pixelInterpretation===`area`||c.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let d=h(`${i} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`,`longitude-latitude`],metricsByCoordinateSpace:{planar:[`none`,`native`],"longitude-latitude":[`none`]}});this.pixelCount=c.width*c.height;let{dimensions:f,classCount:p,labelCapacity:m,editCapacity:g,neighborCount:y}=n;this.layout=oe(i,this.pixelCount,f,p,m),this.inverseAffine=se(i,c),s(i,`editCapacity`,g,1,32);let b=n.method===void 0?`prototype`:n.method;t(i,b===`prototype`||b===`knn`,`method must be prototype or knn`),b===`knn`?s(i,`neighborCount`,y??0,1,Math.min(m,16)):t(i,y===void 0,`neighborCount is only accepted for knn`);let ee=b===`knn`?m:p;o(i,`pixelCount times ${b===`knn`?`labelCapacity`:`classCount`} times dimensions`,this.pixelCount*ee*f,ie),t(i,n.state!=null,`state must supply words, memoryVectors and memoryClasses`);let x=_(n.state,[`words`,`memoryVectors`,`memoryClasses`]),S=Se(i,n.output);this.props={...n,grid:c,spatialContext:d,method:b,state:x,output:S};let C={vectors:n.vectors,mask:n.mask,positions:n.positions,edits:n.edits,parameters:n.parameters},te=[[`vectors`,C.vectors,this.pixelCount*f],[`positions`,C.positions,g*2]];for(let[e,t,n]of te)K(i,e,t,`float32`,n);C.mask!==void 0&&K(i,`mask`,C.mask,`uint32`,this.pixelCount),K(i,`edits`,C.edits,`uint32`,g*2),K(i,`parameters`,C.parameters,`uint32`,3);let w=[[`state.memoryVectors`,x.memoryVectors,m*f],[`output.probabilities`,S.probabilities,this.pixelCount*p],[`output.margin`,S.margin,this.pixelCount],[`output.prototypes`,S.prototypes,p*f]],T=[[`state.words`,x.words,this.layout.wordCount],[`state.memoryClasses`,x.memoryClasses,m],[`output.labels`,S.labels,this.pixelCount],[`output.validity`,S.validity,this.pixelCount],[`output.classCounts`,S.classCounts,p],...W.map(e=>[`output.status.${e}`,S.status[e],1]),...G.map(e=>[`output.suggestions.status.${e}`,S.suggestions.status[e],1])];for(let[e,t,n]of w)K(i,e,t,`float32`,n);for(let[e,t,n]of T)K(i,e,t,`uint32`,n);let E=S.suggestions.ids;l(E,[`uint32`],`${i} output.suggestions.ids`,i),s(i,`output.suggestions.ids.length`,E.length,1,this.pixelCount);let D=new Map;for(let[e,t]of Object.entries(C))t&&D.set(r(t),e);let O=[...w,...T,[`output.suggestions.ids`,E,E.length]];for(let[e,n]of O){let a=r(n),o=D.get(a);t(i,o===void 0,`${e} must use a distinct physical buffer from ${o}`),D.set(a,e)}for(let[e,n]of[[`state.words`,x.words],[`state.memoryVectors`,x.memoryVectors],[`state.memoryClasses`,x.memoryClasses],[`output.prototypes`,S.prototypes],[`output.classCounts`,S.classCounts]])t(i,!n.buffer.transient,`${e} must be imported persistent storage`);this.views=[n.vectors,n.positions,n.edits,n.parameters,...n.mask===void 0?[]:[n.mask],...O.map(([,e])=>e)],u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let{id:r,props:i,pixelCount:a}=this,s=i.neighborCount??i.classCount;n(r,e,this.views),o(r,`kernel storage binding count`,i.method===`knn`?8:7,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),y(e,r,this.views,{"similarity IDs or scores":4*a*s,"query metadata or sort columns":4*a,"label changes":16*i.editCapacity,"mapped pixels":4*i.editCapacity,"reset dispatch":12,"inverse affine":this.inverseAffine.byteLength});let c=be(e,r,i,a,this.layout,this.inverseAffine);return this.commandNodes.set(e,c),c}};function K(e,t,n,r,i){l(n,[r],`${e} ${t}`,e),a(e,t,n,i)}function Se(e,n){t(e,n!=null,`output must supply classification, prototypes, suggestions and status`);let r=_(n,[`labels`,`probabilities`,`margin`,`validity`,`prototypes`,`classCounts`,`suggestions`,`status`]);t(e,r.status!=null,`output.status must supply invalidCount, candidateOverflow and complete`),i(e,r.status,W,e=>`output.status.${String(e)} has no writer; supported fields are ${W.join(`, `)}`),t(e,r.suggestions!=null,`output.suggestions must supply ids and status`);let a=_(r.suggestions,[`ids`,`status`]);return t(e,a.status!=null,`output.suggestions.status must supply count, requiredCount and overflow`),i(e,a.status,G,e=>`output.suggestions.status.${String(e)} has no writer; supported fields are ${G.join(`, `)}`),{...r,status:_(r.status,W),suggestions:{...a,status:_(a.status,G)}}}var Ce=e({default:()=>Oe,mountFewShotCorrectionDemo:()=>ke}),q=48,J=32,Y=1536,X=2,Z=3,we=Uint32Array.of(0,0,1,1,2,2),Q=we.length,Te=12,Ee=[.24,.32],De=[Ee,[.1,.57],[.47,.24],[.54,.69],[.77,.28],[.89,.7]],$={columns:q,rows:J},Oe=A({parameters:M,rebuildOn:[`method`],caption:`Synthetic embeddings. Move one label. Small dots mark low-margin pixels to label next.`,createInputs({world:e}){let t=[0,0,e.width,1],n=new Float32Array(2*Y),r=new Float32Array(X*Y),i=new Float32Array(Y);for(let e=0;e<Y;e++){let a=e%q,o=Math.floor(e/q);n.set(re(q,J,t,a,o),2*e);let s=(a+.5)/q,c=(o+.5)/J,l=4.8*s+.75*Math.sin(8*c+6*s);r.set([Math.cos(l),Math.sin(l)],X*e),i[e]=Math.cos(l)}let a=ne(n),o=De.map(([t,n])=>a.nearest(e.width*t,1-n));return{width:e.width,centers:n,vectors:r,backdrop:i,pointIndex:a,seedPixels:o,movedPixel:o[0]}},build(e,t,{method:n}){let r=(t,n)=>e.allocate(t,`float32`,n).view,i=(t,n=1)=>e.allocate(t,`uint32`,n).view,a=e.allocate(`positions`,`float32`,2*Q),o=e.allocate(`sample-positions`,`float32x2`,Q),s=e.upload(`sample-classes`,`uint32`,we),c=Uint32Array.from(Array.from(we,(e,t)=>[t,e]).flat()),l=e.allocate(`controls`,`uint32`,3),u=e.allocate(`labels`,`uint32`,Y),d=e.allocate(`margin`,`float32`,Y),f=e.allocate(`suggestions`,`uint32`,Te);e.graph.add(new xe({grid:{width:q,height:J,affine:[t.width/q,0,0,0,-1/J,1],pixelInterpretation:`area`},dimensions:X,classCount:Z,labelCapacity:Q,editCapacity:Q,...n===1?{method:`knn`,neighborCount:3}:{method:`prototype`},vectors:e.upload(`vectors`,`float32`,t.vectors).view,positions:a.view,edits:e.upload(`edits`,`uint32`,c).view,parameters:l.view,state:{words:i(`state`,ae(Y,X,Z,Q)),memoryVectors:r(`memory-vectors`,Q*X),memoryClasses:i(`memory-classes`,Q)},output:{labels:u.view,probabilities:r(`probabilities`,Y*Z),margin:d.view,validity:i(`validity`,Y),prototypes:r(`prototypes`,6),classCounts:i(`class-counts`,Z),suggestions:{ids:f.view,status:{count:i(`suggestion-count`),requiredCount:i(`required-count`),overflow:i(`suggestion-overflow`)}},status:{invalidCount:i(`invalid-count`),candidateOverflow:i(`edit-overflow`),complete:i(`complete`)}}}));let p=-1;return{outputs:{backdrop:e.upload(`backdrop`,`float32`,t.backdrop),labels:u,margin:d,suggestions:f,samplePositions:o,sampleClasses:s},update({temperature:e}){let n=p<0,r=p!==t.movedPixel;if(n){let e=Float32Array.from([t.movedPixel,...t.seedPixels.slice(1)].flatMap(e=>[t.centers[2*e],t.centers[2*e+1]]));a.write(e),o.write(e)}else if(r){let e=t.centers.subarray(2*t.movedPixel,2*t.movedPixel+2);a.write(e),o.write(e)}l.write(V({temperature:e,reset:n,editCount:n?Q:Number(r)})),p=t.movedPixel}}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.suggestions.buffer.readAsync(),i=new Uint32Array(r.buffer,r.byteOffset,Te),a=new Float32Array(24),o=0;for(let t of i){if(t>=Y)break;a.set(e.centers.subarray(2*t,2*t+2),2*o++)}return{positions:n(`suggestion-positions`,`float32x2`,a),count:o}},interaction:{kind:`drag`,hint:`move one label`,rest:Ee,resolve(e,{inputs:t}){let n=j(t.pointIndex,e.x,e.y,t.movedPixel),r=n!==t.movedPixel;return t.movedPixel=n,{rerun:r,glyphs:[{shape:`crosshair`,at:[t.centers[2*n],t.centers[2*n+1]]}],readout:`Class 0 label · cell ${n%q+1}, ${Math.floor(n/q)+1}`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`raster`,...$,values:e.backdrop,range:[-1,1],context:!0},{layer:`raster`,...$,values:e.labels},{layer:`raster`,...$,values:e.margin,ramp:`grey`,range:[0,1],alpha:.48},...t?.count?[{layer:`dots`,positions:t.positions,count:t.count,radius:2.5,color:[...n.ink,1]}]:[],{layer:`dots`,positions:e.samplePositions,values:e.sampleClasses,radius:6,context:!0}]});async function ke(e,t){t.throwIfAborted();let n=await k(),r=[],i,a,o,s=async()=>{try{o?.(),await a?.destroy()}finally{try{for(let e of r)e.destroy();i?.destroy()}finally{n()}}};try{t.throwIfAborted();let[{Buffer:n,luma:c},{webgpuAdapter:l},{FewShotMapCorrectionLens:u,mountFewShotMapCorrectionLens:d}]=await Promise.all([N(()=>import(`./dist-DkmyNt-b.js`).then(e=>e.t),__vite__mapDeps([0,1,2,3])),N(()=>import(`./webgpu-B_YcKYci.js`),__vite__mapDeps([4,0,1,2,3,5,6])),N(()=>import(`./computation-pack-DrqF-gy8.js`),__vite__mapDeps([7,8,9,0,1,2,3,10,11,6,12,13,14,15]))]);t.throwIfAborted();let f=await c.createDevice({type:`webgpu`,adapters:[l]});return i=f,t.throwIfAborted(),a=new u(f,{classes:[`Forest`,`Water`,`Built`],temperature:1,bind(e){let t=(t,i,a,o)=>{let s=f.createBuffer({id:t,byteLength:a*4,usage:n.STORAGE|n.COPY_SRC|n.COPY_DST});return r.push(s),o&&s.write(o),e(t,s,i,a)},i=(e,n)=>t(e,`float32`,n),a=(e,n=1)=>t(e,`uint32`,n);return{grid:{width:3,height:2,affine:[0,2,10,-3,1,20],pixelInterpretation:`area`},dimensions:2,classCount:3,labelCapacity:4,editCapacity:6,vectors:t(`vectors`,`float32`,12,Float32Array.of(1,0,0,1,1,1,1,1,-1,0,1,0)),mask:t(`mask`,`uint32`,6,Uint32Array.of(1,1,1,1,1,0)),positions:i(`positions`,12),edits:a(`edits`,12),parameters:a(`parameters`,3),state:{words:a(`state`,ae(6,2,3,4)),memoryVectors:i(`memory-vectors`,8),memoryClasses:a(`memory-classes`,4)},output:{labels:a(`labels`,6),probabilities:i(`probabilities`,18),margin:i(`margin`,6),validity:a(`validity`,6),prototypes:i(`prototypes`,6),classCounts:a(`class-counts`,3),suggestions:{ids:a(`suggestions`,6),status:{count:a(`suggestion-count`),requiredCount:a(`required-count`),overflow:a(`suggestion-overflow`)}},status:{invalidCount:a(`invalid-count`),candidateOverflow:a(`edit-overflow`),complete:a(`complete`)}}}}}),await a.applyEdits(0,[{kind:`set-pixel`,slot:0,classIndex:0,pixelId:0},{kind:`set-pixel`,slot:1,classIndex:1,pixelId:1}]),t.throwIfAborted(),o=d(e,a),s}catch(e){throw await s(),e}}export{Oe as default,ke as mountFewShotCorrectionDemo,xe as n,V as r,Ce as t};