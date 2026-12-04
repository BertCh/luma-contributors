import{C as e,N as t,P as n,_ as r,j as i,v as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as s}from"./analysis-validation-error-CvcPbFHS.js";import{d as c,n as l,r as u}from"./construction-snapshot-DoJVhTks.js";import{a as d,i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{rt as p}from"./dist-DkmyNt-b.js";import{t as m}from"./gpu-sort-DJW-ayr2.js";import{a as h,o as g,s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as y}from"./wgsl-common-BKrfDSni.js";import{n as b}from"./define-run-CmSjKmXo.js";import{M as x,N as S}from"./pointer-overlay-BrluZLp7.js";import{n as C,o as w}from"./text-fVlFSh6m.js";import{kh as T}from"./entry-preview-BpX85BBF.js";var E=`
fn getParetoFloatWord(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}

fn getParetoSignificand(word: u32) -> u32 {
  let normal = (word & 0x7f800000u) != 0u;
  return (word & 0x7fffffu) | select(0u, 0x800000u, normal);
}
`,D=`
const VALID_COUNT: u32 = 0u;
const UNRESOLVED_COUNT: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const FRONTIER_COUNT: u32 = 3u;
`;function O(e,t){return`
fn dominates(first: u32, second: u32) -> bool {
  var strictlyBetter = false;
  for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
    let firstValue = ${e};
    let secondValue = ${t};
    if (firstValue > secondValue) { return false; }
    strictlyBetter = strictlyBetter || firstValue < secondValue;
  }
  return strictlyBetter;
}`}var ee=`
${D}
`;function te(e){return`
var eligible = ${e?`mask[maskOffset + index] != 0u`:`true`};
let base = index * OBJECTIVE_COUNT;
for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
  let value = objectives[objectivesOffset + base + objective];
  let directionBits = parameters[parametersOffset + objective];
  eligible = eligible && (value & 0x7fffffffu) < 0x7f800000u &&
    (directionBits == 0x3f800000u || directionBits == 0xbf800000u);
  let directedBits = value ^ (directionBits & 0x80000000u);
  // Collapse both signed zeros to the same key. Integer order retains subnormals.
  let orderedBits = select(directedBits, 0u, (directedBits & 0x7fffffffu) == 0u);
  orderKeys[orderKeysOffset + base + objective] = 
    select(orderedBits ^ 0x80000000u, ~orderedBits, (orderedBits >> 31u) != 0u);
}
validity[validityOffset + index] = u32(eligible);
rank[rankOffset + index] = MISSING;
dominanceCount[dominanceCountOffset + index] = 0u;
if (eligible) { atomicAdd(&state[stateOffset + VALID_COUNT], 1u); }
`}function ne(e,t){let n=8*e;return`
const TILE_WIDTH: u32 = 8u;
const TILE_COUNT: u32 = ${Math.ceil(t/8)}u;
const TILE_ELEMENT_COUNT: u32 = ${n}u;
var<workgroup> firstTile: array<u32, ${n}>;
var<workgroup> secondTile: array<u32, ${n}>;
var<workgroup> tileCounts: array<atomic<u32>, 8>;
${O(`firstTile[first * OBJECTIVE_COUNT + objective]`,`secondTile[second * OBJECTIVE_COUNT + objective]`)}
`}var re=`
if (workgroupIndex >= TILE_COUNT * TILE_COUNT) { return; }
let firstStart = (workgroupIndex / TILE_COUNT) * TILE_WIDTH;
let secondStart = (workgroupIndex % TILE_COUNT) * TILE_WIDTH;
for (var element = localInvocationIndex; element < TILE_ELEMENT_COUNT; element += 64u) {
  let row = element / OBJECTIVE_COUNT;
  let objective = element % OBJECTIVE_COUNT;
  if (firstStart + row < ROW_COUNT) {
    firstTile[element] = orderKeys[orderKeysOffset + (firstStart + row) * OBJECTIVE_COUNT + objective];
  }
  if (secondStart + row < ROW_COUNT) {
    secondTile[element] = orderKeys[orderKeysOffset + (secondStart + row) * OBJECTIVE_COUNT + objective];
  }
}
if (localInvocationIndex < TILE_WIDTH) { atomicStore(&tileCounts[localInvocationIndex], 0u); }
workgroupBarrier();
let first = localInvocationIndex / TILE_WIDTH;
let second = localInvocationIndex % TILE_WIDTH;
if (firstStart + first < ROW_COUNT && secondStart + second < ROW_COUNT) {
  if (validity[validityOffset + firstStart + first] != 0u &&
      validity[validityOffset + secondStart + second] != 0u && dominates(first, second)) {
    atomicAdd(&tileCounts[second], 1u);
  }
}
workgroupBarrier();
if (localInvocationIndex < TILE_WIDTH && secondStart + localInvocationIndex < ROW_COUNT) {
  let count = atomicLoad(&tileCounts[localInvocationIndex]);
  if (count != 0u) {
    atomicAdd(&dominanceCount[dominanceCountOffset + secondStart + localInvocationIndex], count);
  }
}
`,ie=`
if (validity[validityOffset + index] != 0u && rank[rankOffset + index] == MISSING &&
    pending[pendingOffset + index] == 0u) {
  rank[rankOffset + index] = atomicLoad(&state[stateOffset + ITERATION_COUNT]);
  let slot = atomicAdd(&state[stateOffset + FRONTIER_COUNT], 1u);
  frontier[frontierOffset + slot] = index;
}
`,ae=O(`orderKeys[orderKeysOffset + first * OBJECTIVE_COUNT + objective]`,`orderKeys[orderKeysOffset + second * OBJECTIVE_COUNT + objective]`),oe=`
let slot = index / ROW_COUNT;
let row = index % ROW_COUNT;
// The active dispatch rounds up to whole workgroups.
if (slot >= state[stateOffset + FRONTIER_COUNT] ||
    validity[validityOffset + row] == 0u || rank[rankOffset + row] != MISSING) { return; }
let dominator = frontier[frontierOffset + slot];
if (dominates(dominator, row)) {
  atomicSub(&pending[pendingOffset + row], 1u);
}
`,k=`
// Distances are nonnegative, so the scratch word can use its sign bit to track underflow.
const CROWDING_UNDERFLOW: u32 = 0x80000000u;
const CROWDING_DISTANCE_MASK: u32 = 0x7fffffffu;
`,se=`
${k}
const INFINITE_DISTANCE: u32 = 0x7f800000u;
${E}
// Rescale all four values by the same power of two. Decoding the integer significand
// first keeps very small input values usable on adapters that flush f32 subnormals.
fn getCrowdingValue(bits: u32, largestExponent: u32) -> f32 {
  let exponent = (bits >> 23u) & 0xffu;
  let significand = getParetoSignificand(bits);
  let scaled = ldexp(f32(significand), i32(max(exponent, 1u)) - i32(max(largestExponent, 1u)) - 23);
  return select(scaled, -scaled, (bits & 0x80000000u) != 0u);
}

fn getFrontWord(position: u32) -> u32 {
  let row = frontRows[frontRowsOffset + position];
  return getParetoFloatWord(orderKeys[orderKeysOffset + row * OBJECTIVE_COUNT + OBJECTIVE_INDEX]);
}

fn isCrowdingZeroOrSubnormal(value: f32) -> bool {
  return (bitcast<u32>(value) & CROWDING_DISTANCE_MASK) < 0x00800000u;
}
`,ce=`
let frontRank = frontKeys[frontKeysOffset + index];
if (frontRank == MISSING) { return; }
let row = frontRows[frontRowsOffset + index];
let distanceBits = crowding[crowdingOffset + row];
if (distanceBits == INFINITE_DISTANCE) { return; }
let first = bounds[boundsOffset + 2u * frontRank];
let last = bounds[boundsOffset + 2u * frontRank + 1u];
let minimum = getFrontWord(first);
let maximum = getFrontWord(last);
if (last - first < 2u) {
  crowding[crowdingOffset + row] = INFINITE_DISTANCE;
} else if (minimum != maximum) {
  if (index == first || index == last) {
    crowding[crowdingOffset + row] = INFINITE_DISTANCE;
  } else {
    let magnitude = max(minimum & CROWDING_DISTANCE_MASK, maximum & CROWDING_DISTANCE_MASK);
    let exponent = magnitude >> 23u;
    let span = getCrowdingValue(maximum, exponent) - getCrowdingValue(minimum, exponent);
    let previousWord = getFrontWord(index - 1u);
    let nextWord = getFrontWord(index + 1u);
    let previousValue = getCrowdingValue(previousWord, exponent);
    let nextValue = getCrowdingValue(nextWord, exponent);
    let contribution = (nextValue - previousValue) / span;
    let mayUnderflow = previousWord != nextWord && (
      isCrowdingZeroOrSubnormal(contribution) ||
      (previousWord != 0u && isCrowdingZeroOrSubnormal(previousValue)) ||
      (nextWord != 0u && isCrowdingZeroOrSubnormal(nextValue))
    );
    let sum = bitcast<f32>(distanceBits & CROWDING_DISTANCE_MASK) + contribution;
    let flags = (distanceBits & CROWDING_UNDERFLOW) | select(0u, CROWDING_UNDERFLOW, mayUnderflow);
    crowding[crowdingOffset + row] = (bitcast<u32>(sum) & CROWDING_DISTANCE_MASK) | flags;
  }
}
`,le=`
${y}
${k}
// Allow for up to 16 tiny gaps and a 24-bit significand before reporting underflow.
const CROWDING_UNDERFLOW_REPORT_LIMIT: u32 = 0x0f000000u; // 2^-97
`,ue=`
let word = crowding[crowdingOffset + index];
let distanceBits = word & CROWDING_DISTANCE_MASK;
let underflow = (word & CROWDING_UNDERFLOW) != 0u && distanceBits < CROWDING_UNDERFLOW_REPORT_LIMIT;
crowdingDistance[crowdingDistanceOffset + index] = select(
  bitcast<f32>(distanceBits), getNaN(), underflow || rank[rankOffset + index] == MISSING
);
`,A=1024,j=A,de=4294967295;function M(e){let t=`GPUParetoRanking`,{directions:n,weights:i}=e,a=n.length;r(t,`directions length`,a,1,16),r(t,`weights length`,i.length,1,64);let o=new Float32Array((i.length+1)*a);for(let[e,r]of n.entries())s(t,r===`minimize`||r===`maximize`,`directions[${e}] must be minimize or maximize`),o[e]=r===`minimize`?1:-1;for(let[e,n]of i.entries()){s(t,n?.length===a,`weights[${e}] must have ${a} values`);let r=(e+1)*a;for(let i=0;i<a;i++){let a=n[i],c=typeof a==`number`?Math.fround(a):NaN;s(t,a>=0&&Number.isFinite(c),`weights[${e}][${i}] must be finite and nonnegative in float32`),o[r+i]=c}}return o}var N=`const SCORE_WORD_COUNT: u32 = 18u;`,fe=`
${E}
${N}
const LAST_SCORE_WORD: u32 = 17u;

fn getProductWords(first: u32, second: u32) -> vec2<u32> {
  let firstLow = first & 0xffffu;
  let secondLow = second & 0xffffu;
  let firstHigh = first >> 16u;
  let secondHigh = second >> 16u;
  let lowProduct = firstLow * secondLow;
  let crossProduct = firstHigh * secondLow + firstLow * secondHigh;
  let crossLow = crossProduct << 16u;
  let lowWord = lowProduct + crossLow;
  let carry = select(0u, 1u, lowProduct > 0xffffffffu - crossLow);
  let highWord = firstHigh * secondHigh + (crossProduct >> 16u) + carry;
  return vec2<u32>(lowWord, highWord);
}

fn accumulateParetoProduct(
  accumulator: ptr<function, array<u32, 18>>,
  objective: u32,
  weight: u32
) {
  let product = getProductWords(getParetoSignificand(objective), getParetoSignificand(weight));
  if (all(product == vec2<u32>(0u))) { return; }
  let objectiveShift = max((objective >> 23u) & 0xffu, 1u) - 1u;
  let weightShift = max((weight >> 23u) & 0xffu, 1u) - 1u;
  let shift = objectiveShift + weightShift;
  let firstWord = shift / 32u;
  let leftShift = shift % 32u;
  let rightShift = (32u - leftShift) % 32u;
  let digits = vec3<u32>(
    product.x << leftShift,
    (product.y << leftShift) | select(0u, product.x >> rightShift, leftShift != 0u),
    select(0u, product.y >> rightShift, leftShift != 0u)
  );
  // Scoring maximizes the negative of the directed (minimization) objective.
  let subtract = (objective & 0x80000000u) == 0u;
  var carry = 0u;
  for (var word = firstWord; word < SCORE_WORD_COUNT; word++) {
    let digitIndex = word - firstWord;
    var digit = 0u;
    if (digitIndex < 3u) { digit = digits[digitIndex]; }
    else if (carry == 0u) { break; }
    let previous = (*accumulator)[word];
    if (subtract) {
      let borrow = previous < digit || (previous == digit && carry != 0u);
      (*accumulator)[word] = previous - digit - carry;
      carry = select(0u, 1u, borrow);
    } else {
      let headroom = 0xffffffffu - digit;
      let overflow = previous > headroom || (previous == headroom && carry != 0u);
      (*accumulator)[word] = previous + digit + carry;
      carry = select(0u, 1u, overflow);
    }
  }
}
`,pe=`
let vector = index / ROW_COUNT;
let row = index % ROW_COUNT;
let scoreStart = scoresOffset + index * SCORE_WORD_COUNT;
scores[scoreStart + LAST_SCORE_WORD] = 0u;
if (validity[validityOffset + row] == 0u) { return; }
let weightStart = parametersOffset + (vector + 1u) * OBJECTIVE_COUNT;
let objectiveStart = orderKeysOffset + row * OBJECTIVE_COUNT;
var accumulator: array<u32, 18>;
for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
  let weight = parameters[weightStart + objective];
  let magnitude = weight & 0x7fffffffu;
  if (magnitude >= 0x7f800000u || (magnitude != 0u && (weight >> 31u) != 0u)) { return; }
  accumulateParetoProduct(&accumulator, getParetoFloatWord(orderKeys[objectiveStart + objective]), weight);
}
for (var word = 0u; word < LAST_SCORE_WORD; word++) {
  scores[scoreStart + word] = accumulator[word];
}
// Bias the two's complement key for unsigned lexicographic order. Valid keys
// have a nonzero high word because the accumulator has 17 spare sign bits.
scores[scoreStart + LAST_SCORE_WORD] = accumulator[LAST_SCORE_WORD] ^ 0x80000000u;
`,me=`
${N}
const SCORE_LANES: u32 = 64u;
var<workgroup> winners: array<u32, 64>;

fn getScoreStart(vector: u32, row: u32) -> u32 {
  return scoresOffset + (vector * ROW_COUNT + row) * SCORE_WORD_COUNT;
}

fn getScoreWinner(vector: u32, first: u32, second: u32) -> u32 {
  if (first == MISSING) { return second; }
  if (second == MISSING) { return first; }
  let firstStart = getScoreStart(vector, first);
  let secondStart = getScoreStart(vector, second);
  for (var remaining = SCORE_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let firstDigit = scores[firstStart + word];
    let secondDigit = scores[secondStart + word];
    if (firstDigit != secondDigit) { return select(second, first, firstDigit > secondDigit); }
  }
  return min(first, second);
}
`,P=`
workgroupBarrier();
for (var stride = SCORE_LANES / 2u; stride > 0u; stride /= 2u) {
  if (localInvocationIndex < stride) {
    winners[localInvocationIndex] = getScoreWinner(
      vector, winners[localInvocationIndex], winners[localInvocationIndex + stride]
    );
  }
  workgroupBarrier();
}
`,F=`GPUParetoRanking`,he=4,ge=3,I=3;function L(e,t,n){let r=Math.ceil(Math.log2(e)),i=r*(r+1)/2+2;return 17+4*Math.min(n,e)+t*(4+2*i)}function R(t,n){let{id:r,rowCount:i,objectiveCount:a,weightVectorCount:o,maximumIterations:s,output:l}=n,u=i*o,f=Math.ceil(i/64),y=u*18,b=(Math.floor(s/2)+1)*I;for(let[n,o]of[[`ordered objective keys`,i*a],[`front bounds`,i*2],[`weighted score keys`,y],[`round control dispatches`,b]])e(t.device,r,n,o*4,`reduce rowCount, objectiveCount or weightVectorCount`);let{status:x,...S}=l;d(t,r,{objectives:n.objectives,mask:n.mask,parameters:n.parameters,...Object.fromEntries(Object.entries(S).map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(Object.entries(x).map(([e,t])=>[`output.status.${e}`,t]))});let C=(e,n,i=p.STORAGE)=>c(t,`${r}-${e}`,`uint32`,n,i),w=(e,n)=>_(t,{id:`${r}-${e}`,operation:F,...n}),T=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),E=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),O=(e,n,i)=>v(t,{id:`${r}-${e}`,operation:F,view:n,value:`${i}u`,type:`u32`}),k=`
const ROW_COUNT: u32 = ${i}u;
const OBJECTIVE_COUNT: u32 = ${a}u;
const MISSING: u32 = ${de}u;`,A=[],j=C(`order-keys`,i*a),M=C(`crowding`,i),N=C(`state`,he),L=C(`pending`,i),R=C(`frontier`,i),z=T(`validity`,l.validity),B=T(`rank`,l.rank),V=T(`parameters`,n.parameters),H=T(`orderKeys`,j),U=Math.ceil(i/8),W=g(t,{id:`${r}-front-gate`,operation:F,shapes:[[i,64]]}),G=[C(`even-round-controls`,b,p.STORAGE|p.INDIRECT),C(`odd-round-controls`,b,p.STORAGE|p.INDIRECT)],K=h(t,{id:`${r}-front-size`,operation:F,count:N,countRow:ge,maximumItemCount:i,workgroupSize:64,invocationsPerItem:i}),q=K.updateNode;if(q.type!==`compute`)throw Error(`${r} frontier dispatch updater must be a compute node`);let J=t.createDataView(K.condition.buffer,{format:`uint32`,length:I});A.push(O(`initialize-state`,N,0),O(`initialize-even-controls`,G[0],0),O(`initialize-odd-controls`,G[1],0),O(`initialize-removal-dispatch`,J,0),w(`initialize-rows`,{invocationCount:i,bindings:[T(`objectives`,n.objectives),V,E(`validity`,l.validity),E(`rank`,l.rank),E(`dominanceCount`,l.dominanceCount),E(`orderKeys`,j),E(`state`,N,`atomic<u32>`),...n.mask?[T(`mask`,n.mask)]:[]],declarations:k+ee,body:te(!!n.mask)}),w(`count-dominance`,{invocationCount:U*U*64,workgroupSize:64,guardIndex:!1,bindings:[H,z,E(`dominanceCount`,l.dominanceCount,`atomic<u32>`)],declarations:k+ne(a,i),body:re}),w(`copy-pending-counts`,{invocationCount:i,bindings:[T(`dominanceCount`,l.dominanceCount),E(`pending`,L)],body:`pending[pendingOffset + index] = dominanceCount[dominanceCountOffset + index];`}),w(`start-fronts`,{invocationCount:1,bindings:[E(`state`,N),W.binding,E(`firstControl`,G[0])],declarations:D,body:`
let validCount = state[stateOffset + VALID_COUNT];
state[stateOffset + UNRESOLVED_COUNT] = validCount;
${W.armWGSL}
if (validCount == 0u) {
  ${W.disarmWGSL}
} else {
  firstControl[firstControlOffset] = 1u;
  firstControl[firstControlOffset + 1u] = 1u;
  firstControl[firstControlOffset + 2u] = 1u;
}`}));for(let e=0;e<s;e++){let t=G[e%2],n=G[(e+1)%2],a=Math.floor((e+1)/2)*I,o={id:`${r}-round-control-${e}`,source:`gpu`,mode:`indirect`,buffer:t.buffer,byteOffset:Math.floor(e/2)*I*Uint32Array.BYTES_PER_ELEMENT};A.push(w(`mark-front-${e}`,{invocationCount:i,workgroupSize:64,...W.getGate(0),bindings:[z,E(`rank`,l.rank),T(`pending`,L),E(`frontier`,R),E(`state`,N,`atomic<u32>`)],declarations:k+D,body:ie}),{...q,id:`${r}-front-size-${e}`,condition:o,resources:[...q.resources??[],{buffer:t,usage:`indirect`}]},w(`remove-front-${e}`,{invocationCount:i*i,workgroupSize:64,condition:K.condition,extraResources:[{buffer:J,usage:`indirect`}],bindings:[z,B,H,T(`state`,N),T(`frontier`,R),E(`pending`,L,`atomic<u32>`)],declarations:k+D+ae,body:oe}),w(`finish-front-${e}`,{invocationCount:1,condition:o,extraResources:[{buffer:t,usage:`indirect`}],bindings:[E(`state`,N),W.binding,E(`nextControl`,n),E(`removalDispatch`,J)],declarations:D+`
override NEXT_CONTROL_OFFSET: u32;`,constants:{NEXT_CONTROL_OFFSET:a},body:`
let frontierSize = state[stateOffset + FRONTIER_COUNT];
state[stateOffset + ITERATION_COUNT] += 1u;
let remainingRows = state[stateOffset + UNRESOLVED_COUNT] - frontierSize;
state[stateOffset + UNRESOLVED_COUNT] = remainingRows;
state[stateOffset + FRONTIER_COUNT] = 0u;
removalDispatch[removalDispatchOffset] = 0u;
if (remainingRows == 0u) {
  ${W.disarmWGSL}
} else {
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET] = 1u;
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET + 1u] = 1u;
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET + 2u] = 1u;
}`}))}let Y=C(`sort-keys`,i),_e=C(`input-rows`,i),ve=C(`objective-keys`,i),X=C(`objective-rows`,i),Z=C(`front-keys`,i),ye=C(`front-rows`,i),be=C(`front-bounds`,i*2);A.push(O(`initialize-crowding`,M,0));for(let e=0;s>0&&e<a;e++){let n=`${k}\nconst OBJECTIVE_INDEX: u32 = ${e}u;`;A.push(w(`prepare-objective-${e}`,{invocationCount:i,bindings:[H,E(`sortKeys`,Y),E(`inputRows`,_e)],declarations:n,body:`
sortKeys[sortKeysOffset + index] = orderKeys[orderKeysOffset + index * OBJECTIVE_COUNT + OBJECTIVE_INDEX];
inputRows[inputRowsOffset + index] = index;`}),...new m({id:`${r}-sort-objective-${e}`,algorithm:`bitonic`,keys:Y,values:_e,outputKeys:ve,outputValues:X}).getCommandNodes(t),w(`prepare-front-keys-${e}`,{invocationCount:i,bindings:[B,T(`objectiveRows`,X),E(`sortKeys`,Y)],body:`sortKeys[sortKeysOffset + index] = rank[rankOffset + objectiveRows[objectiveRowsOffset + index]];`}),...new m({id:`${r}-sort-front-${e}`,algorithm:`bitonic`,keys:Y,values:X,outputKeys:Z,outputValues:ye}).getCommandNodes(t),w(`find-front-bounds-${e}`,{invocationCount:i,bindings:[T(`frontKeys`,Z),E(`bounds`,be)],declarations:k,body:`
let frontRank = frontKeys[frontKeysOffset + index];
if (frontRank == MISSING) { return; }
if (index == 0u || frontKeys[frontKeysOffset + index - 1u] != frontRank) {
  bounds[boundsOffset + 2u * frontRank] = index;
}
if (index + 1u == ROW_COUNT || frontKeys[frontKeysOffset + index + 1u] != frontRank) {
  bounds[boundsOffset + 2u * frontRank + 1u] = index;
}`}),w(`accumulate-crowding-${e}`,{invocationCount:i,bindings:[H,T(`frontKeys`,Z),T(`frontRows`,ye),T(`bounds`,be),E(`crowding`,M)],declarations:n+se,body:ce}))}A.push(w(`publish-crowding`,{invocationCount:i,bindings:[B,T(`crowding`,M),E(`crowdingDistance`,l.crowdingDistance,`f32`)],declarations:k+le,body:ue}));let Q=C(`weighted-score-keys`,y),xe=C(`weight-tile-winners`,f*o),$=C(`winner-counts`,i),Se=k+me+`\nconst SCORE_TILE_COUNT: u32 = ${f}u;
const WEIGHT_VECTOR_COUNT: u32 = ${o}u;`;return A.push(w(`score-weight-vectors`,{invocationCount:u,bindings:[V,H,z,E(`scores`,Q)],declarations:k+fe,body:pe}),w(`find-weight-tile-winners`,{invocationCount:f*o*64,workgroupSize:64,guardIndex:!1,bindings:[T(`scores`,Q),E(`tileWinners`,xe)],declarations:Se,body:`
if (workgroupIndex >= WEIGHT_VECTOR_COUNT * SCORE_TILE_COUNT) { return; }
let vector = workgroupIndex / SCORE_TILE_COUNT;
let row = (workgroupIndex % SCORE_TILE_COUNT) * SCORE_LANES + localInvocationIndex;
var candidate = MISSING;
if (row < ROW_COUNT && scores[getScoreStart(vector, row) + SCORE_WORD_COUNT - 1u] != 0u) {
  candidate = row;
}
winners[localInvocationIndex] = candidate;
${P}
if (localInvocationIndex == 0u) { tileWinners[tileWinnersOffset + workgroupIndex] = winners[0]; }`}),w(`find-best-rows`,{invocationCount:o*64,workgroupSize:64,guardIndex:!1,bindings:[T(`scores`,Q),T(`tileWinners`,xe),E(`bestRows`,l.bestRows)],declarations:Se,body:`
if (workgroupIndex >= WEIGHT_VECTOR_COUNT) { return; }
let vector = workgroupIndex;
var candidate = MISSING;
if (localInvocationIndex < SCORE_TILE_COUNT) {
  candidate = tileWinners[tileWinnersOffset + vector * SCORE_TILE_COUNT + localInvocationIndex];
}
winners[localInvocationIndex] = candidate;
${P}
if (localInvocationIndex == 0u) { bestRows[bestRowsOffset + vector] = winners[0]; }`}),O(`initialize-winner-counts`,$,0),w(`count-wins`,{invocationCount:o,bindings:[T(`bestRows`,l.bestRows),E(`winCounts`,$,`atomic<u32>`)],declarations:k,body:`
let bestRow = bestRows[bestRowsOffset + index];
if (bestRow != MISSING) { atomicAdd(&winCounts[winCountsOffset + bestRow], 1u); }`}),w(`publish-fractions`,{invocationCount:i,bindings:[T(`winCounts`,$),E(`bestFraction`,l.bestFraction,`f32`)],body:`bestFraction[bestFractionOffset + index] = f32(winCounts[winCountsOffset + index]) / f32(${o}u);`}),w(`publish-status`,{invocationCount:1,bindings:[T(`state`,N),...Object.entries(l.status).map(([e,t])=>E(e,t))],declarations:k+D,body:`
let remainingRows = state[stateOffset + UNRESOLVED_COUNT];
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
converged[convergedOffset] = u32(remainingRows == 0u);
iterationLimitReached[iterationLimitReachedOffset] = u32(remainingRows != 0u);
unresolvedCount[unresolvedCountOffset] = remainingRows;
invalidCount[invalidCountOffset] = ROW_COUNT - state[stateOffset + VALID_COUNT];`})),A}var z=[`iterationCount`,`converged`,`iterationLimitReached`,`unresolvedCount`,`invalidCount`],B=class{id;rowCount;estimatedCommandNodeCount;props;maximumIterations;constructor(e){let c=l(e,[`id`,`objectives`,`objectiveCount`,`mask`,`parameters`,`weightVectorCount`,`maximumIterations`,`output`]),d=c.id??`GPUParetoRanking`,p={id:d,contributor:`GPUParetoRanking`};s(p,!!c.output,`output must contain the result views`);let m=l(c.output,[`rank`,`crowdingDistance`,`dominanceCount`,`validity`,`bestRows`,`bestFraction`,`status`]);s(p,!!m.status,`output.status must contain the status views`);let h=u(p,m.status,z),g=Object.freeze({...m,status:h}),{objectives:_,objectiveCount:v,mask:y,parameters:b,weightVectorCount:x}=c;r(p,`objectiveCount`,v,1,16),r(p,`weightVectorCount`,x,1,64),i(_,[`float32`],p,`objectives`),s(p,_.length%v===0,`objectives length must be a multiple of objectiveCount`);let S=_.length/v;r(p,`rowCount (objectives rows)`,S,1,A);let C=c.maximumIterations??Math.min(S,64);r(p,`maximumIterations`,C,0,j);let w=(e,n,r,a)=>{i(n,[r],p,e),t(p,e,n,a)};w(`parameters`,b,`float32`,(x+1)*v),y!==void 0&&w(`mask`,y,`uint32`,S),w(`output.rank`,g.rank,`uint32`,S),w(`output.crowdingDistance`,g.crowdingDistance,`float32`,S),w(`output.dominanceCount`,g.dominanceCount,`uint32`,S),w(`output.validity`,g.validity,`uint32`,S),w(`output.bestRows`,g.bestRows,`uint32`,x),w(`output.bestFraction`,g.bestFraction,`float32`,S);let T={"output.rank":g.rank,"output.crowdingDistance":g.crowdingDistance,"output.dominanceCount":g.dominanceCount,"output.validity":g.validity,"output.bestRows":g.bestRows,"output.bestFraction":g.bestFraction,...Object.fromEntries(z.map(e=>[`output.status.${e}`,h[e]]))};for(let e of z)w(`output.status.${e}`,h[e],`uint32`,1);f(d,T,{strictAlignedBindings:!0}),o(d,T,{objectives:_,mask:y,parameters:b}),n(p,{"output.dominanceCount":g.dominanceCount},{"output.validity":g.validity}),C>0&&n(p,{"output.rank":g.rank},{"output.validity":g.validity}),n(p,{"output.crowdingDistance":g.crowdingDistance},{"output.rank":g.rank}),this.estimatedCommandNodeCount=L(S,v,C),a(d,this.estimatedCommandNodeCount),this.id=d,this.props=Object.freeze({...c,output:g}),this.rowCount=S,this.maximumIterations=C}getCommandNodes(e){return R(e,{...this.props,id:this.id,rowCount:this.rowCount,maximumIterations:Math.min(this.maximumIterations,this.rowCount)})}},V=2,H=[[1,0],[0,1],[1,1],[5,2],[0,0]],U=[0,6],W=[0,7];function G({world:e}){let t=Float32Array.of(1,1,2,3,3,6,2,3,3,2,4,4,5,1,5,5),n=Uint32Array.of(2,1,1,1,1,1,1,0),r=w(e,[.1,.22,.9,.86]),[i,a,o,s]=r,c=t.map((e,t)=>t%V===0?i+(o-i)*e/U[1]:a+(s-a)*e/W[1]);return c[2]-=e.width*.017,c[6]+=e.width*.017,{objectives:t,mask:n,positions:c,axes:C({rectangle:r,x:{range:U,ticks:[0,2,4,6],title:`Cost`},y:{range:W,ticks:[0,2,4,6],title:`Benefit`}}),index:S(c),focus:-1}}var K=b({parameters:T,caption:`Color shows Pareto front and halos show weighted win share for illustrative candidates.`,createInputs:G,rebuildOn:[`maximumIterations`],build(e,t,n){let r=e.upload(`objectives`,`float32`,t.objectives),i=e.upload(`mask`,`uint32`,t.mask),a=e.upload(`positions`,`float32x2`,t.positions),o=t.mask.length,s=H.length,c=e.allocate(`parameters`,`float32`,(1+s)*V),l=e.allocate(`rank`,`uint32`,o),u=e.allocate(`validity`,`uint32`,o),d=e.allocate(`crowding-distance`,`float32`,o),f=e.allocate(`best-fraction`,`float32`,o),p=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new B({objectives:r.view,mask:i.view,objectiveCount:V,weightVectorCount:s,maximumIterations:n.maximumIterations,parameters:c.view,output:{rank:l.view,validity:u.view,crowdingDistance:d.view,dominanceCount:e.allocate(`dominance-count`,`uint32`,o).view,bestRows:e.allocate(`best-rows`,`uint32`,s).view,bestFraction:f.view,status:{iterationCount:p(`iteration-count`),converged:p(`converged`),iterationLimitReached:p(`iteration-limit-reached`),unresolvedCount:p(`unresolved-count`),invalidCount:p(`invalid-count`)}}})),{outputs:{positions:a,rank:l,validity:u,crowdingDistance:d,bestFraction:f},update:e=>{c.write(M({directions:[`minimize`,e.directions===0?`maximize`:`minimize`],weights:H}))}}},interaction:{kind:`probe`,hint:`probe a candidate`,rest:({inputs:e,world:t})=>[e.positions[4]/t.width,1-e.positions[5]/t.height],resolve(e,{inputs:t,outputs:n,peek:r}){let i=x(t.index,e.x,e.y,t.focus);if(t.focus=i,i<0)return{readout:`probe a candidate`};let a=r(n.rank)?.[i],o=r(n.validity)?.[i],s=r(n.crowdingDistance)?.[i],c=r(n.bestFraction)?.[i],l=a===void 0?`…`:a===4294967295?`unresolved`:`front ${a}`,u=c===void 0?`…`:`${Math.round(c*100)}% wins`,d=s===1/0?` · boundary`:s!==void 0&&Number.isFinite(s)?` · crowd ${s.toFixed(2)}`:``;return{glyphs:[{shape:`ring`,at:[t.positions[i*2],t.positions[i*2+1]],radius:.055}],readout:o===0?`masked candidate`:`${l} · ${u}${d}`}}},draw:({inputs:e,outputs:t})=>[{layer:`text`,context:!0,...e.axes.grid},{layer:`dots`,context:!0,positions:t.positions,radius:6},{layer:`dots`,positions:t.positions,values:t.bestFraction,radius:27,range:[0,1],fade:!0},{layer:`dots`,positions:t.positions,values:t.rank,radius:17,ramp:`categorical`,fade:!0},{layer:`text`,context:!0,...e.axes}]});export{K as default};