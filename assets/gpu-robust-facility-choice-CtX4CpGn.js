import{n as e,r as t}from"./construction-snapshot-DoJVhTks.js";import{a as n,i as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as i,N as a,O as o,_ as s,j as c,v as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d}from"./uint64-wgsl-j3I60ZlC.js";import{a as f,r as p,t as m}from"./wgsl-common-BKrfDSni.js";import{t as h}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as g}from"./gpu-segmented-sort-Ts6e2qA_.js";import{b as _,d as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as b}from"./analysis-validation-error-CvcPbFHS.js";var x=14,S=256*x*Uint32Array.BYTES_PER_ELEMENT,C=`
fn getRobustTail(alphaBits: u32, scenarioCount: u32) -> vec3u {
  let exponentBits = (alphaBits >> 23u) & 0xffu;
  let significand = (alphaBits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let shift = 150u - max(1u, exponentBits);
  // 24 significand bits times at most 256 scenarios fit in one u32.
  let product = significand * scenarioCount;
  var whole = 0u;
  var fraction = product;
  if (shift < 32u) {
    whole = product >> shift;
    fraction = product & ((1u << shift) - 1u);
  }
  let count = scenarioCount - whole;
  // A tail fitting within one scenario is exactly the largest cost.
  return vec3u(count, select(fraction, 0u, count == 1u), shift);
}
`,w=`
${d}
${m}

const ROBUST_COST_WORD_COUNT: u32 = ${x}u;
alias RobustCostWords = array<u32, ROBUST_COST_WORD_COUNT>;
var<workgroup> costSumTree: array<RobustCostWords, 256>;

fn combineRobustCostWords(left: RobustCostWords, right: RobustCostWords, subtract: bool) -> RobustCostWords {
  var result: RobustCostWords;
  let flip = select(0u, 0xffffffffu, subtract);
  var carry = select(0u, 1u, subtract);
  for (var word = 0u; word < ROBUST_COST_WORD_COUNT; word++) {
    let partial = left[word] + (right[word] ^ flip);
    let total = partial + carry;
    carry = select(0u, 1u, partial < left[word] || total < partial);
    result[word] = total;
  }
  return result;
}

fn shiftRobustCostWords(value: RobustCostWords, shift: u32) -> RobustCostWords {
  var result: RobustCostWords;
  let wordShift = shift / 32u;
  let bitShift = shift % 32u;
  for (var word = wordShift; word < ROBUST_COST_WORD_COUNT; word++) {
    let inputWord = word - wordShift;
    result[word] = value[inputWord] << bitShift;
    if (inputWord > 0u && bitShift > 0u) {
      result[word] = result[word] | (value[inputWord - 1u] >> (32u - bitShift));
    }
  }
  return result;
}

fn getRobustShiftedProduct(product: vec2u, shift: u32) -> RobustCostWords {
  var words: RobustCostWords;
  let word = shift / 32u;
  let bit = shift % 32u;
  // The largest starting word is 12. A nonzero high product starts at word 11 or lower.
  words[word] = product.y << bit;
  words[word + 1u] = product.x << bit;
  if (bit != 0u) {
    words[word + 1u] = words[word + 1u] | (product.y >> (32u - bit));
    if (word + 2u < ROBUST_COST_WORD_COUNT) {
      words[word + 2u] = product.x >> (32u - bit);
    }
  }
  return words;
}

fn getRobustCostTerm(key: u32, fraction: u32, fractionShift: u32) -> RobustCostWords {
  let bits = bitcast<u32>(decodeOrderedKey(key));
  let exponentBits = (bits >> 23u) & 0xffu;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let shift = 149u + max(1u, exponentBits) - 1u;
  let cost = getRobustShiftedProduct(vec2u(0u, significand), shift);
  var zero: RobustCostWords;
  var magnitude = cost;
  if (fraction != 0u) {
    let excess = getRobustShiftedProduct(multiplyUint32Wide(significand, fraction), shift - fractionShift);
    magnitude = combineRobustCostWords(cost, excess, true);
  }
  if ((bits >> 31u) != 0u) {
    return combineRobustCostWords(zero, magnitude, true);
  }
  return magnitude;
}

fn compareRobustCostWords(left: RobustCostWords, right: RobustCostWords) -> i32 {
  for (var remaining = ROBUST_COST_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (left[word] != right[word]) {
      return select(-1i, 1i, left[word] > right[word]);
    }
  }
  return 0i;
}

fn getRobustLeadingBit(value: RobustCostWords) -> u32 {
  for (var remaining = ROBUST_COST_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (value[word] != 0u) {
      return 32u * word + firstLeadingBit(value[word]);
    }
  }
  return 0u;
}

fn roundRobustCostRatio(sum: RobustCostWords, denominator: RobustCostWords) -> f32 {
  var zero: RobustCostWords;
  let sign = sum[ROBUST_COST_WORD_COUNT - 1u] & 0x80000000u;
  var remainder = sum;
  if (sign != 0u) {
    remainder = combineRobustCostWords(zero, sum, true);
  }
  if (compareRobustCostWords(remainder, denominator) < 0i) {
    return 0.0;
  }
  var leading = getRobustLeadingBit(remainder) - getRobustLeadingBit(denominator);
  if (compareRobustCostWords(remainder, shiftRobustCostWords(denominator, leading)) < 0i) {
    leading = leading - 1u;
  }
  // Work in units of 2^-149, then scale the divisor to the place of the last significand bit.
  var unitShift = max(23u, leading) - 23u;
  var significand = 0u;
  for (var place = leading + 1u; place > unitShift; place--) {
    let bit = place - 1u;
    let divisor = shiftRobustCostWords(denominator, bit);
    if (compareRobustCostWords(remainder, divisor) >= 0i) {
      remainder = combineRobustCostWords(remainder, divisor, true);
      significand = significand | (1u << (bit - unitShift));
    }
  }
  let roundingDivisor = shiftRobustCostWords(denominator, unitShift);
  let halfComparison = compareRobustCostWords(shiftRobustCostWords(remainder, 1u), roundingDivisor);
  if (halfComparison > 0i || (halfComparison == 0i && (significand & 1u) != 0u)) {
    significand = significand + 1u;
  }
  if (significand < 0x800000u) {
    // The same portable policy applies to all published scores: subnormal outputs become +0.
    return 0.0;
  }
  if (significand == 0x1000000u) {
    significand = significand >> 1u;
    unitShift = unitShift + 1u;
  }
  let exponentBits = (1u + unitShift) << 23u;
  return bitcast<f32>(sign | exponentBits | (significand & 0x7fffffu));
}
`,T=2047,E=2**118,D=Object.freeze({minimaxRegret:0,conditionalValueAtRisk:1,expectedCost:2}),O=`robust-facility-choice`;function k(e){return b(O,Number.isFinite(e)&&e>=0&&Math.fround(e)<1,`alpha must be in [0, 1) and round to a float32 value below 1`),Float32Array.of(e===0?0:e)}var A=`
override DECISION_COUNT: u32;
override SCENARIO_COUNT: u32;
`,j=`const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;`,{minimaxRegret:M,conditionalValueAtRisk:N,expectedCost:P}=D;function F(e,t,n){let{decisionCount:r,scenarioCount:i,costs:a,parameters:o,costsComplete:s,allowInfeasibleCosts:c,output:l}=n,u=r*i,d=`GPURobustFacilityChoice`,m={DECISION_COUNT:r,SCENARIO_COUNT:i},b=(n,r,i)=>_(e,`${t}-internal-${n}`,r,i),x=(n,r,i,a,o)=>new h({id:`${t}-${n}`,input:i,segmentOffsets:a,output:o,operation:r}).getCommandNodes(e),S=v,T=b(`scenario-offsets`,`uint32`,i+1),D=b(`decision-offsets`,`uint32`,r+1),O=b(`objective-offsets`,`uint32`,4),k=b(`invalid-total-offsets`,`uint32`,2),F=b(`transposed-costs`,`float32`,u),I=b(`cost-keys`,`uint32`,u),L=b(`invalid-cells`,`uint32`,u),R=b(`scenario-minima`,`float32`,i),z=b(`invalid-by-decision`,`uint32`,r),B=b(`invalid-total`,`uint32`,1),V=b(`tail`,`uint32`,3),H=b(`sorted-cost-keys`,`uint32`,u),U=b(`sorted-invalid-cells`,`uint32`,u),W=b(`raw-regrets`,`float32`,u),G=b(`regret-maxima`,`float32`,r),K=b(`averages`,`float32`,2*r),q=b(`scores`,`float32`,3*r),J=b(`best-scores`,`float32`,3),Y=b(`matching-decisions`,`uint32`,3*r),X=c?b(`infeasible-cells`,`uint32`,u):void 0,Z=c?b(`infeasible-decisions`,`uint32`,r):void 0,Q=e=>Z?`infeasibleDecisions[infeasibleDecisionsOffset + ${e}] == 0u`:`true`,$=Z?[S(`infeasibleDecisions`,Z)]:[],ee=new g({id:`${t}-scenario-sort`,keys:I,values:L,outputKeys:H,outputValues:U,direction:`descending`,segments:Array.from({length:r},(e,t)=>{let n=t*i;return{keysOffset:n,valuesOffset:n,outputKeysOffset:n,outputValuesOffset:n,length:i}})});return[y(e,{id:`${t}-offsets`,operation:d,variant:`offsets`,invocationCount:Math.max(r+1,i+1,4),constants:m,bindings:[S(`scenarioOffsets`,T,`read_write`),S(`decisionOffsets`,D,`read_write`),S(`objectiveOffsets`,O,`read_write`),S(`invalidTotalOffsets`,k,`read_write`)],declarations:A,body:`
  if (index <= SCENARIO_COUNT) { scenarioOffsets[scenarioOffsetsOffset + index] = index * DECISION_COUNT; }
  if (index <= DECISION_COUNT) { decisionOffsets[decisionOffsetsOffset + index] = index * SCENARIO_COUNT; }
  if (index < 4u) { objectiveOffsets[objectiveOffsetsOffset + index] = index * DECISION_COUNT; }
  if (index < 2u) { invalidTotalOffsets[invalidTotalOffsetsOffset + index] = index * DECISION_COUNT; }`}),...X&&Z?[y(e,{id:`${t}-mark-infeasible`,operation:d,variant:`mark-infeasible`,invocationCount:u,bindings:[{...S(`costBits`,a),type:`u32`},S(`infeasibleCells`,X,`read_write`)],body:`
  let unreachable = costBits[costBitsOffset + index] == 0x7f800000u;
  infeasibleCells[infeasibleCellsOffset + index] = select(0u, 1u, unreachable);`}),...x(`infeasible-by-decision`,`max`,X,D,Z)]:[],y(e,{id:`${t}-prepare-costs`,operation:d,variant:`prepare-costs`,invocationCount:u,constants:{...m,MAXIMUM_ABSOLUTE_COST:E},bindings:[{...S(`costBits`,a),type:`u32`},S(`transposedCosts`,F,`read_write`),S(`invalidCells`,L,`read_write`),S(`costKeys`,I,`read_write`),...$],declarations:`
${A}
override MAXIMUM_ABSOLUTE_COST: f32;
${j}
${f}`,body:`
  let decision = index / SCENARIO_COUNT;
  let scenario = index % SCENARIO_COUNT;
  // Read raw bytes so the subnormal-input policy cannot depend on device flush-to-zero.
  let bits = costBits[costBitsOffset + index];
  let magnitude = bits & 0x7fffffffu;
  let usable = magnitude == 0u ||
    (magnitude >= MINIMUM_NORMAL_BITS && magnitude <= bitcast<u32>(MAXIMUM_ABSOLUTE_COST));
  let cost = bitcast<f32>(select(0u, bits, usable && magnitude != 0u));
  transposedCosts[transposedCostsOffset + scenario * DECISION_COUNT + decision] = ${Z?`select(2.0 * MAXIMUM_ABSOLUTE_COST, cost, ${Q(`decision`)})`:`cost`};
  invalidCells[invalidCellsOffset + index] = select(1u, 0u, ${Z?`usable || bits == 0x7f800000u`:`usable`});
  costKeys[costKeysOffset + index] = getOrderedKey(cost);`}),...x(`scenario-minimum`,`min`,F,T,R),...ee.getCommandNodes(e),...x(`invalid-by-decision-count`,`sum`,U,D,z),...x(`invalid-cell-count`,`sum`,z,k,B),y(e,{id:`${t}-publish-status`,operation:d,variant:`publish-status`,invocationCount:i,constants:Z?{SCENARIO_COUNT:i,MAXIMUM_ABSOLUTE_COST:E}:{SCENARIO_COUNT:i},bindings:[{...S(`parameterBits`,o),type:`u32`},S(`invalidTotal`,B),S(`scenarioMinima`,R),S(`tail`,V,`read_write`),S(`scenarioMinimum`,l.scenarioMinimum,`read_write`),S(`complete`,l.status.complete,`read_write`),S(`invalidCount`,l.status.invalidCount,`read_write`),...s?[S(`costsComplete`,s)]:[]],declarations:`
override SCENARIO_COUNT: u32;
${Z?`override MAXIMUM_ABSOLUTE_COST: f32;`:``}
${p}
${C}`,body:`
  let alphaBits = parameterBits[parameterBitsOffset];
  // Nonnegative finite encodings below +1, plus the signed zero encoding.
  let alphaValid = alphaBits < 0x3f800000u || alphaBits == 0x80000000u;
  let count = invalidTotal[invalidTotalOffset];
  let certified = ${s?`costsComplete[costsCompleteOffset] == 1u`:`true`};
  let completeResult = count == 0u && alphaValid && certified${Z?` && scenarioMinima[scenarioMinimaOffset + index] <= MAXIMUM_ABSOLUTE_COST`:``};
  scenarioMinimum[scenarioMinimumOffset + index] =
    select(getNaN(), scenarioMinima[scenarioMinimaOffset + index], completeResult);
  if (index == 0u) {
    complete[completeOffset] = select(0u, 1u, completeResult);
    invalidCount[invalidCountOffset] = count;
    var tailState = vec3u(0u);
    if (completeResult) {
      tailState = getRobustTail(alphaBits, SCENARIO_COUNT);
    }
    tail[tailOffset] = tailState.x;
    tail[tailOffset + 1u] = tailState.y;
    tail[tailOffset + 2u] = tailState.z;
  }`}),y(e,{id:`${t}-regret-profiles`,operation:d,variant:`regret-profiles`,invocationCount:u,constants:m,bindings:[S(`transposedCosts`,F),S(`scenarioMinima`,R),S(`tail`,V),S(`rawRegrets`,W,`read_write`),S(`regrets`,l.regrets,`read_write`),...$],declarations:`
${A}
${j}
${p}`,body:`
  let decision = index / SCENARIO_COUNT;
  let scenario = index % SCENARIO_COUNT;
  let cost = transposedCosts[transposedCostsOffset + scenario * DECISION_COUNT + decision];
  let difference = cost - scenarioMinima[scenarioMinimaOffset + scenario];
  let bits = bitcast<u32>(difference);
  let regret = select(0.0, difference, bits >= MINIMUM_NORMAL_BITS && bits < 0x80000000u);
  rawRegrets[rawRegretsOffset + index] = regret;
  regrets[regretsOffset + index] =
    select(getNaN(), regret, tail[tailOffset] != 0u && ${Q(`decision`)});`}),...x(`worst-regret`,`max`,W,D,G),y(e,{id:`${t}-cost-averages`,operation:d,variant:`cost-averages`,workgroupSize:256,invocationCount:2*r*256,guardIndex:!1,constants:m,bindings:[S(`sortedCostKeys`,H),S(`tail`,V),S(`averages`,K,`read_write`)],declarations:`
${A}
${w}`,body:`
  if (workgroupIndex >= 2u * DECISION_COUNT) { return; }
  let isTail = workgroupIndex >= DECISION_COUNT;
  let decision = workgroupIndex % DECISION_COUNT;
  let lane = localInvocationIndex;
  let tailCount = tail[tailOffset];
  let termCount = select(SCENARIO_COUNT, tailCount, isTail);
  let fraction = select(0u, tail[tailOffset + 1u], isTail);
  let fractionShift = tail[tailOffset + 2u];
  var term: RobustCostWords;
  if (tailCount != 0u && lane < termCount) {
    let excess = select(0u, fraction, lane + 1u == termCount);
    let key = sortedCostKeys[sortedCostKeysOffset + decision * SCENARIO_COUNT + lane];
    term = getRobustCostTerm(key, excess, fractionShift);
  }
  costSumTree[lane] = term;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      costSumTree[lane] = combineRobustCostWords(costSumTree[lane], costSumTree[lane + stride], false);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    var score = 0.0;
    if (tailCount != 0u) {
      var denominator = getRobustShiftedProduct(vec2u(0u, termCount), 149u);
      if (fraction != 0u) {
        let fractionalPart = getRobustShiftedProduct(vec2u(0u, fraction), 149u - fractionShift);
        denominator = combineRobustCostWords(denominator, fractionalPart, true);
      }
      score = roundRobustCostRatio(costSumTree[0], denominator);
    }
    averages[averagesOffset + workgroupIndex] = score;
  }`}),y(e,{id:`${t}-publish-scores`,operation:d,variant:`publish-scores`,invocationCount:r,constants:{DECISION_COUNT:r},bindings:[S(`regretMaxima`,G),S(`averages`,K),S(`tail`,V),S(`scores`,q,`read_write`),S(`maximumRegret`,l.maximumRegret,`read_write`),S(`conditionalValueAtRisk`,l.conditionalValueAtRisk,`read_write`),S(`expectedCost`,l.expectedCost,`read_write`),...$],declarations:`
override DECISION_COUNT: u32;
${p}`,body:`
  let eligible = ${Q(`index`)};
  let valid = tail[tailOffset] != 0u && eligible;
  let regretScore = regretMaxima[regretMaximaOffset + index];
  let meanScore = averages[averagesOffset + index];
  let tailScore = averages[averagesOffset + DECISION_COUNT + index];
  // 2^127 is finite and exceeds every eligible regret or cost score.
  let excludedScore = bitcast<f32>(0x7f000000u);
  scores[scoresOffset + ${M}u * DECISION_COUNT + index] = select(excludedScore, regretScore, eligible);
  scores[scoresOffset + ${N}u * DECISION_COUNT + index] = select(excludedScore, tailScore, eligible);
  scores[scoresOffset + ${P}u * DECISION_COUNT + index] = select(excludedScore, meanScore, eligible);
  let missing = getNaN();
  maximumRegret[maximumRegretOffset + index] = select(missing, regretScore, valid);
  conditionalValueAtRisk[conditionalValueAtRiskOffset + index] = select(missing, tailScore, valid);
  expectedCost[expectedCostOffset + index] = select(missing, meanScore, valid);`}),...x(`best-objective-scores`,`min`,q,O,J),y(e,{id:`${t}-match-best-scores`,operation:d,variant:`match-best-scores`,invocationCount:3*r,constants:{DECISION_COUNT:r},bindings:[S(`scores`,q),S(`bestScores`,J),S(`tail`,V),S(`matchingDecisions`,Y,`read_write`)],declarations:`override DECISION_COUNT: u32;`,body:`
  let objective = index / DECISION_COUNT;
  let decision = index % DECISION_COUNT;
  let matches = tail[tailOffset] != 0u &&
    scores[scoresOffset + index] == bestScores[bestScoresOffset + objective];
  matchingDecisions[matchingDecisionsOffset + index] = select(0xffffffffu, decision, matches);`}),...x(`select-decisions`,`min`,Y,O,l.selectedDecisions)]}var I=[`complete`,`invalidCount`],L=class{id;estimatedCommandNodeCount;props;constructor(n){let i=e(n,[`id`,`decisionCount`,`scenarioCount`,`costs`,`parameters`,`costsComplete`,`allowInfeasibleCosts`]);this.id=i.id??`robust-facility-choice`;let o=n.output;b(this.id,typeof o==`object`&&!!o,`output must contain the caller-owned views`);let d=e(o,[`scenarioMinimum`,`regrets`,`maximumRegret`,`conditionalValueAtRisk`,`expectedCost`,`selectedDecisions`,`status`]);b(this.id,typeof d.status==`object`&&d.status!==null,`output.status must contain complete and invalidCount`);let f=t(this.id,d.status,I);this.props={...i,output:{...d,status:f}};let{id:p}=this,{decisionCount:m,scenarioCount:h}=i;s(p,`decisionCount`,m,1,T),s(p,`scenarioCount`,h,1,256),b(p,i.allowInfeasibleCosts===void 0||typeof i.allowInfeasibleCosts==`boolean`,`allowInfeasibleCosts must be a boolean`),this.estimatedCommandNodeCount=14+(i.allowInfeasibleCosts?2:0),l(p,this.estimatedCommandNodeCount);let g=m*h;for(let[e,t,n,r]of[[`costs`,i.costs,`float32`,g],[`parameters`,i.parameters,`float32`,1],[`output.scenarioMinimum`,d.scenarioMinimum,`float32`,h],[`output.regrets`,d.regrets,`float32`,g],[`output.maximumRegret`,d.maximumRegret,`float32`,m],[`output.conditionalValueAtRisk`,d.conditionalValueAtRisk,`float32`,m],[`output.expectedCost`,d.expectedCost,`float32`,m],[`output.selectedDecisions`,d.selectedDecisions,`uint32`,3],[`output.status.complete`,f.complete,`uint32`,1],[`output.status.invalidCount`,f.invalidCount,`uint32`,1]])c(t,[n],`${p} ${e}`),a(p,e,t,r);i.costsComplete!==void 0&&(c(i.costsComplete,[`uint32`],`${p} costsComplete`),a(p,`costsComplete`,i.costsComplete,1));let _=this.getOutputViews();r(p,_),u(p,_,{costs:i.costs,parameters:i.parameters,costsComplete:i.costsComplete})}getCommandNodes(e){let{id:t,props:r}=this,{decisionCount:i,scenarioCount:a,costs:o,parameters:s,costsComplete:c}=r,l={costs:o,parameters:s,costsComplete:c,...this.getOutputViews()};return n(e,t,l),R(e.device,t,i,a),F(e,t,r)}getOutputViews(){let{output:e}=this.props;return{"output.scenarioMinimum":e.scenarioMinimum,"output.regrets":e.regrets,"output.maximumRegret":e.maximumRegret,"output.conditionalValueAtRisk":e.conditionalValueAtRisk,"output.expectedCost":e.expectedCost,"output.selectedDecisions":e.selectedDecisions,"output.status.complete":e.status.complete,"output.status.invalidCount":e.status.invalidCount}}};function R(e,t,n,r){let{limits:a}=e,s=Math.max(n*r,3*n,n+1,r+1,4)*4;i(e,t,`decisionCount and scenarioCount scratch`,s,`reduce decisionCount or scenarioCount`),o(t,`scratch byteLength`,s,a.maxBufferSize),o(t,`storage bindings per kernel`,8,a.maxStorageBuffersPerShaderStage),o(t,`segmented reduction workgroupSize`,256,Math.min(a.maxComputeWorkgroupSizeX,a.maxComputeInvocationsPerWorkgroup)),o(t,`cost accumulation workgroup storage bytes`,S,a.maxComputeWorkgroupStorageSize)}export{D as a,T as i,R as n,k as o,E as r,L as t};