import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{C as r,D as i,N as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as m}from"./spatial-output-validation-j0DABPkV.js";import{i as h,n as g,r as _}from"./gpu-poisson-disk-sample-Dz5MKiF2.js";import{n as v,t as y}from"./philox-random-CF1QEW4n.js";import{f as b}from"./wgsl-common-BKrfDSni.js";import{t as x}from"./gpu-reduction-3lRYdrui.js";import{t as S}from"./gpu-scan-DYqXBYCv.js";import{o as C,s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as T}from"./define-run-CmSjKmXo.js";import{o as E}from"./pointer-overlay-BrluZLp7.js";import{em as D}from"./entry-preview-BpX85BBF.js";var O=`poisson-disk-sample-elimination`,k=2**-100,A=2**100,j=1162627405;function M(e,t=0){u(O,`domainArea`,e,k,A),o(O,`seed`,t,0,4294967295);let n=new Uint32Array(2);return n[0]=t,new Float32Array(n.buffer)[1]=e,n}function N(e,r,i){let a=t(e,r.spatialContext,{...n,metricsByCoordinateSpace:{planar:[`native`]}}),{domainArea:s,sampleCount:c,maximumIterations:l}=r,d=r.seed??0;return u(e,`domainArea`,s,k,A),o(e,`sampleCount`,c,0,i),o(e,`seed`,d,0,4294967295),l!==void 0&&o(e,`maximumIterations`,l,0,i),Object.freeze({spatialContext:a,domainArea:Math.fround(s),sampleCount:c,maximumIterations:l,seed:d})}var P=128,F=`
const RETAINED_COUNT_WORD: u32 = 0u;
const ITERATION_COUNT_WORD: u32 = 1u;
const PARAMETERS_VALID_WORD: u32 = 2u;
const HALF_CUTOFF_WORD: u32 = 3u;
const LOWER_FRACTION_WORD: u32 = 4u;
const SEED_WORD: u32 = 5u;
`,I=`
fn readCandidate(row: u32) -> vec2<f32> {
  let base = candidatePositionsOffset + 2u * row;
  return vec2<f32>(
    bitcast<f32>(candidatePositions[base]),
    bitcast<f32>(candidatePositions[base + 1u]));
}
`,L=b,R=`
  let base = candidatePositionsOffset + 2u * index;
  let finite = isFiniteValueBits(candidatePositions[base]) &&
    isFiniteValueBits(candidatePositions[base + 1u]);
  liveRows[liveRowsOffset + index] = select(0u, 1u, finite);`;function z(e,t){let n=e?`parameters[parametersOffset + 1u]`:`bitcast<u32>(DOMAIN_AREA)`,r=e?`parameters[parametersOffset]`:`SEED`;return{declarations:`
${F}
${b}
override SAMPLE_COUNT: u32;
override MINIMUM_AREA: f32;
override MAXIMUM_AREA: f32;
${e?``:`override DOMAIN_AREA: f32; override SEED: u32;`}`,body:`
  let areaBits = ${n};
  // Positive binary32 values are ordered by their unsigned encodings.
  let valid = isFiniteValueBits(areaBits) &&
    areaBits >= bitcast<u32>(MINIMUM_AREA) && areaBits <= bitcast<u32>(MAXIMUM_AREA);
  let total = select(0u, eligibleCount[eligibleCountOffset], valid);
  state[stateOffset + RETAINED_COUNT_WORD] = total;
  state[stateOffset + ITERATION_COUNT_WORD] = 0u;
  state[stateOffset + PARAMETERS_VALID_WORD] = select(0u, 1u, valid);
  state[stateOffset + HALF_CUTOFF_WORD] = 0u;
  state[stateOffset + LOWER_FRACTION_WORD] = 0u;
  state[stateOffset + SEED_WORD] = ${r};
  if (SAMPLE_COUNT > 0u && total > SAMPLE_COUNT) {
    let area = bitcast<f32>(areaBits);
    let halfCutoff = sqrt(area / (2.0 * sqrt(3.0) * f32(SAMPLE_COUNT)));
    let ratio = f32(SAMPLE_COUNT) / f32(total);
    let lowerFraction = 0.65 * (1.0 - ratio * sqrt(ratio));
    state[stateOffset + HALF_CUTOFF_WORD] = bitcast<u32>(halfCutoff);
    state[stateOffset + LOWER_FRACTION_WORD] = bitcast<u32>(lowerFraction);
  }
  ${t?`${t.armWGSL}
  if (total <= SAMPLE_COUNT) { ${t.disarmWGSL} }`:``}`}}var B=`
${F}
${I}
override CANDIDATE_COUNT: u32;
`,V=`
  let firstRow = index / CANDIDATE_COUNT;
  let secondRow = index % CANDIDATE_COUNT;
  if (firstRow > secondRow) { return; }
  var weight = 0u;
  if (firstRow != secondRow &&
      liveRows[liveRowsOffset + firstRow] != 0u &&
      liveRows[liveRowsOffset + secondRow] != 0u) {
    let halfCutoff = bitcast<f32>(state[stateOffset + HALF_CUTOFF_WORD]);
    let lowerFraction = bitcast<f32>(state[stateOffset + LOWER_FRACTION_WORD]);
    // Half-scale before subtraction keeps even the largest finite coordinate differences finite.
    let halfDelta = abs(0.5 * readCandidate(firstRow) - 0.5 * readCandidate(secondRow));
    let boundedDelta = min(halfDelta, vec2<f32>(halfCutoff)) / vec2<f32>(halfCutoff);
    let distanceFraction = clamp(length(boundedDelta), lowerFraction, 1.0);
    let complement = 1.0 - distanceFraction;
    let square = complement * complement;
    let fourthPower = square * square;
    weight = bitcast<u32>(fourthPower * fourthPower);
  }
  pairWeights[pairWeightsOffset + index] = weight;
  if (firstRow != secondRow) {
    pairWeights[pairWeightsOffset + secondRow * CANDIDATE_COUNT + firstRow] = weight;
  }`,H=`
const SCORE_WORD_COUNT: u32 = 5u;
alias EliminationScore = array<u32, 5>;

// The pair table stores nonnegative binary32 weight bits. Accumulate in units of 2^-149
// so addition, comparison and removal retain every bit produced by the weight kernel.
fn changeEliminationScore(score: EliminationScore, weightBits: u32, subtract: bool) -> EliminationScore {
  if (weightBits == 0u) { return score; }
  let exponent = weightBits >> 23u;
  let significand = (weightBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let firstWord = shift / 32u;
  let firstBit = shift % 32u;
  var term: EliminationScore;
  term[firstWord] = significand << firstBit;
  term[firstWord + 1u] = (significand >> 1u) >> (31u - firstBit);

  var result = score;
  var carry = select(0u, 1u, subtract);
  for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
    let operand = select(term[word], ~term[word], subtract);
    let partial = result[word] + operand;
    let sum = partial + carry;
    carry = select(0u, 1u, partial < result[word] || sum < partial);
    result[word] = sum;
  }
  return result;
}
`,U=`
${F}
${H}
${v}
override CANDIDATE_COUNT: u32;
`,W=`
  var total: EliminationScore;
  for (var otherRow = 0u; otherRow < CANDIDATE_COUNT; otherRow += 1u) {
    total = changeEliminationScore(
      total, pairWeights[pairWeightsOffset + index * CANDIDATE_COUNT + otherRow], false);
  }
  for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
    scores[scoresOffset + index * SCORE_WORD_COUNT + word] = total[word];
  }
  let key = vec2<u32>(state[stateOffset + SEED_WORD], ${y.poissonDiskSampling.id}u);
  priorities[prioritiesOffset + index] =
    philox4x32(vec4<u32>(index, 0u, 0u, ${j}u), key).x;`,G=`
${F}
${H}
override CANDIDATE_COUNT: u32;
struct EliminationCandidate {
  score: EliminationScore,
  priority: u32,
  rowPlusOne: u32,
}
var<workgroup> winners: array<EliminationCandidate, ${P}>;
fn eliminationComesFirst(first: EliminationCandidate, second: EliminationCandidate) -> bool {
  if (first.rowPlusOne == 0u || second.rowPlusOne == 0u) {
    return first.rowPlusOne > second.rowPlusOne;
  }
  var firstScore = first.score;
  var secondScore = second.score;
  for (var wordCount = SCORE_WORD_COUNT; wordCount > 0u; wordCount -= 1u) {
    let word = wordCount - 1u;
    if (firstScore[word] != secondScore[word]) { return firstScore[word] > secondScore[word]; }
  }
  return first.priority > second.priority ||
    (first.priority == second.priority && first.rowPlusOne > second.rowPlusOne);
}`,K=`
  let lane = localInvocationIndex;
  var candidate: EliminationCandidate;
  let scoreBase = scoresOffset + lane * SCORE_WORD_COUNT;
  if (lane < CANDIDATE_COUNT && liveRows[liveRowsOffset + lane] != 0u) {
    for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
      candidate.score[word] = scores[scoreBase + word];
    }
    candidate.priority = priorities[prioritiesOffset + lane];
    candidate.rowPlusOne = lane + 1u;
  }
  winners[lane] = candidate;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let other = winners[lane + stride];
      if (eliminationComesFirst(other, winners[lane])) { winners[lane] = other; }
    }
    workgroupBarrier();
  }
  // The indirect gate guarantees a surplus and hence a live winner.
  let removedRow = winners[0].rowPlusOne - 1u;
  if (candidate.rowPlusOne != 0u) {
    if (lane == removedRow) {
      liveRows[liveRowsOffset + lane] = 0u;
    } else {
      let weight = pairWeights[pairWeightsOffset + lane * CANDIDATE_COUNT + removedRow];
      var remainingScore = changeEliminationScore(candidate.score, weight, true);
      for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
        scores[scoreBase + word] = remainingScore[word];
      }
    }
  }
  if (lane == 0u) {
    state[stateOffset + RETAINED_COUNT_WORD] -= 1u;
    state[stateOffset + ITERATION_COUNT_WORD] += 1u;
  }`,q=`
  if (state[stateOffset + PARAMETERS_VALID_WORD] == 0u || liveRows[liveRowsOffset + index] == 0u) { return; }
  let destination = prefix[prefixOffset + index] - 1u;
  if (destination >= CAPACITY) { return; }
  ids[idsOffset + destination] = index;
  positions[positionsOffset + 2u * destination] = candidatePositions[candidatePositionsOffset + 2u * index];
  positions[positionsOffset + 2u * destination + 1u] = candidatePositions[candidatePositionsOffset + 2u * index + 1u];`,J=`
  let retained = state[stateOffset + RETAINED_COUNT_WORD];
  let valid = state[stateOffset + PARAMETERS_VALID_WORD] != 0u;
  count[countOffset] = min(retained, CAPACITY);
  requiredCount[requiredCountOffset] = retained;
  overflow[overflowOffset] = select(0u, 1u, retained > CAPACITY);
  complete[completeOffset] = select(0u, 1u, valid && retained == SAMPLE_COUNT && retained <= CAPACITY);`,Y=`
  let retained = state[stateOffset + RETAINED_COUNT_WORD];
  let valid = state[stateOffset + PARAMETERS_VALID_WORD] != 0u;
  unresolvedCount[unresolvedCountOffset] = max(retained, SAMPLE_COUNT) - min(retained, SAMPLE_COUNT);
  iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT_WORD];
  converged[convergedOffset] = select(0u, 1u, valid && retained == SAMPLE_COUNT);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid && retained > SAMPLE_COUNT);
  approximation[approximationOffset] = 1u;`,X=`GPUPoissonDiskSampleElimination`;function Z(e,t,n){return{name:e,view:t,access:n,type:`u32`}}function ee(e,t){let{id:n,candidatePositions:r,parameters:i,output:a,sampleCount:o,roundCount:s}=t,c=r.length,l=Math.max(c,1),u=d(e,`${n}-live-rows`,`uint32`,l),f=d(e,`${n}-eligible-count`,`uint32`,1),p=d(e,`${n}-state`,`uint32`,6),m=[],h=(t,r)=>{m.push(w(e,{id:`${n}-${t}`,operation:X,...r}))},g=c>0&&o>0;h(`classify`,{variant:`candidate-eligibility`,invocationCount:l,bindings:[Z(`liveRows`,u,`read_write`),...g?[Z(`candidatePositions`,r,`read`)]:[]],declarations:g?L:void 0,body:g?R:`liveRows[liveRowsOffset + index] = 0u;`}),m.push(...new x({id:`${n}-count-eligible`,operation:`sum`,input:u,output:f}).getCommandNodes(e));let _=s>0?C(e,{id:`${n}-dispatch`,operation:X,shapes:[[c**2],[c],[P,P]]}):void 0;if(h(`open`,{variant:`initialize-elimination-state`,invocationCount:1,bindings:[Z(`eligibleCount`,f,`read`),Z(`state`,p,`read_write`),...i?[Z(`parameters`,i,`read`)]:[],..._?[_.binding]:[]],constants:{SAMPLE_COUNT:o,MINIMUM_AREA:k,MAXIMUM_AREA:A,...i?{}:{DOMAIN_AREA:t.domainArea,SEED:t.seed}},...z(!!i,_)}),_){let t={CANDIDATE_COUNT:c},i=d(e,`${n}-weights`,`uint32`,c**2),a=d(e,`${n}-scores`,`uint32`,c*5),l=d(e,`${n}-priorities`,`uint32`,c);h(`pair-weights`,{variant:`symmetric-pair-weights`,invocationCount:c**2,constants:t,bindings:[Z(`liveRows`,u,`read`),Z(`candidatePositions`,r,`read`),Z(`state`,p,`read`),Z(`pairWeights`,i,`read_write`)],declarations:B,body:V,..._.getGate(0)}),h(`scores`,{variant:`initialize-elimination-scores`,invocationCount:c,constants:t,bindings:[Z(`pairWeights`,i,`read`),Z(`state`,p,`read`),Z(`scores`,a,`read_write`),Z(`priorities`,l,`read_write`)],declarations:U,body:W,..._.getGate(1)});for(let e=0;e<s;e++)h(`round-${e}`,{variant:`eliminate-crowded-candidate`,invocationCount:P,workgroupSize:P,guardIndex:!1,constants:t,bindings:[Z(`pairWeights`,i,`read`),Z(`priorities`,l,`read`),Z(`liveRows`,u,`read_write`),Z(`scores`,a,`read_write`),Z(`state`,p,`read_write`)],declarations:G,body:K,..._.getGate(2)}),e+1<s&&h(`round-${e}-close`,{variant:`close-elimination-round`,invocationCount:1,constants:{SAMPLE_COUNT:o},bindings:[Z(`state`,p,`read`),_.binding],declarations:F+`override SAMPLE_COUNT: u32;`,body:`
  if (state[stateOffset + RETAINED_COUNT_WORD] <= SAMPLE_COUNT) {
    ${_.disarmWGSL}
  }`})}let v=a.ids.length;if(g&&v>0){let t=d(e,`${n}-prefix`,`uint32`,c);m.push(...new S({id:`${n}-scan-survivors`,input:u,output:t,mode:`inclusive`}).getCommandNodes(e)),h(`scatter`,{variant:`scatter-survivors`,invocationCount:c,bindings:[Z(`candidatePositions`,r,`read`),Z(`liveRows`,u,`read`),Z(`prefix`,t,`read`),Z(`state`,p,`read`),Z(`ids`,a.ids,`read_write`),Z(`positions`,a.positions,`read_write`)],declarations:F+`override CAPACITY: u32;`,constants:{CAPACITY:v},body:q})}let{status:y}=a;return h(`publish-cardinality`,{variant:`publish-cardinality`,invocationCount:1,bindings:[Z(`state`,p,`read`),Z(`count`,y.count,`read_write`),Z(`requiredCount`,y.requiredCount,`read_write`),Z(`overflow`,y.overflow,`read_write`),Z(`complete`,y.complete,`read_write`)],declarations:F+`override SAMPLE_COUNT: u32; override CAPACITY: u32;`,constants:{SAMPLE_COUNT:o,CAPACITY:v},body:J}),h(`publish-progress`,{variant:`publish-progress`,invocationCount:1,bindings:[Z(`state`,p,`read`),Z(`unresolvedCount`,y.unresolvedCount,`read_write`),Z(`iterationCount`,y.iterationCount,`read_write`),Z(`converged`,y.converged,`read_write`),Z(`iterationLimitReached`,y.iterationLimitReached,`read_write`),Z(`approximation`,y.approximation,`read_write`)],declarations:F+`override SAMPLE_COUNT: u32;`,constants:{SAMPLE_COUNT:o},body:Y}),m}var te=[`count`,`requiredCount`,`overflow`,`complete`],ne=[`unresolvedCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],re=class{id;spatialContext;estimatedCommandNodeCount;candidatePositions;settings;parameters;roundCount;output;constructor(t){let n=f(t,[`id`,`spatialContext`,`candidatePositions`,`domainArea`,`sampleCount`,`maximumIterations`,`seed`,`parameters`,`output`]),r=n.id??`poisson-disk-sample-elimination`;this.id=r,this.settings=N(r,n,128),this.spatialContext=this.settings.spatialContext;let i={id:r,contributor:`GPUPoissonDiskSampleElimination`};this.candidatePositions=n.candidatePositions,this.parameters=n.parameters,s(this.candidatePositions,[`float32x2`],i,`candidatePositions`),o(r,`candidatePositions rows`,this.candidatePositions.length,0,128),this.parameters!==void 0&&(s(this.parameters,[`uint32`],i,`parameters`),a(r,`parameters`,this.parameters,2)),e(r,n.output&&typeof n.output==`object`,`output must contain positions, ids and status`);let u=f(n.output,[`ids`,`positions`,`status`]);e(r,u.status&&typeof u.status==`object`,`output.status must contain the named uint32 scalars`),_(r,u.status);let d=f(u.status,g);this.output=Object.freeze({...u,status:d}),s(u.ids,[`uint32`],i,`output.ids`),o(r,`output.ids capacity`,u.ids.length,0,h),s(u.positions,[`float32x2`],i,`output.positions`),a(r,`output.positions`,u.positions,u.ids.length,`output.ids capacity`);for(let e of g)s(d[e],[`uint32`],i,`output.status.${e}`),a(r,`output.status.${e}`,d[e],1);let p=this.getOutputViews();l(r,p,this.getInputViews()),m(r,p,[[u.ids,u.positions],te.map(e=>d[e]),ne.map(e=>d[e])]);let v=Math.max(0,this.candidatePositions.length-this.settings.sampleCount);this.roundCount=this.settings.sampleCount===0?0:Math.min(v,this.settings.maximumIterations??v),this.estimatedCommandNodeCount=13+2*this.roundCount,c(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,candidatePositions:n,roundCount:a,output:o}=this,s={...this.getInputViews(),...this.getOutputViews()};i(t,e,Object.values(s));let c=n.length>0&&this.settings.sampleCount>0,l=c&&o.ids.length>0;return p(e,t,{...s,candidatePositions:c?n:void 0,"output.ids":l?o.ids:void 0,"output.positions":l?o.positions:void 0}),a>0&&(r(e.device,t,`candidatePositions pair weight matrix`,n.length**2*Uint32Array.BYTES_PER_ELEMENT,`reduce candidatePositions rows`),r(e.device,t,`candidatePositions elimination scores`,n.length*5*Uint32Array.BYTES_PER_ELEMENT,`reduce candidatePositions rows`)),ee(e,{id:t,candidatePositions:n,parameters:this.parameters,output:this.output,roundCount:a,domainArea:this.settings.domainArea,sampleCount:this.settings.sampleCount,seed:this.settings.seed})}getInputViews(){return{candidatePositions:this.candidatePositions,parameters:this.parameters}}getOutputViews(){let{ids:e,positions:t,status:n}=this.output;return{"output.ids":e,"output.positions":t,...Object.fromEntries(g.map(e=>[`output.status.${e}`,n[e]]))}}},Q=[.5,.5],$=37,ie=T({parameters:D,rebuildOn:[`sampleCount`],caption:`Move a candidate through the cloud. Bright points survive weighted elimination.`,createInputs({world:e}){return Float32Array.of(Q[0],1-Q[1],.19,.26,.19,.26,.23,.29,.21,.2,.14,.22,.39,.69,.33,.7,.45,.7,.37,.75,.41,.63,.7,.36,.64,.36,.76,.37,.69,.43,.72,.3,.81,.74,.77,.71,.83,.66,.86,.79,.13,.63,.53,.24,.6,.8,.85,.26).map((t,n)=>n%2==0?t*e.width:t)},build(e,t,n){let r=e.upload(`candidate-positions`,`float32x2`,t),i=e.upload(`parameters`,`uint32`,M(n.domainArea,$)),a=e.allocate(`ids`,`uint32`,n.sampleCount),o=e.allocate(`positions`,`float32x2`,n.sampleCount),s=e.allocate(`count`,`uint32`,1),c=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new re({candidatePositions:r.view,sampleCount:n.sampleCount,domainArea:n.domainArea,parameters:i.view,output:{ids:a.view,positions:o.view,status:{count:s.view,requiredCount:c(`required-count`),overflow:c(`overflow`),complete:c(`complete`),unresolvedCount:c(`unresolved-count`),iterationCount:c(`iteration-count`),converged:c(`converged`),iterationLimitReached:c(`iteration-limit-reached`),approximation:c(`approximation`)}}})),{outputs:{candidatePositions:r,positions:o,count:s},update(e){r.write(t),i.write(M(e.domainArea,$))}}},interaction:{kind:`place`,hint:`move a candidate`,rest:Q,resolve(e,{inputs:t,outputs:n,world:r,values:i,peek:a}){let o=Math.fround(E(e.unitX,.08,.92)*r.width),s=Math.fround(E(1-e.unitY,.08,.92)),c=t[0]!==o||t[1]!==s;t[0]=o,t[1]=s;let l=a(n.count)?.[0];return{rerun:c,glyphs:[{shape:`crosshair`,at:[o,s]}],readout:l===void 0?`sampleCount ${i.sampleCount}`:`${l} retained`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.candidatePositions,radius:3},{layer:`dots`,positions:e.positions,radius:10,color:[...t.categories[1],1]}]});export{ie as default};