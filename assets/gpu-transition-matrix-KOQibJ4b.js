import{d as e,r as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,D as a,O as o,_ as s,j as c,l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as f,r as p}from"./wgsl-common-BKrfDSni.js";import{n as m}from"./status-MPS6789t.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{n as g}from"./incomplete-gamma-wgsl-viF5CiZB.js";import{t as _}from"./wgsl-poisson-observed-term-Q2vh0R0m.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";var y=`
struct TransitionCount { high: u32, low: u32 }
struct TransitionProduct { first: u32, second: u32, third: u32, fourth: u32 }
struct TransitionWordDifference { word: u32, borrow: u32 }
fn addTransitionCounts(left: TransitionCount, right: TransitionCount) -> TransitionCount {
  let low: u32 = left.low + right.low;
  return TransitionCount(left.high + right.high + select(0u, 1u, low < left.low), low);
}
fn transitionCountToFloat(value: TransitionCount) -> f32 {
  return f32(value.high) * 4294967296.0 + f32(value.low);
}
// Exact 32 x 32 -> 64 bits, using four 16-bit products.
fn multiplyTransitionWords(left: u32, right: u32) -> TransitionCount {
  let leftLow: u32 = left & 65535u;
  let leftHigh: u32 = (left >> 16u) & 65535u;
  let rightLow: u32 = right & 65535u;
  let rightHigh: u32 = (right >> 16u) & 65535u;
  let lowLow: u32 = leftLow * rightLow;
  let lowHigh: u32 = leftLow * rightHigh;
  let highLow: u32 = leftHigh * rightLow;
  let middle: u32 = ((lowLow >> 16u) & 65535u) + (lowHigh & 65535u) + (highLow & 65535u);
  return TransitionCount(leftHigh * rightHigh + ((lowHigh >> 16u) & 65535u) + ((highLow >> 16u) & 65535u) + (middle >> 16u),
    u32((lowLow & 65535u) | (middle << 16u)));
}
fn addTransitionProducts(left: TransitionProduct, right: TransitionProduct) -> TransitionProduct {
  let first = addTransitionCounts(TransitionCount(0u, left.first), TransitionCount(0u, right.first));
  let second = addTransitionCounts(addTransitionCounts(TransitionCount(0u, left.second), TransitionCount(0u, right.second)), TransitionCount(0u, first.high));
  let third = addTransitionCounts(addTransitionCounts(TransitionCount(0u, left.third), TransitionCount(0u, right.third)), TransitionCount(0u, second.high));
  return TransitionProduct(first.low, second.low, third.low, left.fourth + right.fourth + third.high);
}
fn multiplyTransitionCounts(left: TransitionCount, right: TransitionCount) -> TransitionProduct {
  let low = multiplyTransitionWords(left.low, right.low);
  let crossFirst = multiplyTransitionWords(left.high, right.low);
  let crossSecond = multiplyTransitionWords(left.low, right.high);
  let high = multiplyTransitionWords(left.high, right.high);
  return addTransitionProducts(addTransitionProducts(TransitionProduct(low.low, low.high, 0u, 0u),
    TransitionProduct(0u, crossFirst.low, crossFirst.high, 0u)),
    addTransitionProducts(TransitionProduct(0u, crossSecond.low, crossSecond.high, 0u), TransitionProduct(0u, 0u, high.low, high.high)));
}
fn subtractTransitionWord(larger: u32, smaller: u32, borrow: u32) -> TransitionWordDifference {
  let partial: u32 = larger - smaller;
  return TransitionWordDifference(partial - borrow, select(0u, 1u, larger < smaller || partial < borrow));
}
fn getTransitionProductDifference(observed: u32, pooledTotal: TransitionCount, regimeTotal: TransitionCount, pooledCount: TransitionCount) -> f32 {
  let observedProduct = multiplyTransitionCounts(TransitionCount(0u, observed), pooledTotal);
  let expectedProduct = multiplyTransitionCounts(regimeTotal, pooledCount);
  let negative = observedProduct.fourth < expectedProduct.fourth ||
    (observedProduct.fourth == expectedProduct.fourth && (observedProduct.third < expectedProduct.third ||
    (observedProduct.third == expectedProduct.third && (observedProduct.second < expectedProduct.second ||
    (observedProduct.second == expectedProduct.second && observedProduct.first < expectedProduct.first)))));
  var larger = observedProduct;
  var smaller = expectedProduct;
  if (negative) { larger = expectedProduct; smaller = observedProduct; }
  let first = subtractTransitionWord(larger.first, smaller.first, 0u);
  let second = subtractTransitionWord(larger.second, smaller.second, first.borrow);
  let third = subtractTransitionWord(larger.third, smaller.third, second.borrow);
  let fourth = subtractTransitionWord(larger.fourth, smaller.fourth, third.borrow);
  let value = ((f32(fourth.word) * 4294967296.0 + f32(third.word)) * 4294967296.0 + f32(second.word)) * 4294967296.0 + f32(first.word);
  return select(value, -value, negative);
}
`;function b(t,n){let{id:a,counts:o,classCount:s,conditionCount:c,minimumTransitions:l,output:u}=n,d=[],m=c*s,v=m*s,b=!!(u.homogeneity||u.steadyStates&&c>1);i(t.device,a,`summary counts`,v*4,`reduce conditionCount or classCount`);let x=(n,r)=>e(t,`${a}-${n}`,`float32`,r),S=(n,r)=>e(t,`${a}-${n}`,`uint32`,r),C=(e,t,n=!1)=>({name:e,view:t,type:t.format===`float32`?`f32`:`u32`,access:n?`read_write`:`read`}),w=`const K: u32 = ${s}u;
const C: u32 = ${c}u;
const MINIMUM_TRANSITIONS: u32 = ${l}u;`,T=(e,n,i,o)=>{d.push(r(t,{id:`${a}-${e}`,operation:`GPUTransitionDiagnostics`,variant:e,invocationCount:n,bindings:i,declarations:`${w}\n${_}\n${y}`,body:o}))},E=(n,r)=>{let i=e(t,`${a}-${n}-result`,r.format,1);return d.push(...new h({id:`${a}-${n}`,input:r,output:i,operation:`sum`}).getCommandNodes(t)),i},D=(e,n,r,o,s,l)=>{let u=c,d=n,f,p=0;do{let n=Math.ceil(u/256),s=r*n;i(t.device,a,`${e} integer partials`,s*4,`reduce conditionCount or classCount`);let c=S(`${e}-${p}-low`,s),l=S(`${e}-${p}-high`,s);T(`${e}-${p}`,s,[C(`low`,d),...f?[C(`high`,f)]:[],C(`nextLow`,c,!0),C(`nextHigh`,l,!0)],`let segment = index / ${n}u;
  let tile = index % ${n}u;
  var lowTotal = 0u;
  var highTotal = 0u;
  for (var term = 0u; term < 256u; term++) {
    let condition = tile * 256u + term;
    if (condition < ${u}u) {
      let address = ${p===0&&!o?`condition * ${r}u + segment`:`segment * ${u}u + condition`};
      let value = low[lowOffset + address];
      let next: u32 = lowTotal + value;
      highTotal += select(0u, 1u, next < lowTotal)${f?` + high[highOffset + address]`:``};
      lowTotal = next;
    }
  }
  nextLow[nextLowOffset + index] = lowTotal;
  nextHigh[nextHighOffset + index] = highTotal;`),d=c,f=l,u=n,p++}while(u>1);T(`${e}-publish`,r,[C(`low`,d),...s.format===`float32`?[C(`high`,f)]:[],C(`result`,s,!0),...l?[C(`integerResult`,l,!0)]:[]],(s.format===`float32`?`result[resultOffset + index] = f32(high[highOffset + index]) * 4294967296.0 + f32(low[lowOffset + index]);`:`result[resultOffset + index] = low[lowOffset + index];`)+(l?`
  integerResult[integerResultOffset + index * 2u] = low[lowOffset + index];
  integerResult[integerResultOffset + index * 2u + 1u] = high[highOffset + index];`:``))};u.status?.converged&&T(`reset-converged`,1,[C(`converged`,u.status.converged,!0)],`converged[convergedOffset] = 1u;`);let O,k=u.homogeneity?S(`pooled-integers`,2*s*s):void 0;if(b&&(O=x(`pooled-counts`,s*s),D(`pool-conditions`,o,s*s,!1,O,k)),!u.homogeneity&&!u.stateSparsity)return{nodes:d,pooledCounts:O};let A=u.homogeneity?x(`regime-totals`,m):void 0,j=u.homogeneity?S(`active-regimes`,m):void 0,M=u.stateSparsity?S(`sparse-rows`,m):void 0,N=u.stateSparsity?S(`empty-rows`,m):void 0;if(T(`regime-rows`,m,[C(`counts`,o),...A?[C(`totals`,A,!0),C(`hasRegime`,j,!0)]:[],...M?[C(`sparse`,M,!0),C(`empty`,N,!0)]:[]],`let origin = index / C;
  let condition = index % C;
  let base = (condition * K + origin) * K;
  var total = 0.0;
  var integerTotal = 0u;
  var overflowed = false;
  for (var destination = 0u; destination < K; destination++) {
    let count = counts[countsOffset + base + destination];
    total += f32(count);
    overflowed = overflowed || count > 0xffffffffu - integerTotal;
    integerTotal += count;
  }
  ${A?`totals[totalsOffset + index] = total;
  hasRegime[hasRegimeOffset + index] = select(0u, 1u, total > 0.0);`:``}
  ${M?`sparse[sparseOffset + index] = select(0u, 1u, !overflowed && integerTotal > 0u && integerTotal < MINIMUM_TRANSITIONS);
  empty[emptyOffset + index] = select(0u, 1u, !overflowed && integerTotal == 0u);`:``}`),u.stateSparsity){let e=E(`sum-sparse`,M),t=E(`sum-empty`,N);T(`publish-sparsity`,1,[C(`sparse`,e),C(`empty`,t),C(`stateSparsity`,u.stateSparsity,!0)],`stateSparsity[stateSparsityOffset] = sparse[sparseOffset];
  stateSparsity[stateSparsityOffset + 1u] = empty[emptyOffset];`)}if(!u.homogeneity)return{nodes:d,pooledCounts:O};let P=S(`regime-counts`,s);D(`count-regimes`,j,s,!0,P);let F=x(`pooled-totals`,s),I=S(`nonzero-destinations`,s);T(`pooled-rows`,s,[C(`pooled`,O),C(`totals`,F,!0),C(`nonzero`,I,!0)],`var total = 0.0;
  var nonzeroCount = 0u;
  for (var destination = 0u; destination < K; destination++) {
    let count = pooled[pooledOffset + index * K + destination];
    total += count;
    nonzeroCount += select(0u, 1u, count > 0.0);
  }
  totals[totalsOffset + index] = total;
  nonzero[nonzeroOffset + index] = nonzeroCount;`);let L=x(`pearson-terms`,m),R=x(`likelihood-terms`,m);T(`homogeneity-terms`,m,[C(`counts`,o),C(`pooledIntegers`,k),C(`pooledTotals`,F),C(`totals`,A),C(`pearson`,L,!0),C(`likelihood`,R,!0)],`let origin = index / C;
  let condition = index % C;
  let regimeTotal = totals[totalsOffset + index];
  let pooledTotal = pooledTotals[pooledTotalsOffset + origin];
  var regimeTotalInteger = TransitionCount(0u, 0u);
  var pooledTotalInteger = TransitionCount(0u, 0u);
  for (var destination = 0u; destination < K; destination++) {
    regimeTotalInteger = addTransitionCounts(regimeTotalInteger, TransitionCount(0u, counts[countsOffset + (condition * K + origin) * K + destination]));
    let cell = (origin * K + destination) * 2u;
    pooledTotalInteger = addTransitionCounts(pooledTotalInteger, TransitionCount(pooledIntegers[pooledIntegersOffset + cell + 1u], pooledIntegers[pooledIntegersOffset + cell]));
  }
  var statistic = 0.0;
  var ratio = 0.0;
  if (regimeTotal > 0.0 && pooledTotal > 0.0) {
    for (var destination = 0u; destination < K; destination++) {
      let cell = (origin * K + destination) * 2u;
      let pooledCountInteger = TransitionCount(pooledIntegers[pooledIntegersOffset + cell + 1u], pooledIntegers[pooledIntegersOffset + cell]);
      let pooledCount = transitionCountToFloat(pooledCountInteger);
      let expected = regimeTotal * pooledCount / pooledTotal;
      if (expected > 0.0) {
        // Integer products retain a one-count residual even above binary64 precision.
        let observedInteger = counts[countsOffset + (condition * K + origin) * K + destination];
        let difference = getTransitionProductDifference(observedInteger, pooledTotalInteger, regimeTotalInteger, pooledCountInteger) / pooledTotal;
        statistic += difference * difference / expected;
        ratio += expected * getEntropyExcess(difference / expected);
      }
    }
  }
  pearson[pearsonOffset + index] = statistic;
  likelihood[likelihoodOffset + index] = ratio;`);let z=E(`sum-pearson`,L),B=E(`sum-likelihood`,R);return d.push(r(t,{id:`${a}-publish-homogeneity`,operation:`GPUTransitionDiagnostics`,variant:`publish-homogeneity`,bindings:[C(`pearson`,z),C(`likelihood`,B),C(`regimes`,P),C(`nonzero`,I),C(`homogeneity`,u.homogeneity,!0)],invocationCount:1,declarations:`${w}\n${p}\n${f}\n${g}`,body:`var degreesOfFreedom = 0.0;
  for (var origin = 0u; origin < K; origin++) {
    let regimeCount = regimes[regimesOffset + origin];
    let destinations = nonzero[nonzeroOffset + origin];
    if (regimeCount > 0u && destinations > 0u) {
      degreesOfFreedom += f32(regimeCount - 1u) * f32(destinations - 1u);
    }
  }
  let statistic = pearson[pearsonOffset];
  let ratio = max(2.0 * likelihood[likelihoodOffset], 0.0);
  let nan = getNaN();
  homogeneity[homogeneityOffset] = statistic;
  homogeneity[homogeneityOffset + 1u] = select(nan, getChiSquareSurvivalValue(statistic, degreesOfFreedom), degreesOfFreedom > 0.0);
  homogeneity[homogeneityOffset + 2u] = ratio;
  homogeneity[homogeneityOffset + 3u] = select(nan, getChiSquareSurvivalValue(ratio, degreesOfFreedom), degreesOfFreedom > 0.0);
  homogeneity[homogeneityOffset + 4u] = degreesOfFreedom;`})),{nodes:d,pooledCounts:O}}var x=`GPUTransitionDiagnostics`,S=64;function C(e){let{id:n,counts:r,classCount:i,conditionCount:a,minimumTransitions:o,output:s}=e,{homogeneity:c,steadyStates:l,stateSparsity:u,status:d}=s;return{id:n,counts:r,classCount:i,conditionCount:a,minimumTransitions:o,output:{homogeneity:c,steadyStates:l,stateSparsity:u,status:d?t(n??`transition-diagnostics`,d,[`converged`]):void 0}}}var w=class{id;props;conditionCount;chainCount;minimumTransitions;estimatedCommandNodeCount=S;constructor(e){e=C(e);let t=e.id??`transition-diagnostics`;this.id=t,u(t,this.estimatedCommandNodeCount),this.props=e,this.conditionCount=e.conditionCount??1,this.chainCount=this.conditionCount>1?this.conditionCount+1:1,this.minimumTransitions=e.minimumTransitions??5;let{classCount:r,output:i}=e;if(s(t,`classCount`,r,1,64),s(t,`conditionCount`,this.conditionCount),s(t,`minimumTransitions`,this.minimumTransitions,1,4294967295),n(e.counts,`${t} counts`),e.counts.length<this.conditionCount*r*r)throw Error(`${t} counts is too short`);if(i.homogeneity){if(c(i.homogeneity,[`float32`],`${t} output.homogeneity`),i.homogeneity.length<5)throw Error(`${t} output.homogeneity is too short`);if(this.conditionCount<2)throw Error(`${t} output.homogeneity needs conditionCount of at least 2`)}if(i.steadyStates&&(c(i.steadyStates,[`float32`],`${t} output.steadyStates`),i.steadyStates.length<this.chainCount*r))throw Error(`${t} output.steadyStates is too short`);if(i.stateSparsity&&(n(i.stateSparsity,`${t} output.stateSparsity`),i.stateSparsity.length<2))throw Error(`${t} output.stateSparsity is too short`);if(i.status&&(m(t,i.status),i.status.converged&&!i.steadyStates))throw Error(`${t} output.status.converged needs output.steadyStates`);let a=[i.homogeneity,i.steadyStates,i.stateSparsity,i.status?.converged];d(t,a,[e.counts]);let o=a.filter(e=>e!==void 0).map(e=>e.buffer);if(new Set(o).size!==o.length)throw Error(`${t} outputs must use separate buffers`)}getCommandNodes(t){let{id:n,props:o,conditionCount:s,chainCount:c,minimumTransitions:u}=this,{counts:d,classCount:f,output:m}=o,h=m.status?.converged;a(n,t,[d,m.homogeneity,m.steadyStates,m.stateSparsity,h]),v(t,n,{counts:d,...Object.fromEntries(l({...m,status:{converged:m.status?.converged}}).map((e,t)=>[`output[${t}]`,e]))}),m.steadyStates&&i(t.device,n,`chainWork`,c*f*f*4,`reduce conditionCount or classCount`);let g=`const K: u32 = ${f}u;
const C: u32 = ${s}u;
const MINIMUM_TRANSITIONS: u32 = ${u}u;`,_=[],y=b(t,{id:n,counts:d,classCount:f,conditionCount:s,minimumTransitions:u,output:m});_.push(...y.nodes);let S=y.pooledCounts;if(m.steadyStates){let i=e(t,`${n}-chain-work`,`float32`,c*f*f);_.push(r(t,{id:`${n}-steady-states`,operation:x,variant:`steady-states`,bindings:[{name:`counts`,view:d,type:`u32`,access:`read`},...S?[{name:`pooledCounts`,view:S,type:`f32`,access:`read`}]:[],{name:`steadyStates`,view:m.steadyStates,type:`f32`,access:`read_write`},{name:`chainWork`,view:i,type:`f32`,access:`read_write`},...h?[{name:`converged`,view:h,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:c,declarations:`${g}
${p}
// Private memory: 2 * K words (at most 512 bytes), far below the 8,192-byte core limit.
var<private> usedStates: array<u32, ${f}>;
var<private> solution: array<f32, ${f}>;

// Transition count of one chain: chain 0 is the pooled chain when there are conditions.
fn getChainCount(chain: u32, origin: u32, to: u32) -> f32 {
  ${S?`if (chain == 0u) {
    return pooledCounts[pooledCountsOffset + origin * K + to];
  }
  return f32(counts[countsOffset + ((chain - 1u) * K + origin) * K + to]);`:`return f32(counts[countsOffset + origin * K + to]);`}
}`,body:`let chain = index;
  let workBase = chainWorkOffset + chain * K * K;
  let nan = getNaN();
  var activeCount = 0u;
  var solvable = true;
  for (var state = 0u; state < K; state++) {
    var outgoing = 0.0;
    var incoming = 0.0;
    for (var other = 0u; other < K; other++) {
      outgoing += getChainCount(chain, state, other);
      incoming += getChainCount(chain, other, state);
    }
    if (outgoing > 0.0 || incoming > 0.0) {
      usedStates[activeCount] = state;
      activeCount += 1u;
      if (outgoing == 0.0) {
        solvable = false;
      }
    }
  }
  if (activeCount == 0u) {
    // No transitions at all: nothing to solve, and not a failure of the solver.
    for (var state = 0u; state < K; state++) {
      steadyStates[steadyStatesOffset + chain * K + state] = nan;
    }
    return;
  }
  let m = activeCount;
  // GTH escape sums are only a one-sided test: transient higher-numbered states can escape
  // to a lower closed class. Check reachability from state 0 in both support directions.
  // Reuse solution as 0/1 reachability scratch before back-substitution overwrites it.
  for (var direction = 0u; direction < 2u; direction++) {
    for (var stateIndex = 0u; stateIndex < m; stateIndex++) {
      solution[stateIndex] = select(0.0, 1.0, stateIndex == 0u);
    }
    for (var traversal = 0u; traversal < m; traversal++) {
      var changed = false;
      for (var originIndex = 0u; originIndex < m; originIndex++) {
        if (solution[originIndex] == 0.0) { continue; }
        for (var destinationIndex = 0u; destinationIndex < m; destinationIndex++) {
          let origin = select(usedStates[originIndex], usedStates[destinationIndex], direction == 1u);
          let destination = select(usedStates[destinationIndex], usedStates[originIndex], direction == 1u);
          if (getChainCount(chain, origin, destination) > 0.0 && solution[destinationIndex] == 0.0) {
            solution[destinationIndex] = 1.0;
            changed = true;
          }
        }
      }
      if (!changed) { break; }
    }
    for (var stateIndex = 0u; stateIndex < m; stateIndex++) {
      if (solution[stateIndex] == 0.0) { solvable = false; }
    }
  }
  if (solvable) {
    for (var a = 0u; a < m; a++) {
      var rowTotal = 0.0;
      for (var b = 0u; b < m; b++) {
        rowTotal += getChainCount(chain, usedStates[a], usedStates[b]);
      }
      for (var b = 0u; b < m; b++) {
        chainWork[workBase + a * m + b] = getChainCount(chain, usedStates[a], usedStates[b]) / rowTotal;
      }
    }
    // Grassmann-Taksar-Heyman: eliminate the last state repeatedly. The sum of the remaining
    // outgoing probabilities of a state is zero only when it cannot reach the lower states.
    for (var k = m - 1u; k >= 1u; k--) {
      var escape = 0.0;
      for (var j = 0u; j < k; j++) {
        escape += chainWork[workBase + k * m + j];
      }
      if (!(escape > 0.0)) {
        solvable = false;
        break;
      }
      for (var i = 0u; i < k; i++) {
        chainWork[workBase + i * m + k] = chainWork[workBase + i * m + k] / escape;
      }
      for (var i = 0u; i < k; i++) {
        for (var j = 0u; j < k; j++) {
          chainWork[workBase + i * m + j] = chainWork[workBase + i * m + j] + chainWork[workBase + i * m + k] * chainWork[workBase + k * m + j];
        }
      }
    }
  }
  if (solvable) {
    solution[0] = 1.0;
    var total = 1.0;
    for (var k = 1u; k < m; k++) {
      var weight = 0.0;
      for (var i = 0u; i < k; i++) {
        weight += solution[i] * chainWork[workBase + i * m + k];
      }
      solution[k] = weight;
      total += weight;
    }
    // Float32 GTH weights can overflow on a highly biased chain. Do not certify NaN
    // probabilities as converged: publish the existing whole-chain failure convention.
    solvable = total > 0.0 && (bitcast<u32>(total) & 0x7f800000u) != 0x7f800000u;
  }
  if (solvable) {
    var total = 0.0;
    for (var stateIndex = 0u; stateIndex < m; stateIndex++) {
      total += solution[stateIndex];
    }
    for (var state = 0u; state < K; state++) {
      steadyStates[steadyStatesOffset + chain * K + state] = 0.0;
    }
    for (var a = 0u; a < m; a++) {
      steadyStates[steadyStatesOffset + chain * K + usedStates[a]] = solution[a] / total;
    }
  } else {
    for (var state = 0u; state < K; state++) {
      steadyStates[steadyStatesOffset + chain * K + state] = nan;
    }
    ${h?`atomicMin(&converged[convergedOffset], 0u);`:``}
  }`}))}return _}},T=`GPUTransitionMatrix`,E=65535,D=4294967295,O=2048,k=16,A=256;function j(e,t,r,i,a){let s=[t.counts,t.probabilities,t.rowTotals,t.ignored,t.homogeneity,t.steadyStates,t.stateSparsity,t.status?.converged].filter(e=>e!==void 0).map(e=>e.buffer);if(new Set(s).size!==s.length)throw Error(`${e} outputs must use separate buffers`);let l=i*r*r;if(o(e,`conditionCount * classCount * classCount`,l,D),n(t.counts,`${e} output.counts`),t.counts.length<l)throw Error(`${e} output.counts is too short`);if(t.probabilities&&(c(t.probabilities,[`float32`],`${e} output.probabilities`),t.probabilities.length<l))throw Error(`${e} output.probabilities is too short`);if(t.rowTotals&&(n(t.rowTotals,`${e} output.rowTotals`),t.rowTotals.length<i*r))throw Error(`${e} output.rowTotals is too short`);if(t.ignored&&(n(t.ignored,`${e} output.ignored`),t.ignored.length<1))throw Error(`${e} output.ignored must hold one row`);return t.homogeneity||t.steadyStates||t.stateSparsity||t.status?.converged?new w({id:`${e}-diagnostics`,counts:t.counts,classCount:r,conditionCount:i,minimumTransitions:a,output:{homogeneity:t.homogeneity,steadyStates:t.steadyStates,stateSparsity:t.stateSparsity,status:t.status}}):void 0}function M(e,t,n){let r=t.periodLag??1,i=t.conditionCount??1;s(e,`periodLag`,r),s(e,`periodCount`,t.periodCount,r+1),s(e,`classCount`,t.classCount,1,E),s(e,`conditionCount`,i),o(e,`conditionCount * classCount * classCount`,i*t.classCount**2,D),o(e,`rowCount * (periodCount - periodLag)`,n*(t.periodCount-r),D),o(e,`classes.length`,n*t.periodCount,D)}var N=class{id;props;conditionCount;periodLag;rowCount;constructor(e){let{output:r,...i}=e,{status:a,...o}=r,s=i.id??`transition-matrix`,c={...i,output:{...o,status:a?t(s,a,[`converged`]):void 0}};this.id=s,this.props=c,this.periodLag=c.periodLag??1,this.conditionCount=c.conditionCount??1;let{periodCount:l,classCount:u,output:f}=c;if(M(s,c,c.classes.length/l),!c.conditionClasses&&this.conditionCount!==1)throw Error(`${s} conditionCount needs conditionClasses`);n(c.classes,`${s} classes`);let p=c.classes.length/l;if(!Number.isInteger(p)||p<1)throw Error(`${s} classes length must be a multiple of periodCount`);if(this.rowCount=p,c.conditionClasses&&(n(c.conditionClasses,`${s} conditionClasses`),c.conditionClasses.length!==p*l))throw Error(`${s} conditionClasses length must equal classes length`);if(c.mask&&(n(c.mask,`${s} mask`),c.mask.length!==p))throw Error(`${s} mask length must equal the row count`);this.diagnostics=j(s,f,u,this.conditionCount,c.minimumTransitions);let m=[f.counts,f.probabilities,f.rowTotals,f.ignored,f.homogeneity,f.steadyStates,f.stateSparsity,f.status?.converged];d(s,m,[c.classes,c.conditionClasses,c.mask])}diagnostics;getCommandNodes(e){let{id:t,props:n,conditionCount:o,periodLag:s,rowCount:c}=this,{classes:u,conditionClasses:d,mask:f,output:p,periodCount:m,classCount:h}=n;a(t,e,[u,d,f,p.counts,p.probabilities,p.rowTotals,p.ignored,p.homogeneity,p.steadyStates,p.stateSparsity,p.status?.converged]),v(e,t,{classes:u,conditionClasses:d,mask:f,...Object.fromEntries(l({...p,status:{converged:p.status?.converged}}).map((e,t)=>[`output[${t}]`,e]))}),p.steadyStates&&i(e.device,t,`diagnostic chainWork`,(o>1?o+1:1)*h*h*4,`reduce conditionCount or classCount`);let g=o*h*h,_=o*h,y=`const ROWS: u32 = ${c}u;
const CLASSES: u32 = ${h}u;
const CONDITIONS: u32 = ${o}u;
const CELLS: u32 = ${g}u;`,b=c*(m-s),x=g+1<=O,S=[{name:`classes`,view:u,type:`u32`,access:`read`},...d?[{name:`conditions`,view:d,type:`u32`,access:`read`}]:[],...f?[{name:`mask`,view:f,type:`u32`,access:`read`}]:[],{name:`counts`,view:p.counts,type:`atomic<u32>`,access:`read_write`},...p.ignored?[{name:`ignored`,view:p.ignored,type:`atomic<u32>`,access:`read_write`}]:[]],C=()=>r(e,{id:`${t}-count`,operation:T,variant:`count-private`,bindings:S,invocationCount:Math.ceil(b/k),workgroupSize:A,guardIndex:!1,declarations:`${y}
const TRANSITIONS: u32 = ${b}u;
const ITEMS: u32 = ${k}u;
const TILE_SIZE: u32 = ${A}u;
// Slot CELLS counts the transitions that are not counted.
var<workgroup> tile: array<atomic<u32>, ${g+1}>;`,body:`for (var cell = localInvocationIndex; cell <= CELLS; cell += TILE_SIZE) {
    atomicStore(&tile[cell], 0u);
  }
  workgroupBarrier();
  let tileStart = (index - localInvocationIndex) * ITEMS;
  for (var item = 0u; item < ITEMS; item++) {
    let transition = tileStart + item * TILE_SIZE + localInvocationIndex;
    if (transition < TRANSITIONS) {
      let period = transition / ROWS;
      let row = transition - period * ROWS;
      let fromClass = classes[classesOffset + transition];
      let toClass = classes[classesOffset + transition + ${s}u * ROWS];
      let condition = ${d?`conditions[conditionsOffset + transition]`:`0u`};
      let selected = ${f?`mask[maskOffset + row] != 0u`:`true`};
      if (selected && fromClass < CLASSES && toClass < CLASSES && condition < CONDITIONS) {
        atomicAdd(&tile[(condition * CLASSES + fromClass) * CLASSES + toClass], 1u);
      } else {
        atomicAdd(&tile[CELLS], 1u);
      }
    }
  }
  workgroupBarrier();
  for (var cell = localInvocationIndex; cell <= CELLS; cell += TILE_SIZE) {
    let value = atomicLoad(&tile[cell]);
    if (value > 0u) {
      if (cell < CELLS) {
        atomicAdd(&counts[countsOffset + cell], value);
      } else {
        ${p.ignored?`atomicAdd(&ignored[ignoredOffset], value);`:``}
      }
    }
  }`}),w=[r(e,{id:`${t}-clear`,operation:T,variant:`clear`,bindings:[{name:`counts`,view:p.counts,type:`u32`,access:`read_write`},...p.ignored?[{name:`ignored`,view:p.ignored,type:`u32`,access:`read_write`}]:[]],invocationCount:g,declarations:y,body:`counts[countsOffset + index] = 0u;
  ${p.ignored?`if (index == 0u) { ignored[ignoredOffset] = 0u; }`:``}`}),x?C():r(e,{id:`${t}-count`,operation:T,variant:`count`,bindings:[{name:`classes`,view:u,type:`u32`,access:`read`},...d?[{name:`conditions`,view:d,type:`u32`,access:`read`}]:[],...f?[{name:`mask`,view:f,type:`u32`,access:`read`}]:[],{name:`counts`,view:p.counts,type:`atomic<u32>`,access:`read_write`},...p.ignored?[{name:`ignored`,view:p.ignored,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:c*(m-s),declarations:y,body:`let period = index / ROWS;
  let row = index - period * ROWS;
  let fromClass = classes[classesOffset + index];
  let toClass = classes[classesOffset + index + ${s}u * ROWS];
  let condition = ${d?`conditions[conditionsOffset + index]`:`0u`};
  let selected = ${f?`mask[maskOffset + row] != 0u`:`true`};
  if (selected && fromClass < CLASSES && toClass < CLASSES && condition < CONDITIONS) {
    atomicAdd(&counts[countsOffset + (condition * CLASSES + fromClass) * CLASSES + toClass], 1u);
  } else {
    ${p.ignored?`atomicAdd(&ignored[ignoredOffset], 1u);`:``}
  }`})];return(p.probabilities||p.rowTotals)&&w.push(r(e,{id:`${t}-normalize`,operation:T,variant:`normalize`,bindings:[{name:`counts`,view:p.counts,type:`u32`,access:`read`},...p.probabilities?[{name:`probabilities`,view:p.probabilities,type:`f32`,access:`read_write`}]:[],...p.rowTotals?[{name:`rowTotals`,view:p.rowTotals,type:`u32`,access:`read_write`}]:[]],invocationCount:_,declarations:y,body:`var total = 0u;
  for (var to = 0u; to < CLASSES; to++) {
    total += counts[countsOffset + index * CLASSES + to];
  }
  for (var to = 0u; to < CLASSES; to++) {
    ${p.probabilities?`probabilities[probabilitiesOffset + index * CLASSES + to] = select(0.0, f32(counts[countsOffset + index * CLASSES + to]) / f32(total), total > 0u);`:``}
  }
  ${p.rowTotals?`rowTotals[rowTotalsOffset + index] = total;`:``}`})),this.diagnostics&&w.push(...this.diagnostics.getCommandNodes(e)),w}};export{w as a,M as i,E as n,j as r,N as t};