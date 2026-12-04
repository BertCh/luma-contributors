import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u,l as d,n as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as g}from"./binary-search-wgsl-KqEjkes6.js";import{r as _,t as v}from"./wgsl-common-BKrfDSni.js";import{s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./define-run-CmSjKmXo.js";import{R as x,z as S}from"./pointer-overlay-BrluZLp7.js";import{n as C,o as w}from"./text-fVlFSh6m.js";import{$m as T}from"./entry-preview-BpX85BBF.js";var E=`
const SUM_WORD_COUNT = 8u;
alias ProgressiveSumWords = array<u32, SUM_WORD_COUNT>;
`,D=`
${E}

fn addProgressiveValue(groupIndex: u32, valueBits: u32) {
  let exponent = (valueBits >> 23u) & 0xffu;
  let significand = (valueBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }

  let shift = max(1u, exponent) - 1u;
  let firstWord = shift / 32u;
  let bitShift = shift % 32u;
  let lowWord = significand << bitShift;
  // Two shifts make the high word zero when bitShift is zero, without a shift by 32.
  let highWord = (significand >> 1u) >> (31u - bitShift);
  let negative = (valueBits >> 31u) != 0u;
  let firstAddress = sumWordsOffset + groupIndex * SUM_WORD_COUNT;
  var carry = 0u;
  // Each atomic add/subtract behaves as an independent limb operation. Each wrap contributes
  // one carry/borrow to the next word, regardless of interleaving with other invocations.
  for (var word = firstWord; word < SUM_WORD_COUNT; word++) {
    var part = select(0u, highWord, word == firstWord + 1u);
    if (word == firstWord) { part = lowWord; }
    let addend = part + carry;
    carry = u32(addend < part);
    if (addend != 0u) {
      if (negative) {
        let old = atomicSub(&sumWords[firstAddress + word], addend);
        carry += u32(old < addend);
      } else {
        let old = atomicAdd(&sumWords[firstAddress + word], addend);
        carry += u32(old > 0xffffffffu - addend);
      }
    }
    if (word > firstWord && carry == 0u) { break; }
  }
}
`,O=`
${E}

struct ProgressiveMagnitude {
  words: ProgressiveSumWords,
  sign: u32
}

fn getProgressiveMagnitude(groupIndex: u32) -> ProgressiveMagnitude {
  let firstAddress = sumWordsOffset + groupIndex * SUM_WORD_COUNT;
  let sign = sumWords[firstAddress + SUM_WORD_COUNT - 1u] & 0x80000000u;
  var words: ProgressiveSumWords;
  var carry = u32(sign != 0u);
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    let rawWord = sumWords[firstAddress + word];
    let inverted = select(rawWord, ~rawWord, sign != 0u);
    words[word] = inverted + carry;
    carry = u32(words[word] < inverted);
  }
  return ProgressiveMagnitude(words, sign);
}

fn roundProgressiveTotal(magnitude: ProgressiveMagnitude, multiplier: u32, divisor: u32) -> u32 {
  var quotient = magnitude.words;
  var remainder = 0u;
  if (multiplier > 1u) {
    // Multiply low to high in base 256. multiplier <= 2^24, so each digit product
    // plus carry fits u32. Keep the extra high word as the initial division remainder.
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      let inputWord = quotient[word];
      var productWord = 0u;
      for (var digitShift = 0u; digitShift < 32u; digitShift += 8u) {
        let digit = (inputWord >> digitShift) & 0xffu;
        let product = digit * multiplier + remainder;
        productWord |= (product & 0xffu) << digitShift;
        remainder = product >> 8u;
      }
      quotient[word] = productWord;
    }
    // The scaled sum is at most N * 2^64 because the group has at most prefixCount
    // observations. Its quotient fits in 238 bits, so the high word is less than divisor.
  }
  if (divisor > 1u) {
    // Divide high to low in base 256. divisor <= 2^24, so remainder * 256 + digit fits u32.
    for (var remainingWords = SUM_WORD_COUNT; remainingWords > 0u; remainingWords--) {
      let word = remainingWords - 1u;
      let numerator = quotient[word];
      var divided = 0u;
      for (var remainingDigits = 4u; remainingDigits > 0u; remainingDigits--) {
        let digitShift = (remainingDigits - 1u) * 8u;
        let value = (remainder << 8u) | ((numerator >> digitShift) & 0xffu);
        let digit = value / divisor;
        remainder = value - digit * divisor;
        divided |= digit << digitShift;
      }
      quotient[word] = divided;
    }
  }

  var leading = 0u;
  for (var remainingWords = SUM_WORD_COUNT; remainingWords > 0u; remainingWords--) {
    let word = remainingWords - 1u;
    if (quotient[word] != 0u) {
      leading = word * 32u + firstLeadingBit(quotient[word]);
      break;
    }
  }
  var shift = max(23u, leading) - 23u;
  let firstWord = shift / 32u;
  let bitShift = shift % 32u;
  var significand = quotient[firstWord] >> bitShift;
  if (bitShift != 0u && firstWord + 1u < SUM_WORD_COUNT) {
    significand |= quotient[firstWord + 1u] << (32u - bitShift);
  }
  if (shift == 0u) {
    let complement = divisor - remainder;
    significand += u32(remainder > complement ||
      (remainder == complement && (significand & 1u) != 0u));
  } else {
    let roundWord = (shift - 1u) / 32u;
    let roundBit = (shift - 1u) % 32u;
    let halfway = (quotient[roundWord] & (1u << roundBit)) != 0u;
    var sticky = remainder != 0u || (quotient[roundWord] & ((1u << roundBit) - 1u)) != 0u;
    for (var word = 0u; word < SUM_WORD_COUNT; word++) {
      if (word >= roundWord) { break; }
      sticky = sticky || quotient[word] != 0u;
    }
    significand += u32(halfway && (sticky || (significand & 1u) != 0u));
  }

  if (significand < 0x800000u) { return magnitude.sign | significand; }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    shift++;
  }
  return magnitude.sign | ((shift + 1u) << 23u) | (significand & 0x7fffffu);
}
`,k=`GPUProgressiveAggregation`,A=`
override BIN_COUNT: u32;
fn getMinimumEdgeKey() -> u32 { return parameters[parametersOffset + 1u]; }
fn getMaximumEdgeKey() -> u32 { return parameters[parametersOffset + BIN_COUNT + 1u]; }
`,j=`
override MAXIMUM_ROW_OFFSET: u32;
fn isNextBatch(prefixCount: u32) -> bool {
  let offset = batchOffset[batchOffsetOffset];
  return offset <= MAXIMUM_ROW_OFFSET && offset == prefixCount;
}
`,M=`
override POPULATION_ROW_COUNT: u32;
fn getCountEstimate(observed: u32, prefixCount: u32) -> f32 {
  if (prefixCount == 0u || prefixCount == POPULATION_ROW_COUNT) { return f32(observed); }
  return min(f32(POPULATION_ROW_COUNT), f32(observed) * (f32(POPULATION_ROW_COUNT) / f32(prefixCount)));
}
`,N=`
override HALF_LOG_CLAIM_COUNT: f32;

// Two-sided Hoeffding–Serfling. Conditional on the observed group count, the group
// values are themselves a uniform sample. Global N upper-bounds that group's population
// size and is conservative in the finite-population correction.
fn getSerflingFraction(observed: u32) -> f32 {
  let correction = f32(POPULATION_ROW_COUNT - observed + 1u) / f32(POPULATION_ROW_COUNT);
  let logTail = HALF_LOG_CLAIM_COUNT + bitcast<f32>(parameters[parametersOffset]);
  return sqrt(logTail * (correction / f32(observed)));
}
fn getTotalRadiusInRows(prefixCount: u32) -> f32 {
  let remaining = f32(POPULATION_ROW_COUNT - prefixCount);
  if (prefixCount == 0u) { return remaining; }
  return min(remaining, f32(POPULATION_ROW_COUNT) * getSerflingFraction(prefixCount));
}
fn getMeanRadiusFraction(prefixCount: u32, observed: u32) -> f32 {
  if (observed == 0u) { return 1.0; }
  let remaining = f32(POPULATION_ROW_COUNT - prefixCount);
  return min(1.0, min(remaining / f32(observed), getSerflingFraction(observed)));
}
// 32 binary32 epsilons cover parameter/dispatch arithmetic and rounding of both the
// estimate and exact float32 target, even when the sampling radius is very small.
fn getPaddedRadius(radius: f32, referenceMagnitude: f32) -> f32 {
  return radius * 1.000003814697265625 + referenceMagnitude * 0.000003814697265625;
}
`;function P(e,t,n){let{keys:r,values:i,parameters:a,state:o,output:s,rowOffset:c,populationRowCount:l,groupCount:d,binCount:f}=n,p=r.length,m=d*f,b=[],x={POPULATION_ROW_COUNT:l},S={MAXIMUM_ROW_OFFSET:l-p},C={...x,HALF_LOG_CLAIM_COUNT:Math.log(Math.max(1,l)*d*(3+f))/2},w={name:`batchOffset`,view:c,type:`u32`,access:`read`};if(p>0){let n=u(e,`${t}-batch-group-keys`,`uint32`,p),s=u(e,`${t}-batch-bin-keys`,`uint32`,p),c=u(e,`${t}-batch-count`,`uint32`,d),l=u(e,`${t}-batch-histogram`,`uint32`,m);b.push(y(e,{id:`${t}-classify`,operation:k,invocationCount:p,bindings:[{name:`keys`,view:r,type:`u32`,access:`read`},{name:`values`,view:i,type:`u32`,access:`read`},w,{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`progress`,view:o.progress,type:`atomic<u32>`,access:`read_write`},{name:`sumWords`,view:o.fixedPointSum,type:`atomic<u32>`,access:`read_write`},{name:`groupKeys`,view:n,type:`u32`,access:`read_write`},{name:`binKeys`,view:s,type:`u32`,access:`read_write`}],constants:{...S,BIN_COUNT:f,GROUP_COUNT:d},declarations:`
override GROUP_COUNT: u32;
${j}
${A}
${D}
${g(`parameters`,`u32`,`HistogramEdges`)}
`,body:`
  groupKeys[groupKeysOffset + index] = 0xffffffffu;
  binKeys[binKeysOffset + index] = 0xffffffffu;
  if (!isNextBatch(atomicLoad(&progress[progressOffset]))) { return; }
  let groupIndex = keys[keysOffset + index];
  let valueBits = values[valuesOffset + index];
  let magnitudeBits = valueBits & 0x7fffffffu;
  // Use integer ordering and canonicalize both zero signs. This keeps subnormal inputs exact.
  let orderKey = select(valueBits ^ 0x80000000u, ~valueBits, (valueBits >> 31u) != 0u);
  let valueKey = select(orderKey, 0x80000000u, magnitudeBits == 0u);
  if (groupIndex >= GROUP_COUNT || magnitudeBits >= 0x7f800000u ||
      valueKey < getMinimumEdgeKey() || valueKey > getMaximumEdgeKey()) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  addProgressiveValue(groupIndex, valueBits);
  // Search interior edges only. The inclusive maximum stays in the last bin.
  let bin = upperBoundHistogramEdges(2u, BIN_COUNT + 1u, valueKey) - 2u;
  groupKeys[groupKeysOffset + index] = groupIndex;
  binKeys[binKeysOffset + index] = groupIndex * BIN_COUNT + bin;
`}),...new h({id:`${t}-count`,keys:n,output:c}).getCommandNodes(e),...new h({id:`${t}-histogram`,keys:s,output:l}).getCommandNodes(e),y(e,{id:`${t}-merge`,operation:k,invocationCount:m,bindings:[{name:`batchCount`,view:c,type:`u32`,access:`read`},{name:`batchHistogram`,view:l,type:`u32`,access:`read`},{name:`runningCount`,view:o.count,type:`u32`,access:`read_write`},{name:`runningHistogram`,view:o.histogram,type:`u32`,access:`read_write`}],constants:{GROUP_COUNT:d},declarations:`override GROUP_COUNT: u32;`,body:`
  if (index < GROUP_COUNT) { runningCount[runningCountOffset + index] += batchCount[batchCountOffset + index]; }
  runningHistogram[runningHistogramOffset + index] += batchHistogram[batchHistogramOffset + index];
`}))}return b.push(y(e,{id:`${t}-progress`,operation:k,invocationCount:1,bindings:[{name:`progress`,view:o.progress,type:`u32`,access:p>0?`read_write`:`read`},...p>0?[w]:[],{name:`countedRows`,view:s.rowCount,type:`u32`,access:`read_write`},{name:`coverage`,view:s.coverage,type:`f32`,access:`read_write`},{name:`complete`,view:s.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:s.status.approximation,type:`u32`,access:`read_write`},{name:`invalidCount`,view:s.status.invalidCount,type:`u32`,access:`read_write`}],constants:p>0?{...x,...S,BATCH_ROW_COUNT:p}:x,declarations:`
override POPULATION_ROW_COUNT: u32;
${p>0?`override BATCH_ROW_COUNT: u32; ${j}`:``}
`,body:`
  var prefixCount = progress[progressOffset];
  ${p>0?`
  if (isNextBatch(prefixCount)) {
    prefixCount += BATCH_ROW_COUNT;
    progress[progressOffset] = prefixCount;
  }
  `:``}
  let rejected = progress[progressOffset + 1u];
  let accepted = prefixCount - rejected;
  invalidCount[invalidCountOffset] = rejected;
  countedRows[countedRowsOffset] = accepted;
  coverage[coverageOffset] = f32(accepted) / f32(max(1u, POPULATION_ROW_COUNT));
  if (POPULATION_ROW_COUNT == 0u) { coverage[coverageOffset] = 1.0; }
  complete[completeOffset] = u32(accepted == POPULATION_ROW_COUNT);
  approximation[approximationOffset] = u32(rejected == 0u && prefixCount < POPULATION_ROW_COUNT);
`}),y(e,{id:`${t}-group-estimates`,operation:k,invocationCount:d,bindings:[{name:`progress`,view:o.progress,type:`u32`,access:`read`},{name:`runningCount`,view:o.count,type:`u32`,access:`read`},{name:`sumWords`,view:o.fixedPointSum,type:`u32`,access:`read`},{name:`countEstimate`,view:s.count,type:`f32`,access:`read_write`},{name:`sumEstimate`,view:s.sum,type:`u32`,access:`read_write`},{name:`meanEstimate`,view:s.mean,type:`u32`,access:`read_write`},{name:`validity`,view:s.validity,type:`u32`,access:`read_write`}],constants:x,declarations:`
${_}
${O}
${M}
`,body:`
  if (progress[progressOffset + 1u] != 0u) {
    countEstimate[countEstimateOffset + index] = getNaN();
    sumEstimate[sumEstimateOffset + index] = bitcast<u32>(getNaN());
    meanEstimate[meanEstimateOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  let prefixCount = progress[progressOffset];
  let observed = runningCount[runningCountOffset + index];
  countEstimate[countEstimateOffset + index] = getCountEstimate(observed, prefixCount);
  if (observed == 0u) {
    sumEstimate[sumEstimateOffset + index] = 0u;
    meanEstimate[meanEstimateOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  let magnitude = getProgressiveMagnitude(index);
  let partial = prefixCount < POPULATION_ROW_COUNT;
  sumEstimate[sumEstimateOffset + index] = roundProgressiveTotal(
    magnitude, select(1u, POPULATION_ROW_COUNT, partial), select(1u, prefixCount, partial)
  );
  meanEstimate[meanEstimateOffset + index] = roundProgressiveTotal(magnitude, 1u, observed);
  validity[validityOffset + index] = 1u;
`}),y(e,{id:`${t}-group-bounds`,operation:k,invocationCount:d,bindings:[{name:`progress`,view:o.progress,type:`u32`,access:`read`},{name:`runningCount`,view:o.count,type:`u32`,access:`read`},{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`countBound`,view:s.countErrorBound,type:`f32`,access:`read_write`},{name:`sumBound`,view:s.sumErrorBound,type:`f32`,access:`read_write`},{name:`meanBound`,view:s.meanErrorBound,type:`f32`,access:`read_write`}],constants:{...C,BIN_COUNT:f},declarations:`
${_}
override POPULATION_ROW_COUNT: u32;
${A}
${v}
${N}
`,body:`
  let prefixCount = progress[progressOffset];
  var countRadius = 0.0;
  var sumRadius = 0.0;
  var meanRadius = 0.0;
  if (progress[progressOffset + 1u] != 0u) {
    countRadius = getNaN();
    sumRadius = getNaN();
    meanRadius = getNaN();
  } else if (prefixCount < POPULATION_ROW_COUNT) {
    let observed = runningCount[runningCountOffset + index];
    let minimumKey = getMinimumEdgeKey();
    let maximumKey = getMaximumEdgeKey();
    let minimum = decodeOrderedKey(minimumKey);
    let maximum = decodeOrderedKey(maximumKey);
    let valueMagnitude = max(abs(minimum), abs(maximum));
    let sumSpan = max(0.0, maximum) - min(0.0, minimum);
    let totalRadius = getTotalRadiusInRows(prefixCount);
    let population = f32(POPULATION_ROW_COUNT);
    countRadius = getPaddedRadius(totalRadius, population);
    sumRadius = getPaddedRadius(sumSpan * totalRadius, valueMagnitude * population);
    meanRadius = getPaddedRadius((maximum - minimum) * getMeanRadiusFraction(prefixCount, observed), valueMagnitude);
    // WGSL arithmetic may flush subnormals. Cover a few minimum-normal units, scaled
    // by the maximum population for totals, even if the endpoints flush to zero here.
    if (minimumKey != 0x80000000u || maximumKey != 0x80000000u) {
      sumRadius += 0x1p-100;
      meanRadius += 0x1p-124;
    }
  }
  countBound[countBoundOffset + index] = countRadius;
  sumBound[sumBoundOffset + index] = sumRadius;
  meanBound[meanBoundOffset + index] = meanRadius;
`}),y(e,{id:`${t}-histogram-estimates`,operation:k,invocationCount:m,bindings:[{name:`progress`,view:o.progress,type:`u32`,access:`read`},{name:`runningHistogram`,view:o.histogram,type:`u32`,access:`read`},{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`histogramEstimate`,view:s.histogram,type:`f32`,access:`read_write`},{name:`histogramBound`,view:s.histogramErrorBound,type:`f32`,access:`read_write`}],constants:C,declarations:`
${_}
${M}
${N}
`,body:`
  let prefixCount = progress[progressOffset];
  var estimate = getCountEstimate(runningHistogram[runningHistogramOffset + index], prefixCount);
  var radius = 0.0;
  if (progress[progressOffset + 1u] != 0u) {
    estimate = getNaN();
    radius = getNaN();
  } else if (prefixCount < POPULATION_ROW_COUNT) {
    radius = getPaddedRadius(getTotalRadiusInRows(prefixCount), f32(POPULATION_ROW_COUNT));
  }
  histogramEstimate[histogramEstimateOffset + index] = estimate;
  histogramBound[histogramBoundOffset + index] = radius;
`})),b}var F=2**24,ee=2**20,te=2**22,I=2**64;function L(e){let t=e>>>23&255,n=e&8388607|(t===0?0:8388608),r=BigInt(n)<<BigInt(Math.max(0,t-1));return e>>>31?-r:r}function R(e,t){let n=e<0n?-e:e,r=Math.max(0,(n/t).toString(2).length-24),i=t<<BigInt(r),a=n%i*2n,o=Number(n/i);return(a>i||a===i&&o&1)&&o++,o===0?0:(o===16777216&&(o>>>=1,r++),(e<0n?2147483648:0)|(o<8388608?0:r+1<<23)|o&8388607)}function z(e){return(e>>>31?~e:e^2147483648)>>>0}function B(t){let n=`getGPUProgressiveAggregationParameterValues`,{valueRange:r,confidence:i,binCount:o}=t;a(n,`binCount`,o,1,256),e(n,Number.isFinite(i)&&i>0&&i<1,`confidence must be strictly between 0 and 1`),e(n,Array.isArray(r)&&r.length===2,`valueRange must have two endpoints`),l(n,`valueRange[0]`,r[0],-I,I),l(n,`valueRange[1]`,r[1],-I,I);let s=Math.fround(r[0])||0,c=Math.fround(r[1])||0;e(n,s<c||s===c&&o===1,`valueRange endpoints must increase in float32, or be equal with binCount = 1`);let u=new Uint32Array(o+2),d=new Uint32Array(Float32Array.of(s,c).buffer),f=L(d[0]),p=L(d[1]),m=BigInt(o);u[0]=new Uint32Array(Float32Array.of((Math.LN2-Math.log1p(-i))/2).buffer)[0],u[1]=z(d[0]);for(let t=1;t<=o;t++){let r=BigInt(t),i=z(R((m-r)*f+r*p,m));e(n,o===1||i>u[t],`valueRange and binCount must produce distinct float32 edges`),u[t+1]=i}return u}function V(e,t,n){let r=`getGPUProgressiveAggregationBatchParameterValues`;return a(r,`populationRowCount`,n,0,F),a(r,`batchRowCount`,t,0,n),a(r,`rowOffset`,e,0,n-t),Uint32Array.of(e)}var H=[`complete`,`approximation`,`invalidCount`],U=[`progress`,`count`,`fixedPointSum`,`histogram`],W=[`rowCount`,`coverage`,`count`,`sum`,`mean`,`validity`,`countErrorBound`,`sumErrorBound`,`meanErrorBound`,`histogram`,`histogramErrorBound`];function G(e){return{...Object.fromEntries(U.map(t=>[`state.${t}`,e.state[t]])),...Object.fromEntries(W.map(t=>[`output.${t}`,e.output[t]])),...Object.fromEntries(H.map(t=>[`output.status.${t}`,e.output.status[t]]))}}function K(t,n){let{populationRowCount:i,rowOffset:s,groupCount:l,binCount:u,keys:d,values:f,parameters:p,state:h,output:g}=t;e(n,t.rowOrder===`uniform-random`,`rowOrder must be 'uniform-random'`),a(n,`populationRowCount`,i,0,F),a(n,`groupCount`,l,1,ee),a(n,`binCount`,u,1,256);let _=l*u;a(n,`groupCount * binCount`,_,1,te);let v=[[`keys`,d,`uint32`,void 0],[`values`,f,`float32`,d?.length],[`parameters`,p,`uint32`,u+2],[`rowOffset`,s,`uint32`,1],[`state.progress`,h.progress,`uint32`,2],[`state.count`,h.count,`uint32`,l],[`state.fixedPointSum`,h.fixedPointSum,`uint32`,l*8],[`state.histogram`,h.histogram,`uint32`,_],[`output.rowCount`,g.rowCount,`uint32`,1],[`output.coverage`,g.coverage,`float32`,1],[`output.count`,g.count,`float32`,l],[`output.sum`,g.sum,`float32`,l],[`output.mean`,g.mean,`float32`,l],[`output.validity`,g.validity,`uint32`,l],[`output.countErrorBound`,g.countErrorBound,`float32`,l],[`output.sumErrorBound`,g.sumErrorBound,`float32`,l],[`output.meanErrorBound`,g.meanErrorBound,`float32`,l],[`output.histogram`,g.histogram,`float32`,_],[`output.histogramErrorBound`,g.histogramErrorBound,`float32`,_],...H.map(e=>[`output.status.${e}`,g.status[e],`uint32`,1])];for(let[e,t,i,a]of v)o(t,[i],`${n} ${e}`,n),a!==void 0&&r(n,e,t,a);a(n,`keys.length`,d.length,0,i);let y=G(t);c(n,y,{keys:d,values:f,parameters:p,rowOffset:s}),m(n,y,{strictAlignedBindings:!0}),c(n,{...g,...g.status,status:void 0},h)}var q=class{id;estimatedCommandNodeCount;props;constructor(t){let n=f(t,[`id`,`populationRowCount`,`rowOrder`,`rowOffset`,`groupCount`,`binCount`,`keys`,`values`,`parameters`,`state`,`output`]),r=n.id??`progressive-aggregation`;e(r,n.state&&typeof n.state==`object`,`state must be a map of packed views`),e(r,n.output&&typeof n.output==`object`,`output must be a map of packed views`);let i=f(n.output,[...W,`status`]),a=i.status;e(r,a&&typeof a==`object`,`output.status must be a map of one-row uint32 views`),d(r,a,H),this.props={...n,state:f(n.state,U),output:{...i,status:f(a,H)}},this.id=r,K(this.props,r),this.estimatedCommandNodeCount=4+(n.keys.length>0?6:0),s(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:a}=this,{keys:o,values:s,rowOffset:c,parameters:l,groupCount:u,binCount:d}=a,f={keys:o,values:s,rowOffset:c},m={parameters:l,...G(a)};if(o.length===0&&n(r,e,Object.values(f)),p(e,r,o.length>0?{...f,...m}:m),i(r,`storage buffers per shader stage`,o.length>0?8:7,e.device.limits.maxStorageBuffersPerShaderStage),o.length>0)for(let[n,a]of[[`batch key scratch`,o.length],[`batch histogram scratch`,u*d]]){let o=a*Uint32Array.BYTES_PER_ELEMENT;t(e.device,r,n,o,`reduce batch size or histogram table size`),i(r,`${n} byteLength`,o,e.device.limits.maxBufferSize)}return P(e,r,a)}},J=512,Y=2,X=[-4,4],Z=.95,Q=[.15,.25,.94,.91],$=[0,J],ne=b({parameters:T,caption:`Bars estimate counts for two synthetic groups. The line shows the census. Probe the 95% bounds.`,createInputs({random:e}){let t=Array.from({length:J},(t,n)=>{let r=Number(n>=320);return{group:r,value:Math.fround((r===0?-1.1:1.1)+2.9*((e()+e()+e())/1.5-1))}}),n=2**32;for(let r=t.length-1;r>0;r--){let i=r+1,a=n-n%i,o;do o=Math.floor(e()*n);while(o>=a);let s=o%i;[t[r],t[s]]=[t[s],t[r]]}return t},build(e,t,n){let r=t.slice(0,n.keys),i=2**(n.binCount+1),a=Y*i,o=new Float32Array(a);for(let{group:e,value:n}of t){let t=(n-X[0])/(X[1]-X[0]),r=Math.min(i-1,Math.floor(t*i));o[e*i+r]++}let s={progress:e.allocate(`progress`,`uint32`,2).view,count:e.allocate(`observed-count`,`uint32`,Y).view,fixedPointSum:e.allocate(`fixed-point-sum`,`uint32`,16).view,histogram:e.allocate(`observed-histogram`,`uint32`,a).view},c=e.allocate(`coverage`,`float32`,1),l=e.allocate(`histogram`,`float32`,a),u=e.allocate(`histogram-bound`,`float32`,a),d=e.allocate(`complete`,`uint32`,1);return e.graph.add(new q({populationRowCount:t.length,rowOrder:`uniform-random`,rowOffset:e.upload(`row-offset`,`uint32`,V(0,r.length,t.length)).view,groupCount:Y,binCount:i,keys:e.upload(`keys`,`uint32`,Uint32Array.from(r,e=>e.group)).view,values:e.upload(`values`,`float32`,Float32Array.from(r,e=>e.value)).view,parameters:e.upload(`settings`,`uint32`,B({valueRange:X,confidence:Z,binCount:i})).view,state:s,output:{rowCount:e.allocate(`row-count`,`uint32`,1).view,coverage:c.view,count:e.allocate(`count`,`float32`,Y).view,sum:e.allocate(`sum`,`float32`,Y).view,mean:e.allocate(`mean`,`float32`,Y).view,validity:e.allocate(`validity`,`uint32`,Y).view,countErrorBound:e.allocate(`count-bound`,`float32`,Y).view,sumErrorBound:e.allocate(`sum-bound`,`float32`,Y).view,meanErrorBound:e.allocate(`mean-bound`,`float32`,Y).view,histogram:l.view,histogramErrorBound:u.view,status:{complete:d.view,approximation:e.allocate(`approximation`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}})),{outputs:{coverage:c,histogram:l,histogramErrorBound:u,complete:d,census:e.upload(`census-reference`,`float32`,o)}}},rebuildOn:[`keys`,`binCount`],interaction:{kind:`probe`,hint:`inspect a bin`,rest:[.32,.52],resolve(e,{outputs:t,world:n,peek:r}){let{u:i}=x(Q,n,e.x,e.y),a=Math.min(t.histogram.length-1,Math.floor(i*t.histogram.length)),o=S(Q,n,(a+.5)/t.histogram.length),s=r(t.histogram)?.[a],c=r(t.histogramErrorBound)?.[a],l=r(t.coverage)?.[0],u=r(t.complete)?.[0];if(s===void 0||c===void 0||l===void 0||u===void 0)return{readout:`Reading bin counts…`,spotlight:null};let[d,f,p,m]=w(n,Q),h=e=>f+(m-f)*Math.min(1,Math.max(0,e/$[1])),g=(p-d)/(4*t.histogram.length),_=h(s-c),v=h(s+c),y=u?`census`:`${Math.round(l*100)}% read`,b=a<t.histogram.length/Y?`A`:`B`,C=Math.round(s),T=Math.ceil(c+Math.abs(s-C));return{spotlight:null,glyphs:[{shape:`line`,from:[o,_],to:[o,v]},{shape:`line`,from:[o-g,_],to:[o+g,_]},{shape:`line`,from:[o-g,v],to:[o+g,v]},{shape:`dot`,at:[o,h(s)]}],readout:`${y} · ${b} · ${C} ± ${T} rows`}}},draw:({outputs:e,world:t})=>{let{grid:n,labels:r,rules:i}=C({rectangle:w(t,Q),x:{categories:[`Group A`,`Group B`]},y:{range:$,ticks:[0,J/2,J]}});return[{layer:`text`,...n},{layer:`chart`,kind:`line`,rectangle:Q,context:!0,values:e.census,range:$},{layer:`chart`,kind:`bars`,rectangle:Q,values:e.histogram,range:$,alpha:.74},{layer:`text`,labels:r,rules:i}]}});export{ne as default};