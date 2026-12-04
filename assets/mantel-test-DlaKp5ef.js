import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,a as n,c as r,d as i,f as a,g as o,h as s,i as c,l,m as u,n as d,o as f,p,r as m,s as ee,t as te,u as ne,v as h}from"./space-time-kernels-DbCfvetc.js";import{t as g}from"./spatial-weights-suppression-Oeo1DgCV.js";import{r as _}from"./wgsl-common-BKrfDSni.js";import{C as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./space-time-construction-BJSuwavF.js";import{a as x,i as re,n as ie,r as S}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as ae}from"./philox-random-CF1QEW4n.js";import{d as C}from"./construction-snapshot-DoJVhTks.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{D as oe,N as T,T as E,_ as D,j as O,w as k,x as A}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as j}from"./spatial-weights-PUAK1p6Y.js";import{i as M}from"./space-time-bands-Ceg6uaWs.js";import{n as N}from"./define-run-CmSjKmXo.js";import{h as P}from"./inputs-whB07slW.js";import{n as F,t as I}from"./permutation-chart-Bi1ASSDk.js";import{c as L,h as R,l as z,n as B,u as V}from"./point-field-B6LCH9wV.js";import{Pr as H}from"./entry-preview-BpX85BBF.js";function se(e,t){let{id:n,parameters:r,statistics:a,summary:o,state:s,permutationCount:c,usablePermutationCount:l,stopAfterExceedances:u}=t;return[y(e,{id:`${n}-usable-inference`,operation:`GPUMantelTest`,variant:`usable-inference`,modules:[v],bindings:[{name:`parameters`,view:r,type:`u32`,access:`read`},{name:`statistics`,view:t.residualStatistics,type:`f32`,access:`read`},{name:`summary`,view:o,type:`f32`,access:`read_write`},...s?[{name:`state`,view:s,type:`u32`,access:`read`}]:[],...c?[{name:`used`,view:c,type:`u32`,access:`read_write`}]:[],...l?[{name:`usable`,view:l,type:`u32`,access:`read_write`}]:[]],invocationCount:12,declarations:`${_}
const MAXIMUM_PERMUTATIONS: u32 = ${t.maximumPermutations}u;
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }`,body:`let observed = vec2f(statistics[statisticsOffset], statistics[statisticsOffset + 1u]);
  let missing = getNaN();
  var attempts = max(1u, min(parameters[parametersOffset + 2u], MAXIMUM_PERMUTATIONS));
  ${s?`let stopIndex = state[stateOffset + ${i.stopIndex}u];
  if (stopIndex != 0u) { attempts = stopIndex; }`:``}
  var count = 0u;
  var greater = 0u;
  var lesser = 0u;
  var center = vec2f(0.0);
  var sumDeviation = vec2f(0.0);
  if (finite(observed.x)) {
    for (var slot = 1u; slot <= attempts; slot++) {
      let value = vec2f(statistics[statisticsOffset + 2u * slot], statistics[statisticsOffset + 2u * slot + 1u]);
      if (finite(value.x)) {
        if (count == 0u) { center = value; }
        count++;
        sumDeviation = sum_fp64(sumDeviation, sub_fp64(value, center));
        if (value.x > observed.x || (value.x == observed.x && value.y >= observed.y)) { greater++; }
        if (value.x < observed.x || (value.x == observed.x && value.y <= observed.y)) { lesser++; }
      }
    }
  }
  ${c?`if (index == 0u) { used[usedOffset] = select(0u, attempts, finite(observed.x)); }`:``}
  ${l?`if (index == 0u) { usable[usableOffset] = count; }`:``}
  // Preserve the shared layout: observed, pair count and the two Knox-only zero words.
  if (index < 4u) { return; }
  var result = missing;
  if (count > 0u) {
    let meanDeviation = div_fp64(sumDeviation, vec2f(f32(count), 0.0));
    let mean = sum_fp64(center, meanDeviation);
    var squares = 0.0;
    for (var slot = 1u; slot <= attempts; slot++) {
      let value = vec2f(statistics[statisticsOffset + 2u * slot], statistics[statisticsOffset + 2u * slot + 1u]);
      if (finite(value.x)) {
        let residual = sub_fp64(sub_fp64(value, center), meanDeviation);
        let deviation = residual.x + residual.y;
        squares += deviation * deviation;
      }
    }
    let variance = select(0.0, squares / f32(max(1u, count - 1u)), count > 1u);
    var pGreater = f32(greater + 1u) / f32(count + 1u);
    ${s&&u!==void 0?`if (stopIndex != 0u) { pGreater = min(1.0, ${u}.0 / f32(count)); }`:``}
    let pLesser = f32(lesser + 1u) / f32(count + 1u);
    switch index {
      case 4u: { result = mean.x; }
      case 5u: { result = variance; }
      case 6u: { result = f32(greater); }
      case 7u: { result = f32(lesser); }
      case 8u: { result = pGreater; }
      case 9u: { result = pLesser; }
      case 10u: { result = min(1.0, 2.0 * min(pGreater, pLesser)); }
      default: { if (variance > 0.0) { result = (sub_fp64(sub_fp64(observed, center), meanDeviation).x) / sqrt(variance); } }
    }
  }
  summary[summaryOffset + index] = result;`}),y(e,{id:`${n}-undefined-observation`,operation:`GPUMantelTest`,variant:`undefined-observation`,bindings:[{name:`statistics`,view:a,type:`f32`,access:`read_write`}],invocationCount:t.maximumPermutations+1,declarations:_,body:`let observed = statistics[statisticsOffset];
  if (index > 0u && (bitcast<u32>(observed) & 0x7f800000u) == 0x7f800000u) {
    statistics[statisticsOffset + index] = getNaN();
  }`})]}var U=`GPUMantelTest`,W=12,G=4096;function K(e,t){return t?`fn ${e}(value: f32) -> f32 { return pow(value + ${`(${t.constant.toPrecision(9)})`}, ${`(${t.power.toPrecision(9)})`}); }`:`fn ${e}(value: f32) -> f32 { return value; }`}var q=class{id;props;rows;constructor(t){t=b(t,[`id`,`pairs`,`times`,`temporalContext`,`parameters`,`maximumPermutations`,`stopAfterExceedances`,`distanceTransform`,`timeTransform`,`output`],`pairs`);let n=t.id??`mantel-test`;this.id=n,this.props=t,E(n,t,{"pairs.distances":{required:!0,viewType:`data`,formats:[`float32`]},times:{required:!0,viewType:`data`,formats:[`float32`]},parameters:{required:!0,viewType:`data`,formats:[`uint32`]},"output.statistics":{required:!0,viewType:`data`,formats:[`float32`]},"output.summary":{required:!0,viewType:`data`,formats:[`float32`]},"output.permutationCount":{required:!1,viewType:`data`,formats:[`uint32`]},"output.usablePermutationCount":{required:!1,viewType:`data`,formats:[`uint32`]}});for(let[e,r]of[[`times`,t.times],[`output.statistics`,t.output.statistics],[`output.summary`,t.output.summary]])O(r,[`float32`],`${n} ${e}`);O(t.parameters,[`uint32`],`${n} parameters`),t.output.usablePermutationCount&&O(t.output.usablePermutationCount,[`uint32`],`${n} output.usablePermutationCount`),t.output.permutationCount&&O(t.output.permutationCount,[`uint32`],`${n} output.permutationCount`),this.rows=j(n,t.pairs,`pairs`),M(n,t.temporalContext);for(let[r,i]of[[`distanceTransform`,t.distanceTransform],[`timeTransform`,t.timeTransform]])i&&(A(n,`${r}.constant`,i.constant),A(n,`${r}.power`,i.power),e(n,Number.isFinite(Math.fround(i.constant))&&Number.isFinite(Math.fround(i.power)),`${r} must encode as finite float32; received constant ${i.constant}, power ${i.power}`));D(n,`pairs rowCount`,this.rows,2,m),T(n,`times`,t.times,this.rows),D(n,`parameters.length`,t.parameters.length,4),D(n,`maximumPermutations`,t.maximumPermutations,1,d),D(n,`output.statistics.length`,t.output.statistics.length,t.maximumPermutations+1),s(n,t.stopAfterExceedances,t.maximumPermutations,t.stopAfterExceedances===void 0?void 0:t.output.permutationCount),t.output.permutationCount&&D(n,`output.permutationCount.length`,t.output.permutationCount.length,1),t.output.usablePermutationCount&&D(n,`output.usablePermutationCount.length`,t.output.usablePermutationCount.length,1),D(n,`output.summary.length`,t.output.summary.length,12),S(this.id,this.props.output),x(this.id,[{summary:t.output.summary,permutationCount:t.output.permutationCount,usablePermutationCount:t.output.usablePermutationCount}]),k(n,[t.output.statistics,t.output.summary,t.output.permutationCount,t.output.usablePermutationCount],[t.times,t.parameters,t.pairs.offsets,t.pairs.neighbors,t.pairs.weights,t.pairs.distances,t.pairs.status?.overflow,t.pairs.status?.candidateOverflow]),e(n,!(t.output.statistics.buffer===t.output.summary.buffer||t.output.permutationCount&&(t.output.permutationCount.buffer===t.output.statistics.buffer||t.output.permutationCount.buffer===t.output.summary.buffer)),`outputs must use separate buffers`)}getInferenceMetadata(e,n=`pseudoPGreater`){return t(`mantel`,e,this.props.maximumPermutations,this.props.stopAfterExceedances,n)}getCommandNodes(e){ie(e,this.id,this.props);let{id:t,props:o,rows:s}=this,{pairs:d,times:m,parameters:h,maximumPermutations:b}=o,{statistics:x,summary:S}=o.output,T=d.distances;oe(t,e,[d.offsets,d.neighbors,d.weights,T,m,h,x,S,...o.output.permutationCount?[o.output.permutationCount]:[],...o.output.usablePermutationCount?[o.output.usablePermutationCount]:[]]);let E=b+1,D=Math.floor(e.device.limits.maxStorageBufferBindingSize/4),[O,k]=f(s,Math.floor(D/(E*W+4))),A=r(O),j=o.stopAfterExceedances,M=j!==void 0,N=u(E),P=M?N:E;re(e,t,{"permutation partials":(P*O*W+O*4)*4,"residual statistics":x.length*8,"pair statistic sums":Math.min(G,s)*16,"draw-local anchor rows":16,"anchor block candidates":Math.min(G,s)*4,"pair mask":d.neighbors.length*4,...M?{"stopping state":32,"stopping dispatch":24,"stopping comparisons":x.length*4}:{}});let F=M?a(e,t):void 0,I=M?C(e,`${t}-stop-comparisons`,`float32`,x.length):void 0,L=F?[{name:`state`,view:F,type:`u32`,access:`read`}]:[],R=M?`\nconst BATCH_SIZE: u32 = ${N}u;`:``,z=`${_}
${ee(s,b,O,k)}
${K(`transformDistance`,o.distanceTransform)}
${K(`transformTime`,o.timeTransform)}`,B=Math.min(G,s),V=C(e,`${t}-pair-counts`,`uint32`,B),H=C(e,`${t}-pair-sums`,`float32`,B*4),q=C(e,`${t}-pair-count`,`uint32`,1),J=C(e,`${t}-anchor-blocks`,`uint32`,B),Y=C(e,`${t}-first-anchor`,`uint32`,1),X=C(e,`${t}-pair-mask`,`uint32`,d.neighbors.length),Z=M?void 0:C(e,`${t}-shift`,`float32`,4),Q=C(e,`${t}-partials`,`float32`,P*O*W+O*4),$=C(e,`${t}-residual-statistics`,`float32`,x.length*2),ce=[{name:`offsets`,view:d.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:d.neighbors,type:`u32`,access:`read`},{name:`pairMask`,view:X,type:`u32`,access:`read`},{name:`distances`,view:T,type:`f32`,access:`read`},{name:`times`,view:m,type:`f32`,access:`read`}],le=n=>y(e,{id:n?.id??`${t}-partials`,operation:U,variant:`partials`,modules:[v],bindings:[...ce,{name:`parameters`,view:h,type:`u32`,access:`read`},...M?L:[{name:`shift`,view:Z,type:`f32`,access:`read`}],{name:`partials`,view:Q,type:`f32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,workgroupSize:64,invocationCount:P*A*64,guardIndex:!1,declarations:`${z}
${l(O,ae.mantelTestShuffle.id)}
const SLOT_COUNT: u32 = ${P}u;${R}
const MOMENTS_BASE: u32 = partialsOffset + ${P*O*W}u;`,body:`${M?te:c}
  var sumX = vec2f(0.0);
  var sumXX = vec2f(0.0);
  var sumY = vec2f(0.0);
  var sumYY = vec2f(0.0);
  var sumXY = vec2f(0.0);
  var minimumDistance = 1.0;
  var maximumDistance = -1.0;
  var timeAtMinimum = 0.0;
  var timeAtMaximum = 0.0;
  var minimumTime = 1.0;
  var maximumTime = -1.0;
  if (runsSlot) {
    ${M?`let shiftDistance = bitcast<f32>(state[stateOffset + ${i.shiftDistance}u]);
    let anchorFirst = state[stateOffset + 6u];
    let anchorSecond = state[stateOffset + 7u];`:`let shiftDistance = shift[shiftOffset];
    let anchorFirst = u32(shift[shiftOffset + 2u]);
    let anchorSecond = u32(shift[shiftOffset + 3u]);`}
    // Center each draw on its own anchor gap, not the observed draw's gap.
    let shiftTime = transformTime(abs(times[timesOffset + getPermutedRow(anchorFirst, slot)] - times[timesOffset + getPermutedRow(anchorSecond, slot)]));
    for (var row = block; row < ROWS; row += BLOCKS) {
      let time = times[timesOffset + getPermutedRow(row, slot)];
      for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
        let other = neighbors[neighborsOffset + entry];
        if (pairMask[pairMaskOffset + entry] != 0u) {
          let rawDistance = transformDistance(distances[distancesOffset + entry]);
          let rawTime = transformTime(abs(time - times[timesOffset + getPermutedRow(other, slot)]));
          let firstPair = minimumDistance > maximumDistance;
          if (firstPair || rawTime < minimumTime) { minimumTime = rawTime; }
          if (firstPair || rawTime > maximumTime) { maximumTime = rawTime; }
          if (firstPair || rawDistance < minimumDistance) {
            minimumDistance = rawDistance;
            timeAtMinimum = rawTime;
          }
          if (firstPair || rawDistance > maximumDistance) {
            maximumDistance = rawDistance;
            timeAtMaximum = rawTime;
          }
          let x = sub_fp64(vec2f(rawDistance, 0.0), vec2f(shiftDistance, 0.0));
          let y = sub_fp64(vec2f(rawTime, 0.0), vec2f(shiftTime, 0.0));
          if (slot == 0u) {
            sumX = sum_fp64(sumX, x);
            sumXX = sum_fp64(sumXX, mul_fp64(x, x));
          }
          sumY = sum_fp64(sumY, y);
          sumYY = sum_fp64(sumYY, mul_fp64(y, y));
          sumXY = sum_fp64(sumXY, mul_fp64(x, y));
        }
      }
    }
  }
  if (block < BLOCKS) {
    let base = partialsOffset + (block * SLOT_COUNT + ${M?`localSlot`:`slot`}) * ${W}u;
    partials[base] = sumY.x;
    partials[base + 1u] = sumY.y;
    partials[base + 2u] = sumYY.x;
    partials[base + 3u] = sumYY.y;
    partials[base + 4u] = sumXY.x;
    partials[base + 5u] = sumXY.y;
    partials[base + 6u] = minimumDistance;
    partials[base + 7u] = maximumDistance;
    partials[base + 8u] = timeAtMinimum;
    partials[base + 9u] = timeAtMaximum;
    partials[base + 10u] = minimumTime;
    partials[base + 11u] = maximumTime;
  }
  if (slot == 0u && block < BLOCKS) {
    partials[MOMENTS_BASE + 4u * block] = sumX.x;
    partials[MOMENTS_BASE + 4u * block + 1u] = sumX.y;
    partials[MOMENTS_BASE + 4u * block + 2u] = sumXX.x;
    partials[MOMENTS_BASE + 4u * block + 3u] = sumXX.y;
  }`}),ue=n=>y(e,{id:n?.id??`${t}-reduce`,operation:U,variant:`reduce`,modules:[v],bindings:[{name:`parameters`,view:h,type:`u32`,access:`read`},...L,{name:`partials`,view:Q,type:`f32`,access:`read`},{name:`pairCount`,view:q,type:`u32`,access:`read`},{name:`statistics`,view:x,type:`f32`,access:`read_write`},{name:`residuals`,view:$,type:`f32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,...M?{workgroupSize:64,invocationCount:N}:{invocationCount:x.length},declarations:`${z}
const SLOT_COUNT: u32 = ${P}u;${R}
const MOMENTS_BASE: u32 = partialsOffset + ${P*O*W}u;`,body:`${M?`let slot = state[stateOffset] * BATCH_SIZE + index;
  let localSlot = index;
  let runs = slot <= readPermutationCount();`:`let slot = index;
  let localSlot = index;
  let runs = index <= readPermutationCount();`}
  var result = 0.0;
  var preciseResult = vec2f(0.0);
  if (runs) {
    result = getNaN();
    preciseResult = vec2f(result, 0.0);
    var sumX = vec2f(0.0);
    var sumXX = vec2f(0.0);
    var sumY = vec2f(0.0);
    var sumYY = vec2f(0.0);
    var sumXY = vec2f(0.0);
    var minimumDistance = 1.0;
    var maximumDistance = -1.0;
    var timeAtMinimum = 0.0;
    var timeAtMaximum = 0.0;
    var minimumTime = 1.0;
    var maximumTime = -1.0;
    for (var block = 0u; block < BLOCKS; block++) {
      let base = partialsOffset + (block * SLOT_COUNT + localSlot) * ${W}u;
      sumX = sum_fp64(sumX, vec2f(partials[MOMENTS_BASE + 4u * block], partials[MOMENTS_BASE + 4u * block + 1u]));
      sumXX = sum_fp64(sumXX, vec2f(partials[MOMENTS_BASE + 4u * block + 2u], partials[MOMENTS_BASE + 4u * block + 3u]));
      sumY = sum_fp64(sumY, vec2f(partials[base], partials[base + 1u]));
      sumYY = sum_fp64(sumYY, vec2f(partials[base + 2u], partials[base + 3u]));
      sumXY = sum_fp64(sumXY, vec2f(partials[base + 4u], partials[base + 5u]));
      let blockMinimum = partials[base + 6u];
      let blockMaximum = partials[base + 7u];
      if (blockMinimum <= blockMaximum) {
        let firstPair = minimumDistance > maximumDistance;
        if (firstPair || partials[base + 10u] < minimumTime) { minimumTime = partials[base + 10u]; }
        if (firstPair || partials[base + 11u] > maximumTime) { maximumTime = partials[base + 11u]; }
        if (firstPair || blockMinimum < minimumDistance) {
          minimumDistance = blockMinimum;
          timeAtMinimum = partials[base + 8u];
        }
        if (firstPair || blockMaximum > maximumDistance) {
          maximumDistance = blockMaximum;
          timeAtMaximum = partials[base + 9u];
        }
      }
    }
    let count = f32(pairCount[pairCountOffset]);
    // Scale the integer moment identity by a power of two: no fractional centering
    // mean, and no multiplication of an already large second moment by count.
    let countExponent = frexp(count).exp;
    let scaledCount = vec2f(ldexp(count, -countExponent), 0.0);
    let scaledX = vec2f(ldexp(sumX.x, -countExponent), ldexp(sumX.y, -countExponent));
    let scaledY = vec2f(ldexp(sumY.x, -countExponent), ldexp(sumY.y, -countExponent));
    let covariance = sub_fp64(mul_fp64(scaledCount, sumXY), mul_fp64(scaledX, sumY));
    let varianceX = sub_fp64(mul_fp64(scaledCount, sumXX), mul_fp64(scaledX, sumX));
    let varianceY = sub_fp64(mul_fp64(scaledCount, sumYY), mul_fp64(scaledY, sumY));
    if (count == 2.0) {
      // Compare raw transformed values before any cancellation-prone variance guard.
      if (minimumDistance < maximumDistance && timeAtMinimum != timeAtMaximum) {
        result = select(-1.0, 1.0, timeAtMaximum > timeAtMinimum);
        preciseResult = vec2f(result, 0.0);
      }
    } else if (count > 1.0 && minimumTime < maximumTime && varianceX.x > 0.0 && varianceY.x > 0.0) {
      // Keep both words through division and sqrt; normalize variance exponents before
      // multiplication so the denominator product cannot overflow.
      let firstExponent = frexp(varianceX.x).exp;
      let secondExponent = frexp(varianceY.x).exp;
      let exponentSum = firstExponent + secondExponent;
      let halfExponent = exponentSum / 2;
      let firstScaled = vec2f(ldexp(varianceX.x, -firstExponent), ldexp(varianceX.y, -firstExponent));
      let secondScaled = vec2f(ldexp(varianceY.x, -secondExponent), ldexp(varianceY.y, -secondExponent));
      let product = mul_fp64(firstScaled, secondScaled);
      let remainder = exponentSum - 2 * halfExponent;
      let denominator = sqrt_fp64(vec2f(ldexp(product.x, remainder), ldexp(product.y, remainder)));
      if (covariance.x == 0.0 && covariance.y == 0.0) {
        preciseResult = vec2f(0.0);
      } else {
        preciseResult = div_fp64(vec2f(ldexp(covariance.x, -halfExponent), ldexp(covariance.y, -halfExponent)), denominator);
        if (preciseResult.x > 1.0 || (preciseResult.x == 1.0 && preciseResult.y > 0.0)) { preciseResult = vec2f(1.0, 0.0); }
        if (preciseResult.x < -1.0 || (preciseResult.x == -1.0 && preciseResult.y < 0.0)) { preciseResult = vec2f(-1.0, 0.0); }
      }
      result = preciseResult.x;
    }
  }
  ${M?`if (runs) {`:``}
  statistics[statisticsOffset + slot] = result;
  residuals[residualsOffset + 2u * slot] = preciseResult.x;
  residuals[residualsOffset + 2u * slot + 1u] = preciseResult.y;
  ${M?`}`:``}`}),de=M&&F?p(e,{id:t,operation:U,stopAfterExceedances:j,slotCount:E,groupsPerSlot:A,workgroupSize:64,statisticType:`f32`,parameters:h,statistics:x,comparisonStatistics:I,createComparisonNode:t=>y(e,{id:t.id,operation:U,variant:`stop-compare`,condition:t.condition,extraResources:t.extraResources,bindings:[{name:`statistics`,view:$,type:`f32`,access:`read`},{name:`comparison`,view:I,type:`f32`,access:`read_write`},{name:`state`,view:F,type:`u32`,access:`read`}],invocationCount:N,workgroupSize:64,declarations:`const BATCH_SIZE: u32 = ${N}u;
fn isFiniteCorrelation(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }`,body:`let slot = state[stateOffset] * BATCH_SIZE + index;
  if (slot >= ${x.length}u) { return; }
  let observed = vec2f(statistics[statisticsOffset], statistics[statisticsOffset + 1u]);
  let value = vec2f(statistics[statisticsOffset + 2u * slot], statistics[statisticsOffset + 2u * slot + 1u]);
  var exceeds = false;
  if (isFiniteCorrelation(observed.x) && isFiniteCorrelation(value.x)) { exceeds = value.x > observed.x || (value.x == observed.x && value.y >= observed.y); }
  comparison[comparisonOffset + slot] = select(0.0, 1.0, slot == 0u || exceeds);`}),state:F,common:z,createPartialsNode:le,createReduceNode:ue}):[];return[n(e,{id:t,operation:U,rows:s,offsets:d.offsets,neighbors:d.neighbors,pairMask:X}),y(e,{id:`${t}-pair-stats`,operation:U,variant:`pair-stats`,bindings:[...ce,{name:`pairCounts`,view:V,type:`u32`,access:`read_write`},{name:`pairSums`,view:H,type:`f32`,access:`read_write`},{name:`anchorBlocks`,view:J,type:`u32`,access:`read_write`}],invocationCount:B,declarations:`const ROWS: u32 = ${s}u;
const PAIR_STAT_BLOCKS: u32 = ${B}u;
${K(`transformDistance`,o.distanceTransform)}
${K(`transformTime`,o.timeTransform)}`,body:`var count = 0u;
  var sumDistance = 0.0;
  var sumTime = 0.0;
  var anchorFirst = 0u;
  var anchorSecond = 0u;
  for (var row = index; row < ROWS; row += PAIR_STAT_BLOCKS) {
    for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
      let other = neighbors[neighborsOffset + entry];
      if (pairMask[pairMaskOffset + entry] != 0u) {
        // A data-valued anchor keeps integral differences exact and avoids introducing
        // fractional mean rounding before permutation-invariant moments are accumulated.
        if (count == 0u) {
          anchorFirst = row;
          anchorSecond = other;
          sumDistance = transformDistance(distances[distancesOffset + entry]);
          sumTime = transformTime(abs(times[timesOffset + row] - times[timesOffset + other]));
        }
        count++;
      }
    }
  }
  pairCounts[pairCountsOffset + index] = count;
  anchorBlocks[anchorBlocksOffset+index]=select(0xffffffffu,index,count>0u);
  pairSums[pairSumsOffset + 2u * index] = sumDistance;
  pairSums[pairSumsOffset + 2u * index + 1u] = sumTime;
  pairSums[pairSumsOffset + ${2*B}u + 2u * index] = f32(anchorFirst);
  pairSums[pairSumsOffset + ${2*B}u + 2u * index + 1u] = f32(anchorSecond);`}),...new w({id:`${t}-pair-count-reduction`,input:V,output:q,operation:`sum`}).getCommandNodes(e),...new w({id:`${t}-first-anchor-reduction`,input:J,output:Y,operation:`min`}).getCommandNodes(e),y(e,{id:`${t}-shift`,operation:U,variant:`shift`,bindings:[{name:`pairSums`,view:H,type:`f32`,access:`read`},{name:`firstAnchor`,view:Y,type:`u32`,access:`read`},M&&F?{name:`state`,view:F,type:`u32`,access:`read_write`}:{name:`shift`,view:Z,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`const BLOCKS: u32 = ${B}u;`,body:`var sumDistance = 0.0;
  var sumTime = 0.0;
  let block=firstAnchor[firstAnchorOffset];
  if(block<BLOCKS) {
    sumDistance = pairSums[pairSumsOffset + 2u * block];
    sumTime = pairSums[pairSumsOffset + 2u * block + 1u];
  }
${M?`state[stateOffset + ${i.shiftDistance}u] = bitcast<u32>(sumDistance);
  state[stateOffset + ${i.shiftTime}u] = bitcast<u32>(sumTime);`:`shift[shiftOffset] = sumDistance;
  shift[shiftOffset + 1u] = sumTime;`}`}),y(e,{id:`${t}-anchor-rows`,operation:U,variant:`anchor-rows`,bindings:[{name:`pairSums`,view:H,type:`f32`,access:`read`},{name:`firstAnchor`,view:Y,type:`u32`,access:`read`},M&&F?{name:`state`,view:F,type:`u32`,access:`read_write`}:{name:`shift`,view:Z,type:`f32`,access:`read_write`}],invocationCount:2,body:`let block = firstAnchor[firstAnchorOffset];
  var row = 0.0;
  if (block < ${B}u) { row = pairSums[pairSumsOffset + ${2*B}u + 2u * block + index]; }
  ${M?`state[stateOffset + 6u + index] = u32(row);`:`shift[shiftOffset + 2u + index] = row;`}`}),...M?de:[le(),ue()],y(e,{id:`${t}-summary`,operation:U,variant:`summary`,bindings:[{name:`parameters`,view:h,type:`u32`,access:`read`},{name:`statistics`,view:x,type:`f32`,access:`read`},{name:`pairCount`,view:q,type:`u32`,access:`read`},{name:`summary`,view:S,type:`f32`,access:`read_write`},...L,...M&&o.output.permutationCount?[{name:`permutationsUsed`,view:o.output.permutationCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:z,body:`let observedPairs = f32(pairCount[pairCountOffset]);
  let timeClosePairs = 0.0;
  let expected = 0.0;
  ${ne(`f32`,j)}`}),...se(e,{residualStatistics:$,id:t,maximumPermutations:b,stopAfterExceedances:j,parameters:h,statistics:x,summary:S,state:F,permutationCount:o.output.permutationCount,usablePermutationCount:o.output.usablePermutationCount}),...g(e,t,U,o.pairs,{statistics:o.output.statistics,summary:o.output.summary,permutationCount:o.output.permutationCount,usablePermutationCount:o.output.usablePermutationCount},{summary:12,permutationCount:1,usablePermutationCount:1,statistics:o.maximumPermutations+1}),...o.output.usablePermutationCount?g(e,`${t}-usable`,U,o.pairs,{permutationCount:o.output.usablePermutationCount},{permutationCount:1}):[]]}},J=499,Y=24,X=[.08,.04,.92,.22],Z=7,Q=N({parameters:H,caption:`Space and time differences among Kīlauea earthquakes, with a shuffled reference.`,createInputs:({random:e,world:t})=>L(e,t),build(e,t,n){let r=B(t.positions,n.radius),i=e.allocate(`times`,`float32`,t.count),a=e.allocate(`parameters`,`uint32`,4),o=e.allocate(`statistics`,`float32`,500),s=e.allocate(`summary`,`float32`,12);return e.graph.add(new q({pairs:P(e,r.weights),times:i.view,parameters:a.view,maximumPermutations:J,output:{statistics:o.view,summary:s.view}})),{outputs:{times:i,statistics:o,summary:s,graph:r,bins:e.allocate(`bins`,`float32`,Y),positions:e.upload(`positions`,`float32x2`,t.drawnPositions)},update:e=>{i.write(V(t,e.clustering)),a.write(h({seed:e.seed,permutationCount:e.permutationCount}))}}},rebuildOn:[`radius`],interaction:{kind:`probe`,hint:`hover an event`,rest:[.5,.4],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let s=a(n.summary),c=s?.[o.observed]??NaN,l=s?.[o.pseudoPGreater],{glyphs:u}=F({histogram:n.bins,samples:a(n.statistics),start:1,sampleCount:r.permutationCount,observed:c,rectangle:X,world:i,pseudoP:l}),d=`Mantel r ${Number.isFinite(c)?c.toFixed(2):`…`} · p ${l===void 0?`…`:l.toFixed(3)}`,f=R(t,e);if(f<0)return{glyphs:u,readout:d};let p=z(t.drawnPositions,n.graph.weights,f,V(t,r.clustering),Z);return{glyphs:[...u,...p.glyphs],readout:`${p.neighborCount} neighbors within ${r.radius} km, mean Δ ${p.meanDifference.toFixed(1)} days · ${d}`}}},draw:({outputs:e,theme:t,world:n})=>[{layer:`dots`,positions:e.positions,values:e.times,range:[0,120],radius:4},{layer:`chart`,kind:`bars`,values:e.bins,range:[0,1],rectangle:X,color:[...t.categories[0],.9]},{layer:`text`,...I({histogram:e.bins,rectangle:X,world:n,statistic:`Mantel r`,decimals:2})}]});export{Q as default};