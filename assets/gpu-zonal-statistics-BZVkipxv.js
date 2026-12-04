import{D as e,E as t,_ as n,f as r,g as i,j as a,u as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as s,n as c,o as l,r as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as d}from"./graph-chunk-groups-Dy8Uitqd.js";import{a as f,r as p}from"./cell-dispatch-validation--MeYF3T2.js";import{E as m,S as h,d as g,g as _,u as v}from"./spatial-join-passes-vQPcJvPO.js";import{d as y,n as b,u as x,v as S}from"./construction-snapshot-DoJVhTks.js";import{t as C}from"./gpu-group-aggregation-DVEv2MBW.js";import{f as w,r as T}from"./analysis-validation-error-CvcPbFHS.js";import{i as E,s as D,t as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as k}from"./status-MPS6789t.js";import{b as A,n as j,y as M}from"./spatial-context-DmS4L1rK.js";import{n as ee,t as te}from"./gpu-point-in-polygon-join-NiSydjPG.js";import{t as N}from"./gpu-reduction-3lRYdrui.js";import{t as P}from"./cell-row-kernel-DUFYjd_n.js";import{p as ne}from"./wgsl-common-BKrfDSni.js";import{t as re}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as ie,n as ae,o as F,r as oe}from"./sorted-segment-sums-CXGMYNg_.js";import{t as se}from"./gpu-gather-B0Pk5qPs.js";import{t as ce}from"./gpu-sort-DJW-ayr2.js";import{t as le}from"./sorted-segment-offsets-CEdZBaHs.js";import{n as ue,r as I}from"./lon-lat-ring-wgsl-Dipgc8Pt.js";function L(e,t,n,r){let{output:i,features:a}=t;if(a.kind===`feature-rows`)for(let t of[`overflow`,`candidateOverflow`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`])f(e,{[`features.status.${t}`]:a.status?.[t]},{[`output.status.${t}`]:i.status?.[t]});let s=a.kind===`feature-rows`?a.pointFeatureRows:i.pointFeatureRows,c=s?o(s):[];for(let t of c)f(e,{pointFeatureRows:t},{pointCount:i.pointCount,validCount:i.validCount,minimum:i.minimum,maximum:i.maximum}),r&&f(e,{pointFeatureRows:t},{sum:i.sum,weightSum:i.weightSum});for(let[n,a]of[[`values`,t.values],[`weights`,t.weights]])for(let s of a?o(a):[])f(e,{[n]:s},{sum:r&&!t.weights?i.sum:void 0,weightSum:r&&n===`weights`?i.weightSum:void 0,minimum:n===`values`?i.minimum:void 0,maximum:n===`values`?i.maximum:void 0});n.needMean&&f(e,{sum:i.sum,validCount:t.weights?void 0:i.validCount,weightSum:t.weights?i.weightSum:void 0},{mean:i.mean}),n.needDensities&&f(e,{pointCount:i.pointCount,areas:t.areas??i.featureAreas},{densities:i.densities}),n.needWeightedDensities&&f(e,{weightSum:i.weightSum,areas:t.areas??i.featureAreas},{weightedDensities:i.weightedDensities}),n.needVariance&&f(e,{validCount:i.validCount,weightSum:t.weights?i.weightSum:void 0},{variance:i.variance,standardDeviation:i.standardDeviation})}function de(e,t,a,c,l,u,f,h){let{features:y,values:b,weights:x}=a,S={positions:y.kind===`polygons`?a.positions:void 0,values:u.needValueStatistics?b:void 0,weights:u.needValueStatistics?x:void 0,areas:u.needDensities||u.needWeightedDensities?a.areas:void 0};if(y.kind===`polygons`)Object.assign(S,{featurePositions:y.positions,featureOffsets:y.featureOffsets,polygonOffsets:y.polygonOffsets,ringOffsets:y.ringOffsets});else{S.pointFeatureRows=y.pointFeatureRows;for(let[e,t]of Object.entries(y.status??{}))S[`features.status.${e}`]=t}h.forEach((e,t)=>{S[`output ${t}`]=e}),s(e,t,S);let C=[];if((u.needPointCount||u.needValueStatistics||u.needGPUAreas||u.needDensities||u.needWeightedDensities)&&C.push([`feature statistic scratch`,Math.max(l,1)*4]),b&&u.needValueStatistics){for(let[e,t]of o(b).entries())C.push([`value contribution scratch ${e}`,t.length*4]);i(b)&&(n(t,`prepare parameter buffer byteLength`,b.data.length*256,0,e.device.limits.maxBufferSize),C.push([`prepare parameter slot`,12]))}if((f||u.needVariance)&&C.push([`point sort and deviation scratch`,c*4],[`segment offsets scratch`,(l+1)*4]),y.kind===`polygons`){let n=o(a.positions),i=y.positions.length,s=y.leafCapacity??2**Math.ceil(Math.log2(Math.max(l,1))),u=v(i,y.candidateCapacity,l),f=m(e.device,t,y.candidateCapacity,void 0,u?16:8,0,n.length);if(C.push([`join assignment and page metadata`,(c+5*n.length)*4],[`join state`,20],[`join candidate page`,f.capacity*(u?16:8)],[`join BVH node bounds`,(2*s-1)*8],[`join feature bounds`,Math.max(l,1)*8],[`join feature radix histogram`,16*Math.ceil(l/256)*4]),g(c,l)&&C.push([`join query sort`,c*4],[`join query radix histogram`,16*Math.ceil(c/256)*4]),u){let t=y.polygonOffsets.length-1,n=Math.min(r(e.device,8,i),Math.max(4*i,1024));C.push([`join slab parameters`,Math.max(t,1)*24],[`join slab owner scan`,(t+1)*4],[`join slab ring owners`,Math.max(y.ringOffsets.length-1,1)*4],[`join slab vertex owners`,i*4],[`join slab offsets`,(Math.floor(i/4)+2)*4],[`join slab base edges`,i*8],[`join slab entries`,(i+n)*8],[`join slab layout`,_(i,l)*4])}d(e,t,8)}p(e,t,{},C)}var R=`GPUZonalStatistics`,z=`0x7fc00000u`;function fe(e){let{outputs:t,extentStatistic:n,hasWeights:r,hasAreas:i}=e,a=t.extent?n:void 0,o=!!(t.variance||t.standardDeviation),s=!!t.weightedDensities,c=t.mean||a===`mean`||o,l=t.densities||a===`density`,u=t.minimum||a===`minimum`,d=t.maximum||a===`maximum`,f=t.sum||c||a===`sum`,p=t.validCount||(c||o)&&!r,m=t.weightSum||(c||o)&&r||s;return{needPointCount:t.pointCount||l||t.extent||a===`count`,needValidCount:p||o,needSum:f,needWeightSum:m,needMean:c,needMinimum:u,needMaximum:d,needDensities:l,needWeightedDensities:s,needVariance:o,needWeightSquareSum:o&&r,needGPUAreas:t.featureAreas||(l||s)&&!i,needValueStatistics:p||o||f||m||u||d}}function B(e,t,n){return i(n)?x(e,t,n):y(e,t,`float32`,n.length)}var V=`
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
${ne}`,H=`${V}
${re}
fn getZonalQuotient(numerator: f32, denominator: f32) -> f32 {
  if (isFiniteValue(numerator) && isFiniteValue(denominator) && denominator != 0.0) {
    return getScaledQuotient(numerator, denominator, 1.0, 0);
  }
  return numerator / denominator;
}`,U=`
fn getZonalWeightDenominator(weightSum: f32, squares: f32) -> f32 {
  if (weightSum == 0.0) { return 0.0; }
  return weightSum - getZonalQuotient(squares, weightSum);
}`;function pe(e,t){let n=[],r=o(t.values),a=t.weights?o(t.weights):[],s=o(t.valueMask),d=t.sumContributions?o(t.sumContributions):[],f=t.weightContributions?o(t.weightContributions):[],p=i(t.values),m=p?u(t.id,{values:t.values,weights:t.weights,valueMask:t.valueMask,sumContributions:t.sumContributions,weightContributions:t.weightContributions}):void 0;m&&l(e,t.id,m);let h=m?c(e,{id:`${t.id}-prepare-chunks`,plan:m}):void 0;n.push(...h?.nodes??[]);for(let[i,o]of r.entries()){if(o.length===0)continue;let r=a[i],c=d[i],l=f[i],u=[{name:`values`,view:o,type:`f32`,access:`read`}];r&&u.push({name:`weights`,view:r,type:`f32`,access:`read`}),u.push({name:`valueMask`,view:s[i],type:`u32`,access:`read_write`}),c&&u.push({name:`sumContributions`,view:c,type:`f32`,access:`read_write`}),l&&u.push({name:`weightContributions`,view:l,type:`f32`,access:`read_write`}),n.push((t=>h?P(e,{id:t.id,operation:R,variant:`prepare`,length:o.length,parameters:h.slots[i],bindings:u.map(e=>({...e,components:1})),declarations:t.declarations,body:t.body}):D(e,t))({id:p?`${t.id}-prepare-chunk-${i}`:`${t.id}-prepare`,operation:R,variant:`prepare`,bindings:u,invocationCount:o.length,declarations:V,body:`let value = values[valuesOffset + index];
  ${r?`let weight = weights[weightsOffset + index];`:``}
  let valid = isFiniteValue(value)${r?` && isFiniteValue(weight)`:``};
  valueMask[valueMaskOffset + index] = select(0u, 1u, valid);
  ${c?`let product = ${r?`weight * value`:`value`};
  sumContributions[sumContributionsOffset + index] = select(0.0, product, valid && isFiniteValue(product));`:``}
  ${l?`weightContributions[weightContributionsOffset + index] = select(0.0, weight, valid);`:``}`}))}return n}function me(e,t){return D(e,{id:t.id,operation:R,variant:`area`,bindings:[{name:`polygonPositions`,view:t.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`areas`,view:t.areas,type:`f32`,access:`read_write`}],invocationCount:t.featureCount,declarations:`${V}
const POLYGON_COUNT: u32 = ${t.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${t.ringOffsets.length-1}u;
const VERTEX_COUNT: u32 = ${t.positions.length}u;

fn getRingArea(vertexStart: u32, vertexEnd: u32) -> f32 {
  var origin = vec2f(0.0);
  var hasOrigin = false;
  var previous = vec2f(0.0);
  var twiceArea = 0.0;
  for (var vertex = vertexStart; vertex < vertexEnd; vertex++) {
    let position = vec2f(
      polygonPositions[polygonPositionsOffset + vertex * 2u],
      polygonPositions[polygonPositionsOffset + vertex * 2u + 1u]
    );
    if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) {
      continue;
    }
    if (!hasOrigin) {
      origin = position;
      hasOrigin = true;
      previous = vec2f(0.0);
      continue;
    }
    let current = position - origin;
    // The closing edge ends at the origin, so its cross product is zero.
    twiceArea += previous.x * current.y - previous.y * current.x;
    previous = current;
  }
  return abs(twiceArea) * 0.5;
}`,body:`var area = 0.0;
  let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  if (polygonStart <= polygonEnd && polygonEnd <= POLYGON_COUNT) {
    for (var polygon = polygonStart; polygon < polygonEnd; polygon++) {
      let ringStart = polygonOffsets[polygonOffsetsOffset + polygon];
      let ringEnd = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
      if (ringStart > ringEnd || ringEnd > RING_COUNT) {
        continue;
      }
      for (var ring = ringStart; ring < ringEnd; ring++) {
        let vertexStart = ringOffsets[ringOffsetsOffset + ring];
        let vertexEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
        if (vertexStart > vertexEnd || vertexEnd > VERTEX_COUNT) {
          continue;
        }
        let ringArea = getRingArea(vertexStart, vertexEnd);
        area += select(-ringArea, ringArea, ring == ringStart);
      }
    }
  }
  areas[areasOffset + index] = area;`})}function he(e,t){let n=!!t.weightSums,r=[{name:`sums`,view:t.sums,type:`f32`,access:`read`}];return t.weightSums?r.push({name:`weightSums`,view:t.weightSums,type:`f32`,access:`read`}):r.push({name:`valueCounts`,view:t.valueCounts,type:`u32`,access:`read`}),r.push({name:`means`,view:t.means,type:`u32`,access:`read_write`}),D(e,{id:t.id,operation:R,variant:`means`,bindings:r,invocationCount:t.featureCount,declarations:H,body:n?`let weightSum = weightSums[weightSumsOffset + index];
  var mean = ${z};
  if (weightSum != 0.0) {
    mean = bitcast<u32>(getZonalQuotient(sums[sumsOffset + index], weightSum));
  }
  means[meansOffset + index] = mean;`:`let valueCount = valueCounts[valueCountsOffset + index];
  var mean = ${z};
  if (valueCount != 0u) {
    mean = bitcast<u32>(getZonalQuotient(sums[sumsOffset + index], f32(valueCount)));
  }
  means[meansOffset + index] = mean;`})}function ge(e,t){return D(e,{id:t.id,operation:R,variant:`densities`,bindings:[{name:`counts`,view:t.counts,type:`u32`,access:`read`},{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`densities`,view:t.densities,type:`u32`,access:`read_write`}],invocationCount:t.featureCount,declarations:H,body:`let area = areas[areasOffset + index];
  var density = ${z};
  if (isFiniteValue(area) && area > 0.0) {
    density = bitcast<u32>(getZonalQuotient(f32(counts[countsOffset + index]), area));
  }
  densities[densitiesOffset + index] = density;`})}function _e(e,t){let n=y(e,`${t.id}-extent-values`,`float32`,t.featureCount),r=y(e,`${t.id}-extent-mask`,`uint32`,t.featureCount),i=[{name:`counts`,view:t.counts,type:`u32`,access:`read`}];t.statisticView&&i.push({name:`statistic`,view:t.statisticView,type:`f32`,access:`read`}),i.push({name:`extentValues`,view:n,type:`f32`,access:`read_write`},{name:`extentMask`,view:r,type:`u32`,access:`read_write`});let a=[D(e,{id:`${t.id}-extent-prepare`,operation:R,variant:`extent-prepare`,bindings:i,invocationCount:t.featureCount,declarations:V,body:`let count = counts[countsOffset + index];
  let value = ${t.statisticView?`statistic[statisticOffset + index]`:`f32(count)`};
  let qualifies = count > 0u && isFiniteValue(value);
  extentValues[extentValuesOffset + index] = select(0.0, value, qualifies);
  extentMask[extentMaskOffset + index] = select(0u, 1u, qualifies);`})];return a.push(...new N({id:`${t.id}-extent`,input:n,mask:r,output:t.extent,operation:`extent`}).getCommandNodes(e)),a}function W(e,t){return D(e,{id:t.id,operation:R,variant:`weighted-densities`,bindings:[{name:`weightSums`,view:t.weightSums,type:`f32`,access:`read`},{name:`areas`,view:t.areas,type:`f32`,access:`read`},{name:`densities`,view:t.weightedDensities,type:`u32`,access:`read_write`}],invocationCount:t.featureCount,declarations:H,body:`let area = areas[areasOffset + index];
  var density = ${z};
  if (isFiniteValue(area) && area > 0.0) {
    density = bitcast<u32>(getZonalQuotient(weightSums[weightSumsOffset + index], area));
  }
  densities[densitiesOffset + index] = density;`})}function G(e,t){let n=[{name:`values`,view:t.values,type:`f32`,access:`read`}];return t.weights&&n.push({name:`weights`,view:t.weights,type:`f32`,access:`read`}),n.push({name:`valueMask`,view:t.valueMask,type:`u32`,access:`read`},{name:`pointFeatureRows`,view:t.pointFeatureRows,type:`u32`,access:`read`},{name:`means`,view:t.means,type:`f32`,access:`read`}),t.squaredDeviations&&n.push({name:`squaredDeviations`,view:t.squaredDeviations,type:`f32`,access:`read_write`}),t.linearDeviations&&n.push({name:`linearDeviations`,view:t.linearDeviations,type:`f32`,access:`read_write`}),t.weightSquares&&n.push({name:`weightSquares`,view:t.weightSquares,type:`f32`,access:`read_write`}),D(e,{id:t.id,operation:R,variant:[`deviations`,t.squaredDeviations?`squared`:``,t.linearDeviations?`linear`:``,t.weightSquares?`weight-squares`:``].filter(Boolean).join(`-`),bindings:n,invocationCount:t.values.length,declarations:`${V}
const FEATURE_COUNT: u32 = ${t.featureCount}u;`,body:`let row = pointFeatureRows[pointFeatureRowsOffset + index];
  let valid = row < FEATURE_COUNT && valueMask[valueMaskOffset + index] != 0u;
  ${t.weights?`let weight = weights[weightsOffset + index];`:`let weight = 1.0;`}
  let deviation = values[valuesOffset + index] - means[meansOffset + select(0u, row, valid)];
  // Terms that overflow float32 are dropped, as products are in the sums.
  ${t.squaredDeviations?`let squaredTerm = weight * deviation * deviation;
  squaredDeviations[squaredDeviationsOffset + index] = select(0.0, squaredTerm, valid && isFiniteValue(squaredTerm));`:``}
  ${t.linearDeviations?`let linearTerm = weight * deviation;
  linearDeviations[linearDeviationsOffset + index] = select(0.0, linearTerm, valid && isFiniteValue(linearTerm));`:``}
  ${t.weightSquares?`weightSquares[weightSquaresOffset + index] = select(0.0, weight * weight, valid);`:``}`})}function ve(e,t){let n=!!t.weightSums,r=[{name:`means`,view:t.means,type:`f32`,access:`read`},{name:`linearDeviationSums`,view:t.linearDeviationSums,type:`f32`,access:`read`}];return t.weightSums?r.push({name:`weightSums`,view:t.weightSums,type:`f32`,access:`read`}):r.push({name:`valueCounts`,view:t.valueCounts,type:`u32`,access:`read`}),r.push({name:`refinedMeans`,view:t.refinedMeans,type:`f32`,access:`read_write`}),D(e,{id:t.id,operation:R,variant:n?`refined-means-weighted`:`refined-means`,bindings:r,invocationCount:t.featureCount,declarations:H,body:`let mean = means[meansOffset + index];
  let total = ${n?`weightSums[weightSumsOffset + index]`:`f32(valueCounts[valueCountsOffset + index])`};
  var refined = mean;
  if (isFiniteValue(mean) && total != 0.0) {
    let candidate = mean + getZonalQuotient(linearDeviationSums[linearDeviationSumsOffset + index], total);
    refined = select(mean, candidate, isFiniteValue(candidate));
  }
  refinedMeans[refinedMeansOffset + index] = refined;`})}function ye(e,t){let n=t.weightDenominators??t.weightSquareSums,r=t.weightDenominators?`weightDenominators`:`weightSquareSums`,i=!!(t.weightSums&&n),a=[{name:`valueCounts`,view:t.valueCounts,type:`u32`,access:`read`},{name:`squaredDeviationSums`,view:t.squaredDeviationSums,type:`f32`,access:`read`}];return t.linearDeviationSums&&a.push({name:`linearDeviationSums`,view:t.linearDeviationSums,type:`f32`,access:`read`}),i&&a.push({name:`weightSums`,view:t.weightSums,type:`f32`,access:`read`},{name:r,view:n,type:`f32`,access:`read`}),i&&t.minimumWeights&&a.push({name:`minimumWeights`,view:t.minimumWeights,type:`f32`,access:`read`}),t.variances&&a.push({name:`variances`,view:t.variances,type:`u32`,access:`read_write`}),t.standardDeviations&&a.push({name:`standardDeviations`,view:t.standardDeviations,type:`u32`,access:`read_write`}),D(e,{id:t.id,operation:R,variant:`${i?`variances-weighted`:`variances`}${t.linearDeviationSums?`-corrected`:``}`,bindings:a,invocationCount:t.featureCount,declarations:`${H}
${i&&!t.weightDenominators?U:``}`,body:`let valueCount = valueCounts[valueCountsOffset + index];
  var variance = ${z};
  var deviation = ${z};
  let denominator = ${i?t.weightDenominators?`weightDenominators[weightDenominatorsOffset + index]`:`getZonalWeightDenominator(weightSums[weightSumsOffset + index], weightSquareSums[weightSquareSumsOffset + index])`:`f32(valueCount) - 1.0`};
  var squaredDeviationSum = squaredDeviationSums[squaredDeviationSumsOffset + index];
  ${t.linearDeviationSums?`let linearDeviationSum = linearDeviationSums[linearDeviationSumsOffset + index];
  let total = ${i?`weightSums[weightSumsOffset + index]`:`f32(valueCount)`};
  if (total != 0.0) {
    let correction = getZonalQuotient(linearDeviationSum, total) * linearDeviationSum;
    if (isFiniteValue(correction)) {
      squaredDeviationSum = squaredDeviationSum - correction;
      ${i?t.minimumWeights?`if (minimumWeights[minimumWeightsOffset + index] >= 0.0) { squaredDeviationSum = max(0.0, squaredDeviationSum); }`:`// Without a weight-sign certificate, preserve signed-weight results.`:`squaredDeviationSum = max(0.0, squaredDeviationSum);`}
    }
  }`:``}
  if (valueCount >= 2u && denominator > 0.0) {
    let result = getZonalQuotient(squaredDeviationSum, denominator);
    variance = bitcast<u32>(result);
    // sqrt of a negative runtime input is indeterminate in WGSL; retain the explicit NaN.
    if (result >= 0.0) { deviation = bitcast<u32>(sqrt(result)); }
  }
  ${t.variances?`variances[variancesOffset + index] = variance;`:``}
  ${t.standardDeviations?`standardDeviations[standardDeviationsOffset + index] = deviation;`:``}`})}var K=`GPUZonalStatistics`;function be(e,t){let{id:n,featureCount:r,pointFeatureRows:i}=t,a=i.length,o=y(e,`${n}-sort-keys`,`uint32`,a),s=y(e,`${n}-sort-indices`,`uint32`,a),c=y(e,`${n}-sorted-keys`,`uint32`,a),l=y(e,`${n}-sorted-indices`,`uint32`,a),u=y(e,`${n}-segment-offsets`,`uint32`,r+1),d=[D(e,{id:`${n}-sort-prepare`,operation:K,variant:`sort-prepare`,bindings:[{name:`pointFeatureRows`,view:i,type:`u32`,access:`read`},{name:`sortKeys`,view:o,type:`u32`,access:`read_write`},{name:`sortIndices`,view:s,type:`u32`,access:`read_write`}],invocationCount:a,body:`sortKeys[sortKeysOffset + index] = min(pointFeatureRows[pointFeatureRowsOffset + index], ${r}u);
  sortIndices[sortIndicesOffset + index] = index;`}),...new ce({id:`${n}-sort`,keys:o,values:s,outputKeys:c,outputValues:l,keyBits:ie(r)}).getCommandNodes(e),le(e,{id:`${n}-segment-offsets`,operation:K,segmentCount:r,sortedKeys:c,segmentOffsets:u})];for(let{name:i,contributions:o,output:s}of t.reductions){let t=y(e,`${n}-reduction-${i}-sorted`,`float32`,a);d.push(...new se({id:`${n}-gather-${i}`,source:o,indices:l,output:t}).getCommandNodes(e),ae(e,{id:`${n}-reduce-${i}`,operation:K,segmentCount:r,input:t,segmentOffsets:u,output:s}))}return d.push(Se(e,{...t,sortedIndices:l,segmentOffsets:u})),d}var xe=`
struct WeightPairs {
  fraction: f32,
  exponent: i32,
  pairsPerWeight: f32,
}

fn mergeWeightPairs(first: WeightPairs, second: WeightPairs) -> WeightPairs {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let scale = max(first.exponent, second.exponent);
  let scaledFirst = ldexp(first.fraction, first.exponent - scale);
  let scaledSecond = ldexp(second.fraction, second.exponent - scale);
  let total = scaledFirst + scaledSecond;
  let firstShare = scaledFirst / total;
  let secondShare = scaledSecond / total;
  var crossTerm = 0.0;
  if (scaledFirst < scaledSecond) {
    crossTerm = ldexp(first.fraction * secondShare, first.exponent);
  } else {
    crossTerm = ldexp(second.fraction * firstShare, second.exponent);
  }
  let sum = frexp(total);
  let within = first.pairsPerWeight * firstShare + second.pairsPerWeight * secondShare;
  return WeightPairs(sum.fract, scale + sum.exp, within + crossTerm);
}`;function Se(e,t){let[n,r]=oe(t.featureCount),i=n/r;return D(e,{id:`${t.id}-weight-denominators`,operation:K,variant:`weight-denominators`,invocationCount:n,workgroupSize:r,guardIndex:!1,bindings:[{name:`sortedIndices`,view:t.sortedIndices,type:`u32`,access:`read`},{name:`segmentOffsets`,view:t.segmentOffsets,type:`u32`,access:`read`},{name:`weights`,view:t.weights,type:`f32`,access:`read`},{name:`valueMask`,view:t.valueMask,type:`u32`,access:`read`},{name:`weightSums`,view:t.weightSums,type:`f32`,access:`read`},{name:`weightSquareSums`,view:t.weightSquareSums,type:`f32`,access:`read`},{name:`minimumWeights`,view:t.minimumWeights,type:`f32`,access:`read`},{name:`weightDenominators`,view:t.weightDenominators,type:`f32`,access:`read_write`}],declarations:`${H}
${U}
${xe}
var<workgroup> usePairs: u32;
var<workgroup> partialPairs: array<WeightPairs, ${r}>;`,body:`
  if (workgroupIndex >= ${i}u) { return; }
  for (var feature = workgroupIndex; feature < ${t.featureCount}u; feature += ${Math.max(i,1)}u) {
    if (localInvocationIndex == 0u) {
      let weightSum = weightSums[weightSumsOffset + feature];
      let squares = weightSquareSums[weightSquareSumsOffset + feature];
      let nonnegative = minimumWeights[minimumWeightsOffset + feature] >= 0.0;
      let canUsePairs = nonnegative && weightSum > 0.0 && isFiniteValue(weightSum);
      var denominator = 0.0;
      usePairs = 0u;
      if (canUsePairs && (!isFiniteValue(squares) || bitcast<u32>(squares) < 0x00800000u)) {
        usePairs = 1u;
      } else {
        denominator = getZonalWeightDenominator(weightSum, squares);
        // Switch when subtraction may lose twelve or more bits of precision.
        usePairs = select(0u, 1u, canUsePairs && denominator <= weightSum * 0.000244140625);
      }
      weightDenominators[weightDenominatorsOffset + feature] = denominator;
    }
    if (workgroupUniformLoad(&usePairs) != 0u) {
      var pairs = WeightPairs(0.0, 0i, 0.0);
      let begin = segmentOffsets[segmentOffsetsOffset + feature];
      let end = segmentOffsets[segmentOffsetsOffset + feature + 1u];
      for (var row = begin + localInvocationIndex; row < end; row += ${r}u) {
        let point = sortedIndices[sortedIndicesOffset + row];
        if (valueMask[valueMaskOffset + point] != 0u) {
          let weight = frexp(weights[weightsOffset + point]);
          pairs = mergeWeightPairs(pairs, WeightPairs(weight.fract, weight.exp, 0.0));
        }
      }
      partialPairs[localInvocationIndex] = pairs;
      workgroupBarrier();
      for (var stride = ${r/2}u; stride > 0u; stride /= 2u) {
        if (localInvocationIndex < stride) {
          partialPairs[localInvocationIndex] = mergeWeightPairs(
            partialPairs[localInvocationIndex], partialPairs[localInvocationIndex + stride]
          );
        }
        workgroupBarrier();
      }
      if (localInvocationIndex == 0u) {
        weightDenominators[weightDenominatorsOffset + feature] = 2.0 * partialPairs[0].pairsPerWeight;
      }
    }
    workgroupBarrier();
  }`})}var q=`GPUZonalStatistics`,J=Object.freeze({edgeModels:j,coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),metricsByCoordinateSpace:Object.freeze({planar:Object.freeze([`none`,`native`]),"longitude-latitude":Object.freeze([`none`])})}),Ce=Object.freeze({...J,measure:`area`}),Y=[`sum`,`weightSum`,`mean`,`minimum`,`maximum`,`variance`,`standardDeviation`,`densities`,`weightedDensities`,`featureAreas`],X=[`pointCount`,`validCount`],Z=[...X,...Y,`pointFeatureRows`,`extent`];function Q(e){return[...Z.map(t=>e[t]),e.candidateTruncated,e.status?.overflow,e.status?.candidateOverflow,e.status?.uncertainCount,e.status?.antimeridianUncertainCount,e.status?.poleUncertainCount]}var we=class{id;props;featureCount;spatialContext;sumOrder;pointCount;plan;constructor(e){let r=e.features,s=e;if(r.kind===`feature-rows`){let t=b(e,[`id`,`output`,`positions`,`values`,`weights`,`areas`,`spatialContext`,`featuresSpatialContext`,`sumOrder`]),n=b(t.output,[...Z,`candidateTruncated`,`extentStatistic`,`status`]),i=b(r,[`kind`,`pointFeatureRows`,`featureCount`,`status`]),a=i.status&&b(i.status,[`overflow`,`candidateOverflow`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`]),o={...n,status:n.status&&b(n.status,[`overflow`,`candidateOverflow`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`])},{id:c,...l}=t;r=Object.freeze({...i,status:a}),s={...`id`in t?{id:c}:{},features:r,...l,output:Object.freeze(o)}}this.id=s.id??`zonal-statistics`,this.props=s;let{output:c,values:l,weights:u,areas:d}=s;this.sumOrder=s.sumOrder??Te(s,r);let{id:f}=this;if(this.sumOrder!==`atomic`&&this.sumOrder!==`sorted`)throw Error(`${f} sumOrder must be atomic or sorted`);if(r.kind===`polygons`){if(!s.positions)throw Error(`${f} positions are required for polygon features`);for(let e of o(s.positions))a(e,[`float32x2`],`${f} positions`);a(r.positions,[`float32x2`],`${f} features.positions`);for(let[e,t]of[[`featureOffsets`,r.featureOffsets],[`polygonOffsets`,r.polygonOffsets],[`ringOffsets`,r.ringOffsets]])if(S(t,`${f} ${e}`),t.length<1)throw Error(`${f} ${e} requires a terminal entry`);this.featureCount=r.featureOffsets.length-1,this.pointCount=s.positions.length}else{for(let e of o(r.pointFeatureRows))S(e,`${f} pointFeatureRows`);if(n(f,`featureCount`,r.featureCount,0),c.pointFeatureRows)throw Error(`${f} output.pointFeatureRows requires polygon features`);if(c.featureAreas)throw Error(`${f} output.featureAreas requires polygon features`);if(this.featureCount=r.featureCount,this.pointCount=r.pointFeatureRows.length,r.status){k(`${f} features.status`,r.status);for(let e of[`overflow`,`candidateOverflow`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`]){let t=r.status[e];t&&(S(t,`${f} features.status.${e}`),T(f,t.length===1,`features.status.${e} requires one row`),T(f,!!c.status?.[e],`features.status.${e} requires output.status.${e}`))}}}if(this.featureCount<1)throw Error(`${f} requires at least one feature`);if(!Q(c).some(Boolean))throw Error(`${f} requires at least one output`);if(c.extent&&!c.extentStatistic)throw Error(`${f} output.extent requires output.extentStatistic`);if(c.extentStatistic&&![`count`,`sum`,`mean`,`minimum`,`maximum`,`density`].includes(c.extentStatistic))throw Error(`${f} output.extentStatistic is not a supported statistic`);if(c.featureAreas&&d)throw Error(`${f} output.featureAreas cannot be requested together with areas`);if(u&&!l)throw Error(`${f} weights require values`);if(c.weightSum&&!u)throw Error(`${f} output.weightSum requires weights`);for(let[e,t]of[[`values`,l],[`weights`,u]])if(t){for(let n of o(t))a(n,[`float32`],`${f} ${e}`);if(t.length!==this.pointCount)throw Error(`${f} ${e} length must equal the point count`)}if(l&&u&&t(f,`weights`,l,u),d&&(a(d,[`float32`],`${f} areas`),d.length!==this.featureCount))throw Error(`${f} areas length must equal the feature count`);for(let e of X){let t=c[e];if(t&&(S(t,`${f} output.${e}`),t.length!==this.featureCount))throw Error(`${f} output.${e} length must equal the feature count`)}for(let e of Y){let t=c[e];if(t&&(a(t,[`float32`],`${f} output.${e}`),t.length!==this.featureCount))throw Error(`${f} output.${e} length must equal the feature count`)}if(c.extent&&(a(c.extent,[`float32`],`${f} output.extent`),c.extent.length!==2))throw Error(`${f} output.extent must contain two float32 rows`);if(c.status&&k(`${f} output.status`,c.status),c.candidateTruncated&&(T(f,r.kind===`polygons`,`output.candidateTruncated needs features.kind 'polygons'`),S(c.candidateTruncated,`${f} output.candidateTruncated`),T(f,c.candidateTruncated.length===this.pointCount,`output.candidateTruncated needs one row per point (${this.pointCount})`)),c.pointFeatureRows){for(let e of o(c.pointFeatureRows))S(e,`${f} output.pointFeatureRows`);t(f,`output.pointFeatureRows`,s.positions,c.pointFeatureRows)}if(this.plan=fe({outputs:{pointCount:!!c.pointCount,validCount:!!c.validCount,sum:!!c.sum,weightSum:!!c.weightSum,mean:!!c.mean,minimum:!!c.minimum,maximum:!!c.maximum,densities:!!c.densities,featureAreas:!!c.featureAreas,extent:!!c.extent,weightedDensities:!!c.weightedDensities,variance:!!c.variance,standardDeviation:!!c.standardDeviation},extentStatistic:c.extentStatistic,hasWeights:!!u,hasAreas:!!d,sorted:this.sumOrder===`sorted`}),this.spatialContext=A(f,s.spatialContext,r.kind===`polygons`&&this.plan.needGPUAreas?Ce:J),M(f,`features`,s.featuresSpatialContext,this.spatialContext,J.edgeModels),this.plan.needValueStatistics&&!l)throw Error(`${f} value statistics require values`);if(r.kind===`feature-rows`&&(this.plan.needDensities||this.plan.needWeightedDensities)&&!d)throw Error(`${f} densities require areas with feature-rows features`);if(c.weightedDensities&&!u)throw Error(`${f} output.weightedDensities requires weights`);if(this.spatialContext.coordinateSpace===`longitude-latitude`&&this.plan.needGPUAreas)throw Error(`${f} longitude-latitude densities need areas in square meters`);if(this.plan.needVariance){for(let[e,t]of[[`positions`,r.kind===`polygons`?s.positions:void 0],[`values`,l],[`weights`,u],[`pointFeatureRows`,r.kind===`polygons`?c.pointFeatureRows:r.pointFeatureRows]])if(i(t))throw Error(`${f} variances require packed ${e}`)}if(this.sumOrder===`sorted`){let e=r.kind===`polygons`?c.pointFeatureRows:r.pointFeatureRows;for(let[t,n]of[[`positions`,r.kind===`polygons`?s.positions:void 0],[`values`,l],[`weights`,u],[`pointFeatureRows`,e]])if(i(n))throw Error(`${f} sorted sum order requires packed ${t}`)}h(f,[s.positions,l,u,d,r.kind===`polygons`?r.positions:void 0,r.kind===`polygons`?r.featureOffsets:void 0,r.kind===`polygons`?r.polygonOffsets:void 0,r.kind===`polygons`?r.ringOffsets:void 0,r.kind===`feature-rows`?r.pointFeatureRows:void 0,...r.kind===`feature-rows`?Object.values(r.status??{}):[]],Q(c)),L(f,s,this.plan,this.sumOrder===`atomic`)}getCommandNodes(t){let{id:n,props:r,featureCount:i,plan:a,sumOrder:o}=this,{features:s,output:c,values:l,weights:u,areas:d}=r,f=o===`sorted`&&(a.needSum||a.needWeightSum);de(t,n,r,this.pointCount,i,a,f,Q(c)),e(n,t,[r.positions,l,u,d,s.kind===`polygons`?s.positions:void 0,s.kind===`polygons`?s.featureOffsets:void 0,s.kind===`polygons`?s.polygonOffsets:void 0,s.kind===`polygons`?s.ringOffsets:void 0,s.kind===`feature-rows`?s.pointFeatureRows:void 0,...s.kind===`feature-rows`?Object.values(s.status??{}):[],...Q(c)]);let p=[];if(this.spatialContext.coordinateSpace===`longitude-latitude`&&s.kind===`polygons`&&I(c.status)){let e=c.status;for(let r of[`antimeridianUncertainCount`,`poleUncertainCount`]){let i=e[r];i&&p.push(O(t,{id:`${n}-clear-${r}`,operation:q,view:i,type:`u32`,value:`0u`,componentCount:1}))}p.push(ue(t,{id:`${n}-lon-lat-polygon-check-0`,operation:q,positions:s.positions,ringOffsets:s.ringOffsets,status:e}))}let m=(e,r,a)=>r??(a?y(t,`${n}-${e}`,`uint32`,i):void 0),h=(e,r,a)=>r??(a?y(t,`${n}-${e}`,`float32`,i):void 0),g=m(`feature-counts`,c.pointCount,a.needPointCount),_=m(`feature-value-counts`,c.validCount,a.needValidCount),v=h(`feature-sums`,c.sum,a.needSum),b=h(`feature-weight-sums`,c.weightSum,a.needWeightSum),x=h(`feature-means`,c.mean,a.needMean),S=h(`feature-minima`,c.minimum,a.needMinimum),w=h(`feature-maxima`,c.maximum,a.needMaximum),T=h(`feature-densities`,c.densities,a.needDensities),k=h(`feature-weighted-densities`,c.weightedDensities,a.needWeightedDensities),A;if(s.kind===`polygons`){A=c.pointFeatureRows??E(t,`${n}-point-feature-rows`,r.positions);let e=c.status?.overflow??y(t,`${n}-overflow`,`uint32`,1);p.push(...new te({id:`${n}-join`,spatialContext:ee(this.spatialContext),polygonsSpatialContext:r.featuresSpatialContext,points:{kind:`points`,positions:r.positions},polygons:{kind:`polygons`,positions:s.positions,featureOffsets:s.featureOffsets,polygonOffsets:s.polygonOffsets,ringOffsets:s.ringOffsets,sourceIds:s.sourceIds},candidateCapacity:s.candidateCapacity,leafCapacity:s.leafCapacity,boundaryRule:s.boundaryRule,output:{pointFeatureRows:A,polygonAssignmentCounts:g,candidateTruncated:c.candidateTruncated,status:{overflow:e,candidateOverflow:c.status?.candidateOverflow,uncertainCount:c.status?.uncertainCount}}}).getCommandNodes(t))}else{A=s.pointFeatureRows,g&&p.push(...new C({id:`${n}-count-aggregation`,keys:$(A),output:g}).getCommandNodes(t));for(let[e,r]of[[`overflow`,`overflow`],[`candidateOverflow`,`candidate-overflow`],[`uncertainCount`,`uncertain-count`],[`antimeridianUncertainCount`,`antimeridianUncertainCount`],[`poleUncertainCount`,`poleUncertainCount`]]){let i=c.status?.[e];if(!i)continue;let a=s.status?.[e];p.push(a?D(t,{id:`${n}-${r}`,operation:q,invocationCount:1,bindings:[{name:`inputStatus`,view:a,type:`u32`,access:`read`},{name:`outputStatus`,view:i,type:`u32`,access:`read_write`}],body:`outputStatus[outputStatusOffset] = inputStatus[inputStatusOffset];`}):O(t,{id:`${n}-${r}`,operation:q,view:i,type:`u32`,value:`0u`,componentCount:1}))}}let j,M,N;a.needValueStatistics&&l&&(j=E(t,`${n}-value-mask`,l),a.needSum&&(u||o===`sorted`)&&(M=B(t,`${n}-sum-contributions`,l)),a.needWeightSum&&o===`sorted`&&(N=B(t,`${n}-weight-contributions`,l)),p.push(...pe(t,{id:n,values:l,weights:u,valueMask:j,sumContributions:M,weightContributions:N})));let P=d;if(s.kind===`polygons`&&a.needGPUAreas&&(P=h(`feature-areas`,c.featureAreas,!0),p.push(me(t,{id:`${n}-area`,featureCount:i,positions:s.positions,featureOffsets:s.featureOffsets,polygonOffsets:s.polygonOffsets,ringOffsets:s.ringOffsets,areas:P}))),j&&l){_&&p.push(...new C({id:`${n}-value-count-aggregation`,keys:$(A),mask:$(j),output:_}).getCommandNodes(t));let e=[[`sum`,`sum`,u?M:l,o===`atomic`?v:void 0],[`weight-sum`,`sum`,u,o===`atomic`?b:void 0],[`minimum`,`min`,l,S],[`maximum`,`max`,l,w]],{maxBufferSize:r,maxStorageBufferBindingSize:i}=t.device.limits,a=Math.min(r,i);for(let[r,i,o,s]of e)o&&s&&p.push(...new C({id:`${n}-${r}-aggregation`,keys:$(A),values:$(o),mask:$(j),output:s,operation:i,maxReductionScratchBytes:i===`sum`?a:void 0}).getCommandNodes(t))}if(f&&p.push(...F(t,{id:n,operation:q,segmentCount:i,segmentKeys:A,sumContributions:M,weightContributions:N,sums:a.needSum?v:void 0,weightSums:a.needWeightSum?b:void 0})),a.needMean&&p.push(he(t,{id:`${n}-means`,featureCount:i,sums:v,valueCounts:u?void 0:_,weightSums:u?b:void 0,means:x})),a.needDensities&&p.push(ge(t,{id:`${n}-densities`,featureCount:i,counts:g,areas:P,densities:T})),a.needVariance&&j&&l){let e=l,r=u,o=j,s=A,d=e=>y(t,`${n}-${e}`,`float32`,this.pointCount),f=e=>y(t,`${n}-${e}`,`float32`,i),m=d(`first-linear-deviations`),h=f(`first-linear-deviation-sums`),g=f(`refined-mean-rows`),v=d(`deviations`),S=d(`linear-deviations`),w=a.needWeightSquareSum?d(`weight-squares`):void 0,T=f(`squared-deviation-sums`),E=f(`linear-deviation-sums`),D=w?f(`weight-square-sums`):void 0,O=w?f(`weight-denominators`):void 0,k=r?f(`minimum-weights`):void 0;r&&k&&p.push(...new C({id:`${n}-minimum-weight-aggregation`,keys:s,values:r,mask:o,output:k,operation:`min`}).getCommandNodes(t));let M=[{name:`deviation`,contributions:v,output:T},{name:`linear-deviation`,contributions:S,output:E}];p.push(G(t,{id:`${n}-first-deviation`,featureCount:i,values:e,weights:r,valueMask:o,pointFeatureRows:s,means:x,linearDeviations:m}),...F(t,{id:`${n}-mean-refinement`,operation:q,segmentCount:i,segmentKeys:s,reductions:[{name:`first-linear-deviation`,contributions:m,output:h}]}),ve(t,{id:`${n}-refined-means`,featureCount:i,means:x,linearDeviationSums:h,valueCounts:u?void 0:_,weightSums:u?b:void 0,refinedMeans:g}),G(t,{id:`${n}-deviation`,featureCount:i,values:e,weights:r,valueMask:o,pointFeatureRows:s,means:g,squaredDeviations:v,linearDeviations:S,weightSquares:w}),...r&&k&&w&&D&&O?be(t,{id:`${n}-variance`,featureCount:i,pointFeatureRows:s,reductions:[...M,{name:`weight-square`,contributions:w,output:D}],weights:r,valueMask:o,weightSums:b,weightSquareSums:D,minimumWeights:k,weightDenominators:O}):F(t,{id:`${n}-variance`,operation:q,segmentCount:i,segmentKeys:s,reductions:M}),ye(t,{id:`${n}-variances`,featureCount:i,valueCounts:_,squaredDeviationSums:T,linearDeviationSums:E,weightSums:w?b:void 0,weightDenominators:O,minimumWeights:k,variances:c.variance,standardDeviations:c.standardDeviation}))}if(a.needWeightedDensities&&p.push(W(t,{id:`${n}-weighted-densities`,featureCount:i,weightSums:b,areas:P,weightedDensities:k})),c.extent){let e={count:void 0,sum:v,mean:x,minimum:S,maximum:w,density:T};p.push(..._e(t,{id:n,featureCount:i,statistic:c.extentStatistic,counts:g,statisticView:e[c.extentStatistic],extent:c.extent}))}return p}};function Te(e,t){let{output:n,values:r,weights:a}=e,o=t.kind===`polygons`?n.pointFeatureRows:t.pointFeatureRows;return[t.kind===`polygons`?e.positions:void 0,r,a,o].some(e=>i(e))?`atomic`:`sorted`}function $(e){return i(e)?new w({...e,data:e.data}):e}export{we as t};