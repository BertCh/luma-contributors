import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-sort-DJW-ayr2.js";import{O as s,f as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,t as u}from"./wgsl-common-BKrfDSni.js";import{i as d,r as f,t as p}from"./pair-statistics-grid-CQCoViRy.js";import{n as m,r as h}from"./pair-histogram-BBoOYX8Q.js";import{r as g}from"./pair-statistics-parameters-DcwX4ITx.js";import{t as _}from"./rectangle-isotropic-weight-wgsl-C63KTtUP.js";import{t as v}from"./quadrat-index-wgsl-D8LsrEQM.js";function y(e){let t=a(e,[`coordinateSpace`,`metric`,`units`,`sphereRadius`,`ellipsoid`,`edgeModel`,`datum`,`gridFamily`,`gridResolution`,`frame`]);return r({...t,...t.frame?{frame:a(t.frame,[`id`,`kind`,`origin`,`crs`,`signature`,`unit`,`axisOrder`,`areaOfUse`,`anchor`,`precision`])}:{}})}function b(e){let t=a(e,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),n=t.axis;if(!n)return t;let r=a(n,[`kind`]).kind;if(r!==`regular`&&r!==`irregular`)return t;if(r===`irregular`)return Object.freeze({...t,axis:Object.freeze({kind:r})});let i=a(n,[`step`]).step;return Object.freeze({...t,axis:Object.freeze({kind:r,step:i&&typeof i==`object`?a(i,[`calendarUnit`,`interval`]):i})})}function x(e,t){return a(e,t)}function S(e){return Object.freeze([...e])}function C(e,t,n){let r=x(e,t);return Object.freeze({...r,gridSize:S(r.gridSize),spatialContext:r.spatialContext&&y(r.spatialContext),temporalContext:r.temporalContext&&b(r.temporalContext),output:a(r.output,n)})}var w=65536,T=`
const PI: f32 = 3.14159265358979;
const HALF_PI: f32 = 1.57079632679490;

${_}

fn getSpaceTimeSpatialWeight(left: f32, bottom: f32, right: f32, top: f32, d: f32) -> f32 {
  return getIsotropicWeight(left, bottom, right, top, d);
}

fn getSpaceTimeTemporalWeight(lag: f32, radius: f32) -> f32 {
  return select(2.0, 1.0, lag <= radius);
}
`,E=`
${v}
fn isSpaceTimeKClassIncluded(value: f32, maximum: f32, count: u32, limit: u32) -> bool {
  return !isQuadratProductBelow(getQuadratProduct(maximum, limit), getQuadratProduct(value, count));
}
fn getSpaceTimeKClass(value: f32, maximum: f32, count: u32) -> u32 {
  var lower = 0u;
  var upper = count - 1u;
  // count <= GPU_SPACE_TIME_K_MAXIMUM_CLASS_COUNT = 64, at most 6 comparisons.
  for (var step = 0u; step < 6u && lower < upper; step++) {
    let middle = lower + (upper - lower) / 2u;
    if (isSpaceTimeKClassIncluded(value, maximum, count, middle + 1u)) {
      upper = middle;
    } else {
      lower = middle + 1u;
    }
  }
  return lower;
}`,D=`
${E}
fn getSpaceTimeSplancsTemporalWeight(lag: f32, radius: f32) -> f32 {
  return select(1.0, 2.0, radius <= lag);
}

fn getSpaceTimeSplancsClass(value: f32, maximum: f32, count: u32) -> u32 {
  if (!(value < maximum)) {
    return count;
  }
  return getSpaceTimeKClass(value, maximum, count);
}
`,O=16;function k(e){return Math.min(f(e),c(e,O))}function A(e,t,n){s(e,`positions length`,n,k(t))}function j(e,t=new Float32Array(11)){let n=a(e,[`bounds`,`timeWindow`,`maximumDistance`,`maximumTimeLag`,`spatialBandwidth`,`temporalBandwidth`]);e={...n,bounds:[...n.bounds],timeWindow:[...n.timeWindow]};let r=`getGPUSpaceTimeKFunctionParameterValues`;if(t.length<11)throw Error(`${r} target must hold 11 elements`);let{bounds:i,timeWindow:o,maximumDistance:s,maximumTimeLag:c}=e;if(i.length!==4||!i.every(Number.isFinite))throw Error(`${r} bounds must be four finite numbers [minX, minY, maxX, maxY]`);if(!(i[0]<i[2]&&i[1]<i[3]))throw Error(`${r} bounds must have positive area`);if(o.length!==2||!o.every(Number.isFinite)||!(o[0]<o[1]))throw Error(`${r} timeWindow must be finite [start, end] with start < end`);for(let[e,t]of[[`maximumDistance`,s],[`maximumTimeLag`,c]])if(!Number.isFinite(t)||t<=0)throw Error(`${r} ${e} must be positive and finite`);let l=e.spatialBandwidth??0,u=e.temporalBandwidth??0;for(let[e,t]of[[`spatialBandwidth`,l],[`temporalBandwidth`,u]])if(!Number.isFinite(t)||t<0)throw Error(`${r} ${e} must be non-negative and finite`);return M(r,e,l,u),t.set([...i,s+l,s,c,...o,l,u]),t}function M(t,n,r,i){let[a,o,s,c]=n.bounds.map(Math.fround);if(![a,o,s,c].every(Number.isFinite))throw Error(`${t} bounds must be finite in float32 (magnitude below 3.4e38)`);if(!(a<s&&o<c))throw Error(`${t} bounds must keep positive area in float32, got [${n.bounds.join(`, `)}] which packs to [${[a,o,s,c].join(`, `)}]; recenter the coordinates on a local origin`);let[l,u]=n.timeWindow.map(Math.fround);if(!(Number.isFinite(l)&&Number.isFinite(u)&&l<u))throw Error(`${t} timeWindow must stay finite with start < end in float32, got [${n.timeWindow.join(`, `)}] which packs to [${l}, ${u}]; use times relative to a local origin`);for(let[n,r]of[[`bounds width`,s-a],[`bounds height`,c-o],[`timeWindow duration`,u-l]]){let i=Math.fround(r);e(t,Number.isFinite(i)&&i>=2**-126,`${n} must be positive and finite in float32 and normal (at least 2^-126), received ${i}; rescale coordinates or time units`)}let d=Math.fround(s-a),f=Math.fround(c-o),p=Math.fround(u-l),m=Math.fround(d*f),h=Math.fround(m*p);for(let[n,r]of[[`bounds area`,m],[`space-time volume`,h]])e(t,Number.isFinite(r)&&r>=2**-126,`${n} must be positive and finite in float32 and normal (at least 2^-126), received ${r}; rescale coordinates or time units`);g(t,`maximumDistance`,n.maximumDistance),g(t,`maximumTimeLag`,n.maximumTimeLag);for(let[e,n]of[[`spatialBandwidth`,r],[`temporalBandwidth`,i]])n>0&&g(t,e,n);g(t,`searchDistance (maximumDistance + spatialBandwidth)`,n.maximumDistance+r)}var N=4096,P=Math.log2(w);function F(e){let{distanceClassCount:t,timeClassCount:n}=e;return`
const DISTANCE_CLASS_COUNT: u32 = ${t}u;
const TIME_CLASS_COUNT: u32 = ${n}u;
const BINS: u32 = ${t*n}u;
const WEIGHT_SCALE: f32 = ${w}.0;
// PCF kernel products need their own extra 24 fixed-point bits. Positive terms below
// half a scaled unit are reported as incomplete, rather than silently rounded away.
const PAIR_CORRELATION_SCALE: f32 = 16777216.0;
const WEIGHT_CAP: f32 = 100.0;
const LARGE_UNIT: f32 = ${N}.0;
const EDGE_ISOTROPIC: bool = ${e.edgeCorrection===`isotropic`};
const INHOMOGENEOUS: bool = ${!!e.intensities};

// Fixed-point scale of the intensity-weighted K terms, from the
// float32 bits of the smallest included 1 / lambda'. Every such term is at least the square of
// that minimum (the edge weights are at least 1), so with the minimum in [2^e, 2^(e + 1)) the
// scale 2^(${P} - 2e) gives the smallest term 2^${P} to 2^${P+2} units: rounding to a unit costs
// at most 2^-${P+1} of a term (relative), within the supported exponent range. Larger terms take the
// large channel of accumulateScaled. A power of two keeps the scale and its reciprocal exact.
// The exponent is clamped to [-100, 100]; the row pass flags any required clamp as loss. No included row
// (the word still holds the bits of +infinity) keeps WEIGHT_SCALE.
fn getIntensityWeightScale(minimumInverseBits: u32) -> f32 {
  if (minimumInverseBits == 0u || minimumInverseBits >= 0x7f800000u) {
    return WEIGHT_SCALE;
  }
  let exponent = i32((minimumInverseBits >> 23u) & 0xffu) - 127;
  let scaleExponent = clamp(${P} - 2 * exponent, -100, 100);
  return bitcast<f32>(u32(scaleExponent + 127) << 23u);
}
`}function I(e,r){let{id:a,operation:s,positions:c,times:u,parameters:f,gridSize:g}=r,_=c.length,v=r.distanceClassCount,y=r.timeClassCount,b=v*y,x=g[0]*g[1],S=F(r),C=!!r.spatialK,w=!!r.temporalK,O=!!r.pairCorrelation,k=!!r.local,A=r.tieRule===`splancs`,j=A?`let splancsDistanceClass = getSpaceTimeSplancsClass(pairDistance, maximumDistance, DISTANCE_CLASS_COUNT);
            let splancsLagClass = getSpaceTimeSplancsClass(timeLag, maximumTimeLag, TIME_CLASS_COUNT);
            let distanceClass = min(splancsDistanceClass, DISTANCE_CLASS_COUNT - 1u);
            let lagClass = min(splancsLagClass, TIME_CLASS_COUNT - 1u);
            let inDistance = splancsDistanceClass < DISTANCE_CLASS_COUNT;
            let inLag = splancsLagClass < TIME_CLASS_COUNT;`:`let distanceClass = getSpaceTimeKClass(pairDistance, maximumDistance, DISTANCE_CLASS_COUNT);
            let lagClass = getSpaceTimeKClass(timeLag, maximumTimeLag, TIME_CLASS_COUNT);
            let inDistance = pairDistance <= maximumDistance;
            let inLag = timeLag <= maximumTimeLag;`,M=[],N=i(e,`${a}-effective-mask`,`uint32`,_);M.push(t(e,{id:`${a}-effective-mask`,operation:s,variant:`effective-mask-${r.mask?`mask`:`all`}-${r.intensities?`intensity`:`homogeneous`}`,bindings:[{name:`times`,view:u,type:`f32`,access:`read`},{name:`parameters`,view:f,type:`f32`,access:`read`},...r.mask?[{name:`mask`,view:r.mask,type:`u32`,access:`read`}]:[],...r.intensities?[{name:`intensities`,view:r.intensities,type:`f32`,access:`read`}]:[],{name:`effectiveMask`,view:N,type:`u32`,access:`read_write`}],invocationCount:_,declarations:p,body:`let timeStart = parameters[parametersOffset + 7u];
  let timeEnd = parameters[parametersOffset + 8u];
  let time = times[timesOffset + index];
  var keep = isFiniteValue(timeStart) && isFiniteValue(timeEnd) && timeStart < timeEnd &&
    isFiniteValue(time) && time >= timeStart && time <= timeEnd;
  ${r.mask?`keep = keep && mask[maskOffset + index] != 0u;`:``}
  ${r.intensities?`let intensity = intensities[intensitiesOffset + index];
  keep = keep && isFiniteValue(intensity) && intensity > 0.0;`:``}
  effectiveMask[effectiveMaskOffset + index] = select(0u, 1u, keep);`}));let I=d(e,{id:a,operation:s,positions:c,parameters:f,gridSize:g,mask:N});M.push(...I.nodes);let R=i(e,`${a}-row-table`,`float32`,4*_),z=r.intensities?i(e,`${a}-inverse-minimum`,`uint32`,2):void 0;z&&M.push(t(e,{id:`${a}-inverse-minimum-clear`,operation:s,variant:`inverse-minimum-clear`,bindings:[{name:`inverseMinimum`,view:z,type:`u32`,access:`read_write`}],invocationCount:2,body:`inverseMinimum[inverseMinimumOffset + index] = select(0u, 0x7f800000u, index == 0u);`})),M.push(t(e,{id:`${a}-row-table`,operation:s,variant:`row-table-${r.intensities?`intensity`:`homogeneous`}`,bindings:[{name:`times`,view:u,type:`f32`,access:`read`},{name:`parameters`,view:f,type:`f32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},...r.intensities&&z?[{name:`intensities`,view:r.intensities,type:`f32`,access:`read`},{name:`cellKeys`,view:I.cellKeys,type:`u32`,access:`read`},{name:`inverseMinimum`,view:z,type:`atomic<u32>`,access:`read_write`}]:[],{name:`rowTable`,view:R,type:`f32`,access:`read_write`}],invocationCount:_,declarations:`const CELL_COUNT: u32 = ${x}u;`,body:`let timeStart = parameters[parametersOffset + 7u];
  let timeEnd = parameters[parametersOffset + 8u];
  let time = times[timesOffset + index];
  ${r.intensities?`// lambda' = lambda / (n / (|W| |T|)), so 1 / lambda' = lambdaBar / lambda.
  let area = (parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u]);
  let lambdaBar = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]) / (area * (timeEnd - timeStart));
  let inverse = lambdaBar / intensities[intensitiesOffset + index];
  if (cellKeys[cellKeysOffset + index] < CELL_COUNT) {
    let bits = bitcast<u32>(inverse);
    let exponent = i32((bits >> 23u) & 0xffu) - 127;
    let requiredScale = ${P} - 2 * exponent;
    if (bits == 0u || bits >= 0x7f800000u || requiredScale < -100 || requiredScale > 100) {
      atomicOr(&inverseMinimum[inverseMinimumOffset + 1u], 1u);
    } else {
      atomicMin(&inverseMinimum[inverseMinimumOffset], bits);
    }
  }`:`let inverse = 1.0;`}
  rowTable[rowTableOffset + 4u * index] = time;
  rowTable[rowTableOffset + 4u * index + 1u] = inverse;
  rowTable[rowTableOffset + 4u * index + 2u] = min(time - timeStart, timeEnd - time);
  rowTable[rowTableOffset + 4u * index + 3u] = 0.0;`})),r.local&&M.push(t(e,{id:`${a}-local-fill`,operation:s,variant:`local-fill`,bindings:[{name:`local`,view:r.local,type:`f32`,access:`read_write`}],invocationCount:r.local.length,declarations:p,body:`local[localOffset + index] = getQuietNaN(index);`}));let B=b+(C?v:0),V=O?5:3,H=r.pairCorrelationKernel??`box`,U=e=>`
fn get${e}PairKernel(offset: f32, bandwidth: f32) -> f32 {
  // The normalised kernel times its bandwidth, so the accumulated term stays of order one.
  let scaled = offset / bandwidth;
  if (!(abs(scaled) <= 1.0)) { return 0.0; }
  return ${H===`box`?`0.5`:`0.75 * (1.0 - scaled * scaled)`};
}`,W=m(e,{id:`${a}-histogram`,operation:s,positions:c,parameters:f,gridSize:g,sortedRows:I.sortedRows,cellOffsets:I.cellOffsets,slotCount:B,channelCount:V,pairOrder:`ordered`,extraBindings:[{name:`rowTable`,view:R,type:`f32`,access:`read`},...z?[{name:`inverseMinimum`,view:z,type:`u32`,access:`read`}]:[],...r.local?[{name:`local`,view:r.local,type:`f32`,access:`read_write`}]:[]],declarations:`${S}
${T}${A?D:E}
const HAS_MARGINAL: bool = ${C};
const HAS_PAIR_CORRELATION: bool = ${O};
const HAS_LOCAL: bool = ${k};
${U(`Spatial`)}
${U(`Temporal`)}`,focusPrologue:`let focusBase = rowTableOffset + focus * 4u;
    let focusTime = rowTable[focusBase];
    let focusInverse = rowTable[focusBase + 1u];
    let focusRadius = rowTable[focusBase + 2u];
    let maximumDistance = readParameter(5u);
    let maximumTimeLag = readParameter(6u);
    let spatialBandwidth = readParameter(9u);
    let temporalBandwidth = readParameter(10u);
    let focusUsable = isFiniteValue(maximumDistance) && maximumDistance > 0.0 &&
      isFiniteValue(maximumTimeLag) && maximumTimeLag > 0.0;
    let left = x - lattice.minimumX;
    let bottom = y - lattice.minimumY;
    let right = lattice.maximumX - x;
    let top = lattice.maximumY - y;
    let intensityWeightScale = ${z?`getIntensityWeightScale(inverseMinimum[inverseMinimumOffset])`:`WEIGHT_SCALE`};
    var localBins: array<f32, ${k?b:1}>;`,pairAction:`if (!focusUsable) { continue; }
            let otherBase = rowTableOffset + neighbor * 4u;
            let timeLag = abs(rowTable[otherBase] - focusTime);
            let spatialWeight = select(1.0, getSpaceTimeSpatialWeight(left, bottom, right, top, pairDistance), EDGE_ISOTROPIC);
            let temporalWeight = select(1.0, ${A?`getSpaceTimeSplancsTemporalWeight`:`getSpaceTimeTemporalWeight`}(timeLag, focusRadius), EDGE_ISOTROPIC);
            let pairIntensity = focusInverse * rowTable[otherBase + 1u];
            ${j}
            if (HAS_MARGINAL && inDistance) {
              let marginalSlot = BINS + distanceClass;
              accumulate(marginalSlot, 0u, 1u);
              accumulateScaled(marginalSlot, 1u, 2u, spatialWeight * WEIGHT_SCALE);
            }
            if (inDistance && inLag) {
              let slot = distanceClass * TIME_CLASS_COUNT + lagClass;
              let weight = spatialWeight * temporalWeight * pairIntensity;
              accumulate(slot, 0u, 1u);
              accumulateScaled(slot, 1u, 2u, weight * intensityWeightScale);
              if (HAS_LOCAL) {
                localBins[slot] += weight;
              }
            }
            if (HAS_PAIR_CORRELATION && spatialBandwidth > 0.0 && temporalBandwidth > 0.0 &&
                pairDistance <= maximumDistance + spatialBandwidth &&
                timeLag <= maximumTimeLag + temporalBandwidth) {
              // Grid distance a has radius maximumDistance * (a + 1) / count.
              let firstDistance = max(i32(ceil((pairDistance - spatialBandwidth) / maximumDistance * f32(DISTANCE_CLASS_COUNT))) - 1, 0);
              let lastDistance = min(i32(floor((pairDistance + spatialBandwidth) / maximumDistance * f32(DISTANCE_CLASS_COUNT))) - 1, i32(DISTANCE_CLASS_COUNT) - 1);
              let firstLag = max(i32(ceil((timeLag - temporalBandwidth) / maximumTimeLag * f32(TIME_CLASS_COUNT))) - 1, 0);
              let lastLag = min(i32(floor((timeLag + temporalBandwidth) / maximumTimeLag * f32(TIME_CLASS_COUNT))) - 1, i32(TIME_CLASS_COUNT) - 1);
              let pairWeight = spatialWeight * temporalWeight * pairIntensity;
              for (var distanceIndex = firstDistance; distanceIndex <= lastDistance; distanceIndex++) {
                let spatialTerm = getSpatialPairKernel(maximumDistance * f32(distanceIndex + 1) / f32(DISTANCE_CLASS_COUNT) - pairDistance, spatialBandwidth);
                for (var lagIndex = firstLag; lagIndex <= lastLag; lagIndex++) {
                  let temporalTerm = getTemporalPairKernel(maximumTimeLag * f32(lagIndex + 1) / f32(TIME_CLASS_COUNT) - timeLag, temporalBandwidth);
                  let scaledCorrelation = (pairWeight * intensityWeightScale) * spatialTerm * temporalTerm * PAIR_CORRELATION_SCALE;
                  if (spatialTerm > 0.0 && temporalTerm > 0.0 && scaledCorrelation < 0.5) {
                    atomicStore(&accumulators[accumulatorsOffset + ACCUMULATOR_COUNT * 2u], 1u);
                  }
                  accumulateScaled(u32(distanceIndex) * TIME_CLASS_COUNT + u32(lagIndex), 3u, 4u, scaledCorrelation);
                }
              }
            }`,focusEpilogue:k?`if (HAS_LOCAL) {
      // 2D inclusive prefix of the local sums, in place.
      for (var distanceIndex = 0u; distanceIndex < DISTANCE_CLASS_COUNT; distanceIndex++) {
        for (var lagIndex = 0u; lagIndex < TIME_CLASS_COUNT; lagIndex++) {
          var value = localBins[distanceIndex * TIME_CLASS_COUNT + lagIndex];
          if (distanceIndex > 0u) { value += localBins[(distanceIndex - 1u) * TIME_CLASS_COUNT + lagIndex]; }
          if (lagIndex > 0u) { value += localBins[distanceIndex * TIME_CLASS_COUNT + lagIndex - 1u]; }
          if (distanceIndex > 0u && lagIndex > 0u) { value -= localBins[(distanceIndex - 1u) * TIME_CLASS_COUNT + lagIndex - 1u]; }
          localBins[distanceIndex * TIME_CLASS_COUNT + lagIndex] = value;
        }
      }
      // K_i = n * s * (sum over j), the scale s of the global estimate, so mean_i K_i = K.
      let includedCount = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
      let area = (lattice.maximumX - lattice.minimumX) * (lattice.maximumY - lattice.minimumY);
      let duration = readParameter(8u) - readParameter(7u);
      let scale = area * duration / select(includedCount * (includedCount - 1.0), includedCount * includedCount, INHOMOGENEOUS);
      for (var bin = 0u; bin < BINS; bin++) {
        local[localOffset + focus * BINS + bin] = includedCount * scale * localBins[bin];
      }
    }`:void 0});M.push(...W.nodes);let G;if(w){G=i(e,`${a}-temporal-accumulators`,`uint32`,2*y);let c=i(e,`${a}-time-keys`,`uint32`,_),d=i(e,`${a}-time-row-ids`,`uint32`,_),p=i(e,`${a}-sorted-time-keys`,`uint32`,_),m=i(e,`${a}-sorted-time-rows`,`uint32`,_);M.push(t(e,{id:`${a}-time-keys`,operation:s,variant:`time-keys`,bindings:[{name:`times`,view:u,type:`f32`,access:`read`},{name:`cellKeys`,view:I.cellKeys,type:`u32`,access:`read`},{name:`timeKeys`,view:c,type:`u32`,access:`read_write`},{name:`timeRowIds`,view:d,type:`u32`,access:`read_write`}],invocationCount:_,declarations:`${l}
const CELL_COUNT: u32 = ${x}u;`,body:`// Rows the pair index excluded sort last.
  let included = cellKeys[cellKeysOffset + index] < CELL_COUNT;
  timeKeys[timeKeysOffset + index] = select(0xffffffffu, getOrderedKey(times[timesOffset + index]), included);
  timeRowIds[timeRowIdsOffset + index] = index;`}),...new o({id:`${a}-time-sort`,keys:c,values:d,outputKeys:p,outputValues:m,keyBits:32}).getCommandNodes(e),n(e,{id:`${a}-temporal-clear`,operation:s,view:G,type:`u32`,value:`0u`}),L(e,{id:a,operation:s,sortedKeys:p,cellOffsets:I.cellOffsets,parameters:f,accumulators:G,timeClassCount:y,cellCount:x,edgeCorrection:r.edgeCorrection,tieRule:r.tieRule}))}let K=h(`accumulators`,V,``,B),q=[{name:`accumulators`,view:W.accumulators,type:`u32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:f,type:`f32`,access:`read`},{name:`k`,view:r.k,type:`f32`,access:`read_write`},...z?[{name:`inverseMinimum`,view:z,type:`u32`,access:`read`}]:[],...r.spatialK?[{name:`spatialK`,view:r.spatialK,type:`f32`,access:`read_write`}]:[],...G&&r.temporalK?[{name:`temporalAccumulators`,view:G,type:`u32`,access:`read`},{name:`temporalK`,view:r.temporalK,type:`f32`,access:`read_write`}]:[],...r.pairCounts?[{name:`pairCounts`,view:r.pairCounts,type:`u32`,access:`read_write`}]:[]],J=`let includedCount = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let area = (parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u]);
  let duration = parameters[parametersOffset + 8u] - parameters[parametersOffset + 7u];
  let usableFrame = includedCount >= 2.0 && isFiniteValue(area) && area > 0.0 &&
    isFiniteValue(duration) && duration > 0.0 &&
    parameters[parametersOffset + 5u] > 0.0 && parameters[parametersOffset + 6u] > 0.0;
  let inputLoss = ${z?`inverseMinimum[inverseMinimumOffset + 1u] != 0u`:`false`};
  let defined = usableFrame && !inputLoss && !readPairOverflow();
  let pairNormalizer = select(includedCount * (includedCount - 1.0), includedCount * includedCount, INHOMOGENEOUS);`,Y=`let intensityWeightScale = ${z?`getIntensityWeightScale(inverseMinimum[inverseMinimumOffset])`:`WEIGHT_SCALE`};`;return M.push(t(e,{id:`${a}-finish`,operation:s,variant:`finish-${r.edgeCorrection}-${!!r.intensities}-${C}-${w}-${!!r.pairCounts}-${O}`,bindings:q,invocationCount:b,declarations:`${p}
${S}
const CELL_COUNT: u32 = ${x}u;
const HAS_MARGINAL: bool = ${C};
${K}`,body:`${J}
  ${Y}
  let distanceIndex = index / TIME_CLASS_COUNT;
  let lagIndex = index % TIME_CLASS_COUNT;
  var sum = 0.0;
  for (var firstIndex = 0u; firstIndex <= distanceIndex; firstIndex++) {
    for (var secondIndex = 0u; secondIndex <= lagIndex; secondIndex++) {
      let slot = firstIndex * TIME_CLASS_COUNT + secondIndex;
      sum += readPairAccumulator(slot, 1u) + readPairAccumulator(slot, 2u) * LARGE_UNIT;
    }
  }
  k[kOffset + index] = select(getQuietNaN(index), area * duration / pairNormalizer * sum / intensityWeightScale, defined);
  ${r.spatialK?`if (index < DISTANCE_CLASS_COUNT) {
    var spatialSum = 0.0;
    for (var firstIndex = 0u; firstIndex <= index; firstIndex++) {
      spatialSum += readPairAccumulator(BINS + firstIndex, 1u) + readPairAccumulator(BINS + firstIndex, 2u) * LARGE_UNIT;
    }
    spatialK[spatialKOffset + index] = select(getQuietNaN(index), area / pairNormalizer * spatialSum / WEIGHT_SCALE, defined);
  }`:``}
  ${G&&r.temporalK?`if (index < TIME_CLASS_COUNT) {
    let word = index * 2u;
    let temporalSum = f32(temporalAccumulators[temporalAccumulatorsOffset + word + 1u]) * 4294967296.0 + f32(temporalAccumulators[temporalAccumulatorsOffset + word]);
    temporalK[temporalKOffset + index] = select(getQuietNaN(index), duration / pairNormalizer * temporalSum, defined);
  }`:``}
  ${r.pairCounts?`pairCounts[pairCountsOffset + index] = readPairCount(index, 0u);`:``}`})),r.d&&r.spatialK&&r.temporalK&&M.push(t(e,{id:`${a}-d`,operation:s,variant:`diggle-d`,bindings:[{name:`k`,view:r.k,type:`f32`,access:`read`},{name:`spatialK`,view:r.spatialK,type:`f32`,access:`read`},{name:`temporalK`,view:r.temporalK,type:`f32`,access:`read`},{name:`d`,view:r.d,type:`f32`,access:`read_write`}],invocationCount:b,body:`d[dOffset + index] = k[kOffset + index] -
    spatialK[spatialKOffset + index / ${y}u] * temporalK[temporalKOffset + index % ${y}u];`})),r.pairCorrelation&&M.push(t(e,{id:`${a}-pair-correlation`,operation:s,variant:`pair-correlation`,bindings:[{name:`accumulators`,view:W.accumulators,type:`u32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:f,type:`f32`,access:`read`},{name:`pairCorrelation`,view:r.pairCorrelation,type:`f32`,access:`read_write`},...z?[{name:`inverseMinimum`,view:z,type:`u32`,access:`read`}]:[]],invocationCount:b,declarations:`${p}
${S}
const CELL_COUNT: u32 = ${x}u;
${K}`,body:`${J}
  ${Y}
  let spatialBandwidth = parameters[parametersOffset + 9u];
  let temporalBandwidth = parameters[parametersOffset + 10u];
  let distanceIndex = index / TIME_CLASS_COUNT;
  let radius = parameters[parametersOffset + 5u] * f32(distanceIndex + 1u) / f32(DISTANCE_CLASS_COUNT);
  let sum = readPairAccumulator(index, 3u) + readPairAccumulator(index, 4u) * LARGE_UNIT;
  // g = s / (4 pi u) * sum ks kt w / (lambda lambda'), with the kernels' bandwidths undone.
  let value = area * duration / pairNormalizer * (sum / PAIR_CORRELATION_SCALE) / intensityWeightScale / (4.0 * 3.14159265358979 * radius * spatialBandwidth * temporalBandwidth);
  pairCorrelation[pairCorrelationOffset + index] = select(getQuietNaN(index), value, defined && spatialBandwidth > 0.0 && temporalBandwidth > 0.0);`})),r.status&&M.push(t(e,{id:`${a}-status`,operation:s,variant:`status`,bindings:[{name:`accumulators`,view:W.accumulators,type:`u32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:f,type:`f32`,access:`read`},{name:`status`,view:r.status,type:`u32`,access:`read_write`},...z?[{name:`inverseMinimum`,view:z,type:`u32`,access:`read`}]:[]],invocationCount:1,declarations:`${p}
${S}
const CELL_COUNT: u32 = ${x}u;
${K}`,body:`${J}
  // 0 valid, 1 undefined (fewer than two included rows or an invalid window or maximum),
  // 3 the exact integer accumulation overflowed.
  status[statusOffset] = select(select(0u, 3u, readPairOverflow() || inputLoss), 1u, !usableFrame);`})),r.local&&M.push(t(e,{id:`${a}-local-loss`,operation:s,variant:`local-loss`,bindings:[{name:`accumulators`,view:W.accumulators,type:`u32`,access:`read`},...z?[{name:`inverseMinimum`,view:z,type:`u32`,access:`read`}]:[],{name:`local`,view:r.local,type:`f32`,access:`read_write`}],invocationCount:r.local.length,declarations:`${p}\n${K}`,body:`if (readPairOverflow() || ${z?`inverseMinimum[inverseMinimumOffset + 1u] != 0u`:`false`}) { local[localOffset + index] = getQuietNaN(index); }`})),{nodes:M,inputs:I,rowTable:R,effectiveMask:N}}function L(e,n){let r=n.timeClassCount,i=n.tieRule===`splancs`;return t(e,{id:`${n.id}-temporal-marginal`,operation:n.operation,variant:`temporal-marginal-${n.edgeCorrection}${i?`-splancs`:``}`,bindings:[{name:`sortedKeys`,view:n.sortedKeys,type:`u32`,access:`read`},{name:`cellOffsets`,view:n.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`accumulators`,view:n.accumulators,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.sortedKeys.length,workgroupSize:64,guardIndex:!1,declarations:`${u}
${E}
const CELL_COUNT: u32 = ${n.cellCount}u;
const TIME_CLASS_COUNT: u32 = ${r}u;
const EDGE_ISOTROPIC: bool = ${n.edgeCorrection===`isotropic`};
// One workgroup holds 64 rows, each adding at most 2 n < 2^25 to a class, so a u32 never wraps.
var<workgroup> localCounts: array<atomic<u32>, ${r}>;

fn isInside(lag: f32, limit: f32, radius: f32, useRadius: bool, maximumTimeLag: f32) -> bool {
  return ${i?`isSpaceTimeKClassIncluded(lag, maximumTimeLag, TIME_CLASS_COUNT, u32(limit)) && lag < maximumTimeLag && (!useRadius || lag < radius)`:`isSpaceTimeKClassIncluded(lag, maximumTimeLag, TIME_CLASS_COUNT, u32(limit)) && (!useRadius || lag <= radius)`};
}

// Number of sorted partners j != i inside the lag, for the event at the given time whose first
// equal key is at index first.
fn countPartners(time: f32, first: u32, count: u32, limit: f32, radius: f32, useRadius: bool, maximumTimeLag: f32) -> u32 {${i?`
  // No lag is below a radius of zero, not even the event's own lag 0, which the count relies on.
  if (useRadius && !(radius > 0.0)) {
    return 0u;
  }`:``}
  // Partners at or after the event: the first index failing the test.
  var low = first;
  var high = count;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (isInside(decodeOrderedKey(sortedKeys[sortedKeysOffset + middle]) - time, limit, radius, useRadius, maximumTimeLag)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let after = low - first;
  // Partners before the event: the first index passing the test.
  low = 0u;
  high = first;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (isInside(time - decodeOrderedKey(sortedKeys[sortedKeysOffset + middle]), limit, radius, useRadius, maximumTimeLag)) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  // The event itself is among the partners at or after it.
  return after + (first - low) - 1u;
}`,body:`for (var word = localInvocationIndex; word < TIME_CLASS_COUNT; word += 64u) {
    atomicStore(&localCounts[word], 0u);
  }
  workgroupBarrier();
  let includedCount = cellOffsets[cellOffsetsOffset + CELL_COUNT];
  let maximumTimeLag = parameters[parametersOffset + 6u];
  if (index < includedCount && maximumTimeLag > 0.0) {
    let key = sortedKeys[sortedKeysOffset + index];
    let time = decodeOrderedKey(key);
    let radius = min(time - parameters[parametersOffset + 7u], parameters[parametersOffset + 8u] - time);
    // First index holding this key.
    var first = 0u;
    var end = index;
    while (first < end) {
      let middle = first + (end - first) / 2u;
      if (sortedKeys[sortedKeysOffset + middle] < key) {
        first = middle + 1u;
      } else {
        end = middle;
      }
    }
    for (var timeClass = 0u; timeClass < TIME_CLASS_COUNT; timeClass++) {
      let limit = f32(timeClass + 1u);
      var weighted = countPartners(time, first, includedCount, limit, radius, false, maximumTimeLag);
      if (EDGE_ISOTROPIC) {
        weighted = 2u * weighted - countPartners(time, first, includedCount, limit, radius, true, maximumTimeLag);
      }
      atomicAdd(&localCounts[timeClass], weighted);
    }
  }
  workgroupBarrier();
  for (var word = localInvocationIndex; word < TIME_CLASS_COUNT; word += 64u) {
    let low = atomicLoad(&localCounts[word]);
    if (low != 0u) {
      // Cumulative in the class index: the per-class counts already are, so add them as they are.
      let previous = atomicAdd(&accumulators[accumulatorsOffset + word * 2u], low);
      if (previous > 0xffffffffu - low) {
        atomicAdd(&accumulators[accumulatorsOffset + word * 2u + 1u], 1u);
      }
    }
  }`})}export{D as a,T as i,j as n,w as o,A as r,C as s,I as t};