import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./kernel-shape-name-CzYojROk.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{t as i}from"./gpu-sort-DJW-ayr2.js";import{t as a}from"./gpu-grid-coordinate-DwQPYH7E.js";import{D as o,O as s,_ as c,f as l,j as u,s as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as g,s as _}from"./spatial-context-DmS4L1rK.js";import{a as v,p as ee}from"./wgsl-common-BKrfDSni.js";import{a as y}from"./raster-grid-metadata-DO6MhI3g.js";import{a as b,i as x,o as S,s as C}from"./gpu-kernel-density-CBhlZnww.js";import{t as w}from"./grid-cell-row-order-DEK5hPiD.js";import{n as T}from"./point-neighbor-grid-index-VRPoS6gn.js";import{i as E}from"./space-time-bands-Ceg6uaWs.js";import{t as D}from"./density-normal-interval-wgsl-CBqqoHq3.js";import{C as O,S as k,b as A,g as j,h as M,v as N,x as P,y as F}from"./density-scratch-Bu1OVb2w.js";var I=new DataView(new ArrayBuffer(4));function L(e){return I.setFloat32(0,e,!0),I.getUint32(0,!0)}function R(e){let t=L(e),n=t>>>23&255,r=BigInt(t&8388607|(n?8388608:0));return{significand:t>>>31?-r:r,exponent:n?n-150:-149}}function z(e,t){let n=R(e),r=R(t),i=Math.min(n.exponent,r.exponent),a=n.significand<<BigInt(n.exponent-i),o=r.significand<<BigInt(r.exponent-i);return e=>{let t=a+BigInt(Math.fround(e))*o;if(t===0n)return 0;let n=t<0n?-1:1,r=t<0n?-t:t,s=r.toString(2).length,c=Math.max(s-24,-149-i),l;if(c>0){l=r>>BigInt(c);let e=r-(l<<BigInt(c)),t=1n<<BigInt(c-1);(e>t||e===t&&(l&1n)!=0n)&&l++}else l=r<<BigInt(-c);return Math.fround(n*Number(l)*2**(i+c))}}function B(e){let t=L(e);return t>>>31?2147483648-(t&2147483647):2147483648+t}function V(e){let t=L(e)>>>23&255;return 2**(t?t-150:-149)}function H(e,t,n){let r=Math.min(n-1,2**24),i=(n,r)=>{if(r<=n)return;let a=e(n),o=e(r);if(!Number.isFinite(o)){let t=n+1,i=r;for(;t<i;){let n=Math.floor((t+i)/2);Number.isFinite(e(n))?t=n+1:i=n}return t}let s=Math.max(V(a),V(o));if(t>s)return;let c=L(a),l=L(o);if((c&4286578688)==(l&4286578688)){if(t===s){for(let t=n+1;t<=Math.min(r,n+2);t++)if(!(e(t)>e(t-1)))return t;return}let i=B(a);if(B(o)-i===r-n)return;let c=n+1,l=r;for(;c<l;){let t=Math.floor((c+l)/2);B(e(t))-i<t-n?l=t:c=t+1}return c}if(r===n+1)return o>a?void 0:r;let u=Math.floor((n+r)/2);return i(n,u)??i(u,r)};return i(0,r)??(n-1>2**24?2**24+1:void 0)}function U(t,n,r,i=new Float32Array(14)){let a=`getGPUSpaceTimeKernelDensityParameterValues`;e(a,i.length>=14,`target must hold 14 elements; received ${i.length}`),e(a,t.window!==`study-window`,`window does not support a polygon study window`);let o=Math.fround(t.temporalBandwidth),s=Math.fround(t.firstSliceTime),l=Math.fround(t.sliceInterval);e(a,Number.isFinite(o)&&o>0,`temporalBandwidth must be positive and finite in float32; received ${t.temporalBandwidth} encoded as ${o}`),e(a,Number.isFinite(s),`firstSliceTime must be finite in float32; received ${t.firstSliceTime}`),e(a,Number.isFinite(l)&&l>0,`sliceInterval must be positive and finite in float32; received ${t.sliceInterval}`),c(a,`sliceCount`,r,1,2**53-1);let u=z(s,l),d=H(u,l,r);d!==void 0&&e(a,!1,`slice ${d} time must advance in float32; received ${u(d-1)}, ${u(d)} from firstSliceTime ${s} and sliceInterval ${l}; move the time origin closer to the observations`);let f=u(r-1),p=t.timeWindow?Array.from(t.timeWindow,Math.fround):[s,f],m=t.timeWindow===void 0&&r===1;return e(a,p.length===2&&p.every(Number.isFinite)&&(p[0]<p[1]||m),`timeWindow must be finite [start, end] with start < end in float32; received ${t.timeWindow} encoded as ${p}; move the time origin closer to the observations`),x(t,n,i),i.set([o,s,l,p[0],p[1]],9),i}function W(e){if(e===`gaussian`){let e=h(1/Math.sqrt(2*Math.PI));return`
fn getTemporalKernelValue(offset: f32, bandwidth: f32) -> f32 {
  let s = offset / bandwidth;
  let t = s * s;
  if (!(t < ${h(25)})) { return 0.0; }
  return ${e} * exp(-0.5 * t) / bandwidth;
}`}return`
fn getTemporalKernelValue(offset: f32, bandwidth: f32) -> f32 {
  let s = offset / bandwidth;
  let t = s * s;
  if (!(t < 1.0)) { return 0.0; }
  let complement = 1.0 - t;
  return ${h(e===`epanechnikov`?.75:.9375)} * ${e===`epanechnikov`?`complement`:`complement * complement`} / bandwidth;
}`}function G(e,t){return e===`gaussian`?`
${t?D:``}
fn getTemporalWindowMass(time: f32, windowStart: f32, windowEnd: f32, bandwidth: f32) -> f32 {
  return getDensityNormalIntervalMassWithWidth((windowStart - time) / bandwidth, (windowEnd - time) / bandwidth, (windowEnd - windowStart) / bandwidth);
}`:`
fn getTemporalCompactTail(value: f32) -> f32 {
  let remaining = max(0.0, 1.0 - min(1.0, value));
  return ${e===`epanechnikov`?`0.25 * remaining * remaining * (3.0 - remaining)`:`0.0625 * remaining * remaining * remaining * (20.0 - 15.0 * remaining + 3.0 * remaining * remaining)`};
}
fn getTemporalWindowMass(time: f32, windowStart: f32, windowEnd: f32, bandwidth: f32) -> f32 {
  let low = (windowStart - time) / bandwidth;
  let high = (windowEnd - time) / bandwidth;
  if (low >= -0.5 && high <= 0.5) {
    let width = (windowEnd - windowStart) / bandwidth;
    let midpoint = low + 0.5 * width;
    let squared = midpoint * midpoint;
    ${e===`epanechnikov`?`return 0.75 * width * (1.0 - squared - width * width / 12.0);`:`return 0.9375 * width * ((1.0 - squared) * (1.0 - squared) + (6.0 * squared - 2.0) * width * width / 12.0 + width * width * width * width / 80.0);`}
  }
  if (low >= 0.0) { return getTemporalCompactTail(low) - getTemporalCompactTail(high); }
  if (high <= 0.0) { return getTemporalCompactTail(-high) - getTemporalCompactTail(-low); }
  return 1.0 - getTemporalCompactTail(-low) - getTemporalCompactTail(high);
}`}var K=`GPUSpaceTimeKernelDensity`,q=Object.freeze({..._,measure:`area`}),J=4294967295,Y=[`grid`,`id`,`indexBounds`,`indexGridSize`,`normalization`,`output`,`parameters`,`positions`,`sliceCount`,`spatialContext`,`spatialEdgeCorrection`,`spatialKernel`,`temporalContext`,`temporalEdgeCorrection`,`temporalKernel`,`times`,`weights`],X=[`values`,`weightSum`,`status`],Z=[`invalidCount`],Q=class{id;props;spatialContext;temporalContext;spatialKernel;temporalKernel;spatialEdgeCorrection;temporalEdgeCorrection;normalization;voxelCount;constructor(n){let r=O(n,Y,X,Z);this.id=r.id??`space-time-kernel-density`,this.props=r;let{id:i}=this;this.spatialContext=g(i,r.spatialContext,q),this.temporalContext=E(i,r.temporalContext);for(let[t,n]of[[`spatialKernel`,r.spatialKernel??`gaussian`],[`temporalKernel`,r.temporalKernel??`gaussian`]])e(i,[`gaussian`,`quartic`,`epanechnikov`,`bisquare`].includes(n),`${t} received ${String(n)}; expected one of gaussian, quartic, epanechnikov, bisquare`);this.spatialKernel=t(i,r.spatialKernel??`gaussian`,[`gaussian`,`quartic`,`epanechnikov`]),this.temporalKernel=t(i,r.temporalKernel??`gaussian`,[`gaussian`,`quartic`,`epanechnikov`]),this.spatialEdgeCorrection=r.spatialEdgeCorrection??`uniform`,this.temporalEdgeCorrection=r.temporalEdgeCorrection??`uniform`,this.normalization=r.normalization??`intensity`,e(i,[`none`,`uniform`].includes(this.spatialEdgeCorrection)&&[`none`,`uniform`].includes(this.temporalEdgeCorrection),`edge corrections must be 'none' or 'uniform'`),e(i,[`intensity`,`probability`].includes(this.normalization),`normalization must be intensity or probability`);let a=y(i,r.grid);e(i,r.grid.affine[1]===0&&r.grid.affine[3]===0,`needs an axis-aligned grid`),c(i,`sliceCount`,r.sliceCount,1,M),this.voxelCount=a*r.sliceCount;for(let[e,t]of[[`indexGridSize[0]`,r.indexGridSize[0]],[`indexGridSize[1]`,r.indexGridSize[1]]])c(i,e,t,1,M);for(let[e,t]of r.indexBounds.entries())p(i,`indexBounds[${e}]`,t);let[o,s,l,d]=r.indexBounds;e(i,r.indexBounds.length===4&&r.indexBounds.every(Number.isFinite)&&o<=l&&s<=d,`indexBounds must be finite and ordered`),u(r.positions,[`float32x2`],`${i} positions`),u(r.times,[`float32`],`${i} times`),c(i,`positions length`,r.positions.length,1,j),e(i,r.times.length===r.positions.length,`times length must equal positions length`),r.weights&&(u(r.weights,[`float32`],`${i} weights`),e(i,r.weights.length===r.positions.length,`weights length must equal positions length`)),u(r.parameters,[`float32`],`${i} parameters`),e(i,r.parameters.length>=14,`parameters must hold 14 float32 values`);let{output:m}=r;u(m.values,[`float32`],`${i} output.values`),e(i,m.values.length>=this.voxelCount,`output.values must hold grid.width * grid.height * sliceCount rows`);for(let[t,n,r]of[[`output.weightSum`,m.weightSum,`float32`],[`output.status.invalidCount`,m.status?.invalidCount,`uint32`]])n&&(u(n,[r],`${i} ${t}`),e(i,n.length===1,`${t} must contain exactly one row`));let h=[m.values,m.weightSum,m.status?.invalidCount].filter(e=>e!==void 0);k(i,{values:m.values,weightSum:m.weightSum,invalidCount:m.status?.invalidCount}),f(i,h,[r.positions,r.times,r.weights,r.parameters])}getCommandNodes(e){$(e,this);let{id:t,props:o,spatialKernel:s,temporalKernel:c,normalization:l}=this,{grid:u,indexBounds:d,indexGridSize:f,sliceCount:p}=o,g=N(e,t,K,{values:o.output.values,weightSum:o.output.weightSum,invalidCount:o.output.status?.invalidCount},{values:this.voxelCount}),_={...g.views,status:{invalidCount:g.views.invalidCount}},y=o.positions.length,{width:x,height:E}=u,D=this.spatialEdgeCorrection===`uniform`,O=this.temporalEdgeCorrection===`uniform`,k=`const DOMAIN_MIN: vec2f = vec2f(${h(d[0])}, ${h(d[1])});
const DOMAIN_MAX: vec2f = vec2f(${h(d[2])}, ${h(d[3])});`,A=(r,i)=>n(e,`${t}-${r}`,`uint32`,Math.max(i,1)),j=(r,i)=>n(e,`${t}-${r}`,`float32`,Math.max(i,1)),M=[],P=A(`keys`,y),F=A(`row-ids`,y),I=j(`included-weights`,y),L=_.status?.invalidCount?A(`excluded`,y):void 0;M.push(m(e,{id:`${t}-row-keys`,operation:K,variant:`row-keys-${this.spatialEdgeCorrection}-${this.temporalEdgeCorrection}`,bindings:[{name:`positions`,view:o.positions,type:`f32`,access:`read`},{name:`times`,view:o.times,type:`f32`,access:`read`},...o.weights?[{name:`inputWeights`,view:o.weights,type:`f32`,access:`read`}]:[],{name:`params`,view:o.parameters,type:`f32`,access:`read`},{name:`keys`,view:P,type:`u32`,access:`read_write`},{name:`rowIds`,view:F,type:`u32`,access:`read_write`},{name:`includedWeights`,view:I,type:`f32`,access:`read_write`},...L?[{name:`excluded`,view:L,type:`u32`,access:`read_write`}]:[]],invocationCount:y,declarations:`${k}
${ee}
${v}`,body:`let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let time = times[timesOffset + index];
  let weight = ${o.weights?`inputWeights[inputWeightsOffset + index]`:`1.0`};
  var included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(position >= DOMAIN_MIN) && all(position <= DOMAIN_MAX) &&
    isFiniteValue(time) && isFiniteValue(weight) && weight >= 0.0;
  ${D?`let relative = position - gridStart;
  included = included && all(relative >= windowMin) && all(relative <= windowMax);`:``}
  ${O?`included = included && time >= params[paramsOffset + 12u] && time <= params[paramsOffset + 13u];`:``}
  keys[keysOffset + index] = select(${J}u, getOrderedKey(time), included);
  rowIds[rowIdsOffset + index] = index;
  includedWeights[includedWeightsOffset + index] = select(0.0, weight, included);
  ${L?`excluded[excludedOffset + index] = select(1u, 0u, included);`:``}`}));let R=A(`sorted-keys`,y),z=A(`time-order`,y);M.push(...new i({id:`${t}-time-sort`,keys:P,values:F,outputKeys:R,outputValues:z,keyBits:32}).getCommandNodes(e));let B=n(e,`${t}-sorted-positions`,`float32x2`,y);M.push(m(e,{id:`${t}-sorted-positions`,operation:K,variant:`sorted-positions`,bindings:[{name:`positions`,view:o.positions,type:`f32`,access:`read`},{name:`timeOrder`,view:z,type:`u32`,access:`read`},{name:`sortedKeys`,view:R,type:`u32`,access:`read`},{name:`sortedPositions`,view:B,type:`f32`,access:`read_write`}],invocationCount:y,declarations:`fn getNaNBits() -> f32 { var bits = 0x7fc00000u; return bitcast<f32>(bits); }`,body:`let row = timeOrder[timeOrderOffset + index];
  let kept = sortedKeys[sortedKeysOffset + index] != ${J}u;
  let nan = getNaNBits();
  sortedPositions[sortedPositionsOffset + 2u * index] = select(nan, positions[positionsOffset + 2u * row], kept);
  sortedPositions[sortedPositionsOffset + 2u * index + 1u] = select(nan, positions[positionsOffset + 2u * row + 1u], kept);`}));let V=T(e,{id:t,indexId:`${t}-index`,positions:B,gridSize:f,bounds:d,rowCount:y}),{cellOffsets:H,sortedRows:U,gridCount:q}=V;M.push(...V.nodes);let Y=w(e,{id:`${t}-cell-row-order`,operation:K,cellOffsets:H,objectIds:U,indexCount:q,rowCount:y});M.push(...Y.nodes);let X=j(`slot-points`,4*y);M.push(m(e,{id:`${t}-slot-points`,operation:K,variant:`slot-points`,bindings:[{name:`positions`,view:o.positions,type:`f32`,access:`read`},{name:`times`,view:o.times,type:`f32`,access:`read`},{name:`includedWeights`,view:I,type:`f32`,access:`read`},{name:`timeOrder`,view:z,type:`u32`,access:`read`},{name:`sortedRows`,view:Y.sortedRows,type:`u32`,access:`read`},{name:`params`,view:o.parameters,type:`f32`,access:`read`},{name:`slotPoints`,view:X,type:`f32`,access:`read_write`}],invocationCount:y,body:`let row = timeOrder[timeOrderOffset + sortedRows[sortedRowsOffset + index]];
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let position = vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
  let relative = position - gridStart;
  slotPoints[slotPointsOffset + 4u * index] = relative.x;
  slotPoints[slotPointsOffset + 4u * index + 1u] = relative.y;
  slotPoints[slotPointsOffset + 4u * index + 2u] = times[timesOffset + row];
  slotPoints[slotPointsOffset + 4u * index + 3u] = includedWeights[includedWeightsOffset + row];`}));let Z=l===`probability`||_.weightSum?_.weightSum??j(`weight-sum-scratch`,1):void 0;Z&&M.push(...new r({id:`${t}-weight-sum`,input:I,output:Z,operation:`sum`}).getCommandNodes(e)),L&&_.status?.invalidCount&&M.push(...new r({id:`${t}-invalid-count`,input:L,output:_.status.invalidCount,operation:`sum`}).getCommandNodes(e));let Q=s===`gaussian`?5:1,te=c===`gaussian`?5:1,ne=!(D&&s===`gaussian`);return M.push(m(e,{id:`${t}-gather`,operation:K,variant:`gather-${s}-${c}-${this.spatialEdgeCorrection}-${this.temporalEdgeCorrection}-${l}`,bindings:[{name:`slotPoints`,view:X,type:`f32`,access:`read`},{name:`cellOffsets`,view:H,type:`u32`,access:`read`},{name:`params`,view:o.parameters,type:`f32`,access:`read`},...l===`probability`&&Z?[{name:`weightSum`,view:Z,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:_.values,type:`f32`,access:`read_write`}],invocationCount:this.voxelCount,workgroupSize:64,declarations:`const WIDTH: u32 = ${x}u;
const HEIGHT: u32 = ${E}u;
const SLICES: u32 = ${p}u;
const INDEX_WIDTH: u32 = ${f[0]}u;
const INDEX_HEIGHT: u32 = ${f[1]}u;
const SPATIAL_FACTOR: f32 = ${h(Q)};
const TEMPORAL_FACTOR: f32 = ${h(te)};
${k}
${C}${a}
${b(s)}
${W(c)}
${D?S(s):``}
${O?G(c,ne):``}`,body:`let slice = index % SLICES;
  let cell = index / SLICES;
  let column = cell % WIDTH;
  let rasterRow = cell / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let bandwidth = params[paramsOffset + 4u];
  let temporalBandwidth = params[paramsOffset + 9u];
  let sliceTime = fma(f32(slice), params[paramsOffset + 11u], params[paramsOffset + 10u]);
  let windowMin = vec2f(params[paramsOffset + 5u], params[paramsOffset + 6u]) - gridStart;
  let windowMax = vec2f(params[paramsOffset + 7u], params[paramsOffset + 8u]) - gridStart;
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let radius = SPATIAL_FACTOR * bandwidth;
  let supportSquared = radius * radius;
  let temporalRadius = TEMPORAL_FACTOR * temporalBandwidth;
  let queryMin = center - vec2f(radius);
  let queryMax = center + vec2f(radius);
  var valid = isFiniteValue(center.x) && isFiniteValue(center.y) &&
    isFiniteValue(bandwidth) && bandwidth > 0.0 && isFiniteValue(radius) &&
    isFiniteValue(temporalBandwidth) && temporalBandwidth > 0.0 && isFiniteValue(temporalRadius) &&
    isFiniteValue(sliceTime) && all(gridEnd != gridStart);
  var total = 0.0;
  if (valid && all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX)) {
    let clampedMin = max(queryMin, DOMAIN_MIN);
    let clampedMax = min(queryMax, DOMAIN_MAX);
    // Widen by one index cell per side to absorb f32 rounding in the binning pass; the exact
    // distance test rejects the extra candidates.
    var columnLow = getCoordinate(clampedMin.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH);
    var rowLow = getCoordinate(clampedMin.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT);
    columnLow = columnLow - min(columnLow, 1u);
    rowLow = rowLow - min(rowLow, 1u);
    let columnHigh = min(getCoordinate(clampedMax.x, DOMAIN_MIN.x, DOMAIN_MAX.x, INDEX_WIDTH) + 1u, INDEX_WIDTH - 1u);
    let rowHigh = min(getCoordinate(clampedMax.y, DOMAIN_MIN.y, DOMAIN_MAX.y, INDEX_HEIGHT) + 1u, INDEX_HEIGHT - 1u);
    let timeLow = sliceTime - temporalRadius;
    let timeHigh = sliceTime + temporalRadius;
    for (var indexRow = rowLow; indexRow <= rowHigh; indexRow++) {
      for (var indexColumn = columnLow; indexColumn <= columnHigh; indexColumn++) {
        let indexCell = indexRow * INDEX_WIDTH + indexColumn;
        let end = cellOffsets[cellOffsetsOffset + indexCell + 1u];
        // First slot of the run whose time is at or after timeLow.
        var low = cellOffsets[cellOffsetsOffset + indexCell];
        var high = end;
        while (low < high) {
          let middle = low + (high - low) / 2u;
          if (slotPoints[slotPointsOffset + 4u * middle + 2u] < timeLow) {
            low = middle + 1u;
          } else {
            high = middle;
          }
        }
        for (var slot = low; slot < end; slot++) {
          let pointTime = slotPoints[slotPointsOffset + 4u * slot + 2u];
          if (pointTime > timeHigh) {
            break;
          }
          let delta = vec2f(slotPoints[slotPointsOffset + 4u * slot], slotPoints[slotPointsOffset + 4u * slot + 1u]) - cellOffset;
          let distanceSquared = dot(delta, delta);
          if (!(distanceSquared < supportSquared)) {
            continue;
          }
          total += slotPoints[slotPointsOffset + 4u * slot + 3u] * getKernelValue(distanceSquared, bandwidth) *
            getTemporalKernelValue(sliceTime - pointTime, temporalBandwidth);
        }
      }
    }
  }
  var result = total;
  ${D?`if (valid) {
    if (!(all(cellOffset >= windowMin) && all(cellOffset <= windowMax))) {
      valid = false;
    } else {
      let mass = getWindowMass(cellOffset, windowMin, windowMax, bandwidth);
      valid = mass > 1e-6;
      result = result / max(mass, 1e-6);
    }
  }`:``}
  ${O?`if (valid) {
    let windowStart = params[paramsOffset + 12u];
    let windowEnd = params[paramsOffset + 13u];
    if (!(sliceTime >= windowStart && sliceTime <= windowEnd)) {
      valid = false;
    } else {
      let mass = getTemporalWindowMass(sliceTime, windowStart, windowEnd, temporalBandwidth);
      valid = mass > 1e-6;
      result = result / max(mass, 1e-6);
    }
  }`:``}
  ${l===`probability`?`if (valid) {
    let totalWeight = weightSum[weightSumOffset];
    valid = totalWeight > 0.0;
    result = result / max(totalWeight, 1e-30);
  }`:``}
  valuesOut[valuesOutOffset + index] = select(getNaN(), result, valid);`})),[...M,...g.publishNodes]}};function $(e,t){let{id:n,props:r,voxelCount:i}=t,{output:a,indexGridSize:c}=r,u=r.positions.length;o(n,e,[r.positions,r.times,r.weights,r.parameters,a.values,a.weightSum,a.status?.invalidCount]),s(n,`indexGridSize cells`,c[0]*c[1],d(e.device)),s(n,`voxels (grid.width * grid.height * sliceCount)`,i,l(e.device,4)),s(n,`positions length`,u,l(e.device,16)),P(e,n,[[`positions`,r.positions],[`times`,r.times],[`weights`,r.weights],[`parameters`,r.parameters],[`output.values`,a.values],[`output.weightSum`,a.weightSum],[`output.status.invalidCount`,a.status?.invalidCount]],{dispatchMetadata:!1}),F(e,n,u,c[0]*c[1]),A(e,n,[[`cell-ordered point table scratch`,u*16]])}export{$ as n,U as r,Q as t};