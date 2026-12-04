import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-output-validation-j0DABPkV.js";import{t as n}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as r,t as i}from"./philox-random-CF1QEW4n.js";import{t as a}from"./rounded-difference-wgsl-DgXXQtNj.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-compaction-By9Qv3eQ.js";import{t as c}from"./gpu-group-aggregation-DVEv2MBW.js";import{o as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as d,D as f,_ as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as ee}from"./spatial-clustering-parameters-DA-aVg2S.js";import{d as v,m as te,o as y}from"./wgsl-common-BKrfDSni.js";import{b,s as x}from"./spatial-context-DmS4L1rK.js";import{n as S}from"./point-observations-CeqP-hIo.js";import{A as C,C as w,E as ne,N as re,S as T,T as E,h as D,j as O,m as k,p as A,w as ie}from"./pointer-overlay-BrluZLp7.js";import{t as j}from"./pointer-driver-CjmdXmUy.js";import{t as M}from"./japan-coast-BpY9i2sR.js";import{d as ae,o as N}from"./parameters-CuJ8ejtu.js";var P=Object.freeze({...x,measure:`distance`}),F=`GPUSpatialKMeans`,I=`0xffffffffu`,L=256,oe=16,se=256,R=256,z=64,B=5,V=4;function H(t={}){let n=t.seed??0,r=t.tolerance??0;p(`GPUSpatialKMeans`,`seed`,n,0,4294967295),e(`GPUSpatialKMeans`,Number.isFinite(Math.fround(r))&&r>=0,`tolerance must be a finite float32 number >= 0`);let i=new Uint32Array(2);return i[0]=n,new Float32Array(i.buffer)[1]=r,i}var U=class{id;output;estimatedCommandNodeCount;props;initialization;restartCount;centerCoordinates;spatialContext;constructor(n){let r=n.id??`kmeans`;this.id=r,n={...n,output:{...n.output,status:{...n.output.status}}},this.props=n,this.output=n.output,this.initialization=n.initialization??`kmeans++`,this.restartCount=n.restartCount??1,this.centerCoordinates=n.centerCoordinates??!0,this.spatialContext=b(r,n.spatialContext,P),m(n.positions,[`float32x2`],`${r} positions`);let i=n.positions.length;e(r,i>=1,`positions must hold at least one row`),p(r,`clusterCount`,n.clusterCount,1,256),p(r,`maximumIterations`,n.maximumIterations,1,64),e(r,this.initialization===`first-valid`||this.initialization===`kmeans++`,`initialization must be 'first-valid' or 'kmeans++'`),p(r,`restartCount`,this.restartCount,1,32),e(r,!(this.restartCount>1&&this.initialization!==`kmeans++`),`restartCount above 1 needs the 'kmeans++' initialization`),m(n.parameters,[`uint32`],`${r} parameters`),e(r,!(n.parameters.length<2),`parameters must hold 2 uint32`);let{output:a}=n;for(let[t,n]of[[`inertia`,a.inertia],[`status.iterationCount`,a.status?.iterationCount],[`status.converged`,a.status?.converged],[`status.iterationLimitReached`,a.status?.iterationLimitReached]])n&&(m(n,t===`inertia`?[`float32`]:[`uint32`],`${r} output.${t}`),e(r,n.length===1,`output.${t} must hold one row`));m(a.labels,[`uint32`],`${r} output.labels`),e(r,a.labels.length===i,`output.labels length must equal positions length`),m(a.centers,[`float32x2`],`${r} output.centers`),e(r,a.centers.length===n.clusterCount,`output.centers length must equal clusterCount`),a.sizes&&(m(a.sizes,[`uint32`],`${r} output.sizes`),e(r,a.sizes.length===n.clusterCount,`output.sizes length must equal clusterCount`)),a.squaredDistances&&(m(a.squaredDistances,[`float32`],`${r} output.squaredDistances`),e(r,a.squaredDistances.length===i,`output.squaredDistances length must equal positions length`)),t(r,Object.fromEntries(W(a).map((e,t)=>[`output[${t}]`,e])),[{read:[this.centerCoordinates?void 0:a.centers],write:[a.labels,a.squaredDistances]},{read:[a.labels],write:[a.sizes]},...(n.restartCount??1)===1?[{read:[a.labels],write:[a.sizes,this.centerCoordinates?void 0:a.centers]}]:[]]),this.estimatedCommandNodeCount=R+this.restartCount*(z+B*n.maximumIterations+(this.initialization===`kmeans++`?V*n.clusterCount:0)),h(r,this.estimatedCommandNodeCount),g(r,W(a),[n.positions,n.parameters])}getCommandNodes(e){let{id:t,props:p}=this,{positions:m,clusterCount:h,maximumIterations:g,parameters:b}=p,x={...p.output,status:{...p.output.status}},{labels:S,centers:C}=x;f(t,e,[m,b,...W(x)]);let w=m.length;_(e,t,{positions:m,parameters:b,...Object.fromEntries(W(x).map((e,t)=>[`output[${t}]`,e]))});let ne=h*Math.min(se,Math.ceil(w/L));for(let[n,r]of[[`row scratch`,w*4],[`partial reductions`,ne*4],[`cluster sums`,h*8],[`iteration dispatch`,48]])d(e.device,t,n,r,`reduce positions rows or clusterCount`);for(let n of[`converged`,`iterationCount`,`iterationLimitReached`])x.status[n]??=o(e,`${t}-status-${n}`,`uint32`,1);this.output=x;let re=this.restartCount,T=re>1,E=(n,r,i)=>o(e,`${t}-${n}`,r,i),D=this.centerCoordinates,O=D?4*h+2:2*h,k=(e,t)=>`positions[positionsOffset + ${e} * 2u${t===1?` + 1u`:``}]`,A=(e,t,n)=>`${e}[${e}Offset + ${2*h}u + (${t}) * 2u${n===1?` + 1u`:``}]`,ie=e=>`bitcast<u32>(${e}[${e}Offset + ${4*h}u])`,j=(e,t,n,r)=>D?`getRoundedDifference(${e}, ${A(t,n,r)}, ${ie(t)})`:e,M=E(`valid-flags`,`uint32`,w),ae=E(`row-ids`,`uint32`,w),N=D?void 0:E(`xs`,`float32`,w),P=D?void 0:E(`ys`,`float32`,w),R=x.sizes??E(`sizes`,`uint32`,h),z=T||D?o(e,`${t}-work-centers`,`float32x2`,O/2):C,B=T?E(`work-sizes`,`uint32`,h):R,V=x.squaredDistances??(T||x.inertia?E(`squared-distances`,`float32`,w):void 0),H=E(`state`,`uint32`,3),U=E(`seed-cursor`,`uint32`,2),G=Math.min(se,Math.ceil(w/L)),K=Math.ceil(w/G/L)*L,q=Math.min(oe,Math.floor(L/h)),J=E(`partial-counts`,`uint32`,h*G),ce=E(`partial-sums-x`,`float32`,h*G),Y=E(`partial-sums-y`,`float32`,h*G),X=E(`iteration-distances`,`float32`,w),le=o(e,`${t}-cluster-sums`,`float32x2`,h),Z=l(e,{id:`${t}-iteration-dispatch`,operation:F,shapes:[[w],[G*L,L],[h*L,L],[L,L]]}),Q=`const K: u32 = ${h}u;
const NOISE: u32 = ${ee}u;

// Mirrors getGPUSpatialKMeansRestartSeed: restart 0 uses the seed itself, later restarts a murmur3 mix.
// The seed is the per-frame parameters word 0, so the source is the same for every seed.
fn getRestartSeed(seed: u32, restart: u32) -> u32 {
  if (restart == 0u) {
    return seed;
  }
  var hash = seed + restart * 0x9e3779b9u;
  hash = hash ^ (hash >> 16u);
  hash = hash * 0x85ebca6bu;
  hash = hash ^ (hash >> 13u);
  hash = hash * 0xc2b2ae35u;
  return hash ^ (hash >> 16u);
}

${v}
${te}

${y}
${D?a:``}`,$=[u(e,{id:`${t}-prepare`,operation:F,variant:`prepare`,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`validFlags`,view:M,type:`u32`,access:`read_write`},{name:`rowIds`,view:ae,type:`u32`,access:`read_write`},...N&&P?[{name:`xs`,view:N,type:`f32`,access:`read_write`},{name:`ys`,view:P,type:`f32`,access:`read_write`}]:[],{name:`seedCursor`,view:U,type:`u32`,access:`read_write`}],invocationCount:w,declarations:Q,body:`if (index == 0u) {
    seedCursor[seedCursorOffset] = 0xffffffffu;
  }
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let valid = isFiniteFloat(x) && isFiniteFloat(y);
  validFlags[validFlagsOffset + index] = select(0u, 1u, valid);
  rowIds[rowIdsOffset + index] = index;${N?`
  xs[xsOffset + index] = select(0.0, x, valid);
  ys[ysOffset + index] = select(0.0, y, valid);`:``}`})],ue=this.initialization===`kmeans++`,de=ue?E(`min-distance`,`float32`,w):void 0,fe=ue?E(`keys`,`uint32`,w):void 0,pe=ue?E(`best-key`,`uint32`,1):void 0,me=ue?E(`best-row`,`uint32`,1):void 0,he=x.inertia??E(`best-inertia`,`float32`,1),ge=T?o(e,`${t}-best-centers`,`float32x2`,O/2):void 0,_e=T?E(`best-state`,`uint32`,3):void 0,ve=(t,n,r,i)=>u(e,{id:t,operation:F,variant:n?`assign-final`:`assign`,...n?{}:Z.getGate(0),bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`centers`,view:r,type:`f32`,access:`read`},{name:`labels`,view:S,type:`u32`,access:`read_write`},...n?[]:[{name:`state`,view:H,type:`u32`,access:`read`}],...i?[{name:`squaredDistances`,view:i,type:`f32`,access:`read_write`}]:[]],invocationCount:w,declarations:Q,body:`${n?``:`// Converged: centers no longer move, so labels are already final.
  if (state[stateOffset] != 0u) {
    return;
  }
  `}let x = ${k(`index`,0)};
  let y = ${k(`index`,1)};
  var best = NOISE;
  var bestDistance = getQuietNaN(index);
  if (isFiniteFloat(x) && isFiniteFloat(y)) {
    // Strict comparison: the lowest center ID wins ties; NaN centers never win.
    for (var center = 0u; center < K; center++) {
      let deltaX = centers[centersOffset + center * 2u] - ${j(`x`,`centers`,`center`,0)};
      let deltaY = centers[centersOffset + center * 2u + 1u] - ${j(`y`,`centers`,`center`,1)};
      let distance = deltaX * deltaX + deltaY * deltaY;
      if (!isNanBits(distance) && (best == NOISE || distance < bestDistance)) {
        best = center;
        bestDistance = distance;
      }
    }
  }
  labels[labelsOffset + index] = best;
  ${i?`squaredDistances[squaredDistancesOffset + index] = select(getQuietNaN(index), bestDistance, best != NOISE);`:``}`}),ye=t=>{if(this.initialization===`first-valid`){let n=E(`compact-ids`,`uint32`,w),r=E(`valid-count`,`uint32`,1);$.push(...new s({id:`${t}-valid-rows`,input:ae,flags:M,output:n,count:r}).getCommandNodes(e),u(e,{id:`${t}-initial-centers`,operation:F,variant:`initial-centers`,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`compactIds`,view:n,type:`u32`,access:`read`},{name:`validCount`,view:r,type:`u32`,access:`read`},{name:`centers`,view:z,type:`f32`,access:`read_write`}],invocationCount:h,declarations:Q,body:D?`var x = getQuietNaN(index);
    var y = x;
    var originX = 0.0;
    var originY = 0.0;
    if (index < validCount[validCountOffset]) {
      let row = compactIds[compactIdsOffset + index];
      originX = ${k(`row`,0)};
      originY = ${k(`row`,1)};
      x = 0.0;
      y = 0.0;
    }
    centers[centersOffset + index * 2u] = x;
    centers[centersOffset + index * 2u + 1u] = y;
    ${A(`centers`,`index`,0)} = originX;
    ${A(`centers`,`index`,1)} = originY;
    if (index == 0u) {
      centers[centersOffset + ${4*h}u] = 0.0;
      centers[centersOffset + ${4*h+1}u] = 0.0;
    }`:`let nan = getQuietNaN(index);
    var x = nan;
    var y = nan;
    if (index < validCount[validCountOffset]) {
      let row = compactIds[compactIdsOffset + index];
      x = ${k(`row`,0)};
      y = ${k(`row`,1)};
    }
    centers[centersOffset + index * 2u] = x;
    centers[centersOffset + index * 2u + 1u] = y;`}))}else for(let n=0;n<h;n++){let a=`${t}-seed-${n}`;$.push(u(e,{id:`${a}-begin`,operation:F,variant:`seed-begin`,bindings:[{name:`bestKey`,view:pe,type:`u32`,access:`read_write`},{name:`bestRow`,view:me,type:`u32`,access:`read_write`},{name:`seedCursor`,view:U,type:`u32`,access:`read_write`}],invocationCount:1,body:`bestKey[bestKeyOffset] = ${I};
    bestRow[bestRowOffset] = ${I};
    seedCursor[seedCursorOffset + 1u] = seedCursor[seedCursorOffset + 1u] + 1u;`}),u(e,{id:`${a}-key`,operation:F,variant:`seed-key`,bindings:[{name:`validFlags`,view:M,type:`u32`,access:`read`},{name:`minDistance`,view:de,type:`f32`,access:`read`},{name:`keys`,view:fe,type:`u32`,access:`read_write`},{name:`bestKey`,view:pe,type:`atomic<u32>`,access:`read_write`},{name:`seedCursor`,view:U,type:`u32`,access:`read`},{name:`parameters`,view:b,type:`u32`,access:`read`}],invocationCount:w,workgroupSize:L,guardIndex:!1,declarations:`${Q}
  var<workgroup> groupBestKey: atomic<u32>;

  ${r}
  // The registered purpose of this stream, not a seed: the seed is a per-frame parameters word.
  const PHILOX_PURPOSE: u32 = ${i.kMeansPlusPlusSeeding.id}u;`,body:`if (localInvocationIndex == 0u) {
      atomicStore(&groupBestKey, 0xffffffffu);
    }
    workgroupBarrier();
    let round = seedCursor[seedCursorOffset + 1u];
    let restartSeed = getRestartSeed(parameters[parametersOffset], seedCursor[seedCursorOffset]);
    var key = 0xffffffffu;
    if (index < INVOCATION_COUNT && validFlags[validFlagsOffset + index] != 0u) {
      // Exponential race: the minimum of -ln(u) / w samples a row with probability proportional to w.
      // One Philox block per (row, round) under the registered purpose; the uniform is open, so
      // log() never sees 0 and never returns the 0 that would win the race whatever the weight.
      let weight = select(minDistance[minDistanceOffset + index], 1.0, round == 0u);
      let word = philox4x32(vec4<u32>(index, round, 0u, 0u), vec2<u32>(restartSeed, PHILOX_PURPOSE)).x;
      let uniformValue = philoxOpenUnitFloat(word);
      key = select(0x7f800000u, bitcast<u32>(-log(uniformValue) / weight), weight > 0.0);
      atomicMin(&groupBestKey, key);
      keys[keysOffset + index] = key;
    } else if (index < INVOCATION_COUNT) {
      keys[keysOffset + index] = key;
    }
    workgroupBarrier();
    if (localInvocationIndex == 0u) {
      atomicMin(&bestKey[bestKeyOffset], atomicLoad(&groupBestKey));
    }`}),u(e,{id:`${a}-row`,operation:F,variant:`seed-row`,bindings:[{name:`keys`,view:fe,type:`u32`,access:`read`},{name:`bestKey`,view:pe,type:`u32`,access:`read`},{name:`bestRow`,view:me,type:`atomic<u32>`,access:`read_write`}],invocationCount:w,body:`let best = bestKey[bestKeyOffset];
    if (best != 0xffffffffu && keys[keysOffset + index] == best) {
      atomicMin(&bestRow[bestRowOffset], index);
    }`}),u(e,{id:`${a}-update`,operation:F,variant:`seed-update`,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`validFlags`,view:M,type:`u32`,access:`read`},{name:`bestRow`,view:me,type:`u32`,access:`read`},{name:`minDistance`,view:de,type:`f32`,access:`read_write`},{name:`centers`,view:z,type:`f32`,access:`read_write`},{name:`seedCursor`,view:U,type:`u32`,access:`read`}],invocationCount:w,declarations:Q,body:`let round = seedCursor[seedCursorOffset + 1u];
    let row = bestRow[bestRowOffset];
    let hasCenter = row != 0xffffffffu;
    var centerX = getQuietNaN(index);
    var centerY = centerX;
    if (hasCenter) {
      centerX = ${k(`row`,0)};
      centerY = ${k(`row`,1)};
    }
    if (index == 0u) {${D?`
      // The drawn point becomes the cluster's origin and its relative center is zero.
      centers[centersOffset + round * 2u] = select(centerX, 0.0, hasCenter);
      centers[centersOffset + round * 2u + 1u] = select(centerY, 0.0, hasCenter);
      ${A(`centers`,`round`,0)} = select(0.0, centerX, hasCenter);
      ${A(`centers`,`round`,1)} = select(0.0, centerY, hasCenter);
      centers[centersOffset + ${4*h}u] = 0.0;
      centers[centersOffset + ${4*h+1}u] = 0.0;`:`
      centers[centersOffset + round * 2u] = centerX;
      centers[centersOffset + round * 2u + 1u] = centerY;`}
    }
    if (hasCenter && validFlags[validFlagsOffset + index] != 0u) {
      let deltaX = ${k(`index`,0)} - centerX;
      let deltaY = ${k(`index`,1)} - centerY;
      let distance = deltaX * deltaX + deltaY * deltaY;
      minDistance[minDistanceOffset + index] =
        select(min(minDistance[minDistanceOffset + index], distance), distance, round == 0u);
    }`}))}},be=t=>{for(let n=0;n<g;n++){let r=`${t}-iteration-${n}`;$.push(ve(`${r}-assign`,!1,z,X),u(e,{id:`${r}-partial`,operation:F,variant:`partial`,bindings:[{name:`labels`,view:S,type:`u32`,access:`read`},...N&&P?[{name:`xs`,view:N,type:`f32`,access:`read`},{name:`ys`,view:P,type:`f32`,access:`read`}]:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`centers`,view:z,type:`f32`,access:`read`}],{name:`state`,view:H,type:`u32`,access:`read`},{name:`partialCounts`,view:J,type:`u32`,access:`read_write`},{name:`partialSumsX`,view:ce,type:`f32`,access:`read_write`},{name:`partialSumsY`,view:Y,type:`f32`,access:`read_write`}],workgroupSize:L,invocationCount:G*L,guardIndex:!1,...Z.getGate(1),declarations:`${Q}
  const ROWS: u32 = ${w}u;
  const CHUNK_SIZE: u32 = ${K}u;
  const CHUNK_COUNT: u32 = ${G}u;
  const TILE_COUNT: u32 = ${K/L}u;
  const SLICES: u32 = ${q}u;
  const LANES: u32 = ${q*h}u;
  var<workgroup> tileLabels: array<u32, ${L}>;
  var<workgroup> tileXs: array<f32, ${L}>;
  var<workgroup> tileYs: array<f32, ${L}>;
  var<workgroup> laneCounts: array<u32, ${L}>;
  var<workgroup> laneSumsX: array<f32, ${L}>;
  var<workgroup> laneSumsY: array<f32, ${L}>;`,body:`let chunk = index / ${L}u;
    let converged = state[stateOffset] != 0u;
    let begin = chunk * CHUNK_SIZE;
    let end = min(begin + CHUNK_SIZE, ROWS);
    let lane = localInvocationIndex;
    let cluster = lane % K;
    let slice = lane / K;
    var count = 0u;
    var sumX = 0.0;
    var sumY = 0.0;
    for (var tile = 0u; tile < TILE_COUNT; tile++) {
      let row = begin + tile * ${L}u + lane;
      var label = NOISE;
      var x = 0.0;
      var y = 0.0;
      if (!converged && row < end) {
        label = labels[labelsOffset + row];${D?`
        // Offsets from the origin of the assigned cluster; noise rows add nothing.
        if (label < K) {
          x = ${j(k(`row`,0),`centers`,`label`,0)};
          y = ${j(k(`row`,1),`centers`,`label`,1)};
        }`:`
        x = xs[xsOffset + row];
        y = ys[ysOffset + row];`}
      }
      tileLabels[lane] = label;
      tileXs[lane] = x;
      tileYs[lane] = y;
      workgroupBarrier();
      if (lane < LANES) {
        // Lane (slice, cluster) owns tile entries slice, slice + SLICES, ...: a fixed order.
        for (var entry = slice; entry < ${L}u; entry += SLICES) {
          if (tileLabels[entry] == cluster) {
            count++;
            sumX += tileXs[entry];
            sumY += tileYs[entry];
          }
        }
      }
      workgroupBarrier();
    }
    laneCounts[lane] = count;
    laneSumsX[lane] = sumX;
    laneSumsY[lane] = sumY;
    workgroupBarrier();
    if (lane < K) {
      var chunkCountTotal = 0u;
      var chunkSumX = 0.0;
      var chunkSumY = 0.0;
      for (var sliceIndex = 0u; sliceIndex < SLICES; sliceIndex++) {
        chunkCountTotal += laneCounts[sliceIndex * K + lane];
        chunkSumX += laneSumsX[sliceIndex * K + lane];
        chunkSumY += laneSumsY[sliceIndex * K + lane];
      }
      let slot = lane * CHUNK_COUNT + chunk;
      partialCounts[partialCountsOffset + slot] = chunkCountTotal;
      partialSumsX[partialSumsXOffset + slot] = chunkSumX;
      partialSumsY[partialSumsYOffset + slot] = chunkSumY;
    }`}),u(e,{id:`${r}-update`,operation:F,variant:`update`,bindings:[{name:`partialCounts`,view:J,type:`u32`,access:`read`},{name:`partialSumsX`,view:ce,type:`f32`,access:`read`},{name:`partialSumsY`,view:Y,type:`f32`,access:`read`},{name:`sizes`,view:B,type:`u32`,access:`read_write`},{name:`clusterSums`,view:le,type:`f32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read`}],workgroupSize:L,invocationCount:h*L,guardIndex:!1,...Z.getGate(2),declarations:`const CHUNK_COUNT: u32 = ${G}u;
  var<workgroup> reducedCounts: array<u32, ${L}>;
  var<workgroup> reducedSumsX: array<f32, ${L}>;
  var<workgroup> reducedSumsY: array<f32, ${L}>;`,body:`let cluster = index / ${L}u;
    let lane = localInvocationIndex;
    var count = 0u;
    var sumX = 0.0;
    var sumY = 0.0;
    for (var chunk = lane; chunk < CHUNK_COUNT; chunk += ${L}u) {
      let slot = cluster * CHUNK_COUNT + chunk;
      count += partialCounts[partialCountsOffset + slot];
      sumX += partialSumsX[partialSumsXOffset + slot];
      sumY += partialSumsY[partialSumsYOffset + slot];
    }
    reducedCounts[lane] = count;
    reducedSumsX[lane] = sumX;
    reducedSumsY[lane] = sumY;
    workgroupBarrier();
    for (var stride = ${L/2}u; stride > 0u; stride = stride / 2u) {
      if (lane < stride) {
        reducedCounts[lane] += reducedCounts[lane + stride];
        reducedSumsX[lane] += reducedSumsX[lane + stride];
        reducedSumsY[lane] += reducedSumsY[lane + stride];
      }
      workgroupBarrier();
    }
    // Converged: centers no longer move; the partials are stale and the final sizes come later.
    if (lane == 0u && state[stateOffset] == 0u) {
      sizes[sizesOffset + cluster] = reducedCounts[0];
      clusterSums[clusterSumsOffset + cluster * 2u] = reducedSumsX[0];
      clusterSums[clusterSumsOffset + cluster * 2u + 1u] = reducedSumsY[0];
    }`}),u(e,{id:`${r}-relocate`,operation:F,variant:`relocate`,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`labels`,view:S,type:`u32`,access:`read`},{name:`distances`,view:X,type:`f32`,access:`read`},{name:`clusterSums`,view:le,type:`f32`,access:`read`},{name:`sizes`,view:B,type:`u32`,access:`read_write`},{name:`centers`,view:z,type:`f32`,access:`read_write`},{name:`state`,view:H,type:`atomic<u32>`,access:`read_write`}],workgroupSize:L,invocationCount:L,guardIndex:!1,...Z.getGate(3),declarations:`${Q}
  const ROWS: u32 = ${w}u;
  var<workgroup> activeFlag: u32;
  var<workgroup> stopFlag: u32;
  var<workgroup> emptyCount: u32;
  var<workgroup> pickDistance: f32;
  var<workgroup> pickRow: u32;
  var<workgroup> clusterCounts: array<u32, ${L}>;
  var<workgroup> clusterSumsX: array<f32, ${L}>;
  var<workgroup> clusterSumsY: array<f32, ${L}>;
  var<workgroup> emptyClusters: array<u32, ${L}>;
  var<workgroup> laneDistances: array<f32, ${L}>;
  var<workgroup> laneRows: array<u32, ${L}>;${D?`
  var<workgroup> clusterOriginsX: array<f32, ${L}>;
  var<workgroup> clusterOriginsY: array<f32, ${L}>;`:``}`,body:`let lane = localInvocationIndex;
  if (lane == 0u) {
    activeFlag = select(0u, 1u, atomicLoad(&state[stateOffset]) == 0u);
  }
  // Converged: the partials are stale and the centers no longer move.
  if (workgroupUniformLoad(&activeFlag) == 0u) {
    return;
  }
  ${D?`let zero = ${ie(`centers`)};
  `:``}if (lane < K) {
    clusterCounts[lane] = sizes[sizesOffset + lane];
    clusterSumsX[lane] = clusterSums[clusterSumsOffset + lane * 2u];
    clusterSumsY[lane] = clusterSums[clusterSumsOffset + lane * 2u + 1u];${D?`
    clusterOriginsX[lane] = ${A(`centers`,`lane`,0)};
    clusterOriginsY[lane] = ${A(`centers`,`lane`,1)};`:``}
  }
  workgroupBarrier();
  if (lane == 0u) {
    // Clusters whose center could not be initialized (NaN) are not empty clusters to relocate.
    var count = 0u;
    for (var cluster = 0u; cluster < K; cluster++) {
      let centerX = centers[centersOffset + cluster * 2u];
      if (clusterCounts[cluster] == 0u && isFiniteFloat(centerX)) {
        emptyClusters[count] = cluster;
        count++;
      }
    }
    emptyCount = count;
    stopFlag = 0u;
    pickDistance = 0.0;
    pickRow = 0u;
  }
  let pickLimit = workgroupUniformLoad(&emptyCount);
  for (var pickIndex = 0u; pickIndex < pickLimit; pickIndex++) {
    // scikit-learn returns without relocating when every point sits on its center.
    if (workgroupUniformLoad(&stopFlag) != 0u) {
      break;
    }
    let previousDistance = pickDistance;
    let previousRow = pickRow;
    var bestDistance = -1.0;
    var bestRow = NOISE;
    for (var row = lane; row < ROWS; row += ${L}u) {
      let distance = distances[distancesOffset + row];
      if (isFiniteFloat(distance) && labels[labelsOffset + row] != NOISE) {
        // Rank (distance descending, row ascending) strictly after the previous winner.
        let ranked = pickIndex == 0u || distance < previousDistance ||
          (distance == previousDistance && row > previousRow);
        if (ranked && distance > bestDistance) {
          bestDistance = distance;
          bestRow = row;
        }
      }
    }
    laneDistances[lane] = bestDistance;
    laneRows[lane] = bestRow;
    workgroupBarrier();
    for (var stride = ${L/2}u; stride > 0u; stride = stride / 2u) {
      if (lane < stride) {
        let otherDistance = laneDistances[lane + stride];
        let otherRow = laneRows[lane + stride];
        if (otherDistance > laneDistances[lane] ||
          (otherDistance == laneDistances[lane] && otherRow < laneRows[lane])) {
          laneDistances[lane] = otherDistance;
          laneRows[lane] = otherRow;
        }
      }
      workgroupBarrier();
    }
    if (lane == 0u) {
      let row = laneRows[0];
      let distance = laneDistances[0];
      if (row == NOISE || (pickIndex == 0u && distance == 0.0)) {
        stopFlag = 1u;
      } else {
        pickDistance = distance;
        pickRow = row;
        let emptyCluster = emptyClusters[pickIndex];
        let donor = labels[labelsOffset + row];
${D?`        // The donor loses the point in its own frame; the point becomes the empty
        // cluster's origin, so its relative sum is zero.
        let pointX = ${k(`row`,0)};
        let pointY = ${k(`row`,1)};
        clusterSumsX[donor] -= getRoundedDifference(pointX, clusterOriginsX[donor], zero);
        clusterSumsY[donor] -= getRoundedDifference(pointY, clusterOriginsY[donor], zero);
        clusterCounts[donor] -= 1u;
        clusterOriginsX[emptyCluster] = pointX;
        clusterOriginsY[emptyCluster] = pointY;
        clusterSumsX[emptyCluster] = 0.0;
        clusterSumsY[emptyCluster] = 0.0;
        clusterCounts[emptyCluster] = 1u;`:`        let x = ${k(`row`,0)};
        let y = ${k(`row`,1)};
        clusterSumsX[donor] -= x;
        clusterSumsY[donor] -= y;
        clusterCounts[donor] -= 1u;
        clusterSumsX[emptyCluster] = x;
        clusterSumsY[emptyCluster] = y;
        clusterCounts[emptyCluster] = 1u;`}
      }
    }
    workgroupBarrier();
  }
  // A cluster still empty (every point on its center, or its only member was taken) moves to the
  // mean of the largest cluster, lowest ID on ties, like scikit-learn's \`_average_centers\`.
  var largest = 0u;
  for (var cluster = 1u; cluster < K; cluster++) {
    if (clusterCounts[cluster] > clusterCounts[largest]) {
      largest = cluster;
    }
  }
  if (lane < K) {
    let size = clusterCounts[lane];
    let previousX = centers[centersOffset + lane * 2u];
    let previousY = centers[centersOffset + lane * 2u + 1u];
    var nextX = previousX;
    var nextY = previousY;${D?`
    let previousOriginX = ${A(`centers`,`lane`,0)};
    let previousOriginY = ${A(`centers`,`lane`,1)};
    var nextOriginX = clusterOriginsX[lane];
    var nextOriginY = clusterOriginsY[lane];`:``}
    if (size > 0u) {
      nextX = clusterSumsX[lane] / f32(size);
      nextY = clusterSumsY[lane] / f32(size);
    } else if (isFiniteFloat(previousX) && clusterCounts[largest] > 0u) {
      nextX = clusterSumsX[largest] / f32(clusterCounts[largest]);
      nextY = clusterSumsY[largest] / f32(clusterCounts[largest]);${D?`
      nextOriginX = clusterOriginsX[largest];
      nextOriginY = clusterOriginsY[largest];`:``}
    }
    sizes[sizesOffset + lane] = size;${D?`
    // The absolute shift: the origin move plus the relative move, each rounded once.
    let deltaX = getRoundedDifference(nextOriginX, previousOriginX, zero) + getRoundedDifference(nextX, previousX, zero);
    let deltaY = getRoundedDifference(nextOriginY, previousOriginY, zero) + getRoundedDifference(nextY, previousY, zero);`:`
    let deltaX = nextX - previousX;
    let deltaY = nextY - previousY;`}
    let magnitude = max(abs(deltaX), abs(deltaY));
    var shift = magnitude;
    if (magnitude > 0.0) {
      let scaledX = deltaX / magnitude;
      let scaledY = deltaY / magnitude;
      shift = magnitude * sqrt(scaledX * scaledX + scaledY * scaledY);
    }
    // A never-initialized (NaN) center does not move. Any other non-finite shift (overflowed
    // coordinate sums or an infinite center) counts as +infinity, written as integer bits (an
    // infinite f32 value cannot appear in WGSL text), so the iteration cannot report convergence.
    if (isFiniteFloat(deltaX) && isFiniteFloat(deltaY) && isFiniteFloat(shift)) {
      atomicMax(&state[stateOffset + 2u], bitcast<u32>(shift));
    } else if (!isNanBits(previousX)) {
      atomicMax(&state[stateOffset + 2u], 0x7f800000u);
    }
    centers[centersOffset + lane * 2u] = nextX;
    centers[centersOffset + lane * 2u + 1u] = nextY;${D?`
    ${A(`centers`,`lane`,0)} = nextOriginX;
    ${A(`centers`,`lane`,1)} = nextOriginY;`:``}
  }`}),u(e,{id:`${r}-converge`,operation:F,variant:`converge`,bindings:[{name:`state`,view:H,type:`u32`,access:`read_write`},{name:`parameters`,view:b,type:`u32`,access:`read`},Z.binding],invocationCount:1,body:`if (state[stateOffset] != 0u) {
      return;
    }
    state[stateOffset + 1u] = state[stateOffset + 1u] + 1u;
    // The tolerance is the per-frame parameters word 1 (float32 bits).
    if (bitcast<f32>(state[stateOffset + 2u]) <= bitcast<f32>(parameters[parametersOffset + 1u])) {
      state[stateOffset] = 1u;
      ${Z.disarmWGSL}
    }
    state[stateOffset + 2u] = 0u;`}))}},xe=E(`score-partial-sums`,`float32`,G),Se=E(`score-partial-counts`,`uint32`,G),Ce=t=>{$.push(u(e,{id:`${t}-partial`,operation:F,variant:`score-partial`,bindings:[{name:`squaredDistances`,view:V,type:`f32`,access:`read`},{name:`partialSums`,view:xe,type:`f32`,access:`read_write`},{name:`partialCounts`,view:Se,type:`u32`,access:`read_write`}],workgroupSize:L,invocationCount:G*L,guardIndex:!1,declarations:`${Q}
${n}
const ROWS: u32 = ${w}u;
const CHUNK_SIZE: u32 = ${K}u;
var<workgroup> laneSums: array<f32, ${L}>;
var<workgroup> laneCounts: array<u32, ${L}>;`,body:`let lane = localInvocationIndex;
  let chunk = index / ${L}u;
  let begin = chunk * CHUNK_SIZE;
  let end = min(begin + CHUNK_SIZE, ROWS);
  var sum = 0.0;
  // Rounding error of every addition, read off the integer significands. (The float Kahan form
  // (next - sum) - value is algebraically zero and a fast-math shader compiler removes it.)
  var roundingError = 0.0;
  var count = 0u;
  for (var row = begin + lane; row < end; row += ${L}u) {
    let value = squaredDistances[squaredDistancesOffset + row];
    if (isFiniteFloat(value)) {
      let next = sum + value;
      roundingError += getAdditionRoundingError(sum, value, next);
      sum = next;
      count++;
    }
  }
  laneSums[lane] = sum + roundingError;
  laneCounts[lane] = count;
  workgroupBarrier();
  for (var stride = ${L/2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      laneSums[lane] += laneSums[lane + stride];
      laneCounts[lane] += laneCounts[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    partialSums[partialSumsOffset + chunk] = laneSums[0];
    partialCounts[partialCountsOffset + chunk] = laneCounts[0];
  }`}),u(e,{id:t,operation:F,variant:T?`restart-score`:`inertia`,bindings:[{name:`partialSums`,view:xe,type:`f32`,access:`read`},{name:`partialCounts`,view:Se,type:`u32`,access:`read`},{name:`inertia`,view:he,type:`f32`,access:`read_write`},...T?[{name:`centers`,view:z,type:`f32`,access:`read`},{name:`bestCenters`,view:ge,type:`f32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read`},{name:`bestState`,view:_e,type:`u32`,access:`read_write`},{name:`seedCursor`,view:U,type:`u32`,access:`read`}]:[]],workgroupSize:L,invocationCount:L,guardIndex:!1,declarations:`${Q}
const CHUNK_COUNT: u32 = ${G}u;
var<workgroup> laneSums: array<f32, ${L}>;
var<workgroup> laneCounts: array<u32, ${L}>;
var<workgroup> improves: u32;`,body:`let lane = localInvocationIndex;
  var sum = 0.0;
  var count = 0u;
  for (var chunk = lane; chunk < CHUNK_COUNT; chunk += ${L}u) {
    sum += partialSums[partialSumsOffset + chunk];
    count += partialCounts[partialCountsOffset + chunk];
  }
  laneSums[lane] = sum;
  laneCounts[lane] = count;
  workgroupBarrier();
  for (var stride = ${L/2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      laneSums[lane] += laneSums[lane + stride];
      laneCounts[lane] += laneCounts[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let total = select(getQuietNaN(0u), laneSums[0], laneCounts[0] > 0u);${T?`
    let previous = inertia[inertiaOffset];
    let firstRestart = seedCursor[seedCursorOffset] == 0u;
    // Strictly lower wins; a finite score also replaces a NaN one.
    let better = firstRestart || total < previous || (!isFiniteFloat(previous) && isFiniteFloat(total));
    improves = select(0u, 1u, better);
    if (better) {
      inertia[inertiaOffset] = total;
      bestState[bestStateOffset] = state[stateOffset];
      bestState[bestStateOffset + 1u] = state[stateOffset + 1u];
    }`:`
    inertia[inertiaOffset] = total;`}
  }${T?`
  if (workgroupUniformLoad(&improves) != 0u) {
    for (var slot = lane; slot < ${O}u; slot += ${L}u) {
      bestCenters[bestCentersOffset + slot] = centers[centersOffset + slot];
    }
  }`:``}`}))};for(let n=0;n<re;n++){let r=T?`${t}-restart-${n}`:t;$.push(u(e,{id:`${r}-begin`,operation:F,variant:`restart-begin`,bindings:[{name:`state`,view:H,type:`u32`,access:`read_write`},{name:`seedCursor`,view:U,type:`u32`,access:`read_write`},Z.binding],invocationCount:1,body:`state[stateOffset] = 0u;
  state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 0u;
  seedCursor[seedCursorOffset] = seedCursor[seedCursorOffset] + 1u;
  seedCursor[seedCursorOffset + 1u] = 0xffffffffu;
  ${Z.armWGSL}`})),ye(r),be(r),T&&($.push(ve(`${r}-score-assign`,!0,z,V)),Ce(`${r}-score`))}let we=T?ge:z;(T||D)&&$.push(u(e,{id:`${t}-publish-centers`,operation:F,variant:D?`publish-centers-absolute`:`publish-centers`,bindings:[{name:`bestCenters`,view:we,type:`f32`,access:`read`},{name:`centers`,view:C,type:`f32`,access:`read_write`}],invocationCount:2*h,body:`centers[centersOffset + index] = bestCenters[bestCentersOffset + index]${D?` + bestCenters[bestCentersOffset + ${2*h}u + index]`:``};`})),$.push(ve(`${t}-final-assign`,!0,D?we:C,V),...new c({id:`${t}-final-sizes`,keys:S,output:R}).getCommandNodes(e)),x.inertia&&!T&&Ce(`${t}-inertia`);for(let[n,r,i]of[[`iteration-count`,x.status?.iterationCount,1],[`converged`,x.status?.converged,0]])r&&$.push(u(e,{id:`${t}-publish-${n}`,operation:F,variant:`publish-state-word`,bindings:[{name:`state`,view:T?_e:H,type:`u32`,access:`read`},{name:`stateWord`,view:r,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const WORD: u32 = ${i}u;`,body:`stateWord[stateWordOffset] = state[stateOffset + WORD];`}));return $.push(u(e,{id:`${t}-publish-iteration-limit`,operation:F,variant:`publish-iteration-limit`,bindings:[{name:`state`,view:T?_e:H,type:`u32`,access:`read`},{name:`limit`,view:x.status.iterationLimitReached,type:`u32`,access:`read_write`}],invocationCount:1,body:`limit[limitOffset] = select(0u, 1u, state[stateOffset] == 0u);`})),$}};function W(e){return[e.labels,e.centers,e.sizes,e.squaredDistances,e.inertia,e.status?.iterationCount,e.status?.converged,e.status?.iterationLimitReached]}var G=N,K=5,q=[1,2,3,4,6,12],J=520,ce=1800,Y=async e=>{let{device:t}=e;T(t);let n=ne(e.theme),r=ae(G,e.parameters),i=e.width/e.height,a={worldWidth:i,worldHeight:1,width:e.width,height:e.height},o=O(e.seed),{positions:s,count:c}=S(o,{width:i,height:1},820),l=ie(t,s),u=w(t,2),d=w(t,c),f=w(t,10),p=w(t,K),m=e=>D.create(t,`demo-k-means-${e}`,t=>{t.add(new U({id:`demo-k-means-${e}`,positions:C(t,`positions`,l,`float32x2`,c),clusterCount:K,maximumIterations:e,parameters:C(t,`parameters`,u,`uint32`,2),output:{labels:C(t,`labels`,d,`uint32`,c),centers:C(t,`centers`,f,`float32x2`,K)}}))}),h=new Map,g=new Set,_=e.controlsEdited??!1,ee=_?[Math.round(r.iterations)]:q;for(let e of ee)h.set(e,await m(e));let v=!1,te=M(t,i),y=new A(t,l,d,c,`uint32`),b=new A(t,f,p,K),x=w(t,c*2),N=w(t,c),P=new A(t,x,N,c);P.setInstanceCount(0);let F=re(s,c),I=null,L=null,oe=0,se=async()=>{let e=++oe,[t,n]=await Promise.all([d.readAsync(),f.readAsync()]);v||e!==oe||(I=new Uint32Array(t.buffer,t.byteOffset,c).slice(),L=new Float32Array(n.buffer,n.byteOffset,10).slice(),X.refresh(),W.request())},R=q.length*J+ce,z=``,B=i=>{let o=Math.round(r.iterations),s=11+Math.round(r.seed)*7919;if(!_){let t=e.reducedMotion?R-1:i,n=Math.floor(t/R),r=t-n*R;o=q[Math.min(q.length-1,Math.floor(r/J))],s=11+n*7919}let c=h.get(o),l=`${o}:${s}:${+!!c}`;l!==z&&(c?(z=l,u.write(H({seed:s})),c.run(),se()):g.has(o)||(g.add(o),m(o).then(e=>{v?e.destroy():(h.set(o,e),W.request())}))),y.update(a,n,{mode:2,radius:3.2,alpha:.8}),b.update(a,n,{mode:-1,radius:9,solid:[...n.ink,1],hillshade:1}),te.layer.update(a,n,{radius:.7,solid:[...n.muted,.8]}),P.update(a,n,{mode:-1,radius:4.4,solid:[...n.ink,1],hillshade:1}),E(t,n,[te.layer,y,P,b,...X.getLayers()])},V=0,W=new k(()=>B(V)),Y=new Float32Array(c*2),X=j({device:t,view:a,theme:n,reducedMotion:e.reducedMotion,kind:`probe`,hint:`hover an epicenter`,rest:[.5,.5],pointerState:e.pointerState,reportReadout:e.reportReadout,requestDraw:()=>W.request(),resolve(e,t){if(!I||!L)return P.setInstanceCount(0),{};let n=F.nearest(e.x,e.y);if(n<0)return{};let r=I[n],i=0;for(let e=0;e<c;e++)I[e]===r&&(Y[i*2]=s[e*2],Y[i*2+1]=s[e*2+1],i++);x.write(Y),P.setInstanceCount(i),W.request();let a=[L[r*2],L[r*2+1]],o=[s[n*2],s[n*2+1]];return{glyphs:[{shape:`line`,from:o,to:a},{shape:`ring`,at:o,radius:t.pixelSize*7},{shape:`crosshair`,at:a}],readout:`cluster ${r+1} of ${K} · ${i} quakes · ${Math.hypot(o[0]-a[0],o[1]-a[1]).toFixed(2)} from its center`}}});return{gesture:X.gesture,render(e){V=e,X.advance(e),W.flush()},setParameters(e){_=!0,Object.assign(r,e),W.request()},resize(e,t){a.width=e,a.height=t,X.refresh(),W.request()},setPointer:X.setPointer,resetPointer:X.resetPointer,destroy(){v=!0,W.cancel(),X.destroy(),P.destroy(),te.destroy(),y.destroy(),b.destroy();for(let e of h.values())e.destroy();for(let e of[l,u,d,f,p,x,N])e.destroy()}}};export{Y as default,G as parameters};