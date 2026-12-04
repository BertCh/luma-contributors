import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,_ as a,f as o,j as s,n as c,r as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as f,s as p}from"./spatial-context-DmS4L1rK.js";import{t as m}from"./philox-random-CF1QEW4n.js";import{t as h}from"./permutation-random-DeOcgHca.js";import{t as g}from"./permutation-shuffle-zu7WXW69.js";import{n as _}from"./temporal-context-xddVhAJD.js";import{n as v,r as y,t as b}from"./pair-histogram-BBoOYX8Q.js";import{l as x,t as S}from"./pair-statistics-grid-CQCoViRy.js";import{a as C,i as w,n as T,o as E,r as D,s as O,t as k}from"./space-time-k-function-nodes-DdTFvAm-.js";import{n as A}from"./define-run-CmSjKmXo.js";import{c as j,n as M,o as N}from"./events-DmGgYvpl.js";import{t as P}from"./kernel-Cm8qeQQI.js";import{t as F}from"./permutation-chart-kwuPaoT7.js";import{i as I,n as L,r as R,t as z}from"./table-CZ7xiVf4.js";import{n as B,t as V}from"./panel-BovyVgLI.js";import{mi as H}from"./entry-preview-BpX85BBF.js";var U=`GPUSpaceTimeDiggleTest`,W={observed:0,permutationMean:1,permutationVariance:2,greaterCount:3,lesserCount:4,pseudoPGreater:5,pseudoPLesser:6,pseudoPTwoSided:7,zScore:8,usedClasses:9,includedCount:10},G=160,K=40;function q(t){return e(`getGPUSpaceTimeDiggleRandomParameterValues`,Number.isSafeInteger(t)&&t>=0,`seed must be a non-negative safe integer`),Uint32Array.from([t%2**32,Math.floor(t/2**32)])}var J=class{id;props;spatialContext;temporalContext;edgeCorrection;batchSize;estimatedCommandNodeCount;constructor(t){t=O(t,[`id`,`spatialContext`,`temporalContext`,`positions`,`times`,`mask`,`parameters`,`randomParameters`,`gridSize`,`distanceClassCount`,`timeClassCount`,`edgeCorrection`,`permutationCount`,`output`],[`d`,`statistics`,`summary`,`permutationMean`,`permutationStandardDeviation`,`k`,`spatialK`,`temporalK`,`status`]),this.id=t.id??`space-time-diggle-test`,this.props=t;let{id:n}=this,{output:r}=t;this.spatialContext=f(n,t.spatialContext,{...p,measure:`area`}),this.temporalContext=t.temporalContext&&_(n,t.temporalContext,{encodings:[`float32-relative`]}),this.edgeCorrection=t.edgeCorrection??`isotropic`,e(n,[`none`,`isotropic`].includes(this.edgeCorrection),`edgeCorrection must be 'none' or 'isotropic'`);let i=x(n,{positions:t.positions,parameters:t.parameters,parameterLength:11,gridSize:t.gridSize,mask:t.mask});s(t.times,[`float32`],`${n} times`),e(n,t.times.length===i,`times length must equal positions length`),s(t.randomParameters,[`uint32`],`${n} randomParameters`),e(n,t.randomParameters.length>=2,`randomParameters must hold 2 uint32 words`),a(n,`distanceClassCount`,t.distanceClassCount,1,64),a(n,`timeClassCount`,t.timeClassCount,1,64),a(n,`permutationCount`,t.permutationCount,1,999);let o=t.distanceClassCount*t.timeClassCount;e(n,o*2<=2048&&(o+t.distanceClassCount)*3<=2048,`distanceClassCount * timeClassCount is too large for the pair histogram (${o} classes)`),this.batchSize=Math.min(t.permutationCount,Math.floor(b/2/o),Math.floor(c/4/i)),a(n,`permutation batch size for this row count`,this.batchSize,1);let m=Math.ceil(t.permutationCount/this.batchSize);this.estimatedCommandNodeCount=G+m*K,u(n,this.estimatedCommandNodeCount,l);let h={d:o,statistics:t.permutationCount+1,summary:11,permutationMean:o,permutationStandardDeviation:o,k:o,spatialK:t.distanceClassCount,temporalK:t.timeClassCount,status:1},g=[];for(let[t,i]of Object.entries(r))i&&(s(i,[t===`status`?`uint32`:`float32`],`${n} output.${t}`),e(n,i.length>=h[t],`output.${t} must hold ${h[t]} rows`),g.push(i));e(n,new Set(g.map(e=>e.buffer)).size===g.length,`outputs must use separate buffers`),d(n,g,[t.positions,t.times,t.mask,t.parameters,t.randomParameters])}getCommandNodes(e){let{id:s,props:c}=this,{output:l,distanceClassCount:d,timeClassCount:f,permutationCount:p}=c,_=c.positions.length;D(s,e.device,_),i(s,e,[c.positions,c.times,c.mask,c.parameters,c.randomParameters,...Object.values(l)]);let b=d*f,x=c.gridSize[0]*c.gridSize[1],T=this.edgeCorrection===`isotropic`,O=Math.min(this.batchSize,Math.floor(o(e.device,4)/_));a(s,`permutation batch size for this row count`,O,1),u(s,G+Math.ceil(p/O)*K);let A=(n,r)=>t(e,`${s}-${n}`,`float32`,Math.max(r,1)),j=l.k??A(`k`,b),M=l.spatialK??A(`spatial-k`,d),N=l.temporalK??A(`temporal-k`,f),P=k(e,{id:s,operation:U,positions:c.positions,times:c.times,mask:c.mask,parameters:c.parameters,gridSize:c.gridSize,distanceClassCount:d,timeClassCount:f,edgeCorrection:this.edgeCorrection,tieRule:`splancs`,k:j,spatialK:M,temporalK:N,d:l.d,status:l.status}),F=[...P.nodes],{inputs:I}=P,L=`
const DISTANCE_CLASS_COUNT: u32 = ${d}u;
const TIME_CLASS_COUNT: u32 = ${f}u;
const BINS: u32 = ${b}u;
const PERMUTATION_COUNT: u32 = ${p}u;
const PERMUTATION_ROW_COUNT: u32 = ${_}u;
const WEIGHT_SCALE: f32 = ${E}.0;
const WEIGHT_CAP: f32 = 100.0;
const EDGE_ISOTROPIC: bool = ${T};
`,R=t(e,`${s}-indexed-rows`,`uint32`,_),z=t(e,`${s}-row-ranks`,`uint32`,_),B=t(e,`${s}-rank-rows`,`uint32`,_);F.push(r(e,{id:`${s}-indexed-rows`,operation:U,variant:`indexed-rows`,bindings:[{name:`cellKeys`,view:I.cellKeys,type:`u32`,access:`read`},{name:`indexedRows`,view:R,type:`u32`,access:`read_write`}],invocationCount:_,declarations:`const CELL_COUNT: u32 = ${x}u;`,body:`indexedRows[indexedRowsOffset + index] = select(0u, 1u, cellKeys[cellKeysOffset + index] < CELL_COUNT);`}),...new n({id:`${s}-row-rank-scan`,input:R,output:z,mode:`exclusive`}).getCommandNodes(e),r(e,{id:`${s}-rank-rows`,operation:U,variant:`rank-rows`,bindings:[{name:`indexedRows`,view:R,type:`u32`,access:`read`},{name:`rowRanks`,view:z,type:`u32`,access:`read`},{name:`rankRows`,view:B,type:`u32`,access:`read_write`}],invocationCount:_,body:`if (indexedRows[indexedRowsOffset + index] != 0u) {
    rankRows[rankRowsOffset + rowRanks[rowRanksOffset + index]] = index;
  }`}));let V=A(`simulated-k`,p*b),H=Math.ceil(_/64);for(let t=0;t<p;t+=O){let n=Math.min(O,p-t),i=`${s}-batch-${t}`,a=`${L}
const BATCH_START: u32 = ${t}u;
const BATCH_SIZE: u32 = ${n}u;`,o=A(`batch-${t}-times`,n*_);F.push(r(e,{id:`${i}-times`,operation:U,variant:`permuted-times`,bindings:[{name:`times`,view:c.times,type:`f32`,access:`read`},{name:`indexedRows`,view:R,type:`u32`,access:`read`},{name:`rowRanks`,view:z,type:`u32`,access:`read`},{name:`rankRows`,view:B,type:`u32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`randomParameters`,view:c.randomParameters,type:`u32`,access:`read`},{name:`permutedTimes`,view:o,type:`f32`,access:`read_write`}],invocationCount:n*H*64,workgroupSize:64,guardIndex:!1,declarations:`${h}
${g(m.spaceTimeDiggleShuffle.id)}
${a}
const CELL_COUNT: u32 = ${x}u;
const GROUPS_PER_PERMUTATION: u32 = ${H}u;
${S}`,body:`let workgroup = index / 64u;
  let localPermutation = workgroup / GROUPS_PER_PERMUTATION;
  let row = (workgroup - localPermutation * GROUPS_PER_PERMUTATION) * 64u + localInvocationIndex;
  let includedCount = cellOffsets[cellOffsetsOffset + CELL_COUNT];
  let running = localPermutation < BATCH_SIZE;
  if (running) {
    loadSwapOrNotRounds(vec2<u32>(randomParameters[randomParametersOffset], randomParameters[randomParametersOffset + 1u]),
      BATCH_START + localPermutation + 1u, includedCount, localInvocationIndex, 64u);
  }
  workgroupBarrier();
  if (running && row < PERMUTATION_ROW_COUNT) {
    var value = getQuietNaN(row);
    if (indexedRows[indexedRowsOffset + row] != 0u) {
      value = times[timesOffset + rankRows[rankRowsOffset + getSwapOrNotPermutationIndex(rowRanks[rowRanksOffset + row], includedCount)]];
    }
    permutedTimes[permutedTimesOffset + localPermutation * PERMUTATION_ROW_COUNT + row] = value;
  }`}));let l=v(e,{id:`${i}-histogram`,operation:U,positions:c.positions,parameters:c.parameters,gridSize:c.gridSize,sortedRows:I.sortedRows,cellOffsets:I.cellOffsets,slotCount:n*b,channelCount:2,pairOrder:`ordered`,extraBindings:[{name:`permutedTimes`,view:o,type:`f32`,access:`read`}],declarations:`${a}
${w}${C}`,focusPrologue:`let timeStart = readParameter(7u);
    let timeEnd = readParameter(8u);
    let maximumDistance = readParameter(5u);
    let maximumTimeLag = readParameter(6u);
    let focusUsable = isFiniteValue(maximumDistance) && maximumDistance > 0.0 &&
      isFiniteValue(maximumTimeLag) && maximumTimeLag > 0.0;
    let left = x - lattice.minimumX;
    let bottom = y - lattice.minimumY;
    let right = lattice.maximumX - x;
    let top = lattice.maximumY - y;`,pairAction:`if (!focusUsable) { continue; }
            // The class of splancs iplace; the last class is open above (sj .ge. smax is dropped).
            let distanceClass = getSpaceTimeSplancsClass(pairDistance, maximumDistance, DISTANCE_CLASS_COUNT);
            if (distanceClass >= DISTANCE_CLASS_COUNT) { continue; }
            let spatialWeight = select(1.0, getSpaceTimeSpatialWeight(left, bottom, right, top, pairDistance), EDGE_ISOTROPIC);
            for (var permutation = 0u; permutation < BATCH_SIZE; permutation++) {
              let timeBase = permutedTimesOffset + permutation * PERMUTATION_ROW_COUNT;
              let focusTime = permutedTimes[timeBase + focus];
              let timeLag = abs(permutedTimes[timeBase + neighbor] - focusTime);
              let lagClass = getSpaceTimeSplancsClass(timeLag, maximumTimeLag, TIME_CLASS_COUNT);
              if (lagClass >= TIME_CLASS_COUNT) { continue; }
              let temporalWeight = select(1.0, getSpaceTimeSplancsTemporalWeight(timeLag, min(focusTime - timeStart, timeEnd - focusTime)), EDGE_ISOTROPIC);
              accumulateScaled((permutation * DISTANCE_CLASS_COUNT + distanceClass) * TIME_CLASS_COUNT + lagClass, 0u, 1u, spatialWeight * temporalWeight * WEIGHT_SCALE);
            }`});F.push(...l.nodes),F.push(r(e,{id:`${i}-finish`,operation:U,variant:`batch-finish`,bindings:[{name:`accumulators`,view:l.accumulators,type:`u32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`parameters`,view:c.parameters,type:`f32`,access:`read`},{name:`simulatedK`,view:V,type:`f32`,access:`read_write`}],invocationCount:n*b,declarations:`${S}
${a}
const CELL_COUNT: u32 = ${x}u;
const LARGE_UNIT: f32 = 4096.0;
${y(`accumulators`,2,``,n*b)}`,body:`let includedCount = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);
  let area = (parameters[parametersOffset + 2u] - parameters[parametersOffset]) *
    (parameters[parametersOffset + 3u] - parameters[parametersOffset + 1u]);
  let duration = parameters[parametersOffset + 8u] - parameters[parametersOffset + 7u];
  let defined = includedCount >= 2.0 && isFiniteValue(area) && area > 0.0 &&
    isFiniteValue(duration) && duration > 0.0 && !readPairOverflow();
  let localPermutation = index / BINS;
  let bin = index % BINS;
  let distanceIndex = bin / TIME_CLASS_COUNT;
  let lagIndex = bin % TIME_CLASS_COUNT;
  var sum = 0.0;
  for (var firstIndex = 0u; firstIndex <= distanceIndex; firstIndex++) {
    for (var secondIndex = 0u; secondIndex <= lagIndex; secondIndex++) {
      let slot = localPermutation * BINS + firstIndex * TIME_CLASS_COUNT + secondIndex;
      sum += readPairAccumulator(slot, 0u) + readPairAccumulator(slot, 1u) * LARGE_UNIT;
    }
  }
  simulatedK[simulatedKOffset + (BATCH_START + localPermutation) * BINS + bin] =
    select(getQuietNaN(index), area * duration / (includedCount * (includedCount - 1.0)) * sum / WEIGHT_SCALE, defined);`}))}let W=`${S}
${L}`;if(l.permutationMean||l.permutationStandardDeviation){let t=l.permutationMean??A(`permutation-mean`,b),n=l.permutationStandardDeviation??A(`permutation-standard-deviation`,b);F.push(r(e,{id:`${s}-permutation-moments`,operation:U,variant:`permutation-moments`,bindings:[{name:`simulatedK`,view:V,type:`f32`,access:`read`},{name:`spatialK`,view:M,type:`f32`,access:`read`},{name:`temporalK`,view:N,type:`f32`,access:`read`},{name:`permutationMean`,view:t,type:`f32`,access:`read_write`},{name:`permutationStandardDeviation`,view:n,type:`f32`,access:`read_write`}],invocationCount:b,declarations:W,body:`// Capacity-bounded loops over the permutations (at most 999).
  var sum = 0.0;
  for (var permutation = 0u; permutation < PERMUTATION_COUNT; permutation++) {
    sum += simulatedK[simulatedKOffset + permutation * BINS + index];
  }
  let mean = sum / f32(PERMUTATION_COUNT);
  var squares = 0.0;
  for (var permutation = 0u; permutation < PERMUTATION_COUNT; permutation++) {
    let deviation = simulatedK[simulatedKOffset + permutation * BINS + index] - mean;
    squares += deviation * deviation;
  }
  let product = spatialK[spatialKOffset + index / TIME_CLASS_COUNT] * temporalK[temporalKOffset + index % TIME_CLASS_COUNT];
  permutationMean[permutationMeanOffset + index] = mean - product;
  permutationStandardDeviation[permutationStandardDeviationOffset + index] =
    select(getQuietNaN(index), sqrt(squares / f32(PERMUTATION_COUNT - 1u)), PERMUTATION_COUNT > 1u);`}))}return F.push(r(e,{id:`${s}-statistics`,operation:U,variant:`statistics`,bindings:[{name:`d`,view:l.d,type:`f32`,access:`read`},{name:`simulatedK`,view:V,type:`f32`,access:`read`},{name:`spatialK`,view:M,type:`f32`,access:`read`},{name:`temporalK`,view:N,type:`f32`,access:`read`},{name:`statistics`,view:l.statistics,type:`f32`,access:`read_write`}],invocationCount:p+1,declarations:W,body:`// Row 0 is the observed pattern, row p the permutation p - 1.
  var total = 0.0;
  var finiteClasses = 0u;
  for (var bin = 0u; bin < BINS; bin++) {
    var value = d[dOffset + bin];
    if (index > 0u) {
      let product = spatialK[spatialKOffset + bin / TIME_CLASS_COUNT] * temporalK[temporalKOffset + bin % TIME_CLASS_COUNT];
      value = simulatedK[simulatedKOffset + (index - 1u) * BINS + bin] - product;
    }
    if (isFiniteValue(value)) {
      total += value;
      finiteClasses++;
    }
  }
  // The sum is over every class; one that is not finite makes the statistic undefined.
  statistics[statisticsOffset + index] = select(getQuietNaN(index), total, finiteClasses == BINS);`}),r(e,{id:`${s}-summary`,operation:U,variant:`summary`,bindings:[{name:`statistics`,view:l.statistics,type:`f32`,access:`read`},{name:`d`,view:l.d,type:`f32`,access:`read`},{name:`cellOffsets`,view:I.cellOffsets,type:`u32`,access:`read`},{name:`summary`,view:l.summary,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${W}
const CELL_COUNT: u32 = ${x}u;`,body:`let observed = statistics[statisticsOffset];
  let defined = isFiniteValue(observed);
  var greater = 0u;
  var lesser = 0u;
  var sum = 0.0;
  for (var permutation = 1u; permutation <= PERMUTATION_COUNT; permutation++) {
    let value = statistics[statisticsOffset + permutation];
    if (value >= observed) { greater++; }
    if (value <= observed) { lesser++; }
    sum += value;
  }
  let count = f32(PERMUTATION_COUNT);
  let mean = sum / count;
  var squares = 0.0;
  for (var permutation = 1u; permutation <= PERMUTATION_COUNT; permutation++) {
    let deviation = statistics[statisticsOffset + permutation] - mean;
    squares += deviation * deviation;
  }
  let variance = select(0.0, squares / (count - 1.0), PERMUTATION_COUNT > 1u);
  var usedClasses = 0u;
  for (var bin = 0u; bin < BINS; bin++) {
    if (isFiniteValue(d[dOffset + bin])) { usedClasses++; }
  }
  let nan = getQuietNaN(0u);
  let pGreater = f32(greater + 1u) / (count + 1.0);
  let pLesser = f32(lesser + 1u) / (count + 1.0);
  summary[summaryOffset] = observed;
  summary[summaryOffset + 1u] = select(nan, mean, defined);
  summary[summaryOffset + 2u] = select(nan, variance, defined);
  summary[summaryOffset + 3u] = select(nan, f32(greater), defined);
  summary[summaryOffset + 4u] = select(nan, f32(lesser), defined);
  summary[summaryOffset + 5u] = select(nan, pGreater, defined);
  summary[summaryOffset + 6u] = select(nan, pLesser, defined);
  summary[summaryOffset + 7u] = select(nan, min(1.0, 2.0 * min(pGreater, pLesser)), defined);
  summary[summaryOffset + 8u] = select(nan, (observed - mean) / sqrt(variance), defined && variance > 0.0);
  summary[summaryOffset + 9u] = f32(usedClasses);
  summary[summaryOffset + 10u] = f32(cellOffsets[cellOffsetsOffset + CELL_COUNT]);`})),F}},Y=6,X=99,Z=121,Q=160,ee=24,$=[.08,.04,.92,.22];function te({world:e}){let t=M([0,.26,e.width*.6,e.height]),n=[1/0,1/0,-1/0,-1/0];for(let e=0;e<t.count;e++){let r=t.positions[e*2],i=t.positions[e*2+1];n=[Math.min(n[0],r),Math.min(n[1],i),Math.max(n[2],r),Math.max(n[3],i)]}return{...t,worldWidth:e.width,bounds:n,table:z(Y,Y,[e.width*.6,.3,e.width*.96,.94])}}var ne=A({parameters:H,caption:`Kīlauea summit earthquakes, 2018: standardized D(u, v) against 99 time permutations; rows distance (near at top), columns time lag; bars are U, the sum of the unstandardized D over all classes, under the permutations, the solid tick the observed U.`,createInputs:te,build(e,t){let n=e.allocate(`times`,`float32`,t.count),r=e.allocate(`parameters`,`float32`,11),i=e.allocate(`d`,`float32`,36),a=e.allocate(`permutation-mean`,`float32`,36),o=e.allocate(`permutation-deviation`,`float32`,36),s=e.allocate(`statistics`,`float32`,100),c=e.allocate(`summary`,`float32`,11);e.graph.add(new J({positions:e.upload(`positions-input`,`float32x2`,t.positions).view,times:n.view,parameters:r.view,randomParameters:e.upload(`random-parameters`,`uint32`,q(11)).view,gridSize:[16,16],distanceClassCount:Y,timeClassCount:Y,permutationCount:X,output:{d:i.view,statistics:s.view,summary:c.view,permutationMean:a.view,permutationStandardDeviation:o.view}}));let l=e.allocate(`residual`,`float32`,36);P(e,{id:`diggle-residual`,invocationCount:36,bindings:[{name:`d`,buffer:i,access:`read`},{name:`mean`,buffer:a,access:`read`},{name:`deviation`,buffer:o,access:`read`},{name:`residual`,buffer:l,access:`read_write`}],body:`let spread = deviation[deviationOffset + index];
  var notANumberBits = 0x7fc00000u;
  let value = (d[dOffset + index] - mean[meanOffset + index]) / spread;
  residual[residualOffset + index] = select(bitcast<f32>(notANumberBits), value, spread > 0.0);`});let u=I(e,t.table);return{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),residual:l,d:i,statistics:s,panel:B(e,$,{width:t.worldWidth,height:1}),bins:e.allocate(`bins`,`float32`,ee),summary:c,tablePositions:u.positions,tableIndices:u.indices,tableOwners:u.owners},update:e=>{n.write(j(t.days,e.observedShare)),r.write(T({bounds:t.bounds,maximumDistance:e.maximumDistance/t.kilometersPerUnit,maximumTimeLag:e.maximumTimeLag,timeWindow:[0,Z]}))}}},interaction:{kind:`probe`,hint:`hover a table cell`,rest:[.66,.2],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let{table:o}=t,s=R(o,e.x,e.y),c=[{shape:`box`,...L(o,s.row,s.column)}],l=j(t.days,r.observedShare),u=r.maximumDistance/Y/t.kilometersPerUnit,d=r.maximumTimeLag/Y,f=(e,t)=>Math.max(0,Math.ceil(e/t)-1),p=0;for(let e=0;e<t.count;e++)for(let n=e+1;n<t.count;n++)f(Math.hypot(t.positions[e*2]-t.positions[n*2],t.positions[e*2+1]-t.positions[n*2+1]),u)===s.row&&f(Math.abs(l[e]-l[n]),d)===s.column&&(p++,p>Q||c.push({shape:`line`,from:[t.positions[e*2],t.positions[e*2+1]],to:[t.positions[n*2],t.positions[n*2+1]]}));let m=a(n.summary),h=F({histogram:n.bins,samples:a(n.statistics),start:1,sampleCount:X,observed:m?.[W.observed]??NaN,rectangle:$,world:i});c.push(...h.glyphs);let g=a(n.residual)?.[s.index],_=(s.row+1)*r.maximumDistance/Y,v=(s.column+1)*r.maximumTimeLag/Y;return{focus:s.index,glyphs:c,readout:`z ${N(g,1)} at ${_.toFixed(1)} km, ${v.toFixed(1)} d · ${p} pairs · U (all classes) p ${N(m?.[W.pseudoPGreater],2)}`}}},draw:({inputs:e,outputs:t,theme:n})=>[V(t.panel,n),{layer:`chart`,kind:`bars`,values:t.bins,range:[0,1],rectangle:$,color:[...n.categories[0],.9]},{layer:`dots`,context:!0,positions:t.positions,radius:2.5},{layer:`polygons`,positions:t.tablePositions,indices:t.tableIndices,owners:t.tableOwners,values:t.residual,triangleCount:e.table.triangleCount,ramp:`diverging`,range:[-4,4]}]});export{ne as default};