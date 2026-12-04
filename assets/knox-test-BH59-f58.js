import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,a as n,c as r,f as i,g as a,h as o,i as s,l as c,m as l,n as u,o as d,p as f,r as p,s as m,t as h,u as g,v as _}from"./space-time-kernels-DbCfvetc.js";import{t as ee}from"./spatial-weights-suppression-Oeo1DgCV.js";import{n as v}from"./space-time-construction-BJSuwavF.js";import{a as y,i as b,n as x,r as S}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as C}from"./philox-random-CF1QEW4n.js";import{d as w}from"./construction-snapshot-DoJVhTks.js";import{t as T}from"./gpu-sort-DJW-ayr2.js";import{s as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as te,_ as D,j as O,w as k}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as A}from"./spatial-weights-PUAK1p6Y.js";import{a as j,t as M}from"./wgsl-common-BKrfDSni.js";import{n as N}from"./define-run-CmSjKmXo.js";import{h as P}from"./inputs-whB07slW.js";import{n as F,t as I}from"./permutation-chart-Bi1ASSDk.js";import{c as L,h as R,l as z,n as B,u as V}from"./point-field-B6LCH9wV.js";import{Br as H}from"./entry-preview-BpX85BBF.js";var U=`GPUKnoxTest`,W=class{id;props;rows;constructor(t){t=v(t,[`id`,`pairs`,`times`,`parameters`,`maximumPermutations`,`stopAfterExceedances`,`output`],`pairs`);let n=t.id??`knox-test`;this.id=n,this.props=t,this.rows=A(n,t.pairs,`pairs`),O(t.times,[`float32`],`${n} times`),O(t.parameters,[`uint32`],`${n} parameters`),O(t.output.statistics,[`uint32`],`${n} output.statistics`),O(t.output.summary,[`float32`],`${n} output.summary`),D(n,`pairs rowCount`,this.rows,2,p),e(n,t.times.length===this.rows,`times needs one row per pairs row`),e(n,t.parameters.length>=4,`parameters needs 4 words`),D(n,`maximumPermutations`,t.maximumPermutations,1,u),e(n,t.output.statistics.length>=t.maximumPermutations+1,`output.statistics needs maximumPermutations + 1 rows`),o(n,t.stopAfterExceedances,t.maximumPermutations,t.output.permutationCount),e(n,t.output.summary.length>=12,`output.summary needs 12 rows`),S(this.id,this.props.output),y(this.id,[{summary:t.output.summary,permutationCount:t.output.permutationCount}]),k(n,[t.output.statistics,t.output.summary,t.output.permutationCount],[t.times,t.parameters,t.pairs.offsets,t.pairs.neighbors,t.pairs.weights,t.pairs.status?.overflow,t.pairs.status?.candidateOverflow]),e(n,!(t.output.statistics.buffer===t.output.summary.buffer||t.output.permutationCount&&(t.output.permutationCount.buffer===t.output.statistics.buffer||t.output.permutationCount.buffer===t.output.summary.buffer)),`outputs must use separate buffers`)}getInferenceMetadata(e,n=`pseudoPGreater`){return t(`knox`,e,this.props.maximumPermutations,this.props.stopAfterExceedances,n)}getCommandNodes(e){x(e,this.id,this.props);let{id:t,props:a,rows:o}=this,{pairs:u,times:p,parameters:_,maximumPermutations:v}=a,{statistics:y,summary:S}=a.output;te(t,e,[u.offsets,u.neighbors,u.weights,p,_,y,S,...a.output.permutationCount?[a.output.permutationCount]:[]]);let[D,O]=d(o),k=v+1,A=r(D),N=m(o,v,D,O),P=(n,r)=>w(e,`${t}-${n}`,`uint32`,r),F=a.stopAfterExceedances,I=F!==void 0,L=l(k),R=I?L:k;b(e,t,{"permutation partials":R*D*4,"row scratch":o*4,"pair mask":u.neighbors.length*4,...I?{"stopping state":32,"stopping dispatch":24}:{}});let z=I?i(e,t):void 0,B=z?[{name:`state`,view:z,type:`u32`,access:`read`}]:[],V=I?`\nconst BATCH_SIZE: u32 = ${L}u;`:``,H=P(`sort-keys`,o),W=P(`sort-indices`,o),G=P(`sorted-keys`,o),K=P(`sorted-indices`,o),q=P(`time-close`,2),J=P(`partials`,R*D),Y=P(`pair-partials`,D),X=P(`pair-mask`,u.neighbors.length),Z=`
${j}${M}`,Q=n=>E(e,{id:n?.id??`${t}-partials`,operation:U,variant:`partials`,bindings:[{name:`offsets`,view:u.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:u.neighbors,type:`u32`,access:`read`},{name:`pairMask`,view:X,type:`u32`,access:`read`},{name:`times`,view:p,type:`f32`,access:`read`},{name:`parameters`,view:_,type:`u32`,access:`read`},...B,{name:`partials`,view:J,type:`u32`,access:`read_write`},{name:`pairPartials`,view:Y,type:`u32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,workgroupSize:64,invocationCount:R*A*64,guardIndex:!1,declarations:`${N}
${c(D,C.knoxTestShuffle.id)}
const SLOT_COUNT: u32 = ${R}u;${V}`,body:`${I?h:s}
  var count = 0u;
  var pairCount = 0u;
  if (runsSlot) {
    let threshold = readTimeThreshold();
    for (var row = block; row < ROWS; row += BLOCKS) {
      let time = times[timesOffset + getPermutedRow(row, slot)];
      for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
        let other = neighbors[neighborsOffset + entry];
        if (pairMask[pairMaskOffset + entry] != 0u) {
          pairCount++;
          let otherTime = times[timesOffset + getPermutedRow(other, slot)];
          if (abs(time - otherTime) <= threshold) {
            count++;
          }
        }
      }
    }
  }
  if (block < BLOCKS) {
    partials[partialsOffset + block * SLOT_COUNT + ${I?`localSlot`:`slot`}] = count;
  }
  if (slot == 0u && block < BLOCKS) {
    pairPartials[pairPartialsOffset + block] = pairCount;
  }`}),$=n=>E(e,{id:n?.id??`${t}-reduce`,operation:U,variant:`reduce`,bindings:[{name:`parameters`,view:_,type:`u32`,access:`read`},...B,{name:`partials`,view:J,type:`u32`,access:`read`},{name:`statistics`,view:y,type:`u32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,...I?{workgroupSize:64,invocationCount:L}:{invocationCount:y.length},declarations:`${N}
const SLOT_COUNT: u32 = ${R}u;${V}`,body:I?`let slot = state[stateOffset] * BATCH_SIZE + index;
  if (slot <= readPermutationCount()) {
    var total = 0u;
    for (var block = 0u; block < BLOCKS; block++) {
      total += partials[partialsOffset + block * SLOT_COUNT + index];
    }
    statistics[statisticsOffset + slot] = total;
  }`:`var total = 0u;
  if (index <= readPermutationCount()) {
    for (var block = 0u; block < BLOCKS; block++) {
      total += partials[partialsOffset + block * SLOT_COUNT + index];
    }
  }
  statistics[statisticsOffset + index] = total;`}),ne=I&&z?f(e,{id:t,operation:U,stopAfterExceedances:F,slotCount:k,groupsPerSlot:A,workgroupSize:64,statisticType:`u32`,parameters:_,statistics:y,state:z,common:N,createPartialsNode:Q,createReduceNode:$}):[];return[E(e,{id:`${t}-keys`,operation:U,variant:`keys`,bindings:[{name:`times`,view:p,type:`f32`,access:`read`},{name:`sortKeys`,view:H,type:`u32`,access:`read_write`},{name:`sortIndices`,view:W,type:`u32`,access:`read_write`}],invocationCount:o,declarations:Z,body:`sortKeys[sortKeysOffset + index] = getOrderedKey(times[timesOffset + index]);
  sortIndices[sortIndicesOffset + index] = index;`}),...new T({id:`${t}-sort`,keys:H,values:W,outputKeys:G,outputValues:K}).getCommandNodes(e),E(e,{id:`${t}-clear-close`,operation:U,variant:`clear-close`,bindings:[{name:`timeClose`,view:q,type:`u32`,access:`read_write`}],invocationCount:2,body:`timeClose[timeCloseOffset + index] = 0u;`}),E(e,{id:`${t}-count-close`,operation:U,variant:`count-close`,bindings:[{name:`sortedKeys`,view:G,type:`u32`,access:`read`},{name:`parameters`,view:_,type:`u32`,access:`read`},{name:`timeClose`,view:q,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,workgroupSize:256,guardIndex:!1,declarations:`${Z}
const ROWS: u32 = ${o}u;
var<workgroup> groupLow: atomic<u32>;
var<workgroup> groupCarry: atomic<u32>;`,body:`if (index < ROWS) {
    let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
    let time = decodeOrderedKey(sortedKeys[sortedKeysOffset + index]);
    var low = index + 1u;
    var high = ROWS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (abs(decodeOrderedKey(sortedKeys[sortedKeysOffset + middle]) - time) <= threshold) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    let close = low - (index + 1u);
    if (close > 0u) {
      let previous = atomicAdd(&groupLow, close);
      if (previous + close < previous) {
        atomicAdd(&groupCarry, 1u);
      }
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let groupTotal = atomicLoad(&groupLow);
    var carries = atomicLoad(&groupCarry);
    if (groupTotal > 0u) {
      let previous = atomicAdd(&timeClose[timeCloseOffset], groupTotal);
      if (previous + groupTotal < previous) {
        carries++;
      }
    }
    if (carries > 0u) {
      atomicAdd(&timeClose[timeCloseOffset + 1u], carries);
    }
  }`}),n(e,{id:t,operation:U,rows:o,offsets:u.offsets,neighbors:u.neighbors,pairMask:X}),...I?ne:[Q(),$()],E(e,{id:`${t}-summary`,operation:U,variant:`summary`,bindings:[{name:`parameters`,view:_,type:`u32`,access:`read`},{name:`statistics`,view:y,type:`u32`,access:`read`},{name:`pairPartials`,view:Y,type:`u32`,access:`read`},{name:`timeClose`,view:q,type:`u32`,access:`read`},{name:`summary`,view:S,type:`f32`,access:`read_write`},...B,...a.output.permutationCount?[{name:`permutationsUsed`,view:a.output.permutationCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:N,body:`var pairTotal = 0u;
  for (var block = 0u; block < BLOCKS; block++) {
    pairTotal += pairPartials[pairPartialsOffset + block];
  }
  let observedPairs = f32(pairTotal);
  let timeClosePairs = f32(timeClose[timeCloseOffset + 1u]) * 4294967296.0 + f32(timeClose[timeCloseOffset]);
  let allPairs = f32(ROWS) * f32(ROWS - 1u) * 0.5;
  let expected = observedPairs * timeClosePairs / allPairs;
  ${g(`u32`,F)}`}),...ee(e,t,U,a.pairs,{statistics:a.output.statistics,summary:a.output.summary,permutationCount:a.output.permutationCount},{summary:12,permutationCount:1,statistics:a.maximumPermutations+1})]}},G=499,K=24,q=[.08,.04,.92,.22],J=N({parameters:H,caption:`Space–time proximity of Kīlauea earthquakes against permuted origin times.`,createInputs:({random:e,world:t})=>L(e,t),build(e,t,n){let r=B(t.positions,n.radius),i=e.allocate(`times`,`float32`,t.count),a=e.allocate(`parameters`,`uint32`,4),o=e.allocate(`statistics`,`uint32`,500),s=e.allocate(`summary`,`float32`,12);return e.graph.add(new W({pairs:P(e,r.weights),times:i.view,parameters:a.view,maximumPermutations:G,output:{statistics:o.view,summary:s.view}})),{outputs:{times:i,summary:s,statistics:o,graph:r,bins:e.allocate(`bins`,`float32`,K),positions:e.upload(`positions`,`float32x2`,t.drawnPositions)},update:e=>{i.write(V(t,e.clustering)),a.write(_({seed:1,permutationCount:e.permutationCount,timeThreshold:e.timeThreshold}))}}},rebuildOn:[`radius`],interaction:{kind:`probe`,hint:`hover an event`,rest:[.5,.4],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:o}){let s=o(n.summary),c=o(n.statistics),l=s?.[a.observed]??NaN,u=s?.[a.pseudoPGreater],{glyphs:d}=F({histogram:n.bins,samples:c,start:1,sampleCount:r.permutationCount,observed:l,rectangle:q,world:i,pseudoP:u}),f=`Knox ${Number.isFinite(l)?l:`…`} · p ${u===void 0?`…`:u.toFixed(2)}`,p=R(t,e);if(p<0)return{glyphs:d,readout:f};let m=V(t,r.clustering),h=z(t.drawnPositions,n.graph.weights,p,m,r.timeThreshold);return{glyphs:[...d,...h.glyphs],readout:`${h.closeCount} of ${h.neighborCount} within ${r.timeThreshold} d and ${r.radius} km · ${f}`}}},draw:({outputs:e,theme:t,world:n})=>[{layer:`dots`,positions:e.positions,values:e.times,range:[0,120],radius:4},{layer:`chart`,kind:`bars`,values:e.bins,range:[0,1],rectangle:q,color:[...t.categories[0],.9]},{layer:`text`,...I({histogram:e.bins,rectangle:q,world:n,statistic:`Knox count`,decimals:0})}]});export{J as default};