import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,c as n,f as r,g as i,h as a,i as o,l as s,m as c,n as l,o as u,p as d,r as f,s as p,t as m,u as h,v as g}from"./space-time-kernels-DbCfvetc.js";import{t as _}from"./spatial-weights-suppression-Oeo1DgCV.js";import{n as v}from"./space-time-construction-BJSuwavF.js";import{a as y,n as b,r as x}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as S}from"./philox-random-CF1QEW4n.js";import{d as C}from"./construction-snapshot-DoJVhTks.js";import{t as w}from"./gpu-sort-DJW-ayr2.js";import{s as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as E,D,_ as O,j as k,w as A}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as j}from"./spatial-weights-PUAK1p6Y.js";import{i as M,n as N}from"./space-time-bands-Ceg6uaWs.js";import{a as ee}from"./wgsl-common-BKrfDSni.js";import{n as P}from"./define-run-CmSjKmXo.js";import{h as F,o as I}from"./inputs-whB07slW.js";import{M as L}from"./pointer-overlay-BrluZLp7.js";import{c as R,n as z,o as B,s as V}from"./events-DmGgYvpl.js";import{t as H}from"./permutation-chart-kwuPaoT7.js";import{n as U,t as W}from"./panel-BovyVgLI.js";import{_i as G}from"./entry-preview-BpX85BBF.js";var K=`GPUJacquezTest`,q=class{id;props;rows;temporalContext;constructor(t){t=v(t,[`id`,`neighbors`,`times`,`temporalContext`,`parameters`,`neighborCount`,`maximumPermutations`,`stopAfterExceedances`,`output`],`neighbors`);let n=t.id??`jacquez-test`;this.id=n,this.props=t,this.rows=j(n,t.neighbors,`neighbors`),k(t.times,[`float32`],`${n} times`),k(t.parameters,[`uint32`],`${n} parameters`),k(t.output.statistics,[`uint32`],`${n} output.statistics`),k(t.output.summary,[`float32`],`${n} output.summary`),this.temporalContext=M(n,t.temporalContext),O(n,`neighborCount`,t.neighborCount,1,256),e(n,this.rows>t.neighborCount,`neighbors rowCount needs more rows than neighborCount (${t.neighborCount})`),O(n,`neighbors rowCount`,this.rows,2,f),e(n,t.times.length===this.rows,`times needs one row per neighbors row`),e(n,t.parameters.length>=4,`parameters needs 4 words`),O(n,`maximumPermutations`,t.maximumPermutations,1,l),e(n,t.output.statistics.length>=t.maximumPermutations+1,`output.statistics needs maximumPermutations + 1 rows`),a(n,t.stopAfterExceedances,t.maximumPermutations,t.output.permutationCount),e(n,t.output.summary.length>=12,`output.summary needs 12 rows`),x(this.id,this.props.output),y(this.id,[{summary:t.output.summary,permutationCount:t.output.permutationCount}]),A(n,{"output.statistics":t.output.statistics,"output.summary":t.output.summary,"output.permutationCount":t.output.permutationCount},{times:t.times,parameters:t.parameters,"neighbors.offsets":t.neighbors.offsets,"neighbors.neighbors":t.neighbors.neighbors,"neighbors.weights":t.neighbors.weights,"neighbors.neighborCounts":t.neighbors.neighborCounts,"neighbors.distances":t.neighbors.distances,...Object.fromEntries(Object.entries(t.neighbors.status??{}).map(([e,t])=>[`neighbors.status.${e}`,t]))}),e(n,!(t.output.statistics.buffer===t.output.summary.buffer||t.output.permutationCount&&(t.output.permutationCount.buffer===t.output.statistics.buffer||t.output.permutationCount.buffer===t.output.summary.buffer)),`outputs must use separate buffers`)}getInferenceMetadata(e,n=`pseudoPGreater`){return{...t(`knox`,e,this.props.maximumPermutations,this.props.stopAfterExceedances,n),testedRowsDefinition:`all listed (event, spatial neighbor) entries, counted once each`}}getCommandNodes(e){b(e,this.id,this.props);let{id:t,props:i,rows:a}=this,{neighbors:l,times:f,parameters:g,maximumPermutations:v,neighborCount:y}=i,{statistics:x,summary:O}=i.output;D(t,e,[l.offsets,l.neighbors,l.weights,f,g,x,O,...i.output.permutationCount?[i.output.permutationCount]:[]]),E(e.device,t,`event-ranks`,a*8,`reduce the rows`),E(e.device,t,`entry-mask`,l.neighbors.length*4,`reduce the list capacity`);let[k,A]=u(a),j=v+1,M=n(k),P=p(a,v,k,A),F=(n,r)=>C(e,`${t}-${n}`,`uint32`,r),I=i.stopAfterExceedances,L=I!==void 0,R=c(j),z=L?R:j,B=L?r(e,t):void 0,V=B?[{name:`state`,view:B,type:`u32`,access:`read`}]:[],H=L?`\nconst BATCH_SIZE: u32 = ${R}u;`:``,U=F(`sort-keys`,a),W=F(`sort-indices`,a),G=F(`sorted-keys`,a),q=F(`sorted-indices`,a),J=F(`event-ranks`,a*2),Y=F(`entry-mask`,l.neighbors.length),X=F(`partials`,z*k),Z=F(`pair-partials`,k),Q=n=>T(e,{id:n?.id??`${t}-partials`,operation:K,variant:`partials`,bindings:[{name:`offsets`,view:l.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:l.neighbors,type:`u32`,access:`read`},{name:`entryMask`,view:Y,type:`u32`,access:`read`},{name:`eventRanks`,view:J,type:`u32`,access:`read`},{name:`parameters`,view:g,type:`u32`,access:`read`},...V,{name:`partials`,view:X,type:`u32`,access:`read_write`},{name:`pairPartials`,view:Z,type:`u32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,workgroupSize:64,invocationCount:z*M*64,guardIndex:!1,declarations:`${P}
${s(k,S.knoxTestShuffle.id)}
const SLOT_COUNT: u32 = ${z}u;
const NEAREST: u32 = ${y}u;${H}`,body:`${L?m:o}
  var count = 0u;
  var entryCount = 0u;
  if (runsSlot) {
    for (var row = block; row < ROWS; row += BLOCKS) {
      let start = eventRanks[eventRanksOffset + getPermutedRow(row, slot) * 2u + 1u];
      for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
        if (entryMask[entryMaskOffset + entry] != 0u) {
          entryCount++;
          let otherRank = eventRanks[eventRanksOffset + getPermutedRow(neighbors[neighborsOffset + entry], slot) * 2u];
          if (otherRank >= start && otherRank <= start + NEAREST) {
            count++;
          }
        }
      }
    }
  }
  if (block < BLOCKS) {
    partials[partialsOffset + block * SLOT_COUNT + ${L?`localSlot`:`slot`}] = count;
  }
  if (slot == 0u && block < BLOCKS) {
    pairPartials[pairPartialsOffset + block] = entryCount;
  }`}),$=n=>T(e,{id:n?.id??`${t}-reduce`,operation:K,variant:`reduce`,bindings:[{name:`parameters`,view:g,type:`u32`,access:`read`},...V,{name:`partials`,view:X,type:`u32`,access:`read`},{name:`statistics`,view:x,type:`u32`,access:`read_write`}],condition:n?.condition,extraResources:n?.extraResources,...L?{workgroupSize:64,invocationCount:R}:{invocationCount:x.length},declarations:`${P}
const SLOT_COUNT: u32 = ${z}u;${H}`,body:L?`let slot = state[stateOffset] * BATCH_SIZE + index;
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
  statistics[statisticsOffset + index] = total;`}),te=L&&B?d(e,{id:t,operation:K,stopAfterExceedances:I,slotCount:j,groupsPerSlot:M,workgroupSize:64,statisticType:`u32`,parameters:g,statistics:x,state:B,common:P,createPartialsNode:Q,createReduceNode:$}):[];return[T(e,{id:`${t}-keys`,operation:K,variant:`keys`,bindings:[{name:`times`,view:f,type:`f32`,access:`read`},{name:`sortKeys`,view:U,type:`u32`,access:`read_write`},{name:`sortIndices`,view:W,type:`u32`,access:`read_write`}],invocationCount:a,declarations:ee,body:`sortKeys[sortKeysOffset + index] = getOrderedKey(times[timesOffset + index]);
  sortIndices[sortIndicesOffset + index] = index;`}),...new w({id:`${t}-sort`,keys:U,values:W,outputKeys:G,outputValues:q}).getCommandNodes(e),T(e,{id:`${t}-rank`,operation:K,variant:`rank`,bindings:[{name:`sortedIndices`,view:q,type:`u32`,access:`read`},{name:`eventRanks`,view:J,type:`u32`,access:`read_write`}],invocationCount:a,body:`eventRanks[eventRanksOffset + sortedIndices[sortedIndicesOffset + index] * 2u] = index;`}),T(e,{id:`${t}-window`,operation:K,variant:`window`,bindings:[{name:`times`,view:f,type:`f32`,access:`read`},{name:`sortedIndices`,view:q,type:`u32`,access:`read`},{name:`eventRanks`,view:J,type:`u32`,access:`read_write`}],invocationCount:a,declarations:`const ROWS: u32 = ${a}u;
const NEAREST: u32 = ${y}u;`,body:`let time = times[timesOffset + index];
  var low = eventRanks[eventRanksOffset + index * 2u];
  var high = low;
  for (var step = 0u; step < NEAREST; step++) {
    var takeLow = false;
    if (low == 0u) {
      takeLow = false;
    } else if (high + 1u == ROWS) {
      takeLow = true;
    } else {
      let lowGap = time - times[timesOffset + sortedIndices[sortedIndicesOffset + low - 1u]];
      let highGap = times[timesOffset + sortedIndices[sortedIndicesOffset + high + 1u]] - time;
      takeLow = lowGap <= highGap;
    }
    if (takeLow) {
      low--;
    } else {
      high++;
    }
  }
  eventRanks[eventRanksOffset + index * 2u + 1u] = low;`}),N(e,{id:t,operation:K,rows:a,offsets:l.offsets,neighbors:l.neighbors,entryMask:Y}),...L?te:[Q(),$()],T(e,{id:`${t}-summary`,operation:K,variant:`summary`,bindings:[{name:`parameters`,view:g,type:`u32`,access:`read`},{name:`statistics`,view:x,type:`u32`,access:`read`},{name:`pairPartials`,view:Z,type:`u32`,access:`read`},{name:`summary`,view:O,type:`f32`,access:`read_write`},...V,...i.output.permutationCount?[{name:`permutationsUsed`,view:i.output.permutationCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:P,body:`var pairTotal = 0u;
  for (var block = 0u; block < BLOCKS; block++) {
    pairTotal += pairPartials[pairPartialsOffset + block];
  }
  let observedPairs = f32(pairTotal);
  let timeClosePairs = f32(ROWS) * ${y}.0;
  let expected = observedPairs * ${y}.0 / f32(ROWS - 1u);
  ${h(`u32`,I)}`}),..._(e,t,K,i.neighbors,{statistics:i.output.statistics,summary:i.output.summary,permutationCount:i.output.permutationCount},{summary:12,permutationCount:1,statistics:i.maximumPermutations+1})]}},J=499,Y=28,X=[.06,.04,.94,.22];function Z(e,t,n){let r=Array.from({length:e.length},(e,t)=>t).filter(e=>e!==t);return r.sort((n,r)=>Math.abs(e[n]-e[t])-Math.abs(e[r]-e[t])||n-r),new Set(r.slice(0,n))}var Q=P({parameters:G,caption:`Kīlauea summit earthquakes, May–August 2018, colored by day; bars are J under permuted times, the solid tick the observed J.`,createInputs:({world:e})=>({...z([0,.28,e.width,e.height]),worldWidth:e.width}),build(e,t,n){let r=I(t.positions,n.neighborCount),i=e.allocate(`times`,`float32`,t.count),a=e.allocate(`parameters`,`uint32`,4),o=e.allocate(`statistics`,`uint32`,500),s=e.allocate(`summary`,`float32`,12);return e.graph.add(new q({neighbors:F(e,r),times:i.view,parameters:a.view,neighborCount:n.neighborCount,maximumPermutations:J,output:{statistics:o.view,summary:s.view}})),{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),times:i,statistics:o,summary:s,weights:r,panel:U(e,X,{width:t.worldWidth,height:1}),bins:e.allocate(`bins`,`float32`,Y)},update:e=>{i.write(R(t.days,e.observedShare)),a.write(g({seed:3,permutationCount:e.permutationCount}))}}},rebuildOn:[`neighborCount`],buildCache:5,interaction:{kind:`probe`,hint:`hover an event`,rest:[.48,.3],resolve(e,{inputs:t,outputs:n,values:r,world:a,peek:o}){let s=o(n.summary),c=s?.[i.observed]??NaN,l=H({histogram:n.bins,samples:o(n.statistics),start:1,sampleCount:r.permutationCount,observed:c,rectangle:X,world:a}),u=`J ${B(c,0)} vs ${B(s?.[i.permutationMean],0)} · p ${B(s?.[i.pseudoPGreater],3)}`;if(e.y<.26)return{glyphs:l.glyphs,readout:u};let d=L(t.index,e.x,e.y,t.focus.row);if(t.focus.row=d,d<0)return{glyphs:l.glyphs,readout:u};let f=Z(R(t.days,r.observedShare),d,r.neighborCount),p=[t.positions[d*2],t.positions[d*2+1]],m=[...l.glyphs,{shape:`crosshair`,at:p,size:12}],h=0;for(let e of V(n.weights,d)){let n=f.has(e);n&&h++;let r=[t.positions[e*2],t.positions[e*2+1]];m.push({shape:`line`,from:p,to:r,dashed:!n},{shape:`dot`,at:r})}return{focus:d,glyphs:m,readout:`${h} of k ${r.neighborCount} also nearest in time · ${u}`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,positions:e.positions,values:e.times,range:[0,120],radius:3.5},W(e.panel,t),{layer:`chart`,kind:`bars`,values:e.bins,range:[0,1],rectangle:X,color:[...t.categories[0],.9]}]});export{Q as default};