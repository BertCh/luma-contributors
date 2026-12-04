import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./neighbor-search-parameters-DdzPmJPP.js";import{_ as n,l as r,n as i,o as a,r as o,s,v as c}from"./space-time-kernels-DbCfvetc.js";import{n as l}from"./space-time-construction-BJSuwavF.js";import{n as u,r as d}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as f}from"./philox-random-CF1QEW4n.js";import{d as p}from"./construction-snapshot-DoJVhTks.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as h,D as g,_,j as v,w as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as b}from"./spatial-weights-PUAK1p6Y.js";import{t as x}from"./spatial-weights-suppression-Oeo1DgCV.js";import{i as S,n as C}from"./space-time-bands-Ceg6uaWs.js";import{t as w}from"./gpu-neighbor-search-CG2NB6EB.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./pointer-overlay-BrluZLp7.js";import{a as D,c as O,n as k,t as A}from"./events-DmGgYvpl.js";import{t as j}from"./kernel-Cm8qeQQI.js";import{gi as M}from"./entry-preview-BpX85BBF.js";var N=`GPULocalKnox`,P={observed:0,permutationMean:1,greaterCount:2,lesserCount:3,pseudoPGreater:4,pseudoPLesser:5},F=class{id;props;rows;temporalContext;constructor(t){t=l(t,[`id`,`pairs`,`times`,`temporalContext`,`parameters`,`maximumPermutations`,`output`],`pairs`);let n=t.id??`local-knox`;this.id=n,this.props=t,this.rows=b(n,t.pairs,`pairs`),v(t.times,[`float32`],`${n} times`),v(t.parameters,[`uint32`],`${n} parameters`),v(t.output.summary,[`float32`],`${n} output.summary`),this.temporalContext=S(n,t.temporalContext),_(n,`pairs rowCount`,this.rows,2,o),e(n,t.times.length===this.rows,`times needs one row per pairs row`),e(n,t.parameters.length>=4,`parameters needs 4 words`),_(n,`maximumPermutations`,t.maximumPermutations,1,i),e(n,t.output.summary.length>=this.rows*6,`output.summary needs rows * 6 rows`),d(this.id,this.props.output),y(n,[t.output.summary],[t.times,t.parameters,t.pairs.offsets,t.pairs.neighbors,t.pairs.weights,t.pairs.status?.overflow,t.pairs.status?.candidateOverflow])}getInferenceMetadata(e){return{...n(`knox`,e,this.props.maximumPermutations),testedRowsDefinition:`every event, against its listed spatial neighbors`}}getCommandNodes(e){u(e,this.id,this.props);let{id:t,props:n,rows:i}=this,{pairs:o,times:c,parameters:l,maximumPermutations:d}=n,{summary:_}=n.output;g(t,e,[o.offsets,o.neighbors,o.weights,c,l,_]),h(e.device,t,`accumulators`,i*12,`reduce the rows`),h(e.device,t,`entry-mask`,o.neighbors.length*4,`reduce the pair capacity`);let[v,y]=a(i,64),b=s(i,d,v,y),S=p(e,`${t}-entry-mask`,`uint32`,o.neighbors.length),w=p(e,`${t}-observed`,`uint32`,i),T=p(e,`${t}-accumulators`,`uint32`,i*3);return[C(e,{id:t,operation:N,rows:i,offsets:o.offsets,neighbors:o.neighbors,entryMask:S}),m(e,{id:`${t}-observed`,operation:N,variant:`observed`,bindings:[{name:`offsets`,view:o.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:o.neighbors,type:`u32`,access:`read`},{name:`entryMask`,view:S,type:`u32`,access:`read`},{name:`times`,view:c,type:`f32`,access:`read`},{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`observed`,view:w,type:`u32`,access:`read_write`},{name:`accumulators`,view:T,type:`u32`,access:`read_write`}],invocationCount:i,declarations:b,body:`let threshold = readTimeThreshold();
  let time = times[timesOffset + index];
  var count = 0u;
  for (var entry = offsets[offsetsOffset + index]; entry < offsets[offsetsOffset + index + 1u]; entry++) {
    if (entryMask[entryMaskOffset + entry] != 0u
      && abs(time - times[timesOffset + neighbors[neighborsOffset + entry]]) <= threshold) {
      count++;
    }
  }
  observed[observedOffset + index] = count;
  accumulators[accumulatorsOffset + index * 3u] = 0u;
  accumulators[accumulatorsOffset + index * 3u + 1u] = 0u;
  accumulators[accumulatorsOffset + index * 3u + 2u] = 0u;`}),m(e,{id:`${t}-permutations`,operation:N,variant:`permutations`,bindings:[{name:`offsets`,view:o.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:o.neighbors,type:`u32`,access:`read`},{name:`entryMask`,view:S,type:`u32`,access:`read`},{name:`times`,view:c,type:`f32`,access:`read`},{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`observed`,view:w,type:`u32`,access:`read`},{name:`accumulators`,view:T,type:`atomic<u32>`,access:`read_write`}],workgroupSize:64,invocationCount:d*64,guardIndex:!1,declarations:`${b}
${r(v,f.knoxTestShuffle.id)}`,body:`let slot = index / SPACE_TIME_WORKGROUP_SIZE + 1u;
  let runsSlot = slot <= readPermutationCount();
  if (runsSlot) {
    loadSwapOrNotRounds(readSeedKey(), slot, ROWS, localInvocationIndex, SPACE_TIME_WORKGROUP_SIZE);
  }
  workgroupBarrier();
  if (runsSlot) {
    let threshold = readTimeThreshold();
    for (var row = localInvocationIndex; row < ROWS; row += SPACE_TIME_WORKGROUP_SIZE) {
      let time = times[timesOffset + row];
      let focalImage = getPermutedRow(row, slot);
      var count = 0u;
      for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
        if (entryMask[entryMaskOffset + entry] != 0u) {
          var image = getPermutedRow(neighbors[neighborsOffset + entry], slot);
          if (image == row) {
            image = focalImage;
          }
          if (abs(time - times[timesOffset + image]) <= threshold) {
            count++;
          }
        }
      }
      let observedCount = observed[observedOffset + row];
      if (count >= observedCount) {
        atomicAdd(&accumulators[accumulatorsOffset + row * 3u], 1u);
      }
      if (count <= observedCount) {
        atomicAdd(&accumulators[accumulatorsOffset + row * 3u + 1u], 1u);
      }
      atomicAdd(&accumulators[accumulatorsOffset + row * 3u + 2u], count);
    }
  }`}),m(e,{id:`${t}-summary`,operation:N,variant:`summary`,bindings:[{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`observed`,view:w,type:`u32`,access:`read`},{name:`accumulators`,view:T,type:`u32`,access:`read`},{name:`summary`,view:_,type:`f32`,access:`read_write`}],invocationCount:i,declarations:b,body:`let permutationCount = f32(readPermutationCount());
  let rowOffset = summaryOffset + index * 6u;
  let greater = accumulators[accumulatorsOffset + index * 3u];
  let lesser = accumulators[accumulatorsOffset + index * 3u + 1u];
  summary[rowOffset + ${P.observed}u] = f32(observed[observedOffset + index]);
  summary[rowOffset + ${P.permutationMean}u] = f32(accumulators[accumulatorsOffset + index * 3u + 2u]) / permutationCount;
  summary[rowOffset + ${P.greaterCount}u] = f32(greater);
  summary[rowOffset + ${P.lesserCount}u] = f32(lesser);
  summary[rowOffset + ${P.pseudoPGreater}u] = f32(greater + 1u) / (permutationCount + 1.0);
  summary[rowOffset + ${P.pseudoPLesser}u] = f32(lesser + 1u) / (permutationCount + 1.0);`}),...x(e,t,N,o,{summary:_},{summary:i*6})]}},I=199,L=.05,R=12,z=T({parameters:M,caption:`Kīlauea summit earthquakes, May–August 2018: colored by local Knox count where it beats 199 time permutations (p ≤ 0.05, uncorrected).`,createInputs:({world:e})=>({...k([0,0,e.width,e.height]),width:e.width}),build(e,n){let r=n.count,i=e.upload(`positions`,`float32x2`,n.positions),a=e.allocate(`search-parameters`,`float32`,12),o=A(e,`pairs`,r,r*r);e.graph.add(new w({mode:`radius`,positions:i.view,gridSize:[24,16],parameters:a.view,output:o.port}));let s=e.allocate(`parameters`,`uint32`,4),l=e.allocate(`times`,`float32`,r),u=e.allocate(`summary`,`float32`,r*6);e.graph.add(new F({pairs:o.input,times:l.view,parameters:s.view,maximumPermutations:I,output:{summary:u.view}}));let d=e.allocate(`significant`,`float32`,r);return j(e,{id:`local-knox-significant`,invocationCount:r,bindings:[{name:`summary`,buffer:u,access:`read`},{name:`significant`,buffer:d,access:`read_write`}],body:`let row = summaryOffset + index * 6u;
  let observed = summary[row + ${P.observed}u];
  let pValue = summary[row + ${P.pseudoPGreater}u];
  var notANumberBits = 0x7fc00000u;
  significant[significantOffset + index] = select(bitcast<f32>(notANumberBits), observed, observed > 0.0 && pValue <= ${L});`}),{outputs:{positions:i,significant:d,summary:u},update:e=>{l.write(O(n.days,e.observedShare)),a.write(t({bounds:[0,0,n.width,1],searchRadius:e.radius/n.kilometersPerUnit})),s.write(c({seed:7,permutationCount:I,timeThreshold:e.timeThreshold}))}}},interaction:E(M,{kind:`pad`,hint:`time across, radius up`,x:`timeThreshold`,y:`radius`,decorate:(e,t,{inputs:n,outputs:r,peek:i})=>{let a=e.radius/n.kilometersPerUnit,o=n.index.nearest(t.x,t.y),s=O(n.days,e.observedShare),c=[],l=0,u=0;if(o>=0){let t=[n.positions[o*2],n.positions[o*2+1]];for(let r of D(n.positions,o,a)){let i=Math.abs(s[r]-s[o])<=e.timeThreshold;u++,i&&(l++,l>R||c.push({shape:`line`,from:t,to:[n.positions[r*2],n.positions[r*2+1]]}))}c.push({shape:`ring`,at:t,radius:a,dashed:!0})}let d=i(r.significant);return{glyphs:c,readout:`${(d?Array.from(d).filter(Number.isFinite).length:void 0)??`…`} events p ≤ ${L} · ${e.radius} km, ${e.timeThreshold} d · here ${l}/${u}`}}}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.positions,radius:2.5,alpha:.4},{layer:`dots`,positions:e.positions,values:e.significant,range:[1,7],logarithmic:!0,radius:4.5}]});export{z as default};