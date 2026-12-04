import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,a as n,l as r,n as i,o as a,r as o,s,v as c}from"./space-time-kernels-DbCfvetc.js";import{n as l,r as u}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as d}from"./philox-random-CF1QEW4n.js";import{t as f}from"./spatial-weights-suppression-Oeo1DgCV.js";import{c as p,d as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{t as g}from"./space-time-construction-BJSuwavF.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as v,D as y,N as b,T as x,_ as S,j as C,w}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as T}from"./spatial-weights-PUAK1p6Y.js";import{a as E,i as D,r as O,t as k}from"./space-time-bands-Ceg6uaWs.js";import{n as A}from"./define-run-CmSjKmXo.js";import{h as j,r as M}from"./inputs-whB07slW.js";import{c as N,o as P,r as F}from"./events-DmGgYvpl.js";import{t as I}from"./kernel-Cm8qeQQI.js";import{i as L,n as R,r as z,t as B}from"./table-CZ7xiVf4.js";import{hi as V}from"./entry-preview-BpX85BBF.js";var H=`GPUNearRepeatKnox`,U={observed:0,permutationMean:1,permutationVariance:2,greaterCount:3,lesserCount:4,pseudoPGreater:5,pseudoPLesser:6,knoxRatio:7},W=[`id`,`pairs`,`times`,`temporalContext`,`parameters`,`distanceEdges`,`timeEdges`,`maximumPermutations`,`output`],G=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`invalidCount`,`uncertainCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`unresolvedCount`],K=class{id;props;rows;distanceBands;timeBands;cells;temporalContext;constructor(t){let n=h(t,W),r=n.id??`near-repeat-knox`;e(r,!!(n.pairs&&typeof n.pairs==`object`),`pairs must be a port map; received ${String(n.pairs)}`),e(r,!!(n.output&&typeof n.output==`object`),`output must be a port map; received ${String(n.output)}`),e(r,Array.isArray(n.distanceEdges),`distanceEdges must be an array of band edges; received ${String(n.distanceEdges)}`),e(r,Array.isArray(n.timeEdges),`timeEdges must be an array of band edges; received ${String(n.timeEdges)}`);let a=h(n.pairs,[`offsets`,`neighbors`,`weights`,`distances`,`status`,`spatialContext`,`information`]),s=a.information&&h(a.information,[`rowCount`,`transform`,`symmetric`,`hasSelfWeights`,`provenance`]),c=s?.provenance,l=Object.freeze({...n,pairs:Object.freeze({...a,spatialContext:a.spatialContext&&p(a.spatialContext),information:s&&Object.freeze({...s,provenance:c&&h(c,[`source`,`criterion`,`neighborCount`,`radius`,`order`])}),...a.status?{status:h(a.status,G)}:{}}),temporalContext:n.temporalContext&&g(n.temporalContext),distanceEdges:Object.freeze([...n.distanceEdges]),timeEdges:Object.freeze([...n.timeEdges]),output:h(n.output,[`counts`,`summary`])}),d=l.id??`near-repeat-knox`;this.id=d,this.props=l,x(d,l,{"pairs.distances":{required:!0,viewType:`data`,formats:[`float32`]},times:{required:!0,viewType:`data`,formats:[`float32`]},parameters:{required:!0,viewType:`data`,formats:[`uint32`]},"output.counts":{required:!0,viewType:`data`,formats:[`uint32`]},"output.summary":{required:!0,viewType:`data`,formats:[`float32`]}}),this.rows=T(d,l.pairs,`pairs`),C(l.times,[`float32`],`${d} times`),C(l.parameters,[`uint32`],`${d} parameters`),C(l.output.counts,[`uint32`],`${d} output.counts`),C(l.output.summary,[`float32`],`${d} output.summary`),this.temporalContext=D(d,l.temporalContext),S(d,`pairs rowCount`,this.rows,2,o),b(d,`times`,l.times,this.rows),S(d,`parameters.length`,l.parameters.length,4),E(d,`distanceEdges`,l.distanceEdges),E(d,`timeEdges`,l.timeEdges),this.distanceBands=l.distanceEdges.length-1,this.timeBands=l.timeEdges.length-1,this.cells=this.distanceBands*this.timeBands,S(d,`cells`,this.cells,1,256),S(d,`maximumPermutations`,l.maximumPermutations,1,i),S(d,`output.counts.length`,l.output.counts.length,(l.maximumPermutations+1)*this.cells),S(d,`output.summary.length`,l.output.summary.length,this.cells*8),u(this.id,this.props.output),w(d,{"output.counts":l.output.counts,"output.summary":l.output.summary},{times:l.times,parameters:l.parameters,"pairs.offsets":l.pairs.offsets,"pairs.neighbors":l.pairs.neighbors,"pairs.weights":l.pairs.weights,"pairs.distances":l.pairs.distances,"pairs.status.overflow":l.pairs.status?.overflow,"pairs.status.candidateOverflow":l.pairs.status?.candidateOverflow}),e(d,l.output.counts.buffer!==l.output.summary.buffer,`outputs must use separate buffers`)}getInferenceMetadata(e){return{...t(`knox`,e,this.props.maximumPermutations),testedRowsDefinition:`one test per cell of distance band by time band over all unordered event pairs listed in the spatial pair list`}}getCommandNodes(e){l(e,this.id,this.props);let{id:t,props:i,rows:o,cells:c,timeBands:u}=this,{pairs:p,times:h,parameters:g,maximumPermutations:b}=i,{counts:x,summary:S}=i.output,C=p.distances;y(t,e,[p.offsets,p.neighbors,p.weights,C,h,g,x,S]),v(e.device,t,`pair-band`,p.neighbors.length*4,`reduce the pair capacity`);let w=b+1,[T,E]=a(o,64),D=s(o,b,T,E),A=m(e,`${t}-pair-mask`,`uint32`,p.neighbors.length),j=m(e,`${t}-pair-band`,`uint32`,p.neighbors.length),M=`${O(`Distance`,i.distanceEdges)}${O(`Time`,i.timeEdges)}`;return[n(e,{id:t,operation:H,rows:o,offsets:p.offsets,neighbors:p.neighbors,pairMask:A}),_(e,{id:`${t}-pair-band`,operation:H,variant:`pair-band`,bindings:[{name:`pairMask`,view:A,type:`u32`,access:`read`},{name:`distances`,view:C,type:`f32`,access:`read`},{name:`pairBand`,view:j,type:`u32`,access:`read_write`}],invocationCount:p.neighbors.length,declarations:M,body:`pairBand[pairBandOffset + index] = select(
    ${k},
    getDistanceBand(distances[distancesOffset + index]),
    pairMask[pairMaskOffset + index] != 0u
  );`}),_(e,{id:`${t}-histogram`,operation:H,variant:`histogram`,bindings:[{name:`offsets`,view:p.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:p.neighbors,type:`u32`,access:`read`},{name:`pairBand`,view:j,type:`u32`,access:`read`},{name:`times`,view:h,type:`f32`,access:`read`},{name:`parameters`,view:g,type:`u32`,access:`read`},{name:`counts`,view:x,type:`u32`,access:`read_write`}],workgroupSize:64,invocationCount:w*64,guardIndex:!1,declarations:`${D}
${r(T,d.knoxTestShuffle.id)}
${M}
const CELLS: u32 = ${c}u;
const TIME_BANDS: u32 = ${u}u;
const NO_BAND: u32 = ${k};
var<workgroup> histogram: array<atomic<u32>, ${c}>;`,body:`let slot = index / SPACE_TIME_WORKGROUP_SIZE;
  let runsSlot = slot <= readPermutationCount();
  if (slot > 0u && runsSlot) {
    loadSwapOrNotRounds(readSeedKey(), slot, ROWS, localInvocationIndex, SPACE_TIME_WORKGROUP_SIZE);
  }
  for (var cell = localInvocationIndex; cell < CELLS; cell += SPACE_TIME_WORKGROUP_SIZE) {
    atomicStore(&histogram[cell], 0u);
  }
  workgroupBarrier();
  if (runsSlot) {
    for (var row = localInvocationIndex; row < ROWS; row += SPACE_TIME_WORKGROUP_SIZE) {
      let time = times[timesOffset + getPermutedRow(row, slot)];
      for (var entry = offsets[offsetsOffset + row]; entry < offsets[offsetsOffset + row + 1u]; entry++) {
        let distanceBand = pairBand[pairBandOffset + entry];
        if (distanceBand != NO_BAND) {
          let otherTime = times[timesOffset + getPermutedRow(neighbors[neighborsOffset + entry], slot)];
          let timeBand = getTimeBand(abs(time - otherTime));
          if (timeBand != NO_BAND) {
            atomicAdd(&histogram[distanceBand * TIME_BANDS + timeBand], 1u);
          }
        }
      }
    }
  }
  workgroupBarrier();
  for (var cell = localInvocationIndex; cell < CELLS; cell += SPACE_TIME_WORKGROUP_SIZE) {
    counts[countsOffset + slot * CELLS + cell] = select(0u, atomicLoad(&histogram[cell]), runsSlot);
  }`}),_(e,{id:`${t}-summary`,operation:H,variant:`summary`,bindings:[{name:`parameters`,view:g,type:`u32`,access:`read`},{name:`counts`,view:x,type:`u32`,access:`read`},{name:`summary`,view:S,type:`f32`,access:`read_write`}],invocationCount:c,declarations:`${D}
const CELLS: u32 = ${c}u;`,body:`let permutations = readPermutationCount();
  let observed = counts[countsOffset + index];
  var greater = 0u;
  var lesser = 0u;
  var sumDeviation = 0.0;
  for (var slot = 1u; slot <= permutations; slot++) {
    let value = counts[countsOffset + slot * CELLS + index];
    if (value >= observed) { greater++; }
    if (value <= observed) { lesser++; }
    sumDeviation += f32(i32(value) - i32(observed));
  }
  let permutationCount = f32(permutations);
  let meanDeviation = sumDeviation / permutationCount;
  var sumSquares = 0.0;
  for (var slot = 1u; slot <= permutations; slot++) {
    let deviation = f32(i32(counts[countsOffset + slot * CELLS + index]) - i32(observed)) - meanDeviation;
    sumSquares += deviation * deviation;
  }
  let variance = select(0.0, sumSquares / (permutationCount - 1.0), permutations > 1u);
  let mean = f32(observed) + meanDeviation;
  let cellOffset = summaryOffset + index * 8u;
  summary[cellOffset + ${U.observed}u] = f32(observed);
  summary[cellOffset + ${U.permutationMean}u] = mean;
  summary[cellOffset + ${U.permutationVariance}u] = variance;
  summary[cellOffset + ${U.greaterCount}u] = f32(greater);
  summary[cellOffset + ${U.lesserCount}u] = f32(lesser);
  summary[cellOffset + ${U.pseudoPGreater}u] = f32(greater + 1u) / (permutationCount + 1.0);
  summary[cellOffset + ${U.pseudoPLesser}u] = f32(lesser + 1u) / (permutationCount + 1.0);
  summary[cellOffset + ${U.knoxRatio}u] = select(
    bitcast<f32>(parameters[parametersOffset + 3u] | 0x7fc00000u),
    f32(observed) / mean,
    mean > 0.0
  );`}),...f(e,t,H,p,{counts:x,summary:S},{counts:w*c,summary:c*8})]}},q=5,J=900,Y=199,X=.05,Z=160;function Q(e){return Array.from({length:6},(t,n)=>n*e)}function $(e,t){let n=Math.max(0,Math.ceil(e/t)-1);return n<q?n:-1}var ee=A({parameters:V,caption:`GOES lightning, May 21–22 2024 (900 of 4,096 sampled flashes): Knox ratio per distance band (rows, near at top) and time band (columns, short at left); dashed cells p ≤ 0.05, uncorrected.`,createInputs:({world:e})=>({...F([0,0,e.width*.56,e.height],J),table:B(q,q,[e.width*.6,.12,e.width*.96,.88])}),build(e,t,n){let r=Q(n.distanceBand/t.kilometersPerUnit),i=Q(n.timeBand),a=M(t.positions,r[q]),o=e.allocate(`times`,`float32`,t.count),s=e.allocate(`parameters`,`uint32`,4),l=e.allocate(`summary`,`float32`,200);e.graph.add(new K({pairs:j(e,a),times:o.view,parameters:s.view,distanceEdges:r,timeEdges:i,maximumPermutations:Y,output:{counts:e.allocate(`counts`,`uint32`,5e3).view,summary:l.view}}));let u=e.allocate(`ratio`,`float32`,25);I(e,{id:`near-repeat-ratio`,invocationCount:25,bindings:[{name:`summary`,buffer:l,access:`read`},{name:`ratio`,buffer:u,access:`read_write`}],body:`let value = summary[summaryOffset + index * 8u + ${U.knoxRatio}u];
  ratio[ratioOffset + index] = log2(max(value, 0.01));`});let d=L(e,t.table);return{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),ratio:u,summary:l,pairs:a,tablePositions:d.positions,tableIndices:d.indices,tableOwners:d.owners},update:e=>{o.write(N(t.hours,e.observedShare)),s.write(c({seed:5,permutationCount:Y}))}}},rebuildOn:[`distanceBand`,`timeBand`],buildCache:5,interaction:{kind:`probe`,hint:`hover a table cell`,rest:[.66,.2],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let{table:a}=t,o=z(a,e.x,e.y),s=i(n.summary),c=[];if(s){for(let e=0;e<25;e++)if(s[e*8+U.pseudoPGreater]<=X){let t=R(a,Math.floor(e/q),e%q);c.push({shape:`box`,...t,dashed:!0})}}c.push({shape:`box`,...R(a,o.row,o.column)});let l=N(t.hours,r.observedShare),u=r.distanceBand/t.kilometersPerUnit,{pairs:d}=n,f=0;for(let e=0;e<d.rowCount;e++)for(let n=d.offsets[e];n<d.offsets[e+1];n++){let i=d.neighbors[n];i<=e||$(d.distances[n],u)===o.row&&$(Math.abs(l[e]-l[i]),r.timeBand)===o.column&&(f++,f>Z||c.push({shape:`line`,from:[t.positions[e*2],t.positions[e*2+1]],to:[t.positions[i*2],t.positions[i*2+1]]}))}let p=o.index*8,m=`${o.row*r.distanceBand}–${(o.row+1)*r.distanceBand} km`,h=`${o.column*r.timeBand}–${(o.column+1)*r.timeBand} h`;return{focus:o.index,glyphs:c,readout:`${P(s?.[p+U.knoxRatio],1)}x expected · ${m}, ${h} · ${f} pairs · p ${P(s?.[p+U.pseudoPGreater],3)}`}}},draw:({inputs:e,outputs:t,theme:n})=>[{layer:`dots`,positions:t.positions,radius:2.2,color:[...n.muted,.9]},{layer:`polygons`,positions:t.tablePositions,indices:t.tableIndices,owners:t.tableOwners,values:t.ratio,triangleCount:e.table.triangleCount,ramp:`diverging`,range:[-1.5,1.5]}]});export{ee as default};