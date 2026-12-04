import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,o as n,t as r}from"./gpu-segment-ring-assembly-BxzljRMn.js";import{t as i}from"./coverage-snap-settings-BfTWX9TF.js";import{c as a,d as o,n as s,v as c}from"./construction-snapshot-DoJVhTks.js";import{t as l}from"./gpu-scan-DYqXBYCv.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as d,D as f,j as p,l as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as ee}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as _}from"./geographic-distribution-validation-BXgIOa9a.js";import{i as te,n as v,t as y}from"./key-pair-grouping-DcTZfS57.js";import{t as ne}from"./bounded-key-pair-sort-C2t8evDW.js";import{n as re,r as ie,t as ae}from"./coverage-topology-kernels-Dd8KQUpp.js";import{d as oe}from"./wgsl-common-BKrfDSni.js";import{b}from"./spatial-context-DmS4L1rK.js";import{r as x,t as S}from"./tract-coverage-DLIeTgW6.js";import{n as C}from"./define-run-CmSjKmXo.js";import{r as w}from"./lines-Dx6x66hs.js";import{H as T}from"./pointer-overlay-BrluZLp7.js";import{c as E,o as D,u as O}from"./polygons-DwtRk1Iz.js";import{dp as k}from"./entry-preview-BpX85BBF.js";var A=`GPUCoverageDissolve`,j=`${y}u`,M=`0x80000000u`,se=1e-6;function N(e){let{boundarySegmentCount:t,uncertainCount:n,labelsComplete:r,...i}=e.status;return{boundarySegmentCount:t,uncertainCount:n,ringOutput:{...e,status:i}}}var P=class{id;props;spatialContext;constructor(t){let r=Object.freeze({...s(t,[`id`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`labels`,`labelsComplete`,`snapGridSize`,`vertexTolerance`,`splitTouchingRings`,`output`]),spatialContext:t.spatialContext&&a(t.spatialContext),output:Object.freeze({...s(t.output,[`positions`,`ringOffsets`,`ringAreas`,`ringIsHole`,`ringShells`,`ringGroups`,`segmentRings`,`segmentVertices`,`segmentFlags`,`polygons`,`status`]),status:s(t.output.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`,`complete`,`polygonCount`,`openSegmentCount`,`touchingSegmentCount`,`boundarySegmentCount`,`uncertainCount`,`labelsComplete`]),polygons:t.output.polygons&&s(t.output.polygons,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`shellGroups`])})}),o=r.id??`coverage-dissolve`;this.id=o;let l=Object.freeze({...r,snapGridSize:i(o,r)});if(this.props=l,this.spatialContext=b(o,l.spatialContext),p(l.positions,[`float32x2`],`${o} positions`),l.positions.length<1||l.positions.length>=2**30)throw Error(`${o} positions must hold between 1 and 2^30 - 1 vertices`);c(l.ringOffsets,`${o} ringOffsets`),c(l.polygonOffsets,`${o} polygonOffsets`),c(l.featureOffsets,`${o} featureOffsets`);for(let[e,t]of[[`ringOffsets`,l.ringOffsets],[`polygonOffsets`,l.polygonOffsets],[`featureOffsets`,l.featureOffsets]])if(t.length<2)throw Error(`${o} ${e} must hold at least two entries`);if(c(l.labels,`${o} labels`),l.labels.length!==l.featureOffsets.length-1)throw Error(`${o} labels length must equal the feature count`);if(l.vertexTolerance!==void 0&&!(l.vertexTolerance>0))throw Error(`${o} vertexTolerance must be positive`);l.vertexTolerance!==void 0&&(g(o,`vertexTolerance`,l.vertexTolerance,0),e(o,Math.fround(l.vertexTolerance)>0,`vertexTolerance must remain positive after float32 conversion`));for(let[t,n]of[[`labelsComplete`,l.labelsComplete],[`output.status.labelsComplete`,l.output.status.labelsComplete]])n&&(c(n,`${o} ${t}`),e(o,n.length>=1,`${t} must hold one uint32 row; received ${n.length}`));e(o,!l.labelsComplete||!!l.output.status.labelsComplete,`labelsComplete requires output.status.labelsComplete so solver provenance remains readable`),h(o,[l.output.status.complete],[l.output.status.uncertainCount]);let{boundarySegmentCount:u,uncertainCount:d,ringOutput:f}=N(l.output);n(o,f,!1);for(let[e,t]of[[`boundarySegmentCount`,u],[`uncertainCount`,d]])if(t&&(c(t,`${o} output.status.${e}`),t.length<1))throw Error(`${o} output.status.${e} must hold one uint32`);p(f.positions,[`float32x2`],`${o} output.positions`),h(o,[f.ringOffsets,f.positions,f.ringAreas,f.ringIsHole,f.ringShells,f.ringGroups,f.polygons?.positions,f.polygons?.ringOffsets,f.polygons?.polygonOffsets,f.polygons?.featureOffsets,f.polygons?.shellGroups,f.status.count,f.status.overflow,f.status.requiredCount,f.status.candidateOverflow,f.status.complete,f.status.polygonCount,f.status.openSegmentCount,f.status.touchingSegmentCount,u,d,l.output.status.labelsComplete],[l.positions,l.ringOffsets,l.polygonOffsets,l.featureOffsets,l.labels,l.labelsComplete]),_(o,{},Object.fromEntries([...m(l.output),...f.polygons?m(f.polygons):[]].map((e,t)=>[`output.${t}`,e])),[])}getCommandNodes(e){let{id:n,props:i}=this,{positions:a,ringOffsets:s,polygonOffsets:c,featureOffsets:p,labels:h}=i,g=i.output.status.complete,{boundarySegmentCount:_,uncertainCount:y,ringOutput:b}=N(i.output);f(n,e,[a,s,c,p,h,i.labelsComplete,_,y]),ee(e,n,Object.fromEntries([a,s,c,p,h,i.labelsComplete,...m(i.output),...b.polygons?m(b.polygons):[]].map((e,t)=>[`binding.${t}`,e])));for(let[t,r]of[[`dissolve endpoint scratch`,a.length*16],[`dissolve polygon labels scratch`,(c.length-1)*4],[`dissolve ring orientation scratch`,(s.length-1)*4],[`assembly ring counters scratch`,24],[`assembly frame partials scratch`,Math.min(256,Math.max(1,Math.ceil(a.length/4096)))*16]])d(e.device,n,t,Math.max(r,4),`reduce vertex or ring capacity`);(b.ringShells||b.polygons)&&t(e.device,n,a.length,b.ringOffsets.length-1,b.positions.length,{records:`assembly shell records scratch`,bounds:`assembly shell bounds scratch`,hierarchy:`assembly shell hierarchy scratch`});let x=a.length,S=s.length-1,C=c.length-1,w=p.length-1,T=i.snapGridSize??0,E=(t,r)=>o(e,`${n}-${t}`,`uint32`,r),D=E(`polygon-labels`,C),O=E(`ring-flip`,S),k=E(`vertex-high`,x),P=E(`vertex-low`,x),F=E(`vertex-polygon`,x),I=E(`vertex-next`,x),L=[u(e,{id:`${n}-polygon-labels`,operation:A,variant:`polygon-labels`,bindings:[{name:`featureOffsets`,view:p,type:`u32`,access:`read`},{name:`featureLabels`,view:h,type:`u32`,access:`read`},{name:`polygonLabels`,view:D,type:`u32`,access:`read_write`}],invocationCount:C,declarations:`const FEATURE_COUNT: u32 = ${w}u;`,body:`var feature = 0u;
  var high = FEATURE_COUNT;
  while (feature + 1u < high) {
    let middle = (feature + high) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= index) {
      feature = middle;
    } else {
      high = middle;
    }
  }
  polygonLabels[polygonLabelsOffset + index] = featureLabels[featureLabelsOffset + feature];`}),re(e,{id:`${n}-ring-orientation`,operation:A,positions:a,ringOffsets:s,polygonOffsets:c,ringFlip:O}),u(e,{id:`${n}-vertex-topology`,operation:A,variant:`vertex-topology`,bindings:[{name:`positions`,view:a,type:`f32`,access:`read`},{name:`ringOffsets`,view:s,type:`u32`,access:`read`},{name:`polygonOffsets`,view:c,type:`u32`,access:`read`},{name:`ringFlip`,view:O,type:`u32`,access:`read`},{name:`vertexHigh`,view:k,type:`u32`,access:`read_write`},{name:`vertexLow`,view:P,type:`u32`,access:`read_write`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read_write`},{name:`vertexNext`,view:I,type:`u32`,access:`read_write`}],invocationCount:x,declarations:`const RING_COUNT: u32 = ${S}u;
const POLYGON_COUNT: u32 = ${C}u;

${oe}
${ie(T,S)}`,body:`var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= index) {
      ring = middle;
    } else {
      high = middle;
    }
  }
  var polygon = 0u;
  high = POLYGON_COUNT;
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= ring) {
      polygon = middle;
    } else {
      high = middle;
    }
  }
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let ringBegin = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  let inRing = index >= ringBegin && index < ringEnd &&
    ring >= polygonOffsets[polygonOffsetsOffset] && ring < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] &&
    ring < polygonOffsets[polygonOffsetsOffset + polygon + 1u];
  let valid = inRing && isFiniteFloat(x) && isFiniteFloat(y);
  let snapOrigin = getSnapOrigin();
  vertexHigh[vertexHighOffset + index] = select(${j}, quantise(x, snapOrigin.x), valid);
  vertexLow[vertexLowOffset + index] = select(${j}, quantise(y, snapOrigin.y), valid);
  vertexPolygon[vertexPolygonOffset + index] = select(${j}, polygon, valid);
  let next = select(index + 1u, ringBegin, index + 1u == ringEnd);
  vertexNext[vertexNextOffset + index] = next | select(0u, ${M}, ringFlip[ringFlipOffset + ring] != 0u);`})],R=te(e,`${n}-vertex`,A,x,k,P),z=v(e,`${n}-vertex`,A,x,k,P,R.sortedItems),B=E(`point-ids`,x),V=o(e,`${n}-canonical-positions`,`float32x2`,x),H=E(`edge-high`,x),U=E(`edge-low`,x);L.push(...R.nodes,...z.nodes,u(e,{id:`${n}-point-ids`,operation:A,variant:`point-ids`,bindings:[{name:`sortedItems`,view:R.sortedItems,type:`u32`,access:`read`},{name:`groupIndex`,view:z.groupIndex,type:`u32`,access:`read`},{name:`groupStarts`,view:z.groupStarts,type:`u32`,access:`read`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`positions`,view:a,type:`f32`,access:`read`},{name:`pointIds`,view:B,type:`u32`,access:`read_write`},{name:`canonicalPositions`,view:V,type:`f32`,access:`read_write`}],invocationCount:x,body:`let vertex = sortedItems[sortedItemsOffset + index];
  let groupId = groupIndex[groupIndexOffset + index] - 1u;
  let valid = vertexPolygon[vertexPolygonOffset + vertex] != ${j};
  let canonical = sortedItems[sortedItemsOffset + groupStarts[groupStartsOffset + groupId]];
  pointIds[pointIdsOffset + vertex] = select(${j}, groupId, valid);
  let source = select(vertex, canonical, valid);
  canonicalPositions[canonicalPositionsOffset + vertex * 2u] = positions[positionsOffset + source * 2u];
  canonicalPositions[canonicalPositionsOffset + vertex * 2u + 1u] = positions[positionsOffset + source * 2u + 1u];`}),u(e,{id:`${n}-edge-keys`,operation:A,variant:`edge-keys`,bindings:[{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`vertexNext`,view:I,type:`u32`,access:`read`},{name:`pointIds`,view:B,type:`u32`,access:`read`},{name:`edgeHigh`,view:H,type:`u32`,access:`read_write`},{name:`edgeLow`,view:U,type:`u32`,access:`read_write`}],invocationCount:x,body:`let first = pointIds[pointIdsOffset + index];
  let second = pointIds[pointIdsOffset + (vertexNext[vertexNextOffset + index] & 0x7fffffffu)];
  let valid = first != ${j} && second != ${j} && first != second &&
    vertexPolygon[vertexPolygonOffset + index] != ${j};
  edgeHigh[edgeHighOffset + index] = select(${j}, min(first, second), valid);
  edgeLow[edgeLowOffset + index] = select(${j}, max(first, second), valid);`}));let W=ne(e,`${n}-edge`,A,x,H,U,{lowKeyLimit:x,highKeyLimit:x}),G=v(e,`${n}-edge`,A,x,H,U,W.sortedItems);L.push(...W.nodes,...G.nodes);let K=E(`keep-flag`,x),q=E(`keep-rank`,x);L.push(u(e,{id:`${n}-edge-keep`,operation:A,variant:`edge-keep`,bindings:[{name:`sortedItems`,view:W.sortedItems,type:`u32`,access:`read`},{name:`edgeHigh`,view:H,type:`u32`,access:`read`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`groupIndex`,view:G.groupIndex,type:`u32`,access:`read`},{name:`groupStarts`,view:G.groupStarts,type:`u32`,access:`read`},{name:`labels`,view:D,type:`u32`,access:`read`},{name:`keepFlag`,view:K,type:`u32`,access:`read_write`}],invocationCount:x,body:`let item = sortedItems[sortedItemsOffset + index];
  let polygon = vertexPolygon[vertexPolygonOffset + item];
  var keep = polygon != ${j} && edgeHigh[edgeHighOffset + item] != ${j};
  if (keep) {
    let label = labels[labelsOffset + polygon];
    let groupId = groupIndex[groupIndexOffset + index] - 1u;
    let end = groupStarts[groupStartsOffset + groupId + 1u];
    for (var other = groupStarts[groupStartsOffset + groupId]; other < end; other++) {
      let otherPolygon = vertexPolygon[vertexPolygonOffset + sortedItems[sortedItemsOffset + other]];
      if (otherPolygon != ${j} && otherPolygon != polygon && labels[labelsOffset + otherPolygon] == label) {
        keep = false;
      }
    }
  }
  keepFlag[keepFlagOffset + item] = select(0u, 1u, keep);`}),...new l({id:`${n}-keep-scan`,input:K,output:q,mode:`exclusive`}).getCommandNodes(e));let J=o(e,`${n}-segments-full`,`float32x4`,x),Y=E(`groups-full`,x),X=o(e,`${n}-segments`,`float32x4`,x),Z=E(`segment-groups`,x),Q=E(`segment-count`,1);L.push(u(e,{id:`${n}-segment-endpoints`,operation:A,variant:`segment-endpoints`,bindings:[{name:`canonicalPositions`,view:V,type:`f32`,access:`read`},{name:`vertexNext`,view:I,type:`u32`,access:`read`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`labels`,view:D,type:`u32`,access:`read`},{name:`segmentsFull`,view:J,type:`f32`,access:`read_write`},{name:`groupsFull`,view:Y,type:`u32`,access:`read_write`}],invocationCount:x,body:`let entry = vertexNext[vertexNextOffset + index];
  let next = entry & 0x7fffffffu;
  let flip = (entry & ${M}) != 0u;
  let startVertex = select(index, next, flip);
  let endVertex = select(next, index, flip);
  segmentsFull[segmentsFullOffset + index * 4u] = canonicalPositions[canonicalPositionsOffset + startVertex * 2u];
  segmentsFull[segmentsFullOffset + index * 4u + 1u] = canonicalPositions[canonicalPositionsOffset + startVertex * 2u + 1u];
  segmentsFull[segmentsFullOffset + index * 4u + 2u] = canonicalPositions[canonicalPositionsOffset + endVertex * 2u];
  segmentsFull[segmentsFullOffset + index * 4u + 3u] = canonicalPositions[canonicalPositionsOffset + endVertex * 2u + 1u];
  let polygon = vertexPolygon[vertexPolygonOffset + index];
  groupsFull[groupsFullOffset + index] = select(0u, labels[labelsOffset + polygon], polygon != ${j});`}),u(e,{id:`${n}-compact`,operation:A,variant:`compact`,bindings:[{name:`segmentsFull`,view:J,type:`f32`,access:`read`},{name:`groupsFull`,view:Y,type:`u32`,access:`read`},{name:`keepFlag`,view:K,type:`u32`,access:`read`},{name:`keepRank`,view:q,type:`u32`,access:`read`},{name:`segments`,view:X,type:`f32`,access:`read_write`},{name:`segmentGroups`,view:Z,type:`u32`,access:`read_write`},{name:`segmentCount`,view:Q,type:`u32`,access:`read_write`}],invocationCount:x,declarations:`const VERTEX_COUNT: u32 = ${x}u;`,body:`let flag = keepFlag[keepFlagOffset + index];
  let rank = keepRank[keepRankOffset + index];
  if (flag != 0u) {
    for (var component = 0u; component < 4u; component++) {
      segments[segmentsOffset + rank * 4u + component] = segmentsFull[segmentsFullOffset + index * 4u + component];
    }
    segmentGroups[segmentGroupsOffset + rank] = groupsFull[groupsFullOffset + index];
  }
  if (index == VERTEX_COUNT - 1u) {
    segmentCount[segmentCountOffset] = rank + flag;
  }`})),_&&L.push(u(e,{id:`${n}-publish-boundary-count`,operation:A,invocationCount:1,bindings:[{name:`countIn`,view:Q,type:`u32`,access:`read`},{name:`countOut`,view:_,type:`u32`,access:`read_write`}],body:`countOut[countOutOffset] = countIn[countInOffset];`}));let ce=i.vertexTolerance??(T>0?T/4:se);L.push(...new r({id:`${n}-assembly`,endpoints:X,count:Q,groups:Z,vertexTolerance:ce,interiorSide:`left`,spatialContext:this.spatialContext,splitTouchingRings:i.splitTouchingRings,output:b}).getCommandNodes(e));let $=y??(g?E(`snap-uncertain-count`,1):void 0);return $&&L.push(...ae(e,{id:`${n}-snap-range`,operation:A,positions:a,ringOffsets:s,snapTolerance:T,uncertainCount:$})),g&&$&&L.push(u(e,{id:`${n}-snap-completeness`,operation:A,variant:`snap-completeness`,invocationCount:1,bindings:[{name:`complete`,view:g,type:`u32`,access:`read_write`},{name:`uncertain`,view:$,type:`u32`,access:`read`}],body:`if (uncertain[uncertainOffset] != 0u) { complete[completeOffset] = 0u; }`})),i.output.status.labelsComplete&&L.push(u(e,{id:`${n}-labels-complete`,operation:A,variant:i.labelsComplete?`labels-complete-copy`:`labels-complete-default`,invocationCount:1,bindings:[...i.labelsComplete?[{name:`inputComplete`,view:i.labelsComplete,type:`u32`,access:`read`}]:[],{name:`outputComplete`,view:i.output.status.labelsComplete,type:`u32`,access:`read_write`}],body:`outputComplete[outputCompleteOffset] = ${i.labelsComplete?`select(0u, 1u, inputComplete[inputCompleteOffset] != 0u)`:`1u`};`})),L}},F=C({parameters:k,caption:`Cells merged by district label; internal boundaries disappear.`,createInputs:({random:e,world:t})=>S(e,t,5),build(e,t,n){let r=O(e,`coverage`,t),i=e.allocate(`labels`,`uint32`,t.featureCount),a=t.ringOffsets.length,o=t.positions.length/2+a,s=e.allocate(`dissolved-ring-offsets`,`uint32`,a+1),c=e.allocate(`dissolved-positions`,`float32x2`,o),l=e.allocate(`dissolved-areas`,`float32`,a),u=e.allocate(`dissolved-groups`,`uint32`,a),d=e.allocate(`dissolved-count`,`uint32`,1),f=e.allocate(`dissolved-overflow`,`uint32`,1);e.graph.add(new P({...E(r),labels:i.view,snapGridSize:1e-5,output:{ringOffsets:s.view,positions:c.view,ringAreas:l.view,ringGroups:u.view,status:{count:d.view,overflow:f.view}}}));let p=w(e,`dissolved`,c,s,{closed:!0,lineCount:d,lineValues:u});return{outputs:{original:e.upload(`original`,`float32x4`,D(t)),...p},update:e=>{i.write(x(t.contiguity,e.districtSize))}}},interaction:{kind:`probe`,hint:`hover a tract`,resolve(e,{inputs:t,values:n}){let r=-1;for(let n=0;n<t.featureCount&&r<0;n++){let i=t.ringOffsets[n],a=t.ringOffsets[n+1]-i;T(t.positions,e.x,e.y,i,a)&&(r=n)}if(r<0)return{};let i=x(t.contiguity,n.districtSize),a=[],o=0,s=0;for(let e=0;e<t.featureCount;e++)if(i[e]===i[r]){o++,a.push({shape:`polyline`,points:Array.from(t.positions.subarray(t.ringOffsets[e]*2,t.ringOffsets[e+1]*2)),closed:!0,dashed:e!==r});for(let n=t.contiguity.offsets[e];n<t.contiguity.offsets[e+1];n++)i[t.contiguity.neighbors[n]]===i[r]&&s++}return{focus:r,glyphs:a,readout:`district ${i[r]} · ${o} tracts · ${s/2} borders dropped`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.original,radius:1.5},{layer:`segments`,nodes:e.points,edges:e.edges,values:e.lineIds,radius:4}]});export{F as default};