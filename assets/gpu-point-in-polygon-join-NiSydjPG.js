import{a as e,t}from"./ports-ZYNG_8nR.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{n as r,r as i}from"./lon-lat-ring-wgsl-Dipgc8Pt.js";import{a,s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as c}from"./representation-frame-Bqfzy5Xr.js";import{d as l,h as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{n as f}from"./gpu-pairwise-point-in-polygon-Dzj8IsJ_.js";import{n as p}from"./exact-orientation-wgsl-Dp1z44NC.js";import{b as m,n as h,y as g}from"./spatial-context-DmS4L1rK.js";import{i as _,n as v,r as y,t as b}from"./polygon-edge-slabs-9tNOwXgl.js";import{A as x,C as ee,_ as S,d as C,f as te,g as w,j as T,u as E,v as D,y as ne}from"./gpu-contributor-utils-OuVhDNj4.js";import{C as O,E as k,S as A,_ as re,a as ie,b as ae,d as j,f as M,g as oe,i as se,o as ce,s as le,u as N,v as ue}from"./spatial-join-passes-vQPcJvPO.js";import{c as P,o as F,s as I}from"./spatial-join-geometry-C5G58gRF.js";import{n as de,t as fe}from"./spatial-join-publication-CgCtSPyU.js";import{n as L,t as pe}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{rt as me}from"./dist-DkmyNt-b.js";import{i as he}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as R}from"./gpu-sort-DJW-ayr2.js";function ge(e,t){let{id:n,owners:r,polygons:i}=t,a=l(e,`${n}-polygon-sort`,`uint32`,r.length),c=l(e,`${n}-polygon-owners`,`uint32`,r.length),u=l(e,`${n}-owner-sort`,`uint32`,r.length),d=l(e,`${n}-owner-polygons`,`uint32`,r.length),f=[];return t.pointMatchCounts&&f.push(s(e,{id:`${n}-clear-match-counts`,operation:`GPUPointInPolygonJoin`,view:t.pointMatchCounts,type:`u32`,value:`0u`})),f.push(...new R({id:`${n}-sort-polygons`,keys:i,values:r,outputKeys:a,outputValues:c}).getCommandNodes(e),...new R({id:`${n}-sort-owners`,keys:c,values:a,outputKeys:u,outputValues:d}).getCommandNodes(e)),f.push(o(e,{id:`${n}-count-distinct`,operation:`GPUPointInPolygonJoin`,bindings:[{name:`owners`,view:u,type:`u32`,access:`read`},{name:`polygons`,view:d,type:`u32`,access:`read`},...t.polygonMembershipCounts?[{name:`counts`,view:t.polygonMembershipCounts,type:`atomic<u32>`,access:`read_write`}]:[],...t.pointMatchCounts?[{name:`matches`,view:t.pointMatchCounts,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:r.length,body:`let owner = owners[ownersOffset + index]; let polygon = polygons[polygonsOffset + index];
  if (owner >= ${t.queryCount}u || polygon >= ${t.polygonCount}u) { return; }
  if (index > 0u && owners[ownersOffset + index - 1u] == owner && polygons[polygonsOffset + index - 1u] == polygon) { return; }
  ${t.polygonMembershipCounts?`atomicAdd(&counts[countsOffset + polygon], 1u);`:``}
  ${t.pointMatchCounts?`atomicAdd(&matches[matchesOffset + owner], 1u);`:``}`})),f}var z=`GPUPointInPolygonJoin`,B=4294967295,V=2147483646,_e=4,ve=1024,H=1024,U=80,W=8;function G(e){return e.coordinateSpace===`longitude-latitude`?{coordinateSpace:`longitude-latitude`,metric:`none`,...e.edgeModel===void 0?{}:{edgeModel:e.edgeModel},...e.datum===void 0?{}:{datum:e.datum}}:e}var K=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),edgeModels:h,metrics:Object.freeze([`none`,`native`])}),q=256,J=class{id;props;featureCount;leafCapacity;candidateCapacity;candidatePages;boundaryRule;spatialContext;spatialSort;querySort;edgeSlabs;estimatedCommandNodeCount;constructor(t){this.id=t.id??`point-in-polygon-join`;let{id:r}=this,{output:i,...a}=t,o=a.representationFrames;o!==void 0&&(n(r,o?.points!=null&&o.polygons!=null,`representationFrames must declare both points and polygons frames`),c(r,o.points,o.polygons,`horizontal`));let s=X(t.points),l=d(i,[`pointFeatureIds`,`pointFeatureRows`,`polygonAssignmentCounts`,`polygonMembershipCounts`,`featurePolygonMembership`,`pointMatchCounts`,`matches`,`candidateTruncated`,`status`]),u=l.matches?d(l.matches,[`ids`,`status`]):void 0,f=Object.freeze({...a,points:Z(s),polygons:d(t.polygons,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),output:Object.freeze({...l,status:d(l.status,[`overflow`,`candidateOverflow`,`candidateCount`,`uncertainCount`,`antimeridianUncertainCount`,`poleUncertainCount`]),matches:u?Object.freeze({...u,status:d(u.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`])}):void 0})});this.props=f;let{points:p,polygons:h,output:_}=f,{status:v}=_;if(n(r,!!(_.pointFeatureIds||_.pointFeatureRows),`output needs pointFeatureIds or pointFeatureRows`),p.kind!==`points`||h.kind!==`polygons`)throw Error(`${r} needs point and polygon geometry`);let y=p.featureOffsets!==void 0,b=y?p.featureOffsets.length-1:p.positions.length;y&&e(r,p);for(let e of E(p.positions))T(e,[`float32x2`],`${r} points.positions`);for(let[e,t]of Object.entries({...Q(f),...$(f)}))if(t){S(r,`${e}.length`,t.length,0,B);for(let n of E(t))S(r,`${e} chunk.length`,n.length,0,B)}I(r,`polygons`,h,{allowEmpty:!0}),this.featureCount=h.featureOffsets.length-1,_.featurePolygonMembership&&(T(_.featurePolygonMembership,[`uint32`],`${r} output.featurePolygonMembership`),n(r,_.featurePolygonMembership.length===b*this.featureCount,`output.featurePolygonMembership needs input feature count * polygon count rows`)),_.pointMatchCounts&&(T(_.pointMatchCounts,[`uint32`],`${r} output.pointMatchCounts`),n(r,_.pointMatchCounts.length===b,`output.pointMatchCounts needs one row per input feature (${b})`));for(let[e,t]of[[`output.pointFeatureIds`,_.pointFeatureIds],[`output.pointFeatureRows`,_.pointFeatureRows],[`points.sourceIds`,p.sourceIds]]){for(let n of t?E(t):[])T(n,[`uint32`],`${r} ${e}`);y?t&&n(r,!w(t)&&t.length===b,`${e} needs one packed row per multipart feature (${b})`):O(r,e,p.positions,t)}for(let[e,t]of[[`polygons.sourceIds`,h.sourceIds],[`output.polygonAssignmentCounts`,_.polygonAssignmentCounts],[`output.polygonMembershipCounts`,_.polygonMembershipCounts]])if(t&&(T(t,[`uint32`],`${r} ${e}`),t.length!==this.featureCount))throw Error(`${r} ${e} needs one row per feature`);if(P(r,v),L(r,[_.featurePolygonMembership],[_.polygonMembershipCounts,_.pointMatchCounts]),_.candidateTruncated){for(let e of E(_.candidateTruncated))T(e,[`uint32`],`${r} output.candidateTruncated`);if(y&&n(r,!w(_.candidateTruncated),`output.candidateTruncated needs packed multipart feature rows`),!y&&w(_.candidateTruncated)&&O(r,`output.candidateTruncated`,p.positions,_.candidateTruncated),_.candidateTruncated.length!==b)throw Error(`${r} output.candidateTruncated needs one row per point`)}if(_.matches&&ne(r,_.matches),this.candidateCapacity=f.candidateCapacity,S(r,`candidateCapacity`,this.candidateCapacity,1,V),this.leafCapacity=f.leafCapacity??C(Math.max(this.featureCount,1)),x(r,`leafCapacity`,this.leafCapacity),f.spatialContext?.coordinateSpace===`longitude-latitude`&&f.spatialContext.metric!==`none`)throw Error(`${r} needs metric 'none' on longitude-latitude`);if(this.spatialContext=m(r,f.spatialContext,K),g(r,`polygons`,f.polygonsSpatialContext,this.spatialContext,K.edgeModels),f.boundaryRule!==void 0&&![`half-open`,`closed`,`open`].includes(f.boundaryRule))throw Error(`${r} boundaryRule must be 'half-open', 'closed' or 'open'`);if(this.boundaryRule=f.boundaryRule??`half-open`,this.spatialSort=f.prepared?.spatialSort??f.spatialSort??M(this.featureCount),this.querySort=f.querySort??j(f.points.positions.length,this.featureCount),this.edgeSlabs=f.edgeSlabs??f.prepared?.edgeSlabs??N(h.positions.length,this.candidateCapacity,this.featureCount),f.prepared&&(this.leafCapacity=f.prepared.leafCapacity,!F(f.prepared.geometry,h)))throw Error(`${r} prepared must index the same polygon views`);S(r,`point offset scratch words`,p.positions.length+5*E(p.positions).length,0,B),this.candidatePages=k(h.positions.buffer.graph.device,r,this.candidateCapacity,f.candidateTileCapacity,this.edgeSlabs?16:8,0,E(p.positions).length);let ee=this.querySort&&E(p.positions).some(e=>e.length>=2),te=E(p.positions).filter(e=>e.length>0).length;this.estimatedCommandNodeCount=this.candidatePages.estimatedCommandNodeCount+H+te*(ee?U:W),D(r,this.estimatedCommandNodeCount),A(r,Object.values(Q(f,this.edgeSlabs)),Object.values($(f)),[{pointFeatureIds:_.pointFeatureIds,pointFeatureRows:_.pointFeatureRows,polygonAssignmentCounts:_.polygonAssignmentCounts},{overflow:_.status.overflow,candidateCount:_.status.candidateCount,uncertainCount:_.status.uncertainCount,matchCount:_.matches?.status.count,matchOverflow:_.matches?.status.overflow,matchRequired:_.matches?.status.requiredCount},...this.spatialContext.coordinateSpace===`longitude-latitude`?[{antimeridian:_.status.antimeridianUncertainCount,pole:_.status.poleUncertainCount}]:[]]),p.positions.length>0&&L(r,[h.sourceIds],[_.pointFeatureIds,_.pointFeatureRows,_.polygonAssignmentCounts]),f.prepared&&L(r,[(f.prepared.isDeclaredIn(h.positions.buffer.graph)?f.prepared.storage:f.prepared.props.storage)?.overflow],[_.status.overflow,_.status.candidateCount,_.status.uncertainCount,_.matches?.status.count,_.matches?.status.overflow,_.matches?.status.requiredCount])}getCommandNodes(e){let{id:n,props:c,featureCount:d,leafCapacity:m,candidateCapacity:h}=this,{output:g}=c,_=c.points.positions,{matches:v,status:b}=g,x=c.points.featureOffsets!==void 0,C=x?c.points.featureOffsets.length-1:_.length;if(c.prepared&&!c.prepared.isDeclaredIn(e))throw Error(`${n} requires prepared to be added to the graph first`);let T=c.prepared?.getGeometry(e),D=T?.kind===`polygons`?{...T,sourceIds:c.polygons.sourceIds}:c.polygons,ne={...Q(c,this.edgeSlabs),...$(c)};pe(e,n,ne,{});let O=(t,r,i)=>{ee(e.device,n,t,r,i),S(n,`${t} byteLength (device.limits.maxBufferSize)`,Math.max(4,r),0,e.device.limits.maxBufferSize)};if(g.featurePolygonMembership&&(O(`feature-polygon membership`,C*d*4,`reduce the input feature or polygon count`),O(`multipart feature assignment`,C*4,`reduce the input feature count`)),x&&O(`multipart feature assignment`,C*4,`reduce input feature count`),(g.pointMatchCounts||g.polygonMembershipCounts)&&O(`multipart distinct candidate pairs`,this.candidateCapacity*4,`reduce candidateCapacity`),O(`point assignment, probe and match scratch`,(_.length+5*E(_).length)*Uint32Array.BYTES_PER_ELEMENT,`reduce points.positions.length; join scratch requires one packed binding`),O(`state`,20,`use a device supporting at least 20-byte storage bindings`),O(`candidate pairs`,this.candidatePages.capacity*(this.edgeSlabs?4:2)*Uint32Array.BYTES_PER_ELEMENT,`reduce candidateCapacity`),!c.prepared)O(`BVH node bounds and children`,(2*m-1)*8,`reduce leafCapacity`),O(`BVH leaf IDs`,m*4,`reduce leafCapacity`),O(`feature bounds and sorted bounds`,d*8,`reduce polygons feature count`),O(`feature radix histogram`,16*Math.ceil(d/256)*4,`reduce polygons feature count`),O(`feature sort tile bounds`,Math.ceil(d/256)*16,`reduce polygons feature count`);else for(let e of Object.values(c.prepared.storage))O(`prepared BVH storage`,u(e).size,`reduce prepared leafCapacity`);this.querySort&&(O(`point query sort`,_.length*4,`reduce points.positions.length`),O(`point query radix histogram`,16*Math.ceil(_.length/256)*4,`reduce points.positions.length`));let k;if(this.edgeSlabs){let t=c.prepared?.edgeSlabStorage;if(t)for(let e of[t.slabs.params,t.slabs.slabOffsets,t.slabs.slabEntries,t.layout])O(`prepared edge slab storage`,u(e).size,`reduce the prepared polygon index size`);else{let t=D.positions.length,n=D.polygonOffsets.length-1;O(`edge slab parameters`,Math.max(n,1)*6*4,`reduce polygons part count or disable edgeSlabs`),O(`edge slab owner scan`,(n+1)*4,`reduce polygons part count or disable edgeSlabs`),O(`edge slab ring owners`,Math.max(D.ringOffsets.length-1,1)*4,`reduce polygons ring count or disable edgeSlabs`),O(`edge slab vertex owners`,t*4,`reduce polygons vertex count or disable edgeSlabs`),O(`edge slab offsets`,(Math.floor(t/4)+2)*4,`reduce polygons vertex count or disable edgeSlabs`),O(`edge slab base edges`,t*8,`reduce polygons vertex count or disable edgeSlabs`),k=Math.min(te(e.device,8,t),Math.max(_e*t,ve)),O(`edge slab entries`,(t+k)*8,`reduce polygons vertex count or disable edgeSlabs`),O(`edge slab layout`,oe(t,d)*4,`reduce polygons feature count or disable edgeSlabs`)}}he(e,n,8);let A=_.length,j=[];if(this.spatialContext.coordinateSpace===`longitude-latitude`&&i(b)){for(let t of[`antimeridianUncertainCount`,`poleUncertainCount`]){let r=b[t];r&&j.push(s(e,{id:`${n}-clear-${t}`,operation:z,view:r,type:`u32`,value:`0u`,componentCount:1}))}j.push(r(e,{id:`${n}-lon-lat-polygon-check-0`,operation:z,positions:D.positions,ringOffsets:D.ringOffsets,status:b}))}let M;if(c.prepared){let{storage:e}=c.prepared;M={...e,internalNodeCount:c.prepared.bvhInternalNodeCount}}else{let t=l(e,`${n}-feature-minima`,`float32x2`,d),r=l(e,`${n}-feature-maxima`,`float32x2`,d);d>0&&j.push(se(e,{id:`${n}-bounds`,operation:z,featureCount:d,source:D,minima:t,maxima:r}));let i=ue(e,n,z,t,r,m,this.spatialSort,void 0,this.props.spatialSortCurve);j.push(...i.nodes),M=i.bvh}let N=l(e,`${n}-state`,`uint32`,5),P=l(e,`${n}-assignment`,`uint32`,A),F=x?l(e,`${n}-feature-assignment`,`uint32`,C):P;x&&j.push(s(e,{id:`${n}-clear-feature-assignment`,operation:z,view:F,type:`u32`,value:`0xffffffffu`}));let I=!!(g.pointMatchCounts||g.polygonMembershipCounts),L=I?l(e,`${n}-match-owners`,`uint32`,this.candidateCapacity):void 0,R=I?l(e,`${n}-match-polygons`,`uint32`,this.candidateCapacity):void 0;for(let t of[L,R])t&&j.push(s(e,{id:`${n}-clear-${t===L?`owners`:`polygons`}`,operation:z,view:t,type:`u32`,value:`0xffffffffu`}));let B,V;(x||g.featurePolygonMembership||I)&&(B=g.featurePolygonMembership,x&&(V=l(e,`${n}-part-owners`,`uint32`,A),j.push(t(e,`${n}-part-owners`,c.points,V))),B&&j.push(s(e,{id:`${n}-clear-feature-pairs`,operation:z,view:B,type:`u32`,value:`0u`})));let H=this.edgeSlabs,U=H?4:2,W=l(e,`${n}-candidate-pairs`,`uint32x2`,this.candidatePages.capacity*(U/2)),G=H?void 0:l(e,`${n}-candidate-points`,`float32x2`,this.candidatePages.capacity),K,J;if(H){let t=c.prepared?.edgeSlabStorage;if(t)({slabs:K,layout:J}=t);else{let t=y(e,{id:`${n}-edges`,operation:z,owner:`polygon`,entryCapacity:k||void 0,positions:D.positions,polygonOffsets:D.polygonOffsets,ringOffsets:D.ringOffsets}),r=re(e,{id:`${n}-edges`,operation:z,polygons:D});j.push(...t.nodes,...r.nodes),K=t.slabs,J=r.layout}}let Y=l(e,`${n}-pair-classifications`,`uint32`,this.candidatePages.capacity);j.push(ce(e,{id:`${n}-clear`,operation:z,state:N,assignment:P,pointCount:A}));for(let[t,r]of[[`assignment-counts`,g.polygonAssignmentCounts],[`membership-counts`,g.polygonMembershipCounts]])r&&j.push(s(e,{id:`${n}-clear-${t}`,operation:z,view:r,type:`u32`,value:`0u`}));let X=x?l(e,`${n}-part-truncated`,`uint32`,A):g.candidateTruncated,Z=w(X)?l(e,`${n}-internal-candidate-truncated`,`uint32`,A):X,ye=l(e,`${n}-page-counts`,`uint32`,A),be=l(e,`${n}-page-offsets`,`uint32`,A+5*E(_).length,me.STORAGE|me.INDIRECT),xe=new Map;for(let t=0;t<this.candidatePages.pageCount;t++){let n=this.candidatePages.pageCount>1?`${this.id}-tile-${t}`:this.id,r=this.candidatePages.capacity,i=t*r,s=Math.min(r,this.candidateCapacity-i);if(j.push(...ae(e,{id:`${n}-probe`,operation:z,points:_,bvh:M,featureCount:d,candidateCapacity:this.candidateCapacity,page:{firstSlot:i,length:s,initialize:t===0,counts:ye,offsets:be,orders:xe,metadataRow:A},state:N,candidatePairs:W,candidatePoints:G,packedCandidates:H,pointRowScale:1,pointRowOffset:0,querySort:this.querySort,candidateTruncated:Z,candidateOverflow:g.status.candidateOverflow,bvhOverflow:M.overflow})),t===0&&!x&&w(g.candidateTruncated)&&Z){let t=0;for(let[r,i]of g.candidateTruncated.data.entries())i.length>0&&j.push(ie(e,{id:`${n}-candidate-truncated-${r}`,operation:z,bindings:[{name:`flags`,view:Z,type:`u32`,access:`read`},{name:`outputFlags`,view:i,type:`u32`,access:`read_write`}],invocationCount:i.length,firstRow:t,body:`outputFlags[outputFlagsOffset + index] = flags[flagsOffset + CHUNK_FIRST_ROW + index];`})),t+=i.length}j.push(ie(e,{id:`${n}-page-count`,operation:z,invocationCount:1,firstRow:0,candidatePageFirstSlot:i,candidatePageLength:s,bindings:[{name:`state`,view:N,type:`u32`,access:`read_write`}],body:`let retained = min(state[stateOffset], ${this.candidateCapacity}u);
  let first = min(CANDIDATE_PAGE_FIRST_SLOT, retained);
  state[stateOffset + 4u] = min(retained - first, CANDIDATE_PAGE_LENGTH);`}));let c=a(e,{id:`${n}-candidate-dispatch`,operation:z,count:N,countRow:4,maximumItemCount:r});j.push(c.updateNode),K&&J?j.push(this.createSlabClassifyNode(e,{polygons:D,condition:c.condition,id:n,capacity:r,state:N,candidatePairs:W,pairClassifications:Y,slabs:K,edgeLayout:J})):j.push(o(e,{id:`${n}-classify`,operation:z,variant:`classify-exact`,bindings:[{name:`state`,view:N,type:`u32`,access:`read`},{name:`candidatePairs`,view:W,type:`u32`,access:`read`},{name:`candidatePoints`,view:G,type:`f32`,access:`read`},{name:`featureOffsets`,view:D.featureOffsets,type:`u32`,access:`read`},{name:`polygonPositions`,view:D.positions,type:`f32`,access:`read`},{name:`polygonOffsets`,view:D.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:D.ringOffsets,type:`u32`,access:`read`},{name:`pairClassifications`,view:Y,type:`u32`,access:`read_write`}],invocationCount:r,condition:c.condition,declarations:`const CANDIDATE_CAPACITY: u32 = ${r}u;
  const POLYGON_COUNT: u32 = ${D.polygonOffsets.length-1}u;
  const RING_COUNT: u32 = ${D.ringOffsets.length-1}u;
  const VERTEX_COUNT: u32 = ${D.positions.length}u;
  const OUTSIDE: u32 = ${f.outside}u;
  const INSIDE: u32 = ${f.inside}u;
  const BOUNDARY: u32 = ${f.boundary}u;
  const UNCERTAIN: u32 = ${f.uncertain}u;
  const HALF_OPEN_OWNER_BIT: u32 = ${q}u;
  ${p}
  fn readVertex(vertexIndex: u32) -> vec2f {
    return vec2f(
      polygonPositions[polygonPositionsOffset + vertexIndex * 2u],
      polygonPositions[polygonPositionsOffset + vertexIndex * 2u + 1u]
    );
  }
  // Exact even/odd classification, or UNCERTAIN when some orientation has no sign. A BOUNDARY result
  // also carries HALF_OPEN_OWNER_BIT when the point belongs to the feature under the half-open rule.
  //
  // Half-open rule: classify the point moved by (epsilon^2, epsilon) with epsilon infinitesimal. The
  // crossing test against an edge only changes when the point is on the edge's supporting line, where
  // the sign of the moved point is the sign of dx (the epsilon term), or of -dy for a vertical edge
  // (the epsilon^2 term). The y comparisons are unchanged because a vertex y is either equal to the
  // point's y or at least one ulp away.
  fn classifyExactly(point: vec2f, geometryStart: u32, geometryEnd: u32) -> u32 {
    var geometryInside = false;
    var geometryOwned = false;
    var onBoundary = false;
    for (var polygonIndex = geometryStart; polygonIndex < geometryEnd; polygonIndex++) {
      let polygonStart = polygonOffsets[polygonOffsetsOffset + polygonIndex];
      let polygonEnd = polygonOffsets[polygonOffsetsOffset + polygonIndex + 1u];
      // Malformed offsets cannot be classified; an empty part contains nothing (as in shapely) and
      // must not hide the other parts of the feature.
      if (polygonStart > polygonEnd || polygonEnd > RING_COUNT) { return UNCERTAIN; }
      var polygonInside = false;
      var polygonOwned = false;
      for (var ringIndex = polygonStart; ringIndex < polygonEnd; ringIndex++) {
        let ringStart = ringOffsets[ringOffsetsOffset + ringIndex];
        let ringEnd = ringOffsets[ringOffsetsOffset + ringIndex + 1u];
        if (ringEnd < ringStart || ringEnd > VERTEX_COUNT) { return UNCERTAIN; }
        // A ring with fewer than 3 vertices bounds no area: skip it, as shapely treats empty parts.
        if (ringEnd < ringStart + 3u) { continue; }
        var previous = readVertex(ringEnd - 1u);
        for (var vertexIndex = ringStart; vertexIndex < ringEnd; vertexIndex++) {
          let current = readVertex(vertexIndex);
          let sign = orientSign(previous, current, point);
          if (sign == 2) { return UNCERTAIN; }
          var side = sign;
          if (sign == 0) {
            if (point.x >= min(previous.x, current.x) && point.x <= max(previous.x, current.x) &&
                point.y >= min(previous.y, current.y) && point.y <= max(previous.y, current.y)) {
              onBoundary = true;
            }
            side = select(select(0, -1, current.x < previous.x), 1, current.x > previous.x);
            if (side == 0) {
              side = select(select(0, 1, current.y < previous.y), -1, current.y > previous.y);
            }
          }
          if ((previous.y > point.y) != (current.y > point.y)) {
            if (current.y > previous.y && sign > 0) { polygonInside = !polygonInside; }
            if (current.y < previous.y && sign < 0) { polygonInside = !polygonInside; }
            if ((current.y > previous.y && side > 0) || (current.y < previous.y && side < 0)) {
              polygonOwned = !polygonOwned;
            }
          }
          previous = current;
        }
      }
      geometryInside = geometryInside || polygonInside;
      geometryOwned = geometryOwned || polygonOwned;
    }
    if (onBoundary) { return BOUNDARY | select(0u, HALF_OPEN_OWNER_BIT, geometryOwned); }
    return select(OUTSIDE, INSIDE, geometryInside);
  }`,body:`let activeCount = min(state[stateOffset + 4u], CANDIDATE_CAPACITY);
    if (index >= activeCount) { return; }
    let featureRow = candidatePairs[candidatePairsOffset + index * 2u + 1u];
    let geometryStart = featureOffsets[featureOffsetsOffset + featureRow];
    let geometryEnd = featureOffsets[featureOffsetsOffset + featureRow + 1u];
    var classification = UNCERTAIN;
    if (geometryStart <= geometryEnd && geometryEnd <= POLYGON_COUNT) {
      let point = vec2f(candidatePoints[candidatePointsOffset + index * 2u], candidatePoints[candidatePointsOffset + index * 2u + 1u]);
      classification = classifyExactly(point, geometryStart, geometryEnd);
    }
    pairClassifications[pairClassificationsOffset + index] = classification;`})),j.push(o(e,{id:`${n}-resolve`,operation:z,variant:`resolve`,bindings:[{name:`state`,view:N,type:`atomic<u32>`,access:`read_write`},{name:`candidatePairs`,view:W,type:`u32`,access:`read`},{name:`pairClassifications`,view:Y,type:`u32`,access:`read`},{name:`assignment`,view:F,type:`atomic<u32>`,access:`read_write`},...V?[{name:`partOwners`,view:V,type:`u32`,access:`read`}]:[],...B?[{name:`featurePairs`,view:B,type:`atomic<u32>`,access:`read_write`}]:[],...L&&R?[{name:`matchOwners`,view:L,type:`u32`,access:`read_write`},{name:`matchPolygons`,view:R,type:`u32`,access:`read_write`}]:[]],invocationCount:r,condition:c.condition,declarations:`const CANDIDATE_CAPACITY: u32 = ${r}u;
const INSIDE: u32 = ${f.inside}u;
const BOUNDARY: u32 = ${f.boundary}u;
const UNCERTAIN: u32 = ${f.uncertain}u;
const HALF_OPEN_OWNER_BIT: u32 = ${q}u;
const BOUNDARY_CLOSED: bool = ${this.boundaryRule===`closed`};
const BOUNDARY_HALF_OPEN: bool = ${this.boundaryRule===`half-open`};`,body:`let activeCount = min(atomicLoad(&state[stateOffset + 4u]), CANDIDATE_CAPACITY);
  if (index >= activeCount) { return; }
  let pointRow = candidatePairs[candidatePairsOffset + index * ${U}u];
  let featureRow = candidatePairs[candidatePairsOffset + index * ${U}u + 1u];
  let word = pairClassifications[pairClassificationsOffset + index];
  let classification = word & ~HALF_OPEN_OWNER_BIT;
  let owned = BOUNDARY_CLOSED || (BOUNDARY_HALF_OPEN && (word & HALF_OPEN_OWNER_BIT) != 0u);
  if (classification == INSIDE || (owned && classification == BOUNDARY)) {
    let owner = ${V?`partOwners[partOwnersOffset + pointRow]`:`pointRow`};
    if (owner < ${C}u) {
      atomicMin(&assignment[assignmentOffset + owner],featureRow);
      ${B?`atomicStore(&featurePairs[featurePairsOffset + owner * `+d+`u + featureRow],1u);`:``}
      ${L?`matchOwners[matchOwnersOffset + `+i+`u + index] = owner; matchPolygons[matchPolygonsOffset + `+i+`u + index] = featureRow;`:``}
    }
  } else if (classification == UNCERTAIN) {
    atomicAdd(&state[stateOffset + 1u], 1u);
  }`}))}return L&&R&&j.push(...ge(e,{id:`${n}-distinct`,owners:L,polygons:R,queryCount:C,polygonCount:d,polygonMembershipCounts:g.polygonMembershipCounts,pointMatchCounts:g.pointMatchCounts})),x&&g.candidateTruncated&&Z&&j.push(o(e,{id:`${n}-reduce-truncation`,operation:z,bindings:[{name:`offsets`,view:c.points.featureOffsets,type:`u32`,access:`read`},{name:`parts`,view:Z,type:`u32`,access:`read`},{name:`features`,view:g.candidateTruncated,type:`u32`,access:`read_write`}],invocationCount:C,body:`var truncated = 0u;
  for (var part = offsets[offsetsOffset + index]; part < min(offsets[offsetsOffset + index + 1u], ${A}u); part++) { truncated |= parts[partsOffset + part]; }
  features[featuresOffset + index] = truncated;`})),j.push(...fe(e,{id:`${n}-assign`,operation:z,assignment:F,pointFeatureIds:g.pointFeatureIds,pointFeatureRows:g.pointFeatureRows,featureIds:D.sourceIds,polygonAssignmentCounts:g.polygonAssignmentCounts})),v&&j.push(...de(e,{id:`${n}-collect-matches`,operation:z,points:x?g.pointFeatureIds??g.pointFeatureRows:_,assignment:F,state:N,sourceIds:c.points.sourceIds,matches:v})),j.push(...le(e,{id:`${n}-finalize`,operation:z,state:N,bvhOverflow:M.overflow,candidateCapacity:h,overflow:b.overflow,candidateCount:b.candidateCount,uncertainCount:b.uncertainCount,matches:v})),j}createSlabClassifyNode(e,t){let{id:n,capacity:r}=t,{polygons:i}=t,a=v({owner:`polygonIndex`,lowY:`point.y`,highY:`point.y`,getVertex:`readVertex`,pointNames:[`previous`,`current`],body:`let isUsableRing = ((edgeLayout[edgeLayoutOffset + (edgeStart >> 5u)] >> (edgeStart & 31u)) & 1u) != 0u;
        if (!isUsableRing) { continue; }
        let sign = orientSign(previous, current, point);
        if (sign == 2) { return UNCERTAIN; }
        var side = sign;
        if (sign == 0) {
          if (point.x >= min(previous.x, current.x) && point.x <= max(previous.x, current.x) &&
              point.y >= min(previous.y, current.y) && point.y <= max(previous.y, current.y)) {
            onBoundary = true;
          }
          side = select(select(0, -1, current.x < previous.x), 1, current.x > previous.x);
          if (side == 0) {
            side = select(select(0, 1, current.y < previous.y), -1, current.y > previous.y);
          }
        }
        if ((previous.y > point.y) != (current.y > point.y)) {
          if (current.y > previous.y && sign > 0) { polygonInside = !polygonInside; }
          if (current.y < previous.y && sign < 0) { polygonInside = !polygonInside; }
          if ((current.y > previous.y && side > 0) || (current.y < previous.y && side < 0)) {
            polygonOwned = !polygonOwned;
          }
        }`});return o(e,{id:`${n}-classify`,operation:z,variant:`classify-exact-slabs`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`polygonPositions`,view:i.positions,type:`f32`,access:`read`},...b(t.slabs),{name:`edgeLayout`,view:t.edgeLayout,type:`u32`,access:`read`},{name:`pairClassifications`,view:t.pairClassifications,type:`u32`,access:`read_write`}],invocationCount:r,condition:t.condition,declarations:`const CANDIDATE_CAPACITY: u32 = ${r}u;
const OUTSIDE: u32 = ${f.outside}u;
const INSIDE: u32 = ${f.inside}u;
const BOUNDARY: u32 = ${f.boundary}u;
const UNCERTAIN: u32 = ${f.uncertain}u;
const HALF_OPEN_OWNER_BIT: u32 = ${q}u;
const NO_PART: u32 = 0xffffffffu;
const FEATURE_BASE: u32 = ${Math.max(Math.ceil(i.positions.length/32),1)}u;
${p}
${_(t.slabs)}
fn readVertex(vertexIndex: u32) -> vec2f {
  return vec2f(
    polygonPositions[polygonPositionsOffset + vertexIndex * 2u],
    polygonPositions[polygonPositionsOffset + vertexIndex * 2u + 1u]
  );
}
// Same classification as the unslabbed classifyExactly, over the edges of the slab at point.y of
// each part: see the edgeSlabs prop. Parity is per part (each part is a slab owner) and combined
// with OR across parts.
fn classifySlabs(point: vec2f, partStart: u32, partEnd: u32) -> u32 {
  var geometryInside = false;
  var geometryOwned = false;
  var onBoundary = false;
  for (var polygonIndex = partStart; polygonIndex < partEnd; polygonIndex++) {
    var polygonInside = false;
    var polygonOwned = false;
    ${a}
    geometryInside = geometryInside || polygonInside;
    geometryOwned = geometryOwned || polygonOwned;
  }
  if (onBoundary) { return BOUNDARY | select(0u, HALF_OPEN_OWNER_BIT, geometryOwned); }
  return select(OUTSIDE, INSIDE, geometryInside);
}`,body:`let activeCount = min(state[stateOffset + 4u], CANDIDATE_CAPACITY);
  if (index >= activeCount) { return; }
  let candidate = candidatePairsOffset + index * 4u;
  let featureRow = candidatePairs[candidate + 1u];
  let point = vec2f(bitcast<f32>(candidatePairs[candidate + 2u]), bitcast<f32>(candidatePairs[candidate + 3u]));
  let feature = edgeLayoutOffset + FEATURE_BASE + featureRow * 2u;
  var classification = UNCERTAIN;
  let partStart = edgeLayout[feature];
  // A malformed feature (partStart == NO_PART) is UNCERTAIN, as in the unslabbed walk.
  if (partStart != NO_PART) {
    classification = classifySlabs(point, partStart, edgeLayout[feature + 1u]);
  }
  pairClassifications[pairClassificationsOffset + index] = classification;`})}},Y=[`kind`,`positions`,`featureOffsets`,`sourceIds`];function X(e){return d(e,Y)}function Z(e){return Object.freeze({kind:e.kind,positions:e.positions,featureOffsets:e.featureOffsets,sourceIds:e.sourceIds})}function Q(e,t=!0){let{points:n,polygons:r}=e;return{"points.positions":n.positions,"points.featureOffsets":n.featureOffsets,"points.sourceIds":e.output.matches&&n.positions.length>0?n.sourceIds:void 0,"polygons.positions":r.positions,"polygons.featureOffsets":r.featureOffsets,"polygons.polygonOffsets":r.polygonOffsets,"polygons.ringOffsets":r.ringOffsets,"polygons.sourceIds":n.positions.length>0?r.sourceIds:void 0,...Object.fromEntries(Object.entries(e.prepared?.isDeclaredIn(r.positions.buffer.graph)?e.prepared.storage:e.prepared?.props.storage??{}).map(([e,t])=>[`prepared.${e}`,t])),...t&&e.prepared?.edgeSlabStorage?{"prepared.slabParams":e.prepared.edgeSlabStorage.slabs.params,"prepared.slabOffsets":e.prepared.edgeSlabStorage.slabs.slabOffsets,"prepared.slabEntries":e.prepared.edgeSlabStorage.slabs.slabEntries,"prepared.edgeLayout":e.prepared.edgeSlabStorage.layout}:{}}}function $(e){let{output:t}=e,{matches:n,status:r}=t;return{"output.pointFeatureIds":t.pointFeatureIds,"output.pointFeatureRows":t.pointFeatureRows,"output.polygonAssignmentCounts":t.polygonAssignmentCounts,"output.polygonMembershipCounts":t.polygonMembershipCounts,"output.pointMatchCounts":t.pointMatchCounts,"output.featurePolygonMembership":t.featurePolygonMembership,"output.candidateTruncated":t.candidateTruncated,"output.status.overflow":r.overflow,"output.status.candidateOverflow":r.candidateOverflow,"output.status.candidateCount":r.candidateCount,"output.status.uncertainCount":r.uncertainCount,...e.spatialContext?.coordinateSpace===`longitude-latitude`?{"output.status.antimeridianUncertainCount":r.antimeridianUncertainCount,"output.status.poleUncertainCount":r.poleUncertainCount}:{},"output.matches.ids":n?.ids,"output.matches.status.count":n?.status.count,"output.matches.status.overflow":n?.status.overflow,"output.matches.status.requiredCount":n?.status.requiredCount,"output.matches.status.candidateOverflow":n?.status.candidateOverflow}}export{G as n,J as t};