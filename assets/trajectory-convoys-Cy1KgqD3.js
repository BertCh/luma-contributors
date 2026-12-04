import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{N as r,_ as i,j as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as c,r as l}from"./weak-component-forest-DgpVziQK.js";import{a as u,i as d,n as f}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as p}from"./gpu-compaction-By9Qv3eQ.js";import{b as m,d as h,m as g,r as _,s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./define-run-CmSjKmXo.js";import{a as x}from"./pointer-overlay-BrluZLp7.js";import{Ca as S}from"./entry-preview-BpX85BBF.js";var C=`GPUTrajectoryConvoys`,w=`trajectory-convoys`,T=1048576;function E({minimumGroupSize:e,minimumBucketCount:t}){return i(w,`minimumGroupSize`,e,2,32),i(w,`minimumBucketCount`,t,1,64),Uint32Array.of(e,t)}function D(e,t,n,r){let{trackCount:i,bucketCount:a,edges:o,parameters:s,output:c}=n,u=i*a,f=u*a,b=1+Math.floor(Math.log2(a)),x=u*i,S=Uint32Array.BYTES_PER_ELEMENT;d(e,t,{"trackCount * bucketCount component words":u*S,"trackCount * bucketCount adjacency offsets":(u+1)*S,"trackCount² * bucketCount adjacency slots":x*S,"trackCount * bucketCount interval-mask hierarchy":b*u*S,"trackCount * bucketCount² compaction words":f*S});let{layout:w}=g(e,{id:t,operation:C,invocationCount:u,workgroupSize:256,bindings:[]}),T=`${t}-internal`,E=(t,n)=>m(e,`${T}-${t}`,`uint32`,n),D=E(`adjacency-masks`,u),k=E(`offsets`,u+1),A=E(`neighbors`,x),j=E(`core-mask`,u),M=E(`parents`,u),N=E(`cluster-labels`,u),P=E(`converged`,1),F=E(`iteration-count`,1),I=E(`invalid-count`,1),L=E(`input-evidence`,3),R=E(`root-masks`,u),z=E(`interval-masks`,b*u),B=E(`candidate-ids`,f),V=E(`flags`,f),H=E(`compact-ids`,f),U=E(`required-count`,1),W=`const TRACK_COUNT: u32 = ${i}u;
const BUCKET_COUNT: u32 = ${a}u;
const VERTEX_COUNT: u32 = ${u}u;`,G=[y(e,{id:`${t}-clear-adjacency`,operation:C,view:D,type:`u32`,value:`0u`}),y(e,{id:`${t}-clear-invalid-count`,operation:C,view:I,type:`u32`,value:`0u`}),v(e,{id:`${t}-offsets`,operation:C,variant:`prepare-bucket-vertices`,bindings:[h(`offsets`,k,`read_write`)],invocationCount:u+1,declarations:W,body:`offsets[offsetsOffset + index] = index * TRACK_COUNT;`})];o.leftRows.length>0&&G.push(v(e,{id:`${t}-observe-edges`,operation:C,variant:`observe-edges`,bindings:[h(`leftRows`,o.leftRows),h(`rightRows`,o.rightRows),h(`buckets`,o.buckets),h(`edgeCount`,o.status.count),h(`adjacencyMasks`,D,`atomic`),h(`invalidCount`,I,`atomic`)],invocationCount:o.leftRows.length,declarations:W,body:`if (index >= edgeCount[edgeCountOffset]) { return; }
  let leftRow = leftRows[leftRowsOffset + index];
  let rightRow = rightRows[rightRowsOffset + index];
  let bucketIndex = buckets[bucketsOffset + index];
  if (leftRow >= TRACK_COUNT || rightRow >= TRACK_COUNT || bucketIndex >= BUCKET_COUNT) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  if (leftRow != rightRow) {
    let bucketBase = bucketIndex * TRACK_COUNT;
    atomicOr(&adjacencyMasks[adjacencyMasksOffset + bucketBase + leftRow], 1u << rightRow);
    atomicOr(&adjacencyMasks[adjacencyMasksOffset + bucketBase + rightRow], 1u << leftRow);
  }`})),G.push(v(e,{id:`${t}-core-tracks`,operation:C,variant:`classify-bucket-core-tracks`,bindings:[h(`adjacencyMasks`,D),h(`parameters`,s),h(`coreMask`,j,`read_write`)],invocationCount:u,body:`let closedNeighborhoodSize = countOneBits(adjacencyMasks[adjacencyMasksOffset + index]) + 1u;
  coreMask[coreMaskOffset + index] = u32(closedNeighborhoodSize >= parameters[parametersOffset]);`}),v(e,{id:`${t}-adjacency`,operation:C,variant:`expand-core-adjacency`,bindings:[h(`adjacencyMasks`,D),h(`coreMask`,j),h(`neighbors`,A,`read_write`)],invocationCount:x,declarations:W,body:`let vertex = index / TRACK_COUNT;
  let neighborRow = index % TRACK_COUNT;
  let vertexRow = vertex % TRACK_COUNT;
  let neighbor = vertex - vertexRow + neighborRow;
  let present = neighborRow > vertexRow && coreMask[coreMaskOffset + vertex] != 0u &&
    coreMask[coreMaskOffset + neighbor] != 0u &&
    (adjacencyMasks[adjacencyMasksOffset + vertex] & (1u << neighborRow)) != 0u;
  neighbors[neighborsOffset + index] = select(VERTEX_COUNT, neighbor, present);`}),...l(e,{id:`${T}-components`,operation:C,offsets:k,neighbors:A,vertexMask:j,parents:M,converged:P,iterationCount:F,maximumIterations:r,solverWorkgroupCount:w.x*w.y*w.z}),O(e,t,o,s,I,L),v(e,{id:`${t}-initialize-clusters`,operation:C,variant:`initialize-cluster-membership`,bindings:[h(`parents`,M),h(`clusterLabels`,N,`read_write`),h(`rootMasks`,R,`read_write`)],invocationCount:u,body:`clusterLabels[clusterLabelsOffset + index] = parents[parentsOffset + index];
  rootMasks[rootMasksOffset + index] = 0u;`}),v(e,{id:`${t}-assign-borders`,operation:C,variant:`assign-border-tracks`,bindings:[h(`adjacencyMasks`,D),h(`parents`,M),h(`clusterLabels`,N,`atomic`)],invocationCount:x,declarations:W,body:`let vertex = index / TRACK_COUNT;
  let neighborRow = index % TRACK_COUNT;
  if (parents[parentsOffset + vertex] != 0xffffffffu) { return; }
  if ((adjacencyMasks[adjacencyMasksOffset + vertex] & (1u << neighborRow)) == 0u) { return; }
  let neighbor = vertex - vertex % TRACK_COUNT + neighborRow;
  let root = parents[parentsOffset + neighbor];
  if (root < VERTEX_COUNT) {
    atomicMin(&clusterLabels[clusterLabelsOffset + vertex], root);
  }`}),v(e,{id:`${t}-root-masks`,operation:C,variant:`collect-component-members`,bindings:[h(`clusterLabels`,N),h(`rootMasks`,R,`atomic`)],invocationCount:u,declarations:W,body:`let root = clusterLabels[clusterLabelsOffset + index];
  if (root < VERTEX_COUNT) {
    atomicOr(&rootMasks[rootMasksOffset + root], 1u << (index % TRACK_COUNT));
  }`}),v(e,{id:`${t}-base-membership`,operation:C,variant:`bucket-membership`,bindings:[h(`clusterLabels`,N),h(`rootMasks`,R),h(`intervalMasks`,z,`read_write`)],invocationCount:u,declarations:W,body:`let root = clusterLabels[clusterLabelsOffset + index];
  intervalMasks[intervalMasksOffset + index] = 0u;
  if (root < VERTEX_COUNT) {
    intervalMasks[intervalMasksOffset + index] = rootMasks[rootMasksOffset + root];
  }`}));for(let n=1;n<b;n++)G.push(v(e,{id:`${t}-intersect-${n}`,operation:C,variant:`double-interval-length`,bindings:[h(`intervalMasks`,z,`read_write`)],invocationCount:u,declarations:`${W}
override LEVEL: u32;`,constants:{LEVEL:n},body:`let bucketIndex = index / TRACK_COUNT;
  let halfLength = 1u << (LEVEL - 1u);
  let previous = intervalMasksOffset + (LEVEL - 1u) * VERTEX_COUNT + index;
  var members = 0u;
  if (bucketIndex + 2u * halfLength <= BUCKET_COUNT) {
    members = intervalMasks[previous] & intervalMasks[previous + halfLength * TRACK_COUNT];
  }
  intervalMasks[previous + VERTEX_COUNT] = members;`}));let K=`${W}

fn getBucketMask(bucketIndex: u32, trackRow: u32) -> u32 {
  return intervalMasks[intervalMasksOffset + bucketIndex * TRACK_COUNT + trackRow];
}

fn getWindowMask(firstBucket: u32, lastBucket: u32, trackRow: u32) -> u32 {
  let duration = lastBucket - firstBucket + 1u;
  let level = firstLeadingBit(duration);
  let span = 1u << level;
  let levelOffset = intervalMasksOffset + level * VERTEX_COUNT;
  let first = levelOffset + firstBucket * TRACK_COUNT + trackRow;
  let last = levelOffset + (lastBucket + 1u - span) * TRACK_COUNT + trackRow;
  return intervalMasks[first] & intervalMasks[last];
}`;G.push(v(e,{id:`${t}-find-convoys`,operation:C,variant:`maximal-consecutive-convoys`,bindings:[h(`parameters`,s),h(`inputEvidence`,L),h(`intervalMasks`,z),h(`candidateIds`,B,`read_write`),h(`flags`,V,`read_write`)],invocationCount:f,declarations:K,body:`candidateIds[candidateIdsOffset + index] = index;
  flags[flagsOffset + index] = 0u;
  // Incomplete input could invent splits or change maximal intervals; suppress results.
  if (inputEvidence[inputEvidenceOffset + 1u] != 0u) { return; }
  let trackRow = index % TRACK_COUNT;
  let windowIndex = index / TRACK_COUNT;
  let firstBucket = windowIndex / BUCKET_COUNT;
  let lastBucket = windowIndex % BUCKET_COUNT;
  if (lastBucket < firstBucket) { return; }
  if (lastBucket - firstBucket + 1u < parameters[parametersOffset + 1u]) { return; }
  let members = getWindowMask(firstBucket, lastBucket, trackRow);
  if (countOneBits(members) < parameters[parametersOffset] ||
      firstTrailingBit(members) != trackRow) { return; }
  if (firstBucket > 0u) {
    if ((getBucketMask(firstBucket - 1u, trackRow) & members) == members) { return; }
  }
  if (lastBucket + 1u < BUCKET_COUNT) {
    if ((getBucketMask(lastBucket + 1u, trackRow) & members) == members) { return; }
  }
  flags[flagsOffset + index] = 1u;`}),...new p({id:`${T}-compact-convoys`,input:B,flags:V,output:H,count:U}).getCommandNodes(e));let q=c.ids.length;q>0&&G.push(v(e,{id:`${t}-convoy-rows`,operation:C,variant:`publish-convoy-rows`,bindings:[h(`requiredCount`,U),h(`compactIds`,H),h(`intervalMasks`,z),h(`ids`,c.ids,`read_write`),h(`firstBuckets`,c.firstBuckets,`read_write`),h(`lastBuckets`,c.lastBuckets,`read_write`),h(`memberMasks`,c.memberMasks,`read_write`)],invocationCount:q,declarations:K,body:`if (index >= requiredCount[requiredCountOffset]) { return; }
  let candidate = compactIds[compactIdsOffset + index];
  let trackRow = candidate % TRACK_COUNT;
  let windowIndex = candidate / TRACK_COUNT;
  let firstBucket = windowIndex / BUCKET_COUNT;
  let lastBucket = windowIndex % BUCKET_COUNT;
  ids[idsOffset + index] = trackRow;
  firstBuckets[firstBucketsOffset + index] = firstBucket;
  lastBuckets[lastBucketsOffset + index] = lastBucket;
  memberMasks[memberMasksOffset + index] = getWindowMask(firstBucket, lastBucket, trackRow);`}));let{status:J}=c;return G.push(_(e,{id:`${t}-cardinality`,operation:C,requiredCount:U,output:{ids:c.ids,status:{count:J.count,overflow:J.overflow,requiredCount:J.requiredCount}}}),v(e,{id:`${t}-input-status`,operation:C,variant:`publish-input-status`,bindings:[h(`inputEvidence`,L),h(`invalidCount`,I),h(`candidateOverflowOut`,J.candidateOverflow,`read_write`),h(`inputIncompleteOut`,J.inputIncomplete,`read_write`),h(`invalidCountOut`,J.invalidCount,`read_write`)],invocationCount:1,body:`candidateOverflowOut[candidateOverflowOutOffset] = inputEvidence[inputEvidenceOffset];
  inputIncompleteOut[inputIncompleteOutOffset] = inputEvidence[inputEvidenceOffset + 1u];
  invalidCountOut[invalidCountOutOffset] = invalidCount[invalidCountOffset];`}),v(e,{id:`${t}-solver-status`,operation:C,variant:`publish-solver-status`,bindings:[h(`inputEvidence`,L),h(`requiredCount`,U),h(`converged`,P),h(`iterationCount`,F),h(`convergedOut`,J.converged,`read_write`),h(`iterationCountOut`,J.iterationCount,`read_write`),h(`iterationLimitReachedOut`,J.iterationLimitReached,`read_write`),h(`completeOut`,J.complete,`read_write`)],invocationCount:1,body:`let stable = converged[convergedOffset] != 0u;
  convergedOut[convergedOutOffset] = u32(stable);
  iterationCountOut[iterationCountOutOffset] = iterationCount[iterationCountOffset];
  iterationLimitReachedOut[iterationLimitReachedOutOffset] = u32(!stable);
  completeOut[completeOutOffset] = u32(stable && inputEvidence[inputEvidenceOffset + 1u] == 0u &&
    inputEvidence[inputEvidenceOffset + 2u] != 0u &&
    requiredCount[requiredCountOffset] <= ${q}u);`})),G}function O(e,t,n,r,i,a){let{status:o}=n;return v(e,{id:`${t}-check-input`,operation:C,variant:`check-input-evidence`,bindings:[h(`edgeCount`,o.count),h(`edgeOverflow`,o.overflow),...o.requiredCount?[h(`edgeRequiredCount`,o.requiredCount)]:[],...o.candidateOverflow?[h(`edgeCandidateOverflow`,o.candidateOverflow)]:[],...o.complete?[h(`edgeComplete`,o.complete)]:[],h(`parameters`,r),h(`invalidCount`,i),h(`inputEvidence`,a,`read_write`)],invocationCount:1,body:`let count = edgeCount[edgeCountOffset];
  let candidateLoss =
    count > ${n.leftRows.length}u || edgeOverflow[edgeOverflowOffset] != 0u${o.requiredCount?` || edgeRequiredCount[edgeRequiredCountOffset] > count`:``}${o.candidateOverflow?` || edgeCandidateOverflow[edgeCandidateOverflowOffset] != 0u`:``};
  let minimumGroupSize = parameters[parametersOffset];
  let minimumBucketCount = parameters[parametersOffset + 1u];
  let parametersValid = minimumGroupSize >= 2u && minimumGroupSize <= 32u &&
    minimumBucketCount >= 1u && minimumBucketCount <= 64u;
  let sourceCertified = ${o.complete?`edgeComplete[edgeCompleteOffset] == 1u`:`false`};
  let inputIncomplete = candidateLoss || invalidCount[invalidCountOffset] != 0u || !parametersValid${o.requiredCount?` || edgeRequiredCount[edgeRequiredCountOffset] < count`:``}${o.complete?` || !sourceCertified`:``};
  inputEvidence[inputEvidenceOffset] = u32(candidateLoss);
  inputEvidence[inputEvidenceOffset + 1u] = u32(inputIncomplete);
  inputEvidence[inputEvidenceOffset + 2u] = u32(sourceCertified);`})}var k=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`inputIncomplete`],A=class{id;estimatedCommandNodeCount;props;maximumIterations;constructor(l){let d=t(l,[`id`,`edges`,`trackCount`,`bucketCount`,`maximumIterations`,`parameters`,`output`]),f=d.id??`trajectory-convoys`;this.id=f;let{trackCount:p,bucketCount:m}=d;i(f,`trackCount`,p,2,32),i(f,`bucketCount`,m,1,64),this.maximumIterations=d.maximumIterations??Math.min(p+1,32),i(f,`maximumIterations`,this.maximumIterations,1,497),e(f,d.edges!=null&&typeof d.edges==`object`,`edges.status must supply count and overflow views`),e(f,d.output!=null&&typeof d.output==`object`,`output.status must supply the convoy status views`);let h=t(d.edges,[`leftRows`,`rightRows`,`buckets`,`status`]);e(f,h.status!=null&&typeof h.status==`object`,`edges.status must supply count and overflow views`);let g=t(h.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`]),_=Object.freeze({...h,status:g}),v=t(d.output,[`ids`,`firstBuckets`,`lastBuckets`,`memberMasks`,`status`]);e(f,v.status!=null&&typeof v.status==`object`,`output.status must supply the convoy status views`);let y=Object.freeze({...v,status:n(f,v.status,k)});this.props=Object.freeze({...d,edges:_,output:y});let b={"edges.leftRows":_.leftRows,"edges.rightRows":_.rightRows,"edges.buckets":_.buckets,"edges.status.count":g.count,"edges.status.overflow":g.overflow,"edges.status.requiredCount":g.requiredCount,"edges.status.candidateOverflow":g.candidateOverflow,"edges.status.complete":g.complete,parameters:d.parameters},x={"output.ids":y.ids,"output.firstBuckets":y.firstBuckets,"output.lastBuckets":y.lastBuckets,"output.memberMasks":y.memberMasks,...Object.fromEntries(k.map(e=>[`output.status.${e}`,y.status[e]]))},S={id:f,contributor:`GPUTrajectoryConvoys`};for(let[t,n]of Object.entries(b))(t!==`edges.status.requiredCount`&&t!==`edges.status.candidateOverflow`&&t!==`edges.status.complete`||n!==void 0)&&(e(f,n!=null,`${t} must be one packed uint32 view`),a(n,[`uint32`],S,t),t.startsWith(`edges.status.`)&&r(f,t,n,1));for(let[e,t]of Object.entries(x))a(t,[`uint32`],S,e),e.startsWith(`output.status.`)&&r(f,e,t,1);i(f,`edges.leftRows.length`,_.leftRows.length,0,T),r(f,`edges.rightRows`,_.rightRows,_.leftRows.length),r(f,`edges.buckets`,_.buckets,_.leftRows.length),r(f,`parameters`,d.parameters,2);let C=m**2*p;i(f,`output.ids.length`,y.ids.length,0,C),r(f,`output.firstBuckets`,y.firstBuckets,y.ids.length),r(f,`output.lastBuckets`,y.lastBuckets,y.ids.length),r(f,`output.memberMasks`,y.memberMasks,y.ids.length);let{status:w}=y;u(f,[{"output.ids":y.ids,"output.firstBuckets":y.firstBuckets,"output.lastBuckets":y.lastBuckets,"output.memberMasks":y.memberMasks},{"output.status.count":w.count,"output.status.overflow":w.overflow,"output.status.requiredCount":w.requiredCount},{"output.status.candidateOverflow":w.candidateOverflow,"output.status.inputIncomplete":w.inputIncomplete,"output.status.invalidCount":w.invalidCount},{"output.status.converged":w.converged,"output.status.iterationCount":w.iterationCount,"output.status.iterationLimitReached":w.iterationLimitReached,"output.status.complete":w.complete}]),s(f,x,b),this.estimatedCommandNodeCount=32+Math.floor(Math.log2(m))+c(m*p,this.maximumIterations),o(f,this.estimatedCommandNodeCount)}getCommandNodes(e){return f(e,this.id,this.props),D(e,this.id,this.props,this.maximumIterations)}},j=4,M=6,N=j*M**2,P=[[0,0,1],[0,1,2],[0,2,3],[1,0,1],[1,2,3],[2,0,2],[2,1,2],[2,1,3],[4,0,2],[4,1,2],[5,0,1],[5,1,2]],F=b({parameters:S,caption:`Each row is a track. Muted links show encounters. Colored spans show convoy membership.`,createInputs({world:e}){let t=e.width*.82/M,n=Array.from({length:M},(n,r)=>e.width*.13+(r+.5)*t),r=[.73,.57,.41,.25],i=r.flatMap(e=>n.flatMap(t=>[t,e])),a=P.flatMap(([e,t,i])=>{let a=n[e];return[a,r[t],a,r[i]]});return{bucketWidth:t,bucketPositions:n,trackPositions:r,points:Float32Array.from(i),links:Float32Array.from(a)}},build(e,t){let n=t=>e.allocate(t,`uint32`,1).view,r=e.allocate(`parameters`,`uint32`,2),i=e.allocate(`convoy-ids`,`uint32`,N),a=e.allocate(`first-buckets`,`uint32`,N),o=e.allocate(`last-buckets`,`uint32`,N),s=e.allocate(`member-masks`,`uint32`,N),c=e.allocate(`convoy-count`,`uint32`,1),l=(t,n)=>e.upload(t,`uint32`,Uint32Array.from(P,e=>e[n])).view;return e.graph.add(new A({trackCount:j,bucketCount:M,edges:{leftRows:l(`left-rows`,1),rightRows:l(`right-rows`,2),buckets:l(`buckets`,0),status:{count:e.upload(`edge-count`,`uint32`,Uint32Array.of(P.length)).view,overflow:e.upload(`edge-overflow`,`uint32`,Uint32Array.of(0)).view,complete:e.upload(`edge-complete`,`uint32`,Uint32Array.of(1)).view}},parameters:r.view,output:{ids:i.view,firstBuckets:a.view,lastBuckets:o.view,memberMasks:s.view,status:{count:c.view,requiredCount:n(`required-count`),overflow:n(`overflow`),candidateOverflow:n(`candidate-overflow`),inputIncomplete:n(`input-incomplete`),invalidCount:n(`invalid-count`),iterationCount:n(`iteration-count`),converged:n(`converged`),iterationLimitReached:n(`iteration-limit-reached`),complete:n(`complete`)}}})),{outputs:{ids:i,firstBuckets:a,lastBuckets:o,memberMasks:s,count:c,points:e.upload(`track-bucket-points`,`float32x2`,t.points),links:e.upload(`encounter-links`,`float32x4`,t.links)},update:({minimumGroupSize:e,minimumBucketCount:t})=>r.write(E({minimumGroupSize:e,minimumBucketCount:t}))}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o,s,c]=await Promise.all([t.count,t.ids,t.firstBuckets,t.lastBuckets,t.memberMasks].map(async e=>{let t=await n(e,0,e.length*4);return new Uint32Array(t.buffer,t.byteOffset,t.byteLength/4)}));if(i[0]===0)return null;let l=[],u=[],d=e.bucketWidth*.36;for(let t=0;t<i[0];t++){let n=e.bucketPositions[o[t]]-d,r=e.bucketPositions[s[t]]+d;for(let[i,o]of e.trackPositions.entries())c[t]&1<<i&&(l.push(n,o,r,o),u.push(a[t]))}return{spans:r(`convoy-spans`,`float32x4`,Float32Array.from(l)),colors:r(`convoy-colors`,`uint32`,Uint32Array.from(u))}},interaction:x(S,{kind:`pad`,hint:`set convoy thresholds`,x:`minimumBucketCount`,y:`minimumGroupSize`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`At least ${e.minimumBucketCount} buckets, ${e.minimumGroupSize} tracks`})}),draw({inputs:e,outputs:t,extra:n,world:r}){return[{layer:`lines`,context:!0,segments:t.links,radius:1.5},{layer:`dots`,context:!0,positions:t.points,radius:3},...n?[{layer:`lines`,segments:n.spans,segmentValues:n.colors,ramp:`categorical`,radius:4}]:[],{layer:`text`,labels:[...e.bucketPositions.map((e,t)=>({text:String(t),at:[e,.86],anchor:`center`})),...e.trackPositions.map((e,t)=>({text:String(t),at:[.08*r.width,e],anchor:`center`}))]}]}});export{F as default};