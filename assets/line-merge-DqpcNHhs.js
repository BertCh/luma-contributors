import{s as e}from"./hydrography-N8loF-Ds.js";import{c as t,d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{t as a}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{u}from"./wgsl-common-BKrfDSni.js";import{b as d}from"./spatial-context-DmS4L1rK.js";import{r as ee,t as f}from"./list-ranking-DN2Ze7TC.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as m,t as h}from"./geometry-storage-validation-B30NLr5Y.js";import{n as g}from"./define-run-CmSjKmXo.js";import{f as _,g as v,l as y,r as b}from"./lines-Dx6x66hs.js";import{qf as x}from"./entry-preview-BpX85BBF.js";var S=`GPULineMerge`,C=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`])});function w(e){let n=r(e,[`id`,`positions`,`lineOffsets`,`spatialContext`,`directed`,`output`]),i=r(n.output,[`chainOffsets`,`positions`,`status`,`sourceIds`,`lineChains`,`lineOrders`,`lineReversed`]);return Object.freeze({...n,spatialContext:n.spatialContext&&t(n.spatialContext),output:Object.freeze({...i,status:r(i.status,[`count`,`requiredCount`,`overflow`,`vertexCount`,`requiredVertexCount`])})})}var T=class{id;props;spatialContext;lineCount;constructor(e){let t=w(e);this.id=t.id??`line-merge`,this.spatialContext=d(this.id,t.spatialContext,C),this.props=t;let{id:n}=this,{output:r}=t;c(t.positions,[`float32x2`],`${n} positions`),c(r.positions,[`float32x2`],`${n} output.positions`);for(let[e,i]of[[`lineOffsets`,t.lineOffsets],[`output.chainOffsets`,r.chainOffsets],[`output.status.count`,r.status.count],[`output.status.requiredCount`,r.status.requiredCount],[`output.status.overflow`,r.status.overflow],[`output.status.vertexCount`,r.status.vertexCount],[`output.status.requiredVertexCount`,r.status.requiredVertexCount],[`output.sourceIds`,r.sourceIds],[`output.lineChains`,r.lineChains],[`output.lineOrders`,r.lineOrders],[`output.lineReversed`,r.lineReversed]])i&&c(i,[`uint32`],`${n} ${e}`);if(t.lineOffsets.length<2)throw Error(`${n} lineOffsets needs at least one line`);if(this.lineCount=t.lineOffsets.length-1,r.chainOffsets.length<this.lineCount+1)throw Error(`${n} output.chainOffsets must contain lineCount + 1 rows`);if(r.positions.length<t.positions.length)throw Error(`${n} output.positions must hold at least the input vertex count`);if(r.status.count.length!==1)throw Error(`${n} output.status.count must contain exactly one row`);for(let[e,t]of[[`requiredCount`,r.status.requiredCount],[`overflow`,r.status.overflow],[`vertexCount`,r.status.vertexCount],[`requiredVertexCount`,r.status.requiredVertexCount]])if(t&&t.length!==1)throw Error(`${n} output.status.${e} must contain exactly one row`);for(let[e,t]of[[`sourceIds`,r.sourceIds],[`lineChains`,r.lineChains],[`lineOrders`,r.lineOrders],[`lineReversed`,r.lineReversed]])if(t&&t.length!==this.lineCount)throw Error(`${n} output.${e} length must equal the line count`);let i=D(t);l(n,i,E(t));let a=i.filter(e=>e!==void 0).map(e=>e.buffer);if(new Set(a).size!==a.length)throw Error(`${n} outputs must use separate buffers`)}getCommandNodes(e){let{id:t,props:r,lineCount:c}=this,{output:l}=r;p(e,t,Object.fromEntries([...E(r),...D(r)].map((e,t)=>[String(t),e]))),m(e,t,{...h(c*2),lineColumnsAndScan:c*4});let d=c*2,g=r.directed===!0,_=(r,i,a)=>n(e,`${t}-${r}`,i,Math.max(a,1)),v=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),y=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),b=(n,r,i,a,s=``,l=``)=>o(e,{id:`${t}-${n}${l}`,operation:S,variant:n,bindings:r,invocationCount:i,declarations:`const LINE_COUNT: u32 = ${c}u;
const NONE: u32 = 0xffffffffu;
const INVALID_KEY: u32 = 0xffffffffu;
const DIRECTED: bool = ${g};
${s}`,body:a}),x=_(`key-y`,`uint32`,d),C=_(`key-x`,`uint32`,d),w=_(`endpoint-ids`,`uint32`,d),T=_(`partner`,`uint32`,d),O=_(`leader-exit`,`uint32`,c),k=_(`leader-vertices`,`uint32`,c),A=_(`flags`,`uint32`,c),j=_(`flag-scan`,`uint32`,c),M=_(`vertex-scan`,`uint32`,c),N=[[`requiredCount`,l.status.requiredCount,`requiredCount[requiredCountOffset] = chainCount;`],[`overflow`,l.status.overflow,`overflow[overflowOffset] = 0u;`],[`vertexCount`,l.status.vertexCount,`vertexCount[vertexCountOffset] = totalVertices;`],[`requiredVertexCount`,l.status.requiredVertexCount,`requiredVertexCount[requiredVertexCountOffset] = totalVertices;`]],P=N.flatMap(([e,t])=>t?[y(e,t)]:[]),F=N.flatMap(([,e,t])=>e?[t]:[]).join(`
  `),te=N.map(([,e])=>+!!e).join(``),I=[],L=a(e,{id:`${t}-sort`,operation:S,indices:w,indicesAreIdentity:!0,keys:[{view:C},{view:x}]}),ne=L.sortedIndices,re=L.sortedPrimaryKeys;I.push(b(`keys`,[v(`positions`,r.positions,`f32`),v(`lineOffsets`,r.lineOffsets),y(`keyY`,x),y(`keyX`,C),y(`endpointIds`,w)],d,`let line = index / 2u;
  let first = lineOffsets[lineOffsetsOffset + line];
  let last = lineOffsets[lineOffsetsOffset + line + 1u];
  endpointIds[endpointIdsOffset + index] = index;
  var x = 0.0;
  var y = 0.0;
  var valid = last >= first + 2u;
  if (valid) {
    let vertex = select(first, last - 1u, (index & 1u) == 1u);
    x = positions[positionsOffset + vertex * 2u];
    y = positions[positionsOffset + vertex * 2u + 1u];
    valid = isFiniteBits(x) && isFiniteBits(y);
  }
  if (valid) {
    x = select(x, 0.0, x == 0.0);
    y = select(y, 0.0, y == 0.0);
    keyX[keyXOffset + index] = bitcast<u32>(x);
    keyY[keyYOffset + index] = bitcast<u32>(y);
  } else {
    keyX[keyXOffset + index] = INVALID_KEY;
    keyY[keyYOffset + index] = INVALID_KEY;
  }`,u),...L.nodes,b(`partners`,[v(`sortedX`,re),v(`order`,ne),v(`keyY`,x),y(`partner`,T)],d,`let end = order[orderOffset + index];
  var result = NONE;
  if (sortedX[sortedXOffset + index] != INVALID_KEY) {
    let isLeftSame = index > 0u && isSame(index - 1u, index);
    let isRightSame = index + 1u < ENDPOINT_COUNT && isSame(index, index + 1u);
    if (isLeftSame && !isRightSame && !(index > 1u && isSame(index - 2u, index - 1u))) {
      result = order[orderOffset + index - 1u];
    } else if (isRightSame && !isLeftSame &&
        !(index + 2u < ENDPOINT_COUNT && isSame(index + 1u, index + 2u))) {
      result = order[orderOffset + index + 1u];
    }
    if (result != NONE && (result >> 1u) == (end >> 1u)) {
      result = NONE;
    }
    // Directed joins pair a line end (odd id) with a line start (even id).
    if (DIRECTED && result != NONE && ((result ^ end) & 1u) == 0u) {
      result = NONE;
    }
  }
  partner[partnerOffset + end] = result;`,`const ENDPOINT_COUNT: u32 = ${d}u;
fn isSame(a: u32, b: u32) -> bool {
  return sortedX[sortedXOffset + a] == sortedX[sortedXOffset + b] &&
    keyY[keyYOffset + order[orderOffset + a]] == keyY[keyYOffset + order[orderOffset + b]];
}`));let R=ee(c),z=!!l.lineOrders,B=`
fn vertexCount(line: u32) -> u32 {
  return lineOffsets[lineOffsetsOffset + line + 1u] - lineOffsets[lineOffsetsOffset + line];
}`,V=e=>[_(`${e}-a`,`uint32`,d),_(`${e}-b`,`uint32`,d)],H=V(`min-predecessor`),U=V(`min-key`),W=V(`rank-predecessor`),G=V(`rank-head`),K=V(`rank-sum`),q=V(`rank-count`),J=_(`leader-bits`,`uint32`,d),Y=e=>`(${e} >> 1u) * 2u + select(1u, 0u, (${e} & 1u) == 1u)`;I.push(b(`min-init`,[v(`partner`,T),y(`predecessor`,H[0]),y(`minKey`,U[0])],d,`predecessor[predecessorOffset + index] = partner[partnerOffset + (index ^ 1u)];
  minKey[minKeyOffset + index] = ${Y(`index`)};`));let ie=f(e,{id:`${t}-min-round`,operation:S,variant:`min-round`,length:d,rounds:R,pointers:H,values:[{name:`key`,views:U,rule:`minimum`}]});I.push(...ie.nodes);let X=R%2;I.push(b(`rank-init`,[v(`partner`,T),v(`lineOffsets`,r.lineOffsets),v(`cyclePredecessor`,H[X]),v(`cycleKey`,U[X]),y(`predecessor`,W[0]),y(`head`,G[0]),y(`sum`,K[0]),y(`leaderBits`,J)],d,`let isCycle = cyclePredecessor[cyclePredecessorOffset + index] != NONE;
  let minimumKey = cycleKey[cycleKeyOffset + index];
  let isCanonicalCycle = isCycle && (minimumKey & 1u) == 0u;
  let vertices = vertexCount(index >> 1u);
  let isActive = vertices >= 2u && (!isCycle || isCanonicalCycle);
  let isLeader = isActive && isCycle && minimumKey == ${Y(`index`)};
  var previous = NONE;
  if (isActive && !isLeader) {
    previous = partner[partnerOffset + (index ^ 1u)];
  }
  predecessor[predecessorOffset + index] = previous;
  head[headOffset + index] = index;
  sum[sumOffset + index] = select(0u, vertices - 1u, isActive);
  leaderBits[leaderBitsOffset + index] = select(0u, select(1u, 3u, isLeader), isActive);`,B)),z&&I.push(s(e,{id:`${t}-rank-count-init`,operation:S,view:q[0],type:`u32`,value:`1u`}));let ae=f(e,{id:`${t}-rank-round`,operation:S,variant:z?`rank-round-counts`:`rank-round`,length:d,rounds:R,pointers:W,values:[{name:`head`,views:G,rule:`replace`},{name:`sum`,views:K,rule:`add`},...z?[{name:`count`,views:q,rule:`add`}]:[]]});I.push(...ae.nodes);let Z=R%2,Q=G[Z],$=K[Z];if(I.push(s(e,{id:`${t}-clear-leaders`,operation:S,view:k,type:`u32`,value:`0u`}),b(`tails`,[v(`partner`,T),v(`leaderBits`,J),v(`head`,Q),v(`sum`,$),y(`leaderExit`,O),y(`leaderVertices`,k)],d,`if (leaderBits[leaderBitsOffset + index] == 0u) {
    return;
  }
  let next = partner[partnerOffset + index];
  if (next != NONE && (leaderBits[leaderBitsOffset + (next ^ 1u)] & 2u) == 0u) {
    return;
  }
  let first = head[headOffset + index];
  var isCanonical = (leaderBits[leaderBitsOffset + first] & 2u) != 0u;
  if (!isCanonical) {
    isCanonical = select((first ^ 1u) < index, (first & 1u) == 1u, DIRECTED);
  }
  if (isCanonical) {
    leaderVertices[leaderVerticesOffset + (first >> 1u)] = sum[sumOffset + index] + 1u;
    leaderExit[leaderExitOffset + (first >> 1u)] = first;
  }`),b(`flags`,[v(`leaderVertices`,k),y(`flags`,A)],c,`flags[flagsOffset + index] = select(0u, 1u, leaderVertices[leaderVerticesOffset + index] > 0u);`),...new i({id:`${t}-chain-scan`,input:A,output:j,mode:`inclusive`}).getCommandNodes(e),...new i({id:`${t}-vertex-scan`,input:k,output:M,mode:`inclusive`}).getCommandNodes(e),b(`offsets`,[v(`leaderVertices`,k),v(`flagScan`,j),v(`vertexScan`,M),y(`chainOffsets`,l.chainOffsets),y(`count`,l.status.count)],l.chainOffsets.length,`let chainCount = flagScan[flagScanOffset + LINE_COUNT - 1u];
  let totalVertices = vertexScan[vertexScanOffset + LINE_COUNT - 1u];
  if (index == 0u) {
    count[countOffset] = chainCount;
  }
  if (index >= chainCount) {
    chainOffsets[chainOffsetsOffset + index] = totalVertices;
  }
  if (index < LINE_COUNT && leaderVertices[leaderVerticesOffset + index] > 0u) {
    let chain = flagScan[flagScanOffset + index] - 1u;
    chainOffsets[chainOffsetsOffset + chain] =
      vertexScan[vertexScanOffset + index] - leaderVertices[leaderVerticesOffset + index];
  }`),b(`positions`,[v(`positions`,r.positions,`f32`),v(`lineOffsets`,r.lineOffsets),v(`head`,Q),v(`sum`,$),v(`leaderExit`,O),v(`leaderVertices`,k),v(`vertexScan`,M),y(`outPositions`,l.positions,`f32`)],d,`let first = head[headOffset + index];
  let headLine = first >> 1u;
  if (leaderVertices[leaderVerticesOffset + headLine] == 0u ||
      leaderExit[leaderExitOffset + headLine] != first) {
    return;
  }
  let line = index >> 1u;
  let firstVertex = lineOffsets[lineOffsetsOffset + line];
  let count = vertexCount(line);
  let isForward = (index & 1u) == 1u;
  let base = vertexScan[vertexScanOffset + headLine] - leaderVertices[leaderVerticesOffset + headLine];
  let cursor = base + sum[sumOffset + index] - (count - 1u);
  for (var k = select(1u, 0u, index == first); k < count; k++) {
    let vertex = select(firstVertex + count - 1u - k, firstVertex + k, isForward);
    let slot = cursor + k;
    outPositions[outPositionsOffset + slot * 2u] = positions[positionsOffset + vertex * 2u];
    outPositions[outPositionsOffset + slot * 2u + 1u] = positions[positionsOffset + vertex * 2u + 1u];
  }`,B)),l.lineChains||l.lineOrders||l.lineReversed){let n=[v(`head`,Q),v(`leaderExit`,O),v(`leaderVertices`,k),v(`flagScan`,j)],r=`let first = head[headOffset + index];
  let headLine = first >> 1u;
  if (leaderVertices[leaderVerticesOffset + headLine] == 0u ||
      leaderExit[leaderExitOffset + headLine] != first) {
    return;
  }
  let line = index >> 1u;`;l.lineChains&&(n.push(y(`lineChains`,l.lineChains)),r+=`
  lineChains[lineChainsOffset + line] = flagScan[flagScanOffset + headLine] - 1u;`,I.push(s(e,{id:`${t}-clear-line-chains`,operation:S,view:l.lineChains,type:`u32`,value:`0xffffffffu`}))),l.lineOrders&&(I.push(s(e,{id:`${t}-clear-line-orders`,operation:S,view:l.lineOrders,type:`u32`,value:`0xffffffffu`})),n.push(v(`lineCountPrefix`,q[Z]),y(`lineOrders`,l.lineOrders)),r+=`
  lineOrders[lineOrdersOffset + line] = lineCountPrefix[lineCountPrefixOffset + index] - 1u;`),l.lineReversed&&(I.push(s(e,{id:`${t}-clear-line-reversed`,operation:S,view:l.lineReversed,type:`u32`,value:`0u`})),n.push(y(`lineReversed`,l.lineReversed)),r+=`
  lineReversed[lineReversedOffset + line] = select(1u, 0u, (index & 1u) == 1u);`),I.push(b(`line-info`,n,d,r))}return P.length>0&&I.push(b(`status-${te}`,[v(`flagScan`,j),v(`vertexScan`,M),...P],1,`let chainCount = flagScan[flagScanOffset + LINE_COUNT - 1u];
  let totalVertices = vertexScan[vertexScanOffset + LINE_COUNT - 1u];
  ${F}`)),l.sourceIds&&I.push(b(`source-ids`,[v(`leaderVertices`,k),v(`flagScan`,j),y(`sourceIds`,l.sourceIds)],c,`let chainCount = flagScan[flagScanOffset + LINE_COUNT - 1u];
  if (index >= chainCount) {
    sourceIds[sourceIdsOffset + index] = NONE;
  }
  if (leaderVertices[leaderVerticesOffset + index] > 0u) {
    sourceIds[sourceIdsOffset + flagScan[flagScanOffset + index] - 1u] = index;
  }`)),I}};function E(e){return[e.positions,e.lineOffsets]}function D(e){let{output:t}=e;return[t.chainOffsets,t.positions,t.status.count,t.status.requiredCount,t.status.overflow,t.status.vertexCount,t.status.requiredVertexCount,t.sourceIds,t.lineChains,t.lineOrders,t.lineReversed]}var O=4,k=4,A=5;function j(e){let t=Math.sin(e*78.233+1.7)*43758.5453;return t-Math.floor(t)}var M=g({parameters:x,caption:`Fragments (muted) merged into continuous chains, one color per chain.`,createInputs:({world:t})=>{let n=[],r=v(0,O,t);for(let i=0;i<O;i++){let a=e(r[i],17,t,i,O);for(let e=0;e<k;e++){let t=e*4;n.push(a.slice(t,t+A))}}let i=n.map((e,t)=>t).sort((e,t)=>j(e)-j(t)).map(e=>n[e]),a=Uint32Array.from(i.map((e,t)=>t*A).concat(i.length*A));return{fragmentCount:i.length,lineOffsets:a,getPositions:e=>Float32Array.from(i.flatMap((t,n)=>(j(n+11)<e?[...t].reverse():t).flat()))}},build(e,t,n){let r=t.getPositions(n.reversed),i=e.upload(`positions`,`float32x2`,r),a=e.upload(`line-offsets`,`uint32`,t.lineOffsets),o=e.allocate(`chain-offsets`,`uint32`,t.fragmentCount+1),s=e.allocate(`merged-positions`,`float32x2`,r.length/2),c=e.allocate(`chain-count`,`uint32`,1);e.graph.add(new T({positions:i.view,lineOffsets:a.view,directed:n.directed===1,output:{chainOffsets:o.view,positions:s.view,status:{count:c.view}}}));let l=b(e,`chains`,s,o),u=e.allocate(`original`,`float32x4`,r.length/2-t.fragmentCount),d=e.allocate(`endpoints`,`float32x2`,t.fragmentCount*2);return{outputs:{original:u,endpoints:d,merged:s,chainOffsets:o,count:c,...l},update:e=>{let n=t.getPositions(e.reversed);i.write(n),u.write(y(n,t.lineOffsets,!1)),d.write(Float32Array.from({length:t.fragmentCount*4},(e,t)=>{let r=Math.floor(t/4)*A+(t%4<2?0:4);return n[r*2+t%2]}))}}},rebuildOn:[`directed`],interaction:{kind:`probe`,hint:`hover a chain`,resolve(e,{outputs:t,peek:n}){let r=n(t.merged),i=n(t.chainOffsets),a=n(t.count)?.[0];if(!r||!i||a===void 0||a===0)return{};let o={positions:r,lineOffsets:i.subarray(0,a+1)},s=_(o,e.x,e.y);if(!s)return{};let c=i[s.line],l=i[s.line+1],u=Math.round((l-c-1)/4),d=[{shape:`polyline`,points:Array.from(r.subarray(c*2,l*2))},{shape:`ring`,at:[r[c*2],r[c*2+1]],radius:.02},{shape:`ring`,at:[r[(l-1)*2],r[(l-1)*2+1]],radius:.02}];return{focus:s.line,glyphs:d,readout:`chain ${s.line} · ${u} fragments · ${a} chains`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.original,radius:4.5},{layer:`dots`,context:!0,positions:e.endpoints,radius:6},{layer:`segments`,nodes:e.points,edges:e.edges,values:e.lineIds,radius:2},{layer:`dots`,positions:e.points,values:e.lineIds,radius:3}]});export{M as default};