import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./time-words-C7J95AWO.js";import{n as r}from"./temporal-context-xddVhAJD.js";import{t as i}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{a as s,i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,D as u,N as d,O as f,_ as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./binary-search-wgsl-KqEjkes6.js";import{a as y,b,s as x,t as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as C}from"./scan-total-B7xJNn_n.js";import{t as w}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./pointer-overlay-BrluZLp7.js";import{Lh as D}from"./entry-preview-BpX85BBF.js";var O=`interval-overlap-join`,k=`GPUIntervalOverlapJoin`,A=16777215,j=1073741823,M=[`count`,`requiredCount`,`overflow`,`complete`,`maskedCount`,`emptyCount`,`invalidCount`],N={usable:0,masked:1,empty:2,reversed:3},P=k,F=`
fn readStart(row: u32) -> vec2<u32> {
  let word = intervalStartsOffset + 2u * row;
  return vec2<u32>(intervalStarts[word], intervalStarts[word + 1u]);
}

fn readEnd(row: u32) -> vec2<u32> {
  let word = intervalEndsOffset + 2u * row;
  return vec2<u32>(intervalEnds[word], intervalEnds[word + 1u]);
}

// As in GPUAsOfJoin, bias the high word for unsigned sorting and searching. The key is
// (high, low) inside searches, while packed storage remains (low, high).
fn getTimeOrderKey(words: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(words.y ^ 0x80000000u, words.x);
}
`;function I(e,t,n,r){let i={name:`left`,starts:n.leftStarts,ends:n.leftEnds,mask:n.leftMask,sourceIds:n.leftSourceIds,ownerOffset:0},a={name:`right`,starts:n.rightStarts,ends:n.rightEnds,mask:n.rightMask,sourceIds:n.rightSourceIds,ownerOffset:i.starts.length},o=[i,a],s=[],c=`${t}-internal`,l=i.starts.length+a.starts.length,u=i.starts.length>0&&a.starts.length>0,d=(t,n)=>b(e,`${c}-${t}`,`uint32`,n),f=l>0?d(`row-classes`,l):void 0,p=o.map(n=>{let r=n.starts.length;if(r===0||!f)return;let i=u?{lowKeys:d(`${n.name}-low-keys`,r),highKeys:d(`${n.name}-high-keys`,r),rows:d(`${n.name}-original-rows`,r)}:void 0;if(s.push(L(e,t,n,f,i)),!i)return;let a=w(e,{id:`${c}-${n.name}-sort`,operation:P,indices:i.rows,indicesAreIdentity:!0,keys:[{view:i.highKeys},{view:i.lowKeys}]}),o=d(`${n.name}-sorted-time-keys`,r*2);return s.push(...a.nodes,x(e,{id:`${t}-${n.name}-pack-keys`,operation:P,invocationCount:r,bindings:[B(`sortedRows`,a.sortedIndices),B(`sortedHighKeys`,a.sortedPrimaryKeys),B(`originalLowKeys`,i.lowKeys),B(`sortedKeys`,o,`read_write`)],body:`
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let word = sortedKeysOffset + 2u * index;
  sortedKeys[word] = originalLowKeys[originalLowKeysOffset + sourceRow];
  sortedKeys[word + 1u] = sortedHighKeys[sortedHighKeysOffset + index];`})),{keys:o,rows:a.sortedIndices,rowCount:r}}),m=[{name:`masked`,code:N.masked,output:r.status.maskedCount},{name:`empty`,code:N.empty,output:r.status.emptyCount},{name:`invalid`,code:N.reversed,output:r.status.invalidCount}];if(f){let n=m.map(e=>d(`${e.name}-flags`,l));s.push(x(e,{id:`${t}-diagnostic-flags`,operation:P,invocationCount:l,bindings:[B(`rowClasses`,f),...m.map(({name:e},t)=>B(`${e}Flags`,n[t],`read_write`))],body:`
  let rowClass = rowClasses[rowClassesOffset + index];
  ${m.map(({name:e,code:t})=>`${e}Flags[${e}FlagsOffset + index] = select(0u, 1u, rowClass == ${t}u);`).join(`
  `)}`}));for(let[t,r]of m.entries())s.push(...new _({id:`${c}-${r.name}-count`,input:n[t],output:r.output,operation:`sum`}).getCommandNodes(e))}else for(let n of m)s.push(S(e,{id:`${t}-clear-${n.name}-count`,operation:P,view:n.output,type:`u32`,value:`0u`}));let[h,g]=p;if(!h||!g||!f)return s.push(z(e,t,r)),s;let T=d(`owner-counts`,l),E=d(`first-opposite-rows`,l),D=d(`owner-offsets`,l),O=d(`pair-total`,1);s.push(R(e,t,i,g,f,E,T),R(e,t,a,h,f,E,T),...C(e,{id:`${c}-count-scan`,operation:P,counts:T,offsets:D,total:O,rowCount:l}),z(e,t,r,O));let k=r.leftRows.length;if(k>0){let n=y(e,{id:`${c}-pair-dispatch`,operation:P,count:r.status.count,maximumItemCount:k,workgroupSize:256});s.push(n.updateNode,x(e,{id:`${t}-pairs`,operation:P,invocationCount:k,workgroupSize:256,condition:n.condition,bindings:[B(`countOut`,r.status.count,`read_write`),B(`ownerOffsets`,D),B(`firstRows`,E),B(`sortedLeftRows`,h.rows),B(`sortedRightRows`,g.rows),B(`leftRows`,r.leftRows,`read_write`),B(`rightRows`,r.rightRows,`read_write`)],constants:{LEFT_ROW_COUNT:i.starts.length,ROW_COUNT:l},declarations:`
override LEFT_ROW_COUNT: u32;
override ROW_COUNT: u32;
${v(`ownerOffsets`)}`,body:`
  if (index >= countOut[countOutOffset]) { return; }
  // First offset greater than this slot: skip owners whose zero-size ranges repeat an offset.
  let owner = upperBoundOwnerOffsets(0u, ROW_COUNT, index) - 1u;
  let opposite = firstRows[firstRowsOffset + owner] + (index - ownerOffsets[ownerOffsetsOffset + owner]);
  if (owner < LEFT_ROW_COUNT) {
    leftRows[leftRowsOffset + index] = owner;
    rightRows[rightRowsOffset + index] = sortedRightRows[sortedRightRowsOffset + opposite];
  } else {
    leftRows[leftRowsOffset + index] = sortedLeftRows[sortedLeftRowsOffset + opposite];
    rightRows[rightRowsOffset + index] = owner - LEFT_ROW_COUNT;
  }`}));for(let[o,c,l]of[[i,r.leftRows,r.leftIds],[a,r.rightRows,r.rightIds]])o.sourceIds&&l&&s.push(x(e,{id:`${t}-${o.name}-ids`,operation:P,invocationCount:k,workgroupSize:256,condition:n.condition,bindings:[B(`countOut`,r.status.count,`read_write`),B(`pairRows`,c,`read_write`),B(`sourceIds`,o.sourceIds),B(`pairIds`,l,`read_write`)],body:`
  if (index >= countOut[countOutOffset]) { return; }
  let sourceRow = pairRows[pairRowsOffset + index];
  pairIds[pairIdsOffset + index] = sourceIds[sourceIdsOffset + sourceRow];`}))}return s}function L(e,t,r,i,a){let{usable:o,masked:s,empty:c,reversed:l}=N;return x(e,{id:`${t}-${r.name}-classify`,operation:P,invocationCount:r.starts.length,bindings:[B(`intervalStarts`,r.starts),B(`intervalEnds`,r.ends),...r.mask?[B(`intervalMask`,r.mask)]:[],B(`rowClasses`,i,`read_write`),...a?[B(`lowKeys`,a.lowKeys,`read_write`),B(`highKeys`,a.highKeys,`read_write`),B(`originalRows`,a.rows,`read_write`)]:[]],constants:{OWNER_OFFSET:r.ownerOffset},declarations:`override OWNER_OFFSET: u32;\n${n}\n${F}`,body:`
  var rowClass = ${s}u;
  // The greatest key maps to INT64_MAX. No usable interval can start there, and
  // the strict end bound excludes this key even when the owner's end is INT64_MAX.
  var orderKey = vec2<u32>(0xffffffffu);
  if (${r.mask?`intervalMask[intervalMaskOffset + index] != 0u`:`true`}) {
    let inclusiveStart = readStart(index);
    let order = timeWordsCompare(inclusiveStart, readEnd(index));
    rowClass = ${o}u;
    if (order == 0i) {
      rowClass = ${c}u;
    } else if (order > 0i) {
      rowClass = ${l}u;
    } else {
      orderKey = getTimeOrderKey(inclusiveStart);
    }
  }
  rowClasses[rowClassesOffset + OWNER_OFFSET + index] = rowClass;
  ${a?`
  lowKeys[lowKeysOffset + index] = orderKey.y;
  highKeys[highKeysOffset + index] = orderKey.x;
  originalRows[originalRowsOffset + index] = index;`:``}`})}function R(e,t,n,r,i,a,o){let s=n.name===`left`?`lowerBoundOppositeKeys`:`upperBoundOppositeKeys`;return x(e,{id:`${t}-${n.name}-ranges`,operation:P,invocationCount:n.starts.length,bindings:[B(`intervalStarts`,n.starts),B(`intervalEnds`,n.ends),B(`rowClasses`,i),B(`oppositeKeys`,r.keys),B(`firstRows`,a,`read_write`),B(`ownerCounts`,o,`read_write`)],constants:{OWNER_OFFSET:n.ownerOffset,OPPOSITE_ROW_COUNT:r.rowCount},declarations:`
override OWNER_OFFSET: u32;
override OPPOSITE_ROW_COUNT: u32;
${F}
${v(`oppositeKeys`,`u64`)}`,body:`
  let owner = OWNER_OFFSET + index;
  var firstSortedRow = 0u;
  var rangeLength = 0u;
  if (rowClasses[rowClassesOffset + owner] == ${N.usable}u) {
    let startKey = getTimeOrderKey(readStart(index));
    let endKey = getTimeOrderKey(readEnd(index));
    firstSortedRow = ${s}(0u, OPPOSITE_ROW_COUNT, startKey);
    let pastLast = lowerBoundOppositeKeys(firstSortedRow, OPPOSITE_ROW_COUNT, endKey);
    rangeLength = pastLast - firstSortedRow;
  }
  firstRows[firstRowsOffset + owner] = firstSortedRow;
  ownerCounts[ownerCountsOffset + owner] = rangeLength;`})}function z(e,t,n,r){let{count:i,requiredCount:a,overflow:o,complete:s}=n.status;return x(e,{id:`${t}-cardinality`,operation:P,invocationCount:1,bindings:[...r?[B(`pairTotal`,r)]:[],B(`countOut`,i,`read_write`),B(`requiredCountOut`,a,`read_write`),B(`overflowOut`,o,`read_write`),B(`completeOut`,s,`read_write`)],constants:{PAIR_CAPACITY:n.leftRows.length},declarations:`override PAIR_CAPACITY: u32;`,body:`
  let required = ${r?`pairTotal[pairTotalOffset]`:`0u`};
  countOut[countOutOffset] = min(required, PAIR_CAPACITY);
  requiredCountOut[requiredCountOutOffset] = required;
  overflowOut[overflowOutOffset] = select(0u, 1u, required > PAIR_CAPACITY);
  completeOut[completeOutOffset] = select(0u, 1u, required <= PAIR_CAPACITY);`})}function B(e,t,n=`read`){return{name:e,view:t,type:`u32`,access:n}}var V=class{id;estimatedCommandNodeCount;inputs;output;constructor(t){let{id:n=O,output:s,temporalContext:l,...u}=a(t,[`id`,`output`,`temporalContext`,`leftStarts`,`leftEnds`,`rightStarts`,`rightEnds`,`leftMask`,`rightMask`,`leftSourceIds`,`rightSourceIds`]);this.id=n;let f={id:n,contributor:k};e(n,typeof s==`object`&&!!s&&!Array.isArray(s),`output must be a record with leftRows, rightRows and status`);let{status:_,...v}=a(s,[`leftRows`,`rightRows`,`leftIds`,`rightIds`,`status`]);e(n,typeof _==`object`&&!!_&&!Array.isArray(_),`output.status must be a record with all seven status views`),this.inputs=u,this.output={...v,status:o(n,_,M)};for(let[e,t]of[[`leftStarts`,u.leftStarts],[`leftEnds`,u.leftEnds],[`rightStarts`,u.rightStarts],[`rightEnds`,u.rightEnds]])m(t,[`uint32x2`],f,e);let y=u.leftStarts.length,b=u.rightStarts.length;p(n,`leftStarts length`,y,0,A),p(n,`rightStarts length`,b,0,A),d(n,`leftEnds`,u.leftEnds,y),d(n,`rightEnds`,u.rightEnds,b),l!==void 0&&(e(n,!!l,`temporalContext must describe int64-words times`),r(`${n} temporalContext`,l,{encodings:[`int64-words`]}));for(let[e,t,r]of[[`leftMask`,u.leftMask,y],[`rightMask`,u.rightMask,b],[`leftSourceIds`,u.leftSourceIds,y],[`rightSourceIds`,u.rightSourceIds,b]])t!==void 0&&(m(t,[`uint32`],f,e),d(n,e,t,r));e(n,u.leftSourceIds!==void 0==(v.leftIds!==void 0),`leftSourceIds and output.leftIds must be supplied together`),e(n,u.rightSourceIds!==void 0==(v.rightIds!==void 0),`rightSourceIds and output.rightIds must be supplied together`),m(v.leftRows,[`uint32`],f,`output.leftRows`);let x=v.leftRows.length;p(n,`output.leftRows length`,x,0,j);for(let[e,t,r]of[[`output.rightRows`,v.rightRows,!1],[`output.leftIds`,v.leftIds,!0],[`output.rightIds`,v.rightIds,!0]])r&&t===void 0||(m(t,[`uint32`],f,e),d(n,e,t,x));for(let e of M){let t=this.output.status[e],r=`output.status.${e}`;m(t,[`uint32`],f,r),d(n,r,t,1)}let S={...this.getPairOutputViews(),...this.getStatusOutputViews()},C=Object.fromEntries(Object.entries(S).filter(([,e])=>e&&e.length>0));c(n,C),i(n,C,u),g(n,C,u),this.estimatedCommandNodeCount=470,h(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,inputs:n,output:r}=this,{leftStarts:i,leftEnds:a,leftMask:o,rightStarts:c,rightEnds:d,rightMask:p,leftSourceIds:m,rightSourceIds:h}=n,g=this.getPairOutputViews(),_=this.getStatusOutputViews();u(t,e,Object.values({...n,...g,..._}));let v=i.length,y=c.length,b=v>0&&y>0,x=b&&r.leftRows.length>0;s(e,t,{..._,...v>0?{leftStarts:i,leftEnds:a,leftMask:o}:{},...y>0?{rightStarts:c,rightEnds:d,rightMask:p}:{},...x?{...g,leftSourceIds:m,rightSourceIds:h}:{}});let S=v+y,C=(b?Math.max(S,2*Math.max(v,y)):S)*Uint32Array.BYTES_PER_ELEMENT;return C>0&&(l(e.device,t,`interval join scratch`,C,`reduce interval rows`),f(t,`interval join scratch byteLength`,C,e.device.limits.maxBufferSize)),I(e,t,n,r)}getPairOutputViews(){let{leftRows:e,rightRows:t,leftIds:n,rightIds:r}=this.output;return{"output.leftRows":e,"output.rightRows":t,"output.leftIds":n,"output.rightIds":r}}getStatusOutputViews(){return Object.fromEntries(M.map(e=>[`output.status.${e}`,this.output.status[e]]))}},H=1n<<53n,U=[[5,10],[0,4],[9,13],[2,8],[13,16]],W=[[4,7],[1,3],[7,11],[11,13],[14,17]],G=[`even`,`all`,`odd`];function K(e,t,n){let r=e=>(.08+.84*e/17)*n;return Float32Array.from(e.flatMap(([e,n],i)=>{let a=t-.066*i;return[r(e),a,r(n),a]}))}function q(e,t){let n=t===0?0:1;return Uint32Array.from({length:e},(e,r)=>Number(t===1||r%2===n))}var J=T({parameters:D,createInputs:({world:e})=>({leftSegments:K(U,.91,e.width),rightSegments:K(W,.38,e.width)}),build(e,n){let r=(n,r,i)=>e.upload(n,`uint32x2`,t(BigInt64Array.from(r,e=>H+BigInt(e[i])))).view,i=e.allocate(`left-mask`,`uint32`,U.length),a=e.allocate(`right-mask`,`uint32`,W.length),o=U.length*W.length,s=e.allocate(`left-rows`,`uint32`,o),c=e.allocate(`right-rows`,`uint32`,o),l=e.allocate(`count`,`uint32`,1),u=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new V({leftStarts:r(`left-starts`,U,0),leftEnds:r(`left-ends`,U,1),rightStarts:r(`right-starts`,W,0),rightEnds:r(`right-ends`,W,1),leftMask:i.view,rightMask:a.view,output:{leftRows:s.view,rightRows:c.view,status:{count:l.view,requiredCount:u(`required-count`),overflow:u(`overflow`),complete:u(`complete`),maskedCount:u(`masked-count`),emptyCount:u(`empty-count`),invalidCount:u(`invalid-count`)}}})),{outputs:{count:l,leftRows:s,rightRows:c,leftSegments:e.upload(`left-segments`,`float32x4`,n.leftSegments),rightSegments:e.upload(`right-segments`,`float32x4`,n.rightSegments)},update(e){i.write(q(U.length,e.leftMask)),a.write(q(W.length,e.rightMask))}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o]=await Promise.all([n(t.count),n(t.leftRows),n(t.rightRows)]),[s]=new Uint32Array(i.buffer,i.byteOffset,1),c=new Uint32Array(a.buffer,a.byteOffset,s),l=new Uint32Array(o.buffer,o.byteOffset,s),u=new Float32Array(4*s);for(let t=0;t<s;t++){let n=4*c[t],r=4*l[t],i=(Math.max(e.leftSegments[n],e.rightSegments[r])+Math.min(e.leftSegments[n+2],e.rightSegments[r+2]))/2;u.set([i,e.leftSegments[n+1],i,e.rightSegments[r+1]],4*t)}return s?r(`overlap-links`,`float32x4`,u):null},interaction:E(D,{kind:`pad`,hint:`filter interval rows`,x:`leftMask`,y:`rightMask`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`leftMask ${G[e.leftMask]} · rightMask ${G[e.rightMask]}`})}),draw:({outputs:e,extra:t})=>[{layer:`lines`,context:!0,segments:e.leftSegments,radius:2.5},{layer:`lines`,context:!0,segments:e.rightSegments,radius:2.5},...t?[{layer:`lines`,segments:t,radius:1.6}]:[]]});export{J as default};