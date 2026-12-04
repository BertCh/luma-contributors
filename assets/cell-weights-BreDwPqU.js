import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{C as n,I as r,N as i,_ as a,j as o,o as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as p}from"./spatial-weights-PUAK1p6Y.js";import{n as m,t as h}from"./gpu-cell-topology-DSXGE_uU.js";import{t as g}from"./gpu-gather-B0Pk5qPs.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{t as b}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S}from"./define-run-CmSjKmXo.js";import{M as C,N as w}from"./pointer-overlay-BrluZLp7.js";import{ma as T}from"./entry-preview-BpX85BBF.js";var E=s(8);function D(n,r,i){let{radius:o=1,includeSelf:s=!1,normalization:c=`binary`,duplicatePolicy:l=`exclude`}=i;a(n,`radius`,o,0,8),t(n,typeof s==`boolean`,`includeSelf must be a boolean`),e(n,`normalization`,c,[`binary`,`row`]),e(n,`duplicatePolicy`,l,[`exclude`,`first`]);let u=m(`h3`,{type:`disk`,k:o});return a(n,`cells.length`,r,1,Math.floor(E/u)),{radius:o,includeSelf:s,normalization:c,duplicatePolicy:l,diskStride:u}}function O(e,t,n,{cells:r,output:i},{radius:a,diskStride:o,includeSelf:s,normalization:c,duplicatePolicy:u}){let d=r.length,f=`${t}-internal`,p=l(e,`${f}-disk-cells`,`uint32x2`,d*o),m=l(e,`${f}-disk-counts`,`uint32`,d),S=l(e,`${f}-low-words`,`uint32`,d),C=l(e,`${f}-high-words`,`uint32`,d),w=l(e,`${f}-source-rows`,`uint32`,d),T=l(e,`${f}-sorted-cells`,`uint32x2`,d),E=l(e,`${f}-matched-rows`,`uint32`,d*o),D=l(e,`${f}-counts`,`uint32`,d),O=l(e,`${f}-invalid-rows`,`uint32`,d),k=l(e,`${f}-starts`,`uint32`,d),{offsets:A,neighbors:j,weights:M,costs:N,status:P}=i,F=j.length,I=new h({id:`${f}-topology`,family:`h3`,operation:{type:`disk`,k:a},cells:r,output:{cells:p,counts:m}}).getCommandNodes(e),L=b(e,{id:`${f}-index`,operation:n,indices:w,indicesAreIdentity:!0,keys:[{view:C},{view:S}]}),R=`const ROW_COUNT: u32 = ${d}u;`,z=`const DISK_STRIDE: u32 = ${o}u;`;return[...I,x(e,{id:`${t}-split-keys`,operation:n,invocationCount:d,bindings:[{name:`cells`,view:r,type:`u32`,access:`read`},{name:`lowWords`,view:S,type:`u32`,access:`read_write`},{name:`highWords`,view:C,type:`u32`,access:`read_write`},{name:`sourceRows`,view:w,type:`u32`,access:`read_write`}],body:`let word = cellsOffset + 2u * index;
  lowWords[lowWordsOffset + index] = cells[word];
  highWords[highWordsOffset + index] = cells[word + 1u];
  sourceRows[sourceRowsOffset + index] = index;`}),...L.nodes,...new g({id:`${t}-gather-keys`,source:r,indices:L.sortedIndices,output:T}).getCommandNodes(e),x(e,{id:`${t}-match-rows`,operation:n,invocationCount:d,bindings:[{name:`diskCells`,view:p,type:`u32`,access:`read`},{name:`diskCounts`,view:m,type:`u32`,access:`read`},{name:`sortedCells`,view:T,type:`u32`,access:`read`},{name:`sortedIndices`,view:L.sortedIndices,type:`u32`,access:`read`},{name:`matchedRows`,view:E,type:`u32`,access:`read_write`},{name:`counts`,view:D,type:`u32`,access:`read_write`},{name:`invalidRows`,view:O,type:`u32`,access:`read_write`}],declarations:`
${R}
${z}
const MISSING_ROW: u32 = 0xffffffffu;
const INCLUDE_SELF: bool = ${s};
const EXCLUDE_DUPLICATES: bool = ${u===`exclude`};
${y(`sortedCells`,`u64`)}

fn getSortedCell(sortedRow: u32) -> vec2u {
  let word = sortedCellsOffset + 2u * sortedRow;
  return vec2u(sortedCells[word + 1u], sortedCells[word]);
}

fn getDiskCell(slot: u32) -> vec2u {
  let word = diskCellsOffset + 2u * slot;
  return vec2u(diskCells[word + 1u], diskCells[word]);
}

fn lookupCell(key: vec2u) -> u32 {
  let first = lowerBoundSortedCells(0u, ROW_COUNT, key);
  if (first == ROW_COUNT || any(getSortedCell(first) != key)) {
    return MISSING_ROW;
  }
  // The index sort is stable: equal cell IDs have ascending original row numbers.
  if (EXCLUDE_DUPLICATES && first + 1u < ROW_COUNT && all(getSortedCell(first + 1u) == key)) {
    return MISSING_ROW;
  }
  return sortedIndices[sortedIndicesOffset + first];
}`,body:`
  let diskStart = index * DISK_STRIDE;
  let diskCount = diskCounts[diskCountsOffset + index];
  counts[countsOffset + index] = 0u;
  invalidRows[invalidRowsOffset + index] = 1u;
  // Slot zero of a nonempty disk is the unique distance-zero source cell.
  if (diskCount == 0u || lookupCell(getDiskCell(diskStart)) != index) {
    return;
  }
  invalidRows[invalidRowsOffset + index] = 0u;
  var orderedRows: array<u32, DISK_STRIDE>;
  var degree = 0u;
  for (var slot = 0u; slot < DISK_STRIDE && slot < diskCount; slot++) {
    if (slot == 0u && !INCLUDE_SELF) {
      continue;
    }
    let neighbor = lookupCell(getDiskCell(diskStart + slot));
    if (neighbor == MISSING_ROW) {
      continue;
    }
    // The disk is a set of IDs and each ID has at most one accepted row. Insert into the
    // bounded local array by original row number, regardless of disk distance/key order.
    var insertion = degree;
    while (insertion > 0u && orderedRows[insertion - 1u] > neighbor) {
      orderedRows[insertion] = orderedRows[insertion - 1u];
      insertion--;
    }
    orderedRows[insertion] = neighbor;
    degree++;
  }
  for (var slot = 0u; slot < DISK_STRIDE && slot < degree; slot++) {
    matchedRows[matchedRowsOffset + diskStart + slot] = orderedRows[slot];
  }
  counts[countsOffset + index] = degree;`}),...new v({id:`${f}-scan`,input:D,output:k,mode:`exclusive`}).getCommandNodes(e),...new _({id:`${f}-invalid-count`,operation:`sum`,input:O,output:P.invalidCount}).getCommandNodes(e),x(e,{id:`${t}-publish-offsets`,operation:n,invocationCount:d+1,bindings:[{name:`counts`,view:D,type:`u32`,access:`read`},{name:`starts`,view:k,type:`u32`,access:`read`},{name:`invalidCount`,view:P.invalidCount,type:`u32`,access:`read`},{name:`offsets`,view:A,type:`u32`,access:`read_write`},{name:`count`,view:P.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:P.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:P.overflow,type:`u32`,access:`read_write`},{name:`complete`,view:P.complete,type:`u32`,access:`read_write`}],declarations:`${R}\nconst SLOT_CAPACITY: u32 = ${F}u;`,body:`if (index < ROW_COUNT) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], SLOT_CAPACITY);
    return;
  }
  let last = ROW_COUNT - 1u;
  let required = starts[startsOffset + last] + counts[countsOffset + last];
  let retained = min(required, SLOT_CAPACITY);
  let hasOverflow = required > SLOT_CAPACITY;
  offsets[offsetsOffset + ROW_COUNT] = retained;
  count[countOffset] = retained;
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = select(0u, 1u, hasOverflow);
  complete[completeOffset] = select(0u, 1u, !hasOverflow && invalidCount[invalidCountOffset] == 0u);`}),x(e,{id:`${t}-emit`,operation:n,invocationCount:d,bindings:[{name:`offsets`,view:A,type:`u32`,access:`read`},{name:`matchedRows`,view:E,type:`u32`,access:`read`},{name:`neighbors`,view:j,type:`u32`,access:`read_write`},{name:`weights`,view:M,type:`f32`,access:`read_write`},{name:`costs`,view:N,type:`f32`,access:`read_write`}],declarations:z,body:`let first = offsets[offsetsOffset + index];
  let degree = offsets[offsetsOffset + index + 1u] - first;
  if (degree == 0u) {
    return;
  }
  let weight = ${c===`row`?`1.0 / f32(degree)`:`1.0`};
  for (var slot = 0u; slot < DISK_STRIDE && slot < degree; slot++) {
    let destination = first + slot;
    neighbors[neighborsOffset + destination] = matchedRows[matchedRowsOffset + index * DISK_STRIDE + slot];
    weights[weightsOffset + destination] = weight;
    costs[costsOffset + destination] = 1.0;
  }`})]}var k=`GPUCellWeights`,A=s(4),j=[`count`,`requiredCount`,`overflow`,`invalidCount`,`complete`],M=class{id;props;estimatedCommandNodeCount=288;outputWeights;networkTopology;parameters;constructor(e){let n=u(e,[`id`,`cells`,`radius`,`includeSelf`,`normalization`,`duplicatePolicy`,`output`]),s=n.id??`cell-weights`;this.id=s;let l={id:s,contributor:k};o(n.cells,[`uint32x2`],l,`cells`);let f=n.cells.length;this.parameters=D(s,f,n),t(s,!!n.output,`output must contain caller-owned CSR views`);let m=u(n.output,[`offsets`,`neighbors`,`weights`,`costs`,`status`]);t(s,!!m.status,`output.status must contain the five scalar views`);let h=d(s,m.status,j),g=Object.freeze({...m,status:h});this.props=Object.freeze({...n,output:g}),o(g.offsets,[`uint32`],l,`output.offsets`),o(g.neighbors,[`uint32`],l,`output.neighbors`),o(g.weights,[`float32`],l,`output.weights`),o(g.costs,[`float32`],l,`output.costs`),i(s,`output.offsets`,g.offsets,f+1);let _=g.neighbors.length;a(s,`output.neighbors.length`,_,1,A),i(s,`output.weights`,g.weights,_),i(s,`output.costs`,g.costs,_);for(let e of j){let t=`output.status.${e}`;o(h[e],[`uint32`],l,t),i(s,t,h[e],1)}let v=new Map([[r(n.cells),`cells`]]);for(let[e,n]of Object.entries(N(this.props))){if(e===`cells`)continue;let i=r(n),a=v.get(i);t(s,a===void 0,`${e} must use a buffer distinct from ${a}`),v.set(i,e)}c(s,this.estimatedCommandNodeCount);let{offsets:y,neighbors:b,weights:x,costs:S}=g,{radius:C,diskStride:w,includeSelf:T,normalization:E}=this.parameters,O=Math.min(w,f)-+!T;this.outputWeights=p({offsets:y,neighbors:b,weights:x},{information:{rowCount:f,transform:E,symmetric:E===`binary`&&_>=f*O||`unknown`,hasSelfWeights:T,provenance:{source:k,criterion:`h3-disk`,order:C}},status:h}),this.networkTopology={offsets:y,neighbors:b,weights:S,status:h}}getCommandNodes(e){let r=e.device.limits.maxStorageBuffersPerShaderStage;t(this.id,r>=8,`device maxStorageBuffersPerShaderStage must be at least 8, received ${r}`);let i=N(this.props);f(e,this.id,i);let o=this.props.cells.length*this.parameters.diskStride*8;return n(e.device,this.id,`H3 disk scratch`,o,`reduce cells.length or radius`),a(this.id,`H3 disk scratch byteLength`,o,1,e.device.limits.maxBufferSize,`device.limits.maxBufferSize`),O(e,this.id,k,this.props,this.parameters)}};function N({cells:e,output:t}){return{cells:e,"output.offsets":t.offsets,"output.neighbors":t.neighbors,"output.weights":t.weights,"output.costs":t.costs,"output.status.count":t.status.count,"output.status.requiredCount":t.status.requiredCount,"output.status.overflow":t.status.overflow,"output.status.invalidCount":t.status.invalidCount,"output.status.complete":t.status.complete}}var P=[[`837e06fffffffff`,.24,.65],[`832834fffffffff`,.87,.78],[`837e00fffffffff`,.5,.5],[`837e02fffffffff`,.49,.8],[`837e05fffffffff`,.59,.21],[`837e04fffffffff`,.31,.31],[`837e03fffffffff`,.75,.57]],F=P.length,I=F**2,L=Uint32Array.from(P.flatMap(([e])=>{let t=BigInt(`0x${e}`);return[Number(t&4294967295n),Number(t>>32n)]}));function R(e,t){return[e[2*t],e[2*t+1]]}var z=S({parameters:T,caption:`Schematic of a shuffled H3 pentagon disk and a distant island. Color shows CSR row degree.`,createInputs:({world:e})=>{let t=Float32Array.from(P.flatMap(([,t,n])=>[t*e.width,n]));return{centers:t,index:w(t),focus:{row:-1}}},build(e,{centers:t},n){let r=e.upload(`positions`,`float32x2`,t),i=e.upload(`cells`,`uint32x2`,L),a=e.allocate(`offsets`,`uint32`,F+1),o=e.allocate(`neighbors`,`uint32`,I);return e.graph.add(new M({cells:i.view,radius:n.radius,includeSelf:n.includeSelf===1,output:{offsets:a.view,neighbors:o.view,weights:e.allocate(`weights`,`float32`,I).view,costs:e.allocate(`costs`,`float32`,I).view,status:{count:e.allocate(`count`,`uint32`,1).view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{positions:r,offsets:a,neighbors:o}}},rebuildOn:[`radius`,`includeSelf`],async afterRun({outputs:e,read:t,upload:n}){let[r,i]=await Promise.all([t(e.offsets),t(e.neighbors)]),a=new Uint32Array(r.buffer,r.byteOffset,F+1),o=new Uint32Array(i.buffer,i.byteOffset,I),s=new Float32Array(F),c=[];for(let e=0;e<F;e++){s[e]=a[e+1]-a[e];for(let t=a[e];t<a[e+1];t++)o[t]>e&&c.push(e,o[t])}return{offsets:a,neighbors:o,degrees:n(`row-degrees`,`float32`,s),edges:c.length?n(`links`,`uint32x2`,Uint32Array.from(c)):void 0}},draw({outputs:e,extra:t,extraIsCurrent:n}){let r=[{layer:`dots`,context:!0,positions:e.positions,radius:6}];return n&&(t.edges&&r.push({layer:`segments`,nodes:e.positions,edges:t.edges,alpha:.55}),r.push({layer:`dots`,positions:e.positions,values:t.degrees,range:[0,F],ramp:`sequential`,radius:7})),r},interaction:{kind:`probe`,hint:`probe a cell`,rest:[.5,.5],resolveAfterRun:!0,resolve(e,{inputs:t,extra:n,world:r}){let i=C(t.index,e.x,e.y,t.focus.row);if(t.focus.row=i,i<0)return{};let a=R(t.centers,i),o=[{shape:`dot`,at:a}];if(!n)return{focus:i,glyphs:o};let{offsets:s,neighbors:c}=n,l=s[i+1]-s[i],u=!1;for(let e=s[i];e<s[i+1];e++){let n=c[e];if(n===i)u=!0,o.push({shape:`ring`,at:a,radius:.035*Math.min(r.width,1)});else{let e=R(t.centers,n);o.push({shape:`line`,from:a,to:e},{shape:`dot`,at:e})}}return{focus:i,glyphs:o,readout:`row ${i} · ${l} links${u?` (self incl.)`:``} · ${P[i][0]}`}}}});export{z as default};