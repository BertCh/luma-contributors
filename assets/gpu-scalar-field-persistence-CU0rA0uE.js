import{R as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./gpu-raster-DyQ7IG51.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f,x as p,y as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as h,r as g}from"./parallel-merge-tree-Btuof_LX.js";import{c as _,d as v,i as y}from"./raster-band-utils-CSuUYOxG.js";import{n as b}from"./raster-grid-metadata-DO6MhI3g.js";import{t as x}from"./raster-view-validation-CV1Y_wvR.js";import{t as S}from"./gpu-scan-DYqXBYCv.js";import{t as C}from"./gpu-sort-DJW-ayr2.js";import{a as w,p as T}from"./wgsl-common-BKrfDSni.js";import{d as E,r as D,s as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./raster-watershed-forest-fbPyud6n.js";import{t as A}from"./raster-spill-wgsl-BGoca3tl.js";function ee(e,t,n){return`
${A(e,t)}
const CELL_COUNT: u32 = ${e*t}u;
const EDGE_SLOTS: u32 = ${n/2}u;

fn getPersistenceNeighbor(edge: u32) -> u32 {
  // The shared offsets are east, southeast, south, southwest in this half-neighborhood.
  return getSpillNeighbor(edge / EDGE_SLOTS, (edge % EDGE_SLOTS) ${n===4?`* 2u`:``});
}
`}var te=`
  let ancestor = table[tableOffset + index];
  var next = NONE;
  if (ancestor != NONE) {
    let candidate = atomicLoad(&elders[eldersOffset + index]);
    if (candidate != NONE) { atomicMin(&elders[eldersOffset + ancestor], candidate); }
    next = table[tableOffset + ancestor];
  }
  scratch[scratchOffset + index] = next;
  if (next != NONE) { atomicOr(&pending[pendingOffset], 1u); }
`,j=`scalar-field-persistence`,M=2**18;function N(e=0){return p(j,`persistenceThreshold`,e,0),new Float32Array([e])}var P=`
fn readThreshold() -> f32 {
  return settings[settingsOffset];
}

fn hasValidThreshold() -> bool {
  let bits = bitcast<u32>(readThreshold());
  let magnitude = bits & 0x7fffffffu;
  return magnitude < 0x7f800000u && (bits == magnitude || magnitude == 0u);
}

fn isPersistenceBelowThreshold(death: f32, birth: f32) -> bool {
  let signBit = 0x80000000u;
  let magnitudeMask = 0x7fffffffu;
  let deathBits = bitcast<u32>(death);
  let birthBits = bitcast<u32>(birth);
  // Same-sign subtraction fits. Opposite signs sum magnitudes. If the larger magnitude
  // exceeds half the largest finite f32, its remaining headroom is an exact subtraction.
  if (((deathBits ^ birthBits) & signBit) != 0u) {
    let larger = max(deathBits & magnitudeMask, birthBits & magnitudeMask);
    if (larger > 0x7effffffu) {
      let smaller = min(deathBits & magnitudeMask, birthBits & magnitudeMask);
      let headroom = bitcast<f32>(0x7f7fffffu) - bitcast<f32>(larger);
      if (smaller > bitcast<u32>(headroom)) { return false; }
    }
  }
  let persistence = abs(death - birth);
  let threshold = bitcast<u32>(readThreshold()) & magnitudeMask;
  return (bitcast<u32>(persistence) & magnitudeMask) < threshold;
}
`,F=`GPUScalarFieldPersistence`,ne=`const NONE: u32 = 0xffffffffu;`;function I(e,t){let{id:n,grid:i,scalarField:a,connectivity:o,filtration:s,parameters:c,output:l}=t,{width:u,height:d}=i,f=u*d,p=o/2*f,m=f+p,h=`const CELL_COUNT: u32 = ${f}u;`,_=ee(u,d,o),v=y(e,n,a,i,`reuse-canonical`),b=E(`field`,v.band.storage.values),x=E(`settings`,c),A=(t,i)=>r(e,`${n}-${t}`,`uint32`,i),j=A(`cell-keys`,f),M=A(`cell-ids`,f),N=A(`sorted-cell-keys`,f),I=A(`sorted-cells`,f),L=A(`ranks`,f),R=A(`edge-keys`,p),z=A(`edge-ids`,p),B=A(`sorted-edge-ranks`,p),V=A(`sorted-edges`,p),H=[...v.nodes,O(e,{id:`${n}-cell-keys`,operation:F,invocationCount:f,bindings:[b,E(`validity`,v.band.validity),E(`keys`,j,`read_write`),E(`cells`,M,`read_write`)],declarations:`${ne}${w}${T}`,body:`
  let value = field[fieldOffset + index];
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  let orderedKey = getOrderedKey(select(value, 0.0, magnitude == 0u));
  let key = ${s===`sublevel`?`orderedKey`:`~orderedKey`};
  let isValid = validity[validityOffset + index] != 0u && isFiniteValue(value);
  keys[keysOffset + index] = select(NONE, key, isValid);
  cells[cellsOffset + index] = index;`}),...new C({id:`${n}-sort-cells`,keys:j,values:M,outputKeys:N,outputValues:I,algorithm:`radix`}).getCommandNodes(e),O(e,{id:`${n}-invert-ranks`,operation:F,invocationCount:f,bindings:[E(`keys`,N),E(`cells`,I),E(`ranks`,L,`read_write`)],declarations:ne,body:`
  let cell = cells[cellsOffset + index];
  ranks[ranksOffset + cell] = select(index, NONE, keys[keysOffset + index] == NONE);`}),O(e,{id:`${n}-edge-keys`,operation:F,invocationCount:p,bindings:[E(`ranks`,L),E(`keys`,R,`read_write`),E(`edges`,z,`read_write`)],declarations:_,body:`
  let neighbor = getPersistenceNeighbor(index);
  var rank = CELL_COUNT;
  if (neighbor != SPILL_NONE) {
    // Adding an edge when its later endpoint activates gives the lower or upper star.
    rank = min(CELL_COUNT, max(ranks[ranksOffset + index / EDGE_SLOTS], ranks[ranksOffset + neighbor]));
  }
  keys[keysOffset + index] = rank;
  edges[edgesOffset + index] = index;`}),...new C({id:`${n}-sort-edges`,keys:R,values:z,outputKeys:B,outputValues:V,algorithm:`radix`,keyBits:Math.ceil(Math.log2(f+1))}).getCommandNodes(e)],{nodes:U,parents:re,children:ie,appendKernel:W,appendJumpNodes:ae}=g(e,{id:`${n}-tree`,operation:F,nodeCount:m,edgeCount:p,boundedSplicing:!0,edgeBindings:[E(`edgeRanks`,B),E(`edges`,V)],declarations:_,edgeBody:`
  if (edgeRanks[edgeRanksOffset + index] == CELL_COUNT) { return; }
  let edge = edges[edgesOffset + index];
  let firstEndpoint = edge / EDGE_SLOTS;
  let secondEndpoint = getPersistenceNeighbor(edge);
  let node = CELL_COUNT + index;`}),G=A(`elders`,m),K=A(`deaths`,f);W(`initialize-reductions`,m,[E(`ranks`,L),E(`elders`,G,`read_write`),E(`deaths`,K,`read_write`)],`
  var elder = NONE;
  if (index < CELL_COUNT) {
    elder = ranks[ranksOffset + index];
    deaths[deathsOffset + index] = NONE;
  }
  elders[eldersOffset + index] = elder;`,h),ae(`elders`,m,1,Math.ceil(Math.log2(m))+1,re,te,``,[E(`elders`,G,`atomic`)]),W(`record-deaths`,p,[E(`children`,ie),E(`elders`,G),E(`cells`,I),E(`edgeRanks`,B),E(`deaths`,K,`read_write`)],`
  let node = CELL_COUNT + index;
  let first = children[childrenOffset + node * 2u];
  let second = children[childrenOffset + node * 2u + 1u];
  // Cycle edges have a single child.
  if (first == NONE || first == second) { return; }
  let deathRank = edgeRanks[edgeRanksOffset + index];
  let losingRank = max(elders[eldersOffset + first], elders[eldersOffset + second]);
  let losingCell = cells[cellsOffset + losingRank];
  // Every leaf loses at most once. A leaf that dies at its own activation is not a birth.
  deaths[deathsOffset + losingCell] = cells[cellsOffset + deathRank];`,h);let q=A(`kept`,f),J=A(`offsets`,f),Y=A(`filtered-total`,1),X=A(`markers`,f),oe=A(`forest-validity`,f),se=A(`forest-labels`,f),ce=A(`forest-converged`,1),Z=r(e,`${n}-forest-ranks`,`float32`,f);W(`threshold`,f,[b,x,E(`deaths`,K),E(`ranks`,L),E(`kept`,q,`read_write`),E(`markers`,X,`read_write`),E(`eligible`,oe,`read_write`),E(`costs`,Z,`read_write`)],`
  let rank = ranks[ranksOffset + index];
  let isEligible = rank != NONE && hasValidThreshold();
  var keep = false;
  if (isEligible) {
    let death = deaths[deathsOffset + index];
    if (death != index) {
      keep = true;
      if (death != NONE) {
        keep = !isPersistenceBelowThreshold(field[fieldOffset + death], field[fieldOffset + index]);
      }
    }
  }
  kept[keptOffset + index] = u32(keep);
  markers[markersOffset + index] = select(0u, index + 1u, keep);
  eligible[eligibleOffset + index] = u32(isEligible);
  costs[costsOffset + index] = f32(select(0u, rank, isEligible));`,P);let le={id:`${n}-ranked-band`,format:`float32`,storage:{kind:`buffer`,values:Z},validity:oe};U.push(...k(e,`${n}-labels`,{grid:i,input:le,connectivity:o,markers:X,output:{labels:se,status:{converged:ce}}},le)),W(`publish-labels`,f,[E(`forestLabels`,se),E(`labels`,l.labels,`read_write`)],`let label = forestLabels[forestLabelsOffset + index];
  labels[labelsOffset + index] = select(NONE, label - 1u, label > 0u && label <= CELL_COUNT);`,h),U.push(...new S({id:`${n}-scan`,input:q,output:J}).getCommandNodes(e)),W(`scan-total`,1,[E(`kept`,q),E(`offsets`,J),E(`total`,Y,`read_write`)],`total[totalOffset] = offsets[offsetsOffset + CELL_COUNT - 1u] + kept[keptOffset + CELL_COUNT - 1u];`,h);let{pairs:Q}=l,$=Q.ids.length;return $>0&&W(`publish-pairs`,f,[b,E(`deaths`,K),E(`kept`,q),E(`offsets`,J),E(`birthCells`,Q.ids,`read_write`),E(`deathCells`,Q.deathCells,`read_write`),{name:`pairValues`,view:Q.values,type:`u32`,access:`read_write`}],`
  let row = offsets[offsetsOffset + index];
  if (kept[keptOffset + index] == 0u || row >= ${$}u) { return; }
  let death = deaths[deathsOffset + index];
  var deathBits = ${s===`sublevel`?`0x7f800000u`:`0xff800000u`};
  if (death != NONE) { deathBits = getPairValueBits(field[fieldOffset + death]); }
  birthCells[birthCellsOffset + row] = index;
  deathCells[deathCellsOffset + row] = death;
  pairValues[pairValuesOffset + 2u * row] = getPairValueBits(field[fieldOffset + index]);
  pairValues[pairValuesOffset + 2u * row + 1u] = deathBits;`,`
fn getPairValueBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`),U.push(D(e,{id:`${n}-count`,operation:F,output:Q,requiredCount:Y})),W(`complete`,1,[x,E(`total`,Y),E(`converged`,ce),E(`complete`,Q.status.complete,`read_write`)],`complete[completeOffset] = u32(hasValidThreshold() && converged[convergedOffset] != 0u && total[totalOffset] <= ${$}u);`,P),[...H,...U]}var L=[`count`,`requiredCount`,`overflow`,`complete`],R=300,z=16*Uint32Array.BYTES_PER_ELEMENT,B=class{id;estimatedCommandNodeCount;grid;scalarField;connectivity;filtration;parameters;output;bindingViews;constructor(r){let a=i(r,[`id`,`grid`,`scalarField`,`connectivity`,`filtration`,`parameters`,`output`]);this.id=a.id??`scalar-field-persistence`;let{id:o}=this,{grid:s,cellCount:p,connectivity:g,filtration:v}=V(o,a.grid,a.connectivity,a.filtration);this.grid=s,this.connectivity=g,this.filtration=v,t(o,a.scalarField!==null&&typeof a.scalarField==`object`,`scalarField must be a raster band`);let y=i(a.scalarField,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);t(o,y.storage!==null&&typeof y.storage==`object`,`scalarField.storage must be a buffer or texture`),this.scalarField=_(y),t(o,!!this.scalarField.id,`scalarField.id must be nonempty`),H(o,this.scalarField),new n({id:o,metadata:s,bands:[{...this.scalarField,id:`scalarField`}]}),this.scalarField.storage.kind===`texture`&&t(o,(this.scalarField.storage.view.texture.usage&e.SAMPLE)!==0,`scalarField.storage.view.texture.usage must include Texture.SAMPLE`),this.parameters=a.parameters,u(this.parameters,[`float32`],`${o} parameters`,o),c(o,`parameters`,this.parameters,1),t(o,a.output!==null&&typeof a.output==`object`,`output must provide pairs and labels`);let b=i(a.output,[`pairs`,`labels`]);t(o,b.pairs!==null&&typeof b.pairs==`object`,`output.pairs must provide ids, deathCells, values and status`);let S=i(b.pairs,[`ids`,`deathCells`,`values`,`status`]);U(o,S.status);let C=i(S.status,L),w={...S,status:C};m(o,w,`output.pairs`),l(o,`output.pairs.ids.length`,w.ids.length,0,M);for(let[e,t,n,r]of[[`output.pairs.deathCells`,w.deathCells,`uint32`,w.ids.length],[`output.pairs.values`,w.values,`float32x2`,w.ids.length],[`output.labels`,b.labels,`uint32`,p],...L.map(e=>[`output.pairs.status.${e}`,C[e],`uint32`,1])])u(t,[n],`${o} ${e}`,o),c(o,e,t,r);this.output={...b,pairs:w};let T={"scalarField.values":this.scalarField.storage.kind===`buffer`?this.scalarField.storage.values:void 0,"scalarField.validity":this.scalarField.validity,parameters:this.parameters},E={"output.labels":b.labels,"output.pairs.ids":w.ids,"output.pairs.deathCells":w.deathCells,"output.pairs.values":w.values,"output.pairs.status.count":C.count,"output.pairs.status.requiredCount":C.requiredCount,"output.pairs.status.overflow":C.overflow,"output.pairs.status.complete":C.complete},D=Object.fromEntries(Object.entries(E).filter(([,e])=>e.length>0));f(o,D,T),x(o,[],Object.values(D),[{inputs:[],outputs:[w.ids,w.deathCells,w.values].filter(e=>e.length>0)},{inputs:[],outputs:[C.count,C.requiredCount,C.overflow]}]),this.bindingViews={...T,...E};let O=p*(1+g/2),k=Math.ceil(Math.log2(p));this.estimatedCommandNodeCount=R+2*h(O)+3*(Math.ceil(Math.log2(O))+1)+3+(k+1)*(5+k),d(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,scalarField:r,connectivity:i,filtration:c,parameters:l,output:u,bindingViews:d}=this,f=n.width*n.height*(1+i/2)*2*Uint32Array.BYTES_PER_ELEMENT;return o(e.device,t,`grid merge-tree scratch`,Math.max(f,z),`reduce grid.width or grid.height`),v(t,e,r,[]),s(t,e,Object.values(d)),a(e,t,Object.fromEntries(Object.entries(d).filter(([,e])=>e?.length))),I(e,{id:t,grid:n,scalarField:r,connectivity:i,filtration:c,parameters:l,output:u})}};function V(e,n,r=4,a=`sublevel`){t(e,n!=null,`grid must be raster metadata`);let o=i(n,[`width`,`height`,`affine`,`pixelInterpretation`,`level`,`levelZeroOrigin`]);t(e,Array.isArray(o.affine)&&o.affine.length===6,`grid.affine must contain six finite coefficients`);let s=b(o),c=M;l(e,`grid.width`,s.width,1,c),l(e,`grid.height`,s.height,1,c);let u=s.width*s.height;l(e,`grid.width * grid.height`,u,1,c),t(e,s.affine.every(Number.isFinite),`grid.affine must contain six finite coefficients`);let[d,f,,p,m]=s.affine,h=d*m-f*p;return t(e,Number.isFinite(h)&&h!==0,`grid.affine must be invertible (finite nonzero determinant)`),t(e,r===4||r===8,`connectivity must be 4 or 8`),t(e,a===`sublevel`||a===`superlevel`,`filtration must be sublevel or superlevel`),{grid:s,cellCount:u,connectivity:r,filtration:a}}function H(e,t){let{format:n,scale:r,offset:i,noDataValue:a}=t;if(r!==void 0&&p(e,`scalarField.scale`,r),i!==void 0&&p(e,`scalarField.offset`,i),a!==void 0){if(n===`float32`)Number.isNaN(a)||p(e,`scalarField.noDataValue`,a);else{let t=n===`sint32`;l(e,`scalarField.noDataValue`,a,t?-(2**31):0,t?2**31-1:2**32-1)}}}function U(e,n){t(e,typeof n==`object`&&!!n,`output.pairs.status must provide count, requiredCount, overflow and complete`);for(let r=n;r&&r!==Object.prototype;r=Object.getPrototypeOf(r))for(let i of Reflect.ownKeys(r)){if(r!==n){let e=Object.getOwnPropertyDescriptor(r,i);if(i===`constructor`||typeof e?.value==`function`)continue}t(e,L.some(e=>e===i),`output.pairs.status.${String(i)} is unsupported; use count, requiredCount, overflow or complete`)}}export{N as i,V as n,M as r,B as t};