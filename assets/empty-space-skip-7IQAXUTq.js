import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as i,i as a,n as o,o as s,r as c,s as l}from"./empty-space-skip-traversal-wgsl-BWUe55-q.js";import{t as u}from"./validate-writable-import-handles-G4nkyxoD.js";import{D as d,I as f,N as p,O as m,_ as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as y,n as b,r as x}from"./construction-snapshot-DoJVhTks.js";import{r as S}from"./raster-storage-preflight-7PdhsIKy.js";import{t as C}from"./gpu-scan-DYqXBYCv.js";import{n as w}from"./define-run-CmSjKmXo.js";import{B as T,M as E,N as D,V as O}from"./pointer-overlay-BrluZLp7.js";import{ru as k}from"./entry-preview-BpX85BBF.js";import{t as A}from"./bands-B1XJ904f.js";var j=`${s}u`,M=`0x80000000u`,N=`
override AXIS_LENGTH: u32;
override AXIS_STRIDE: u32;

fn getEmptySpaceLineCell(line: u32, coordinate: u32) -> u32 {
  return (line / AXIS_STRIDE * AXIS_LENGTH + coordinate) * AXIS_STRIDE + line % AXIS_STRIDE;
}

fn getEmptySpaceCellLine(cell: u32) -> u32 {
  return cell / (AXIS_STRIDE * AXIS_LENGTH) * AXIS_STRIDE + cell % AXIS_STRIDE;
}
`,P=`
${N}
override REVERSE_LINE: u32;

fn getEmptySpaceScanCell(scanIndex: u32) -> u32 {
  let coordinate = scanIndex % AXIS_LENGTH;
  return getEmptySpaceLineCell(
    scanIndex / AXIS_LENGTH,
    select(coordinate, AXIS_LENGTH - 1u - coordinate, REVERSE_LINE != 0u)
  );
}
`,F=`
${N}
override LEAF_COUNT: u32;
override LEVEL_COUNT: u32;

fn hasEmptySpaceSeed(treeBase: u32, coordinate: u32, radius: u32) -> bool {
  var left = LEAF_COUNT + coordinate - min(coordinate, radius);
  var right = LEAF_COUNT + min(AXIS_LENGTH, coordinate + radius + 1u);
  // The half-open interval is decomposed into disjoint dyadic intervals. After peeling
  // an unpaired node at each end, ascend one level. The root can be visited once.
  // contract-allow: single-invocation line tree depth is bounded by GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS (8192).
  for (var level = 0u; level <= LEVEL_COUNT && left < right; level++) {
    if ((left & 1u) != 0u) {
      if (lineTree[treeBase + left] <= radius) { return true; }
      left += 1u;
    }
    if ((right & 1u) != 0u) {
      right -= 1u;
      if (lineTree[treeBase + right] <= radius) { return true; }
    }
    left >>= 1u;
    right >>= 1u;
  }
  return false;
}

fn getEmptySpaceChebyshevDistance(treeBase: u32, coordinate: u32) -> u32 {
  var lower = lineTree[treeBase + 1u];
  if (lower == ${j}) { return ${j}; }
  let farthest = max(coordinate, AXIS_LENGTH - 1u - coordinate);
  // The seed attaining the root minimum is at most farthest cells away. The current
  // leaf gives another upper bound because its axial displacement is zero.
  var upper = min(max(lower, farthest), lineTree[treeBase + LEAF_COUNT + coordinate]);
  // A radius is feasible iff an input distance <= radius exists within radius axial cells.
  // contract-allow: single-invocation at most 14 bisections by GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS (8192).
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (hasEmptySpaceSeed(treeBase, coordinate, middle)) {
      upper = middle;
    } else {
      lower = middle + 1u;
    }
  }
  return lower;
}
`;function I(e,t,i,a,o){let s=t=>r(e,{...t,operation:c}),{axes:l,cellCount:u,directionCount:d}=o,f=[n(`occupancy`,i.occupancy),...i.validity?[n(`validity`,i.validity)]:[],...i.complete?[n(`sourceComplete`,i.complete)]:[]],p=[n(`distances`,a.directionalDistances,`read_write`)],m=i.complete?`sourceComplete[sourceCompleteOffset] == 1u`:String(i.authoritative),h=[...i.authoritative?[]:[`!(${m})`],d===4?`occupancy[occupancyOffset + cell] != 0u`:`(occupancy[occupancyOffset + cell / 32u] & (1u << (cell % 32u))) != 0u`,...i.validity?[`validity[validityOffset + cell] == 0u`]:[]].join(` || `),g=[],_=()=>({values:y(e,`${t}-scan-values`,`uint32`,u),flags:y(e,`${t}-scan-flags`,`uint32`,u),prefix:y(e,`${t}-scan-prefix`,`uint32`,u)}),v;for(let[r,{length:i,stride:a}]of l.slice(0,d/2).entries())if(i===1)g.push(s({id:`${t}-axis-${r}-singleton`,variant:`singleton-axis`,bindings:[...f,...p],invocationCount:u,body:`
  let cell = index;
  let distance = select(${j}, 0u, ${h});
  let word = distancesOffset + cell * ${d}u + ${2*r}u;
  distances[word] = distance;
  distances[word + 1u] = distance;`}));else{v??=_();for(let o of[0,1]){let c=2*r+o,l=`${t}-direction-${c}`,m={AXIS_LENGTH:i,AXIS_STRIDE:a,REVERSE_LINE:o};g.push(s({id:`${l}-prepare`,variant:`prepare-direction`,invocationCount:u,constants:m,declarations:P,bindings:[...f,n(`scanValues`,v.values,`read_write`),n(`scanFlags`,v.flags,`read_write`)],body:`
  let cell = getEmptySpaceScanCell(index);
  let occupied = ${h};
  let first = index % AXIS_LENGTH == 0u;
  // A line with no seed yet carries the high bit. An occupied cell resets to zero
  // and subsequent empty cells accumulate their distance to that seed.
  scanValues[scanValuesOffset + index] = select(select(1u, ${M}, first), 0u, occupied);
  scanFlags[scanFlagsOffset + index] = select(0u, 1u, first || occupied);`}),...new C({id:`${l}-scan`,input:v.values,segmentFlags:v.flags,output:v.prefix,mode:`inclusive`}).getCommandNodes(e),s({id:`${l}-scatter`,variant:`scatter-direction`,invocationCount:u,constants:m,declarations:P,bindings:[n(`scanPrefix`,v.prefix),...p],body:`
  let cell = getEmptySpaceScanCell(index);
  let distance = scanPrefix[scanPrefixOffset + index];
  distances[distancesOffset + cell * ${d}u + ${c}u] =
    select(distance, ${j}, distance >= ${M});`}))}}return a.chebyshevDistance&&g.push(...L(e,t,a.directionalDistances,a.chebyshevDistance,o)),g.push(s({id:`${t}-complete`,variant:`publish-status`,invocationCount:1,bindings:[...i.complete?[n(`sourceComplete`,i.complete)]:[],n(`complete`,a.status.complete,`read_write`)],body:`complete[completeOffset] = select(0u, 1u, ${m});`})),g}function L(e,t,i,a,o){let{cellCount:s,directionCount:l,chebyshevPasses:u,treeLength:d}=o,f=t=>r(e,{...t,operation:c}),p=n(`distances`,i),m=n(`boxDistance`,a),h=n(`boxDistance`,a,`read_write`),g=e=>`
  let word = distancesOffset + ${e} * ${l}u;
  let axialDistance = min(distances[word], distances[word + 1u]);`;if(d===0)return[f({id:`${t}-chebyshev-x`,variant:`chebyshev-single-line`,invocationCount:s,bindings:[p,h],body:`${g(`index`)}
  boxDistance[boxDistanceOffset + index] = axialDistance;`})];let _=y(e,`${t}-line-tree`,`uint32`,d),v=n(`lineTree`,_,`read_write`),b=n(`lineTree`,_),x=[];for(let[e,{length:n,stride:r,levels:i,leafCount:a,lineCount:o}]of u.entries()){let c=`${t}-chebyshev-${e}`,l={AXIS_LENGTH:n,AXIS_STRIDE:r,LEAF_COUNT:a},u=e===0?`${g(`cell`)}
    inputDistance = axialDistance;`:`inputDistance = boxDistance[boxDistanceOffset + cell];`;x.push(f({id:`${c}-leaves`,variant:`chebyshev-leaves`,invocationCount:o*a,constants:l,declarations:`${N}\noverride LEAF_COUNT: u32;`,bindings:[e===0?p:m,v],body:`
  let line = index / LEAF_COUNT;
  let coordinate = index % LEAF_COUNT;
  var inputDistance = ${j};
  if (coordinate < AXIS_LENGTH) {
    let cell = getEmptySpaceLineCell(line, coordinate);
    ${u}
  }
  lineTree[lineTreeOffset + line * (2u * LEAF_COUNT) + LEAF_COUNT + coordinate] = inputDistance;`}));for(let e=a/2;e>=1;e/=2)x.push(f({id:`${c}-parents-${e}`,variant:`chebyshev-parents`,invocationCount:o*e,constants:{LEAF_COUNT:a,LEVEL_WIDTH:e},declarations:`override LEAF_COUNT: u32;
override LEVEL_WIDTH: u32;`,bindings:[v],body:`
  let base = lineTreeOffset + index / LEVEL_WIDTH * (2u * LEAF_COUNT);
  let parent = LEVEL_WIDTH + index % LEVEL_WIDTH;
  let child = base + 2u * parent;
  lineTree[base + parent] = min(lineTree[child], lineTree[child + 1u]);`}));x.push(f({id:`${c}-distance`,variant:`chebyshev-distance`,invocationCount:s,constants:{...l,LEVEL_COUNT:i},declarations:F,bindings:[b,h],body:`
  let coordinate = (index / AXIS_STRIDE) % AXIS_LENGTH;
  let base = lineTreeOffset + getEmptySpaceCellLine(index) * (2u * LEAF_COUNT);
  boxDistance[boxDistanceOffset + index] = getEmptySpaceChebyshevDistance(base, coordinate);`}))}return x}var R=class{id;cellCount;estimatedCommandNodeCount;input;output;plan;views;constructor(n){let r=b(n,[`id`,`input`,`output`]),o=r.id??`empty-space-skip-field`;this.id=o,t(o,r.input!=null,`input must be a raster or volume`),t(o,r.output!=null,`output must be given`);let s=r.input,c=s.kind;e(o,`input.kind`,c,[`raster`,`volume`]);let{dimensions:d,storage:p}=c===`raster`?B(o,s):V(o,s),g=c===`raster`?[`input.grid.width`,`input.grid.height`]:[`input.dimensions[0]`,`input.dimensions[1]`,`input.dimensions[2]`];for(let[e,t]of g.entries())h(o,t,d[e],1,a,`GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS`);let y=c===`raster`?4:6,S=d[0]*d[1]*d[2];m(o,`input grid cellCount`,S,i,`GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT`),this.cellCount=S,this.input=p;let C={[c===`raster`?`input.band.storage.values`:`input.occupancy`]:p.occupancy,"input.band.validity":p.validity,"input.status.complete":p.complete};z(o,c===`raster`?`input.band.storage.values`:`input.occupancy`,p.occupancy,c===`raster`?S:Math.ceil(S/32)),p.validity!==void 0&&z(o,`input.band.validity`,p.validity,S),p.complete!==void 0&&z(o,`input.status.complete`,p.complete,1);let w=b(r.output,[`directionalDistances`,`chebyshevDistance`,`status`]);t(o,w.status!=null,`output.status must supply complete`);let T=x(o,w.status,[`complete`]);z(o,`output.directionalDistances`,w.directionalDistances,y*S),w.chebyshevDistance!==void 0&&z(o,`output.chebyshevDistance`,w.chebyshevDistance,S),z(o,`output.status.complete`,T.complete,1),this.output=Object.freeze({...w,status:T});let E={"output.directionalDistances":w.directionalDistances,"output.chebyshevDistance":w.chebyshevDistance,"output.status.complete":T.complete};v(o,E,C);let D=Object.values(E).filter(e=>e!==void 0);t(o,new Set(D.map(f)).size===D.length,`output.directionalDistances, output.chebyshevDistance and output.status.complete must use distinct buffers`),u(o,E,C),this.views=[...Object.values(C),...D],this.plan=l(d,y,!!w.chebyshevDistance),this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount,_(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,input:n,output:r,plan:i,views:a}=this;return d(t,e,a),S(e,t,a,{"directional scan binding":i.usesScan?i.cellCount*4:0,"Chebyshev line tree":i.treeLength*4}),I(e,t,n,r,i)}};function z(e,t,n,r){g(n,[`uint32`],`${e} ${t}`,e),p(e,t,n,r)}function B(e,n){let{grid:r,band:i}=b(n,[`grid`,`band`]);t(e,r!=null,`input.grid must supply width and height`),t(e,i!=null,`input.band must be a packed uint32 buffer band`);let{width:a,height:o}=b(r,[`width`,`height`]),s=b(i,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);t(e,s.format===`uint32`&&s.storage?.kind===`buffer`,`input.band must be a packed uint32 buffer band`),t(e,s.noDataValue===void 0,`input.band.noDataValue must be omitted; use input.band.validity`),t(e,s.scale===void 0||s.scale===1,`input.band.scale must be 1 or omitted`),t(e,s.offset===void 0||s.offset===0,`input.band.offset must be 0 or omitted`);let{values:c}=b(s.storage,[`values`]);return{dimensions:[a,o,1],storage:{occupancy:c,authoritative:!0,validity:s.validity}}}function V(e,n){let{dimensions:r,occupancy:i,authoritative:a,status:o}=b(n,[`dimensions`,`occupancy`,`authoritative`,`status`]);t(e,r?.length===3,`input.dimensions must have exactly 3 axes`);let s=[r[0],r[1],r[2]];if(t(e,a===void 0||typeof a==`boolean`,`input.authoritative must be a boolean when given`),t(e,a!==!0||o===void 0,`input.authoritative may be true only when input.status is omitted`),o===void 0)return{dimensions:s,storage:{occupancy:i,authoritative:a===!0}};t(e,o!=null,`input.status must supply complete when given`);let{complete:c}=b(o,[`complete`]);return t(e,c!=null,`input.status.complete must be one packed uint32 view`),{dimensions:s,storage:{occupancy:i,authoritative:!1,complete:c}}}var H=28,U=[55.5/64,14.5/H],W=256,G=w({parameters:k,rebuildOn:[`input.grid.width`,`output.chebyshevDistance`],caption:`Synthetic occupancy. Colors show +x distance or Chebyshev clearance in cells.`,createInputs:({world:e})=>({bounds:[0,0,e.width,e.height],aim:[U[0]*e.width,(1-U[1])*e.height]}),build(e,t,n){let i=n[`input.grid.width`],a=i*H,{bounds:s}=t,c=new Uint32Array(a),l=new Float32Array(2*a);for(let e=0;e<a;e++){let t=e%i,n=Math.floor(e/i),r=(t+.5)/i;c[e]=Number(r>.67&&r<.73&&n>=10&&n<=20||r>.34&&r<.41&&n>=3&&n<=8||r>.44&&r<.6&&n>=23&&n<=25||r>.84&&r<.94&&n>=4&&n<=6),l.set(O(i,H,s,t,n),2*e)}let u=e.upload(`occupancy`,`uint32`,c),d=e.allocate(`directions`,`uint32`,4*a),f=n[`output.chebyshevDistance`]?e.allocate(`chebyshev-distance`,`uint32`,a):void 0,p=e.allocate(`complete`,`uint32`,1);e.graph.add(new R({input:{kind:`raster`,grid:{width:i,height:H},band:{id:`occupancy`,format:`uint32`,storage:{kind:`buffer`,values:u.view}}},output:{directionalDistances:d.view,chebyshevDistance:f?.view,status:{complete:p.view}}}));let m=Math.floor(.1*i),h=Math.floor(U[1]*H),g=D(l),_={cell:T(i,H,s,...t.aim).index},v=e.allocate(`ray-end-cell`,`uint32`,1),y=e.allocate(`ray-result`,`uint32`,4),b=e.allocate(`display-distance`,`uint32`,a);return e.graph.add({getCommandNodes:e=>[r(e,{id:`display-empty-space-skip`,operation:`EmptySpaceSkipDisplay`,invocationCount:a,bindings:[{name:`directions`,view:d.view,type:`u32`,access:`read`},...f?[{name:`boxDistances`,view:f.view,type:`u32`,access:`read`}]:[],{name:`fieldComplete`,view:p.view,type:`u32`,access:`read`},{name:`rayEnd`,view:v.view,type:`u32`,access:`read`},{name:`result`,view:y.view,type:`u32`,access:`read_write`},{name:`distance`,view:b.view,type:`u32`,access:`read_write`}],declarations:`
fn emptySpaceSkipReadDirection(word: u32) -> u32 {
  return directions[directionsOffset + word];
}
${f?`fn emptySpaceSkipReadChebyshev(cell: u32) -> u32 { return boxDistances[boxDistancesOffset + cell]; }`:``}
${o(!!f)}`,body:`
distance[distanceOffset + index] = ${f?`emptySpaceSkipReadChebyshev(index)`:`emptySpaceSkipReadDirection(4u * index + 1u)`};
if (index == 0u) {
  let endIndex = rayEnd[rayEndOffset];
  let dimensions = vec3u(${i}u, ${H}u, 1u);
  let start = vec3i(${(m+.5)*W}, ${(h+.5)*W}, 0);
  let end = vec3i(i32(endIndex % dimensions.x) * ${W} + ${W/2}, i32(endIndex / dimensions.x) * ${W} + ${W/2}, 0);
  let certified = fieldComplete[fieldCompleteOffset];
  let plain = traceEmptySpaceSkipField(start, end, dimensions, 4u, certified, false);
  let skipped = traceEmptySpaceSkipField(start, end, dimensions, 4u, certified, true);
  result[resultOffset] = endIndex;
  result[resultOffset + 1u] = skipped.cellIndex;
  result[resultOffset + 2u] = skipped.iterationCount;
  result[resultOffset + 3u] = plain.iterationCount;
}`})]}),{outputs:{columns:i,rows:H,occupied:u,distance:b,result:y,startColumn:m,startRow:h,pointIndex:g,end:_},update:()=>v.write(Uint32Array.of(_.cell))}},interaction:{kind:`aim`,hint:`aim the ray`,rest:U,resolve(e,{inputs:t,outputs:n,peek:r}){let{columns:i,rows:a,result:o,startColumn:s,startRow:c,pointIndex:l,end:u}=n,d=E(l,e.x,e.y,u.cell),f=d!==u.cell;t.aim=[e.x,e.y],u.cell=d;let p=e=>O(i,a,t.bounds,e%i,Math.floor(e/i)),m=O(i,a,t.bounds,s,c),h=p(d),g=r(o),_=g?.[0]===d&&g[3]>0?g:null,v=_&&_[1]!==4294967295?p(_[1]):null,y=[{shape:`line`,from:m,to:h},{shape:`crosshair`,at:h}];if(v){let e=t.bounds[2]/(2*i),n=t.bounds[3]/(2*a);y.push({shape:`box`,minimum:[v[0]-e,v[1]-n],maximum:[v[0]+e,v[1]+n]})}return{rerun:f,glyphs:y,readout:_?`${v?`Hit`:`Miss`} · ${_[2]} vs ${_[3]} cells (skip/plain)`:`Tracing ray`}}},draw:({outputs:e})=>[A(e,e.occupied,{context:!0,range:[0,1]}),A(e,e.distance,{range:[0,20],ramp:`sequential`})]});export{G as default};