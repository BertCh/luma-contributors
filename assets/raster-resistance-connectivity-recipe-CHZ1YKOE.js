import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,t as n}from"./urban-landscape-recipe-validation-CPDAYeMt.js";import{D as r,N as i,O as a,_ as o,i as s,j as c,v as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as u,r as d}from"./wgsl-common-BKrfDSni.js";import{f,s as p,u as m}from"./raster-grid-004g_EJ0.js";import{d as ee,i as te,l as h,p as g,u as _,v as ne}from"./raster-band-utils-CSuUYOxG.js";import{a as re}from"./raster-grid-metadata-DO6MhI3g.js";import{t as ie}from"./recipe-builder-1vyvzFhJ.js";import{a as v,n as y,p as ae,u as b}from"./recipe-utils-DY_eMIKQ.js";import{a as x,i as S,n as C,o as w,r as oe,t as T}from"./sparse-resistance-connectivity-CAkcqB3p.js";import{t as E}from"./raster-band-CkYV6eRc.js";import{t as D}from"./gpu-raster-grid-Czdi1kaA.js";import{n as O}from"./define-run-CmSjKmXo.js";import{M as k,N as A}from"./pointer-overlay-BrluZLp7.js";import{Va as j}from"./entry-preview-BpX85BBF.js";var M=`addRasterResistanceConnectivityRecipe`,se=S,N=C,P=0,F={cellSizeIndex:4,northEdgeIndex:6};function I(e){return e===4?2:4}function L(e,t=new Float32Array(8),n=`uniform`){h(M,t,8),m(M,n),g(M,e,n);let[r,i,,a,o]=e.affine;return t[P]=r,t[1]=i,t[2]=a,t[3]=o,f(t,e,F),t}function R(e,t){return 16+w(e,t)}function ce(e){let t=e=>`parameters[parametersOffset + ${e}u]`;return e===`uniform`?`fn getEdgeLength(row: u32, deltaColumn: f32, deltaRow: f32) -> f32 {
  return length(vec2<f32>(${t(P)} * deltaColumn + ${t(1)} * deltaRow, ${t(2)} * deltaColumn + ${t(3)} * deltaRow));
}`:`fn getEdgeLength(row: u32, deltaColumn: f32, deltaRow: f32) -> f32 {
  let rowCoordinate = f32(row) + 0.5 + 0.5 * deltaRow;
  let edge = mix(${t(F.northEdgeIndex)}, ${t(F.northEdgeIndex+1)}, rowCoordinate / f32(HEIGHT));
  ${p(e)}
  let ground = vec2<f32>(${t(F.cellSizeIndex)}, ${t(F.cellSizeIndex+1)}) * groundScale;
  return length(vec2<f32>(ground.x * abs(deltaColumn), ground.y * abs(deltaRow)));
}`}function z(f,p){let h=p.id??`raster-resistance-connectivity`,S=t(h,p,[`potentials`,`vertexCurrents`,`diagnostics`,`solverStatus`,`currents`,`edges`,`conductances`,`status`]);e(h,S!==void 0,`output must supply raster resistance destinations`);for(let t of[`potentials`,`vertexCurrents`,`diagnostics`,`solverStatus`])e(h,!!S[t],`output.${t} is required; received missing destination`);let{grid:C}=p,w=p.neighborhood??8,E=p.cellSizeMode??`uniform`,D=p.maximumIterations??1024,O=p.connectivityIterations??128,k=re(h,C);e(h,w===4||w===8,`neighborhood must be 4 or 8`),a(h,`grid cells (width * height)`,k,se);let A=I(w),j=k*A;a(h,`edge slots (grid cells * ${A} for neighborhood ${w})`,j,N),e(h,k>=2,`grid must have at least 2 cells`),o(h,`source`,p.source,0,k-1),o(h,`sink`,p.sink,0,k-1),e(h,p.source!==p.sink,`source and sink must be different cells`),o(h,`maximumIterations`,D,1,oe),o(h,`connectivityIterations`,O,1,T),e(h,p.tolerance===void 0||Number.isFinite(p.tolerance)&&p.tolerance>0,`tolerance must be a positive finite number`),m(h,E),g(h,C,E),_(p.resistance,C,`${h} resistance`),ee(h,f,p.resistance,[]),p.resistance.storage.kind===`buffer`&&c(p.resistance.storage.values,[p.resistance.format],h+` resistance.storage.values`),p.resistance.validity&&c(p.resistance.validity,[`uint32`],h+` resistance.validity`),r(`${h} parameters`,f,[p.parameters]),e(h,!p.resistance.validity||p.resistance.validity.length===k,`resistance.validity must hold one uint32 word per grid cell`),ne(h,p.parameters,8),i(h,`output.potentials`,S.potentials,k),i(h,`output.vertexCurrents`,S.vertexCurrents,k),S.currents&&i(h,`output.currents`,S.currents,j),n(f,[[`${h}-solve-potentials`,`float32`,k,S.potentials],[`${h}-solve-currents`,`float32`,j,S.currents],[`${h}-solve-vertex-currents`,`float32`,k,S.vertexCurrents],[`${h}-solve-diagnostics`,`float32x4`,1,S.diagnostics],[`${h}-solve-status`,`uint32x4`,1,S.solverStatus],[`${h}-edges`,`uint32x2`,j,S.edges],[`${h}-conductances`,`float32`,j,S.conductances],...[`invalidCellCount`,`converged`,`iterationCount`,`iterationLimitReached`,`invalidEdgeCount`].map(e=>[`${h}-${e}`,`uint32`,1,S.status?.[e]])]);let P=R(D,O);l(h,P);let F=b(f,`${h}-edges`,`uint32x2`,j,S.edges),L=b(f,`${h}-conductances`,`float32`,j,S.conductances),z=e=>b(f,`${h}-${e}`,`uint32`,1,S.status?.[e]),B=z(`invalidCellCount`),V=z(`converged`),H=z(`iterationCount`),U=z(`iterationLimitReached`),W=z(`invalidEdgeCount`),G=[B,V,H,U,W];ae(f,h,[p.parameters,...p.resistance.storage.kind===`buffer`?[p.resistance.storage.values]:[],p.resistance.validity],[S.potentials,S.vertexCurrents,S.diagnostics,S.solverStatus,S.currents,F,L,...G]);let K=new ie(f),q=te(f,`${h}-resistance`,p.resistance,C,`reuse-canonical`);q.nodes.length>0&&K.addGlue(`resistance-band`,q.nodes);let J=q.band.storage.values,Y=q.band.validity,X=[{name:`resistance`,view:J,type:`f32`,access:`read`},{name:`validity`,view:Y,type:`u32`,access:`read`}],Z=`${u}
fn hasData(cell: u32) -> bool {
  return validity[validityOffset + cell] != 0u && isFiniteValue(resistance[resistanceOffset + cell]);
}`;K.addGlue(`edges`,v(f,{id:`${h}-edges`,operation:M,variant:`neighborhood-${w}-${E}`,invocationCount:j,declarations:`override WIDTH: u32;
override HEIGHT: u32;
override SLOTS_PER_CELL: u32;
${Z}
${d}
${ce(E)}`,constants:{WIDTH:C.width,HEIGHT:C.height,SLOTS_PER_CELL:A},bindings:[...X,{name:`parameters`,view:p.parameters,type:`f32`,access:`read`},{name:`edges`,view:F,type:`u32`,access:`read_write`},{name:`conductances`,view:L,type:`f32`,access:`read_write`}],body:`let cell = index / SLOTS_PER_CELL;
  let direction = index % SLOTS_PER_CELL;
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  // Directions: 0 east, 1 south, 2 south-east, 3 south-west.
  let deltaColumn = select(select(select(-1i, 1i, direction == 2u), 0i, direction == 1u), 1i, direction == 0u);
  let deltaRow = select(1i, 0i, direction == 0u);
  let otherColumn = i32(column) + deltaColumn;
  let otherRow = row + u32(deltaRow);
  let inside = otherColumn >= 0i && otherColumn < i32(WIDTH) && otherRow < HEIGHT;
  let other = select(cell, otherRow * WIDTH + u32(max(otherColumn, 0i)), inside);
  edges[edgesOffset + index * 2u] = cell;
  edges[edgesOffset + index * 2u + 1u] = other;
  var conductance = 0.0;
  if (inside && hasData(cell) && hasData(other)) {
    let first = resistance[resistanceOffset + cell];
    let second = resistance[resistanceOffset + other];
    conductance = getNaN();
    if (first > 0.0 && second > 0.0) {
      let value = 2.0 / (first + second) / getEdgeLength(row, f32(deltaColumn), f32(deltaRow));
      if (isFiniteValue(value)) { conductance = value; }
    }
  }
  conductances[conductancesOffset + index] = conductance;`})),y(K,{id:`${h}-invalid-cells`,operation:M,rowCount:k,bindings:[...X,{name:`edges`,view:F,type:`u32`,access:`read`},{name:`conductances`,view:L,type:`f32`,access:`read`}],declarations:`${Z}
const WIDTH: u32 = ${C.width}u;
const SLOTS_PER_CELL: u32 = ${A}u;
fn isOverflowSlot(slot: u32) -> bool {
  let bits = bitcast<u32>(conductances[conductancesOffset + slot]) & 0x7fffffffu;
  let first = edges[edgesOffset + slot * 2u];
  let second = edges[edgesOffset + slot * 2u + 1u];
  return bits > 0x7f800000u &&
    resistance[resistanceOffset + first] > 0.0 && resistance[resistanceOffset + second] > 0.0;
}
fn isInvalidCell(cell: u32) -> bool {
  if (!hasData(cell)) {
    return false;
  }
  if (!(resistance[resistanceOffset + cell] > 0.0)) {
    return true;
  }
  let column = cell % WIDTH;
  var invalid = false;
  for (var direction = 0u; direction < SLOTS_PER_CELL; direction++) {
    invalid = invalid || isOverflowSlot(cell * SLOTS_PER_CELL + direction);
  }
  if (column > 0u) {
    invalid = invalid || isOverflowSlot((cell - 1u) * SLOTS_PER_CELL);
  }
  if (cell >= WIDTH) {
    let north = cell - WIDTH;
    invalid = invalid || isOverflowSlot(north * SLOTS_PER_CELL + 1u);
    if (SLOTS_PER_CELL == 4u && column > 0u) {
      invalid = invalid || isOverflowSlot((north - 1u) * SLOTS_PER_CELL + 2u);
    }
    if (SLOTS_PER_CELL == 4u && column + 1u < WIDTH) {
      invalid = invalid || isOverflowSlot((north + 1u) * SLOTS_PER_CELL + 3u);
    }
  }
  return invalid;
}`,counts:[{name:`invalidCells`,output:B,value:`select(0u, 1u, isInvalidCell(index))`}]});let Q,le=s(f,()=>{Q=x(f,{id:`${h}-solve`,edges:F,conductances:L,vertexCount:k,source:p.source,sink:p.sink,maximumIterations:D,tolerance:p.tolerance,connectivityIterations:O,output:{potentials:S.potentials,currents:S.currents,vertexCurrents:S.vertexCurrents,diagnostics:S.diagnostics,status:S.solverStatus}})});K.addGlue(`solve`,le);let $=Q;return K.addGlue(`solve-status`,v(f,{id:`${h}-solve-status`,operation:M,invocationCount:1,bindings:[{name:`solverStatus`,view:S.solverStatus,type:`u32`,access:`read`},{name:`converged`,view:V,type:`u32`,access:`read_write`},{name:`iterationCount`,view:H,type:`u32`,access:`read_write`},{name:`limitReached`,view:U,type:`u32`,access:`read_write`},{name:`invalidEdges`,view:W,type:`u32`,access:`read_write`}],body:`let isConverged = solverStatus[solverStatusOffset];
  let iterations = solverStatus[solverStatusOffset + 1u];
  let ran = solverStatus[solverStatusOffset + 2u] != 0u && solverStatus[solverStatusOffset + 3u] == 0u;
  converged[convergedOffset] = isConverged;
  iterationCount[iterationCountOffset] = iterations;
  limitReached[limitReachedOffset] = select(0u, 1u, ran && isConverged == 0u && iterations >= ${D}u);
  invalidEdges[invalidEdgesOffset] = solverStatus[solverStatusOffset + 3u];`})),{contributors:K.contributors,outputs:{potentials:$.outputs.potentials,vertexCurrents:$.outputs.vertexCurrents,diagnostics:$.outputs.diagnostics,solverStatus:$.status,currents:$.outputs.currents},intermediates:{resistance:J,validity:Y,edges:F,conductances:L},status:{stages:[{stage:`resistance`,status:{invalidCount:B}},{stage:`solve`,status:{converged:V,iterationCount:H,iterationLimitReached:U,invalidCount:W}}]},estimatedCommandNodeCount:P,provenance:{...$.provenance,grid:C,neighborhood:w,cellSizeMode:E,conductance:`2 / (R(a) + R(b)) / edgeLength`}}}var B=32,V=[.12,.3,.5,.7,.88],H=.07,U=[.93,.5],W=.56,G=[.3,.42];function K(e,t){return 1.6+.9*(Math.sin(e*9.1+t*3.7)*Math.cos(t*7.3-e*2.1)+Math.sin(e*4.3-t*6.1))}var q=O({parameters:j,buildCache:10,caption:`Modeled scenario: a resistance raster with a road, one crossing and a lake of no-data cells; unit current from a habitat patch to the ground.`,createInputs:({world:e})=>{let t=Math.round(B*e.width),n=D({width:t,height:B,cellSize:1,origin:[0,B]}),r=1.1/t,i=(e,n)=>Math.min(31,Math.floor(n*B))*t+Math.min(t-1,Math.floor(e*t)),a=new Uint8Array(t*B),o=new Float32Array(t*B);for(let e=0;e<B;e++)for(let n=0;n<t;n++){let i=(n+.5)/t,s=(e+.5)/B,c=e*t+n;o[c]=Math.max(1,K(i,s));let l=Math.abs(i-(W+.05*(s-.5)))<r,u=s>G[0]&&s<G[1];a[c]=l&&!u?1:0,Math.hypot((i-.32)/.12,(s-.74)/.15/1)<1&&(o[c]=NaN)}let s=V.map(e=>i(H,e)),c=Float32Array.from(V.flatMap(t=>[H*e.width,1-t]));for(let e of s)o[e]=1;let l=i(U[0],U[1]);return o[l]=1,{columns:t,grid:n,world:e,base:o,isBarrier:a,patches:s,sink:l,patchPositions:c,patchIndex:A(c),chosen:j[0].default}},build(e,t,n){let{grid:r,columns:i}=t,a=i*B,o=e.allocate(`resistance`,`float32`,a),s=e.allocate(`raster-resistance-parameters`,`float32`,8),c=e.allocate(`potentials`,`float32`,a),l=e.allocate(`vertex-currents`,`float32`,a),u=e.allocate(`diagnostics`,`float32x4`,1),d=e.allocate(`solver-status`,`uint32x4`,1);return z(e.graph,{grid:r,resistance:E(o.view,r,{id:`resistance`}),parameters:s.view,neighborhood:n.neighborhood===0?4:8,source:t.patches[n.source],sink:t.sink,maximumIterations:1024,output:{potentials:c.view,vertexCurrents:l.view,diagnostics:u.view,solverStatus:d.view}}),{outputs:{resistance:o,vertexCurrents:l,diagnostics:u,solverStatus:d},update:e=>{s.write(L(r)),o.write(Float32Array.from(t.base,(n,r)=>t.isBarrier[r]?e.barrierResistance:n))}}},rebuildOn:[`source`,`neighborhood`],interaction:{kind:`place`,hint:`pick a source patch`,rest:({toUnit:e,inputs:t})=>{let n=j[0].default;return e([t.patchPositions[n*2],t.patchPositions[n*2+1]])},resolve(e,{inputs:t,outputs:n,values:r,peek:i,world:a}){t.chosen=k(t.patchIndex,e.x,e.y,t.chosen,.1);let o=t.chosen,s=[t.patchPositions[o*2],t.patchPositions[o*2+1]],c=i(n.diagnostics),l=i(n.solverStatus),u=o===r.source&&c&&l?l[0]===1?`effective resistance ${c[0].toPrecision(3)}`:`not converged`:`source patch ${o+1}`;return{settle:{source:o},glyphs:[{shape:`ring`,at:s,radius:.045},{shape:`dot`,at:[U[0]*a.width,1-U[1]]}],readout:u}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.resistance,columns:e.columns,rows:B,ramp:`grey`,range:[1,4]},{layer:`raster`,values:t.vertexCurrents,columns:e.columns,rows:B,ramp:`sequential`,range:[0,.12],fade:!0}]});export{q as default};