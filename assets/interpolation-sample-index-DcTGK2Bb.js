import{d as e}from"./construction-snapshot-DoJVhTks.js";import{n as t,t as n}from"./point-neighbor-grid-index-VRPoS6gn.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as i,r as a}from"./wgsl-common-BKrfDSni.js";import{n as o}from"./gpu-prediction-utils-C-tbUrS-.js";import{t as s}from"./neighbor-search-derived-parameters-CxSq02_h.js";import{u as c}from"./neighbor-search-kernels-iCBiohWU.js";var l=`const GRID_RESCAN: u32 = 0xfffffffeu;`,u=`
fn isGridSpanRepresentable(minimum: f32, maximum: f32) -> bool {
  if (minimum >= 0.0 || maximum <= 0.0) { return true; }
  let largerMagnitude = max(-minimum, maximum);
  let smallerMagnitude = min(-minimum, maximum);
  return smallerMagnitude <= 3.4028234663852886e38 - largerMagnitude;
}
fn readKrigingGridLattice() -> Lattice {
  if (!isGridSpanRepresentable(readParameter(0u), readParameter(2u)) ||
      !isGridSpanRepresentable(readParameter(1u), readParameter(3u))) {
    var invalid: Lattice;
    return invalid;
  }
  return readLattice();
}`,d=1e-6,f=2048;function p(l,d){let{id:f,operation:p,positions:m,sampleBindings:h,sampleDeclarations:g,candidatesWithPositions:_}=d,v=m.length,y=s(l,{id:`${f}-parameters`,operation:p,positions:m,radius:1/0}),b=e(l,`${f}-unit-positions`,`float32x2`,v),x=c(`knn`,y.gridSize),S=r(l,{id:`${f}-prepare`,operation:p,variant:`sample-index-prepare`,invocationCount:v,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},...h,{name:`parameters`,view:y.parameters,type:`f32`,access:`read`},{name:`gridPositions`,view:b,type:`f32`,access:`read_write`}],declarations:`${o({positions:2})}\n${a}\n${i}\n${x}\n${u}\n${g}\n${n}`,body:`let lattice = readKrigingGridLattice(); var unitPosition = vec2<f32>(getNaN());
if (lattice.valid && isUsableSample(index)) { unitPosition = getGridUnitPosition(lattice, read_positions(index).x, read_positions(index).y); }
gridPositions[gridPositionsOffset + index * 2u] = unitPosition.x;
gridPositions[gridPositionsOffset + index * 2u + 1u] = unitPosition.y;`}),C=t(l,{id:f,positions:b,gridSize:y.gridSize,rowCount:v}),w=e(l,`${f}-sorted-targets`,`uint32`,v*3),T=r(l,{id:`${f}-pack-targets`,operation:p,variant:`sample-index-pack-targets`,invocationCount:v,bindings:[{name:`positions`,view:m,type:`u32`,access:`read`},{name:`rows`,view:C.sortedRows,type:`u32`,access:`read`},{name:`count`,view:C.gridCount,type:`u32`,access:`read`},{name:`sortedTargets`,view:w,type:`u32`,access:`read_write`},..._?[{name:`candidates`,view:_,type:`u32`,access:`read_write`}]:[]],body:`if (index < count[countOffset]) {
  let row = rows[rowsOffset + index];
  sortedTargets[sortedTargetsOffset + index * 3u] = positions[positionsOffset + row * 2u];
  sortedTargets[sortedTargetsOffset + index * 3u + 1u] = positions[positionsOffset + row * 2u + 1u];
  sortedTargets[sortedTargetsOffset + index * 3u + 2u] = row;
}
${_?`let positionsBase = arrayLength(&candidates) - ${v*2}u;
candidates[positionsBase + index * 2u] = positions[positionsOffset + index * 2u];
candidates[positionsBase + index * 2u + 1u] = positions[positionsOffset + index * 2u + 1u];`:``}`});return{nodes:[...y.nodes,S,...C.nodes,T],sortedTargets:w,cellOffsets:C.cellOffsets,parameters:y.parameters,gridSize:y.gridSize}}export{p as a,d as i,u as n,l as r,f as t};