import{b as e,o as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as i,n as a,s as o,t as s}from"./iteration-gate-nodes-BSiTEyn-.js";import{n as c}from"./raster-grid-utils-CJiC51Z9.js";var l=s,u=64,d=4;function f(e){return u+Math.ceil(e.width/16)*Math.ceil(e.height/16)}function p(t,r,a){let s=Math.ceil(r.width/16),c=s*Math.ceil(r.height/16),{continuation:l}=r;if(l)return h(t,r,l,a);let u=i(t,`${r.id}-relax`,r.operation,c*256),d=e(t,`${r.id}-tile-stamps`,`uint32`,c),f=[o(t,{id:`${r.id}-relax-reset`,operation:r.operation,state:u}),n(t,{id:`${r.id}-tile-reset`,operation:r.operation,variant:`tile-reset`,bindings:[{name:`tileStamps`,view:d,type:`u32`,access:`read_write`}],invocationCount:c,body:`tileStamps[tileStampsOffset + index] = ${+!!a}u;`})];return{relaxation:{state:u,tileStamps:d,tilesX:s,tileCount:c},resetNodes:f}}var m=`// Resume only a previous execution that stopped unconverged, unless the caller asked to restart.
  let canResume = state[stateOffset + 5u] == 0u &&
    state[stateOffset + 3u] == 0u && state[stateOffset + 2u] > 0u;`;function h(e,r,a,o){let s=Math.ceil(r.width/16),c=s*Math.ceil(r.height/16),{state:l}=a;if(l.length!==f(r))throw Error(`${r.operation} "${r.id}": continuation state has the wrong length`);let u=i(e,`${r.id}-relax`,r.operation,c*256,{status:l,limitWord:d}),p=e.createDataView(l.buffer,{format:`uint32`,length:c,byteOffset:l.byteOffset+256}),h=t(e,{id:`${r.id}-restart`,operation:r.operation,shapes:[[c],...a.restartShapes??[]]}),g=(e,t)=>{let{condition:n,extraResources:r}=h.getGate(e+1);return{condition:{...n,id:`${t}-gate`},extraResources:r}},_=g(-1,`${r.id}-tile-reset`),v=a.prerequisite?[{name:`prerequisite`,view:a.prerequisite,type:`u32`,access:`read`}]:[],y=`let skipStage = ${a.prerequisite?`prerequisite[prerequisiteOffset + 3u] == 0u || `:``}${a.retainConverged?`(state[stateOffset + 3u] != 0u && state[stateOffset + 5u] == 0u)`:`false`};`,b=[n(e,{id:`${r.id}-restart-gate`,operation:r.operation,variant:`continuation-gate`,bindings:[...v,{name:`state`,view:l,type:`u32`,access:`read`},h.binding],invocationCount:1,body:`${m}
  ${y}
  if (canResume || skipStage) {
    ${h.disarmWGSL}
  } else {
    ${h.armWGSL}
  }`}),n(e,{id:`${r.id}-relax-reset`,operation:r.operation,variant:`continuation-arm`,bindings:[...v,{name:`state`,view:l,type:`u32`,access:`read_write`},u.gate.binding],invocationCount:1,body:`${m}
  ${y}
  if (skipStage) { ${u.gate.disarmWGSL} return; }
  state[stateOffset + 5u] = 0u;
  state[stateOffset + 0u] = 0u;
  state[stateOffset + 1u] = 1u;
  state[stateOffset + 3u] = 0u;
  if (!canResume) { state[stateOffset + 2u] = 0u; }
  state[stateOffset + ${d}u] = state[stateOffset + 2u] + ${r.maximumIterations}u;
  ${u.gate.armWGSL}`}),n(e,{id:`${r.id}-tile-reset`,operation:r.operation,variant:`tile-reset`,bindings:[{name:`tileStamps`,view:p,type:`u32`,access:`read_write`}],invocationCount:c,body:`tileStamps[tileStampsOffset + index] = ${+!!o}u;`,condition:_.condition,extraResources:_.extraResources})];return{relaxation:{state:u,tileStamps:p,tilesX:s,tileCount:c,continuation:{getRestartGate:g}},resetNodes:b}}function g(e){return`
fn getRelaxationTile(cell: u32) -> u32 {
  return (cell / ${e}u / 16u) * ${Math.ceil(e/16)}u +
    (cell % ${e}u) / 16u;
}`}function _(e,t){let{relaxation:i}=t,{state:o}=i;if(t.settledAt&&(r(t.settledAt,[`uint32`],`${t.id} settledAt`),t.settledAt.length!==t.width*t.height))throw Error(`${t.id} settledAt must contain one value per cell`);let s=i.tilesX,l=t.innerIterations??32,d=t.additiveEdgeCosts??!1,f=!!i.continuation,p=e=>f?`status[statusOffset + ${u}u + ${e}]`:`tileStamps[tileStampsOffset + ${e}]`,m=`${c(t)}
const TILE_SIZE: u32 = 16u;
const HALO_SIZE: u32 = 18u;
const HALO_CELL_COUNT: u32 = 324u;
const TILES_X: u32 = ${s}u;
const TILES_Y: u32 = ${Math.ceil(t.height/16)}u;
const TILE_COUNT: u32 = ${i.tileCount}u;
const INNER_ITERATIONS: u32 = ${l}u;
var<workgroup> haloValues: array<f32, 324>;
var<workgroup> haloAuxiliary: array<f32, 324>;
var<workgroup> tileActive: u32;
var<workgroup> tileChanged: u32;
var<workgroup> tileChangedAtomic: atomic<u32>;
${f?`var<workgroup> roundPhase: u32;`:``}
${t.declarations}`,h=`
fn relaxTile(tileIndex: u32, localInvocationIndex: u32) {
  let tileColumn = tileIndex % TILES_X;
  let tileRow = tileIndex / TILES_X;
  // The gate adds each group's executed iterations to status[2]; roundSlot is this round's place in the group.
  let roundSlotValue = roundSlot[roundSlotOffset];
  let iteration = atomicLoad(&status[statusOffset + 2u]) + roundSlotValue;
  if (localInvocationIndex == 0u) {
    var anyActive = 0u;
    for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
      for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
        let neighborColumn = i32(tileColumn) + columnDelta;
        let neighborRow = i32(tileRow) + rowDelta;
        if (neighborColumn < 0 || neighborRow < 0 || neighborColumn >= i32(TILES_X) || neighborRow >= i32(TILES_Y)) {
          continue;
        }
        let neighborTile = u32(neighborRow) * TILES_X + u32(neighborColumn);
        if (atomicLoad(&${p(`neighborTile`)}) >= iteration + 1u) {
          anyActive = 1u;
        }
      }
    }
    tileActive = anyActive;
    atomicStore(&tileChangedAtomic, 0u);
  }
  if (workgroupUniformLoad(&tileActive) == 0u) { return; }

  let originColumn = i32(tileColumn * TILE_SIZE) - 1;
  let originRow = i32(tileRow * TILE_SIZE) - 1;
  for (var haloIndex = localInvocationIndex; haloIndex < HALO_CELL_COUNT; haloIndex += 256u) {
    let column = originColumn + i32(haloIndex % HALO_SIZE);
    let row = originRow + i32(haloIndex / HALO_SIZE);
    var haloValue = getInfinity();
    var haloAux = getQuietNaN();
    if (column >= 0 && row >= 0 && column < i32(GRID_WIDTH) && row < i32(GRID_HEIGHT)) {
      let cell = u32(row) * GRID_WIDTH + u32(column);
      haloValue = bitcast<f32>(atomicLoad(&values[valuesOffset + cell]));
      haloAux = auxiliary[auxiliaryOffset + cell];
    }
    haloValues[haloIndex] = haloValue;
    haloAuxiliary[haloIndex] = haloAux;
  }
  workgroupBarrier();

  let localColumn = localInvocationIndex % TILE_SIZE;
  let localRow = localInvocationIndex / TILE_SIZE;
  let column = tileColumn * TILE_SIZE + localColumn;
  let row = tileRow * TILE_SIZE + localRow;
  let haloCenter = (localRow + 1u) * HALO_SIZE + localColumn + 1u;
  let centerAuxiliary = haloAuxiliary[haloCenter];
  let originalValue = haloValues[haloCenter];
  let participates = column < GRID_WIDTH && row < GRID_HEIGHT && !isNaNValue(centerAuxiliary);

  ${d?`// Loop-invariant: the edge costs depend only on the auxiliary values, never on the relaxed values.
  var edgeCosts: array<f32, 8>;
  if (participates) {
    for (var direction = 0u; direction < 8u; direction++) {
      let neighborHalo = u32(i32(haloCenter) + getD8RowOffset(direction) * i32(HALO_SIZE) + getD8ColumnOffset(direction));
      let neighborAuxiliary = haloAuxiliary[neighborHalo];
      edgeCosts[direction] = select(getRelaxationEdgeCost(neighborAuxiliary, centerAuxiliary, row, direction), getInfinity(), isNaNValue(neighborAuxiliary));
    }
  }
  let relaxationLimit = getRelaxationLimit();`:``}
  for (var inner = 0u; inner < INNER_ITERATIONS; inner++) {
    var best = haloValues[haloCenter];
    if (participates) {
      for (var direction = 0u; direction < 8u; direction++) {
        let neighborHalo = u32(i32(haloCenter) + getD8RowOffset(direction) * i32(HALO_SIZE) + getD8ColumnOffset(direction));
        ${d?`let candidate = haloValues[neighborHalo] + edgeCosts[direction];
        if (candidate <= relaxationLimit && candidate < best) { best = candidate; }`:`let neighborAuxiliary = haloAuxiliary[neighborHalo];
        if (isNaNValue(neighborAuxiliary)) { continue; }
        let candidate = getRelaxationCandidate(haloValues[neighborHalo], neighborAuxiliary, centerAuxiliary, row, direction);
        if (candidate < best) { best = candidate; }`}
      }
    }
    workgroupBarrier();
    if (best < haloValues[haloCenter]) {
      haloValues[haloCenter] = best;
      atomicStore(&tileChangedAtomic, 1u);
    }
    workgroupBarrier();
    if (localInvocationIndex == 0u) {
      tileChanged = atomicExchange(&tileChangedAtomic, 0u);
    }
    if (workgroupUniformLoad(&tileChanged) == 0u) { break; }
  }

  let finalValue = haloValues[haloCenter];
  if (participates && finalValue < originalValue) {
    atomicStore(&values[valuesOffset + row * GRID_WIDTH + column], bitcast<u32>(finalValue));${t.settledAt?`
    settledAt[settledAtOffset + row * GRID_WIDTH + column] = iteration + 1u;`:``}
    atomicStore(&tileChangedAtomic, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&tileChangedAtomic) != 0u) {
    atomicMax(&${p(`tileIndex`)}, iteration + 2u);
    atomicOr(&status[statusOffset], 1u << roundSlotValue);
  }
}`,g=(e,n)=>`
  let lineCount = ${e?i.tilesX:Math.ceil(t.height/16)}u;
  let stepCount = ${e?Math.ceil(t.height/16):i.tilesX}u;
  if (workgroupIndex >= lineCount) { return; }
  for (var step = 0u; step < stepCount; step++) {
    let position = ${n?`stepCount - 1u - step`:`step`};
    let tileIndex = ${e?`position * TILES_X + workgroupIndex`:`workgroupIndex * TILES_X + position`};
    relaxTile(tileIndex, localInvocationIndex);
    // Publish this tile's cells to the next tile's halo load within the workgroup.
    storageBarrier();
    workgroupBarrier();
  }`,_=t.sweepAfterIteration,v=`
  if (localInvocationIndex == 0u) {
    let iteration = atomicLoad(&status[statusOffset + 2u]) + roundSlot[roundSlotOffset];
    roundPhase = ${_===void 0?`0u`:`select(0u, (iteration - ${_}u) % 5u, iteration >= ${_}u)`};
  }
  // 0 tiled; 1 right, 2 left, 3 down, 4 up.
  let phase = workgroupUniformLoad(&roundPhase);
  if (phase == 0u) {
    if (workgroupIndex >= TILE_COUNT) { return; }
    relaxTile(workgroupIndex, localInvocationIndex);
    return;
  }
  let vertical = phase >= 3u;
  let reverse = (phase & 1u) == 0u;
  let lineCount = select(TILES_Y, TILES_X, vertical);
  let stepCount = select(TILES_X, TILES_Y, vertical);
  if (workgroupIndex >= lineCount) { return; }
  for (var step = 0u; step < stepCount; step++) {
    let position = select(step, stepCount - 1u - step, reverse);
    let tileIndex = select(workgroupIndex * TILES_X + position, position * TILES_X + workgroupIndex, vertical);
    relaxTile(tileIndex, localInvocationIndex);
    // Publish this tile's cells to the next tile's halo load within the workgroup.
    storageBarrier();
    workgroupBarrier();
  }`,y=[],b=t.settledAt?[{name:`settledAt`,view:t.settledAt,type:`u32`,access:`read_write`}]:[];t.settledAt&&y.push(n(e,{id:`${t.id}-settled-at-reset`,operation:t.operation,variant:`settled-at-reset`,bindings:[...b,...f&&!t.settledAtResetGate?[{name:`status`,view:o.status,type:`u32`,access:`read`}]:[]],invocationCount:t.width*t.height,body:`${f&&!t.settledAtResetGate?`if (status[statusOffset + 2u] != 0u) { return; }`:``}
settledAt[settledAtOffset + index] = 0u;`,condition:t.settledAtResetGate?.condition,extraResources:t.settledAtResetGate?.extraResources}));let x=[{variant:`sweep-right`,body:g(!1,!1)},{variant:`sweep-left`,body:g(!1,!0)},{variant:`sweep-down`,body:g(!0,!1)},{variant:`sweep-up`,body:g(!0,!0)}];return y.push(...a(e,{id:`${t.id}-relax`,gateId:`${t.id}-relax-gate`,operation:t.operation,state:o,maximumIterations:t.maximumIterations,groupSize:t.gateInterval,createRound:({nodeId:r,iteration:a,slotBinding:s,condition:c,extraResources:l})=>{let u=t.sweepAfterIteration===void 0||a<t.sweepAfterIteration?0:(a-t.sweepAfterIteration)%(x.length+1),d=f?{variant:`continued-relax`,body:v}:u===0?{variant:`tiled-relax`,body:`
  if (workgroupIndex >= TILE_COUNT) { return; }
  relaxTile(workgroupIndex, localInvocationIndex);`}:x[u-1];return n(e,{id:r,operation:t.operation,variant:d.variant,bindings:[{name:`values`,view:t.values,type:`atomic<u32>`,access:`read_write`},{name:`auxiliary`,view:t.auxiliary,type:`f32`,access:`read`},{name:`settings`,view:t.settings,type:`f32`,access:`read`},...f?[]:[{name:`tileStamps`,view:i.tileStamps,type:`atomic<u32>`,access:`read_write`}],{name:`status`,view:o.status,type:`atomic<u32>`,access:`read_write`},s,...b],invocationCount:o.invocationCount,workgroupSize:256,guardIndex:!1,declarations:`${m}\n${h}`,body:d.body,condition:c,extraResources:l})}})),y}export{g as a,f as i,p as n,_ as r,l as t};