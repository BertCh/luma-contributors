import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-grid-index-_DhdjU3a.js";import{t as n}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as r}from"./gpu-scan-DYqXBYCv.js";import{t as i}from"./gpu-sort-DJW-ayr2.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";var o=`
// Centre of a cell of an axis of size cells on the unit domain. The published getCoordinate
// truncates unit * f32(size), a correctly rounded product; division may be less exact, so a
// centre that rounds into a neighbor (only on axes of about a million cells) moves one float per
// attempt. Exact for axes up to 2^23 cells.
fn getGridCellUnitCoordinate(cell: u32, size: u32) -> f32 {
  var unit = (f32(cell) + 0.5) / f32(size);
  for (var attempt = 0u; attempt < 4u; attempt++) {
    let mapped = u32(floor(unit * f32(size)));
    if (mapped < cell) {
      unit = bitcast<f32>(bitcast<u32>(unit) + 1u);
    } else if (mapped > cell) {
      unit = bitcast<f32>(bitcast<u32>(unit) - 1u);
    }
  }
  return unit;
}

fn getGridUnitPosition(lattice: Lattice, x: f32, y: f32) -> vec2f {
  return vec2f(
    getGridCellUnitCoordinate(getCellColumn(lattice, x), COLUMNS),
    getGridCellUnitCoordinate(getCellRow(lattice, y), ROWS)
  );
}`;function s(o,s){let{id:c,rowCount:l}=s,u=`cellKeys`in s?s.cellCount:s.gridSize.reduce((e,t)=>e*t,1),d=e(o,`${c}-cell-offsets`,`uint32`,u+1),f=e(o,`${c}-sorted-rows`,`uint32`,l),p=e(o,`${c}-grid-count`,`uint32`,1),m=e(o,`${c}-grid-overflow`,`uint32`,1);if(`cellKeys`in s){let t=e(o,`${c}-cell-counts`,`uint32`,u),h=e(o,`${c}-sorted-keys`,`uint32`,l);return{nodes:[...new n({id:`${c}-cell-counts`,keys:s.cellKeys,output:t}).getCommandNodes(o),...new r({id:`${c}-cell-scan`,input:t,output:d,mode:`exclusive`}).getCommandNodes(o),a(o,{id:`${c}-cell-total`,operation:`PointNeighborGridIndex`,variant:`cell-total`,bindings:[{name:`counts`,view:t,type:`u32`,access:`read`},{name:`cellOffsets`,view:d,type:`u32`,access:`read_write`},{name:`gridCount`,view:p,type:`u32`,access:`read_write`},{name:`gridOverflow`,view:m,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LAST_CELL: u32 = ${u-1}u;`,body:`let count = cellOffsets[cellOffsetsOffset + LAST_CELL] + counts[countsOffset + LAST_CELL];
  cellOffsets[cellOffsetsOffset + LAST_CELL + 1u] = count;
  gridCount[gridCountOffset] = count;
  gridOverflow[gridOverflowOffset] = 0u;`}),...new i({id:s.indexId??`${c}-cell-sort`,keys:s.cellKeys,values:s.sourceRows,outputKeys:h,outputValues:f,keyBits:Math.max(1,Math.ceil(Math.log2(u+1)))}).getCommandNodes(o)],cellOffsets:d,sortedRows:f,gridCount:p,gridOverflow:m}}let{positions:h,gridSize:g}=s,_=s.bounds??(g.length===3?[0,0,0,1,1,1]:[0,0,1,1]);return{nodes:new t({id:s.indexId??`${c}-grid-index`,positions:h,gridSize:g,bounds:_,cellOffsets:d,objectIds:f,count:p,overflow:m}).getCommandNodes(o),cellOffsets:d,sortedRows:f,gridCount:p,gridOverflow:m}}export{s as n,o as t};