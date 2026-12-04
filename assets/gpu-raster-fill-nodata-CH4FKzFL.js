import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{_ as n,l as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as i}from"./status-MPS6789t.js";import{b as a,c as o,d as s,i as c,r as l}from"./raster-band-utils-CSuUYOxG.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as d}from"./raster-kernel-utils-DFXVd3el.js";import{p as f}from"./wgsl-common-BKrfDSni.js";import{a as p,i as m,o as h,r as g,s as _}from"./raster-expansion-utils-Cvwnu3CN.js";var v=256,y=class{id;props;constructor(t){t={...t,input:o(t.input)},this.id=t.id??`raster-fill-nodata`,this.props=t,a(this.id,t.input,t.grid),m(this.id,`input`,t.input),h(this.id,t,{"output.values":[`float32`],"output.validity":[`uint32`],"output.filled":[`uint32`],"output.status.invalidCount":[`uint32`]},[`output.status.invalidCount`]),e(this.id,t.method===void 0||[`nearest`,`inverse-distance`,`gdal-four-quadrant`].includes(t.method),`method must be 'nearest', 'inverse-distance' or 'gdal-four-quadrant'`),e(this.id,typeof t.output.status==`object`&&t.output.status!==null,`output.status is required (an object holding the optional invalidCount view, the count of cells left invalid)`);let r=_(this.id,t.grid,l(t.input),b(t.output));g(t.output.values,r,this.id,`output.values`),g(t.output.validity,r,this.id,`output.validity`),g(t.output.filled,r,this.id,`output.filled`),i(this.id,t.output.status),t.output.status.invalidCount&&g(t.output.status.invalidCount,1,this.id,`output.status.invalidCount`),n(this.id,`maximumDistance`,t.maximumDistance,1,v)}getCommandNodes(e){let n=this.props,i=n.grid.width*n.grid.height;t(e,this.id,[...l(n.input),...r(n.output)],{"canonical band planes":i*4});let{props:a,id:o}=this,{output:m,grid:h}=a,g=h.width*h.height;s(o,e,a.input,[]),p(o,e,[...l(a.input),...b(m)]);let _=c(e,o,a.input,h,!0);return[..._.nodes,u(e,{id:o,operation:`GPURasterFillNoData`,invocationCount:g,bindings:[{name:`source`,view:_.band.storage.values,type:`f32`,access:`read`},{name:`sourceValidity`,view:_.band.validity,type:`u32`,access:`read`},{name:`values`,view:m.values,type:`f32`,access:`read_write`},{name:`validity`,view:m.validity,type:`u32`,access:`read_write`},{name:`filled`,view:m.filled,type:`u32`,access:`read_write`}],declarations:f,body:`var result = source[sourceOffset + index];
var valid = sourceValidity[sourceValidityOffset + index] != 0u;
let originalValid = valid;
if (!valid) {
  var total = 0.0; var weight = 0.0; var nearestDistance = 3.402823e38;
  let column = i32(index % ${h.width}u); let row = i32(index / ${h.width}u);
  ${a.method===`gdal-four-quadrant`?x(h,a.maximumDistance):`  for (var rowOffset = -${a.maximumDistance}; rowOffset <= ${a.maximumDistance}; rowOffset++) {
    for (var columnOffset = -${a.maximumDistance}; columnOffset <= ${a.maximumDistance}; columnOffset++) {
      let squaredDistance = columnOffset * columnOffset + rowOffset * rowOffset;
      let sampleColumn = column + columnOffset; let sampleRow = row + rowOffset;
      if (squaredDistance == 0 || squaredDistance > ${a.maximumDistance*a.maximumDistance} || sampleColumn < 0 || sampleRow < 0 || sampleColumn >= ${h.width} || sampleRow >= ${h.height}) { continue; }
      let sampleIndex = u32(sampleRow) * ${h.width}u + u32(sampleColumn);
      if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { continue; }
      let distance = sqrt(f32(squaredDistance));
      ${a.method===`nearest`?`if (distance < nearestDistance) { nearestDistance = distance; total = source[sourceOffset + sampleIndex]; weight = 1.0; }`:`let contribution = 1.0 / distance; total += source[sourceOffset + sampleIndex] * contribution; weight += contribution;`}
    }
  }`}

  valid = weight > 0.0; result = total / max(weight, 1.0e-30);
}
valid = valid && isFiniteValue(result);
values[valuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), result, valid);
validity[validityOffset + index] = u32(valid);
filled[filledOffset + index] = u32(valid && !originalValid);`}),...m.status.invalidCount?d(e,{id:`${o}-unresolved`,operation:`GPURasterFillNoData`,values:m.validity,count:g,condition:`value == 0u`,output:m.status.invalidCount}):[]]}};function b(e){return[e.values,e.validity,e.filled,...e.status.invalidCount?[e.status.invalidCount]:[]]}function x(e,t){return`var quadrantDistances = array<i32, 4>(${(t+1)**2}, ${(t+1)**2}, ${(t+1)**2}, ${(t+1)**2});
  var quadrantValues: array<f32, 4>;
  for (var step = 0; step <= ${t}; step++) {
    for (var side = 0; side < 2; side++) {
      if (side == 1 && step == 0) { continue; }
      let sampleColumn = select(max(0, column - step), min(${e.width-1}, column + step), side == 1);
      for (var direction = 0; direction < 2; direction++) {
        let quadrant = u32(side * 2 + direction);
        for (var verticalOffset = direction; verticalOffset <= ${t}; verticalOffset++) {
          let sampleRow = select(row - verticalOffset, row + verticalOffset, direction == 1);
          if (sampleRow < 0 || sampleRow >= ${e.height}) { break; }
          let sampleIndex = u32(sampleRow) * ${e.width}u + u32(sampleColumn);
          if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u) { continue; }
          let horizontalOffset = sampleColumn - column;
          let squaredDistance = horizontalOffset * horizontalOffset + verticalOffset * verticalOffset;
          if (squaredDistance > 0 && squaredDistance < quadrantDistances[quadrant]) {
            quadrantDistances[quadrant] = squaredDistance;
            quadrantValues[quadrant] = source[sourceOffset + sampleIndex];
          }
          // Only the closest original donor in this column/direction can win.
          break;
        }
      }
    }
  }
  for (var quadrant = 0u; quadrant < 4u; quadrant++) {
    if (quadrantDistances[quadrant] <= ${t**2}) {
      let contribution = inverseSqrt(f32(quadrantDistances[quadrant]));
      total += quadrantValues[quadrant] * contribution;
      weight += contribution;
    }
  }`}export{y as t};