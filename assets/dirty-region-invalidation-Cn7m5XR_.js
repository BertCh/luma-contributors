import{n as e,t}from"./gpu-dirty-region-invalidation-Bi3SoEk5.js";import{n}from"./define-run-CmSjKmXo.js";import{M as r,N as i,V as a}from"./pointer-overlay-BrluZLp7.js";import{iu as o}from"./entry-preview-BpX85BBF.js";import{t as s}from"./bands-B1XJ904f.js";var c=96,l=64,u=8,d=Math.ceil(c/u)*Math.ceil(l/u),f=4;function p(e){let t=e%c,n=Math.floor(e/c);return[Math.max(0,t-f),Math.max(0,n-f),Math.min(c,t+f+1),Math.min(l,n+f+1)]}var m=`
fn clampedAddress(column: i32, row: i32) -> u32 {
  return u32(clamp(row, 0, i32(RASTER_HEIGHT) - 1)) * RASTER_WIDTH +
    u32(clamp(column, 0, i32(RASTER_WIDTH) - 1));
}`;function h(e){return`${m}
const FOCAL_RADIUS = ${e}i;
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  var sum = 0.0;
  for (var rowOffset = -FOCAL_RADIUS; rowOffset <= FOCAL_RADIUS; rowOffset++) {
    for (var columnOffset = -FOCAL_RADIUS; columnOffset <= FOCAL_RADIUS; columnOffset++) {
      let address = clampedAddress(i32(column) + columnOffset, i32(row) + rowOffset);
      sum += sourceValues[sourceValuesOffset + address];
    }
  }
  let diameter = 2 * FOCAL_RADIUS + 1;
  meanValues[meanValuesOffset + cellIndex] = sum / f32(diameter * diameter);
}`}var g=`${m}
fn meanAt(column: i32, row: i32) -> f32 {
  return meanValues[meanValuesOffset + clampedAddress(column, row)];
}

fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let centerColumn = i32(column);
  let centerRow = i32(row);
  let northwest = meanAt(centerColumn - 1, centerRow - 1);
  let northeast = meanAt(centerColumn + 1, centerRow - 1);
  let southwest = meanAt(centerColumn - 1, centerRow + 1);
  let southeast = meanAt(centerColumn + 1, centerRow + 1);
  let west = meanAt(centerColumn - 1, centerRow);
  let east = meanAt(centerColumn + 1, centerRow);
  let north = meanAt(centerColumn, centerRow - 1);
  let south = meanAt(centerColumn, centerRow + 1);
  let eastDifference = (northeast + 2.0 * east + southeast) - (northwest + 2.0 * west + southwest);
  let southDifference = (southwest + 2.0 * south + southeast) - (northwest + 2.0 * north + northeast);
  slopeValues[slopeValuesOffset + cellIndex] = length(vec2<f32>(eastDifference, southDifference)) / 8.0;
}`,_=`
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let slope = slopeValues[slopeValuesOffset + cellIndex];
  selection[selectionOffset + cellIndex] = select(0u, 1u, slope > threshold[thresholdOffset]);
}`,v=n({parameters:o,rebuildOn:[`radius`],caption:`Move a raised patch on synthetic terrain. Orange marks slope above the threshold.`,createInputs:({world:e})=>{let t=[0,0,e.width,e.height],n=6144,r=new Float32Array(2*n);return{terrain:Float32Array.from({length:n},(e,n)=>{let i=n%c,o=Math.floor(n/c);return r.set(a(c,l,t,i,o),2*n),3*Math.sin(i*.1+Math.sin(o*.12))+2*Math.cos(o*.15+i*.05)+Math.sin((i-o)*.21)}),bounds:t,centers:i(r),cell:3120}},build(n,r,i){let a=r.terrain.length,o=n.allocate(`elevation`,`float32`,a),s=n.allocate(`mean`,`float32`,a),u=n.allocate(`slope`,`float32`,a),f=n.allocate(`selection`,`uint32`,a),m=n.allocate(`threshold`,`float32`,1),v=n.allocate(`edit-parameters`,`uint32`,5),y=[`mean`,`slope`,`threshold`].map(e=>({pixelBounds:n.allocate(`${e}-bounds`,`uint32`,4).view,tileMask:n.allocate(`${e}-tiles`,`uint32`,d).view,count:n.allocate(`${e}-tile-count`,`uint32`,1)})),b=Math.round(i.radius);n.graph.add(new t({width:c,height:l,parameters:v.view,stages:[{radius:b,source:h(b),bindings:[{name:`sourceValues`,view:o.view,kind:`raster`,access:`read`},{name:`meanValues`,view:s.view,kind:`raster`,access:`read_write`}]},{radius:1,source:g,bindings:[{name:`meanValues`,view:s.view,kind:`raster`,access:`read`},{name:`slopeValues`,view:u.view,kind:`raster`,access:`read_write`}]},{radius:0,source:_,bindings:[{name:`slopeValues`,view:u.view,kind:`raster`,access:`read`},{name:`threshold`,view:m.view,kind:`auxiliary`,access:`read`},{name:`selection`,view:f.view,kind:`raster`,access:`read_write`}]}],output:{stages:y.map(({pixelBounds:e,tileMask:t,count:n})=>({pixelBounds:e,tileMask:t,status:{count:n.view}})),status:{complete:n.allocate(`complete`,`uint32`,1).view,invalidCount:n.allocate(`invalid-count`,`uint32`,1).view}}}));let x=r.terrain.slice(),S=-1,C;return{outputs:{elevation:o,selection:f,tileCount:y[2].count},update(t){let n=p(r.cell),i=r.cell!==S,a=t.threshold!==C;if(i){x.set(r.terrain);for(let e=n[1];e<n[3];e++)for(let t=n[0];t<n[2];t++)x[e*c+t]+=5;o.write(x)}a&&m.write(Float32Array.of(t.threshold));let s=[0,0,0,0],u=0;if(S<0||a)s=[0,0,c,l],i||(u=2);else if(i){let e=p(S);s=[Math.min(e[0],n[0]),Math.min(e[1],n[1]),Math.max(e[2],n[2]),Math.max(e[3],n[3])]}v.write(e(s,u)),S=r.cell,C=t.threshold}}},interaction:{kind:`window`,hint:`move the patch`,rest:[48.5/c,32.5/l],resolve(e,{inputs:t,outputs:n,world:i,peek:a}){let o=r(t.centers,e.x,e.y,t.cell),s=o!==t.cell;t.cell=o;let[u,f,m,h]=p(o),g=a(n.tileCount)?.[0];return{rerun:s,glyphs:[{shape:`box`,minimum:[u/c*i.width,(1-h/l)*i.height],maximum:[m/c*i.width,(1-f/l)*i.height]}],readout:g===void 0||s?`Patch at ${o%c}, ${Math.floor(o/c)}`:`Threshold tiles ${g}/${d}`}}},draw:({outputs:e})=>[s({columns:c,rows:l},e.elevation,{context:!0,range:[-6,11],smoothing:!0}),s({columns:c,rows:l},e.selection,{range:[0,1],categories:[[0,0,0,0],[.98,.36,.08,.8]]})]});export{v as default};