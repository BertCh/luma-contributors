import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as t}from"./scene-B2czsKer.js";var n=`bitcast<f32>(0x7fc00000u | (index & 0u))`;function r(t,n){t.graph.add({getCommandNodes:t=>[e(t,{id:n.id,operation:`SplatRunDisplay`,invocationCount:n.count,bindings:Object.entries(n.bindings).map(([e,t])=>({name:e,view:t.buffer.view,type:t.type,access:t.access})),declarations:n.declarations,body:n.body})]})}function i(e,t,i,o,s={}){let c=e.allocate(t,`float32`,i.length),l=i.format===`uint32`?`f32(values[valuesOffset + index])`:`values[valuesOffset + index]`;return r(e,{id:`${t}-mask`,count:i.length,bindings:{values:{buffer:i,type:i.format===`uint32`?`u32`:`f32`,access:`read`},validity:{buffer:o,type:`u32`,access:`read`},display:{buffer:c,type:`f32`,access:`read_write`}},body:`var value = ${n};
if (validity[validityOffset + index] != 0u) {
  value = ${l} * ${a(s.scale??1)} + ${a(s.offset??0)};
}
display[displayOffset + index] = value;`}),c}function a(e){if(!Number.isFinite(e))throw Error(`splat run display: nonfinite constant`);let t=String(e);return/[.e]/.test(t)?t:`${t}.0`}function o(e,i,o,s,c){let l=e.allocate(`${i}-positions`,`float32x2`,s.length),u=e.allocate(`${i}-elevations`,`float32`,s.length),d=t(o);return r(e,{id:`${i}-map`,count:s.length,bindings:{points:{buffer:s,type:`f32`,access:`read`},...c?{validity:{buffer:c,type:`u32`,access:`read`}}:{},positions:{buffer:l,type:`f32`,access:`read_write`},elevations:{buffer:u,type:`f32`,access:`read_write`}},body:`let point = vec3f(points[pointsOffset + index * 3u], points[pointsOffset + index * 3u + 1u], points[pointsOffset + index * 3u + 2u]);
var usable = all(abs(point) < vec3f(1.0e20));
${c?`usable = usable && validity[validityOffset + index] != 0u;`:``}
var place = vec2f(${n});
var elevation = ${n};
if (usable) {
  place = (point.xy + vec2f(${a(o.extent.halfEast)}, ${a(o.extent.halfNorth)})) / ${a(d)};
  elevation = point.z;
}
positions[positionsOffset + index * 2u] = place.x;
positions[positionsOffset + index * 2u + 1u] = place.y;
elevations[elevationsOffset + index] = elevation;`}),{positions:l,elevations:u}}function s(e,t,i,o,s,c,l){let u=e.allocate(`${t}-positions`,`float32x2`,i.length),d=e.allocate(`${t}-depths`,`float32`,i.length);return r(e,{id:`${t}-view`,count:i.length,bindings:{points:{buffer:i,type:`f32`,access:`read`},camera:{buffer:o,type:`f32`,access:`read`},...l?{validity:{buffer:l,type:`u32`,access:`read`}}:{},positions:{buffer:u,type:`f32`,access:`read_write`},depths:{buffer:d,type:`f32`,access:`read_write`}},body:`let point = vec3f(points[pointsOffset + index * 3u], points[pointsOffset + index * 3u + 1u], points[pointsOffset + index * 3u + 2u]);
var usable = all(abs(point) < vec3f(1.0e20));
${l?`usable = usable && validity[validityOffset + index] != 0u;`:``}
// Column-major view matrix in words 0 to 15: camera = R * point + t.
let view = vec3f(
  camera[cameraOffset] * point.x + camera[cameraOffset + 4u] * point.y + camera[cameraOffset + 8u] * point.z + camera[cameraOffset + 12u],
  camera[cameraOffset + 1u] * point.x + camera[cameraOffset + 5u] * point.y + camera[cameraOffset + 9u] * point.z + camera[cameraOffset + 13u],
  camera[cameraOffset + 2u] * point.x + camera[cameraOffset + 6u] * point.y + camera[cameraOffset + 10u] * point.z + camera[cameraOffset + 14u]
);
var place = vec2f(${n});
var depth = ${n};
if (usable && view.z > 0.0) {
  let pixel = vec2f(
    camera[cameraOffset + 16u] * view.x / view.z + camera[cameraOffset + 18u],
    camera[cameraOffset + 17u] * view.y / view.z + camera[cameraOffset + 19u]
  );
  if (pixel.x >= 0.0 && pixel.y >= 0.0 && pixel.x <= ${a(s.width)} && pixel.y <= ${a(s.height)}) {
    place = vec2f(pixel.x / ${a(s.width)} * ${a(c.width)}, (1.0 - pixel.y / ${a(s.height)}) * ${a(c.height)});
    depth = view.z;
  }
}
positions[positionsOffset + index * 2u] = place.x;
positions[positionsOffset + index * 2u + 1u] = place.y;
depths[depthsOffset + index] = depth;`}),{positions:u,depths:d}}function c(e,t,n,r){let i=Math.max(0,Math.min(e.width-1,Math.floor(n/t.width*e.width))),a=Math.max(0,Math.min(e.height-1,Math.floor((1-r/t.height)*e.height)));return{column:i,row:a,index:a*e.width+i}}function l(e,t,n,r){if(e.kind!==`perspective`)return null;let i=e.viewMatrix,a=[0,1,2].map(e=>i[e]*r[0]+i[4+e]*r[1]+i[8+e]*r[2]+i[12+e]);if(a[2]<=0)return null;let o=e.focalLength[0]*a[0]/a[2]+e.principalPoint[0],s=e.focalLength[1]*a[1]/a[2]+e.principalPoint[1];return[o/t.width*n.width,(1-s/t.height)*n.height]}function u(e,t,n,r){return[(n+.5)/e.width*t.width,(1-(r+.5)/e.height)*t.height]}export{s as a,c,i,l,r as n,a as o,o as r,u as s,n as t};