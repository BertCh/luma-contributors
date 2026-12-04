import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./urban-landscape-recipe-validation-CPDAYeMt.js";import{a as r,u as i}from"./recipe-utils-DY_eMIKQ.js";import{l as a,p as o}from"./wgsl-common-BKrfDSni.js";import{_ as s,j as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./classify-viewpoints-CwRFC9Ax.js";import{a as u,i as d,n as f,r as p,t as m}from"./urban-ray-utils-vjeaA4bA.js";import{n as h}from"./define-run-CmSjKmXo.js";import{n as g,t as _}from"./kernel-C81WZCjN.js";import{a as v,r as y,t as b}from"./urban-D7A1ccno.js";import{Zf as x}from"./entry-preview-BpX85BBF.js";var S=4096,C=65536,w=.01;function T(t,n,r,i){s(t,`rayCount`,n,3,C),e(t,Number.isSafeInteger(r)&&r>0&&r<=16777216,`segments must have between 1 and ${m} rows`),e(t,i===`uniform`||i===`vertices`,`sampling must be 'uniform' or 'vertices'`);let a=n+(i===`vertices`?6*r:0);return e(t,i!==`vertices`||a<=4096,`rayCount plus 6 rays per obstacle segment must be at most ${S} when sampling is 'vertices'`),a}function E(s,m){let h=m.id??`isovists`;e(h,m.obstacleIndex===void 0||[`auto`,`brute-force`,`bvh`].includes(m.obstacleIndex),`obstacleIndex must be auto or brute-force or bvh; received ${String(m.obstacleIndex)}`),c(m.positions,[`float32x2`],`${h} positions`),c(m.segments,[`float32x4`],`${h} segments`);let g=m.maximumDistance,_=m.sampling===`vertices`,v=m.rayCount,y=m.angularEpsilon??1e-5,b=T(h,v,m.segments.length,m.sampling??`uniform`),x=m.tolerance??1e-6,S=m.positions.length,C=m.segments.length;e(h,Number.isFinite(y)&&y>0&&y<w,`angularEpsilon must be a finite number in (0, ${w})`),e(h,S>0,`positions must have at least 1 row`),e(h,Number.isFinite(g)&&g>0,`maximumDistance must be a positive finite number`),e(h,Number.isFinite(x)&&x>0,`tolerance must be a positive finite number`);let E=m.output,D=n(h,{output:E},[`endpoints`,`distances`,`segments`,`validity`,`localMeasures`,`angles`,`viewpointClassifications`]),O=S*b,k={positions:m.positions,segments:m.segments};t(s,h,k,{endpoints:{view:D?.endpoints,format:`float32x2`,length:O},distances:{view:D?.distances,format:`float32`,length:O},segments:{view:D?.segments,format:`uint32`,length:O},validity:{view:D?.validity,format:`uint32`,length:O},localMeasures:{view:D?.localMeasures,format:`float32x4`,length:S},angles:{view:D?.angles,format:`float32`,length:O},viewpointClassifications:{view:D?.viewpointClassifications,format:`uint32`,length:S}},[{reads:k,writes:{viewpointClassifications:D?.viewpointClassifications}},{reads:k,writes:{angles:D?.angles}},{reads:{...k,angles:D?.angles},writes:{distances:D?.distances,segments:D?.segments}},{reads:{positions:m.positions,angles:D?.angles,viewpointClassifications:D?.viewpointClassifications},writes:{endpoints:D?.endpoints,distances:D?.distances,segments:D?.segments,validity:D?.validity}},{reads:{angles:D?.angles,distances:D?.distances,validity:D?.validity},writes:{localMeasures:D?.localMeasures}}]);let A=i(s,`${h}-angles`,`float32`,O,D?.angles),j=i(s,`${h}-endpoints`,`float32x2`,O,D?.endpoints),M=i(s,`${h}-distances`,`float32`,O,D?.distances),N=i(s,`${h}-segments`,`uint32`,O,D?.segments),P=i(s,`${h}-validity`,`uint32`,O,D?.validity),F=i(s,`${h}-measures`,`float32x4`,S,D?.localMeasures),I=i(s,`${h}-viewpoint-classifications`,`uint32`,S,D?.viewpointClassifications),L=u(m.obstacleIndex,C)===`bvh`?f(s,{id:`${h}-obstacles`,operation:h,segments:m.segments,tolerance:x}):void 0,R=l(s,{id:h,positions:m.positions,segments:m.segments,tolerance:x,obstacleBVH:L,region:m.region,output:I});return s.add(r(s,{id:`${h}-angular-events`,operation:h,invocationCount:S,workgroupSize:2,bindings:[{name:`positions`,view:m.positions,type:`f32`,access:`read`},{name:`segments`,view:m.segments,type:`f32`,access:`read`},{name:`angles`,view:A,type:`f32`,access:`read_write`}],declarations:a,body:_?`let origin=vec2<f32>(positions[positionsOffset+2u*index],positions[positionsOffset+2u*index+1u]);
for(var ray=0u;ray<${v}u;ray++){
  angles[anglesOffset+index*${b}u+ray]=6.283185307179586*f32(ray)/${v}.0;
}
for(var endpoint=0u;endpoint<${m.segments.length*2}u;endpoint++){
  let point=vec2<f32>(segments[segmentsOffset+2u*endpoint],segments[segmentsOffset+2u*endpoint+1u])-origin;
  // The second argument is a coordinate difference, which can be -0.0 (contract section 11).
  let center=guardedAtan2(point.y,point.x);
  for(var side=0u;side<3u;side++){
    var angle=center+(f32(side)-1.0)*${y};
    angle=angle-floor(angle/6.283185307179586)*6.283185307179586;
    angles[anglesOffset+index*${b}u+${v}u+3u*endpoint+side]=angle;
  }
}
for(var position=1u;position<${b}u;position++){
  let value=angles[anglesOffset+index*${b}u+position];
  var insertion=position;
  loop{
    if(insertion==0u||angles[anglesOffset+index*${b}u+insertion-1u]<=value){break;}
    angles[anglesOffset+index*${b}u+insertion]=angles[anglesOffset+index*${b}u+insertion-1u];
    insertion--;
  }
  angles[anglesOffset+index*${b}u+insertion]=value;
}`:`for(var ray=0u;ray<${b}u;ray++){
  angles[anglesOffset+index*${b}u+ray]=6.283185307179586*f32(ray)/${b}.0;
}`})),s.add(r(s,{id:`${h}-cast`,operation:h,invocationCount:O,declarations:d(C,x,L),bindings:[{name:`angles`,view:A,type:`f32`,access:`read`},{name:`positions`,view:m.positions,type:`f32`,access:`read`},{name:`segments`,view:m.segments,type:`f32`,access:`read`},...L?p(L):[],{name:`distances`,view:M,type:`f32`,access:`read_write`},{name:`hits`,view:N,type:`u32`,access:`read_write`}],body:`let viewpoint=index/${b}u;
let angle=angles[anglesOffset+index];
let direction=vec2<f32>(cos(angle),sin(angle));
let origin=vec2<f32>(positions[positionsOffset+2u*viewpoint],positions[positionsOffset+2u*viewpoint+1u]);
let hit=castRay(origin,direction,${g});
distances[distancesOffset+index]=hit.x;
hits[hitsOffset+index]=select(0xffffffffu,u32(max(hit.y,0.0)),hit.y>=0.0);`})),s.add(r(s,{id:`${h}-cast-validity`,operation:h,invocationCount:O,declarations:o,bindings:[{name:`classifications`,view:R,type:`u32`,access:`read`},{name:`angles`,view:A,type:`f32`,access:`read`},{name:`positions`,view:m.positions,type:`f32`,access:`read`},{name:`endpoints`,view:j,type:`f32`,access:`read_write`},{name:`distances`,view:M,type:`f32`,access:`read_write`},{name:`hits`,view:N,type:`u32`,access:`read_write`},{name:`validity`,view:P,type:`u32`,access:`read_write`}],body:`let viewpoint=index/${b}u;
let angle=angles[anglesOffset+index];
let direction=vec2<f32>(cos(angle),sin(angle));
let origin=vec2<f32>(positions[positionsOffset+2u*viewpoint],positions[positionsOffset+2u*viewpoint+1u]);
let distanceValue=distances[distancesOffset+index];
let hitRow=hits[hitsOffset+index];
let valid=classifications[classificationsOffset+viewpoint]==0u&&isFiniteValue(origin.x)&&isFiniteValue(origin.y)&&distanceValue>${x};
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
let endpoint=origin+direction*distanceValue;
endpoints[endpointsOffset+2u*index]=select(missing,endpoint.x,valid);
endpoints[endpointsOffset+2u*index+1u]=select(missing,endpoint.y,valid);
distances[distancesOffset+index]=select(missing,distanceValue,valid);
hits[hitsOffset+index]=select(0xffffffffu,hitRow,hitRow!=0xffffffffu&&valid);
validity[validityOffset+index]=u32(valid);`})),s.add(r(s,{id:`${h}-measures`,operation:h,invocationCount:S,bindings:[{name:`angles`,view:A,type:`f32`,access:`read`},{name:`distances`,view:M,type:`f32`,access:`read`},{name:`validity`,view:P,type:`u32`,access:`read`},{name:`output`,view:F,type:`f32`,access:`read_write`}],body:`var area=0.0;
var perimeter=0.0;
var maximum=0.0;
var valid=true;
for(var ray=0u;ray<${b}u;ray++){
  let first=index*${b}u+ray;
  let second=index*${b}u+(ray+1u)%${b}u;
  valid=valid&&validity[validityOffset+first]!=0u;
  let firstAngle=angles[anglesOffset+first];
  let secondAngle=angles[anglesOffset+second];
  let firstDistance=distances[distancesOffset+first];
  let start=vec2<f32>(cos(firstAngle),sin(firstAngle))*firstDistance;
  let end=vec2<f32>(cos(secondAngle),sin(secondAngle))*distances[distancesOffset+second];
  area+=0.5*(start.x*end.y-start.y*end.x);
  perimeter+=distance(start,end);
  maximum=max(maximum,firstDistance);
}
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
output[outputOffset+4u*index]=select(missing,area,valid);
output[outputOffset+4u*index+1u]=select(missing,perimeter,valid);
output[outputOffset+4u*index+2u]=select(missing,maximum,valid);
output[outputOffset+4u*index+3u]=f32(valid);`})),{outputs:{endpoints:j,distances:M,segments:N,validity:P,localMeasures:F,angles:A,viewpointClassifications:R},provenance:{positions:m.positions,obstacles:m.segments,rayCount:b,baseRayCount:v,maximumDistance:g,angularSpacing:2*Math.PI/v,sampling:m.sampling??`uniform`,angularEpsilon:y,tolerance:x,obstacleIndex:L?`bvh`:`brute-force`}}}var D=2,O=h({parameters:x,caption:`Visible area from two viewpoints, one under the pointer: rays hit a wall at the first building wall.`,createInputs:({world:e})=>{let t=b(e,24),n=v(t,D);return{layout:t,viewpoints:n,initial:[n[0],n[1]]}},build(e,t,n){let r=y(t.layout,n.fill),i=n.rayCount,a=e.upload(`viewpoints`,`float32x2`,t.viewpoints),o=e.upload(`walls`,`float32x4`,r.segments),s=E(e.graph,{positions:a.view,segments:o.view,rayCount:i,maximumDistance:n.maximumDistance,sampling:`uniform`}),c=D*i,l=e.allocate(`ray-nodes`,`float32x2`,c);_(e,{id:`isovist-publish-pass`,invocationCount:c,bindings:[{name:`endpoints`,buffer:g(s.outputs.endpoints),access:`read`},{name:`nodes`,buffer:l,access:`read_write`}],body:`
  let point = endpoints[endpointsOffset + index];
  nodes[nodesOffset + index] = select(vec2f(-9.0), point, point.x == point.x && point.y == point.y);`});let u=e.upload(`ray-edges`,`uint32x2`,Uint32Array.from({length:c*2},(e,t)=>{let n=Math.floor(t/2),r=Math.floor(n/i),a=n%i;return r*i+(t%2==0?a:(a+1)%i)})),d=e.upload(`ray-owners`,`uint32`,Uint32Array.from({length:c},(e,t)=>Math.floor(t/i))),f=e.allocate(`rays`,`float32x4`,c);return _(e,{id:`isovist-ray-pass`,invocationCount:c,bindings:[{name:`viewpoints`,buffer:a,access:`read`},{name:`nodes`,buffer:l,access:`read`},{name:`rays`,buffer:f,access:`read_write`}],body:`
  let end = nodes[nodesOffset + index];
  rays[raysOffset + index] = select(vec4f(-9.0), vec4f(viewpoints[viewpointsOffset + index / ${i}u], end), end.x > -8.0);`}),{outputs:{walls:e.upload(`wall-segments`,`float32x4`,r.segments),nodes:l,edges:u,owners:d,rays:f,positions:a},update:()=>a.write(t.viewpoints)}},rebuildOn:[`maximumDistance`,`rayCount`,`fill`],interaction:{kind:`place`,hint:`move the viewpoint`,rest:({inputs:e,toUnit:t})=>t(e.initial),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){t.viewpoints[0]=e.x,t.viewpoints[1]=e.y;let a=i(n.nodes),o=0;if(a)for(let t=0;t<r.rayCount;t++){let n=Math.hypot(a[t*2]-e.x,a[t*2+1]-e.y);a[t*2]>-8&&n<r.maximumDistance-.001&&o++}return{rerun:!0,glyphs:[{shape:`ring`,at:[e.x,e.y],radius:r.maximumDistance,dashed:!0},{shape:`crosshair`,at:[e.x,e.y]}],readout:`maximumDistance ${r.maximumDistance.toFixed(2)}${a?` · ${o} of ${r.rayCount} rays stop`:``}`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.walls,radius:2.5},{layer:`segments`,nodes:e.nodes,edges:e.edges,values:e.owners,radius:2},{layer:`lines`,segments:e.rays,alpha:.2,radius:.8},{layer:`dots`,positions:e.positions,values:void 0,radius:6,color:[1,1,1,1]}]});export{O as default};