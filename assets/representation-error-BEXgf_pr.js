import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as t,t as n}from"./gpu-representation-error-report-BLaGGh1F.js";import{t as r}from"./raster-band-CkYV6eRc.js";import{t as i}from"./gpu-raster-grid-Czdi1kaA.js";import{n as a}from"./define-run-CmSjKmXo.js";import{a as o,c as s}from"./pointer-overlay-BrluZLp7.js";import{_c as c}from"./entry-preview-BpX85BBF.js";var l=63,u=37,d=8,f=Math.ceil(l/d),p=f*Math.ceil(u/d),m=2331,h=a({parameters:c,caption:`Tile brightness shows PSNR. Orange bars show the share of pairs over tolerance.`,createInputs(){let e=new Float32Array(m),t=new Float32Array(m),n=new Uint32Array(m),r=new Uint32Array(m);for(let i=0;i<m;i++){let a=i%l/62,o=Math.floor(i/l)/36,s=Math.exp(-28*(o-.35-.16*Math.sin(6*a))**2);e[i]=10+3*Math.sin(8*a+5*o)+6*s,t[i]=2*Math.round(e[i]/2)-4*s+2*a,n[i]=Number(Math.hypot(a-.18,o-.24)>.13),r[i]=Number(Math.hypot(a-.23,o-.28)>.13)}return{reference:e,reconstructed:t,referenceValidity:n,reconstructedValidity:r}},build(a,o){let s=i({width:l,height:u}),c=a.upload(`reference`,`float32`,o.reference),h=a.upload(`reconstructed`,`float32`,o.reconstructed),g=(e,t)=>({metrics:a.allocate(`${e}-metrics`,`float32x4`,t),counts:a.allocate(`${e}-counts`,`uint32x4`,t),diagnostics:a.allocate(`${e}-diagnostics`,`uint32x4`,t)}),_=g(`tiles`,p),v=g(`global`,1),y=a.allocate(`settings`,`float32`,2);a.graph.add(new n({grid:s,tileSize:d,reference:r(c.view,s,{id:`reference`,validity:a.upload(`reference-mask`,`uint32`,o.referenceValidity).view}),reconstructed:r(h.view,s,{id:`reconstructed`,validity:a.upload(`reconstructed-mask`,`uint32`,o.reconstructedValidity).view}),parameters:y.view,output:{tiles:{metrics:_.metrics.view,counts:_.counts.view,diagnostics:_.diagnostics.view},global:{metrics:v.metrics.view,counts:v.counts.view,diagnostics:v.diagnostics.view},status:{validity:a.allocate(`validity`,`uint32`,1).view,complete:a.allocate(`complete`,`uint32`,1).view,invalidCount:a.allocate(`invalid-count`,`uint32`,1).view}}}));let b=a.allocate(`tile-colors`,`float32x4`,m);return a.graph.add({getCommandNodes:t=>[e(t,{id:`draw-error-tiles`,operation:`RepresentationErrorDisplay`,invocationCount:m,bindings:[{name:`metrics`,view:_.metrics.view,type:`f32`,access:`read`},{name:`counts`,view:_.counts.view,type:`u32`,access:`read`},{name:`diagnostics`,view:_.diagnostics.view,type:`u32`,access:`read`},{name:`colors`,view:b.view,type:`f32`,access:`read_write`}],body:`
let column = index % ${l}u;
let row = index / ${l}u;
let tileColumn = column / ${d}u;
let tileRow = row / ${d}u;
let tile = 4u * (tileRow * ${f}u + tileColumn);
let localColumn = column % ${d}u;
let localRow = row % ${d}u;
let tileWidth = min(${d}u, ${l}u - tileColumn * ${d}u);
let tileHeight = min(${d}u, ${u}u - tileRow * ${d}u);
var color = vec4f(0.04, 0.05, 0.07, 1.0);
if (diagnostics[diagnosticsOffset + tile + 2u] != 0u && localRow != 0u && localColumn != 0u) {
  let psnr = metrics[metricsOffset + tile + 2u];
  let brightness = select(clamp(psnr / 42.0, 0.0, 1.0), 1.0, diagnostics[diagnosticsOffset + tile + 1u] != 0u);
  color = vec4f(mix(vec3f(0.018, 0.06, 0.17), vec3f(0.26, 0.92, 0.82), brightness), 1.0);
  if (localRow == tileHeight - 1u) {
    let fraction = f32(diagnostics[diagnosticsOffset + tile]) / f32(counts[countsOffset + tile]);
    let fill = clamp(fraction * f32(tileWidth - 1u) - f32(localColumn - 1u), 0.0, 1.0);
    color = vec4f(mix(color.rgb * 0.45, vec3f(1.0, 0.38, 0.055), fill), 1.0);
  }
}
let targetIndex = colorsOffset + 4u * index;
for (var component = 0u; component < 4u; component += 1u) {
  colors[targetIndex + component] = color[component];
}`})]}),{outputs:{reference:c,colors:b,globalMetrics:v.metrics,globalDiagnostics:v.diagnostics},update:({dataRange:e,tolerance:n})=>y.write(t({dataRange:e,tolerance:n}))}},interaction:o(c,{kind:`pad`,hint:`set error controls`,x:`tolerance`,y:`dataRange`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.globalMetrics),a=r(n.globalDiagnostics);return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:i&&a&&a[2]?`PSNR ${s(i[2],1)} dB · ${a[0]} over`:void 0}}}),draw:({outputs:e})=>[{layer:`raster`,values:e.reference,columns:l,rows:u,context:!0},{layer:`image`,colors:e.colors,columns:l,rows:u,smoothing:!1}]});export{h as default};