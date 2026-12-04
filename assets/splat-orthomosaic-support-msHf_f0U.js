import{E as e,M as t,N as n}from"./pointer-overlay-BrluZLp7.js";import{n as r,o as i,s as a}from"./display-DupAEhRQ.js";import{a as o,l as s,n as c,o as l}from"./graph-k_NDdRny.js";import{i as u}from"./scene-B2czsKer.js";var d=128;function f(e,r){let i=u(e),o=l(i,d),s=o.width*o.height,c=new Float32Array(2*s);for(let e=0;e<s;e++){let t=e%o.width,n=Math.floor(e/o.width);c.set(a(o,r,t,n),2*e)}let f=n(c),p=-1;return{data:i,grid:o,cellCount:s,probeCell(e,n){let i=t(f,e,n,p);p=i;let s=i%o.width,c=Math.floor(i/o.width);return{index:i,column:s,row:c,centre:a(o,r,s,c)}}}}function p(e,{data:t,grid:n}){let{scene:r}=s(e,t),i=c(e,{id:`frame`,scene:r,cameraKind:`orthographic`,width:n.width,height:n.height,tileSize:8,pairsPerRow:4}),a=o(t,n);return i.writeCamera(a),{scene:r,frame:i.port}}function m(t){return e(t).background.slice(0,3).map(e=>i(e**2.2)).join(`, `)}function h(e,t){let n=e.allocate(`mosaic-dark-display`,`float32x4`,t.length),i=e.allocate(`mosaic-light-display`,`float32x4`,t.length);return r(e,{id:`mosaic-display`,count:t.length,bindings:{colors:{buffer:t,type:`f32`,access:`read`},dark:{buffer:n,type:`f32`,access:`read_write`},light:{buffer:i,type:`f32`,access:`read_write`}},body:`let rowOffset = index * 4u;
let source = colorsOffset + rowOffset;
let opacity = colors[source + 3u];
let displayOpacity = select(0.0, 1.0, opacity > 0.0);
let darkBackground = vec3f(${m(`dark`)});
let lightBackground = vec3f(${m(`light`)});
for (var channel = 0u; channel < 3u; channel++) {
  let color = colors[source + channel];
  dark[darkOffset + rowOffset + channel] =
    displayOpacity * (color + (1.0 - opacity) * darkBackground[channel]);
  light[lightOffset + rowOffset + channel] =
    displayOpacity * (color + (1.0 - opacity) * lightBackground[channel]);
}
dark[darkOffset + rowOffset + 3u] = displayOpacity;
light[lightOffset + rowOffset + 3u] = displayOpacity;`}),{dark:n,light:i}}export{h as n,f as r,p as t};