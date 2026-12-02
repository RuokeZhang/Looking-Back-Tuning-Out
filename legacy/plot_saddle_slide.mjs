import fs from 'node:fs/promises';
import sharp from 'sharp';
const dir='.', cases=JSON.parse(await fs.readFile('docking.json')).cases;
const c=cases.find(x=>x.separation===1.4), W=760,H=490, plot={l:68,r:740,t:28,b:421};
const minX=-1.58,maxX=1.58,minY=-.94,maxY=.94;
const X=x=>plot.l+(x-minX)/(maxX-minX)*(plot.r-plot.l);
const Y=y=>plot.b-(y-minY)/(maxY-minY)*(plot.b-plot.t);
const n=x=>x.toFixed(2);
let v=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}"><defs><clipPath id="p"><rect x="${plot.l}" y="${plot.t}" width="${plot.r-plot.l}" height="${plot.b-plot.t}"/></clipPath><marker id="red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="2.2" markerHeight="2.2" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#ae4426"/></marker><marker id="green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="2.7" markerHeight="2.7" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#006b60"/></marker></defs><rect fill="#f7f8f3" width="760" height="490"/><g clip-path="url(#p)">`];
const levels=[.11,.14,.17,.20,.22,c.original,.26,.28,.30,.32];
for(const lev of levels){for(const sign of [-1,1]){let d='',pen=false,prev=null;
for(let i=0;i<=1000;i++){
 const x=minX+(maxX-minX)*i/1000,raw=2*Math.log(.64*Math.cosh(c.separation*x)/lev)-x*x-c.separation*c.separation,y2=Math.abs(raw)<1e-10?0:raw;
 if(prev && (prev.y2<0)!==(y2<0)){
   const root=prev.x+(x-prev.x)*(-prev.y2)/(y2-prev.y2);
   d+=(pen?'L':'M')+n(X(root))+' '+n(Y(0));pen=y2>=0;
 }
 if(y2>=0){
   d+=(pen?'L':'M')+n(X(x))+' '+n(Y(sign*Math.sqrt(y2)));pen=true;
 }else{pen=false;}
 prev={x,y2};
}
v.push(`<path d="${d}" fill="none" stroke="${lev===c.original?'#758c8d':'#b2c2bd'}" stroke-width="${lev===c.original?2.5:1.6}"/>`);}}
for(const [x,level] of [[-1.32,.26],[-1.36,.30]]) {
  const y=Math.sqrt(2*Math.log(.64*Math.cosh(c.separation*x)/level)-x*x-c.separation*c.separation);
  v.push(`<text x="${X(x)}" y="${Y(y)+4}" font-family="Arial" font-size="17" fill="#465d64" text-anchor="middle" stroke="#f7f8f3" stroke-width="5" paint-order="stroke">J = ${level.toFixed(2)}</text>`);
}
const arrow=(x,y,clr,id)=>`<line x1="${X(0)}" y1="${Y(0)}" x2="${X(x)}" y2="${Y(y)}" stroke="${clr}" stroke-width="5" marker-end="url(#${id})"/>`;
for(const [x,y] of c.directions) v.push(arrow(c.radius*x,c.radius*y,'#ae4426','red'));
for(const i of [0,2]) v.push(arrow(c.radius*c.directions[i][0],0,'#006b60','green'));
v.push(`<circle cx="${X(0)}" cy="${Y(0)}" r="6" fill="#112d40" stroke="white" stroke-width="2"/></g><g fill="#44606d" font-family="Arial" font-size="19">`);
for(const x of [-1.5,-1,-.5,0,.5,1,1.5])v.push(`<text x="${X(x)}" y="445" text-anchor="middle">${x}</text>`);
for(const y of [-.8,-.4,0,.4,.8])v.push(`<text x="58" y="${Y(y)+6}" text-anchor="end">${y}</text>`);
v.push(`<rect x="${plot.l}" y="${plot.t}" width="${plot.r-plot.l}" height="${plot.b-plot.t}" fill="none" stroke="#9aaea9"/><text x="405" y="478" text-anchor="middle" font-size="22">Horizontal actor parameter</text><text transform="translate(18 224) rotate(-90)" text-anchor="middle" font-size="21">Vertical actor parameter</text></g></svg>`);
await sharp(Buffer.from(v.join('')),{density:150}).png().toFile(dir+'/docking_saddle.png');
