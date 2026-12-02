'use strict';
const el=id=>document.getElementById(id);
const num=id=>Number(el(id).value);
const val=id=>el(id).value;
const option=(value,label)=>new Option(label,value);
const setStatus=message=>{el('status').textContent=message;};
const state={datasets:[],jobs:[],stack:[],job:null,views:[],ticket:0};
const query=new URLSearchParams(location.search);
const bounds={center_lower:'峰心下限 / meV',center_upper:'峰心上限 / meV',width_lower:'FWHM 下限 / meV',width_upper:'FWHM 上限 / meV',eta_init:'η 初值',eta_lower:'η 下限',eta_upper:'η 上限'};
const rlNames={min_energy_meV:'最小绝对能量 / meV',max_energy_meV:'最大绝对能量 / meV',kernel_width_scale:'核宽缩放',edge_taper_meV:'边缘渐变 / meV',latent_smooth_sigma_meV:'平滑 σ / meV',floor_fraction:'强度下限比例',data_weight_floor:'数据权重下限',final_scale:'最终重标度（0 或 1）'};
function fields(container,labels,values,prefix){
  for(const [k,title] of Object.entries(labels)){
    const label=document.createElement('label'),input=document.createElement('input');
    input.id=prefix+k;input.value=values[prefix+k]??'';label.append(title,input);el(container).append(label);
  }
}
async function api(path,init){
  const response=await fetch(path,init),data=await response.json();
  if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail||data));
  return data;
}
const guard=fn=>async(...args)=>{try{await fn(...args);}catch(error){setStatus(error.message);}};
function showOptions(){
  const op=val('op');
  document.querySelectorAll('[data-ops]').forEach(node=>{node.hidden=!node.dataset.ops.split(' ').includes(op);});
  document.querySelectorAll('[data-cut]').forEach(node=>{node.hidden=node.dataset.cut!==val('cutoff');});
}
function roi(){return ['y0','x0','y1','x1'].map(id=>num(id)-1);}
function drawStack(){
  const list=el('stack-list');list.replaceChildren();
  state.stack.forEach((item,i)=>{
    const li=document.createElement('li'),name=document.createElement('input');
    name.value=item.name;name.onchange=()=>{item.name=name.value;};
    li.append(name,document.createTextNode(' '+item.roi.map(x=>x+1).join(', ')+' '));
    for(const [label,update] of [['↑',()=>{if(i>0)[state.stack[i-1],state.stack[i]]=[item,state.stack[i-1]];}],['↓',()=>{if(i+1<state.stack.length)[state.stack[i+1],state.stack[i]]=[item,state.stack[i+1]];}],['删除',()=>state.stack.splice(i,1)]]){
      const b=document.createElement('button');b.textContent=label;b.onclick=()=>{update();drawStack();};li.append(b);
    }
    list.append(li);
  });
}
function datasetChanged(){
  const d=state.datasets.find(d=>d.id===val('dataset'));
  const sources=state.jobs.filter(j=>j.dataset_id===d?.id&&j.kind==='fit'&&j.completed_pixels);
  el('source').replaceChildren(option('','无'),...sources.map(j=>option(j.id,j.id+' · '+(j.request.stage||''))));
  if(sources.length)el('source').value=sources.some(j=>j.id===query.get('job'))?query.get('job'):sources[0].id;
  const history=state.jobs.filter(j=>j.dataset_id===d?.id&&j.kind==='analysis');
  el('history').replaceChildren(option('','选择分析记录'),...history.map(j=>option(j.id,j.request.operation+' · '+j.id+' · '+j.status)));
  if(d){
    el('y0').value=el('x0').value=1;el('y1').value=d.shape[0];el('x1').value=d.shape[1];
    ['y0','y1','rl-y'].forEach(id=>el(id).max=d.shape[0]);['x0','x1','rl-x'].forEach(id=>el(id).max=d.shape[1]);
  }
  state.stack=[];drawStack();
}
async function refresh(selected){
  [state.datasets,state.jobs]=await Promise.all([api('/api/datasets'),api('/api/jobs')]);
  el('dataset').replaceChildren(...state.datasets.map(d=>option(d.id,d.name+' · '+d.shape.join(' × '))));
  if(state.datasets.some(d=>d.id===selected))el('dataset').value=selected;
  datasetChanged();
}
function numbers(id){
  const v=val(id).trim();if(!v)return undefined;
  const list=v.split(/[,，\s]+/).map(Number);
  if(list.some(x=>!Number.isFinite(x)))throw Error('参数须为有限数值');
  return list;
}
async function parameters(op){
  if(op==='fit_export')return {scope:val('export-scope')};
  if(op==='bin')return {bins:['by','bx','be'].map(num)};
  if(op==='stack')return {selections:state.stack};
  if(op==='sta')return {temperature:val('temperature'),kelvin:num('kelvin')};
  if(op==='transfer'){
    const cutoff=val('cutoff'),settings={stage:val('stage'),cutoff:cutoff==='manual'?num('cut-energy'):cutoff,tail:num('tail'),sigma:num('sigma'),floor:num('floor')};
    if(cutoff==='pdos'){const f=el('pdos').files[0];if(!f)throw Error('请选择 PDOS JSON');settings.pdos=JSON.parse(await f.text());}
    return settings;
  }
  if(op==='peak'){
    const settings={mode:val('peak-mode'),method:val('method'),centers:numbers('centers'),starts:num('starts'),robust:el('robust').checked};
    for(const k of Object.keys(bounds)){const v=numbers(k);if(v)settings[k]=v;}
    return settings;
  }
  if(op==='rl'){
    const rl_settings={rl_deconv_iterations:num('rl-iter')};
    for(const k of Object.keys(rlNames))rl_settings['rl_deconv_'+k]=num('rl_deconv_'+k);
    return {rl_settings};
  }
  if(op==='phonon')return {stage:val('stage'),grid:[num('grid-lo'),num('grid-hi')],step:num('grid-step'),decomposition:val('decomp'),k:num('k'),smooth_display:el('smooth-display').checked};
  return {};
}
function resetResult(){
  state.ticket++;state.job=null;state.views=[];el('charts').replaceChildren();
  for(const id of ['download','cancel','use-data','view-label','rl-pixel','image-actions'])el(id).hidden=true;
}
async function run(){
  const op=val('op'),dataset_id=val('dataset');if(!dataset_id)throw Error('请先导入数据集');
  const body={dataset_id,operation:op,source_job_id:val('source')||null,workers:num('workers'),roi:roi(),window:[num('lo'),num('hi')],options:await parameters(op)};
  const j=await api('/api/analysis',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  el('history').prepend(option(j.id,op+' · '+j.id));el('history').value=j.id;await follow(j.id);
}
async function follow(id){
  resetResult();if(!id)return;const ticket=state.ticket;state.job=id;
  for(;;){
    const j=await api('/api/jobs/'+id);if(ticket!==state.ticket)return;
    setStatus(j.message+' · '+j.done+' / '+j.total);
    if(!['queued','running'].includes(j.status)){
      el('cancel').hidden=true;if(!j.status.startsWith('completed'))return;
      el('download').hidden=!j.download_ready;el('download').href='/api/jobs/'+id+'/download';
      if(j.output_dataset_id){el('use-data').hidden=false;el('use-data').onclick=()=>localStorage.setItem('zest.parallel.dataset',j.output_dataset_id);}
      const meta=await api('/api/jobs/'+id+'/analysis');if(ticket!==state.ticket)return;
      el('rl-pixel').hidden=meta.operation!=='rl';const choices=new Map();
      meta.plots.forEach((p,i)=>{const group=p.group||(p.kind==='curve'?'谱线':p.name);if(!choices.has(group))choices.set(group,[]);choices.get(group).push(i);});
      state.views=[...choices.entries()];const menu=state.views.map(([name],i)=>option(i,name));
      if(meta.operation==='diagnostic'&&menu.length>1)menu.unshift(option('all','完整诊断图'));
      el('view').replaceChildren(...menu);el('view-label').hidden=!menu.length;
      if(menu.length)await render();return;
    }
    el('cancel').hidden=false;await new Promise(resolve=>setTimeout(resolve,750));
  }
}
function chart(name,traces,axes={}){
  const div=document.createElement('div');el('charts').append(div);
  return Plotly.newPlot(div,traces,{title:{text:name,font:{size:16}},margin:{t:42,l:65,b:60,r:30},height:350,autosize:true,
    xaxis:{title:{text:axes.x||''}},yaxis:{title:{text:axes.y||''}},legend:{orientation:'h'}},{responsive:true,displaylogo:false});
}
async function render(){
  const ticket=++state.ticket,id=state.job,view=val('view'),groups=view==='all'?state.views:[state.views[Number(view)]];
  el('charts').replaceChildren();el('image-actions').hidden=true;el('layer-export').hidden=true;
  el('native-choice').replaceChildren();
  for(const group of groups){
    if(!group)return;const [name,indices]=group;
    const parts=await Promise.all(indices.map(i=>api('/api/jobs/'+id+'/analysis?plot='+i)));if(ticket!==state.ticket)return;
    parts.forEach((p,j)=>el('native-choice').append(option(indices[j],p.name)));
    const traces=parts.map(p=>{
      const v=p.values;
      if(p.kind==='map')return {type:'heatmap',z:v.z,x:v.x||v.z[0].map((_,i)=>i+1),y:v.y||v.z.map((_,i)=>i+1),colorscale:'Viridis',hoverongaps:false};
      let y=v.y;
      if(el('normalized').checked&&p.y.startsWith('spectrum_')){let max=0;for(const n of y)if(Number.isFinite(n))max=Math.max(max,Math.abs(n));if(max)y=y.map(n=>n===null?null:n/max);}
      return {type:p.y==='loss_fraction'||p.y==='signed_PM'?'bar':'scatter',mode:'lines',name:p.name,x:v.x,y};
    });
    const p=parts[0],map=p.kind==='map';
    await chart(name,traces,{x:map?'X / 像素':p.x==='loss_terms'?'损失项':'能量 / meV',y:map?(p.y==='energy'?'能量 / meV':'Y / 像素'):name});
    if(ticket!==state.ticket)return;
    if(map){el('layer-export').hidden=false;el('layer-export').href='/api/jobs/'+id+'/layer?plot='+indices[0];el('layer-export').textContent='导出数值 TIFF';}
  }
  el('charts').dataset.exportView=view==='all'?'diagnostic':groups[0][0];
  const native=()=>{for(const [link,fmt] of [['fig-export','fig'],['tiff-export','tiff']])el(link).href='/api/jobs/'+id+'/figure?plot='+val('native-choice')+'&format='+fmt;};native();el('native-choice').onchange=native;
  for(const key of ['native-choice','fig-export','tiff-export']) el(key).hidden=false;
  el('image-actions').hidden=false;
}
async function rlPixel(){
  const ticket=++state.ticket, y=num('rl-y'), x=num('rl-x');
  el('image-actions').hidden=true;
  for(const key of ['native-choice','fig-export','tiff-export']) el(key).hidden=true;
  const d=await api('/api/jobs/'+state.job+'/rl?y='+(y-1)+'&x='+(x-1));
  if(ticket!==state.ticket)return;
  el('charts').replaceChildren();el('layer-export').hidden=true;
  for(const [name,axis,keys] of [['输入与重构','energy',['raw','reconstruction','residual']],['反卷积谱','energy',['latent']],['点扩散函数','lag',['psf']]]) {
    if(ticket!==state.ticket)return;
    await chart(name,keys.map(k=>({type:'scatter',mode:'lines',name:k,x:d[axis],y:d[k]})),{x:'能量 / meV',y:name});
  }
  if(ticket!==state.ticket)return;
  if(d.EM_meV)await chart('反卷积 Stokes / anti-Stokes 强度',[{type:'bar',x:d.EM_meV,y:d.latent_stokes,name:'Stokes'},{type:'bar',x:d.EM_meV.map(x=>-x),y:d.latent_antistokes,name:'anti-Stokes'}],{x:'能量 / meV',y:'反卷积强度'});
  if(ticket!==state.ticket)return;
  el('charts').dataset.exportView='RL-Y'+y+'-X'+x;
  if(d.latent_ratio_T_K)setStatus('反卷积峰对温度 '+d.latent_ratio_T_K.toFixed(2)+' K · R² '+d.latent_ratio_R2.toFixed(4)+' · '+d.latent_ratio_num_points+' 对');
  el('image-actions').hidden=false;
}
async function upload(node,result){
  const file=node.files[0];if(!file)return;setStatus('正在读取 '+file.name);
  const body=new FormData();body.append('file',file);const response=await api('/api/upload'+(result?'?result=true':''),{method:'POST',body});
  resetResult();await refresh(result?response.dataset.id:response.id);if(result){el('op').value='diagnostic';el('source').value=response.job.id;}showOptions();setStatus('已载入 '+file.name);node.value='';
}
el('dataset').onchange=()=>{resetResult();datasetChanged();setStatus('');};
el('op').onchange=()=>{const win={peak:[-20,120],phonon:[40,120]}[val('op')];if(win){el('lo').value=win[0];el('hi').value=win[1];}if(val('op')==='phonon')el('stage').value='stage2';showOptions();};el('cutoff').onchange=showOptions;
el('stack-add').onclick=()=>{state.stack.push({name:val('stack-name'),roi:roi()});el('stack-name').value='谱线 '+(state.stack.length+1);drawStack();};
el('stack-clear').onclick=()=>{state.stack=[];drawStack();};
el('run').onclick=guard(run);el('history').onchange=guard(()=>follow(val('history')));
el('view').onchange=guard(render);el('normalized').onchange=guard(()=>state.views.length&&render());
el('cancel').onclick=guard(()=>api('/api/jobs/'+state.job+'/cancel',{method:'POST'}));
el('rl-show').onclick=guard(rlPixel);el('input-file').onchange=guard(()=>upload(el('input-file'),false));el('result-file').onchange=guard(()=>upload(el('result-file'),true));
el('png').onclick=guard(()=>downloadPlotPng(el('charts').children,'EELS-ZEST-'+state.job+'-'+el('charts').dataset.exportView));
el('svg').onclick=guard(async()=>{for(const [i,plot] of [...el('charts').children].entries())await Plotly.downloadImage(plot,{format:'svg',filename:'EELS-ZEST-'+state.job+'-'+(i+1)});});
guard(async()=>{
  fields('bounds',bounds,{},'');const config=await api('/api/config');fields('rl-options',rlNames,config.defaults,'rl_deconv_');
  el('workers').value=config.parallel_workers;el('workers').max=config.max_parallel_workers;
  await refresh(query.get('dataset')||localStorage.getItem('zest.parallel.dataset'));showOptions();
  const pending=state.jobs.find(j=>j.kind==='analysis'&&j.dataset_id===val('dataset')&&['running','queued'].includes(j.status));
  if(pending){el('history').value=pending.id;await follow(pending.id);}
})();
