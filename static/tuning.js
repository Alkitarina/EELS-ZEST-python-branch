'use strict';

let pendingStrategy;
let catalogLoaded = false;

function renderTuning(job) {
  $('resume-fit').hidden = !(job.save_resume && ['interrupted','cancelled','failed'].includes(job.status));
  const report = job.tuning_report;
  $('tune-outcome').textContent = report
    ? `训练 MAE ${fmt(report.baseline_mae_K,2)} → ${fmt(report.best_mae_K,2)} K · 留出 MAE ${report.heldout_mae_K == null ? '无有效汇总' : fmt(report.heldout_mae_K,2)+' K'} · ${report.candidates} 次评估`
    : '';
  $('tune-diagnostics').disabled = !report;
  if($('tune-plot').dataset.jobId !== job.id) {
    $('tune-plot').replaceChildren(); $('download-tuning').hidden=true;
    $('tune-plot').dataset.jobId = job.id;
  }
  $('tune-use-job').disabled = !(job.kind === 'tune' && job.status === 'completed');
}

async function loadTuneCatalog() {
  const catalog = await api('/api/tuning/catalog', settings());
  const host = $('tune-parameters');
  const selected = new Set([...host.querySelectorAll('input:checked')].map(i=>i.value));
  host.replaceChildren();
  for (const p of catalog) {
    const label = document.createElement('label');
    label.className = 'check-row';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.value = p.name;
    input.disabled = !!p.inactive;
    input.checked = !input.disabled && (catalogLoaded ? selected.has(p.name) : true);
    const span = document.createElement('span');
    span.textContent = p.name;
    const hint = document.createElement('small');
    hint.textContent = `${p.group} · ${p.value} [${p.lower}, ${p.upper}]` + (p.inactive ? ' · 依赖 '+p.inactive : '');
    span.append(hint);
    label.append(input,span);
    host.append(label);
  }
  catalogLoaded = true;
  filterParameters();
}

function filterParameters() {
  const query = $('tune-filter').value.trim().toLowerCase();
  for (const row of $('tune-parameters').children)
    row.hidden = !row.textContent.toLowerCase().includes(query);
}

function previewStrategy(obj) {
  const config = {...obj.settings};
  delete config.run_stage2;
  delete config.initial_theta;
  delete config.stage1_hierarchy_context;
  pendingStrategy = config;
  $('strategy-status').textContent = '待应用策略 · '+Object.keys(config).length+' 个设置。';
  $('strategy-apply').disabled = false;
}

function applyStrategy() {
  if(!pendingStrategy) return;
  const s = pendingStrategy;
  const grid = s.stage2_T_grid;
  if(grid?.length>=3) {
    $('temp-min').value = grid[0];
    $('temp-max').value = grid.at(-1);
    $('temp-step').value = grid[1]-grid[0];
  }
  if(s.crop_range?.every(v=>v!=null && Number.isFinite(v))) {
    $('crop-min').value=s.crop_range[0];
    $('crop-max').value=s.crop_range[1];
  }
  if(s.zlp_model_type) $('model-type').value=s.zlp_model_type.includes('voigt')?'pvoigt':'pearson';
  if(s.stage1_speed_profile) $('profile').value=s.stage1_speed_profile==='v20_fast'?'v20_fast':'full';
  for(const [key,id] of [['datacube_checkpoint_enabled','save-resume'],['datacube_use_warm_start','pixel-warm'],['stage1_hierarchical_enabled','hierarchy'],['datacube_stage1_auto_sparse_pm_enabled','calibration']])
    if(key in s) $(id).checked=!!s[key];
  // The exact imported values (including nonuniform grids) survive rendering.
  // The JSON editor exposes the other scientific parameters for further edits.
  $('advanced-json').value='{}';
  const represented = formSettings();
  $('advanced-json').value = JSON.stringify(Object.fromEntries(Object.entries(s).filter(([k])=>!(k in represented))),null,2);
  S.strategyForm = formSettings();
  S.strategy = s;
  pendingStrategy = null;
  $('strategy-apply').disabled = true;
  $('strategy-status').textContent='已应用到两个阶段。新任务按当前策略拟合。';
}

function renderTuningDevice() {
  const device = $('tune-device');
  const gpuAvailable = S.config?.tuning_devices?.includes('gpu');
  device.options[1].disabled = !gpuAvailable;
  if (!gpuAvailable) device.value = 'cpu';
  $('tune-workers-label').hidden = device.value === 'gpu';
}

async function startTuning() {
  if(!S.dataset) throw new Error('请先导入参考谱或选择数据集');
  if(!catalogLoaded) await loadTuneCatalog();
  const parameters = [...$('tune-parameters').querySelectorAll('input:checked:not(:disabled)')].map(i=>i.value);
  const device = $('tune-device').value;
  const req={dataset_id:S.dataset.id, device, parameters, settings:settings(),
    algorithm:$('tune-algorithm').value,known_T_K:Number($('known-t').value),
    training_points:Number($('tune-train').value),heldout_points:Number($('tune-heldout').value),
    workers:device==='gpu'?1:Number($('tune-workers').value),seed:Number($('tune-seed').value),
    residual_ratio:Number($('tune-ratio').value),max_evaluations:Number($('tune-budget').value)};
  if($('scope').value==='roi') req.roi=['roi-y0','roi-x0','roi-y1','roi-x1'].map(id=>Number($(id).value)-1);
  busy(true);
  try {
    const job=await api('/api/tune',req);
    S.job=job; S.running=job.id; renderJob(job); await refreshJobs(); step('progress-card');
  } finally { busy(false); }
}

function attachTuner() {
  $('tune-device').onchange=renderTuningDevice;
  let inventory=[];
  function drawInventory(){
    const host=$('inventory-rows');host.replaceChildren();
    const query=$('inventory-filter').value.trim().toLowerCase();
    for(const p of inventory.filter(row=>[row.name,row.kind,row.group].join(' ').toLowerCase().includes(query))){
      const row=document.createElement('details'),label=document.createElement('summary'),value=document.createElement('code'),tip=document.createElement('p');
      label.textContent=p.name+' · '+p.kind;value.textContent=JSON.stringify(p.value);tip.textContent=[p.group,p.reason,p.advice].filter(Boolean).join(' · ');
      row.append(label,value,tip);host.append(row);
    }
  }
  $('inventory-open').onclick=()=>action(async()=>{inventory=await api('/api/tuning/inventory',settings());drawInventory();});
  $('inventory-filter').oninput=drawInventory;
  $('resume-fit').onclick=()=>action(async()=>{
    const job = await api('/api/jobs/'+S.job.id+'/resume',{});
    S.job=job; S.running=job.id; renderJob(job); busy(false); await refreshJobs();
  });
  $('tune-diagnostics').onclick=()=>action(async()=>{
    const uid=S.job?.id;
    if(!uid) return;
    const snapshots=await api('/api/jobs/'+uid+'/tuning-diagnostics');
    if(S.job?.id!==uid) return;
    const styles=[['baseline','基线','#5275ab'],['best','最优','#a74855']];
    const host=$('tune-plot'); host.replaceChildren(); $('download-tuning').hidden=true;
    const drawing=[];
    for(const [key,title] of [['raw_valley','温度 / K · 原始代价'],['zlp_only','能量 / meV · 零损峰'],['residual','能量 / meV · 残差'],['stage1_weights','能量 / meV · Stage 1 权重']]){
      const pane=document.createElement('div'); host.append(pane);
      const traces=styles.map(([id,name,color])=>{
        const item=snapshots[id], valley=key==='raw_valley';
        return {name,x:valley?item.raw_valley.T_grid:item.ene_corrected,
          y:valley?item.raw_valley.cost_raw:item[key],mode:'lines',line:{color}};
      });
      drawing.push(Plotly.react(pane,traces,{height:205,margin:{l:46,r:10,t:22,b:36},xaxis:{title:{text:title}},
        legend:{orientation:'h'},paper_bgcolor:'transparent'},chartConfig));
    }
    await Promise.all(drawing);
    if(S.job?.id===uid && host.children.length) $('download-tuning').hidden=false;
  });
  $('download-tuning').onclick=()=>action(()=>downloadPlotPng($('tune-plot').children,'EELS-ZEST-'+S.job.id+'-tuning'));
  $('tune-run').onclick=()=>action(startTuning);
  $('tune-load').onclick=()=>action(loadTuneCatalog);
  $('tune-filter').oninput=filterParameters;
  $('tune-use-job').onclick=()=>action(async()=>{
    if(S.job?.kind!=='tune') throw new Error('请选择已完成的参考调参任务');
    previewStrategy(await api('/api/jobs/'+S.job.id+'/strategy'));
  });
  $('strategy-file').onchange=()=>action(async()=>{
    const file=$('strategy-file').files[0];
    if(!file) return;
    const form=new FormData(); form.append('file',file);
    previewStrategy(await requestJSON('/api/tuning/import',{method:'POST',body:form}));
    $('strategy-file').value='';
  });
  $('strategy-apply').onclick=()=>action(applyStrategy);
}
