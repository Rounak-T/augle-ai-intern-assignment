const state = {
  images: [], categories: [], selected: null, file: null, objectUrl: null,
  bbox: null, drawing: false, start: null, inspection: null, offset: 0,
  latestBoxes: [], detectedBoxes: [], uploadToken: 0, pollTimer: null, totalImages: 0,
  sidebarHidden: false,
};
const $ = (id) => document.getElementById(id);
const api = async (url, options = {}) => {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
};
function toast(message, error = false) {
  const node = $('toast'); node.textContent = message; node.className = `toast show${error ? ' error' : ''}`;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => node.className = 'toast', 3000);
}
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
}
function timeLabel(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}
function updateClock() { $('clock').textContent = new Date().toLocaleTimeString([], {hour12:false}); }
function showBox(box, saved = false) {
  const image = $('inspect-image'), svg = $('box-layer');
  if (!image.naturalWidth || !box) return;
  const rect = image.getBoundingClientRect();
  const stageRect = $('image-stage').getBoundingClientRect();
  svg.style.left = `${rect.left-stageRect.left}px`; svg.style.top = `${rect.top-stageRect.top}px`;
  svg.style.width = `${rect.width}px`; svg.style.height = `${rect.height}px`;
  svg.setAttribute('viewBox', `0 0 ${image.naturalWidth} ${image.naturalHeight}`);
  svg.innerHTML = `<rect class="${saved?'saved-shape':'box-shape'}" x="${box[0]}" y="${box[1]}" width="${box[2]}" height="${box[3]}" rx="4"></rect>`;
  svg.removeAttribute('hidden');
  $('stage-coordinates').textContent = `X ${Math.round(box[0])} · Y ${Math.round(box[1])} · W ${Math.round(box[2])} · H ${Math.round(box[3])}`;
  $('selection-label').textContent = `${Math.round(box[2])} × ${Math.round(box[3])} px crop selected`;
  $('run-inspection').disabled = false; $('clear-box').disabled = false;
}
function clearBox() {
  state.bbox = null; state.annotation = null; $('box-layer').setAttribute('hidden', ''); $('box-layer').innerHTML = '';
  $('stage-coordinates').textContent = 'NO REGION SELECTED'; $('selection-label').textContent = 'No crop selected';
  $('run-inspection').disabled = true; $('clear-box').disabled = true;
}
function setImage(url, alt = 'Selected industrial image') {
  const img = $('inspect-image'); img.hidden = true; $('box-layer').setAttribute('hidden', '');
  img.onload = () => {
    img.hidden = false; $('stage-empty').hidden = true;
    if (state.bbox) showBox(state.bbox, Boolean(state.selected));
  };
  img.onerror = () => toast('Could not load this image file.', true);
  img.alt = alt; img.src = url;
}
function drawCatalogue() {
  const list = $('image-list');
  const frag = document.createDocumentFragment();
  for (const item of state.images.slice(state.offset - 60, state.offset)) {
    const card = document.createElement('button'); card.dataset.id = item.id; card.className = `image-card${state.selected?.id === item.id ? ' selected' : ''}`;
    card.innerHTML = `<img class="image-thumb" src="/api/images/${item.id}/file" alt="" loading="lazy"><span><b>${escapeHtml(item.file_name)}</b><small>${item.width} × ${item.height} · ${item.annotations.length} crop${item.annotations.length===1?'':'s'}</small></span>`;
    card.addEventListener('click', () => selectSample(item)); frag.append(card);
  }
  list.append(frag); $('image-count').textContent = `${state.totalImages || state.images.length}`;
  $('load-more').hidden = state.offset >= state.images.length;
}
async function loadImages(reset = false) {
  const offset = reset ? 0 : state.offset;
  const data = await api(`/api/images?limit=60&offset=${offset}`);
  if (reset) { state.images = []; state.offset = 0; $('image-list').innerHTML = ''; }
  state.totalImages = data.total;
  state.categories = data.categories;
  state.images.push(...data.items); state.offset += data.items.length;
  drawCatalogue(); populateCategories();
}
function populateCategories() {
  const select = $('correction-category'); const current = select.value;
  select.innerHTML = '<option value="">Choose verified category</option>' + state.categories.map(c => `<option value="${c.id}">${escapeHtml(c.name)}</option>`).join('');
  if (current) select.value = current;
}
function selectSample(item) {
  state.uploadToken += 1;
  state.selected = item; state.file = null;
  state.annotation = null; state.detectedBoxes = [];
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl); state.objectUrl = null;
  state.inspection = null; $('result-panel').hidden = true; $('source-tag').textContent = 'COCO DATASET SAMPLE';
  $('canvas-instruction').textContent = 'Showing annotated regions. Select a crop below to run the classifier.';
  $('image-list').querySelectorAll('.image-card').forEach(el => el.classList.toggle('selected', Number(el.dataset.id) === item.id));
  $('stage-empty').hidden = true; $('inspect-image').hidden = false;
  clearBox(); setImage(`/api/images/${item.id}/file`, item.file_name);
  if (!item.annotations.length) { $('canvas-instruction').textContent = 'This image has no object crop. Choose an annotated sample or upload and draw a crop.'; return; }
  state.latestBoxes = item.annotations;
  if (item.annotations.length === 1) chooseAnnotation(item.annotations[0]);
  else renderRegionChoices(item.annotations);
  updateFlow(0);
}
function renderRegionChoices(annotations) {
  const host = $('canvas-instruction');
  const renderButtons = () => {
    host.innerHTML = 'Choose a model-detected region: ' + annotations.map((ann, index) => `<button class="inline-region${state.annotation?.id===ann.id?' active':''}" data-index="${index}">${escapeHtml(ann.category)} · #${ann.id}</button>`).join(' ');
    host.querySelectorAll('.inline-region').forEach(button => button.addEventListener('click', () => {
      chooseAnnotation(annotations[Number(button.dataset.index)], true); renderButtons();
    }));
  };
  chooseAnnotation(annotations[0], true); renderButtons();
}
function chooseAnnotation(ann, preserveInstruction = false) {
  state.annotation = ann; state.bbox = ann.bbox.map(Number); showBox(state.bbox, true);
  $('selection-label').textContent = `${ann.category} · COCO crop #${ann.id}`;
  if(!preserveInstruction)$('canvas-instruction').textContent = 'Selected COCO crop. Run inspection to compare it with the active classifier.';
  $('source-tag').textContent = `COCO REGION #${ann.id}`;
}
function chooseDetection(det, preserveInstruction = false) {
  state.annotation = null;
  state.bbox = det.bbox.map(Number);
  showBox(state.bbox, false);
  const pct = Math.round(Number(det.score || 0) * 100);
  $('selection-label').textContent = `OWL-ViT #${det.id} · ${det.category} (${pct}%)`;
  if (!preserveInstruction) {
    $('canvas-instruction').textContent = 'OWL-ViT auto-detected this crop. Run inspection or drag on the image to adjust.';
  }
  $('source-tag').textContent = `OWL-VIT REGION #${det.id}`;
}
function renderDetectionChoices(detections) {
  const host = $('canvas-instruction');
  let activeId = detections[0].id;
  const renderButtons = () => {
    host.innerHTML = 'OWL-ViT detected regions (drag to redraw): ' + detections.map((det, index) => {
      const pct = Math.round(Number(det.score || 0) * 100);
      return `<button type="button" class="inline-region${activeId === det.id ? ' active' : ''}" data-index="${index}">${escapeHtml(det.category)} · ${pct}%</button>`;
    }).join(' ');
    host.querySelectorAll('.inline-region').forEach((button) => button.addEventListener('click', () => {
      const chosen = detections[Number(button.dataset.index)];
      activeId = chosen.id;
      chooseDetection(chosen, true);
      renderButtons();
    }));
  };
  chooseDetection(detections[0], true);
  renderButtons();
}
async function uploadFile(file) {
  if (!file) return;
  const token = ++state.uploadToken;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = URL.createObjectURL(file); state.file = file; state.selected = null; state.annotation = null;
  state.inspection = null; state.bbox = null; state.detectedBoxes = []; $('result-panel').hidden = true;
  $('source-tag').textContent = 'OWL-VIT AUTO-DETECT'; $('stage-empty').hidden = true;
  $('inspect-image').hidden = false;
  clearBox();
  $('canvas-instruction').textContent = 'Running OWL-ViT object detection on uploaded image…';
  $('selection-label').textContent = 'Detecting object regions…';
  setImage(state.objectUrl, file.name); updateFlow(0);
  try {
    const form = new FormData();
    form.append('file', file);
    const data = await api('/api/detections', { method: 'POST', body: form });
    if (token !== state.uploadToken || state.file !== file) return;
    const detections = data.detections || [];
    state.detectedBoxes = detections;
    if (detections.length === 1) {
      chooseDetection(detections[0]);
      toast(`OWL-ViT detected ${detections[0].category}.`);
    } else if (detections.length > 1) {
      renderDetectionChoices(detections);
      toast(`OWL-ViT detected ${detections.length} candidate regions.`);
    } else {
      $('source-tag').textContent = 'OPERATOR UPLOAD';
      $('canvas-instruction').textContent = data.warning || 'No object auto-detected by OWL-ViT. Drag over the object to draw a crop manually.';
      $('selection-label').textContent = 'No crop selected · drag to draw manually';
      if (data.warning) toast(data.warning, true);
    }
  } catch (error) {
    if (token !== state.uploadToken || state.file !== file) return;
    $('source-tag').textContent = 'OPERATOR UPLOAD';
    $('canvas-instruction').textContent = 'Auto-detection failed. Drag over the object to draw a crop manually.';
    $('selection-label').textContent = 'No crop selected';
    toast(error.message, true);
  }
}
function svgPointer(event) {
  const img = $('inspect-image'), rect = img.getBoundingClientRect();
  const x = Math.max(0, Math.min(rect.width, event.clientX-rect.left));
  const y = Math.max(0, Math.min(rect.height, event.clientY-rect.top));
  return {x: x*img.naturalWidth/rect.width, y: y*img.naturalHeight/rect.height};
}
function setupDrawing() {
  const stage = $('image-stage');
  stage.addEventListener('pointerdown', event => {
    if (!state.file || $('inspect-image').hidden) return;
    const rect = $('inspect-image').getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right
        || event.clientY < rect.top || event.clientY > rect.bottom) return;
    const p = svgPointer(event); state.start = p; state.drawing = true; stage.classList.add('drawing');
    $('inspect-image').setPointerCapture?.(event.pointerId); state.bbox = [p.x,p.y,1,1]; showBox(state.bbox);
  });
  stage.addEventListener('pointermove', event => {
    if (!state.drawing || !state.start) return;
    const p = svgPointer(event), x=Math.min(p.x,state.start.x), y=Math.min(p.y,state.start.y);
    state.bbox=[x,y,Math.abs(p.x-state.start.x),Math.abs(p.y-state.start.y)]; showBox(state.bbox);
  });
  const finish = () => {
    if (!state.drawing) return; state.drawing=false; state.start=null; stage.classList.remove('drawing');
    if (!state.bbox || state.bbox[2]<8 || state.bbox[3]<8) { clearBox(); toast('Draw a larger crop around the object.',true); return; }
    $('source-tag').textContent = 'MANUAL CROP';
    $('canvas-instruction').querySelectorAll('.inline-region').forEach((el) => el.classList.remove('active'));
  };
  stage.addEventListener('pointerup',finish); stage.addEventListener('pointercancel',finish);
}
async function runInspection() {
  const button=$('run-inspection'); button.disabled=true; button.querySelector('span:nth-child(2)').textContent='Inspecting…';
  try {
    const form=new FormData(); form.append('workcell','DEMO-CELL-01');
    if(state.file){form.append('file',state.file);form.append('bbox',JSON.stringify(state.bbox));}
    else {form.append('image_id',state.selected.id);form.append('annotation_id',state.annotation.id);form.append('bbox',JSON.stringify(state.bbox));}
    state.inspection=await api('/api/inspections',{method:'POST',body:form});
    renderResult(state.inspection); updateFlow(2); await Promise.all([refreshSummary(),refreshHistory()]);
    toast(`Inspection #${state.inspection.id} recorded.`);
  } catch(error){toast(error.message,true)}
  finally{button.disabled=!state.bbox;button.querySelector('span:nth-child(2)').textContent='Run inspection';}
}
function renderResult(result) {
  $('result-panel').hidden=false; $('result-label').textContent=result.predicted_category;
  $('result-confidence').textContent=`Confidence ${(result.confidence*100).toFixed(1)}%`;
  $('confidence-fill').style.width=`${Math.max(2,result.confidence*100)}%`;
  $('result-model').textContent=`v${String(result.model_version).padStart(3,'0')}`;
  $('result-run').textContent=`#${result.id}`;
  const evidence=result.evidence||{file_name:result.file_name||'image',bbox:result.bbox||state.bbox,license_name:'local evidence'};
  let sourceLink='';
  try{const parsed=new URL(evidence.source_page);if(['https:','http:'].includes(parsed.protocol))sourceLink=`<a href="${escapeHtml(parsed.href)}" target="_blank" rel="noopener noreferrer">View source ↗</a>`}catch{}
  $('result-evidence').innerHTML=`<span>IMAGE <b>${escapeHtml(evidence.file_name||result.file_name||'uploaded image')}</b></span><span>LICENSE <b>${escapeHtml(evidence.license_name||'not recorded')}</b></span>${sourceLink}<span>SHA-256 <b>${escapeHtml((evidence.image_sha256||result.image_sha256||'').slice(0,12))}…</b></span>`;
  $('result-status').textContent=result.status; $('result-status').classList.toggle('review',result.status==='REVIEW');
  $('result-kicker').textContent=result.status==='REVIEW'?'HUMAN REVIEW SUGGESTED':'CLASSIFICATION RESULT';
  $('result-symbol').textContent=result.status==='REVIEW'?'⌁':'◎'; $('save-feedback').disabled=false;
  $('correction-category').value=String(result.predicted_category_id);
  $('feedback-message').textContent=result.status==='REVIEW'?'Confidence below the review threshold. Verify the crop before recording feedback.':'You can still verify or correct this result.';
  $('step-predict').classList.add('done'); $('step-review').classList.add('active');
}
async function saveFeedback() {
  if(!state.inspection)return;
  const category=Number($('correction-category').value);if(!category){toast('Choose the verified category.',true);return}
  const button=$('save-feedback');button.disabled=true;button.textContent='Saving…';
  try {
    const result=await api(`/api/inspections/${state.inspection.id}/feedback`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({category_id:category,reviewer:$('reviewer-name').value||'operator',note:$('review-note').value})});
    $('feedback-message').textContent=`Correction saved as ${result.corrected_category}. ${result.training.scheduled?'Candidate update queued.':`${result.training.pending_annotations} training / ${result.training.verified_holdout_annotations} verified holdout examples collected.`}`;
    $('result-status').textContent='FEEDBACK RECORDED';$('result-status').classList.remove('review');
    $('step-review').classList.add('done');if(result.training.scheduled){$('step-update').classList.add('active');$('training-title').textContent='Candidate update queued';$('training-message').textContent='Fine-tuning and holdout validation will run in the background.'}
    updateFlow(result.training.scheduled?3:2);await Promise.all([refreshSummary(),refreshHistory(),refreshModel()]);toast('Operator correction saved.');
  } catch(error){toast(error.message,true);button.disabled=false}
  finally{button.textContent='Save correction'}
}
async function refreshSummary() {
  try{const s=await api('/api/summary');$('metric-images').textContent=s.dataset_images;$('metric-runs').textContent=s.inspections;$('metric-review').textContent=s.review_queue;
    const feedback=s.pending_feedback||{};$('metric-feedback').innerHTML=`${feedback.pending_annotations||0} <small>/ 12</small>`;
    $('feedback-subtitle').textContent=`${feedback.pending_images||0}/8 train images · ${feedback.verified_holdout_annotations||0}/12 verified holdout`;
    $('feedback-progress').style.width=`${Math.min(100,(feedback.pending_annotations||0)/12*100)}%`;
    if(s.training?.status==='training'||s.training?.status==='queued'){$('training-title').textContent='Candidate update in progress';$('training-message').textContent=s.training.message;if(!state.pollTimer)state.pollTimer=setInterval(()=>Promise.all([refreshSummary(),refreshModel()]),2500)}
    else if(s.training?.status==='promoted'){$('training-title').textContent='New champion activated';$('training-message').textContent=s.training.message;$('step-update').classList.add('done');updateFlow(4)}
    else if(s.training?.status==='rejected'||s.training?.status==='failed'){$('training-title').textContent='Champion retained';$('training-message').textContent=s.training.message}
    if(!['training','queued'].includes(s.training?.status)&&state.pollTimer){clearInterval(state.pollTimer);state.pollTimer=null}
    $('model-version').textContent=s.model_version===null?'Checkpoint missing':`CNN · v${String(s.model_version).padStart(3,'0')}`;
  }catch(error){console.warn(error);$('model-version').textContent='API unavailable'}
}
async function refreshModel(){try{const m=await api('/api/model');$('model-version').textContent=m.version===null?'Checkpoint missing':`CNN · v${String(m.version).padStart(3,'0')}`}catch(e){console.warn(e)}}
async function refreshHistory(){
  try{const data=await api('/api/inspections?limit=8');const host=$('history-list');
    if(!data.items.length){host.innerHTML='<div class="quiet-state">No inspection runs yet. Start with an image from the library.</div>';return}
    host.innerHTML=data.items.map(row=>`<button class="history-item" data-id="${row.id}"><span class="history-id">${String(row.id).padStart(2,'0')}</span><span><b>${escapeHtml(row.feedback_category ? state.categories.find(c=>c.id===row.feedback_category)?.name||row.predicted_category : row.predicted_category)}</b><small>${escapeHtml(row.workcell)} · ${timeLabel(row.created_at)} · ${(row.confidence*100).toFixed(0)}%</small></span><span class="history-pill ${row.status==='REVIEW'?'review':''}">${escapeHtml(row.status)}</span></button>`).join('');
    host.querySelectorAll('.history-item').forEach(button=>button.addEventListener('click',()=>openHistory(Number(button.dataset.id))));
  }catch(error){$('history-list').innerHTML='<div class="quiet-state">Inspection history is not available.</div>'}
}
async function openHistory(id){
  try{const row=await api(`/api/inspections/${id}`);state.inspection=row;state.selected=null;state.file=null;state.bbox=row.bbox;state.annotation=null;$('result-panel').hidden=false;$('stage-empty').hidden=true;$('source-tag').textContent=`INSPECTION #${id}`;
    const imageUrl=row.source==='dataset'?`/api/images/${row.image_id}/file`:`/api/inspections/${id}/image`;
    setImage(imageUrl,row.file_name);renderResult({id:row.id,predicted_category:row.predicted_category,confidence:row.confidence,status:row.status,model_version:row.model_version,predicted_category_id:row.predicted_category_id});showBox(row.bbox,row.source==='dataset');
    if(row.feedback_category_id)$('correction-category').value=String(row.feedback_category_id);updateFlow(2);
  }catch(error){toast(error.message,true)}
}
function updateFlow(step){
  const ids=['step-predict','step-review','step-update'];ids.forEach((id,index)=>{const node=$(id);if(step===0){node.classList.remove('done','active')}else if(index+1<step){node.classList.add('done');node.classList.remove('active')}else if(index+1===step&&!node.classList.contains('done')){node.classList.add('active')}else node.classList.remove('active')});
}
async function askAssistant(question) {
  if(!question.trim())return;
  const button=$('ask-assistant');button.disabled=true;button.textContent='Searching…';
  try{const answer=await api('/api/assistant/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,use_llm:$('use-gemini').checked})});
    $('assistant-answer').hidden=false;$('answer-text').textContent=answer.answer;$('answer-mode').textContent=answer.mode==='gemini'?'GEMINI + RAG':'LOCAL RAG';
    $('tool-results').innerHTML=answer.tools.map(tool=>`<div class="tool-result"><span class="tool-chip">PYTHON · ${escapeHtml(tool.tool)}</span><code>${escapeHtml(JSON.stringify(tool.result||tool).slice(0,420))}</code></div>`).join('');
    $('citations').innerHTML=answer.evidence.map((item,index)=>`<div class="citation"><b>[${index+1}] ${escapeHtml(item.source)}</b><small>${escapeHtml(item.excerpt)}</small></div>`).join('')||'<small>No evidence sources matched.</small>';
  }catch(error){toast(error.message,true)}finally{button.disabled=false;button.innerHTML='Ask <span>↗</span>'}
}
function toggleSidebar(forceHidden = null) {
  state.sidebarHidden = forceHidden === null ? !state.sidebarHidden : Boolean(forceHidden);
  $('app-shell').classList.toggle('sidebar-hidden', state.sidebarHidden);
  $('sidebar-toggle').setAttribute('aria-expanded', String(!state.sidebarHidden));
  $('sidebar-restore').hidden = !state.sidebarHidden;
  $('sidebar-restore').setAttribute('aria-expanded', String(!state.sidebarHidden));
  requestAnimationFrame(() => {
    if (state.bbox && !$('inspect-image').hidden) showBox(state.bbox, Boolean(state.selected));
  });
}
function setupEvents(){
  $('sidebar-toggle').addEventListener('click', () => toggleSidebar(true));
  $('sidebar-restore').addEventListener('click', () => toggleSidebar(false));
  $('file-input').addEventListener('change',e=>{const file=e.target.files[0];e.target.value='';uploadFile(file);});
  $('run-inspection').addEventListener('click',runInspection);$('save-feedback').addEventListener('click',saveFeedback);
  $('clear-box').addEventListener('click',clearBox);$('load-more').addEventListener('click',()=>loadImages(false).catch(e=>toast(e.message,true)));
  $('refresh-history').addEventListener('click',refreshHistory);$('ask-assistant').addEventListener('click',()=>askAssistant($('assistant-question').value));
  $('assistant-question').addEventListener('keydown',e=>{if(e.key==='Enter')askAssistant(e.target.value)});
  document.querySelectorAll('.prompt-chips button').forEach(button=>button.addEventListener('click',()=>{$('assistant-question').value=button.dataset.question;askAssistant(button.dataset.question)}));
  $('correction-category').addEventListener('change',()=>{if(state.inspection)$('save-feedback').disabled=false});
  setupDrawing();window.addEventListener('resize',()=>{if(state.bbox&&!$('inspect-image').hidden)showBox(state.bbox,Boolean(state.selected))});
}
async function boot(){setupEvents();updateClock();setInterval(updateClock,1000);try{await loadImages(true);await Promise.all([refreshSummary(),refreshHistory(),refreshModel()]);}catch(error){toast(error.message,true)}}
boot();
