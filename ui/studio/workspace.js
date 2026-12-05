const presets = {
  "edit": {
    "Pumpkin": "pumpkin",
    "Red Sports Car": "red sports car",
    "Medieval Fortress": "medieval stone fortress",
    "Giant Mushroom": "giant red mushroom",
    "Futuristic Lab": "futuristic laboratory",
    "Crystal Fence": "glowing crystal fence"
  },
  "arch": {
    "Original": "original",
    "Medieval Stone": "medieval_stone",
    "Edo Sakura": "edo_sakura",
    "Cyberpunk Neon": "cyberpunk_neon",
    "Chinese Imperial": "chinese_imperial",
    "Roman Marble": "roman_marble",
    "Winter Alpine": "snowy winter alpine mountain village with cozy wooden log cabins, snow-laden pine roofs, warm glowing lantern windows, and icy cobblestone paths, 16-bit SNES RPG top-down pixel art",
    "Egypt Pyramid": "ancient Egyptian desert sandstone pyramid town with golden obelisks, palm trees, sandy plazas, and sunlit turquoise oasis, 16-bit SNES RPG top-down pixel art",
    "Atlantis Coral": "underwater Atlantis coral palace city with pearlescent sea-shell domes, glowing bioluminescent kelp gardens, and sunken marble walkways, 16-bit SNES RPG top-down pixel art",
    "Snowy Edo": "snowy winter Edo Japanese town with dark curved tile roofs frosted in white snow, pale icy garden paths, green pine lawns, and pink cherry blossom trees, 16-bit SNES RPG top-down pixel art",
    "Underwater Roman": "underwater sunken Roman marble villas with ivory colonnades, turquoise sea-floor lanes, glowing kelp gardens, and coral arches, 16-bit SNES RPG top-down pixel art",
    "Medieval Lava": "medieval European stone castle fortress surrounded by glowing orange volcanic lava rivers, dark basalt bridges, and ember-lit watchtowers, 16-bit SNES RPG top-down pixel art"
  },
  "style": {
    "HD Clay Diorama": "handcrafted miniature clay diorama with warm studio lighting",
    "HD Watercolor": "delicate watercolor painting on textured paper with soft ink washes",
    "HD Oil Painting": "oil painting with visible brushstrokes",
    "16-bit Pixel Art": "pixel art"
  }
};

const examples = {
  edit: [
    ['Red Sports Car'], ['Pumpkin'], ['Giant Mushroom'], ['Medieval Fortress'], ['Crystal Fence']
  ],
  arch: [
    ['Original', 'original'], ['Edo Sakura', 'edo-sakura'],
    ['Medieval Lava', 'medieval-lava'], ['Snowy Edo', 'snowy-edo']
  ],
  style: [
    ['16-bit Pixel Art', 'original', 'Crisp pixels, original palette'],
    ['HD Watercolor', 'watercolor', 'Soft washes and ink outlines'],
    ['HD Clay Diorama', 'clay-diorama', 'Sculpted forms, soft lighting'],
    ['HD Oil Painting', 'oil-painting', 'Layered color and brushstrokes']
  ]
};

const $ = id => document.getElementById(id);
const canvas = $('mainCanvas');
const ctx = canvas.getContext('2d');
const actions = {ArrowUp:1, KeyW:1, ArrowDown:2, KeyS:2, ArrowLeft:3, KeyA:3, ArrowRight:4, KeyD:4};
const taskLabels = {edit:'Apply edit', arch:'Apply architecture', style:'Apply medium'};
let isBusy = true, regionPending = false, inFlight = false, showCanon = false;
let operation = 'load', worldGeneration = 0, lastFrameId = 0, lastCamera = null;
let inMuseum = false, canLook = false, canEnter = false, galleryRequest = false;
let entryHintTimer;
let activeArch = '', activeStyle = null, recording = false, recordRequest = false, memoryRequest = false;
let useMemory = true, memoryMode = '', ws = null, inFlightSince = 0;
let lastFrameImg = new Image(), customBox = null, drag = null, selectedCamera = null, selectedArch = null;
const pressed = new Set();

function log(message) {
  const line = document.createElement('div');
  line.textContent = new Date().toLocaleTimeString() + '  ' + message;
  $('logBox').prepend(line);
}
function status(message, tone = '') {
  $('statusText').textContent = message;
  $('statusText').title = message;
  $('statusText').dataset.tone = tone;
}
function failure(task, error) {
  const message = task + ' failed · ' + error.message;
  status(message, 'error');
  log(message);
}
async function request(path, data) {
  const options = {cache:'no-store'};
  if (data !== undefined) Object.assign(options, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
  const r = await fetch(path, options);
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.error === 'string' ? body.error : r.statusText || 'Request failed');
  }
  return r.json();
}
function describe(kind, value) {
  return Object.keys(presets[kind]).find(name => presets[kind][name] === value) || value;
}
function controls() {
  for (const kind of Object.keys(taskLabels)) {
    const busy = operation === kind || (kind === 'edit' && regionPending);
    const button = $(kind + 'Btn');
    button.disabled = inMuseum || isBusy || regionPending || !$(kind+'Prompt').value.trim() || (kind === 'edit' && !customBox);
    button.textContent = busy ? {edit:'Generating edit…', arch:'Applying architecture…', style:'Applying medium…'}[kind] : taskLabels[kind];
    button.setAttribute('aria-busy', busy);
  }
  const action = $('museumAction');
  action.disabled = galleryRequest || isBusy || regionPending || $('artViewer').open || (inMuseum ? !canLook : canEnter === false);
  action.hidden = action.disabled || (!inMuseum && canEnter !== true);
  $('clearRegion').disabled = !customBox;
  $('resetBtn').disabled = isBusy;
  $('resetBtn').textContent = operation === 'reset' ? 'Resetting…' : 'Reset world';
  $('recBtn').disabled = isBusy || recordRequest;
  $('recBtn').textContent = recordRequest ? (recording ? 'Saving…' : 'Starting…') : recording ? 'Stop & save' : 'Record';
  $('recBtn').setAttribute('aria-pressed', recording);
  $('memorySwitch').disabled = $('modeInput').disabled = isBusy || memoryRequest;
  $('compare').disabled = isBusy;
  for (const button of document.querySelectorAll('[data-action]')) button.disabled = isBusy;
}
function selectTab(tab) {
  for (const other of document.querySelectorAll('[role=tab]')) {
    const selected = other === tab;
    other.tabIndex = selected ? 0 : -1;
    other.setAttribute('aria-selected', selected);
    $(other.getAttribute('aria-controls')).hidden = !selected;
  }
  document.querySelector('.inspector-scroll').scrollTop = 0;
}
const tabs = [...document.querySelectorAll('[role=tab]')];
tabs.forEach((tab, i) => {
  tab.onclick = () => selectTab(tab);
  tab.onkeydown = e => {
    const next = {ArrowLeft:(i+2)%3, ArrowRight:(i+1)%3, Home:0, End:2}[e.key];
    if (next === undefined) return;
    e.preventDefault(); e.stopPropagation(); selectTab(tabs[next]); tabs[next].focus();
  };
});
for (const [kind, choices] of Object.entries(presets)) {
  const select = $(kind+'Preset'), input = $(kind+'Prompt');
  const newButton = $(kind+'New');
  let customDraft = '';
  const cards = [];
  function choose(value) {
    input.value = value;
    input.oninput();
  }
  if (select) {
    select.add(new Option('Custom prompt', ''));
    for (const [name, text] of Object.entries(choices)) select.add(new Option(name, text));
    select.onchange = () => {
      if (select.value) choose(select.value);
      else { choose(customDraft); input.focus(); }
    };
  }
  if (newButton) newButton.onclick = () => { choose(customDraft); input.focus(); };
  for (const [name, file, description] of examples[kind] || []) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'preset-card';
    card.value = choices[name];
    card.setAttribute('aria-pressed', 'false');
    if (file) {
      const image = new Image(288, 192);
      image.alt = '';
      image.src = '/studio/previews/' + file + '.webp';
      card.append(image);
    }
    const caption = document.createElement('span');
    caption.className = 'card-caption';
    caption.textContent = name;
    if (description) {
      const detail = document.createElement('small');
      detail.textContent = description;
      caption.append(detail);
    }
    card.append(caption);
    card.onclick = () => choose(card.value);
    $(kind+'Examples').append(card);
    cards.push(card);
  }
  input.oninput = () => {
    input.dataset.initialized = 'true';
    const isPreset = Object.values(choices).includes(input.value);
    if (newButton && !isPreset) customDraft = input.value;
    if (select) select.value = isPreset ? input.value : '';
    for (const card of cards) card.setAttribute('aria-pressed', card.value === input.value);
    controls();
  };
}
$('strSlider').oninput = e => { $('strVal').value = e.target.value; };
$('openSettings').onclick = () => { $('moreMenu').hidePopover(); $('session').open = true; $('seedInput').focus(); };

function paint() {
  if (!lastFrameImg.naturalWidth) return;
  ctx.imageSmoothingEnabled = !!activeStyle;
  ctx.drawImage(lastFrameImg, 0, 0, canvas.width, canvas.height);
  const box = drag ? orderedBox(drag.start, drag.end) : customBox;
  if (!box) return;
  const [x,y,r,b] = box;
  ctx.fillStyle = 'rgba(145,167,255,.14)';
  ctx.fillRect(2*x,2*y,2*(r-x),2*(b-y));
  ctx.strokeStyle = '#b3c3ff'; ctx.lineWidth = 2;
  ctx.strokeRect(2*x,2*y,2*(r-x),2*(b-y));
}
function orderedBox(a,b) { return [Math.min(a[0],b[0]), Math.min(a[1],b[1]), Math.max(a[0],b[0]), Math.max(a[1],b[1])]; }
function point(e) {
  const rect = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(384, Math.round((e.clientX-rect.left)*384/rect.width))),
          Math.max(0, Math.min(256, Math.round((e.clientY-rect.top)*256/rect.height)))];
}
function clearBox(moved = false) {
  drag = customBox = selectedCamera = selectedArch = null;
  $('boxStatus').textContent = moved ? 'View changed. Select a new region.' : 'No region selected';
  $('boxStatus').parentElement.classList.remove('selected');
  paint(); controls();
}
canvas.onpointerdown = e => {
  if (inMuseum || isBusy || !e.isPrimary || e.button !== 0) return;
  canvas.focus(); canvas.setPointerCapture(e.pointerId);
  const start = point(e);
  drag = {start, end:start, id:e.pointerId};
};
canvas.onpointermove = e => { if (drag && drag.id === e.pointerId) { drag.end = point(e); paint(); } };
canvas.onpointerup = e => {
  if (!drag || drag.id !== e.pointerId) return;
  const box = orderedBox(drag.start, point(e)); drag = null;
  if (box[2]-box[0] >= 4 && box[3]-box[1] >= 4) {
    customBox = box; selectedCamera = lastCamera; selectedArch = activeArch;
    $('boxStatus').textContent = (box[2]-box[0])+' × '+(box[3]-box[1])+' px at '+box[0]+', '+box[1];
    $('boxStatus').parentElement.classList.add('selected');
  }
  paint(); controls();
};
canvas.onpointercancel = () => { drag = null; paint(); };
$('clearRegion').onclick = () => clearBox();

function acceptFrame(d) {
  if (!Number.isSafeInteger(d.frame_id) || d.frame_id < lastFrameId) return false;
  lastFrameId = d.frame_id;
  clearTimeout(entryHintTimer);
  if ('inside_gallery' in d) {
    const changed = d.inside_gallery !== inMuseum;
    inMuseum = d.inside_gallery;
    canLook = !!d.can_look;
    $('museumPanel').hidden = !inMuseum;
    document.querySelector('.tabs').hidden = inMuseum;
    for (const tab of tabs) $(tab.getAttribute('aria-controls')).hidden = inMuseum || tab.getAttribute('aria-selected') !== 'true';
    $('worldName').textContent = inMuseum ? 'Museum' : 'Paper Town';
    const key = inMuseum ? 'F' : 'E';
    $('museumKey').textContent = key;
    $('museumVerb').textContent = inMuseum ? 'View artwork' : 'Enter museum';
    $('museumAction').setAttribute('aria-keyshortcuts', key);
    $('galleryBounds').checked = !!d.gallery_clamp;
    if (changed) {
      pressed.clear();
      document.querySelector('.inspector-scroll').scrollTop = 0;
      if (!inMuseum && $('artViewer').open) $('artViewer').close();
      status(inMuseum ? 'Entered the museum' : 'Returned to Paper Town');
    }
  }
  canEnter = d.can_enter_gallery ?? null;
  if (!inMuseum && canEnter === null) {
    entryHintTimer = setTimeout(async () => {
      try {
        const hint = await request('/api/gallery/entry-hint');
        if (d.frame_id === lastFrameId) { canEnter = hint.can_enter_gallery; controls(); }
      } catch { /* Keep the manual E shortcut available if the hint is unavailable. */ }
    }, 180);
  }
  controls();
  if (d.stage1_mode) $('motionMode').textContent = d.stage1_mode;
  if ((drag || customBox) && ((d.cam_pos && lastCamera && d.cam_pos.some((v,i)=>v!==lastCamera[i])) ||
      (d.active_arch && d.active_arch !== activeArch))) clearBox(true);
  if (d.cam_pos) { lastCamera = d.cam_pos; $('poseVal').textContent = lastCamera.join(', '); }
  if (d.active_arch) activeArch = d.active_arch;
  if ('active_style' in d) activeStyle = d.active_style;
  $('archVal').textContent = $('archVal').title = describe('arch', activeArch);
  $('styleVal').textContent = $('styleVal').title = activeStyle ? describe('style', activeStyle) : 'Pixel art';
  canvas.classList.toggle('styled', !!activeStyle);
  const image = new Image();
  image.onload = () => { if (d.frame_id === lastFrameId) { lastFrameImg = image; paint(); } };
  image.src = d.frame;
  if (showCanon && d.canon_frame) $('canonImg').src = d.canon_frame;
  if (d.fps != null) $('fpsVal').textContent = d.fps;
  if (d.latency_ms != null) $('msVal').textContent = d.latency_ms;
  return true;
}
function showEdits(edits) {
  $('editCount').textContent = edits.length;
  $('editList').replaceChildren();
  if (!edits.length) { $('editList').append(Object.assign(document.createElement('p'), {textContent:'No edits yet.'})); return; }
  for (const edit of edits) {
    const item = document.createElement('div'); item.className = 'edit-item';
    item.textContent = '#'+edit.id+' · '+edit.target;
    if (edit.prompt !== edit.target) item.append(Object.assign(document.createElement('p'), {textContent:edit.prompt}));
    $('editList').append(item);
  }
}
function showMemory(data) {
  useMemory = data.use_memory;
  memoryMode = data.memory_mode;
  $('memorySwitch').checked = useMemory;
  $('memVal').textContent = useMemory ? 'On' : 'Off';
  $('modeInput').value = memoryMode;
  $('memModeVal').textContent = memoryMode;
  if (data.stage1_mode) $('motionMode').textContent = data.stage1_mode;
  if ('strategy_c' in data) $('modeSetting').hidden = data.strategy_c;
}
function setConnection(text, state) { $('connection').textContent = text; $('connection').dataset.state = state; }
async function loadWorld(resetOnReload = false) {
  try {
    if (resetOnReload) status('Resetting world…', 'busy');
    const state = resetOnReload ? await request('/api/reset', {}) : await request('/api/state');
    resetOnReload = false;
    acceptFrame(state); showMemory(state); showEdits(state.edits);
    $('seedInput').value = state.seed; $('sessionSeed').textContent = 'Seed '+state.seed;
    recording = state.recording;
    for (const [kind, initial] of [['arch',activeArch],['style',activeStyle || 'pixel art']]) {
      const input = $(kind+'Prompt');
      if (!input.dataset.initialized && !input.value) {
        input.value = initial;
        input.oninput();
      }
    }
    operation = ''; isBusy = false; controls(); status('Ready');
    if (state.pending_job != null) resumeRegion(state.pending_job, worldGeneration);
  } catch (error) {
    failure('Load world', error);
    setTimeout(() => loadWorld(resetOnReload), 2000);
  }
}
function connectWS() {
  ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://')+location.host+'/ws');
  ws.onopen = () => { setConnection('Connected', 'online'); log('WebSocket connected.'); };
  ws.onmessage = e => { inFlight = false; try { acceptFrame(JSON.parse(e.data)); } catch (error) { failure('Movement',error); } };
  ws.onerror = () => setConnection('Reconnecting', 'fallback');
  ws.onclose = () => { inFlight = false; setConnection('HTTP fallback','fallback'); log('WebSocket disconnected. Using HTTP for movement.'); setTimeout(connectWS,2000); };
}
async function sendStep(action) {
  if (isBusy || galleryRequest || $('artViewer').open || (inFlight && performance.now()-inFlightSince < 3500)) return;
  inFlight = true; inFlightSince = performance.now();
  const data = {action, show_canon:showCanon};
  if (ws?.readyState === WebSocket.OPEN) {
    try { ws.send(JSON.stringify(data)); return; } catch { /* Continue over HTTP. */ }
  }
  try { acceptFrame(await request('/api/step',data)); setConnection('HTTP fallback','fallback'); }
  catch (error) { setConnection('Disconnected','offline'); failure('Movement',error); }
  finally { inFlight = false; }
}
const inputTarget = target => target.closest('input, textarea, select, [contenteditable]:not([contenteditable=false])');
document.addEventListener('focusin', e => { if (inputTarget(e.target)) pressed.clear(); });
window.addEventListener('keydown',e => {
  if ($('artViewer').open || inputTarget(e.target) || e.isComposing || e.ctrlKey || e.altKey || e.metaKey || document.querySelector(':popover-open')) return;
  if (!e.repeat && e.code === (inMuseum ? 'KeyF' : 'KeyE')) {
    e.preventDefault(); $('museumAction').click(); return;
  }
  if (actions[e.code]) { e.preventDefault(); pressed.add(e.code); sendStep(actions[e.code]); }
});
window.addEventListener('keyup',e => pressed.delete(e.code));
window.addEventListener('blur',()=>pressed.clear());
setInterval(()=>{ if (pressed.size && !inputTarget(document.activeElement)) sendStep(actions[[...pressed].at(-1)]); },35);
for (const button of document.querySelectorAll('[data-action]')) button.onclick = () => sendStep(Number(button.dataset.action));

function seed() {
  const input = $('seedInput');
  if (input.value !== '' && input.validity.valid && Number.isSafeInteger(input.valueAsNumber)) return input.valueAsNumber;
  throw new Error('Enter a whole-number seed in Session settings.');
}
async function resumeRegion(job, generation) {
  regionPending = true; controls(); status('Generating edit · movement available','busy');
  try {
    const res = await request('/api/edit/'+job);
    if (generation !== worldGeneration) return;
    acceptFrame(res); showEdits(res.edits); status('Edit applied');
    log('Edit #'+res.edit_id+' applied in '+res.total_sec+' s · '+res.loc_method);
  } catch (error) { if (generation === worldGeneration) failure('Edit',error); }
  finally { regionPending = false; controls(); }
}
async function apply(kind) {
  const prompt = $(kind+'Prompt').value.trim();
  if (isBusy || regionPending || !prompt || (kind === 'edit' && !customBox)) return;
  document.activeElement.blur();
  operation = kind; isBusy = true; controls();
  status($(kind+'Btn').textContent,'busy'); log(taskLabels[kind]+' · '+prompt);
  try {
    const data = {seed:seed(), prompt};
    if (kind === 'edit') Object.assign(data,{override_box:customBox, background:true, camera:selectedCamera, architecture:selectedArch});
    if (kind === 'style') data.strength = Number($('strSlider').value);
    const res = await request('/api/'+kind, data);
    if (kind === 'edit' && res.job != null) {
      clearBox(); operation = ''; isBusy = false;
      await resumeRegion(res.job, worldGeneration);
      return;
    }
    acceptFrame(res);
    if (kind === 'edit') { clearBox(); showEdits(res.edits); }
    const message = {edit:'Edit applied',arch:'Architecture applied',style:'Medium applied'}[kind];
    status(message); log(message);
  } catch (error) { failure({edit:'Edit',arch:'Architecture',style:'Medium'}[kind],error); }
  finally { if (operation === kind) { operation = ''; isBusy = false; } controls(); }
}
for (const kind of Object.keys(taskLabels)) $(kind+'Btn').onclick = () => apply(kind);
$('resetBtn').onclick = async () => {
  if (isBusy) return;
  operation = 'reset'; isBusy = true; controls(); status('Resetting world…','busy');
  try {
    const value = seed();
    const res = await request('/api/reset',{seed:value,use_memory:useMemory});
    worldGeneration++; clearBox(); acceptFrame(res); showEdits(res.edits); showMemory(res);
    $('sessionSeed').textContent = 'Seed '+value;
    status('World reset'); log('World reset · seed '+value);
  } catch (error) { failure('Reset', error); }
  finally { operation = ''; isBusy = false; controls(); }
};
async function updateMemory(changeMode) {
  memoryRequest = true; controls();
  try {
    const res = changeMode ? await request('/api/memory_mode',{mode:$('modeInput').value}) : await request('/api/toggle_memory',{});
    showMemory(res); log('Memory '+(useMemory?'on':'off')+' · '+memoryMode);
  } catch (error) { $('memorySwitch').checked = useMemory; $('modeInput').value = memoryMode; failure('Memory update',error); }
  finally { memoryRequest = false; controls(); }
}
$('memorySwitch').onchange = () => updateMemory(false);
$('modeInput').onchange = () => updateMemory(true);
$('compare').onchange = async e => {
  showCanon = e.target.checked; $('reference').hidden = !showCanon;
  document.querySelector('.frames').classList.toggle('split',showCanon);
  if (showCanon) {
    try { const state = await request('/api/state?show_canon=true'); if (showCanon) acceptFrame(state); }
    catch (error) { failure('Dual-stream view',error); }
  }
};
$('recBtn').onclick = async () => {
  if (recordRequest || isBusy) return;
  recordRequest = true; controls();
  try {
    const res = await request('/api/record/'+(recording?'stop':'start'),{});
    recording = res.recording;
    const message = recording ? 'Recording started' : res.path ? 'Recording saved' : 'No frames to save';
    status(regionPending ? 'Generating edit · '+message : message);
    log(res.path ? message+' · '+res.frames+' frames · '+res.path : message);
  } catch (error) { failure('Recording',error); }
  finally { recordRequest = false; controls(); }
};
$('museumAction').onclick = async () => {
  if (galleryRequest) return;
  galleryRequest = true; pressed.clear(); controls();
  try {
    if (!inMuseum) {
      status('Entering museum…', 'busy');
      acceptFrame(await request('/api/gallery/enter', {}));
    } else {
      const art = await request('/api/gallery/look');
      const video = /\.(mp4|webm)$/i.test(art.media || '');
      const media = document.createElement(video ? 'video' : 'img');
      const viewer = $('artViewer');
      viewer.classList.remove('tall-art');
      media.addEventListener(video ? 'loadedmetadata' : 'load', () => {
        if (media.parentElement === $('artMedia')) {
          const ratio = video ? media.videoWidth / media.videoHeight : media.naturalWidth / media.naturalHeight;
          viewer.classList.toggle('tall-art', ratio <= 1.3);
        }
      }, {once:true});
      if (video) { media.controls = true; media.autoplay = true; media.loop = true; media.muted = true; media.playsInline = true; }
      else media.alt = art.title;
      media.src = art.media || art.image;
      $('artMedia').replaceChildren(media);
      $('artTitle').textContent = art.title;
      $('artCredit').textContent = art.credit;
      $('artDescription').textContent = art.description;
      $('artViewer').showModal();
    }
  } catch (error) { failure(inMuseum ? 'View artwork' : 'Museum entry', error); }
  finally { galleryRequest = false; controls(); }
};
$('closeArt').onclick = () => $('artViewer').close();
$('artViewer').onclose = () => {
  $('artMedia').replaceChildren();
  controls();
  request('/api/gallery/look_close', {}).catch(error => failure('Close viewer', error));
};
$('galleryBounds').onchange = async e => {
  const toggle = e.target;
  const enabled = toggle.checked;
  toggle.disabled = true;
  try { toggle.checked = (await request('/api/gallery/bounds', {enabled})).enabled; }
  catch (error) { toggle.checked = !enabled; failure('Room-boundary assist', error); }
  finally { toggle.disabled = false; }
};
controls(); connectWS();
loadWorld(performance.getEntriesByType('navigation')[0]?.type === 'reload');
