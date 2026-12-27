import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const PI = Math.PI;

let renderer;
let scene;
let camera;
let controls;
let modelAssets;
let demoData;
let motionBuffer;
let solidRobot;
let ghostRobot;
let currentClip = null;
let currentFailure = null;
let clipByName = new Map();
let failureByName = new Map();
let orderedClips = [];
let currentSource = 'showcase';
let showcaseCount = 0;

const state = {
  ready: false,
  playing: true,
  time: 0,
  speed: 1,
  loop: true,
  follow: true,
  ghost: false,
  rotate: false,
  groundFix: true,
  lastFrame: 0,
};

const rootPosition = new THREE.Vector3();
const tmpVec = new THREE.Vector3();
const tmpQuatA = new THREE.Quaternion();
const tmpQuatB = new THREE.Quaternion();

function fail(message, title = '页面无法启动') {
  const card = $('loading');
  card.classList.remove('done');
  card.classList.add('error');
  $('load-sub').textContent = '';
  $('load-text').textContent = `${title}\n${message}`;
  $('load-retry').hidden = false;
  console.error('[Q1 MimicNow]', message);
}

function setLoad(progress, text, sub = '') {
  $('load-bar').style.width = `${Math.max(0, Math.min(100, progress * 100))}%`;
  $('load-text').textContent = text;
  if (sub) $('load-sub').textContent = sub;
}

function toast(text) {
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove('show'), 1700);
}

async function fetchChecked(url, kind) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) throw new Error(`${kind} 加载失败（HTTP ${response.status}）`);
  return response;
}

function wxyzToQuaternion(q, target = new THREE.Quaternion()) {
  return target.set(q[1], q[2], q[3], q[0]).normalize();
}

function cachedGeometryBuilder(meta, bin) {
  const cached = meta.meshes.map((m) => {
    const positions = new Float32Array(bin, m.vert_offset, m.vert_count * 3);
    const indices = new Uint32Array(bin, m.face_offset, m.face_count * 3);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    return geometry;
  });

  return meta.geoms.map((g) => {
    if (g.type === 'mesh') return cached[g.mesh];
    if (g.type === 'sphere') return new THREE.SphereGeometry(g.size[0], 24, 16);
    if (g.type === 'box') {
      return new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
    }
    if (g.type === 'cylinder') {
      const geometry = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 24);
      geometry.rotateX(PI / 2);  // MuJoCo cylinders point along +Z.
      return geometry;
    }
    return new THREE.BufferGeometry();
  });
}

const PART_COLORS = {
  head_link: 0x1c2027,
  pelvis: 0xd4d7dd,
  torso_link: 0xe4e6ea,
  waist_roll_link: 0xc8ccd3,
};

function robotMaterial(bodyName, ghost) {
  if (ghost) {
    return new THREE.MeshStandardMaterial({
      color: 0x4f86ff,
      roughness: 0.7,
      metalness: 0.0,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });
  }
  const color = PART_COLORS[bodyName] ?? 0xd9dce2;
  return new THREE.MeshStandardMaterial({
    color,
    roughness: 0.43,
    metalness: 0.18,
  });
}

function createRobot(meta, geometries, ghost = false) {
  const root = new THREE.Group();
  root.name = ghost ? 'Q1 motion trail' : 'Q1';
  const groups = new Map();
  const contents = new Map();
  const pivots = new Map();
  const jointsByBody = new Map(meta.joints.map((j) => [j.body, j]));
  const materialCache = new Map();

  for (const body of meta.bodies) {
    const group = new THREE.Group();
    group.name = body.name;
    group.position.fromArray(body.pos);
    wxyzToQuaternion(body.quat_wxyz, group.quaternion);
    groups.set(body.id, group);

    let content = group;
    const joint = jointsByBody.get(body.id);
    if (joint) {
      const pivot = new THREE.Group();
      pivot.position.fromArray(joint.pos);
      group.add(pivot);
      content = new THREE.Group();
      content.position.fromArray(joint.pos.map((x) => -x));
      pivot.add(content);
      pivots.set(joint.name, {
        pivot,
        axis: new THREE.Vector3().fromArray(joint.axis).normalize(),
      });
    }
    contents.set(body.id, content);
  }

  const bodyById = new Map(meta.bodies.map((b) => [b.id, b]));
  const pelvisBody = meta.bodies.find((b) => b.name === 'pelvis') ?? meta.bodies[0];
  // A free-joint root pose is absolute in MuJoCo: motion root translation/quaternion replaces
  // the pelvis body's rest transform.  Keeping body_pos=(0,0,0.419) here would add a second
  // root height while upright and rotate that offset below the robot when it flips.
  const pelvisGroup = groups.get(pelvisBody.id);
  pelvisGroup.position.set(0, 0, 0);
  pelvisGroup.quaternion.identity();
  for (const body of meta.bodies) {
    const group = groups.get(body.id);
    if (body.id === pelvisBody.id) continue;
    const parentContent = contents.get(body.parent);
    if (parentContent) parentContent.add(group);
  }
  // The pelvis is the floating base, so its pose comes from the motion, not from its
  // MuJoCo default body position.  All descendants stay attached beneath it.
  root.add(pelvisGroup);

  meta.geoms.forEach((geom, index) => {
    const body = bodyById.get(geom.body);
    const bodyName = body?.name ?? 'unknown';
    if (!materialCache.has(bodyName)) materialCache.set(bodyName, robotMaterial(bodyName, ghost));
    const mesh = new THREE.Mesh(geometries[index], materialCache.get(bodyName));
    mesh.position.fromArray(geom.pos);
    wxyzToQuaternion(geom.quat_wxyz, mesh.quaternion);
    mesh.castShadow = !ghost;
    mesh.receiveShadow = !ghost;
    mesh.renderOrder = ghost ? 3 : 0;
    contents.get(geom.body)?.add(mesh);
  });

  return { root, pivots };
}

function makeFloorTexture() {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#f1f1f3';
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = '#ededf0';
  ctx.fillRect(0, 0, size / 2, size / 2);
  ctx.fillRect(size / 2, size / 2, size / 2, size / 2);
  ctx.strokeStyle = '#dcdde2';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, size - 2, size - 2);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(34, 34);
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return texture;
}

function setupThree() {
  const canvas = $('view');
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf5f5f7);
  scene.fog = new THREE.Fog(0xf5f5f7, 10, 28);

  camera = new THREE.PerspectiveCamera(37, 1, 0.03, 100);
  camera.up.set(0, 0, 1);  // The Q1 motion store uses MuJoCo's Z-up world.
  camera.position.set(2.05, -2.4, 1.28);

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.minDistance = 0.75;
  controls.maxDistance = 10;
  controls.maxPolarAngle = PI * 0.493;
  controls.target.set(0, 0, 0.5);
  controls.autoRotateSpeed = 0.85;

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb5bdc9, 1.35));
  const sun = new THREE.DirectionalLight(0xffffff, 2.1);
  sun.position.set(3.2, -4.2, 7.2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.00035;
  sun.shadow.normalBias = 0.01;
  Object.assign(sun.shadow.camera, {
    left: -3.2,
    right: 3.2,
    top: 3.2,
    bottom: -3.2,
    near: 0.5,
    far: 18,
  });
  sun.target.position.set(0, 0, 0.45);
  scene.add(sun, sun.target);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(70, 70),
    new THREE.MeshStandardMaterial({
      map: makeFloorTexture(),
      roughness: 0.97,
      metalness: 0,
    }),
  );
  floor.receiveShadow = true;
  scene.add(floor);

  const resize = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (w > 760) {
      const panel = $('side');
      const shift = (panel ? panel.offsetWidth + 16 : 0) / 2;
      camera.setViewOffset(w, h, shift, 0, w, h);
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas);
  window.addEventListener('resize', resize);
  resize();
}

function clipAtFrame(clip, frame) {
  const f = ((frame % clip.frames) + clip.frames) % clip.frames;
  const f0 = Math.floor(f);
  const f1 = Math.min(clip.frames - 1, f0 + 1);
  const alpha = f - f0;
  const base = clip.frame_offset * clip.stride;
  const stride = clip.stride;
  const a = base + f0 * stride;
  const b = base + f1 * stride;
  return { a, b, alpha };
}

function poseRobot(robot, clip, seconds, trail = false) {
  if (!robot || !clip) return;
  const localSeconds = trail
    ? ((seconds - 0.18) % (clip.frames / demoData.control_fps)
      + clip.frames / demoData.control_fps) % (clip.frames / demoData.control_fps)
    : seconds;
  const frame = localSeconds * demoData.control_fps;
  const { a, b, alpha } = clipAtFrame(clip, frame);

  rootPosition.set(
    motionBuffer[a] + (motionBuffer[b] - motionBuffer[a]) * alpha,
    motionBuffer[a + 1] + (motionBuffer[b + 1] - motionBuffer[a + 1]) * alpha,
    motionBuffer[a + 2] + (motionBuffer[b + 2] - motionBuffer[a + 2]) * alpha
      + (state.groundFix
        ? motionBuffer[a + 29] + (motionBuffer[b + 29] - motionBuffer[a + 29]) * alpha
        : 0),
  );
  robot.root.position.copy(rootPosition);

  tmpQuatA.fromArray(motionBuffer, a + 3).normalize();
  tmpQuatB.fromArray(motionBuffer, b + 3).normalize();
  robot.root.quaternion.slerpQuaternions(tmpQuatA, tmpQuatB, alpha);

  demoData.joint_names.forEach((name, index) => {
    const item = robot.pivots.get(name);
    if (!item) return;
    const q0 = motionBuffer[a + 7 + index];
    const q1 = motionBuffer[b + 7 + index];
    const angle = q0 + (q1 - q0) * alpha;
    item.pivot.quaternion.setFromAxisAngle(item.axis, angle);
  });
  robot.root.updateMatrixWorld(true);
}

function flattenDemo() {
  clipByName.clear();
  failureByName.clear();
  orderedClips = [];
  showcaseCount = 0;
  for (const category of demoData.categories) {
    for (const clip of category.clips) {
      clipByName.set(clip.name, clip);
      orderedClips.push(clip);
      showcaseCount++;
    }
  }
  for (const clip of demoData.failures) {
    failureByName.set(clip.name, clip);
    if (!clipByName.has(clip.name)) {
      clipByName.set(clip.name, clip);
      orderedClips.push(clip);
    }
  }
}

function searchTerms() {
  return $('filter').value.toLowerCase().trim().split(/\s+/).filter(Boolean);
}

function matchesSearch(clip, terms = searchTerms()) {
  if (!terms.length) return true;
  const text = `${clip.label} ${clip.name} ${clip.category} ${clip.category_en}`.toLowerCase();
  return terms.every((term) => text.includes(term));
}

function rebuildMotionUi() {
  const terms = searchTerms();
  const select = $('clip-select');
  select.innerHTML = '';
  for (const category of demoData.categories) {
    const visible = category.clips.filter((clip) => matchesSearch(clip, terms));
    if (!visible.length) continue;
    const group = document.createElement('optgroup');
    group.label = category.name;
    for (const clip of visible) {
      const option = new Option(`${clip.label} · ${clip.duration.toFixed(1)} s`, clip.name);
      group.append(option);
    }
    select.append(group);
  }
  if (currentClip && matchesSearch(currentClip, terms) && clipByName.has(currentClip.name)) {
    select.value = currentClip.name;
  }

  const list = $('clips');
  list.innerHTML = '';
  let shown = 0;
  for (const category of demoData.categories) {
    const visible = category.clips.filter((clip) => matchesSearch(clip, terms));
    if (!visible.length) continue;
    const heading = document.createElement('div');
    heading.className = 'cat';
    heading.innerHTML = `<span>${escapeHtml(category.name)}</span><span class="cat-en">${escapeHtml(category.name_en)}</span>`;
    list.append(heading);
    for (const clip of visible) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'clip';
      button.dataset.name = clip.name;
      button.setAttribute('role', 'option');
      const failed = clip.evaluation?.failed;
      button.innerHTML = `
        <span class="clip-label-wrap">
          ${failed ? '<span class="fail-dot" title="全库评测判定失败"></span>' : ''}
          <span class="clip-name">${escapeHtml(clip.label)}</span>
        </span>
        <span class="clip-dur">${clip.duration.toFixed(1)} s</span>`;
      button.title = `${clip.name} · ${category.name}`;
      button.onclick = () => selectClip(clip.name, 'showcase');
      list.append(button);
      shown++;
    }
  }
  if (!shown) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = '没有匹配的动作';
    list.append(empty);
  }
  $('motion-count').textContent = terms.length
    ? `${shown} / ${showcaseCount}`
    : `${showcaseCount} 段`;
  syncActiveButtons();
}

function rebuildFailureUi() {
  const pending = demoData.failure_group_pending;
  const failures = demoData.failures;
  const protocol = demoData.failure_protocol;
  const group = $('failure-group');
  group.open = false;
  const stressOnly = !pending && protocol?.kind === 'stress' && protocol.standard_failures === 0;
  $('failure-title').textContent = pending ? '高难候选' : stressOnly ? '压力测试失败' : '失败动作';
  $('failure-select-label').textContent = pending ? '下拉查看高难候选' : '下拉查看失败动作';
  $('failure-note').textContent = pending
    ? '全库评测进行中 · 当前不作为失败结论'
    : stressOnly
      ? `标准全库 0 失败 · 摩擦 ${protocol.friction} + 动作噪声 ${protocol.action_noise}`
      : `来自 ${demoData.workspace_evaluation.evaluated_clips.toLocaleString()} 段真实评测`;
  $('failure-count').textContent = String(failures.length);
  $('failure-count').classList.toggle('pending', pending);
  const select = $('failure-select');
  select.innerHTML = '';
  select.append(new Option(pending ? '选择高难候选…' : '选择失败动作…', ''));
  for (const clip of failures) {
    const suffix = clip.evaluation?.first_failure_seconds != null
      ? ` · ${clip.evaluation.first_failure_seconds.toFixed(2)} s 失败`
      : '';
    select.append(new Option(`${clip.label}${suffix}`, clip.name));
    failureByName.set(clip.name, clip);
  }
  const list = $('failed-clips');
  list.innerHTML = '';
  if (!failures.length) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = pending ? '暂无高难候选' : '完整评测未发现失败动作';
    list.append(empty);
  }
  for (const clip of failures) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'failed-item';
    button.dataset.name = clip.name;
    button.setAttribute('role', 'option');
    const meta = clip.evaluation?.first_failure_seconds != null
      ? `${clip.evaluation.first_failure_seconds.toFixed(2)} s 失败`
      : '待评测';
    button.innerHTML = `
      <span class="clip-name">${escapeHtml(clip.label)}</span>
      <span class="failed-meta">${meta}</span>`;
    button.title = clip.name;
    button.onclick = () => selectClip(clip.name, 'failure');
    list.append(button);
  }
  select.value = currentFailure?.name ?? '';
  syncActiveButtons();
}

function renderEvaluationSummary() {
  const box = $('eval-summary');
  const summary = demoData.workspace_evaluation;
  const pill = $('status-pill');
  if (!summary) {
    pill.className = 'status-pill pending';
    pill.textContent = 'EVAL RUNNING';
    box.innerHTML = `
      <div class="eval-progress">
        Q1 全库 129,514 段动作的最终评测尚未写入页面。当前失败分组只显示高难度候选，
        训练和完整评测完成后会自动替换为真实失败动作及首次失败时间。
      </div>`;
    return;
  }
  pill.className = 'status-pill ready';
  pill.textContent = 'EVAL READY';
  box.innerHTML = `
    <div class="eval-grid">
      <div class="eval-cell"><span>评测动作</span><b>${summary.evaluated_clips.toLocaleString()}</b></div>
      <div class="eval-cell ${summary.n_failed ? 'red' : ''}"><span>失败动作</span><b>${summary.n_failed.toLocaleString()}</b></div>
      <div class="eval-cell"><span>归一化回报</span><b>${summary.norm_return.toFixed(4)}</b></div>
      <div class="eval-cell"><span>平均位置误差</span><b>${(summary.mean_body_position_rmse_m * 1000).toFixed(1)} mm</b></div>
    </div>
    <p class="eval-note">
      完整运行 ${summary.evaluated_clips.toLocaleString()} 段；失败阈值：骨盆高度误差 0.25 m
      或姿态倾角误差 0.8。接近终止边界：${summary.n_margin_over_0p8.toLocaleString()} 段。
    </p>`;
  if (demoData.failure_protocol?.kind === 'stress') {
    box.insertAdjacentHTML('beforeend', `
      <p class="eval-note">
        标准全库失败 ${demoData.failure_protocol.standard_failures} 段；失败下拉中补入了
        摩擦 ${demoData.failure_protocol.friction}、动作噪声 ${demoData.failure_protocol.action_noise}
        压力条件下的真实失败样本。
      </p>`);
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));
}

function syncActiveButtons() {
  const name = currentClip?.name;
  for (const el of document.querySelectorAll('#clips .clip, #failed-clips .failed-item')) {
    const active = el.dataset.name === name;
    el.classList.toggle('active', active);
    el.setAttribute('aria-selected', active ? 'true' : 'false');
  }
  const select = $('clip-select');
  if (currentClip && [...select.options].some((o) => o.value === name)) select.value = name;
  $('failure-select').value = currentFailure?.name ?? '';
}

function updateEvaluationUi(clip) {
  const rec = clip.evaluation;
  const outcome = $('clip-outcome');
  if (!rec) {
    outcome.className = 'outcome neutral';
    outcome.textContent = demoData.failure_group_pending ? '待评测' : '无记录';
    $('margin-val').textContent = '—';
    $('margin-fill').style.width = '0%';
    $('fall-state').textContent = demoData.failure_group_pending ? '等待全库评测' : '—';
    $('fall-state').classList.remove('fell');
    $('rmse-val').textContent = '';
    return;
  }

  outcome.className = `outcome ${rec.failed ? 'failed' : 'success'}`;
  outcome.textContent = rec.failed ? '失败' : '成功';
  const margin = Number(rec.max_termination_margin);
  $('margin-val').textContent = margin.toFixed(2);
  const fillWidth = Math.min(100, margin / 1.5 * 100);
  const fill = $('margin-fill');
  fill.style.width = `${fillWidth}%`;
  fill.style.background = rec.failed ? 'var(--red)' : margin > 0.6 ? '#e5a128' : 'var(--green)';
  if (rec.failed) {
    const t = rec.first_failure_seconds;
    $('fall-state').textContent = t == null ? '终止条件触发' : `第 ${t.toFixed(2)} s 失败`;
    $('fall-state').classList.add('fell');
  } else {
    $('fall-state').textContent = '完整追踪成功';
    $('fall-state').classList.remove('fell');
  }
  $('rmse-val').textContent = `位置 RMSE ${(rec.body_position_rmse_m * 1000).toFixed(0)} mm`;
}

function updatePlayButton() {
  const button = $('btn-play');
  button.classList.toggle('paused', !state.playing);
  button.setAttribute('aria-label', state.playing ? '暂停' : '播放');
}

function setPlaying(playing) {
  state.playing = playing;
  updatePlayButton();
}

function resetCameraForMotion() {
  if (!currentClip) return;
  const root = solidRobot.root.position;
  const target = new THREE.Vector3(root.x, root.y, 0.5);
  const offset = new THREE.Vector3(2.05, -2.4, 0.78);
  controls.target.copy(target);
  camera.position.copy(target).add(offset);
  controls.update();
}

function selectClip(name, source = 'showcase', resetCamera = true) {
  const clip = clipByName.get(name);
  if (!clip) return;
  currentClip = clip;
  currentFailure = failureByName.get(name) ?? null;
  currentSource = source;
  state.time = 0;
  setPlaying(true);
  $('clip-name').textContent = clip.label;
  $('clip-name').title = `${clip.category} · ${clip.name}`;
  $('clip-phase').textContent = clip.category;
  updateEvaluationUi(clip);
  syncActiveButtons();
  const shareUrl = new URL(location.href);
  shareUrl.searchParams.set('clip', name);
  history.replaceState(null, '', shareUrl);
  if (resetCamera) {
    poseRobot(solidRobot, currentClip, 0);
    resetCameraForMotion();
  }
  const active = document.querySelector(`#clips .clip[data-name="${CSS.escape(name)}"]`);
  active?.scrollIntoView({ block: 'nearest' });
}

function nextClip(delta) {
  if (!orderedClips.length) return;
  const index = orderedClips.findIndex((clip) => clip.name === currentClip?.name);
  const next = orderedClips[(index + delta + orderedClips.length) % orderedClips.length];
  selectClip(next.name, failureByName.has(next.name) ? 'failure' : 'showcase');
}

function restart() {
  state.time = 0;
  setPlaying(true);
}

function bindUi() {
  $('clip-select').onchange = (event) => {
    if (event.target.value) selectClip(event.target.value, 'showcase');
    event.target.blur();
  };
  $('failure-select').onchange = (event) => {
    if (event.target.value) selectClip(event.target.value, 'failure');
    event.target.blur();
  };
  $('filter').oninput = rebuildMotionUi;
  $('filter').onkeydown = (event) => {
    if (event.key === 'Enter') {
      const first = demoData.categories.flatMap((c) => c.clips).find((clip) => matchesSearch(clip));
      if (first) selectClip(first.name, 'showcase');
    } else if (event.key === 'Escape') {
      event.target.value = '';
      rebuildMotionUi();
      event.target.blur();
    }
  };
  $('opt-speed').oninput = (event) => {
    state.speed = Number(event.target.value);
    $('out-speed').textContent = `${state.speed.toFixed(2)}×`;
  };
  $('opt-ghost').onchange = (event) => {
    state.ghost = event.target.checked;
    ghostRobot.root.visible = state.ghost;
  };
  $('opt-loop').onchange = (event) => { state.loop = event.target.checked; };
  $('opt-follow').onchange = (event) => { state.follow = event.target.checked; };
  $('opt-rotate').onchange = (event) => {
    state.rotate = event.target.checked;
    controls.autoRotate = state.rotate;
  };
  $('opt-ground').onchange = (event) => { state.groundFix = event.target.checked; };
  $('btn-play').onclick = () => setPlaying(!state.playing);
  $('btn-restart').onclick = restart;
  $('side-open').onclick = () => $('side').classList.add('open');
  $('side-close').onclick = () => $('side').classList.remove('open');

  window.addEventListener('keydown', (event) => {
    const tag = event.target?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || event.ctrlKey || event.metaKey || event.altKey) return;
    const key = event.key.toLowerCase();
    if (key === ' ') {
      setPlaying(!state.playing);
      event.preventDefault();
    } else if (key === 'r') {
      restart();
    } else if (key === 'n' || key === 'arrowdown') {
      nextClip(1);
      event.preventDefault();
    } else if (key === 'b' || key === 'arrowup') {
      nextClip(-1);
      event.preventDefault();
    } else if (key === 'g') {
      $('opt-ghost').checked = !$('opt-ghost').checked;
      $('opt-ghost').onchange({ target: $('opt-ghost') });
    } else if (key === 'l') {
      $('opt-loop').checked = !$('opt-loop').checked;
      $('opt-loop').onchange({ target: $('opt-loop') });
    } else if (key === 'f') {
      $('opt-follow').checked = !$('opt-follow').checked;
      $('opt-follow').onchange({ target: $('opt-follow') });
    } else if (key === 'a') {
      $('opt-rotate').checked = !$('opt-rotate').checked;
      $('opt-rotate').onchange({ target: $('opt-rotate') });
    } else if (key === 'c') {
      $('opt-ground').checked = !$('opt-ground').checked;
      $('opt-ground').onchange({ target: $('opt-ground') });
    } else if (key === '/') {
      $('filter').focus();
      event.preventDefault();
    }
  });

  let resumeAfterHidden = false;
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      resumeAfterHidden = state.playing;
      setPlaying(false);
    } else if (resumeAfterHidden) {
      setPlaying(true);
      resumeAfterHidden = false;
    }
  });
}

function renderFrame(now) {
  requestAnimationFrame(renderFrame);
  if (!state.ready || !currentClip) return;
  const dt = Math.min(0.1, Math.max(0, (now - state.lastFrame) / 1000 || 0));
  state.lastFrame = now;
  const duration = currentClip.frames / demoData.control_fps;

  if (state.playing) {
    state.time += dt * state.speed;
    if (state.time >= duration) {
      if (state.loop) {
        state.time %= duration;
      } else {
        state.time = duration;
        setPlaying(false);
      }
    }
  }

  poseRobot(solidRobot, currentClip, state.time, false);
  if (state.ghost) poseRobot(ghostRobot, currentClip, state.time, true);

  const root = solidRobot.root.position;
  if (state.follow) {
    tmpVec.set(root.x, root.y, 0.5).sub(controls.target).multiplyScalar(0.07);
    controls.target.add(tmpVec);
    camera.position.add(tmpVec);
  }
  controls.update(dt);
  renderer.render(scene, camera);

  const ratio = Math.min(1, Math.max(0, state.time / duration));
  $('clip-progress').style.width = `${ratio * 100}%`;
  $('clip-time').textContent = `${state.time.toFixed(2)} / ${duration.toFixed(2)} s`;
  $('clip-phase').textContent = state.playing
    ? currentClip.category
    : ratio >= 1 ? '播放结束' : '已暂停';
}

async function boot() {
  setLoad(0.04, '正在加载 Q1 视觉模型…');
  const [modelResponse, modelMetaResponse, demoResponse, motionResponse] = await Promise.all([
    fetchChecked('./assets/q1_model.bin', 'Q1 模型二进制'),
    fetchChecked('./assets/q1_model.json', 'Q1 模型描述'),
    fetchChecked('./assets/demo.json', '动作目录'),
    fetchChecked('./assets/q1_motions.bin', '动作数据'),
  ]);
  setLoad(0.24, '正在解析 Q1 模型与动作数据…');
  const [modelBin, modelJson, demoJson, motionBin] = await Promise.all([
    modelResponse.arrayBuffer(),
    modelMetaResponse.json(),
    demoResponse.json(),
    motionResponse.arrayBuffer(),
  ]);
  modelAssets = modelJson;
  demoData = demoJson;
  motionBuffer = new Float32Array(motionBin);
  const mainMotionCount = demoData.categories.reduce((count, category) => count + category.clips.length, 0);
  setLoad(0.58, `正在加载 Q1 模型与 ${mainMotionCount} 段动作…`);

  setupThree();
  const geometries = cachedGeometryBuilder(modelAssets, modelBin);
  solidRobot = createRobot(modelAssets, geometries, false);
  ghostRobot = createRobot(modelAssets, geometries, true);
  ghostRobot.root.visible = false;
  scene.add(ghostRobot.root, solidRobot.root);

  flattenDemo();
  bindUi();
  rebuildMotionUi();
  rebuildFailureUi();
  renderEvaluationSummary();
  $('about').textContent = `Q1：${demoData.dof} 自由度 · ${demoData.library_motion_count.toLocaleString()} 段动作库 · ${demoData.library_frame_count.toLocaleString()} 帧 @ ${demoData.control_fps} Hz`;

  const requested = new URLSearchParams(location.search).get('clip');
  const initial = clipByName.has(requested) ? requested : demoData.default_clip;
  state.ready = true;
  state.lastFrame = performance.now();
  selectClip(initial, failureByName.has(initial) ? 'failure' : 'showcase');
  updatePlayButton();
  requestAnimationFrame(renderFrame);
  setLoad(1, '加载完成');
  setTimeout(() => $('loading').classList.add('done'), 180);
  window.q1Demo.readyResolve();
}

let readyResolve;
const ready = new Promise((resolve) => { readyResolve = resolve; });
window.q1Demo = {
  ready,
  readyResolve,
  state: () => currentClip && {
    clip: currentClip.name,
    label: currentClip.label,
    time: state.time,
    playing: state.playing,
    speed: state.speed,
    groundFix: state.groundFix,
    duration: currentClip.duration,
    evaluation: currentClip.evaluation,
    assessmentReady: !demoData.failure_group_pending,
  },
  clips: () => ({
    showcase: demoData.categories.flatMap((c) => c.clips.map((x) => x.name)),
    failures: demoData.failures.map((x) => x.name),
  }),
  clip: (name) => selectClip(name, failureByName.has(name) ? 'failure' : 'showcase'),
  next: () => nextClip(1),
  prev: () => nextClip(-1),
  set: (key, value) => {
    if (key === 'time') state.time = Number(value);
    else if (key in state) state[key] = value;
  },
  restart,
};

$('load-retry').onclick = () => location.reload();
window.addEventListener('error', (event) => {
  if (!state.ready) fail(event.message || '未知脚本错误');
});
window.addEventListener('unhandledrejection', (event) => {
  if (!state.ready) fail(String(event.reason?.message || event.reason));
});

boot().catch((error) => fail(error?.message || String(error)));
