// Visor de nubes de puntos (three.js r160, sin dependencias externas).
// Convención de entrada: sistema de la cámara izquierda de OpenCV (x derecha, y abajo, z adelante).
// Para mostrarlas se convierte a la de three.js (x, -y, -z), de modo que la vista inicial
// coincide con la de la foto.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { PLYLoader } from 'three/addons/PLYLoader.js';

// Colores (foto y paletas) ya en sRGB: sin gestión de color de three.js
THREE.ColorManagement.enabled = false;

const $ = (id) => document.getElementById(id);
const estado = { rango: 0.15, tam: 2.5, color: 'rgb', medir: false, sincronizar: true, manifest: null };
const paneles = [];

// ---------- utilidades ----------
function turbo(t) { // aproximación polinómica de la paleta Turbo
  t = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, g, b].map((v) => Math.min(1, Math.max(0, v)));
}

function percentil(arr, p) {
  const s = Float32Array.from(arr).sort();
  return s[Math.floor((s.length - 1) * p)];
}

function aviso(msg) {
  const el = $('aviso');
  el.textContent = msg || '';
  el.style.display = msg ? 'block' : 'none';
}

function formatoDist(d, unidades) {
  if (unidades === 'm') return `<b>${(d * 1000).toFixed(1)} mm</b> (${d.toFixed(4)} m)`;
  return `<b>${d.toFixed(4)}</b> unidades (escala arbitraria)`;
}

// ---------- panel ----------
class Panel {
  constructor(el) {
    this.el = el;
    this.i = Number(el.dataset.i);
    el.innerHTML = `
      <div class="barra">
        <select class="sel-par" title="Par estéreo"></select>
        <select class="sel-modelo" title="Modelo"></select>
      </div>
      <div class="medida"></div>
      <div class="info"></div>
      <div class="cargando">Cargando…</div>`;
    this.selPar = el.querySelector('.sel-par');
    this.selModelo = el.querySelector('.sel-modelo');
    this.info = el.querySelector('.info');
    this.medidaEl = el.querySelector('.medida');
    this.cargandoEl = el.querySelector('.cargando');

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x262a31);
    // Los colores de los vértices ya están en sRGB (vienen de la foto): sin conversión extra
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    el.prepend(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.001, 1000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.addEventListener('change', () => this.alCambiarCamara());

    this.puntos = null;
    this.unidades = 'm';
    this.marcas = [];
    this.grupoMedida = new THREE.Group();
    this.scene.add(this.grupoMedida);
    this.raycaster = new THREE.Raycaster();

    this.selPar.addEventListener('change', () => this.rellenarModelos());
    this.selModelo.addEventListener('change', () => this.cargarSeleccion());
    this.configurarClics();
    this.configurarArrastre();
  }

  // --- selección desde manifest ---
  rellenarPares(pares, porDefecto) {
    this.selPar.innerHTML = pares.map((p) => `<option>${p}</option>`).join('');
    if (porDefecto) this.selPar.value = porDefecto;
  }

  rellenarModelos(porDefecto) {
    const nubes = estado.manifest.nubes.filter((n) => n.par === this.selPar.value);
    const previo = porDefecto || this.selModelo.value;
    this.selModelo.innerHTML = nubes.map((n) => `<option value="${n.modelo}">${n.etiqueta}</option>`).join('');
    if (nubes.some((n) => n.modelo === previo)) this.selModelo.value = previo;
    this.cargarSeleccion();
  }

  async cargarSeleccion() {
    const n = estado.manifest.nubes.find((x) => x.par === this.selPar.value && x.modelo === this.selModelo.value);
    if (!n) return;
    this.cargandoEl.style.display = 'flex';
    try {
      const resp = await fetch(`data/${n.archivo}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const N = n.puntos;
      const pos = new Float32Array(buf, 0, N * 3);
      const col = new Uint8Array(buf, N * 12, N * 3);
      const colF = new Float32Array(N * 3);
      for (let k = 0; k < N * 3; k++) colF[k] = col[k] / 255;
      this.ponerNube(pos, colF, n.unidades, `${n.etiqueta} · par ${n.par} · ${N.toLocaleString('es')} puntos · ${n.nota}`);
    } catch (e) {
      aviso(`No se pudo cargar data/${n.archivo}: ${e.message}`);
    } finally {
      this.cargandoEl.style.display = 'none';
    }
  }

  // --- geometría ---
  ponerNube(posCV, colores, unidades, texto) {
    const N = posCV.length / 3;
    const pos = new Float32Array(N * 3);
    for (let k = 0; k < N; k++) {           // OpenCV -> three.js
      pos[3 * k] = posCV[3 * k];
      pos[3 * k + 1] = -posCV[3 * k + 1];
      pos[3 * k + 2] = -posCV[3 * k + 2];
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.userData.rgb = colores;
    geo.userData.zcv = posCV.filter((_, k) => k % 3 === 2);
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    geo.computeBoundingSphere();

    if (this.puntos) { this.scene.remove(this.puntos); this.puntos.geometry.dispose(); this.puntos.material.dispose(); }
    const mat = new THREE.PointsMaterial({ size: estado.tam, sizeAttenuation: false, vertexColors: true });
    this.puntos = new THREE.Points(geo, mat);
    this.scene.add(this.puntos);
    this.unidades = unidades;
    this.info.textContent = texto;
    this.aplicarColor();
    this.limpiarMedida();
    this.vistaCamara();
  }

  aplicarColor() {
    if (!this.puntos) return;
    const geo = this.puntos.geometry;
    const out = geo.getAttribute('color');
    if (estado.color === 'rgb') {
      out.array.set(geo.userData.rgb);
    } else {
      // Escala centrada en la mediana (la viga): ±rango. Azul = lejos, rojo = cerca.
      const z = geo.userData.zcv;
      const zm = percentil(z, 0.5);
      const lo = zm * (1 - estado.rango), hi = zm * (1 + estado.rango);
      for (let k = 0; k < z.length; k++) out.array.set(turbo(1 - (z[k] - lo) / (hi - lo || 1)), 3 * k);
    }
    out.needsUpdate = true;
  }

  vistaCamara() {
    if (!this.puntos) return;
    // Mirar de frente (misma orientación que la cámara izquierda) al centro de la nube,
    // a la distancia necesaria para que quepa entera.
    // Solo se usan los puntos cercanos a la profundidad mediana (la viga), no el fondo lejano.
    const geo = this.puntos.geometry;
    const p = geo.getAttribute('position').array;
    const zcv = geo.userData.zcv;
    const zm = percentil(zcv, 0.5);
    const xsL = [], ysL = [];
    for (let k = 0; k < zcv.length; k++) {
      if (Math.abs(zcv[k] - zm) < 0.3 * zm) { xsL.push(p[3 * k]); ysL.push(p[3 * k + 1]); }
    }
    const xs = Float32Array.from(xsL), ys = Float32Array.from(ysL);
    const x0 = percentil(xs, 0.02), x1 = percentil(xs, 0.98);
    const y0 = percentil(ys, 0.02), y1 = percentil(ys, 0.98);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const tanV = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const dist = 1.1 * Math.max((y1 - y0) / 2 / tanV, (x1 - x0) / 2 / (tanV * this.camera.aspect));
    this.controls.target.set(cx, cy, -zm);
    this.camera.position.set(cx, cy, -zm + dist);
    this.camera.near = zm / 1000; this.camera.far = zm * 100;
    this.camera.updateProjectionMatrix();
    this.sincronizando = true;   // reencuadrar no debe mover el otro panel
    this.controls.update();
    this.sincronizando = false;
  }

  // --- medición ---
  configurarClics() {
    let abajo = null;
    const c = this.renderer.domElement;
    c.addEventListener('pointerdown', (e) => { abajo = [e.clientX, e.clientY]; });
    c.addEventListener('pointerup', (e) => {
      if (!estado.medir || !abajo || e.button !== 0) return;
      if (Math.hypot(e.clientX - abajo[0], e.clientY - abajo[1]) > 4) return; // fue un arrastre
      this.elegirPunto(e);
    });
  }

  elegirPunto(e) {
    if (!this.puntos) return;
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const dist = this.camera.position.distanceTo(this.controls.target);
    this.raycaster.params.Points.threshold = dist * 0.004 * estado.tam / 2;
    const hits = this.raycaster.intersectObject(this.puntos);
    if (!hits.length) return;
    // el más cercano al rayo entre los primeros impactos
    hits.sort((a, b) => a.distanceToRay - b.distanceToRay || a.distance - b.distance);
    const idx = hits[0].index;
    const p = new THREE.Vector3().fromBufferAttribute(this.puntos.geometry.getAttribute('position'), idx);

    if (this.marcas.length >= 2) this.limpiarMedida();
    this.marcas.push(p);
    const esfera = new THREE.Mesh(new THREE.SphereGeometry(dist * 0.006, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0xf0b34a, depthTest: false }));
    esfera.renderOrder = 10;
    esfera.position.copy(p);
    this.grupoMedida.add(esfera);

    if (this.marcas.length === 2) {
      const [a, b] = this.marcas;
      const linea = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]),
        new THREE.LineBasicMaterial({ color: 0xf0b34a, depthTest: false }));
      linea.renderOrder = 10;
      this.grupoMedida.add(linea);
      const d = a.distanceTo(b);
      const dz = Math.abs(a.z - b.z);
      this.medidaEl.innerHTML = `Distancia: ${formatoDist(d, this.unidades)}<br>
        <span style="color:var(--muted)">ΔZ (profundidad): ${this.unidades === 'm' ? (dz * 1000).toFixed(1) + ' mm' : dz.toFixed(4)}</span>`;
    } else {
      this.medidaEl.innerHTML = 'Elige el segundo punto…';
    }
    this.medidaEl.style.display = 'block';
  }

  limpiarMedida() {
    this.marcas = [];
    for (const o of [...this.grupoMedida.children]) { o.geometry.dispose(); o.material.dispose(); this.grupoMedida.remove(o); }
    this.medidaEl.style.display = 'none';
  }

  // --- PLY arrastrado ---
  configurarArrastre() {
    this.el.addEventListener('dragover', (e) => { e.preventDefault(); this.el.classList.add('drop'); });
    this.el.addEventListener('dragleave', () => this.el.classList.remove('drop'));
    this.el.addEventListener('drop', (e) => {
      e.preventDefault(); this.el.classList.remove('drop');
      const f = e.dataTransfer.files[0];
      if (f) this.cargarPLY(f);
    });
  }

  async cargarPLY(fichero) {
    this.cargandoEl.style.display = 'flex';
    try {
      const geo = new PLYLoader().parse(await fichero.arrayBuffer());
      const pos = geo.getAttribute('position').array;
      const N = pos.length / 3;
      const c = geo.getAttribute('color');
      const col = c ? Float32Array.from(c.array) : new Float32Array(N * 3).fill(0.85);
      this.ponerNube(Float32Array.from(pos), col, 'm',
        `${fichero.name} · ${N.toLocaleString('es')} puntos · unidades del fichero (se asumen metros)`);
      aviso('');
    } catch (e) {
      aviso(`No se pudo leer ${fichero.name}: ${e.message}`);
    } finally {
      this.cargandoEl.style.display = 'none';
    }
  }

  // --- render ---
  alCambiarCamara() {
    if (!estado.sincronizar || this.sincronizando) return;
    for (const otro of paneles) {
      if (otro === this || otro.el.classList.contains('oculto')) continue;
      if (!otro.puntos || otro.unidades !== this.unidades || this.unidades !== 'm') continue; // escalas distintas
      otro.sincronizando = true;
      otro.camera.position.copy(this.camera.position);
      otro.controls.target.copy(this.controls.target);
      otro.controls.update();
      otro.sincronizando = false;
    }
  }

  redimensionar() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  dibujar() {
    if (this.el.classList.contains('oculto')) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// ---------- arranque ----------
document.querySelectorAll('.panel').forEach((el) => paneles.push(new Panel(el)));

function redimensionarTodo() { paneles.forEach((p) => p.redimensionar()); }
new ResizeObserver(redimensionarTodo).observe($('paneles'));

$('comparar').addEventListener('change', (e) => {
  $('paneles').classList.toggle('doble', e.target.checked);
  paneles[1].el.classList.toggle('oculto', !e.target.checked);
  redimensionarTodo();
});
$('sincronizar').addEventListener('change', (e) => { estado.sincronizar = e.target.checked; });
$('color').addEventListener('change', (e) => {
  estado.color = e.target.value;
  $('grupo-rango').style.display = estado.color === 'z' ? 'flex' : 'none';
  paneles.forEach((p) => p.aplicarColor());
});
$('rango').addEventListener('input', (e) => {
  estado.rango = Number(e.target.value) / 100;
  $('rango-val').textContent = `±${e.target.value} %`;
  paneles.forEach((p) => p.aplicarColor());
});
$('tam').addEventListener('input', (e) => {
  estado.tam = Number(e.target.value);
  paneles.forEach((p) => { if (p.puntos) p.puntos.material.size = estado.tam; });
});
$('medir').addEventListener('click', (e) => {
  estado.medir = !estado.medir;
  e.currentTarget.classList.toggle('activo', estado.medir);
  if (!estado.medir) paneles.forEach((p) => p.limpiarMedida());
});
$('vista').addEventListener('click', () => paneles.forEach((p) => p.vistaCamara()));
$('fichero').addEventListener('change', (e) => { if (e.target.files[0]) paneles[0].cargarPLY(e.target.files[0]); });
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === 'r' || e.key === 'R') paneles.forEach((p) => p.vistaCamara());
  if (e.key === 'Escape') paneles.forEach((p) => p.limpiarMedida());
});

(async () => {
  try {
    const r = await fetch('data/manifest.json');
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    estado.manifest = await r.json();
  } catch (e) {
    aviso(location.protocol === 'file:'
      ? 'Abre el visor con ./ejecutar.sh (los navegadores bloquean la carga de datos desde file://). Puedes arrastrar un .ply igualmente.'
      : 'No hay datos: ejecuta preparar_nubes.py (o ./ejecutar.sh). Puedes arrastrar un .ply a un panel.');
    return;
  }
  // Parámetros opcionales en la URL: ?par=0685&a=s2m2&b=defom&comparar=1&color=z
  const q = new URLSearchParams(location.search);
  if (q.get('comparar') === '1') { $('comparar').checked = true; $('comparar').dispatchEvent(new Event('change')); }
  if (q.get('color') === 'z') { $('color').value = 'z'; estado.color = 'z'; $('grupo-rango').style.display = 'flex'; }
  const pares = [...new Set(estado.manifest.nubes.map((n) => n.par))];
  const par = q.get('par') && pares.includes(q.get('par')) ? q.get('par') : (pares.includes('0685') ? '0685' : pares[0]);
  paneles[0].rellenarPares(pares, par);
  paneles[1].rellenarPares(pares, par);
  redimensionarTodo();
  paneles[0].rellenarModelos(q.get('a') || 's2m2');
  paneles[1].rellenarModelos(q.get('b') || 'foundationstereo');
})();

redimensionarTodo();
(function bucle() { requestAnimationFrame(bucle); paneles.forEach((p) => p.dibujar()); })();
