// Each entry draws one interactive figure into the element it is given.
const W = 600, H = 300, P = 34;

function frame(el, [x0, x1], [y0, y1], label) {
  const X = x => P + (x - x0) / (x1 - x0) * (W - 2 * P);
  const Y = y => H - P - (y - y0) / (y1 - y0) * (H - 2 * P);
  const box = document.createElement('div');
  el.append(box);
  const line = (pts, c = 'var(--accent)', w = 3) =>
    `<polyline fill="none" stroke="${c}" stroke-width="${w}" points="${pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(' ')}"/>`;
  const dot = (x, y, c = 'var(--warm)', r = 6) => `<circle cx="${X(x)}" cy="${Y(y)}" r="${r}" fill="${c}"/>`;
  const curve = (f, c, w) => line(Array.from({ length: 121 }, (_, i) => { const x = x0 + (x1 - x0) * i / 120; return [x, f(x)]; }), c, w);
  const text = (s, x, y, a = 'start', c = 'var(--dim)') => `<text x="${x}" y="${y}" text-anchor="${a}" font-size="24" fill="${c}">${s}</text>`;
  const draw = (body, xl = '', yl = '') => {
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}">
      <clipPath id="clip"><rect x="${P}" y="0" width="${W - 2 * P}" height="${H - P}"/></clipPath>
      <path d="M${P} 10V${H - P}H${W - 10}" fill="none" stroke="var(--line)" stroke-width="2"/>
      ${text(xl, W - 12, H - 8, "end")}${text(yl, P + 8, 28)}<g clip-path="url(#clip)">${body}</g></svg>`;
  };
  return { line, dot, curve, draw, X, Y, text };
}
function slider(el, name, min, max, step, value, fn, show = v => v) {
  const l = document.createElement('label');
  l.innerHTML = `<span>${name}</span><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"><output>${show(value)}</output>`;
  const [, i, o] = l.children;
  i.oninput = () => { o.textContent = show(Number(i.value)); fn(); };
  el.append(l);
  return { get v() { return Number(i.value); } };
}
function say(el) {
  const p = document.createElement('p');
  p.className = 'say';
  el.append(p);
  return s => { p.innerHTML = s; };
}
function buttons(el, ...defs) {
  const r = document.createElement('div');
  r.className = 'row';
  for (const [t, fn] of defs) { const b = document.createElement('button'); b.textContent = t; b.onclick = fn; r.append(b); }
  el.append(r);
}
export function solve(A, b) { // Gaussian elimination with pivoting
  const M = A.map((r, i) => [...r, b[i]]), n = b.length;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}
const big = v => new Intl.NumberFormat('en', { notation: 'compact' }).format(10 ** v);
const sig = z => 1 / (1 + Math.exp(-z));

export const viz = {
  line(el) {
    const pts = [[1, 2.2], [2, 2.9], [3, 4.6], [4, 4.7], [5, 6.4], [6, 6.6]];
    const f = frame(el, [0, 7], [0, 9], 'Six points with an adjustable line and its errors');
    const up = () => {
      const g = x => w.v * x + b.v;
      const mse = pts.reduce((s, [x, y]) => s + (g(x) - y) ** 2, 0) / pts.length;
      f.draw(pts.map(([x, y]) => f.line([[x, y], [x, g(x)]], 'var(--warm)', 2)).join('') + f.curve(g) + pts.map(p => f.dot(...p)).join(''), 'x', 'y');
      out(`MSE = <b>${mse.toFixed(3)}</b>. ${mse < .1 ? 'That is close to the best any line can do.' : 'Move the sliders to shrink the orange error lines.'}`);
    };
    const w = slider(el, 'weight w', -1, 2, .05, 0, up), b = slider(el, 'bias b', 0, 6, .1, 2, up), out = say(el);
    up();
  },
  ridge(el) {
    const tr = [[-.95, -.55], [-.7, -.95], [-.45, -.5], [-.2, -.45], [.05, .35], [.3, .5], [.6, 1.1], [.9, .35]];
    const truth = x => Math.sin(2.4 * x);
    const f = frame(el, [-1, 1], [-2, 2], 'A degree 7 curve fitted to eight points');
    const up = () => {
      const lam = L.v === -6 ? 0 : 10 ** L.v, D = 8, row = x => Array.from({ length: D }, (_, k) => x ** k);
      const A = Array.from({ length: D }, (_, i) => Array.from({ length: D }, (_, j) => tr.reduce((s, [x]) => s + x ** (i + j), 0) + (i === j && i ? lam : 0)));
      const w = solve(A, Array.from({ length: D }, (_, i) => tr.reduce((s, [x, y]) => s + y * x ** i, 0)));
      const g = x => row(x).reduce((s, v, i) => s + v * w[i], 0);
      const err = ps => ps.reduce((s, [x, y]) => s + (g(x) - y) ** 2, 0) / ps.length;
      const test = Array.from({ length: 39 }, (_, i) => [-.95 + i * .05, truth(-.95 + i * .05)]);
      f.draw(f.curve(truth, 'var(--dim)', 1.5) + f.curve(g) + tr.map(p => f.dot(...p)).join(''), 'x', 'y');
      out(`λ = ${lam ? Number(lam.toPrecision(2)) : 0}. Training MSE <b>${err(tr).toFixed(3)}</b>, MSE on unseen points <b>${err(test).toFixed(3)}</b>. The thin line is the true pattern.`);
    };
    const L = slider(el, 'penalty λ', -6, 2, .25, -6, up, v => v === -6 ? 0 : Number((10 ** v).toPrecision(2))), out = say(el);
    up();
  },
  gd(el) {
    const f = frame(el, [-2, 8], [0, 26], 'Loss curve with gradient descent steps'), loss = w => (w - 3) ** 2;
    let path = [-1];
    const up = () => {
      const w = path.at(-1);
      f.draw(f.curve(loss, 'var(--dim)', 2) + f.line(path.map(p => [p, loss(p)]), 'var(--accent)', 2) + path.map(p => f.dot(p, loss(p), 'var(--accent)', 4)).join('') + f.dot(w, loss(w), 'var(--warm)', 8), 'weight w', 'loss');
      out(`Step ${path.length - 1}: w = <b>${w.toFixed(3)}</b>, slope = ${(2 * (w - 3)).toFixed(2)}, loss = ${loss(w).toFixed(3)}. ${loss(w) > 26 ? 'It has flown off the chart: the learning rate is too big.' : loss(w) < .001 ? 'Converged.' : ''}`);
    };
    const reset = () => { path = [-1]; up(); };
    const lr = slider(el, 'learning rate', .02, 1.1, .02, .1, reset);
    const go = n => { while (n-- && Math.abs(path.at(-1)) < 1e6) path.push(path.at(-1) - lr.v * 2 * (path.at(-1) - 3)); up(); };
    buttons(el, ['1 step', () => go(1)], ['10 steps', () => go(10)], ['Reset', reset]);
    const out = say(el);
    up();
  },
  neuron(el) {
    const f = frame(el, [-6, 6], [-.05, 1.05], 'Output of one sigmoid neuron');
    const up = () => {
      f.draw(f.line([[-6, .5], [6, .5]], 'var(--line)', 1.5) + f.curve(x => sig(w.v * x + b.v)) + (w.v ? f.dot(-b.v / w.v, .5) : ''), 'input x', 'output');
      out(w.v ? `The output crosses 0.5 at x = −b/w = <b>${(-b.v / w.v).toFixed(2)}</b>. A bigger |w| makes the switch sharper.` : 'With w = 0 the input is ignored and the output is flat.');
    };
    const w = slider(el, 'weight w', -4, 4, .25, 1, up), b = slider(el, 'bias b', -6, 6, .25, 0, up), out = say(el);
    up();
  },
  relu(el) {
    const t = x => Math.sin(x * 1.6) + .3 * x, f = frame(el, [0, 6], [-1.5, 3.5], 'Straight pieces approximating a curve');
    const up = () => {
      const k = Array.from({ length: n.v + 1 }, (_, i) => [6 * i / n.v, t(6 * i / n.v)]);
      const g = x => { const i = Math.min(Math.floor(x / 6 * n.v), n.v - 1), [a, ya] = k[i], [b, yb] = k[i + 1]; return ya + (yb - ya) * (x - a) / (b - a); };
      let e = 0; for (let i = 0; i <= 200; i++) e += (g(i * .03) - t(i * .03)) ** 2 / 201;
      f.draw(f.curve(t, 'var(--dim)', 2) + f.line(k) + k.slice(0, -1).map(p => f.dot(...p, 'var(--warm)', 5)).join(''), 'x', 'y');
      out(`${n.v} ReLU unit${n.v > 1 ? 's' : ''} give${n.v > 1 ? '' : 's'} ${n.v} straight piece${n.v > 1 ? 's' : ''} here. MSE against the curve: <b>${e.toFixed(3)}</b>. Each dot is where one unit switches on.`);
    };
    const n = slider(el, 'hidden units', 1, 16, 1, 1, up), out = say(el);
    up();
  },
  backprop(el) {
    const box = document.createElement('div'), x = 2, y = 1;
    el.append(box);
    const up = () => {
      const z = w.v * x + b.v, a = Math.max(0, z), L = (a - y) ** 2, da = 2 * (a - y), dz = z > 0 ? da : 0;
      const cell = (n, v, g) => `<tr><td>${n}</td><td>${v.toFixed(2)}</td><td>${g}</td></tr>`;
      box.innerHTML = `<table><tr><th>Quantity</th><th>Forward ↓</th><th>Backward ↑ (∂L/∂·)</th></tr>
        ${cell('z = w·2 + b', z, `${da.toFixed(2)} × ${z > 0 ? 1 : 0} = <b>${dz.toFixed(2)}</b>`)}${cell('a = ReLU(z)', a, `2(a − 1) = <b>${da.toFixed(2)}</b>`)}${cell('L = (a − 1)²', L, '1')}</table>`;
      out(`So ∂L/∂w = ${dz.toFixed(2)} × 2 = <b>${(dz * x).toFixed(2)}</b> and ∂L/∂b = <b>${dz.toFixed(2)}</b>. ${z <= 0 ? 'z is not positive, so ReLU blocks the gradient and this neuron learns nothing here.' : ''}`);
    };
    const w = slider(el, 'weight w', -2, 2, .1, 1, up), b = slider(el, 'bias b', -2, 2, .1, .5, up), out = say(el);
    up();
  },
  batch(el) {
    const N = 64, data = Array.from({ length: N }, (_, i) => { const x = -1 + 2 * i / (N - 1); return [x, 2 * x + Math.sin(i * 12.9898) * .9]; });
    const best = data.reduce((s, [x, y]) => s + x * y, 0) / data.reduce((s, [x]) => s + x * x, 0);
    const f = frame(el, [0, 60], [-.5, 3.5], 'Weight value over training steps');
    const up = () => {
      let w = 0, seed = 7; const path = [[0, 0]], B = 2 ** e.v;
      const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
      for (let s = 1; s <= 60; s++) {
        let g = 0;
        for (let k = 0; k < B; k++) { const [x, y] = data[B === N ? k : Math.floor(rnd() * N)]; g += 2 * (w * x - y) * x / B; }
        path.push([s, w -= lr.v * g]);
      }
      f.draw(f.line([[0, best], [60, best]], 'var(--dim)', 1.5) + f.line(path), 'training step', 'weight w');
      out(`Batch size <b>${B}</b>: 60 steps read ${60 * B} examples. ${B < 8 ? 'Cheap steps, but a noisy path.' : B === N ? 'Smooth path, but every step reads all the data.' : 'A mix of cheap and smooth.'}`);
    };
    const e = slider(el, 'batch size', 0, 6, 1, 0, up, v => 2 ** v), lr = slider(el, 'learning rate', .02, 1, .02, .3, up), out = say(el);
    up();
  },
  target(el) {
    const up = () => {
      const m = Math.round(10 ** c.v), v = Math.round(10 ** u.v), s = Math.log2(v / m);
      out(`Channel normally gets <b>${m.toLocaleString()}</b>, this video got <b>${v.toLocaleString()}</b>.<br>Target = log₂(${(v / m).toPrecision(3)}) = <b>${s.toFixed(2)}</b>. ${Math.abs(s) < .5 ? 'About normal for this channel.' : s > 0 ? 'A hit for this channel.' : 'Below normal for this channel.'}`);
    };
    const c = slider(el, 'usual views', 3, 7, .1, 5, up, big), u = slider(el, 'this video', 3, 7, .1, 5.6, up, big), out = say(el);
    up();
  },
};
