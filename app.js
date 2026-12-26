import { lessons } from './lessons.js';
import { schedule, dueIds, check, progress } from './core.js';
import { viz } from './viz.js';

const KEY = 'descent-state';
const SESSION = 20;
const main = document.getElementById('main');
const questions = new Map(lessons.flatMap(l => l.qs.map(q => [q.id, q])));

const load = () => ({ attempts: [], marks: {}, notes: {}, ...JSON.parse(localStorage.getItem(KEY) || '{}') });
// Re-read before every write so a second open tab cannot overwrite newer progress.
function save(change) {
  const s = load();
  change(s);
  try { localStorage.setItem(KEY, JSON.stringify(s)); }
  catch (e) { alert('Your progress could not be saved on this device: ' + e.message); }
}

function el(tag, props = {}, ...kids) {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
}
const html = (s, tag = 'div') => el(tag, { innerHTML: s }); // only ever used with our own lesson text
const due = () => dueIds(load().attempts, Date.now()).filter(id => questions.has(id));

function home() {
  const s = load();
  const rows = lessons.map(l => ({ l, p: progress(l, s.attempts, s.marks) }));
  const next = rows.find(r => !r.p.done);
  const n = due().length;
  const upcoming = [...schedule(s.attempts).values()].length;
  main.append(el('h1', { textContent: next ? next.l.title : 'All lessons finished' }),
    el('p', { className: 'dim', textContent: next ? next.l.goal : 'Keep the reviews going, then build the predictor.' }));
  const row = el('div', { className: 'row' });
  if (next) row.append(el('a', { className: 'btn primary', href: `#/l/${next.l.id}`, textContent: next.p.got ? 'Continue lesson' : 'Start lesson' }));
  if (n) row.append(el('a', { className: 'btn', href: '#/review', textContent: `Review ${n} due` }));
  main.append(row);
  if (!n) main.append(el('p', { className: 'dim', textContent: upcoming ? 'No reviews due right now.' : 'Questions you answer come back here for review.' }));
  main.append(el('h2', { textContent: 'Lessons' }));
  const list = el('ol', { className: 'lessons' });
  for (const { l, p } of rows)
    list.append(el('li', {}, el('a', { href: `#/l/${l.id}`, className: p.done ? 'done' : '' },
      el('span', { className: 'n', textContent: l.id }), el('span', { textContent: l.title }),
      el('span', { className: 'p', textContent: p.done ? 'Done' : `${p.got}/${p.total}` }))));
  main.append(list);
}

function question(q, after, seen = false) {
  const box = el('section', { className: 'q' });
  const result = el('div', { role: 'status' });
  const form = el('form');
  const answer = (value, chosen) => {
    const ok = check(q, value);
    save(s => s.attempts.push({ q: q.id, ok, t: Date.now() }));
    for (const c of form.querySelectorAll('button, input')) c.disabled = true;
    if (q.opts) {
      form.querySelector(`[data-i="${q.a}"]`).classList.add('right');
      if (!ok) chosen.classList.add('wrong');
    }
    result.append(el('p', { className: `verdict ${ok ? 'ok' : 'no'}`,
      innerHTML: ok ? 'Correct' : `Not quite. Answer: ${q.opts ? q.opts[q.a] : q.a[0]}` }), html(q.why, 'p'));
    after?.(ok, box);
  };
  if (q.opts) {
    const order = q.opts.map((_, i) => i).sort(() => Math.random() - .5);
    for (const i of order) {
      const b = el('button', { type: 'button', className: 'opt', innerHTML: `<span>${q.opts[i]}</span>` });
      b.dataset.i = i;
      b.onclick = () => answer(i, b);
      form.append(b);
    }
    form.onsubmit = e => e.preventDefault();
  } else {
    const input = el('input', { autocomplete: 'off', autocapitalize: 'off', spellcheck: false });
    input.setAttribute('aria-label', 'Your answer');
    form.append(el('div', { className: 'typed' }, input, el('button', { textContent: 'Check' })));
    form.onsubmit = e => { e.preventDefault(); if (input.value.trim()) answer(input.value); };
  }
  if (seen) box.append(el('p', { className: 'dim', textContent: 'You got this right before ✓' }));
  box.append(html(q.q), form, result);
  return box;
}

async function exercise(l, slot) {
  const get = async dir => {
    const r = await fetch(`${dir}/${l.ex}.py`);
    if (!r.ok) throw new Error(r.status);
    return r.text();
  };
  let starter, solution, example;
  try { [starter, solution, example] = await Promise.all([get('exercises'), get('solutions'), get('examples')]); }
  catch { slot.append(el('p', { textContent: 'This exercise could not be loaded. Go online and reopen the app once.' })); return; }
  const copyButton = (label, code, className = '') => {
    const b = el('button', { className, textContent: label });
    b.onclick = async () => {
      try { await navigator.clipboard.writeText(code); b.textContent = 'Copied'; }
      catch { b.textContent = 'Copy failed: select the code below'; }
    };
    return b;
  };
  // Show only the part to write. The copied code includes the tests.
  const [todo, tests] = starter.split(/(?=# ---- )/);
  const mark = el('button');
  const paint = () => { mark.textContent = load().marks[l.ex]?.v ? 'Done ✓ (undo)' : 'Mark as done'; };
  mark.onclick = () => { save(s => { s.marks[l.ex] = { v: !s.marks[l.ex]?.v, t: Date.now() }; }); paint(); };
  paint();
  if (l.np) slot.append(html(`<h3>NumPy you need here</h3><dl>${l.np.map(([c, m]) => `<dt><code>${c}</code></dt><dd>${m}</dd>`).join('')}</dl><p><a href="#/l/0">Open the NumPy warm-up</a></p>`));
  slot.append(el('details', {}, el('summary', { textContent: 'Worked example (a similar problem, solved)' }),
    el('p', { className: 'dim', textContent: 'Read it, or run it and change some numbers. The text after # → is what each line prints.' }),
    el('div', { className: 'row' }, copyButton('Copy example', example)), el('pre', {}, el('code', { textContent: example }))),
  el('h3', { textContent: 'Your turn' }), el('p', { textContent: l.laptop
      ? `Laptop only, because it needs PyTorch. Open exercises/${l.ex}.py, replace each placeholder and run it to see your test results.`
      : `Paste into Pydroid, or open exercises/${l.ex}.py on your laptop. Replace each placeholder with your code and run it as often as you like: it tests your answers and shows what you got against what was expected. "All checks passed" means you're done.` }),
    el('div', { className: 'row' }, copyButton('Copy code and tests', starter, 'primary'), mark), el('pre', {}, el('code', { textContent: todo })),
    el('details', {}, el('summary', { textContent: 'See the tests' }), el('pre', {}, el('code', { textContent: tests }))),
    el('details', {}, el('summary', { textContent: 'Show solution (try first)' }),
      el('pre', {}, el('code', { textContent: solution.split('# ---- ')[0].replace(/ *#SOL$/gm, '') }))));
}

function lesson(id) {
  const l = lessons.find(x => x.id === id);
  if (!l) return home();
  const known = schedule(load().attempts);
  main.append(el('p', { className: 'dim', textContent: `Lesson ${l.id} of ${lessons.length - 1}` }),
    el('h1', { textContent: l.title }), el('p', { className: 'dim', textContent: l.goal }));
  for (const s of l.parts) {
    main.append(el('h2', { textContent: s.h }), html(s.b));
    if (s.viz) { const v = el('div', { className: 'viz' }); main.append(v); viz[s.viz](v); }
  }
  main.append(el('h2', { textContent: 'Check yourself' }), ...l.qs.map(q => question(q, null, known.get(q.id)?.everOk)));
  if (l.ex) {
    const slot = el('div');
    main.append(el('h2', { textContent: 'Write it yourself' }), slot);
    exercise(l, slot);
  }
  const note = el('textarea', { value: load().notes[id]?.v || '' });
  note.setAttribute('aria-label', 'My notes for this lesson');
  note.oninput = () => save(s => { s.notes[id] = { v: note.value, t: Date.now() }; });
  main.append(el('h2', { textContent: 'My notes' }), note);
  const next = lessons.find(x => x.id === id + 1);
  main.append(el('div', { className: 'row' }, el('a', { className: 'btn', href: '#/', textContent: 'All lessons' }),
    ...(next ? [el('a', { className: 'btn primary', href: `#/l/${next.id}`, textContent: `Next: ${next.title}` })] : [])));
}

function review() {
  const ids = due().slice(0, SESSION);
  let right = 0;
  const step = i => {
    main.replaceChildren();
    if (i === ids.length) {
      main.append(el('h1', { textContent: ids.length ? `${right} of ${ids.length} correct` : 'No reviews due' }),
        el('p', { className: 'dim', textContent: 'Missed questions come back in 10 minutes. Correct ones come back after a longer gap.' }),
        el('a', { className: 'btn primary', href: '#/', textContent: 'Back to lessons' }));
      return;
    }
    main.append(el('h1', { textContent: 'Review' }), el('p', { className: 'dim', textContent: `${i + 1} of ${ids.length}` }),
      question(questions.get(ids[i]), (ok, box) => {
        right += ok;
        const b = el('button', { className: 'primary', textContent: i + 1 < ids.length ? 'Next question' : 'Finish' });
        b.onclick = () => step(i + 1);
        box.append(el('div', { className: 'row' }, b));
        b.focus();
      }));
  };
  step(0);
}

function route() {
  main.replaceChildren();
  const m = location.hash.match(/^#\/l\/(\d+)$/);
  if (m) lesson(Number(m[1])); else if (location.hash === '#/review') review(); else home();
  scrollTo(0, 0);
}
addEventListener('hashchange', () => { route(); main.focus({ preventScroll: true }); });
route();

const badge = document.getElementById('offline');
if ('serviceWorker' in navigator) {
  navigator.serviceWorker.register('sw.js').then(() => navigator.serviceWorker.ready)
    .then(() => { badge.textContent = 'Ready offline ✓'; })
    .catch(() => { badge.textContent = 'Not saved for offline'; });
  navigator.storage?.persist?.();
} else badge.textContent = 'Offline not supported here';
