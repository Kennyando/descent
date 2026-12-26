import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { DAY, schedule, dueIds, check, progress } from '../core.js';
import { viz, solve } from '../viz.js';
import { lessons } from '../lessons.js';

const at = (q, ok, days) => ({ q, ok, t: days * DAY });

test('reviews spread out, and a miss starts over', () => {
  const log = [at('a', true, 0), at('a', true, 1), at('a', true, 4)];
  assert.equal(schedule(log).get('a').due, 11 * DAY);
  log.push(at('a', false, 11));
  assert.equal(schedule(log).get('a').streak, 0);
  assert.deepEqual(dueIds(log, 11 * DAY + 5 * 60e3), []);
  assert.deepEqual(dueIds(log, 11 * DAY + 10 * 60e3), ['a']);
});

test('early practice does not stretch the gap', () => {
  assert.equal(schedule([at('a', true, 0), at('a', true, .1), at('a', true, .2)]).get('a').due, DAY);
});

test('two devices merge the same way in either order', () => {
  const a = [at('a', true, 0), at('b', false, 2)], b = [at('a', false, 1), at('b', true, 3)];
  assert.deepEqual(new Map([...schedule([...a, ...b])].sort()), new Map([...schedule([...b, ...a])].sort()));
});

test('answers: numbers, text and near misses', () => {
  assert.ok(check({ a: ['0.5'] }, ' .5 '));
  assert.ok(check({ a: ['no_grad'] }, 'No_Grad'));
  assert.ok(!check({ a: ['0'] }, ''));
  assert.ok(!check({ a: ['0'] }, 'x'));
  assert.ok(!check({ a: ['49'] }, '48'));
  assert.ok(check({ a: ['2.5'] }, '5/2') && check({ a: ['-0.1'] }, '-1/10') && !check({ a: ['0'] }, '0/0'));
  assert.ok(!check({ a: ['no_grad'] }, 'grad'));
  assert.ok(check({ opts: ['x', 'y'], a: 0 }, 0));
});

test('a lesson needs its exercise as well', () => {
  const l = { qs: [{ id: 'q' }], ex: 'e' }, log = [at('q', true, 0), at('q', false, 1)];
  assert.equal(progress(l, log, {}).done, false);
  assert.equal(progress(l, log, { e: { v: true } }).done, true);
});

test('lesson content is complete', () => {
  const ids = lessons.flatMap(l => l.qs.map(q => q.id));
  assert.equal(new Set(ids).size, ids.length);
  for (const l of lessons) {
    for (const p of l.parts) if (p.viz) assert.ok(viz[p.viz], p.viz);
    for (const q of l.qs) {
      assert.ok(q.why, q.id);
      if (q.opts) assert.ok(q.opts[q.a] && new Set(q.opts).size === q.opts.length, q.id);
      else for (const a of q.a) assert.ok(check(q, a), q.id);
    }
  }
});

test('every file the app needs is saved for offline use', () => {
  const list = Function('self', readFileSync('sw.js', 'utf8') + '; return FILES;')({ addEventListener() {} });
  for (const f of list) if (f !== './') assert.ok(existsSync(f), f);
  for (const l of lessons) if (l.ex) for (const d of ['exercises', 'solutions', 'examples']) assert.ok(list.includes(`${d}/${l.ex}.py`), l.ex);
  for (const f of ['app.js', 'core.js', 'viz.js', 'lessons.js', 'style.css']) assert.ok(list.includes(f), f);
});

test('solve', () => assert.deepEqual(solve([[0, 2], [1, 1]], [4, 5]).map(v => Math.round(v * 1e9) / 1e9), [3, 2]));
