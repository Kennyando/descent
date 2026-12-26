export const DAY = 86400e3;
const RETRY = 10 * 60e3;
const GAPS = [0, 1, 3, 7, 16, 35]; // days until next review, by streak

// The schedule is derived from the attempt log, so merging two devices is just a union of logs.
export function schedule(attempts) {
  const out = new Map();
  for (const a of [...attempts].sort((x, y) => x.t - y.t)) {
    const s = out.get(a.q) || { streak: 0, due: 0, everOk: false };
    if (!a.ok) { s.streak = 0; s.due = a.t + RETRY; }
    else if (a.t >= s.due) { // extra practice before the due time does not count
      s.streak = Math.min(s.streak + 1, GAPS.length - 1);
      s.due = a.t + GAPS[s.streak] * DAY;
    }
    s.everOk ||= a.ok;
    out.set(a.q, s);
  }
  return out;
}

export function dueIds(attempts, now) {
  return [...schedule(attempts)].filter(([, s]) => s.due <= now)
    .sort((a, b) => a[1].due - b[1].due).map(([id]) => id);
}

const norm = s => String(s).trim().toLowerCase().replace(/\s+/g, '').replace(/["']/g, '');
const num = s => { // also reads fractions such as 5/2
  const m = s.match(/^(-?[\d.]+)\/(\d+)$/);
  return m ? m[1] / m[2] : Number(s);
};

// Choice questions: q.a is the index of the right option. Typed ones: q.a lists accepted answers.
export function check(q, input) {
  if (q.opts) return Number(input) === q.a;
  const got = norm(input);
  return got !== '' && q.a.some(a => {
    const want = norm(a);
    return got === want || Math.abs(num(got) - num(want)) < 1e-3;
  });
}

export function progress(lesson, attempts, marks) {
  const s = schedule(attempts);
  const got = lesson.qs.filter(q => s.get(q.id)?.everOk).length + (lesson.ex && marks[lesson.ex]?.v ? 1 : 0);
  const total = lesson.qs.length + (lesson.ex ? 1 : 0);
  return { got, total, done: got === total };
}
