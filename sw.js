// Bump VERSION whenever any file below changes, or installed copies keep the old one.
const VERSION = 'descent-4';
const EX = ['00', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11'];
const FILES = ['./', 'index.html', 'style.css', 'app.js', 'core.js', 'viz.js', 'lessons.js',
  'manifest.webmanifest', 'icons/192.png', 'icons/512.png',
  ...EX.map(n => `exercises/ex${n}.py`), ...EX.map(n => `solutions/ex${n}.py`), ...EX.map(n => `examples/ex${n}.py`)];

self.addEventListener('install', e => e.waitUntil((async () => {
  const cache = await caches.open(VERSION);
  await cache.addAll(FILES.map(f => new Request(f, { cache: 'reload' })));
  await self.skipWaiting();
})()));

self.addEventListener('activate', e => e.waitUntil((async () => {
  // github.io shares one origin between projects, so only touch our own caches.
  for (const key of await caches.keys())
    if (key.startsWith('descent-') && key !== VERSION) await caches.delete(key);
  await self.clients.claim();
})()));

self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(self.registration.scope)) return;
  e.respondWith((async () => {
    const cache = await caches.open(VERSION);
    return (await cache.match(e.request, { ignoreSearch: true })) || fetch(e.request);
  })());
});
