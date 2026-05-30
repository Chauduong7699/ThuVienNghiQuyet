const CACHE_NAME = 'rag-ai-v2';
const assets = [
  '/',
  '/static/css/Style.css',
  '/static/image/logo.png',
  '/static/image/Trong_dong.png',
  '/static/manifest.json'
];

// Kích hoạt Service Worker
self.addEventListener('install', e => {
  e.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      return cache.addAll(assets).catch(err => console.log("Lỗi cache file:", err));
    })
  );
});

self.addEventListener('fetch', e => {
  e.respondWith(
    caches.match(e.request).then(cachedResponse => {
      return cachedResponse || fetch(e.request);
    })
  );
});