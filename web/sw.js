// Service worker that makes the page cross-origin isolated (needed for
// SharedArrayBuffer, i.e. the threaded emulator build) on hosts that cannot
// send the headers themselves, such as GitHub Pages. Same-origin responses
// are passed through from the network unchanged except for COOP / COEP /
// CORP headers. Nothing is cached; cross-origin requests are not touched.

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (new URL(req.url).origin !== self.location.origin) return;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  event.respondWith(
    fetch(req).then((res) => {
      // Opaque responses (e.g. redirects of navigations) cannot be modified.
      if (res.status === 0 || res.type === 'opaqueredirect') return res;
      const headers = new Headers(res.headers);
      headers.set('Cross-Origin-Opener-Policy', 'same-origin');
      headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
      headers.set('Cross-Origin-Resource-Policy', 'same-origin');
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
    }),
  );
});
