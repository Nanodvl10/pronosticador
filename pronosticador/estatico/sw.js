// Guarda la última versión en el móvil para que la app se abra aunque no haya conexión o el operador corte la web.
// Siempre se intenta primero la web: lo guardado solo sale si no contesta en 5 segundos.
const C='pronosticos-1',PAGINA=new URL('./',self.registration.scope).href,FIJOS=['sofia.woff2','sofia-xc.woff2','apple-touch-icon.png','icono-192.png','manifest.webmanifest'];
self.addEventListener('install',e=>{self.skipWaiting();e.waitUntil(caches.open(C).then(c=>Promise.allSettled([PAGINA,...FIJOS].map(f=>c.add(new Request(f,{cache:'no-cache'}))))))});
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==C).map(x=>caches.delete(x)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{
  const r=e.request,u=new URL(r.url);if(r.method!=='GET'||u.origin!==location.origin)return;
  if(r.mode==='navigate'){
    const red=fetch(PAGINA,{cache:'no-cache'}).then(async x=>{if(!x.ok)throw 0;const c=await caches.open(C);await c.put(PAGINA,x.clone());return x});e.waitUntil(red.catch(()=>{}));
    e.respondWith((async()=>{const guardada=await caches.match(PAGINA);if(!guardada)return red;return Promise.race([red.catch(()=>guardada),new Promise(s=>setTimeout(()=>s(guardada.clone()),5000))])})());
  }else if(!u.search&&FIJOS.some(f=>u.pathname.endsWith('/'+f)))e.respondWith(caches.match(r).then(x=>x||fetch(r)));
});
