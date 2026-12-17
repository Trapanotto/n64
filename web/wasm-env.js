// Imports for the threaded build (n64_wasm_mt.wasm): the shared memory and
// futex-style wait/notify (Atomics.wait / Atomics.notify on an i32 word).
export function threadedImports(memory) {
  let i32 = new Int32Array(memory.buffer);
  // Shared memory can grow; refresh the view when it did.
  const view = () => (i32.byteLength === memory.buffer.byteLength ? i32 : (i32 = new Int32Array(memory.buffer)));
  return {
    env: {
      memory,
      n64_atomic_wait: (ptr, expected) => { Atomics.wait(view(), ptr >>> 2, expected | 0); },
      n64_atomic_notify: (ptr) => { Atomics.notify(view(), ptr >>> 2); },
    },
  };
}
