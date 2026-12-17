// RDP renderer worker for the threaded build: instantiates the module on
// the shared memory, switches to its own stack and runs worker `index`
// (n64_rdp_worker never returns; it blocks in Atomics.wait when idle).
import { threadedImports } from './wasm-env.js';

self.onmessage = async ({ data }) => {
  try {
    const { module, memory, index, stackTop } = data;
    const { exports } = await WebAssembly.instantiate(module, threadedImports(memory));
    exports.__stack_pointer.value = stackTop;
    self.postMessage({ ok: true });
    exports.n64_rdp_worker(index);
  } catch (err) {
    self.postMessage({ ok: false, message: String(err && err.message || err) });
  }
};
