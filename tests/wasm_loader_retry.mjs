// Load the engine from a copy of lib/, so that its bundled wasm file can be missing at first.
import assert from "node:assert/strict";
import { copyFileSync, cpSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const repo = fileURLToPath(new URL("..", import.meta.url));
const bundledWasm = join(repo, "wasm", "sculta.wasm");
const root = mkdtempSync(join(tmpdir(), "sculta-loader-"));
try {
  cpSync(join(repo, "lib"), join(root, "lib"), { recursive: true });
  const { loadSculta, ScultaEngine } = await import(pathToFileURL(join(root, "lib", "index.mjs")));
  // The policy check still runs first on unrelated modules.
  const emptyModule = new WebAssembly.Module(Uint8Array.of(0, 0x61, 0x73, 0x6d, 1, 0, 0, 0));
  for (const source of [emptyModule, new WebAssembly.Instance(emptyModule)]) {
    await assert.rejects(loadSculta(source), /SCULTA_WASM_POLICY_MISMATCH/);
  }
  // A matching policy alone does not guarantee that sessions can be created.
  const exports = { sculta_boolean_nudge_policy_version: () => 2 };
  assert.throws(() => new ScultaEngine({ exports }), /export 'memory'/);
  exports.memory = new WebAssembly.Memory({ initial: 1 });
  assert.throws(() => new ScultaEngine({ exports }), /export 'sculta_session_new'/);
  // Without the bundled file the default load fails, but it can be tried again.
  const premature = await loadSculta().then(() => undefined, (reason) => reason);
  assert.equal(premature?.code, "ENOENT", "the bundled wasm is still missing");
  mkdirSync(join(root, "wasm"));
  copyFileSync(bundledWasm, join(root, "wasm", "sculta.wasm"));
  // Loads that overlap in time all resolve to one engine.
  const engines = await Promise.all(Array.from({ length: 4 }, () => loadSculta()));
  assert.equal(new Set(engines).size, 1, "overlapping loads made more than one engine");
  const pipeSpec = engines[0].spec();
  assert.ok(pipeSpec.includes("Sculta-Pipe"), "the engine works");

  // A local file loads from its path, its URL object and its percent-encoded href alike.
  const oddPath = join(root, "engine copy #2.wasm");
  copyFileSync(bundledWasm, oddPath);
  const oddUrl = pathToFileURL(oddPath);
  for (const source of [oddPath, oddUrl, oddUrl.href]) {
    const engine = await loadSculta(source);
    assert.equal(engine.spec(), pipeSpec, String(source));
  }
} finally {
  rmSync(root, { recursive: true, force: true });
}
