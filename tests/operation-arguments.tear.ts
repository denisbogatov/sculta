import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

const operations = {
  bevel: { values: [-0.1, 0, 0.1], valid: (v: number) => v > 0, call: (v: number) => `bevel(all, ${v})`, refusal: "bevel: width" },
  remesh: { values: [-1, 0, 0.25], valid: (v: number) => v >= 0, call: (v: number) => `remesh(${v})`, refusal: "remesh: voxel_size" },
  decimate: { values: [-1, 0, 0.5, 1, 2], valid: (v: number) => v > 0 && v <= 1, call: (v: number) => `decimate(${v})`, refusal: "decimate: ratio" },
};
type Op = keyof typeof operations;
type Action = { op: Op; value: number };

const kernel = host<ScultaSession, Action, string>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { op, value }) {
    const { call, refusal } = operations[op];
    try {
      const p = s.eval(`p = box(1,1,1) | ${call(value)}`, { strict: true }).parts.p;
      return p.watertight && p.volume > 0 ? "solid" : "not a solid";
    } catch (e) {
      const message = String(e);
      return message.includes(refusal) ? "refused" : message;
    }
  },
  close: s => s.free(),
});

export default test<Action, undefined, { kernel: typeof kernel }>({
  id: "operation-arguments",
  hosts: { kernel },
  maxSteps: 1,
  choices: () => (Object.keys(operations) as Op[]).flatMap(op =>
    operations[op].values.map(value => choice<Action>({ op, value }))),
  act(w, a) { w.hosts.kernel.send(a); },
  reply(_w, { action: { op, value } }, result) {
    expect(result, op + "-range").toEqual(operations[op].valid(value) ? "solid" : "refused");
  },
});
