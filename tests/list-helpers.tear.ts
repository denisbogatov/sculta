import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

type Case = { args: string; len: number; sum: number } | { args: string; duplicate: true };
type Action = { fn: "len" | "sum"; input: Case };

const inputs: Case[] = [
  { args: "[]", len: 0, sum: 0 },
  { args: "xs=[0,1,2,3,4]", len: 5, sum: 10 },
  { args: "list=[2,3,-1]", len: 3, sum: 4 },
  { args: "[1], xs=[2]", duplicate: true },
  { args: "xs=[1], list=[2]", duplicate: true },
];

const helpers = host<ScultaSession, Action, number | string>({
  async open() { return (await loadSculta()).createSession(); },
  act(s, { fn, input }) {
    try {
      // One is added so that a result of zero still gives a solid.
      const p = s.eval(`p = box(1 + ${fn}(${input.args}), 1, 1)`, { strict: true }).parts.p;
      return p.size[0] - 1;
    } catch (e) {
      const message = String(e);
      return message.includes(`${fn}(): multiple values`) ? "duplicate" : message;
    }
  },
  close: s => s.free(),
});

export default test<Action, undefined, { helpers: typeof helpers }>({
  id: "list-helpers",
  hosts: { helpers },
  maxSteps: 1,
  choices: () => (["len", "sum"] as const).flatMap(fn =>
    inputs.map(input => choice<Action>({ fn, input }))),
  act(w, a) { w.hosts.helpers.send(a); },
  reply(_w, { action: { fn, input } }, result) {
    const wanted = "duplicate" in input ? "duplicate" : input[fn];
    expect(result, "list-helper-" + fn).toEqual(wanted);
  },
});
