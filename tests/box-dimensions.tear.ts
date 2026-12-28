import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaSession } from "../lib/index.mjs";

// A 2 x 3 x 4 box with one side replaced. A side has to be longer than 1e-9.
const SIDES = ["2", "3", "4"];
const REPLACEMENTS = ["1e-12", "1e-9", "0.5"];
type Replaced = { index: number; length: string };
type Attempt = { volume?: number; error?: string };

const written = ({ index, length }: Replaced) => SIDES.map((side, i) => i === index ? length : side);

const workshop = host<ScultaSession, Replaced, Attempt[]>({
  open: async () => (await loadSculta()).createSession(),
  close: session => session.free(),
  // The same box in both dialects, one after the other.
  act(session, replaced) {
    const sides = written(replaced);
    const pipe = () => session.eval(`tray = box(${sides.join(", ")})`, { dialect: "pipe", strict: true });
    const compact = () => session.eval(`new tray box ${sides.join(" ")}`, { dialect: "compact", strict: true });
    return [pipe, compact].map(build => {
      try {
        const { tray } = build().parts;
        return tray.watertight ? { volume: tray.volume } : { error: "not watertight" };
      } catch (refusal) {
        return { error: String(refusal) };
      }
    });
  },
});

export default test<Replaced, undefined, { workshop: typeof workshop }>({
  id: "box-dimensions",
  hosts: { workshop },
  maxSteps: 2,
  choices: () => SIDES.flatMap((_, index) => REPLACEMENTS.map(length => choice<Replaced>({ index, length }))),
  act({ hosts }, replaced) { hosts.workshop.send(replaced); },
  reply(_world, { action }, [pipe, compact]) {
    const lengths = written(action).map(Number);
    if (lengths.every(length => length > 1e-9)) {
      // Halves and small whole numbers: the product is exact.
      const volume = lengths.reduce((product, length) => product * length);
      expect(pipe, "pipe-box-has-its-volume").toEqual({ volume });
      expect(compact, "compact-box-has-its-volume").toEqual({ volume });
      return;
    }
    // The refusal gives the limit and all three sides, so that the bad one can be found.
    const side = "s" + "xyz"[action.index] + "=0.0";
    const explained = ({ error = "accepted" }: Attempt) =>
      ["dimensions > 1e-9", "sx=", "sy=", "sz=", side].filter(part => !error.includes(part));
    expect(explained(pipe), "pipe-names-the-minimum").toEqual([]);
    expect(explained(compact), "compact-names-the-minimum").toEqual([]);
  },
});
