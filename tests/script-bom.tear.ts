import { choice, expect, host, test } from "@anomaly/tear/mbt";
import { loadSculta, type ScultaDialect, type ScultaSession } from "../lib/index.mjs";

const BOM = "\uFEFF";
// Files as an editor saves them: one line, or a comment first and Windows line ends.
const FILES: Record<string, { dialect: ScultaDialect; text: string }> = {
  "pipe-line": { dialect: "pipe", text: "crate = box(1.5, 2, 4)" },
  "pipe-file": { dialect: "pipe", text: "# a crate\r\nwide = 1.5\r\ncrate = box(wide, 2, 4)\r\n" },
  "compact-line": { dialect: "compact", text: "new crate box 1.5 2 4" },
  "compact-file": { dialect: "compact", text: "# a crate\r\nnew crate box 1.5 2 4\r\n" },
};
type Saved = { file: string };
/** What came of a file saved without and with a byte order mark. */
type Pair = { plain: string; marked: string };

const reader = host<ScultaSession[], Saved, Pair>({
  // One session for each way of saving, so that neither can lean on the other's part.
  async open() {
    const sculta = await loadSculta();
    return [sculta.createSession(), sculta.createSession()];
  },
  close(sessions) { for (const session of sessions) session.free(); },
  act(sessions, { file }) {
    const { dialect, text } = FILES[file];
    const [plain, marked] = ["", BOM].map((start, i) => {
      try {
        const { ok, parts } = sessions[i].eval(start + text, { dialect, strict: true });
        return JSON.stringify({ ok, parts });
      } catch (refusal) {
        return String(refusal);
      }
    });
    return { plain, marked };
  },
});

export default test<Saved, undefined, { reader: typeof reader }>({
  id: "script-bom",
  hosts: { reader },
  maxSteps: 2,
  choices: () => Object.keys(FILES).map(file => choice<Saved>({ file })),
  act({ hosts }, saved) { hosts.reader.send(saved); },
  reply(_world, { action: { file } }, { plain, marked }) {
    expect(marked, `${file}-reads-the-same-with-a-bom`).toEqual(plain);
    expect(marked.startsWith("{"), `${file}-is-accepted`).toEqual(true);
    const { crate } = JSON.parse(marked).parts;
    expect([crate.watertight, crate.volume], `${file}-makes-the-crate`).toEqual([true, 12]);
  },
});
