# Sculta

[![npm version](https://img.shields.io/npm/v/sculta-3d?color=7ae08c&label=npm)](https://www.npmjs.com/package/sculta-3d) [![License: MIT](https://img.shields.io/badge/license-MIT-7ae08c)](LICENSE)

**3D modeling for AI agents.** Describe a part in a few lines of text and get a checked 3D model, a preview image and a CAD file. No Blender and no GPU needed.

```bash
npx -y sculta-3d eval --out flange.glb --render flange.png <<'EOF'
flange = box(4, 2, 0.4)
  | mat("steel", color=(0.55, 0.68, 0.85), metallic=0.9)
  | cut(cyl(0.5, 1))
  | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
EOF
```

<p align="center">
  <img src="assets/readme_quad_views.png" alt="A flange with five holes, rendered by Sculta from the front, right, top and an angle" width="100%" />
</p>

## Why Sculta

- **Made for language models.** Scripts are short, and you pick edges by name (`top_rim`, `vertical`) instead of by number.
- **Mistakes don't slip through.** Every result is checked for gaps and broken edges. A step that fails is undone, with an error that says why.
- **The agent can see its work.** Each run reports size, volume and defects as text, and can render a preview image.
- **Small and portable.** Native programs under 9 MB each, or 3 MB of WebAssembly for Node.js, browsers and edge workers.

In tests of an earlier version with 12 AI models, Sculta scripts passed **95.5%** of tasks within three tries, against 79.1% for Blender's Python API, and took **3.5× fewer tokens** to write. [See all benchmarks](docs/BENCHMARKS.md).

## Install

**With Node.js 18 or newer**, there is nothing to install: use `npx -y sculta-3d`, as above.

**Native program for macOS and Linux** (installs to `~/.local/bin`):

```bash
curl -fsSL https://raw.githubusercontent.com/wrong-nebula/sculta/main/scripts/install.sh | sh
```

**Native program for Windows** (64-bit Intel or AMD):

```powershell
irm https://raw.githubusercontent.com/wrong-nebula/sculta/main/scripts/install.ps1 | iex
```

**From source**, with Rust 1.82 or newer: `cargo build --release`.

> [!WARNING]
> Only download Sculta from [GitHub Releases](https://github.com/wrong-nebula/sculta/releases), [npm](https://www.npmjs.com/package/sculta-3d) or this repository. Other sites, such as `sculta.cc`, are not ours. See [`SECURITY.md`](SECURITY.md).

## Connect your AI agent

Add Sculta to any MCP client, such as Claude Code, Cursor or Codex:

```json
{
  "mcpServers": {
    "sculta": {
      "command": "npx",
      "args": ["-y", "-p", "sculta-3d", "sculta-mcp", "--root", "/path/to/project"]
    }
  }
}
```

`--root` keeps the agent's reads and writes inside your project folder.

Or let your agent do the setup. Paste this into it:

```text
Run `curl -fsSL https://raw.githubusercontent.com/wrong-nebula/sculta/main/docs/agent-setup.md`, read all of it, and set up Sculta for me.
```

There is also an [agent skill](skills/sculta/SKILL.md) (`npx skills add wrong-nebula/sculta`), a [guide for agents](AGENTS.md) and a [grammar for local models](grammar/sculta_pipe.gbnf).

## Use the command line

These commands use the native program. With npm, write `npx -y sculta-3d` instead of `sculta`; every command here except `convert` works there too.

```bash
sculta spec                                    # the language on one page
sculta eval --out part.glb part.sculta         # build and check a model
sculta render --out part.png part.sculta       # preview image
sculta draw --out part.svg part.sculta         # drawing with dimensions
sculta lint part.sculta                        # find thin walls, gaps and overlaps
sculta inspect part.glb                        # measure an existing file
sculta convert part.glb -o part.step,part.3mf  # convert between formats
```

If a script has several parts, add `--scene` to export them all together.

## Use it in JavaScript

```bash
npm install sculta-3d
```

```js
import { exportMesh, renderPng } from "sculta-3d";

const code = "plate = box(4, 2, 0.4) | cut(cyl(0.5, 1))";
const glb = await exportMesh(code, "glb");
const png = await renderPng(code, 512);
```

It has no dependencies. See how to use it in [Cloudflare Workers, edge runtimes and browsers](docs/how-to/embed-wasm-js.md).

## File formats

| Use | Formats |
|---|---|
| Web, games and AR | `.glb`, `.gltf`, `.usda`, `.usdz`, `.x3d`, `.wrl` |
| 3D printing and meshes | `.3mf`, `.stl`, `.obj`, `.ply`, `.off`, `.amf` |
| CAD and 2D | `.step`, `.dxf`, `.svg` |
| 3D editors and voxels | `.dae`, `.vox`, `.fbx`, `.blend` |

Most formats can be both read and written. The exceptions:

- `.dxf` and `.svg` are read as flat outlines and turned into solid shapes.
- Reading `.step` needs `sculta-cad`, a separate tool you build from source.
- Writing `.fbx` needs Blender, and `.blend` needs it both ways.

See the [full format table](docs/reference/language-and-formats.md#export-and-import-formats).

## Documentation

- [Build your first part](docs/tutorials/first-part.md)
- [Connect AI agents](docs/how-to/connect-ai-agents.md), including sandboxes without internet access
- [Work with units and clean up existing meshes](docs/how-to/units-and-mesh-processing.md)
- [Run it as a server, in Docker or in the cloud](docs/how-to/deploy-http-server.md)
- Reference: [language and formats](docs/reference/language-and-formats.md), [command line](docs/reference/cli.md), [MCP, JavaScript and HTTP](docs/reference/apis.md)
- Background: [why Sculta exists](docs/explanation/why-sculta.md), [architecture](docs/explanation/architecture.md)

**Related tools:** [Clipen](https://github.com/wrong-nebula/clipen) (2D vector CAD), [Hullyeah](https://github.com/wrong-nebula/hullyeah) (retopology and baking), [BoneDry](https://github.com/wrong-nebula/bonedry) (rigging and animation), [Jolteon](https://github.com/wrong-nebula/jolteon) (rendering) and [Planner](https://github.com/wrong-nebula/planner), which [runs them together](examples/goal-planner/README.md).

## Contributing

Report bugs and suggest features in [GitHub Issues](https://github.com/wrong-nebula/sculta/issues). Pull requests are turned off, and the maintainers make the changes. See the [contributor guide](CONTRIBUTING.md) and the [roadmap](ROADMAP.md).

## License

[MIT](LICENSE)
