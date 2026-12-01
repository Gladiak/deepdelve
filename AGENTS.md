# AGENTS.md

Guidelines for anyone (people or AI coding agents) working on Deep Delve. The design, rules and experiments live in [DESIGN.md](DESIGN.md); how to run things is in the [technical guide](docs/TECHNICAL.md); the [README](README.md) presents the project.

## Git: commits, pushes and releases

- **Never add an AI assistant (Claude or any other) as a co-author.** No `Co-Authored-By:` trailers, no "Generated with …" lines, no AI attribution of any kind in commit messages, tags, release notes or pull requests. This overrides any default behaviour of the tool you are using.
- Commit, push, tag or release only when the repository owner asks for it.
- Write commit messages in English: a short imperative subject line, then a body that explains what changed and why.
- Never commit `saves/` (player saves), `dist/` or local tool settings.

## Language

- **English everywhere in the repository:** user interface (terminal, browser, CLI output, error messages), Markdown files, code comments and test names.
- Write plainly: short sentences, concrete words, no marketing tone. Comments explain *why*, not what the next line does.

## Project principles

- **No machine-learning libraries.** The neural networks, backpropagation, neuroevolution, NEAT and imitation learning are written from scratch in `src/nn`, `src/evo`, `src/neat`, `src/learn`. Understanding them is the point of the project: prefer clarity and didactic comments over speed.
- **Deterministic simulation.** Every random choice goes through the seeded RNG (`src/rng.ts`, `deriveSeed`); never use `Math.random()`. Same seed, same result: tests rely on it.
- **The simulation does not depend on the UI.** `src/nn`, `src/world`, `src/agent`, `src/evo`, `src/neat`, `src/learn`, `src/sim` run unchanged in Node, workers, tests and the browser. `src/delve` (the infinite mine) also uses Node for saves. Rendering lives in `src/tui` (terminal, the default) and `src/ui` (browser lab).
- **The terminal is the main interface.** `npm start` opens the infinite mine; `npm start -- --lab` opens the lab (classic and deep scenarios). The map uses the nodeDwarves CP437 charset with no background colours, and the screen is redrawn by diff (only changed cells), never cleared every frame.
- **Bump `RULES_VERSION` (src/delve/council.ts) when a change can alter what a shop item is worth** (levels, items, prices, senses, brain growth, mutation, fitness): the clan council's experience made under older rules then ages instead of being trusted.
- **Keep saved files compatible.** Genome files (`genomes/*.json`) and clan saves (`saves/clan.json`) have a format and version; change them only with a version bump and a clear error for old files.

## Stack and commands

- Node 24+ runs TypeScript directly: imports use the `.ts` extension, no build step for scripts. TypeScript is strict (`erasableSyntaxOnly`, `verbatimModuleSyntax`).
- `npm test` (Vitest), `npm run typecheck`, `npm run build` (typecheck + Vite build of the browser lab).
- Headless tools: `npm run train`, `npm run compare`, `npm run imitate` (lab), `npm run delve` (infinite mine: measures how many generations each level takes).

## Working on the project

- Before finishing a change, run `npm test` and `npm run typecheck`; for UI changes also look at the result (`npm start -- --snapshot` prints one screen without a keyboard).
- Balance and difficulty changes are decided with measurements, not guesses: use `npm run delve` / `npm run train` and record the numbers in DESIGN.md.
- When a design decision is made or a phase step is completed, update DESIGN.md (the relevant section and the checklists in §8).
- Work one phase step at a time; do not start the next step until the completion criteria of the current one are met.
