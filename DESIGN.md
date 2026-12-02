# Deep Delve — Design document

> A sibling project to **nodeDwarves**. A 2D mine full of dwarves driven by small neural networks written from scratch, which evolve generation after generation. Each dwarf's "brain" is visible in real time.

---

## 1. Goals

**Main goal:** understand in depth how neural networks work by building them from scratch and applying them to a game set in the dwarven world.

Concrete goals:
- implement a feed-forward neural network **without ML libraries** (forward, backprop, gradient descent)
- use it as the brain of game agents trained with **neuroevolution**
- **visualize** the network's internal behavior while the agent acts
- have an extensible base (memory, NEAT, imitation learning, multi-agent)
- turn it into an **incremental game** in which progress comes from learning: an infinite mine in which the dwarves only go deeper if they get better (§11, phase 6)

**Non-goals (for now):**
- polished graphics: a 2D canvas with simple tiles is enough
- extreme performance or GPU use
- compatibility with external ML frameworks (TensorFlow.js, etc.)

---

## 2. Tech stack

| Area | Choice |
|---|---|
| Language | TypeScript (strict) |
| Tests | Vitest |
| Rendering | **terminal only** (`npm start`): 24/256-color ANSI and the nodeDwarves CP437 charset. The browser lab (Canvas 2D, Vite) was removed in phase 7: Deep Delve is a command-line program |
| Fast simulation | Node `worker_threads` ("turbo" mode without rendering) and Node 24 scripts (`npm run train`, TypeScript run without a build) |
| Randomness | seeded **mulberry32** RNG: **every run must be reproducible** |
| Numbers | `Float64Array` for weights and genome (the gradient check in Float32 doesn't meet the tolerances) |
| ML dependencies | none |

**Reuse from nodeDwarves (analysis done):** nodeDwarves is a CommonJS JavaScript simulator with **ASCII rendering in the terminal** and PPO training in Python. It has no canvas and no graphic tiles (`assets/` only contains screenshots). The projects stay **separate, with no shared dependencies**. Only a few pieces are ported to TypeScript, each with a comment about its origin:

| Piece | Origin in nodeDwarves | Use here |
|---|---|---|
| mulberry32 RNG with serializable state | `src/session_random.js` | `src/rng.ts` (phase 0) |
| `fractalNoise` / `smoothValueNoise` (value noise) | `src/state/terrain.js` | `src/world/mapgen.ts` (phase 1) |
| FNV-1a hash for deriving seeds | `src/simulation/landmarks.js` | `src/rng.ts` (`deriveSeed`) |
| CP437 glyphs/palette | `config.json` → `symbols` | only inspiration for the tile colors |

Not reused: the renderer (terminal), the map format (biomes, string grids), the game state and the PPO training.

---

## 3. The world

### 3.1 Grid
- initial size: **40 × 30** cells
- procedural generation from a seed; **each generation uses a new map**, so the dwarves learn to dig rather than to memorize a map

### 3.2 Cell types

| Type | Walkable | Dig cost (energy) | Effect |
|---|---|---|---|
| `EMPTY` (empty) | yes | 0 | base movement cost |
| `DIRT` (dirt) | after digging | 2 | becomes `EMPTY` |
| `ROCK` (rock) | after digging | 6 | becomes `EMPTY` |
| `BEDROCK` (border) | no | — | impassable |
| `GOLD` (gold) | after digging | 3 | +1 gold, becomes `EMPTY` |
| `MUSHROOM` (mushroom) | yes | 0 | +energy, disappears |
| `WATER` (water, phase 4) | yes | — (can't be dug) | +`WATER_COST` per tick; after more than `DROWN_TICKS` consecutive ticks you drown |
| `UNSTABLE` (unstable rock, phase 4) | after digging | 2 | becomes `EMPTY` and after `COLLAPSE_DELAY` ticks it **collapses** |

The two phase 4 cells only appear in the **Deep** scenario (§3.5).

Seen **from above**, with no gravity (see §9).

### 3.3 Tick rules
1. each dwarf reads its sensors and computes its action
2. the action is applied:
   - walkable destination (`EMPTY`, `MUSHROOM`) → the dwarf moves; on a mushroom it eats it (+`MUSHROOM_ENERGY`) and the cell becomes `EMPTY`
   - diggable destination (`DIRT`, `ROCK`, `GOLD`) → the dwarf **digs and stays put**; the cell becomes `EMPTY` (with `GOLD`, +1 gold). Advancing through a tunnel therefore takes 2 ticks per cell
   - `BEDROCK` destination → no effect (counts as an idle tick)
   - `IDLE` → no effect
3. energy is deducted: `TICK_COST` + the dig cost of the cell (if it dug)
4. a dwarf with energy ≤ 0 is removed from the simulation
5. the evaluation ends after `MAX_TICKS` or when no dwarf is left alive

**Idle tick** (for `IDLE_PENALTY`): a tick in which the dwarf neither moved **nor** dug.

**Phase 4 rules:**
- **water:** you can cross it by paying an extra `WATER_COST` for each tick spent in water; after more than `DROWN_TICKS` (4) consecutive ticks the dwarf drowns. Water is static: no flooding (see §8, phase 4)
- **collapses:** digging unstable rock is cheap, but at the end of tick `dig + COLLAPSE_DELAY` (3) the empty cells within `COLLAPSE_RADIUS` (1) become rubble (`DIRT`) and every dwarf in the area dies. The digger has 3 moves to get 2 cells away
- **several dwarves in the same mine:** they all perceive the world before anyone acts; then the actions are applied in an order that rotates every tick (nobody is always first). They don't block each other; gold dug by one is gone for the others
- every dead dwarf has a cause: `'energy'`, `'drowned'` or `'collapse'`

### 3.4 Map generation
- a `BEDROCK` border 1 cell wide
- interior: fractal value noise (ported from nodeDwarves) decides between `EMPTY` (tunnels), `DIRT` and `ROCK`, with thresholds in `config.ts`
- `GOLD` and `MUSHROOM` scattered with density `GOLD_DENSITY` and `MUSHROOM_DENSITY`, with a guaranteed minimum (`MIN_GOLD`, `MIN_MUSHROOMS`)
- start: center of the map, always in a small 3×3 `EMPTY` cave
- same map (same seed) for every individual in a generation, so fitness is comparable

In phase 2 each dwarf is evaluated **alone** on its own copy of the map, for a clean fitness. Competition in the same mine arrives in phase 4.

In the Deep scenario, after the tunnels:
- **water pools:** a second noise field; the 6% of interior cells with the lowest value becomes water (outside the starting cave)
- **unstable rock:** each solid cell next to gold becomes unstable with probability 0.3 (the risk sits next to the reward), plus 3% of solid cells at random
- these steps use derived seeds and don't touch the main RNG stream: the Classic scenario maps stay identical to the alpha's

### 3.5 Scenarios
A scenario is a complete, named configuration (`SCENARIOS` in `config.ts`). A saved genome remembers its scenario and its memory, because the shape of the network depends on them.

| | Classic (phases 0–3) | Deep (phase 4) |
|---|---|---|
| Cells | dirt, rock, gold, mushrooms | + water, unstable rock |
| Sensors | 35 | 56 (+ water/unstable in the one-hot, mushroom direction, "in water", "danger", "nearby dwarves") |
| Memory | none | previous action (5 inputs) |
| Network | 35 → 12 → 5 (497 parameters) | 61 → 12 → 5 (809 parameters) |
| Included champion | `genomes/alpha-champion.json` | `genomes/deep-champion.json` |

---

## 4. The dwarf's brain

### 4.1 Initial architecture
Fully connected feed-forward network: **input → hidden (tanh) → output (linear, argmax)**.

**Inputs (~35):**
- 8 surrounding cells (3×3 view) × one-hot over 4 categories (`empty`, `dig`, `gold`, `food`) = 32. `BEDROCK` is the all-zeros vector
- remaining energy normalized to [0, 1] (`energy / START_ENERGY`, capped at 1)
- direction of the nearest gold within a radius `GOLD_SENSE_RADIUS` (R = 8, Chebyshev distance): `dx / R`, `dy / R` in [-1, 1], or (0, 0) if there's no gold within range

In the **Deep** scenario (phase 4) the inputs become 56 plus memory:
- one-hot over 6 categories (+ `water`, `unstable`) = 48
- energy, `gold dx`, `gold dy`
- `food dx`, `food dy`: direction of the nearest mushroom within R (added after the experiments: without it, the dwarves only found mushrooms by chance)
- `in water` = consecutive ticks in water / `DROWN_TICKS`
- `danger` = 1 if the dwarf is in the area of an incoming collapse
- `nearby dwarves` = other living dwarves within 3 cells, / 3, capped at 1
- **memory:** the previous tick's action as a one-hot (`prev:UP`…). The `hidden` alternative (Elman network: the 12 hidden activations of the previous tick) is available but performed worse (§8)

**Hidden:** 12 neurons, `tanh`

**Output (5):** `UP`, `DOWN`, `LEFT`, `RIGHT`, `IDLE`; the output with the highest value wins.

Total parameters ≈ (35×12 + 12) + (12×5 + 5) = **497**.

### 4.2 Representation
- the network has weights `W1`, `b1`, `W2`, `b2`
- the **genome** is a flat `Float64Array` with all the parameters (order: `W1`, `b1`, `W2`, `b2`, each matrix row by row)
- functions `encode(net) → genome` and `decode(genome, shape) → net`
- weight initialization: uniform Xavier/Glorot

### 4.3 Requirements for the `nn` library
- minimal, readable matrix/vector operations (clarity matters more than speed)
- `forward(net, input)` that also returns the **intermediate activations**, used by the visualization
- `backward(...)` and a gradient descent step (phase 0; needed to understand the basics and for imitation learning in phase 5)
- activations: `tanh`, `sigmoid`, `relu` with their derivatives
- loss: MSE and, for the imitation learning classification (phase 5), cross-entropy over softmax (`∂L/∂o = softmax(o) − target`)

---

## 5. Neuroevolution

### 5.1 One generation's cycle
1. generate a map from `seed(generation)`
2. evaluate each individual in the population → fitness
3. sort by fitness and record the statistics (max, mean, median)
4. elitism: the best `ELITE` pass through unchanged
5. fill the rest of the population: tournament selection → crossover → mutation
6. move on to the next generation

### 5.2 Operators
- **Tournament selection:** `TOURNAMENT_K` individuals are drawn at random and the best one wins
- **Crossover:** uniform, gene by gene (alternatively: one-point)
- **Gaussian mutation:** each weight is mutated with probability `MUT_RATE`, adding `N(0, MUT_SIGMA)`

### 5.3 Fitness

```
fitness = GOLD_WEIGHT * gold
        + EXPLORE_WEIGHT * unique_cells_visited
        - IDLE_PENALTY * idle_ticks
        + SURVIVAL_WEIGHT * ticks_lived      (phase 4, default 0)
```

Reward hacking risks to keep an eye on:
- **motionless dwarves** saving energy → an inactivity penalty is needed
- **back-and-forth oscillation** → exploration only counts *unique* cells
- **overfitting the map** → a new map every generation, and fitness **averaged over `EVAL_MAPS` maps** (2 at first) to reduce noise in the chart

**Reward survival?** The champions are "greedy": they dig gold even in rock and die early (average lifetime 60–70 ticks out of 500). A test with `SURVIVAL_WEIGHT` (300 generations, seeds 1–3, champion on 20 new maps):

| Scenario | `SURVIVAL_WEIGHT` | Gold per map | Average lifetime | Mushrooms eaten |
|---|---|---|---|---|
| classic | 0 | 3.87 | 67 | ~0.3 |
| classic | 0.02 | 3.18 | 76 | — |
| classic | 0.05 | 3.67 | 101 | — |
| deep | 0 | 2.40 | 62 | 0.3 |
| deep | 0.05 | 2.07 | 240 | 3.6 |

- **pro:** with the reward the dwarves live 3–4 times longer, eat mushrooms and seem more "dwarven"
- **con:** they collect less gold, which is the goal; the longer behavior is also slower to watch

**Decision:** `SURVIVAL_WEIGHT = 0`. It stays configurable (`npm run train -- --survival 0.05`) for anyone who wants cautious dwarves.

### 5.4 Initial parameters

| Parameter | Value |
|---|---|
| `POPULATION` | 100 |
| `ELITE` | 5 |
| `TOURNAMENT_K` | 4 |
| `MUT_RATE` | 0.05 (was 0.1) |
| `MUT_SIGMA` | 0.2 (was 0.3) |
| `MAX_TICKS` | 500 |
| `START_ENERGY` | 100 |
| `TICK_COST` | 0.5 |
| `MUSHROOM_ENERGY` | 30 |
| `GOLD_SENSE_RADIUS` | 8 |
| `GOLD_DENSITY` / `MIN_GOLD` | 0.03 / 10 |
| `MUSHROOM_DENSITY` / `MIN_MUSHROOMS` | 0.02 / 6 |
| `EVAL_MAPS` | 4 (was 2) |
| `GOLD_WEIGHT` | 10 |
| `EXPLORE_WEIGHT` | 0.1 |
| `IDLE_PENALTY` | 0.05 |

All the parameters live in a single `config.ts`. With `TICK_COST` 0.5 a dwarf that doesn't eat lives at most 200 ticks, so `MAX_TICKS` only matters if it finds mushrooms.

**Phase 2 tuning** (300 generations, seeds 1–3, champion evaluated on 20 never-seen maps):

| Mutation / maps | Gold per map (seed 1 / 2 / 3) | Ticks "toward the gold" |
|---|---|---|
| 0.1 / 0.3 / 2 maps (initial values) | 2.65 / 2.95 / 3.35 | 35–48% |
| 0.05 / 0.3 / 2 maps | 3.80 / 3.30 / 2.70 | 48–56% |
| **0.05 / 0.2 / 4 maps** (adopted) | 4.10 / 3.25 / 4.25 | 51–74% |

A finer mutation better preserves behaviors already found; more maps reduce luck in selection (the cost rises to ~100 ms per generation in Node).

---

## 6. Visualization

Deep Delve is played **in the terminal** by default (`src/tui/`), like nodeDwarves: the same code page 437 (`☻ · ♦ φ ≈ ▒` and the ASCII characters `# % . , '`), the same `╔═╦…╦═╗ / ║░║` frames, 24-bit ANSI colors with a fallback to the 256-color palette. As in nodeDwarves the map uses no background colors: with colored backgrounds, dirt, rock and unstable rock blended together and the dwarf disappeared. The solid blocks `░ ▓ █` were also too heavy: dirt is a sparse texture of `. , ' :` that changes from cell to cell, rock is `#` (the roguelike wall, as in the nodeDwarves underground), unstable rock is `%`, bedrock is a dark `▒`. Each cell has its own character and color, dug tunnels stay empty and the selected dwarf is `☻◄`. To keep the terminal from flickering: the last column is always left free (nodeDwarves leaves the last row free), because writing in the bottom-right corner wraps the cursor and scrolls the screen by one line; each frame writes only the changed cells (`Screen.renderDiff`, with DEC 2026 synchronized output), at 20 frames per second like the default speed; every ~3 seconds it rewrites everything without clearing, and `Ctrl-L` redraws the screen. The flicker that remained in the middle of the map was the "ghosts": in Evolve each of the 10 best dwarves digs *its own* copy of the mine, so on the displayed map it walked inside the rock, and on every tick a grey `☻` replaced a grey `##` and vice versa. In the terminal the ghosts are hidden (`f` shows them) and never cover the terrain: they appear only in the tunnels of the displayed mine. Evolution runs in a `worker_thread` (`sim/evolutionHost.ts`). The brain panel in the terminal doesn't draw the graph: it shows the outputs, the hidden layer in color and the **why** of the choice, that is, the inputs with the highest contribution (gradient × input, `agent/explain.ts`). The layout adapts to the window: a frame from 132×34, cells 2 characters wide from 120 columns, 1 character per cell below that.

The browser lab, with the full network graph, was removed in phase 7 (§11.15): Deep Delve runs only on the command line.

A selector at the top picks the **scenario** (Classic or Deep, §3.5): evolution, champion and play use its rules. The page has three modes:
- **Evolve:** the Worker evolves the population; the view replays the 10 best of the last generation on the first of its maps. With "Keep going" the next generation starts when the replay ends
- **Champion:** a genome loaded from JSON (by default the scenario's champion) on a map chosen by seed, alongside the 3 best of the evolution in progress. With **Same mine** they all play together (arena, colored hoods) and compete for the gold
- **Play:** you steer the dwarf with the keyboard (arrows/WASD, space, R); the brain panel shows what the champion would do in the same position. With **Record** your moves become examples; **Train student** uses backpropagation to train a network that imitates them (phase 5) and puts it in the arena. Games can be saved and reloaded as JSON

In **Evolve** you also choose the algorithm: a fixed-layer network or **NEAT** (the brain panel then draws the graph with the hidden neurons born from mutations). In **Champion** a menu lists all the genomes included in `genomes/` for the active scenario.

### 6.1 Mine view
- canvas with colored tiles; each dwarf digs its own copy of the map, so the view shows the selected dwarf's grid and the others as "ghosts"
- on the selected dwarf: the trail of visited cells, the neighbors read by the sensors, and the gold radius with a line toward the sensed gold
- controls: play/pause, speed (1–250 ticks/s), single step, **turbo** (N generations without rendering, in the Worker), stop
- click a dwarf or the list to select it

### 6.2 Visible brain
The panel shows the selected dwarf's network:
- network graph: nodes arranged by layer
- **node color** = current activation (cold negative, warm positive)
- **edges** in two modes: *weights* (the value of w) or *contributions* (w · incoming activation: what is pushing the decision on this tick, the most useful view for understanding the *why*)
- labels on the inputs (e.g. `N:gold`, `energy`) and on the outputs with their value; the chosen action is circled
- hovering a node shows its value and only its edges
- updated every tick

### 6.3 Statistics
- chart of max and mean fitness per generation
- generation number and current seed
- saving/loading the best genome (JSON) to reproduce and compare

---

## 7. Project structure

The project folder is `evolutionMine/` (the game is called Deep Delve).

```
evolutionMine/
├── src/
│   ├── config.ts
│   ├── rng.ts                 # seeded RNG (mulberry32, from nodeDwarves)
│   ├── nn/
│   │   ├── math.ts            # vector/matrix operations
│   │   ├── activations.ts
│   │   ├── network.ts         # create, forward (with activations), encode/decode
│   │   └── train.ts           # backprop, gradient descent, loss
│   ├── world/
│   │   ├── tiles.ts
│   │   ├── grid.ts            # Uint8Array grid
│   │   ├── noise.ts           # value noise (from nodeDwarves)
│   │   ├── mapgen.ts
│   │   └── world.ts           # state + applying actions
│   ├── agent/
│   │   ├── sensors.ts         # world → input vector
│   │   ├── brain.ts           # Brain interface, layered network with memory
│   │   └── explain.ts         # why it chose: gradient × input
│   ├── learn/
│   │   └── imitation.ts       # imitation learning: cloning, DAgger, mini-batch training
│   ├── neat/
│   │   ├── genome.ts          # genes, innovations, mutations, crossover, compatibility
│   │   ├── network.ts         # topological sort, activation, NeatBrain
│   │   ├── population.ts      # species, shared fitness, stagnation
│   │   └── file.ts            # JSON format for NEAT genomes
│   ├── evo/
│   │   ├── population.ts
│   │   ├── operators.ts       # selection, crossover, mutation
│   │   └── fitness.ts
│   ├── sim/
│   │   ├── evaluate.ts        # Match (one game, one or more dwarves) + evaluation
│   │   ├── brainFile.ts       # from a JSON file to a brain ready to play
│   │   ├── replay.ts          # several dwarves on the same map, for the UI
│   │   ├── analysis.ts        # behavior measures ("does it go toward the gold?")
│   │   ├── genomeFile.ts      # JSON format for genomes
│   │   ├── protocol.ts        # screen ↔ worker messages
│   │   └── evolutionHost.ts   # background evolution of the lab
│   ├── delve/                 # the infinite mine (phase 6, §11)
│   │   ├── levels.ts          # per-level parameters, variants, ladder, river, gas, solvability (Dijkstra)
│   │   ├── senses.ts          # the 96 fixed inputs, shop senses off until bought
│   │   ├── grow.ts            # growing the brain without forgetting
│   │   ├── run.ts             # DelveRun: one game on one level, ladder fitness
│   │   ├── evaluate.ts        # the games of a generation as batches, played by an Evaluator (phase 7)
│   │   ├── clan.ts            # the clan: generations, exam, requirement, income, shop, lessons, chronicle, hall of fame
│   │   ├── shop.ts            # items, prices, effects
│   │   ├── council.ts         # the clan council: learns from its purchases what is worth buying
│   │   ├── names.ts           # names and lineages
│   │   ├── save.ts            # saves/clan.json
│   │   └── host.ts            # the clan in the background, at a fixed pace
│   └── tui/                   # terminal interface
│       ├── main.ts            # startup and options (npm start, --lab)
│       ├── delveApp.ts        # the infinite mine screen
│       ├── delveWorker.ts     # the clan in a worker_thread
│       ├── app.ts             # the lab: modes, keys, panels
│       ├── mine.ts            # the mine in the nodeDwarves charset
│       ├── screen.ts          # cell grid → ANSI, frames
│       └── evolveWorker.ts    # evolution in a worker_thread
├── scripts/
│   ├── train.ts               # command-line evolution (npm run train)
│   ├── compare.ts             # comparison between saved genomes (npm run compare)
│   ├── imitate.ts             # imitation learning from a champion or from games (npm run imitate)
│   ├── delve.ts               # the infinite mine without graphics: the level curve (npm run delve)
│   └── screenshot.ts          # a terminal screen as an SVG image (npm run screenshot)
├── genomes/
│   ├── alpha-champion.json    # Classic scenario champion
│   └── deep-champion.json     # Deep scenario champion
├── tests/
│   ├── rng.test.ts            # reproducibility, distributions
│   ├── nn.test.ts             # XOR, numerical vs analytical gradients
│   ├── world.test.ts
│   ├── evo.test.ts
│   ├── delve.test.ts          # solvable levels, senses, growth, clan, saving, engine
│   └── council.test.ts        # context, choice, verdicts, shared experience
├── package.json
└── tsconfig.json
```

**Guiding principle:** `nn`, `world`, `agent`, `evo` and `sim` don't depend on the screen, so they run identically in the game, in worker threads, in the tests and in the scripts. Imports use the `.ts` extension, so Node 24 runs the TypeScript scripts directly (`node scripts/train.ts`), without a build.

---

## 8. Phases and completion criteria

### Phase 0 — Neural network from scratch
- [x] scaffold: Vite + strict TypeScript + Vitest (`npm test`, `npm run typecheck`, `npm run dev`)
- [x] `rng.ts` (mulberry32 from nodeDwarves, `gaussian`, `deriveSeed`) with reproducibility tests
- [x] `math.ts`, `activations.ts`, `network.ts`, `train.ts`
- [x] test: gradient check (numerical gradient ≈ analytical, relative error < 1e-6, also on the 35→12→5 shape)
- [x] test: the network learns **XOR** (loss < 0.01; with seed 2026 it takes 215 epochs) + a counter-check without the hidden layer
- [x] XOR demo in the browser (`src/main.ts`)
- **Done when:** the tests pass and the code explains itself — ✅ completed

### Phase 1 — The world
- [x] seeded procedural generation (value noise + quantiles), tiles and tick rules, with tests
- [x] canvas rendering, keyboard-controlled dwarf (**Play** mode)
- **Done when:** you can play by hand and the energy, digging and gold rules work — ✅ completed

### Phase 2 — Evolution
- [x] sensors, genome, population, operators, fitness, with tests
- [x] generation loop + turbo mode in the Worker; `npm run train` for the command line
- [x] tuning of mutation and number of maps (§5.4)
- **Done when:** mean fitness grows visibly within 100–200 generations and the best dwarf heads toward gold intentionally — ✅ completed. Seed 3, 500 generations: mean from −3.6 to 30.7 in 200 generations (45.1 at 500). On 20 never-seen maps the champion collects 5.35 gold per map (0.30 for the best of generation 0) and, when it senses gold, moves in its direction on 82% of ticks (38% at generation 0)

### Phase 3 — Visible brain
- [x] `brainView` panel with live activations, edges in weights/contributions mode, hover on nodes
- [x] sensors visible on the mine (neighbors read, gold radius and direction)
- [x] fitness charts, genome saving/loading (JSON), alpha champion included
- **Done when:** watching a dwarf you understand *why* it moves the way it does — ✅ first version: with edges in *contributions* mode you can see which inputs (e.g. `gold dx`, `E:dig`) push the chosen action. To be reassessed through use

### Phase 4 — Complications
- [x] water (you can drown), unstable rock that collapses, with tests of the rules
- [x] several dwarves in the same mine: simultaneous perception, rotating order, group evaluation (`COMPETITORS`), arena in the UI
- [x] memory: previous action or previous hidden layer (Elman network), configurable
- [x] scenarios (Classic/Deep) and the Deep champion
- ✅ completed. The choices, with the experiments behind them (300 generations, seeds 1–3, champion on 20 new maps, unless stated otherwise):

**Static or flooding water?** Static. *Pro:* a simple rule, readable by the sensors, fast evaluation. *Con:* no emergent flooding. Water that spreads when you dig next to it would make the map depend on its history, harder to learn with a 3×3 view.

**Collapses: how do you interpret "dug underneath" in a top-down view?** The collapse starts from the dug unstable rock, with a delay that leaves time to escape. *Pro:* an avoidable risk and a clear input (`danger`). *Con:* the dwarf must learn to escape, which rarely happens: in Deep 20–40% of games end in a collapse.

**Memory:**

| Memory | Gold per map (without mushroom sensor) | Gold per map (with mushroom sensor) |
|---|---|---|
| none | 1.75 | 2.08 |
| previous action | 2.13 | **2.40** |
| previous hidden layer (Elman) | 1.60 | 1.88 |

The previous action costs only 5 inputs and helps avoid oscillating; the hidden state adds 12 inputs and 144 weights, and in 300 generations it doesn't pay off (more parameters to optimize, more collapses: 40–65%). **Decision:** `action` memory in Deep.

**Mushroom sensor:** added because without it the dwarves ate 0.1–0.3 mushrooms on average (they only saw them when adjacent). It improves every memory variant (+0.3 gold). Mushrooms eaten stay few: the payoff only comes later, and selection rewards immediate gold more.

**Competition during training?** Evaluating the dwarves in groups of 4 in the same mine, 600 generations:

| Training | Gold alone | Gold all together (4 dwarves, 60 maps) |
|---|---|---|
| alone | 3.02 | 2.11–2.47, more wins |
| in groups of 4 | 2.63 | 1.62–1.95 |

With 30–40 nuggets per map and 4 dwarves, contention is rare: personal efficiency is what counts, and random groups only add noise to the fitness. **Decision:** `COMPETITORS = 1` for training; competition stays configurable (`--competitors 4`) and visible in the UI arena.

**More generations matter more than anything:** in Deep, going from 300 to 600 generations raises gold from 2.40 to 3.02. The Deep champion (`genomes/deep-champion.json`, seed 3, 1000 generations) collects 3.08 gold per map on 60 test maps, versus 5.35 for the alpha champion in Classic.

### Phase 5 — Comparisons (optional)
- [x] NEAT (topology evolution): innovations, aligned crossover, speciation with an adaptive threshold, shared fitness, stagnation; graph in the brain panel; `--algo neat` and a selector in the UI
- [x] imitation learning: cross-entropy over softmax, behavior cloning and DAgger (`npm run imitate`), recording of manual games and training of the student in the UI
- [x] comparison between strategies (`npm run compare`, also in the same mine with `--versus`)
- [x] open questions from §9: 5×5 and ray views, one-point crossover
- ✅ completed

**The comparison.** 100 never-seen test maps (seed 9000), first each dwarf alone, then all together in the same mine. All the genomes are in `genomes/` and can be picked in Champion mode.

*Classic scenario:*

| Strategy | How it is made | Cost | Gold alone | Lifetime | Mushrooms | Gold together | Wins |
|---|---|---|---|---|---|---|---|
| random network | Xavier weights | — | 0.03 | 198 | 0.1 | 0.00 | 0 |
| alpha champion | layered network 35→12→5, 3×3 view, 500 generations | ~1 min | 4.52 | 83 | 0.7 | 3.19 | 15 |
| alpha's student | backprop: cloning + 2 rounds of DAgger | ~5 s (plus the teacher) | 4.48 | 78 | 0.6 | 3.55 | 20 |
| NEAT | 500 generations, free topology (17 hidden neurons, 267 connections) | ~4 min | 2.83 | 106 | 0.5 | 2.59 | 10 |
| **ray network** | layered network, ray view, 500 generations | ~2 min | **6.06** | **204** | **3.4** | **5.10** | **55** |

*Deep scenario:*

| Strategy | How it is made | Gold alone | Deaths in collapses | Gold together | Wins |
|---|---|---|---|---|---|
| random network | — | 0.01 | 3% | 0.05 | 2 |
| deep champion | layered network 61→12→5, 1000 generations | 3.21 | 22% | 2.30 | 42 |
| deep student | cloning + 2 rounds of DAgger | 3.06 | 26% | 2.40 | 45 |
| NEAT | 600 generations | 1.07 | 38% | 0.87 | 11 |

**Who digs best, and why:**
- **What it sees matters more than how it learns.** With the same network and algorithm, the ray view beats the 3×3 by 34% alone and wins more than half the games in a shared mine. Seeing mushrooms and tunnels at a distance, the ray dwarf learned to feed itself (3.4 mushrooms per game) and lives more than twice as long: it's the only one that sometimes reaches the end alive
- **Imitation is the cheapest way to copy a strategy, not to find a new one.** The student catches up with the teacher in a few seconds of backprop instead of minutes of evolution, but doesn't surpass it: it copies its habits too. The alpha champion never goes right (0% of recorded moves), so the student has no RIGHT example to learn from. Cloning alone loses a bit (4.06 versus 4.42 gold on the `npm run imitate` test maps); DAgger makes up the difference because it also teaches what to do in the student's own mistakes. In a shared mine the student takes a bit more gold than the teacher: they play almost the same, compete for the same nuggets, and small differences decide who gets there first
- **NEAT does worse here.** It already starts with 180–310 connections (every input to every action): the search space is large, each generation costs more (a graph instead of matrix multiplications) and speciation splits 100 individuals into small groups. With 8 species gold dropped to 2.18; with 2–3 species the mean was higher (3.27) but varied a lot between seeds (1.50–5.15); with 4 species (the final choice) it is more stable (2.45–2.95). In Deep, with 61 inputs, the gap with the layered network is clear. NEAT's strength, small networks that grow only where needed, would show better starting from sparse networks and with larger populations (§9)
- **Optimization:** activating NEAT networks with arrays instead of maps is about 3 times faster (1.1 µs versus 3.2 µs per decision)

**A bug found by the comparison:** in the same mine every dwarf received the sensors of the game's configuration, so the ray dwarf received 3×3 inputs (same length, no error, wrong meaning) and looked like the worst (1.51 gold). Now each dwarf in a `Match` has its own sensor configuration; there's a test.

### Phase 6 — The infinite mine (§11)
We proceed in steps, each with its own tests, in order:
- [x] **6.1 Levels:** `LADDER` cell (and `GAS`), level generator from `n` and the variant, difficulty parameters as a function of `n`, solvability check (Dijkstra on energy costs), ladder fitness. *Done when:* levels are deterministic, the parameters grow with `n` and a "perfect" dwarf (one that follows the minimum-cost path) reaches the ladder in every variant of levels 1–30
- [x] **6.2 Single brain:** fixed inputs with all the senses (off until bought), network growth without forgetting. *Done when:* a test verifies that adding neurons or switching on a sense doesn't change the outputs until evolution modifies the new weights
- [x] **6.3 Clan, exam and saving:** training on the frontier with variants and review, exam on never-seen variants, requirement and cost, income, `saves/clan.json`, fixed pace, `npm run delve` without graphics. *Done when:* the script takes a clan down at least 6 levels without purchases and records how many generations each one takes; closing and reopening resumes from the same point
- [x] **6.4 Shop:** senses, brain, clan, tools, lessons. *Done when:* the script shows that purchases shorten the climb (for example the water sense on levels 7–9)
- [x] **6.5 Screen:** the infinite mine as the main terminal mode, the lab with `--lab`, chronicle, hall of fame, shop. *Done when:* watching for a few minutes you understand where the clan is and why it is improving (or why it is stuck)
- [x] **6.6 Tuning:** requirements, costs, income and prices tuned with measurements, with a table in §11. *Done when:* the first levels are cleared in a few minutes, each new mechanic is a visible but beatable wall, and the table documents the curve
- ✅ completed (first version): 18 tests for the infinite mine (123 in total), the curve in §11.12, the choices in §11.11. To be reassessed by playing: the balance between gold, prices and walls. After a first try, descent became automatic, with manual descent as an option

### Phase 7 — Speed: the clan on every core (§11.15)
Reaching deep levels takes too long: with 200 dwarves and 9 maps a generation costs about 500 ms on one core while the others stay idle. The goal is to use every core of an M4 / M4 Pro without changing any result. Command line only (§11.15).
- [x] **7.1 The evaluator:** the games of a generation are described as batches (`PlayBatch`: genomes × level keys) and played by an `Evaluator` (`src/delve/evaluate.ts`); `Clan.step` is split into three phases (`trainingBatch` → `scoreTraining` → `finishGeneration`, with the exam batch in between). *Done when:* `npm run delve -- --generations 400 --buy council` prints exactly the same output as before, and a test plays the batches with levels rebuilt from their keys and in reverse order and gets the same generations — ✅ completed
- [x] **7.2 The pool:** `worker_threads`, a dynamic queue of small chunks, genomes in a `SharedArrayBuffer`. *Done when:* a test shows that 1, 3 and 8 workers give the same generations as `LocalEvaluator` — ✅ completed (`src/delve/pool.ts`, `poolWorker.ts`, `tests/pool.test.ts`)
- [x] **7.3 Wiring:** the clan's worker and `npm run delve` use the pool, `--workers N`. *Done when:* the game and the script run with the pool and the outputs are unchanged — ✅ completed: `Clan.stepWith(pool)`; `npm run delve` prints the same output with 0, 3 and 11 workers; a test checks that the clan saved by the game's clan thread with 3 workers is the same as one replayed in a single thread (generation, council, descent)
- [x] **7.4 Measure:** generations per second with 1, 2, 4, 8 and 11 workers, small and large clan, on a quiet machine; table in §11.15 — ✅ completed: ×3.4 (small clan) and ×5.0 (large clan) with 11 workers on an M4 Pro, about three quarters of what the machine can give

---

### Phase 8 — The deep mine: down to level 1000 (§11.16)
Today the descent stops between levels 12 and 25 (the exam requirement climbs to 85% while every difficulty parameter reaches its maximum by level 28) and, even for a perfect clan, the gold stops it around levels 35–45 (the cost grows 20% per level, the income 15% linearly). The goal: a well-run clan reaches level 1000 in a few hours of play.
- [x] **8.1 The ceiling:** what exam rate a fully equipped clan reaches, in a fixed number of generations, at the difficulty of levels 12, 16, 20, 25 and 30. *Done when:* a table in §11.16 says which requirement is reachable at which difficulty — ✅ completed: from level 10 on the ceiling is about 20–40%, far below today's 53–85%
- [x] **8.2 The teaching levels:** the mechanics still arrive one by one in the first levels, the difficulty stops at a value a good clan clears, the requirement stops below the measured ceiling, cost and income grow at the same rate. *Done when:* `npm run delve` with the council takes a clan past the last teaching level, with the curve in §11.16 — ✅ completed: from level 19 every level has the same parameters, and the council's clan reached level 78 in 6000 generations
- [ ] **8.3 The bands:** after the teaching levels, bands of levels with a theme (flooded, collapsing, dark, gassy, mixed): a short wall at the start of each band, then fast levels. *Done when:* levels are deterministic and solvable in every band, and the clan crosses several bands with a measured wall at each start
- [ ] **8.4 The descent to 1000:** a full measured descent with the council. *Done when:* level 1000 is reached in a few hours at the normal pace, with the table in §11.16
- [ ] **8.5 The screen:** the band and its theme on the panel and in the chronicle

*Paused on 2 December 2026, in the middle of 8.3 (hunger and far ladders, iteration 9 in §11.16).*

## 9. Open questions

Decided:
- **top-down view**, with no gravity: the "cross-section" mine wasn't needed to get interesting complications (water and collapses work from above too)
- **reuse from nodeDwarves**: separate projects, only the RNG, value noise and hash are ported (see §2)
- **3×3, 5×5 or ray view?** Tried in phase 5 (`SensorConfig.VIEW`, `npm run train -- --view …`), 300 generations, seeds 1–3, champion on 20 new maps:

  | View | Inputs | Gold per map, classic | Gold per map, deep |
  |---|---|---|---|
  | 3×3 (one-hot of the 8 neighbors) | 35 / 61 | 3.87 | **2.40** |
  | 5×5 (one-hot of the 24 cells) | 99 | 2.90 | — |
  | rays (8 directions: free space and distance of the first cell of each category) | 35 / 61 | **5.28** | 2.47 |

  - **5×5:** more information but three times the inputs (1260 weights in the first layer alone): in 300 generations evolution can't exploit it
  - **rays:** the same inputs as the 3×3 but they "see far" (8 cells) and in an already summarized form: +36% gold in Classic. In Deep the advantage disappears, with more deaths in collapses: there what matters is knowing *exactly* what's in the next cell (unstable rock, water), which the ray mixes with the rest of the direction
  - **decision:** the Classic scenario stays 3×3 (it's the basis of phases 0–3 and of the alpha champion); the ray view is an option, and its champion is included for comparison (§8, phase 5). Deep stays 3×3
- **uniform or one-point crossover?** In Classic one-point crossover gives a bit more gold (4.17 versus 3.87), in Deep much less (1.77 versus 2.40). One-point crossover preserves blocks of nearby genes, that is, the incoming weights of the same neuron: in the small network it helps, in the 809-weight one it breaks useful combinations more often. **Decision:** uniform (`EvolutionConfig.CROSSOVER`)

- **the infinite mine** (§11, phase 6): a level is unlocked by **skill and gold together**, and the clan **goes down on its own** when it's ready (manual descent remains an option); the dwarves train on **variants of the same level**; **no offline progress**; rebirth and in-life reinforcement **postponed** (§11.13)

Still open:
- the dwarves rarely learn to escape collapses: would a sensor with the *direction* of the escape route help, or more generations?
- NEAT with larger populations (150–300) and sparse initial networks: the literature uses them, they weren't tried here to keep the timings comparable
- imitation from human games: the flow is ready in the UI, but real played games (hundreds of moves) are needed to say how well a student learns from a person

---

## 10. Notes for Claude Code
1. ~~**Before writing code**, analyze the `nodeDwarves` project~~ — done: results in §2 and §9.
2. Proceed **one phase at a time**, in order; don't move to the next phase until the completion criteria are met.
3. For the `nn` part, favor **clarity and teaching comments** over performance: the point of the project is to understand.
4. Every stochastic part uses the seeded RNG passed explicitly (no `Math.random()`).
5. At the end of each phase, update the checklists in §8 of this document.

---

## 11. The infinite mine (phase 6)

### 11.1 Why

Phases 0–5 built the engine: networks from scratch, evolution, a visible brain, comparisons. Using it, though, Evolve mode doesn't let you *see* evolution:
- each generation plays on a new map, so a dwarf is never compared with those before it;
- the dwarves live a few seconds (even the champions, 73–80 ticks out of 500) and the next generation starts right away;
- real improvement takes hundreds of generations, which, watched one at a time, never arrive;
- closing the program loses everything the clan has learned.

Phase 6 turns Deep Delve into an **incremental game** whose engine of progress is learning. The mine goes down forever, each level is harder than the last, and to go down the dwarves have to genuinely get better. The player doesn't command the dwarves: they **raise** them. They decide which senses to give them, how big to make the brain, how many dwarves to train, and can teach them by playing in person. Evolution does the rest, and the clan stays saved from one session to the next.

### 11.2 Decisions made

| Question | Decision |
|---|---|
| What unlocks a level? | **Skill and gold together**: a skill requirement proves the clan has learned; gold is the shop currency and pays for opening the level |
| What maps do they train on? | **Variants of the same level**: same difficulty, different layout. No maps learned by heart; what they learn is also useful further down |
| Offline progress (generations computed for the time the program was closed)? | **No**: the clan only evolves while the game is open |
| Rebirth (prestige: start over from level 1 with a permanent bonus)? | **Later**, after seeing how the base game plays |
| In-life reinforcement (dwarves learn from their own mistakes while alive and pass it on to their children)? | **Later**, as an advanced upgrade |

### 11.3 The game loop

1. Each level has a **ladder** `▼` leading down, **which must be found**: it can only be sensed from close by. A dwarf's goal is to find it and reach it before running out of energy, collecting gold along the way.
2. The **clan** (the population) trains on the **frontier level**, the deepest one open. Evolution runs continuously in the background, at a fixed pace (§11.7).
3. The screen shows live the current champion's attempts on the frontier level, the requirement bar, the gold and the chronicle.
4. Each generation the clan **delivers gold**. Gold is spent in the **shop** (§11.6) and to **open the next level**.
5. When the skill requirement is met and there's enough gold, the clan goes down on its own and the frontier moves. The player can switch to manual descent (key `a`) to spend gold in the shop first, and go down whenever they want (`d`).
6. Each new mechanic is a **wall** to learn: for a while the clan dies there, then someone figures it out, then everyone does. It's the moment the game must show well.

### 11.4 The levels

Each level `n` (from 1) is a map generated from a seed derived from `n` and a variant index, with parameters that depend on `n`:
- the ladder is always reachable; its distance from the start grows with `n`;
- **less and less is wasted:** the best path to the ladder costs at most 50% of the energy at level 1, up to 85% from level 19, and at least that share minus 20%. The deeper you go, the more efficient the dwarves must be: no wasted detours, the right path on the first try, a mushroom when needed;
- food decreases with depth; rock increases;
- new mechanics come in at fixed thresholds, then their parameters grow.

| Levels | New | What they must learn |
|---|---|---|
| 1–3 | dirt, rock, gold, mushrooms, ladder nearby | look for the ladder (it can only be sensed within 8 cells), collect gold along the way |
| 4–6 | rarer mushrooms, ladder farther away | manage energy, detour to eat |
| 7–9 | **water** (§3.2): a river 5 wide with 2–3 fords, plus scattered pools | find the ford; whoever crosses straight drowns |
| 10–12 | **unstable rock** (§3.2) | don't dig `%` near yourself, move away |
| 13–15 | **darkness**: the distance senses (gold, mushrooms, ladder) reach less far | explore with little information, or buy the lantern |
| 16–19 | **gas**: invisible cells that drain energy every tick | notice it in time (with the canary from the shop they sense it) |
| 20+ | ever harder procedural combinations | generalize |

Beyond 20 the parameters grow continuously and every 5 levels a variant is added (for example more water and less food, or wider collapses).

**Every level must be solvable.** The generator checks with a minimum-cost search (Dijkstra on the energy costs of §3.2) that a path to the ladder exists within the starting energy, with a margin. Otherwise it regenerates the variant. An impossible level would kill the game.

**New cells:**

| Type | Walkable | Effect |
|---|---|---|
| `LADDER` (ladder, `▼`) | yes | the dwarf that reaches it has **cleared the level**: it leaves the map with the energy and gold it has |
| `GAS` | yes (looks empty) | drains `GAS_COST` energy for each tick spent inside; visible only with the canary |

### 11.5 The requirement for opening a level

**Skill.** It is measured with an **exam**: the clan's 10 best play on a fixed set of exam variants of the frontier level (16 since phase 8, 8 before), **different from the training ones**. What is measured is the **ladder arrival rate**: out of 160 attempts, how many arrive. Never-seen exam variants guarantee that the clan has learned rather than memorized. The exam repeats every few generations and the bar shows the latest result.

**Gold.** Opening the level costs gold. Until phase 8 it grew exponentially as in incremental games; now it grows like the income (§11.16).

Values tuned with measurements (§11.11, §11.12, §11.16; the first values were `0.3 + 0.02·n` and `50 · 1.25^(n−1)`, then `min(0.85, 0.3 + 0.025·(n−1))` and `50 · 1.2^(n−1)` until phase 8):
- required arrival rate: `R(n) = min(0.45, 0.3 + 0.025·(n−1))`, that is 30% at level 1 and 45% from level 7 on;
- gold cost: `C(n) = 25 · (1 + 0.15·(n−1))`, the same growth as the income's depth bonus: 25 ♦ at level 1, about 59 at 10, 3,771 at 1000 (it was 50 · … until the bands, §11.16).

**Fitness on the levels** (replaces §5.3 for this mode): a big reward for reaching the ladder, plus a speed reward (energy left), plus the gold. Without the ladder, what counts is how close the dwarf got, so that generation 0 has a step to climb:

```
fitness = arrived ? (LADDER + SPEED·energy_left) : APPROACH·(d_start − d_min)
        + GOLD·gold
```

**Income.** Each generation the clan delivers the gold of its 10 best on the training maps (the gold collected, plus 2 ♦ for each arrival at the ladder), multiplied by a depth bonus (`1 + 0.15·(n−1)`) and by 1.5: the deeper you go, the more gold is worth. Income therefore depends on skill and depth, not on the number of dwarves.

### 11.6 The shop

Prices and values are initial and need tuning.

| Category | Purchase | Effect | Most useful |
|---|---|---|---|
| **Senses** | water sense | the direction of the nearest water | from level 7 |
| | gold range +2 | the distance senses see farther | always; in the dark |
| | echo | ray view (§9) on top of the 3×3 | distant ladders |
| | canary | senses gas: gas cells in the one-hot and its direction | from level 16 |
| | memory | the previous action as input (§4) | always |
| **Brain** | +4 hidden neurons (up to 32) | more capacity | levels with more mechanics |
| | second hidden layer | more ability to combine | beyond 20 |
| **Clan** | +20 dwarves in the population | faster evolution | always |
| | +1 training map | more reliable fitness, less luck | riskier levels |
| **Tools** | pickaxe | digging costs 20% less | always |
| | rations | +20 starting energy | distant ladders |
| | lantern | cancels half of the sense reduction in the dark | 13–15 and beyond |
| **School** | lesson | the player plays the frontier level; the student learns from their moves (imitation and DAgger, §8 phase 5) and its brain joins the clan | when evolution gets stuck |

The **senses** are the most interesting purchase to watch. The new input is zero for everyone at first (§11.8); the network has to learn to use it, and in the brain panel you can see that input's weight grow generation after generation.

### 11.7 The clan and saving

- **There is only one clan** and it lives in `saves/clan.json`: population (genomes), frontier level, gold, purchases, generation history, hall of fame. Each file has a version, so the format can change without losing saves.
- **Automatic saving** every few generations and on exit; on startup the game resumes where it left off.
- **No offline progress** (§11.2).
- **Fixed pace:** the clan runs at most a certain number of generations per second (for example 4), the same on every computer. That way the game lasts the same everywhere and doesn't keep the CPU at 100%. A "turbo" key remains for anyone who wants to rush.
- **Review:** to avoid forgetting what it has already learned (*catastrophic forgetting*), one of each generation's training maps is a variant of an already cleared level, chosen at random.
- **Hall of fame:** the dwarf that got each level cleared is saved with its name, level and generation. It can be watched again and compared with today's clan on the same variant (the "race between generations").
- **Names and lineages:** each dwarf has a dwarven name and a lineage number (`Durin III`, son of `Durin II`). The chronicle tells the clan's story by name.
- **Saves survive changes to the senses.** A save also stores the list of brain inputs (`inputs`). When a newer version adds senses, loading converts every genome (members, last exam, hall of fame): each input keeps its weights by label and new inputs start at 0, so the clan plays exactly as before until evolution starts using them. Saves from before the list existed are read with the old 92-input layout. If a save cannot be loaded, the screen says why and how to start a new clan, instead of waiting forever.

### 11.8 One brain for all levels

For what is learned on one level to be useful on the next, **the network must always have the same inputs**. Today Classic and Deep have different networks (35 versus 61 inputs, §3.5). In the infinite mine:
- every sense, including the shop ones, has a fixed slot in the inputs from the first level, along with the ladder, gas and its direction;
- a sense not yet bought is always 0: for the network it's an input that says nothing, and its weights don't matter until it's switched on;
- **growing the brain doesn't cause forgetting**: an added hidden neuron starts with its outgoing weights at zero, so the network responds exactly as before (with a test that verifies it); then evolution learns to use it. The second layer starts as an approximate identity, on the same principle;
- the network stays an MLP (the layered network, the best in the comparisons of §8, phase 5); NEAT remains available in the lab.

### 11.9 The screen

The infinite mine becomes the main mode of `npm start`. The Classic and Deep scenarios and today's modes remain as the **lab** (`npm start -- --lab`).

- **On the left:** the frontier level, with the current champion attempting it live on an exam variant. When it's done (arrived or dead) it restarts with the new champion.
- **What makes the clan descend is on screen.** In the first version the stage showed the best dwarf *in training* on a bigger map, while the descent is decided by the exam (a share of 80 attempts, only 30% at level 1): the clan went down while the dwarf on stage was failing. Now (1) the stage shows the **exam champion**, the dwarf that reached the ladder most often at the last exam ("Bruni of Radsvid · exam 6/8"); (2) the exam reads as a **count**, "exam 26/80 ≥24", with "26 of 80 reached the ladder: 24 needed" while it is not enough; (3) when the clan goes down, the stage first **replays the descent**: the dwarf that took the clan down plays the level just passed, on a stage-size variant where it does reach the ladder, under "▼ the clan goes down to level N"; then the new level starts.
- **Seeing the learning** (three things, decided after playing the first version, where the progress was only numbers):
  - **before and after:** one stage game in three (once the clan has trained 10 generations on the level) is a race on the same map between the champion the clan had when it arrived at the level and today's champion (`levelStart` in the clan, saved);
  - **how games end, then → now:** the panel shows how the clan's training games on the frontier end (arrived, exhausted, drowned, buried, wandering) in the first 10 generations on the level and in the last 10; a line that changed enough gets a ✓;
  - **learned milestones in the chronicle**, written from the same numbers and told once per level: "The clan has learned to cross the water at the fords: drowned 33% → 4%". These are averages of the whole clan, newborn mutants included, so they move less than the exam (which looks at the best 10): on a real run level 1 went from 4% to 29% arrivals and level 5 from 20% to 37%. The thresholds (`learnedSignals`): arrivals +15 points and at least 1.5 times as many; a cause of death that was at least 10% and has halved. On the same run the milestones appeared on levels 1 and 5, the ones where the clan really had to learn, and not on the levels it passed straight away.
- **The stage fills the terminal** (as in nodeDwarves, where the world takes the size of the terminal at start): the stage map is as large as the space the panel leaves free, from 30×24 to 120×70 cells (`stageLayout` in `tui/delveApp.ts`). When the window changes size, the game on stage restarts at the new size; a lesson keeps the moves already recorded. **Training and exams stay on the standard 40×30 maps:** the stage is the same level (same parameters, ladder at the same distance) with more or less room around it, generated with its own seed. Measured before choosing (a clan trained 400 generations on 40×30; its 10 best on 12 exam variants of levels 1/3/5): 64/56/51% arrivals on 40×30, 57/53/43% on 60×36, 43/67/41% on 80×45, 56/59/52% on 100×55, within the noise of the measurement. The senses are all local and the ladder distance depends on the level, so the dwarves play just as well on a bigger map; what would change, if training followed the window, is the game: exams and saves would no longer be comparable between sessions and windows, and bigger maps hold more gold and food.
- **On the right:** level, requirement (`reached the ladder 23% / 34%` with a bar), gold and cost of the next level, generation, clan dwarves, chronicle of events.
- **Chronicle:** "Balin VII was the first to reach the ladder on level 8", "generation 412: 30% of the clan crosses the water without drowning", "new gold record on level 5".
- **Keys:** `a` auto descent on/off (on by default), `d` go down by hand, `b` shop, `l` hall of fame (level, generation, exam; with `enter` a race against today's champion), `c` the champion's brain (today's panel, with the *why*), `g` play a lesson, `space` pause, `t` turbo, `+`/`-` stage speed, `n` next game.

### 11.10 Risks

- **Plateau:** if the clan stops improving, a level becomes a wall and the game stops. The levers are the purchases (senses, brain, clan, lessons). The difficulty curve must be measured, not guessed: a script without graphics (`npm run delve`) takes a clan down and records how many generations each level takes, with and without purchases.
- **Variants too different:** if the variants of the same level change too much, fitness gets noisy and evolution slows down. Each level fixes the parameters; the variant only changes the layout.
- **Income and costs:** if gold comes too fast the shop doesn't matter, if it comes too slowly the game is slow. This too is tuned with the script.
- **Performance:** with larger populations and deeper maps each generation costs more. The fixed pace (§11.7) leaves headroom; if needed, evaluation is split across several workers.

### 11.11 How it was built

The choices made while implementing phase 6, with the measurements behind them:

- **Start at the top, ladder at the bottom.** The starting cave is at the top center (`generateMap` accepts a start other than the center); the ladder sits at a straight-line distance that grows by 1.5 cells per level (from 7 to 28).
- **Hard levels between walls too.** In the first measurements, between one new mechanic and the next the levels were cleared in a few generations: what the clan knew was already enough. Now the ladder is placed, where possible, where the best path costs between `energyBudget − 0.2` and `energyBudget` of the starting energy, with `energyBudget = min(0.85, 0.5 + 0.02·(n−1))`. The best path costs on average about 35 out of 100 at level 1, 55 at 9, 70 at 16, 75 at 25.
- **The guaranteed path** (`energySearch` in `levels.ts`) is a Dijkstra search on the energy costs of the tick rules, in which the state is *cell + consecutive ticks spent in water*: a path with more than `DROWN_TICKS` consecutive water cells isn't valid, and neither is a dig done while staying in water too long (digging is an idle tick). A test has a "perfect" dwarf walk the guaranteed path with the real rules, in 120 variants of levels 1–30: it always arrives.
- **The river.** In the first version the water was just pools, and pools can be walked around: level 7 was cleared in 0 generations. Then a river 2–3 wide: it was crossed by going straight, still 0 generations. Now the river is 5 wide (whoever crosses straight drowns) and has 2–3 **fords** 2 wide: to get across you have to find them. Pools that touch the river dry up, otherwise they would widen it.
- **The senses** are 96 fixed inputs (`senses.ts`): 8 neighbors × 8 categories (with ladder and gas), energy, direction of gold and mushrooms, the ladder (direction and "sensed", only within sense range), water and danger, **"visited"** for the 4 cells you can move into, then the shop senses (water sense, canary, echo, memory), at zero until bought. Memory is a sense like the others (the dwarf's previous action, read from the world), so the network is always a stateless layered network.
- **The ladder must be searched for.** In the first version there was an always-on "compass" pointing at the ladder: the dwarves didn't have to search for anything, and watching them, the still-immature ones oscillated up and down between the compass directions. Now the ladder can only be sensed up to 4 cells beyond the sense radius (`LADDER_EXTRA`: 12 cells in the light), like a faraway glimmer: at level 1 it's 5–8 cells away, so it's sensed right away; from about level 5 it must really be searched for, and in the dark from closer. Searching well needs two new things: the "visited" sense and a reward of 0.2 for each new cell visited in the fitness (an A/B test on level 1 showed this reward neither helps nor hurts much: 15–20% at the exam after 250 generations with 0, 0.05 or 0.2). On screen too, the ladder stays hidden (drawn as the terrain that was underneath) until the dwarf on stage senses it; in lessons this also applies to the player.
- **A bug the measurements found:** the "demanding path" rule placed the ladder wherever the path was expensive enough, with no upper bound on distance: at level 1 it ended up 11–25 cells away instead of 7, beyond sensing, and level 1 took 269–339 generations. Now the ladder stays within the target distance + 2 cells. Measured afterwards (seed 1, no purchases): level 1 in 124 generations, levels 2–4 in 32 together, level 5 (where searching starts) in 84, level 6 in 4, and the river at level 7 is a wall without purchases (19% at the exam after 1750 generations).
- **The fitness** (`DELVE_FITNESS` in `run.ts`): 100 for the ladder + 0.5 per point of energy left on arrival; a dwarf that doesn't arrive gets up to 50 in proportion to how much path-energy it recovered toward the ladder (the field of the search run from the ladder); +5 per gold; +0.2 per new cell visited.
- **Income.** With only the gold collected, the clan got good early but stayed stuck on gold: at level 16 the skill requirement took 49 generations and the gold 1214, because skilled dwarves rush to the ladder and collect little. Now each arrival at the ladder is worth 2 ♦ (a skilled clan brings more gold to the surface), the depth bonus is +15% per level and the level cost grows by 20% per level instead of 25%.
- **The skill requirement** went from `0.3 + 0.02·n` (§11.5) to `min(0.85, 0.3 + 0.03·(n−1))`: with the first formula levels 2–9 were cleared in 0–4 generations. It is now `0.025·(n−1)` (§11.5).
- **Names.** At first "Durin III" with a Roman numeral for each generation: after thousands of generations it became "Kili MMCCCLXVI". Now each child has its own name from the same list and the parent's lineage: "Nori of Kili".
- **The screen.** The stage runs at 6 ticks per second (`+`/`-`: 2–50) and, once a game is over, stays still for 2.5 seconds so you can read how it went; the lab starts at 10 ticks per second instead of 20. In dark levels the cells beyond the dwarf's senses are drawn dark (`fog` in `tui/mine.ts`): you can see the darkness. The clan evolves at 4 generations per second (`PACE` in `host.ts`), turbo as fast as possible (50–110 ms per generation on an M-series Mac).
- **Lessons:** the champion is trained with backpropagation (softmax cross-entropy, 40 epochs) on the player's moves; the student and 9 mutated copies of it replace the 10 worst dwarves.

### 11.12 The measured curve

> The curve of phase 6. Phase 8 changed levels, requirement and cost: the current curve is in §11.16.

`npm run delve`, clan seed 1, 3000 generations, the clan goes down as soon as it can, ladder hidden (§11.11). Measured on 2026-12-01 with Deep Delve 1.0.0, Node 26. Three ways of buying:
- **none:** no purchases;
- **greedy:** an "automatic player" that always buys the cheapest useful item it can afford, keeping half the gold aside for the next level (`--buy greedy`);
- **council:** the clan council (§11.14), starting with no experience (`--buy council`, no `--knowledge`). This is what the game does when the player leaves the council on.

"Generations" = generations spent on that level before going down; at 4 generations per second, 240 generations are one minute.

| Level | New | Required | Cost | None | Greedy | Council |
|---|---|---|---|---|---|---|
| 1 | | 30% | 50 | 124 | 131 | 94 |
| 2–6 | | 33–43% | 60–124 | 4–84 each (120 in total) | 4–80 each (147 in total) | 14–83 each (150 in total) |
| 7 | river | 45% | 149 | **stuck** (2750 generations; best exam 33%, last 8%) | **715** | **379** |
| 8 | | 48% | 179 | | 234 | 244 |
| 9 | | 50% | 215 | | 21 | 129 |
| 10 | collapses | 53% | 258 | | **794** | **854** |
| 11 | | 55% | 310 | | 457 | 94 |
| 12 | | 57% | 372 | | stuck (exam 46% at the end, best 50%) | stuck (exam 31% at the end, best 40%) |
| **reached** | | | | **level 7** at generation 250 | **level 12** at generation 2510 | **level 12** at generation 1955 |

At the end greedy and council had bought the same things: memory, echo, water sense, radius +3, +5 neurons, one layer, +5 clan (200 dwarves), +3 maps, pickaxe 2, rations 3. Neither bought the lantern or the canary, which are only useful from level 13 (darkness), never reached.

What they show:
- **The first levels are fast** (1–6 in 120–150 generations, about half a minute of play). Level 5, where the ladder must first be searched for, is the slowest of them (80–84 generations without the council).
- **Hiding the ladder made the river a hard wall.** With the old always-on compass the clan crossed the river without purchases in 381 generations and reached level 11. Now, without purchases, it stays on level 7 for the remaining 2750 generations: drowning falls from 87% to 43% only at generation 2215, and the exam never passes 33% (45% needed). The chronicle points at the water sense from generation 450. Purchases are no longer just a speed-up: from the river on they are required.
- **The council plays better than greedy.** It takes the clan to level 12 555 generations earlier (1955 versus 2510): the river in 379 generations instead of 715, level 11 in 94 instead of 457. It buys the same items in the end, but in a better order: memory first (its best verdict, +20), while greedy buys the cheapest item first.
- **Collapses are now the hardest wall** (794–854 generations on level 10, both with purchases).
- **Level 12 is a new wall**, with nothing new on it: the energy budget gets tighter at every level (§11.11), and in 3000 generations neither clan opened it. Greedy was close (46% at the end, 57% needed).
- **The cost of a large clan:** with 200 dwarves, 9 maps and the extra layer a generation costs about 470–500 ms instead of about 60 (these three runs ran in parallel on the same Mac, so the absolute numbers are a bit high). In the game the pace of 4 generations per second can no longer be kept.

The previous table, measured with the compass: without purchases level 11 in 3000 generations (river 381, level 8 1859, collapses 574); greedy level 13 (river 507, level 11 1644, stuck at 54% on darkness).

### 11.13 Postponed

- **Rebirth (prestige):** to be designed after playing the base game. Starting idea: you go back to level 1 and the hall of fame champions join the new clan, or a permanent multiplier on income.
- **In-life reinforcement:** an advanced upgrade in which each dwarf updates its own weights while playing (for example REINFORCE on its own games) and children inherit the learned weights (*Lamarckian* evolution). It's the newest and riskiest part: it must be tried separately before entering the game.

### 11.14 The clan council

Asked for after playing: "something more automatic, the clan choosing the best tool on its own, from experience". The dwarves learn to dig; the **council** learns how to spend the gold (`src/delve/council.ts`). It is a **contextual bandit**, the simplest form of reinforcement learning, fit for rare decisions (a few dozen purchases per game):

- **Context:** what kills the clan most in the last 10 generations on the frontier (`energy`, `drowned`, `collapse`, `timeout` = still wandering at the end), from the "how games end" numbers. No purchase in the first 10 generations on a level: the "before" must be measured.
- **Choice:** for each item useful at this depth and affordable after keeping the gold for the next descent, an estimate of the gain: the one for this context if it exists, otherwise the one from all contexts ×0.7, otherwise a small prior (+2). Plus an exploration bonus (UCB, `0.08·√(ln(judged+2)/(n+1))`) so that items tried less get tried. One purchase at a time: the next waits for the verdict on the previous one. An item whose score is ≤ 0 even with the bonus is not bought: experience says it doesn't help, so the gold is kept (in the first measured game the council kept buying +20 dwarves rated −4).
- **Verdict:** after 40 generations (or when the clan goes down, if at least 10 generations were played), the gain = change in skill + half the drop of the cause of death it wanted to fix − the trend the skill already had before the purchase (the clan improves on its own too, and that is not the item's merit). The skill is the **exam** (the best 10, the same measure that opens the next level) when there were at least 3 exams before and 2 after; otherwise the arrivals of the whole clan in training. The trend is the slope of a straight line fitted on the window before (`fittedTrend`). The estimate is the running average of the verdicts, trusted n/(n+1): one verdict counts half.
- **When to buy:** only when the clan is not improving on its own (skill trend ≤ +8 points per window), or after 150 generations on the same level. That is when an item is needed, and when its effect stands out from the clan's own progress.
- **Experience:** the estimates live in `saves/knowledge.json`, next to the clan save and shared by every clan in that folder, so a new clan's council starts from what the previous ones learned. The running trial is saved with the clan. At the start of a game the chronicle says what the council remembers ("The council remembers 24 judged purchases from earlier clans").
- **Experience ages.** "Never from scratch" is too rigid: an estimate can be wrong (the second layer judged −22 while it was broken) or outdated after a change to the game. Each estimate records the `RULES_VERSION` it was made under (in `council.ts`, to be bumped whenever a change can alter what an item is worth; version 2 = layers mutating on their own scale). An estimate from older rules counts half, counts as never tried for the exploration bonus, and may push an item but not forbid it, so it gets tested again; the next verdict weighs as much as all the old ones. In the shop it shows as "old".
- **Forgetting on purpose:** `npm start -- --forget` (with or without `--new`) sets the experience aside as `knowledge.json.bak`, never deleting it, and the council starts with none.
- **On screen:** the chronicle tells each choice and why ("The council buys water sense (200 ♦) because they drown: trying it for the first time") and each verdict ("The council judges water sense after 40 generations: exam 12% → 31%, drowned 70% → 41%; +34 beyond the trend"); the panel shows "council: judging water sense 12/40"; the shop shows the estimate next to each item (gain ×tries, "new" if never tried). `s` turns the council off; the stuck-level hints come back only then.
- **What the council found that we didn't know, and the fix.** In the first measured game it judged the *second layer* at −22 (arrivals 28% → 5%). Measured on its own (a clan trained 200 generations, 10 parents × 60 mutated children each, 8 exam variants, two seeds): the grown network plays exactly like before (148 games out of 160 identical, same arrivals), but its **mutated children** reached the ladder 12–13% of the time against 27–28% for children of the original network. The new layer starts as 0.2·I and the output weights are multiplied by 5, so a mutation of σ 0.2 is a 100% change on the new layer, and the output biases are untouched while their neighbours are 5× bigger. Now every gene mutates by σ × the scale of its layer (`layerScalesAfterNewLayer`, `geneScales` in `grow.ts`; `mutateInPlace` takes an optional per-gene scale): new layer weights and biases ×0.2, output weights ×5, output biases ×1. Children are back to 25% (the 2–3 points left are the 156 extra genes to mutate). Mutating the new layer even slower (×0.5, ×0.25, ×0.1) or the output layer slower did not change that. The scales are saved with the clan.
- **The first two measured games with the council** (3000 generations each, seed 1 then seed 2 starting from the first one's experience): the first reached level 12 (river at level 7 in 714 generations, collapses at level 10 in 884); its experience after 24 judged purchases: memory +9, echo +6, pickaxe +6, rations +4, neurons +1, keen nose −1, water sense −4, +20 dwarves −4, +1 training map −7, second layer −22 (judged before the fix above). The second, on another mine and with that experience, did **not** do better: the river took 1219 generations and the clan stopped at level 10 (23% at the exam). After 48 judged purchases its estimates are all small (memory +5, pickaxe +4, rations +2, neurons +1, maps +1, +20 dwarves −1, echo −1, water sense −5): with one purchase every 30–60 generations and a noisy clan, the council's verdicts are close to the noise, and since it eventually buys almost everything, the order matters less than hoped. Two games on two different mines are also too few to compare, and the comparison is not clean anyway: the rules changed between them (the "don't buy what proved useless" rule landed during the first game, the second-layer fix around the start of the second), and the inherited experience contained the −22 measured on the broken layer, so the second game never bought it. The honest conclusion is "not known yet", not "experience doesn't help". The mechanism works and tells a readable story.
- **Cleaner verdicts (rules version 3,** after those two games; not measured yet): verdicts on the exam with a fitted trend, purchases only when the clan is stuck, few-verdict estimates trusted less (see Verdict and When to buy above). A control group (a copy of the clan that doesn't buy) would be cleaner still but doubles the work during trials: not done. To measure, with the same code from start to end: `npm run delve -- --seed 1 --generations 3000 --buy council --knowledge saves/k.json` twice in a row (the second starts with the first one's experience), against `--buy none` and a fresh council on the same seed.
- **Known limits:** purchases are few and the gains are noisy (the clan's own progress mixes with the item's effect, and senses pay off only after the network learns to use them, which is why the window is 40 generations). The shared experience file is what makes the council better over many games.

### 11.15 Playing in parallel (phase 7)

**Why.** The clan evolves in one worker thread, so one core does all the work: about 60 ms per generation with 100 dwarves and 3 maps, about 500 ms with 200 dwarves and 9 maps. Deep levels need large clans, and an M4 has 10 cores (4 performance + 6 efficiency), an M4 Pro 12 or 14.

**Faster code first, same results.** Before the pool, three changes that keep every result identical to the last bit (checked by comparing the full output of `npm run delve -- --generations 400 --buy council`): `matVec` sums only the columns where the input is not zero (the senses are mostly zeros: one-hot neighbours, senses not yet bought; a skipped term is w·0 = ±0, which never changes a sum that starts at +0), `nearestTile` walks only the edge of each ring instead of the whole square (it was O(R³)), and `forward` applies the activation in the same loop instead of `map`. 83 → 56 ms per generation on the same 400 generations. A single walk looking for all the senses' cell types at once was slower (the inner loop over the types costs more than the walks it saves) and was dropped.

**Why a game can be played anywhere.** A game's result depends only on the genome, the network's shape, the purchases and the level variant, and a variant is rebuilt from its key (clan seed, level, kind, variant); nothing random is drawn during a game. So the games of a generation can be split over threads and played in any order: if the clan reads the results back in its own fixed order, the generation is the same as playing them one by one.

**Decisions:**
- **Command line only.** Deep Delve is a terminal game; the pool uses Node's `worker_threads` and nothing else. The browser lab (`src/ui`, `src/main.ts`, `index.html`, its Web Worker and Vite) was removed: it had been the first interface of phases 0–3, and its only feature the terminal lacks is the drawing of the full network graph.
- **A generation has two rounds of games:** training (every dwarf on every map), then, every EXAM_EVERY generations, the exam of the best 10, known only after the training is scored. So `Clan.step` is three phases, and the evaluator is called once or twice per generation. `step()` stays synchronous and plays in its own thread (the tests and the reference); the pool will drive the same phases asynchronously.
- **The pool's shape (7.2):** `os.availableParallelism() − 1` workers (one core for the screen and the clan), `--workers N` to change it. A **dynamic queue** of small chunks (one dwarf on all its maps, about 4 chunks per worker) instead of equal slices: an efficiency core does roughly half the work of a performance core, and with equal slices every generation would wait for the slowest. Genomes go in a `SharedArrayBuffer` (no copies); levels never travel, each worker rebuilds them from the keys and keeps them in its cache; results come back small (fitness, gold, arrived, cause of death).
- **How the pool works (7.2):** per batch, three shared buffers reused from batch to batch: the genomes (one row per dwarf), the results (4 numbers per game: fitness, gold, arrived, cause of death) and two counters. Every worker takes the next group of dwarves with `Atomics.add` on the first counter until none are left, so there is no message per group and a fast core simply takes more groups; groups are about `count / (workers × 4)` dwarves. Each result is written at its game's index, so the order in which workers finish does not matter. A worker increments the second counter after writing its results and the pool reads it before reading them: the atomic operations make the plain writes visible across threads. A worker that fails rejects the batch (it does not hang) and the pool then refuses more work. Levels never travel: each worker rebuilds them from their keys and keeps the last 400.
- **One place where games are played** (`playGame` behind `Evaluator`): if one day the kernel moves to SIMD or WebAssembly, only that part changes.
- **Not used:** a machine-learning library (against the project's principles, and the network is too small to gain: about 1200 multiply-adds per decision, less than a library call's overhead), Python (much slower than V8 on this kind of branchy per-tick code), Rust (2–5× at best, for a rewrite in a second language and the risk of different floating-point results, for example `tanh`).

**Wiring (7.3).** `Clan.stepWith(pool)` runs the same three phases with an asynchronous evaluator. `npm run delve` and `npm start` take `--workers N` (default: every core but one; 0 = everything in one thread, as before). In the game the pool lives inside the clan's worker thread (Node allows nested workers). A generation now waits for the pool, and during that wait the screen's requests that change the clan (purchases, descent, lessons, saving) are queued and applied after the whole generation (generation, council, auto descent), exactly when they would have been applied without the pool; pause and turbo only change the pace and are applied at once. A `stop` request ends the generations and closes the pool (for the tests: the game simply exits).

**What was expected.** The sequential part (breeding, sorting, council) was guessed at 5–10%, and an efficiency core at half a performance core: 6–8× on an M4 Pro 12-core.

**Measured (7.4).** M4 Pro, 12 cores (8 performance + 4 efficiency), 24 GB, Node 26, nothing else running. ms per generation after a warm-up; "small" = a new clan (100 dwarves, 3 maps) from level 1, 300 generations; "large" = the clan the greedy player had at level 12 (200 dwarves, 6 maps, 32 neurons and a second layer, every useful sense) on level 10, 60 generations.

| Workers | Small clan | | Large clan | |
|---|---|---|---|---|
| one thread (`--workers 0`) | 49.6 ms | ×1.00 | 727 ms | ×1.00 |
| 1 | 51.0 ms | ×0.97 | 721 ms | ×1.01 |
| 2 | 35.9 ms | ×1.38 | 403 ms | ×1.81 |
| 4 | 21.1 ms | ×2.35 | 235 ms | ×3.09 |
| 6 | 17.0 ms | ×2.92 | 176 ms | ×4.12 |
| 8 | 15.9 ms | ×3.12 | 160 ms | ×4.55 |
| 11 (default) | 14.4 ms | ×3.44 | 147 ms | ×4.95 |

Where the rest goes, large clan with 11 workers (147–153 ms): 136 ms waiting for the training games, 2 ms for the exam, 15 ms of sequential work (2%, less than guessed). The queue is not the limit either: groups of 1 dwarf instead of 5 gave the same times. **The limit is the machine:** the same single-thread work run as N independent processes slows each one down by ×1.03 with 4 at once, ×1.30 with 8, ×1.70 with 12 (lower clock with many cores busy, the efficiency cores, shared caches), so 12 cores give about 7× the work of one. The pool reaches about three quarters of that. One worker costs the same as one thread: the pool's own overhead is negligible.

**In practice.** The reference run (`npm run delve -- --generations 400 --buy council`, same output in every case): 83 ms per generation with 1.0.0, 52 ms with the faster code in one thread, 16 ms with 11 workers: ×5.2 in all. In the game the large clan goes from 1.4 to about 7 generations per second, so the fixed pace of 4 generations per second now holds even with 200 dwarves; turbo is about 3.5–5 times faster. On an M4 (4 performance + 6 efficiency cores) expect less, roughly ×3–4: to be measured there.

### 11.16 The deep mine (phase 8)

**Why.** The idea of the game is that a well-run clan goes very deep, to level 900–1000. Today it can't, for two reasons that are in the formulas, not in the clan:
- **The difficulty stops growing at a value that is probably out of reach.** All the mechanics arrive by level 16 (river 7, collapses 10, darkness 13, gas 16) and every parameter reaches its maximum by level 28 (ladder distance at 15, sense radius 3 in the dark at 17, energy budget 85% at 19, rock and tunnels at 21, water at 22, gas at 26, unstable rock at 28). From there on every level is the same, but the exam requirement keeps climbing to 85% (from level 23), and both measured clans already stopped at level 12 with 57% required.
- **The gold grows slower than the cost.** `50 · 1.2^(n−1)` is about 9,900 ♦ at level 30, 61,000 at 40, 380,000 at 50 (10⁸⁰ at 1000), while the income grows by 15% of the first level's per level. Even a perfect clan would stop around levels 35–45.

**Decisions (made with the owner):**
- **Pace:** a well-run clan reaches level 1000 in **a few hours** at the normal pace (4 generations per second). As a budget: about 3 hours ≈ 43,000 generations, about 40 generations per level on average.
- **After the teaching levels, bands that cycle.** The first levels keep teaching the mechanics one at a time. Then come bands of levels with a theme (for example flooded, collapsing, dark, gassy, mixed): at the start of a band a short wall while the clan adapts, then fast levels. Variety without difficulty that grows forever.
- **Gold is a light brake:** cost and income grow at the same rate, so a skilled clan almost always has the gold to descend; gold matters above all for the shop.
- **Rebirth stays postponed** (§11.13): first the curve from 1 to 1000, measured; rebirth is designed afterwards, by playing.
- **Measured, not guessed:** the requirement and the plateau of the teaching levels are set from what a clan actually reaches (step 8.1), and the curve is checked with full descents (8.4). The change alters what shop items are worth, so `RULES_VERSION` is bumped.

**The ceiling (8.1).** A clan with everything from the shop (200 dwarves, 6 maps, 32 neurons and a second layer, every sense, pickaxe and rations), infinite gold, going down from level 1 to 30 with a fixed **150 generations per level** whatever the exam says; at levels 12, 20 and 30 a copy trains 1000 generations more. Clan seed 1, exam = the best 10 on the 8 exam variants (80 attempts), "recent" = mean of the last 6 exams (30 generations).

| Levels | What is new | Best exam | Recent | Requirement today |
|---|---|---|---|---|
| 1 | | 53% | 45% | 30% |
| 2–6 | | 86–98% | 80–91% | 33–43% |
| 7–9 | river | 53–61% | 46–53% | 45–50% |
| 10–12 | collapses | 26–38% | 20–28% | 53–57% |
| 13–16 | darkness, then gas | 33–49% | 27–39% | 60–68% |
| 17–30 | the parameters reach their maximum by 28 | 23–41% (59% at 29) | 12–29% (54% at 29) | 70–85% |

Training longer: at level 12, +1000 generations take the best exam from 26% to 51% (recent 20% → 39%): slow but still rising. At level 20, +1000 generations: best 24% → 29%, recent stays at 12–20%. At level 30, +1000: best 30%, recent 18–21%, flat. A single exam on 8 fixed variants is noisy: one level's variants can be easy (59% at 29) or hard (24% at 28).

What it says: **from level 10 on, a fully equipped and trained clan reaches about 20–40%, and at full difficulty (17+) it stops at about 20–30% however long it trains.** The requirement of today (53–85%) is out of reach there: the curve is blocked by the formulas, not by gold or speed. Each mechanic halves the rate (river: 90% → 50%; collapses: 50% → 25%), and the tightening of the energy budget keeps it low between mechanics.

**The teaching levels (8.2).** What changed (`levels.ts`, `clan.ts`, `RULES_VERSION` 4):
- **The tightening stops at level 7** (`TIGHTEN_UNTIL`): tunnels, rock, food, ladder distance (16 cells) and energy budget (the best path costs 42–62% of the starting energy) stay as on level 7 from there on.
- **Each mechanic grows for 3 levels after it appears and then stays as it is** (`MECHANIC_RAMP`): water 4% → 5.2% (levels 7–10), unstable rock 1.5% → 2.1% (10–13), gas 25% → 31% (16–19); in the dark the senses shrink to 7, 6, 5 cells (13–15) and stop there (they used to go down to 3). From level 19 every level has the same parameters: only the layout changes.
- **The requirement stops at 45%** (`MAX_REQUIRED_RATE`, reached at level 7), below the ~60% target with a margin.
- **The exam uses 16 variants** instead of 8 (160 attempts): with 8, the same clan on the same parameters swung by about 10 points from one level to the next only because of which maps came out.
- **The cost grows like the income:** `50 · (1 + 0.15·(n−1))` (halved with the bands).

Two iterations, both with `npm run delve -- --generations 6000 --buy council` (clan seed 1) and the ceiling script of 8.1:
- **Tightening up to level 9:** the clan reached level 21; walls at 7 (669 generations), 10 (1354), 11 (2624), 13 (494), then levels 14–20 in 4 generations each, then stuck at 21 (exam 39%). On the settled parameters (levels 19–24) the ceiling script gave 33–51%: the requirement of 45% was too close.
- **Tightening up to level 7 (kept):** the clan reached **level 78** in 6000 generations.

| Levels | What is new | Generations (tightening up to 7) |
|---|---|---|
| 1–6 | | 215 in all |
| 7 | river | 669 |
| 8–9 | | 13 |
| 10–11 | collapses | 804 + 1394 |
| 12 | | 4 |
| 13 | darkness | 1439 |
| 14–19 | gas at 16 | 334 (139 at 17, 179 at 19) |
| 20–77 | nothing: same parameters | 995 in all: 4–9 per level, a few stops of 34–94, one of 389 (level 73) |
| 78 | | not passed in the last 100 generations (exam 38%) |

About 20 minutes at the normal pace to level 20, then about a level every 5 generations (the exam comes every 5): 58 levels in about 4 minutes. The occasional stops come from levels whose exam maps are harder than average.

**Learning or guards?** The trained clan (generation 6000, level 78) against a clan with exactly the same purchases (same network shape, senses, tools, 200 dwarves) but untrained brains, same procedure for both (the best 10 by 6 training variants, then the 16 exam variants): level 20: 48% against 1%; level 30: 58% against 0%; level 50: 49% against 1% (every dwarf of the trained clan: 47%, 59%, 45%; the clan is one lineage, so its dwarves are alike). The guards keep the bar still; reaching it is all learning. The ceiling script (150 generations per level) underestimated the deep levels (29–47%): the clan of the real descent, trained longer on the walls, does better, so the descent is the measure that counts.

**What is left:** from level 19 the mine no longer changes, so after the teaching walls the descent to 1000 would be a long walk without challenges. That is what the bands are for (8.3).

**The bands (8.3), in progress.** After level 19 the mine is cut into bands of 25 levels (`BAND_LEVELS`). Each band has a theme, and the five themes come in turn: the Flooded Deeps, the Shaking Halls, the Blind Depths, the Gas Vents, the Narrow Seams. Each time the themes come round they are 25% stronger (`CYCLE_STEP`), up to a cap (`MAX_CYCLE_STRENGTH`). Two changes came with them:
- **The exam rotates its maps.** Every exam uses 16 new variants (`round · 16 + v`). On 16 fixed maps level 43 stayed a wall for 9,300 generations: the clan had to beat those maps, not the level.
- **The cost is halved:** `25 · (1 + 0.15·(n−1))`. At 50, the clan was waiting for gold on 636 of 864 levels.

Every iteration was measured with `npm run delve -- --generations 20000 --buy council` (clan seed 1; the first one with 15,000). The pace budget is about 43,000 generations to level 1000 (3 hours at 4 generations per second):

| Iteration | Themes | Result |
|---|---|---|
| 1 | mild (water +5%, unstable +1%, …), cap ×1.5, the theme grows over 3 levels | level 864 in 15,000; no walls: 13–15 generations a level, paced by gold |
| 2 | the same ×3 | level 302 in 20,000: the Shaking Halls are a near-permanent wall (4,705, then 4,325, then over 5,548 generations); the other four themes make no wall at all (lantern and keen nose cancel the dark, the canary cancels the gas) |
| 3 | each theme pushes where the purchases don't reach: 1–2 fords; milder collapses; senses capped at 4 cells whatever was bought; gas in 70% of the tunnels at twice the cost; dearer path and less food | level 1742 in 20,000, level 1000 at generation 13,515 (about 56 minutes at the normal pace): too fast. Bands cost 100–800 generations, but the wall is not at the start; the Gas Vents cost 4 generations a level (the least possible); from the third cycle a band costs 150–300 |

Why iteration 3 had no walls at the band starts: the theme grew over the first 3 levels of the band, so the first level was often the easiest. The bands got easier going down because the clan had learned the five themes in the first cycle, and the cap ×1.5 was reached in the third. The gas stood only in the tunnels: the dwarves dug around it, and the canary showed them where it was.

Iteration 4:
- **The theme is at full strength from the band's first level** (no ramp).
- **The cap is ×2,** reached at cycle 4 (level 520). Growing for ever is not possible: past a point the levels stop being solvable.
- **The Gas Vents also fill a quarter of the dirt** (`gasInDirt`, half at ×2), around the gas in the tunnels, so the gas can't be dug around: about 230 gas cells of 1,200 at level 95 instead of 50 at level 19.

At their strongest every theme is solvable: 60 variants per theme at ×1 and at ×2, with no failures. The best path costs 50–53 energy (65–72 in the Narrow Seams).

Result of iteration 4: **level 1171** in 20,000 generations, and level 1000 at generation 17,685 (about 74 minutes at the normal pace, against a budget of about 43,000). Generations per band, by theme:

| Theme | Cycle 0 | Cycles 1–8 |
|---|---|---|
| Flooded Deeps | 850 (284 on the first level) | 145–270 |
| Shaking Halls | 570 | 470–1295 |
| Blind Depths | 425 | 175–280 |
| Gas Vents | 110 | 100–110 (4 a level: the exam passes at once) |
| Narrow Seams | 575 | 270–605 |

The wall at a band's start shows only once: level 20, the first band, 284 generations. After that, a band's first level costs about the same as the others: the clan has learned every theme in the first cycle, and a theme coming back is not new. Cycles 1–8 do not get harder, so the cap ×2 does not slow the descent. The Shaking Halls are the only theme that stays expensive, through scattered stops (up to 324 generations), not through a wall at the start. The gas in the dirt changed nothing: the Gas Vents are still the easiest band.

**Why the levels opened so fast: the exam was a lottery.** The trained clan of iteration 4 (level 1171) was put on band entrances with the theme at ×3.5, training until an exam reached each threshold. A single exam swings by ±20 points around the clan's real rate, because every exam has 16 new maps. On the Flooded Deeps the clan reached 68% at generation 15, while the mean of its last 20 exams was 43%. On the deep levels the clan's real rate settles around 42–48%, right at the requirement of 45%, so a level opened on the first lucky exam. Raising the theme's strength or the threshold made no controllable wall either: the clan passed by luck, or the wall became permanent (the Shaking Halls at ×3.5: mean 21%, no pass in 1000 generations).

**Iteration 5: the mean of 4 exams, and entrances** (decided with the owner):
- **The descent is decided on the mean of the level's last 4 exams** (`EXAM_WINDOW`, 640 attempts), not on one. Every level costs at least 20 generations.
- **The band's first level is its entrance:** the theme is stronger there (+1.5 at first). The other levels of the band keep the cycle's strength.
- **Levers that keep growing up to the strongest entrance:** a single ford from strength 3; senses down to 2 cells; gas draining 3 + 6·s a tick (×8 the gas cost halved a trained clan's arrivals, ×2 did nothing); the narrow path up to 92% of the energy; unstable rock +2% per unit of strength (at +3% the strongest entrance was permanent).

With the mean of 4 exams, the trained clan's real rate is about 50–53% on every theme. Reaching a mean of 45% took 20–80 generations on most entrances; on the Shaking Halls entrance at ×3.5, more than 400.

The full descent (30,000 generations, stopped at generation 17,191 when the session ended) reached **level 420**:

| | Generations |
|---|---|
| level 20 / 100 / 200 / 300 / 400 | 2,725 / 9,085 / 11,520 / 13,860 / 16,195 |
| Teaching walls | 620 (level 7), 895 (10), about 200 (11, 12) |
| Shaking Halls entrances | **3,145** (cycle 0), 95, 255, still on it after 586 (cycle 3) |
| Other entrances | 20–180, about the cost of an ordinary level from the second cycle |
| Ordinary band levels | mostly 20, the minimum; a few 30–75 |

The pace is now set by the minimum of 20 generations per level: about 24 generations per level from level 100 on, which projects level 1000 at about 31,000 generations (about 2 hours at the normal pace). The wall at a band's entrance appears only on the Shaking Halls: a trained clan adapts to the other themes in a few dozen generations, at any strength.

**Iteration 6: entrance strength per theme.** The entrance's extra strength is +2 for flooded, dark, gassy and narrow (×3 at first, ×4 at the cap) and +1 for the Shaking Halls (`ENTRANCE_EXTRA`). Every entrance is solvable in 60 variants out of 60.

The full descent (40,000 generations, 156 ms each on 11 workers, 1 h 44 min) reached **level 957**:

| | Generations |
|---|---|
| level 20 / 100 / 200 / 400 / 500 / 700 / 900 | 2,725 / 7,385 / 9,825 / 16,380 / 20,060 / 30,410 / 38,005 |
| Level 1000 (projected, about 38 a level) | about 41,500 (about 2 h 50 min at the normal pace) |
| Teaching walls | 620 (level 7), 895 (10), about 200 (11, 12) |

Entrances by theme, cycles 0 to 7:

| Theme | Entrance (cycle 0, 1, 2…) | Band total |
|---|---|---|
| Flooded Deeps | 199, then 19–44 | 495–1,395 |
| Shaking Halls | **1,114**, 19, 339, 564, **1,049**, 274, 99, 129 | 650–2,820 |
| Blind Depths | 19–139 | 750–1,185 |
| Gas Vents | 19–129 | 475–585 (every ordinary level at the minimum) |
| Narrow Seams | 124, 154, 414, 19, **859**, 529, 329 | 645–2,235 |

Compared with iteration 5, the Shaking Halls wall at cycle 0 fell from 3,145 to 1,114 generations, and the cap cycle (4) is the hardest for the Shaking Halls and the Narrow Seams, about 4 minutes at the normal pace. The pace is close to the target: level 1000 at about 41,500 generations against 43,000. Two themes still have no wall: the Flooded Deeps after cycle 0 and the Gas Vents, whose every ordinary level costs the minimum of 20 generations.

**Why two themes made no wall.** A theme made harder only by more of the same is nothing new to learn. The trained clan (level 957) still reached the ladder 61% of the time on an ordinary Gas Vents level: the gas lay in pockets the canary showed, and every path could go round them. The Flooded Deeps only added water and took fords away from the one river the clan crosses on every level; drowning is its main failure on every theme (16–52% of the runs), so the flood was more of a familiar problem. The owner's rule: the pace is only a guide; what matters is that every band is a challenge with something to learn.

**Snapshots.** Measuring a deep band used to mean a descent of hours. `npm run snapshot` saves a clan's brains, purchases and gold without its story (history, chronicle, hall of fame), and `npm run delve -- --load <snapshot> --level <n>` puts it straight on any level (`Clan.moveTo`: the exams start over, the brains stay). `snapshots/deep-clan.json` is the iteration 6 clan at level 957 (200 dwarves, every purchase).

**Iteration 7, set aside: a gas belt and two rivers.** A strip of gas from edge to edge with a few thin gaps, and a second river, so the two themes would have something new to learn. Measured from the snapshot, the belt was no wall either: the trained clan passed the cap entrance in 30 generations and the ordinary levels at 72%. The owner then pointed at the cause under all the themes: **the ladder was always near the start.** From level 7 it was 12–18 cells away (rows 13–19 of 30), and the best path never needed food: the generator put the ladder where it cost at most 62–72% of the starting energy, so the 9–13 mushrooms on a map only made up for mistakes. Variety in the maps comes before new rules; the belt and the second river were taken out.

**Iteration 8: hunger, the far ladders** (decided with the owner: a new teaching mechanic):
- **From level 4 the dwarves set out hungrier:** 90 energy, then 80, 70, and 60 from level 7 (a mushroom is still 30). On a 40×30 map, 100 energy reached almost everything: only 0–8% of the cells below row 10 cost more than 100 to reach, so far ladders would have been rare. At 60, half of them do.
- **A share of the ladders is beyond the starting energy** (`farShare`, 30% at level 4, 50% from level 7): the cheapest path without eating costs at least the starting energy (×1.3 from level 7). The generator checks such a ladder with a route that eats at most 3 mushrooms (`MAX_MEALS`) and still arrives with 10 energy (`chooseFarLadder`): for each mushroom, the most energy a route of 1, 2, 3 meals can have on eating it, never eating one twice, each leg kept off the other mushrooms. The search is cautious (it counts no meal eaten by chance and pays again for cells already dug), and a perfect dwarf walking the route reaches the ladder in every variant measured.
- **The other ladders are placed as before,** with the budget as a share of the hungrier start, so they are nearer. Below the river a normal ladder often doesn't fit in 60 energy; then the same map gets a far ladder.
- A fix on the way: digging from inside gas or water pays the gas or the water for the digging tick too, and the energy search did not count it. With the slack of the old ladders it didn't matter; on the long routes to far ladders a perfect dwarf died of it.

Over 60 variants per level (`chooseFarLadder` costs 2–8 ms per variant):

| Levels | Far ladders | Meals on the route | Ladder distance (min/median/max) |
|---|---|---|---|
| 1–3 | none | – | 6–12, as before |
| 4–6 | 18–42% | 1.1–1.4 | 7 / 13–16 / 32 |
| 7–19 | 70–87% | 2.0–2.1 | 12 / 22–25 / 32 |
| bands | 40–97% (Narrow Seams 40–52%, Flooded Deeps and Gas Vents 93–97%) | 1.9–2.5 | 11 / 18–25 / 32 |

The clan of the snapshot (trained with 100 energy, 120 with its rations) fell from 53–64% to 9–46% of arrivals on the deep levels: it has to learn again, and most of its failures are now energy and drowning.

Measured with the council:

| | Iteration 6 | Iteration 8 (hunger) |
|---|---|---|
| Fresh clan, generations per level 1–6 | 99, 19, 109, 29, 39, 54 | 99, 19, 109, 34, 64, 174 |
| Level 7 (water; hunger at 60) | 619 | **2,054** |
| Levels 8, 9 | 39, 24 | **829, 829** |
| Level 10 (collapses) | 894 | still on it after 3,780 (exams 16–47%, about 28% on average, 45% needed) |
| Snapshot clan on the Gas Vents entrance at the cap (845) | 20–60 | still on it after 2,000 (last exam 7%), though its training arrivals rose 6% → 22% and the exhausted fell 81% → 39% |

Hunger is a real challenge and the clans learn it, but too slowly: full hunger (60) arrives on level 7 together with the river, every teaching level after it is a wall, and on the strongest band entrances it adds to the theme until the level is out of reach.

**Iteration 9: softer hunger.** The starting energy stops at 70 (90, 80, 70 on levels 4–6, before the river); far ladders from level 6 (50%), their path without eating at least 1.2 × the starting energy; the guaranteed route keeps 20 energy at the ladder instead of 10 (`FAR_MARGIN`), so it eats 2–2.6 mushrooms. Every variant measured is solvable and a perfect dwarf walks it to the ladder.

| | Iteration 8 | Iteration 9 |
|---|---|---|
| Fresh clan, levels 1–6 | 99, 19, 109, 34, 64, 174 | 99, 19, 109, 34, 64, 199 |
| Level 7 (water) | 2,054 | **1,369** |
| Levels 8, 9 | 829, 829 | **79, 219** |
| Level 10 (collapses) | not passed after 3,780 | not passed after 5,800 (last exam 38%, 45% needed) |
| Snapshot clan, 1,000 generations on the cap entrances | – | not passed: Gas Vents 845 (last exam 11%, training arrivals 8% → 25%), Flooded Deeps 895 (29%, 20% → 36%), Shaking Halls 920 (17%, 26% → 42%) |

Softer hunger halved the wall of level 7 and made levels 8–9 short again, but level 10 (hunger with collapses) is still a wall the fresh clan does not pass, and the band entrances tuned for the old ladders are now too strong on top of hunger.

**Development paused here (2 December 2026)** by the owner's choice. State of the code: hunger (iteration 9) is in, the themes are those of iteration 6, `RULES_VERSION` is 4. What the next step would have been: make level 10 passable (the requirement on hungry levels, or fewer far ladders where collapses arrive), then retune the band entrances (`ENTRANCE_EXTRA`) on top of hunger, measuring from `snapshots/deep-clan.json` (made under iteration 6 rules: a fresh snapshot under the hunger rules would be a better start).

