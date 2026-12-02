# Deep Delve: technical guide

Everything about running, playing and measuring Deep Delve in detail. For the presentation see the [README](../README.md); for the design, the rules and the experiments behind every choice see [DESIGN.md](../DESIGN.md); for contributing see [AGENTS.md](../AGENTS.md).

## Requirements

- Node 24 or later (it runs TypeScript directly, no build step for the terminal game and the scripts).
- A terminal with Unicode: the infinite mine needs at least about 70×26 characters, the lab 120×30 (at 132×34 the nodeDwarves-style frame appears). 24-bit colours are detected automatically; with macOS Terminal.app the 256-colour palette is used (`--colors truecolor|256` to force it).

## The infinite mine in detail

The mine goes down forever; each level has a ladder `▼` to find. The clan (100 dwarves) trains on its own on the deepest level it has reached, at 4 generations per second, in a background worker thread.

- **To go down** you need two things: the **exam** (every 5 generations, the 10 best on 8 variants of the level never seen in training) must reach the ladder often enough, from 30% at level 1 up to 85%, and you need the **gold** for the winch. When both are there, the clan **goes down on its own**; with `a` you switch to manual descent (for example to spend gold in the shop before going down) and go down with `d`.
- **Each level is harder:** fewer tunnels, fewer mushrooms, the ladder farther away. Every now and then a new mechanic arrives that is a wall to learn: a **river** to swim across (level 7), **unstable rock** that collapses (10), **darkness** that shortens the senses (13), invisible **gas** (16).
- **The clan saves itself** to `saves/clan.json` and picks up where it left off when you reopen it. Each dwarf has a name and a lineage (Durin founds a lineage, his descendants are "Nori of Durin", "Fili of Durin"…); the **chronicle** tells who reaches the ladder first, the exams, the dominant lineages, the purchases and the descents. When the clan goes down, its champion enters the **hall of fame**: you can race it against today's champion.
- **On stage** is the clan's exam champion (the dwarf that reached the ladder most often at the last exam) attempting the level, slowly (6 ticks per second, `+`/`-` to change). The exam is a count: "exam 26/80 ≥24" means 26 of 80 attempts reached the ladder and 24 are needed, so not every dwarf has to make it. When the clan goes down, the stage first replays the dwarf that took it down reaching the ladder. With `c` you see its brain: the network's outputs and **why** it picks that action.
- **You can see what they learn.** One game in three on stage is a **before and after** race: the champion the clan had when it arrived at the level against today's one, on the same map. The panel shows **how games end** (arrived, exhausted, drowned, buried) at the start of the level and now, with a ✓ on what changed most, and the chronicle tells the milestones ("The clan has learned to cross the water at the fords: drowned 33% → 4%").
- **The clan council buys for you, and learns.** By default the council spends the gold on its own: it looks at what kills the clan most (energy, drowning, collapses, wandering), buys the item that helped most in that situation before (keeping the gold for the next descent), then watches the next 40 generations and judges how much it really helped (on the exam when there are enough exams), beyond the progress the clan was already making. It buys mainly when the clan is stuck, not while it is improving on its own. Its experience is saved in `saves/knowledge.json`, shared by every clan in that folder: a new clan starts from scratch, its council doesn't (the chronicle says at the start what it remembers). Estimates made under older game rules count half and get tested again. `--forget` sets the experience aside (kept as `knowledge.json.bak`). The chronicle tells each choice and each verdict; the shop shows the council's estimate next to each item. `s` turns it off and the shop is yours.
- **The stage fills the window.** The map on stage takes all the space the panel leaves free (from 30×24 up to 120×70 cells): widen or shrink the terminal and the next game on stage uses the new size. Training and exams always use the standard 40×30 maps, so the clan's progress doesn't depend on your window; a bigger stage is the same level with more room around it. The infinite mine needs at least about 70×26 characters.

### Keys

| Key | Action |
|---|---|
| `a` | auto descent on/off (on by default) |
| `d` | go down to the next level by hand (when the requirement is met) |
| `b` | shop: senses, brain, clan, tools (one letter to buy) |
| `s` | the clan council buys on its own (on by default) / the shop is yours |
| `l` | hall of fame: `↑` `↓` and `enter` for a race against today's champion |
| `g` | lesson: you guide a dwarf (arrows/`WASD`), `enter` teaches your moves to the clan, `r` another map, `esc` cancels |
| `c` | brain of the dwarf on stage / chronicle |
| `space` | pause (clan and stage) |
| `t` | turbo: generations as fast as possible |
| `+` `-` | stage speed |
| `n` | skip to the next game on stage |
| `?` | help |
| `q` | quit (the clan is saved) |

### The shop

| Category | Items |
|---|---|
| Senses | memory (the previous action), echo (free space in 8 directions), keen nose (+2 cells of range, ×3), water sense, lantern (against darkness), canary (senses gas) |
| Brain | +4 neurons (×5), second layer |
| Clan | +20 dwarves (×5), +1 training map (×3) |
| Tools | pickaxe (digging −20%, ×2), rations (+20 energy, ×3) |

A new sense starts switched off for the network: you can watch the clan learn to use it. New neurons and layers don't make the clan forget what it already knows.

### Commands

```bash
npm start -- --new --seed 7            # a new clan (overwrites saves/clan.json); its council keeps the experience
npm start -- --new --forget            # everything from scratch, the council's experience too (kept as a .bak)
npm start -- --save saves/altro.json   # another clan in another file
npm run delve -- --generations 2000    # no graphics: how many generations each level takes
npm run snapshot -- --load saves/clan.json --save snapshots/deep-clan.json   # a clan's brains without its story
npm run delve -- --load snapshots/deep-clan.json --level 845 --generations 300   # try a deep level from the snapshot
npm start -- --workers 4               # the clan's games on 4 threads (0 = all in one thread)
```

`snapshots/deep-clan.json` is a clan trained down to level 957 (40,000 generations, every purchase made by the council). Deep levels can be tried from it with `--level` without the whole descent first; `--load` never changes the file unless `--save` names it. To watch it on screen, copy it to another save and open it: `npm start -- --save saves/deep.json` after `cp snapshots/deep-clan.json saves/deep.json`.

The clan's games are played on every core but one by default (`--workers`, for both `npm start` and `npm run delve`). The number of workers changes only the speed, never the results: the same seed gives the same clan with 0, 1 or 11 workers. On an M4 Pro (12 cores) a generation is about 5 times faster with 11 workers than in one thread (DESIGN.md §11.15).

`npm start -- --snapshot` prints one screen without a keyboard (with the saved clan, or a new one with `--new`); `npm run screenshot -- --save saves/clan.json --out docs/screenshot.svg` turns that screen into an SVG image.

## The lab

The scenarios of phases 0–5, with evolution, champions and Play mode:

```bash
npm start -- --lab                                          # evolution in the Classic scenario
npm start -- --lab --scenario deep                          # Deep scenario
npm start -- --lab --mode champion                          # start in Champion mode
npm start -- --lab --mode manual                            # start in Play mode
npm start -- --lab --genome genomes/classic-rays.json       # watch a saved genome
npm start -- --lab --algo neat                              # evolution with NEAT
npm start -- --help                                         # all options
```

In windows narrower than 120 columns (down to 78) the lab map uses one character per cell.

**Lab keys** (press `?` to see them in game):

| Key | Action |
|---|---|
| `1` `2` `3` | Evolve, Champion, Play |
| `p` | Classic / Deep scenario |
| `+` `-` | speed |
| `space` `.` | pause, one tick at a time |
| `↑` `↓` `tab` | choose the dwarf to watch |
| `g` `t` `x` | +1 generation, turbo (50 generations), stop |
| `a` `r` | algorithm (layered network / NEAT), new run |
| `c` `i` `m` | another genome, everyone in the same mine, new map |
| `w` | save the selected dwarf's genome to `genomes/salvati/` |
| `f` | show/hide the ghosts: the dwarves from the other copies of the mine (only in the tunnels) |
| arrows / `WASD`, `space` | in Play: move and dig, stay still |
| `o` `l` | in Play: record your moves, train the student |
| `q` | quit |

**The map** uses the nodeDwarves characters (code page 437) and, like nodeDwarves, no background colors: each cell has its own character and color, and dug tunnels stay empty.

| | | | |
|---|---|---|---|
| `☻◄` selected dwarf (cyan) | `☻` other dwarves | `x` dead dwarf | `φ` mushroom (red) |
| `♦` gold (yellow) | `.,` `':` dirt (brown, dotted texture) | `##` rock (grey) | `▒▒` bedrock (border) |
| `≈≈` water (blue) | `%` unstable rock (orange) | `·` dwarf trail (light blue) | `·` toward the gold it senses (golden) |
| `▼▼` ladder (infinite mine) | `~` gas (infinite mine) | | |

Dug tunnels are empty. In the dark levels of the infinite mine, cells beyond the dwarf's senses are dark. If the screen gets garbled, `Ctrl-L` redraws it.

An incoming collapse colors its whole area red and shows the ticks remaining.

**The right panel** shows the selected dwarf, the network's 5 outputs (the choice is `►`), the hidden layer in color and the **why** of the choice: the inputs that pushed hardest toward that action (gradient × input), then the dwarves and the fitness chart.

### Other commands

```bash
npm test
npm run train -- --scenario deep --generations 600 --seed 1 --out genomes/mio.json
npm run compare -- --random classic --versus genomes/alpha-champion.json genomes/classic-rays.json
npm run imitate -- --teacher genomes/alpha-champion.json --dagger 2 --out genomes/allievo.json
```

`npm run train` evolves without rendering and at the end compares, on never-seen maps, the best of the first generation with the champion of the last (gold, lifetime, mushrooms, causes of death). It accepts `--algo mlp|neat`, `--scenario`, `--view grid3|grid5|rays`, `--memory none|action|hidden`, `--competitors`, `--crossover uniform|onePoint`, `--survival`, `--population`, `--eval-maps`, `--mut-rate`, `--mut-sigma` and `--elite`.

`npm run imitate` uses backpropagation to train a network that imitates a champion (behavior cloning, then DAgger) or hand-recorded games (`--demos partite.json`).

`npm run compare` plays several saved genomes on the same maps; `--random classic|deep` adds a random network as a baseline, `--versus` also puts them all in the same mine.

### Scenarios

- **Classic** (phases 0–3): dirt, rock, gold and mushrooms; each dwarf on its own; network 35 → 12 → 5.
- **Deep** (phase 4): water pools (you can drown), unstable rock that collapses (often next to gold), a mushroom sensor, a count of the other dwarves and memory of the last move; network 61 → 12 → 5.

### Lab modes

- **Evolve:** the population (100 dwarves, layered network or **NEAT**) evolves in a worker thread; the mine replays the 10 best of the last generation. **Turbo** runs N generations without rendering. The chart shows maximum, mean and median fitness.
- **Champion:** pick one of the included genomes or load a saved one (JSON) and watch it on a map of your choice, next to the best of the evolution in progress. With **Same mine** they all play together and compete for the gold.
- **Play:** you guide the dwarf (arrows/WASD to move and dig, space to stay still, R to restart); the brain panel shows what the champion would do in your place. With **Record** your moves become examples and **Train student** trains a network that plays like you.

Clicking a dwarf shows its network: node color = activation, edges = weights or **contributions** (weight × input, that is, what is pushing the decision at that moment). On the mine, the neighbors the dwarf reads, the direction of the gold it senses and incoming collapses with their countdown are highlighted.

### The included genomes

Gold collected per map on 100 new maps, alone and all together in the same mine (details in DESIGN.md, phase 5):

| File | Scenario | How it was made | Alone | Together |
|---|---|---|---|---|
| `alpha-champion.json` | classic | layered network, 500 generations | 4.52 | 3.19 |
| `classic-student.json` | classic | imitation learning from the alpha (cloning + DAgger) | 4.48 | 3.55 |
| `classic-neat.json` | classic | NEAT, 500 generations | 2.83 | 2.59 |
| `classic-rays.json` | classic | layered network with ray view, 500 generations | **6.06** | **5.10** |
| `deep-champion.json` | deep | layered network, 1000 generations | **3.21** | 2.30 |
| `deep-student.json` | deep | imitation learning from the deep champion | 3.06 | **2.40** |
| `deep-neat.json` | deep | NEAT, 600 generations | 1.07 | 0.87 |

## Code structure

Deep Delve runs only on the command line. The simulation code (`src/nn`, `src/world`, `src/agent`, `src/evo`, `src/sim`, `src/delve`) does not depend on the screen and runs identically in the game, in worker threads, in the tests and in the scripts. Details, rules, experiments and choices are in [DESIGN.md](../DESIGN.md).
