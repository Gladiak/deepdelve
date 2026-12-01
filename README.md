# Deep Delve ⛏️

**Raise a clan of dwarves whose brains are neural networks written from scratch, and watch them learn to dig deeper and deeper.**

![Deep Delve in the terminal: the infinite mine on the left, the clan's progress and chronicle on the right](docs/screenshot.svg)

Deep Delve is a small game about machine learning you can watch. Every dwarf is driven by a tiny neural network: no ML libraries, just matrices, backpropagation and evolution written by hand in TypeScript. Nobody tells the dwarves how to dig. Generation after generation, the ones that get further have more children, and the clan learns. The game runs in your terminal, drawn with the classic DOS characters.

## The infinite mine

The mine goes down forever. Each level hides a ladder `▼` that leads further down, and the dwarves only sense it when they get close: they have to search for it.

- **You don't command the dwarves, you raise them.** The clan trains on its own, in the background, on the deepest level it has reached. When enough dwarves find the ladder at the exam (on maps they have never seen) and there is gold for the winch, the whole clan goes down.
- **Each level is harder,** and every few levels something new is a wall to learn: an underground river to cross at the fords, unstable rock that collapses, darkness, invisible gas. You see the dwarves fail, then one finds the way, then all of them do.
- **You see what they learn.** A before-and-after race puts the champion the clan had when it arrived at the level against today's one. The panel shows how the games end (exhausted, drowned, buried, arrived) at the start of the level and now, and the chronicle tells the milestones: *"The clan has learned to cross the water at the fords: drowned 33% → 4%"*.
- **A council that learns to spend.** The gold buys new senses, a bigger brain, more dwarves or tools. A clan council buys on its own, judges each purchase by what really changed afterwards, and remembers it for the next clans. You can take over the shop whenever you like.
- **You can teach them.** Guide a dwarf yourself through a level, and the clan's champion learns from your moves.
- **Everything is saved.** Close the game, come back tomorrow: the clan is where you left it, with its lineages, its hall of fame and its story.

## Play

You need [Node.js](https://nodejs.org) 24 or later and a terminal at least about 70×26 characters (bigger is better: the mine grows to fill the window).

```bash
git clone https://github.com/Gladiak/deepdelve.git
cd deepdelve
npm install
npm start
```

Then just watch. A few keys:

| Key | |
|---|---|
| `c` | the brain of the dwarf on stage: what it decides and **why** |
| `b` | the shop (`s` lets the council buy on its own, or not) |
| `l` | the hall of fame: race an ancestor against today's champion |
| `g` | a lesson: guide a dwarf yourself |
| `space` · `t` · `+` `-` | pause · turbo · stage speed |
| `?` · `q` | help · quit (the clan is saved) |

`npm start -- --new` starts a new clan. All the options, the details of every mechanic and the measuring tools are in the **[technical guide](docs/TECHNICAL.md)**.

## The lab

Before the infinite mine there were five phases of experiments, and they are all still playable: evolution step by step, champions trained for hundreds of generations, NEAT networks that grow their own shape, students that learn by imitating a teacher (or you), and a browser version that draws the full network graph.

```bash
npm start -- --lab
npm run web
```

## How it works

- **A neural network from scratch** (`src/nn`): forward pass, backpropagation with gradient checks, a network that learns XOR. Every line is commented to be read and understood.
- **Neuroevolution** (`src/evo`, `src/neat`): tournament selection, crossover, mutation, elitism; NEAT with speciation for networks that change shape.
- **A dwarf's senses** are numbers: what is in the cells around it, its energy, the direction of gold and food, the ladder when it is close. Its network turns them into one of five actions.
- **Imitation learning** (`src/learn`): behavior cloning and DAgger, to learn from a champion or from the player.
- **A contextual bandit** (`src/delve/council.ts`): the clan council, a small piece of reinforcement learning that learns which purchase helps in which situation.

The [design document](DESIGN.md) tells the whole story: every rule, every experiment with its numbers, and the choices that came out of them (including the ones that didn't work).

## Documentation

- **[Technical guide](docs/TECHNICAL.md):** all keys and options, the shop, the lab, the measuring scripts, the included genomes, the code structure.
- **[Design document](DESIGN.md):** the rules of the world, the brain, the evolution, the infinite mine and the experiments behind every choice.
- **[AGENTS.md](AGENTS.md):** guidelines for contributing (people and AI coding agents).

## License

[MIT](LICENSE) © 2026 Filippo Verni
