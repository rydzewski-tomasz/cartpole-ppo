# cartpole-ppo

Reinforcement learning on [CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/),
written from scratch in PyTorch: a small network learns to balance a pole on a moving cart using
rewards only.

The project starts with the simplest policy gradient and adds one idea at a time until it becomes
PPO. Every training loop is written by hand and kept short, so that each step can be read and
compared with the previous one. Everything runs on a CPU.

**Result: PPO scores 500 out of 500 on new games with every one of 5 random seeds**, and gets there
in about half as many games as the earlier versions.

![The same network before and after training](docs/before_after.gif)

![Average score of REINFORCE, actor-critic and PPO while learning](docs/learning_curves.png)

Lines are means of 5 seeds, shaded areas show the range between the worst and the best seed.

## The task

In every step the network sees four numbers (cart position, cart velocity, pole angle, pole angular
velocity) and pushes the cart left or right. Each step brings one point. The game ends when the pole
falls, the cart leaves the track, or after 500 steps.

Nobody tells the network which push was right. It only finds out how long the game lasted.

| Player | Average score |
|---|---|
| random pushes (1,000 games) | 22.6 |
| the author, at 30% of the normal speed (10 games) | 102.9 |
| PPO (100 games for each of 5 seeds) | **500** |

## From REINFORCE to PPO

| Version | What it adds | Code |
|---|---|---|
| REINFORCE | Actions followed by more reward than average become more likely. Later rewards count less (`gamma`). | [reinforce.py](src/cartpole_ppo/reinforce.py) |
| Actor-critic | A second network, the critic, predicts the reward to come, so an action is compared with what was expected in its state. Uses generalized advantage estimation (`gae_lambda`). | [actor_critic.py](src/cartpole_ppo/actor_critic.py) |
| PPO | Several policy updates on the same games. Clipping stops an action from pushing once its probability has changed by 20% in the direction it asks for. | [ppo.py](src/cartpole_ppo/ppo.py) |

The policy has 450 parameters and the critic 385.

## Why each step is needed

```bash
uv run python scripts/explain_steps.py  # draws the figures below, about a minute
```

Every action gets a rating after the game. A positive one makes the action more likely in similar
states, a negative one less likely. Most of the steps are about making this rating fairer. The
training figures show 5 seeds without the step on the left and with it on the right.

### Gamma: an action is responsible only for what comes after it

The simplest idea is to rate every action by the score of the whole game. This game was slightly
worse than average, so all 321 actions are blamed equally, even the good ones from the beginning.
Counting only the rewards that follow, with later ones discounted by `gamma`, moves the blame to
the end, where the game was lost:

![Ratings of all actions in one lost game, before and after](docs/why_gamma.png)

**In training: a faster start, but a less stable end.** After 300 games the average score is 300
instead of 148. Later, the whole-game version is the steadier one. When all games reach 500 points,
they are all equal to the average, so nothing changes any more. With `gamma`, the last actions of
a perfect game still get bad ratings, and the network can unlearn what it knows. The next two steps
fix this.

![Scores of single seeds with whole-game ratings and with gamma](docs/gamma_training.png)

### Critic: was it better than expected in this state?

Comparing every action with one common average is still unfair. An action in a hopeless position gets
a bad rating even if it was the best one available. The critic learns what to expect in each state,
and an action is rated by the difference. At first it knows little, but it soon learns to see
trouble coming:

![Predictions of the critic before a lost game ends, early in training and later](docs/why_critic.png)

Means over lost games of 5 seeds that lasted at least 100 steps (62 on the left, 98 on the right).
Shaded areas contain the middle half of the predictions. They still tend to be too optimistic just
before the end, a good reason to rely mostly on what really happened (`gae_lambda` = 0.95).

**In training: much more stable.** Both versions learn at a similar pace, but after 600 games
REINFORCE still falls back, even to a score of 299. Actor-critic never drops below 468. It also
includes the next step, but the critic alone already brings most of the improvement.

![Scores of single seeds with REINFORCE and with actor-critic](docs/critic_training.png)

### Bootstrapping: the step limit is not a failure

A game stopped after 500 steps would have gone on. If the missing rewards are counted as zero, the
last actions of a perfect game are punished for nothing. Instead, the critic estimates the rest:

![Ratings of all actions in a perfect game, before and after](docs/why_bootstrapping.png)

**In training: a small but visible gain.** Learning is not faster, but the small drops at the end
almost disappear, and every seed scores 500 in the final test instead of 490 to 499.

![Scores of single seeds without and with bootstrapping](docs/bootstrapping_training.png)

### Clipping: many updates, but careful ones

PPO updates the policy 10 times on the same games to learn more from each of them. Without a limit,
the policy can change too much before it plays again.

**In training: a lottery becomes reliable.** Without clipping, one seed collapsed to 9 points, the
score of a player who always pushes in the same direction, and never recovered. With clipping, every
seed succeeds.

![Scores of single seeds without and with clipping](docs/clipping.png)

## Results

```bash
uv run python scripts/compare_algorithms.py  # 30 training runs, about 11 minutes
```

Each version was trained on 1,000 games with 5 seeds, using the same learning rate (0.01) and
10 games per iteration. "Games to 450" is the point where the average of the last 5 iterations
reached 450, with the standard error of the mean:

| Version | Games to 450 | Score on 100 new games |
|---|---|---|
| REINFORCE | 458 ± 36 | 481.9 |
| Actor-critic | 442 ± 22 | 500.0 |
| **PPO** | **236 ± 15** | **500.0** |
| PPO without clipping | not reached by every seed | 401.9 |

- **PPO needs about half as many games.** It makes 10 policy updates per iteration instead of one.
- **The critic brings stability rather than speed.** REINFORCE learns as fast, but keeps losing
  part of what it has learned. The difference in games to 450 is within the noise.
- **Clipping is what makes the extra updates safe.** Without it, one seed was the fastest of all
  runs (130 games), and another one never learned to play.

Five seeds are enough to see these large effects, but not to rank versions that are close to each
other. The settings were not tuned separately for each version.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. PyTorch is installed as a CPU-only build.

```bash
uv sync
```

## Usage

Train one version and test it on 100 new games (one to two minutes):

```bash
uv run python scripts/train_reinforce.py
uv run python scripts/train_actor_critic.py
uv run python scripts/train_ppo.py
uv run python scripts/train_ppo.py --seed 1 --clip-range inf  # watch it collapse
```

Play the game yourself with the arrow keys, or measure the random player:

```bash
uv run python scripts/play.py
uv run python scripts/random_baseline.py
```

## Development

```bash
uv run pytest
uv run --group lint ruff check
uv run --group lint ruff format
```

## Project structure

```
src/cartpole_ppo/   library code (networks, algorithms, plots)
scripts/            command-line entry points
tests/              unit tests
docs/               images used in this README
outputs/            generated results and plots (git-ignored)
```

## License

[MIT](LICENSE)
