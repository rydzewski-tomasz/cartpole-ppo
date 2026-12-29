# cartpole-ppo

Reinforcement learning on [CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/),
written from scratch in PyTorch: a small network learns to balance a pole on a moving cart using
rewards only.

The project starts with the simplest policy gradient and adds one idea at a time until it becomes
PPO. Every training loop is written by hand and kept short, so that each step can be read and
compared with the previous one. Everything runs on a CPU.

**Result: PPO scores 500 out of 500 on new games with every one of 5 random seeds**, and gets there
in about half as many games as the earlier versions.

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

One detail matters in this game: a game cut off at 500 steps is not a failure. The critic estimates
the reward that would have followed, so that the last actions of a perfect game are not punished.

## Results

```bash
uv run python scripts/compare_algorithms.py  # 20 training runs, about 7 minutes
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
  runs (130 games), and another one collapsed to 9 points and never recovered. That is the score of
  a player who always pushes in the same direction.

![Scores of single seeds without and with clipping](docs/clipping.png)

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
