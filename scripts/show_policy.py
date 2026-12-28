"""Show what an untrained policy network answers for one CartPole state."""

import gymnasium as gym
import torch
from torch.distributions import Categorical

from cartpole_ppo.model import PolicyNetwork

SEED = 0


def main() -> None:
    torch.manual_seed(SEED)  # makes the initial weights and the drawn actions repeatable
    policy = PolicyNetwork()
    print(f"Parameters: {sum(p.numel() for p in policy.parameters())}")

    env = gym.make("CartPole-v1")
    observation, _ = env.reset(seed=SEED)
    env.close()

    with torch.no_grad():  # no learning here
        logits = policy(torch.as_tensor(observation))
    choice = Categorical(logits=logits)  # applies softmax and can draw actions
    actions = choice.sample((10,))

    print(f"State:          {[round(x, 3) for x in observation.tolist()]}")
    print(f"Logits:         {[round(x, 3) for x in logits.tolist()]}")
    print(f"Probabilities:  {[round(x, 3) for x in choice.probs.tolist()]}  (left, right)")
    print(f"10 draws:       {actions.tolist()}  (0 = left, 1 = right)")


if __name__ == "__main__":
    main()
