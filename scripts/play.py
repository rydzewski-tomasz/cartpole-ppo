"""Play CartPole yourself: hold an arrow key to push the cart, space starts a game, Esc quits.

The game has no "do nothing" action. When no arrow is held, the script pushes left and right
in turns, which almost cancels out.
"""

import argparse

import gymnasium as gym
import pygame

KEY_TO_ACTION = {pygame.K_LEFT: 0, pygame.K_RIGHT: 1}


def read_keys() -> list[int]:
    """Return the keys pressed since the last call. Closing the window counts as Esc."""
    keys = []
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            keys.append(pygame.K_ESCAPE)
        elif event.type == pygame.KEYDOWN:
            keys.append(event.key)
    return keys


def choose_action(keys: list[int], last_action: int) -> int:
    """Return the direction of the arrow key in use, or the opposite of the last push."""
    held = pygame.key.get_pressed()
    for key, action in KEY_TO_ACTION.items():
        if key in keys or held[key]:  # `keys` catches taps shorter than one step
            return action
    return 1 - last_action


def wait_for_start(env: gym.Env) -> bool:
    """Show the starting position until space (True) or Esc (False) is pressed."""
    while True:
        env.render()
        keys = read_keys()
        if pygame.K_ESCAPE in keys:
            return False
        if pygame.K_SPACE in keys:
            return True


def play_episode(env: gym.Env) -> int | None:
    """Play one game and return its score, or None if the player quit."""
    action = 0
    score = 0
    done = False
    while not done:
        keys = read_keys()
        if pygame.K_ESCAPE in keys:
            return None
        action = choose_action(keys, action)
        _, reward, terminated, truncated, _ = env.step(action)  # also draws the new frame
        score += int(reward)
        done = terminated or truncated
        pygame.display.set_caption(f"CartPole - score {score}")
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=15, help="steps per second (real time: 50)")
    args = parser.parse_args()

    env = gym.make("CartPole-v1", render_mode="human")
    env.unwrapped.metadata["render_fps"] = args.fps
    env.reset()
    pygame.display.set_caption("CartPole - press space to start")

    scores = []
    while wait_for_start(env):
        score = play_episode(env)
        if score is None:
            break
        scores.append(score)
        print(f"Game {len(scores)}: {score}")
        env.reset()
        pygame.display.set_caption(f"CartPole - last score {score}, press space to play again")
    env.close()

    if scores:
        print(f"Average: {sum(scores) / len(scores):.1f}, best: {max(scores)}")


if __name__ == "__main__":
    main()
