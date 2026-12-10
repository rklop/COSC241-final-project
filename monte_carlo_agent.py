import cv2
import time
import random
import gymnasium as gym

from copy import deepcopy

import tetris_gymnasium.envs 
from simple_heuristic_agent import evaluate


ROLLOUTS = 5
ROLLOUT_DEPTH = 2
SAMPLE_SIZE = 3
GAME_OVER_SCORE = -1000

# monte carlo agent flow:

# main calls choose_best_plan() for the current tetris piece

# choose_best_plan() calls simulate_placements() to try every first placement 
# choose_best_plan() runs X = ROLLOUTS from each first placement that keeps the game going

# rollout_score() plays two more pieces and uses evaluate() to pick the best of up to three random placements for each piece
# rollout_score() scores the final board and total lines cleared, or declares game over

# choose_best_plan() returns the first move with the highest average rollout score

# main plays that move on the real board and repeats!


# try plans on copies of the game and return the distinct results
def simulate_placements(game, sample_size = None):
    avaliable_actions = game.actions
    plans = []

    for swap in [False, True]:

        if swap and game.has_swapped:
            continue

        for rotations in range(4):
            # the game ignores moves and rotations that are blocked.
            for movement_range in range(-game.width, game.width + 1):
                plan = []

                if swap:
                    plan.append(avaliable_actions.swap)

                plan += [avaliable_actions.rotate_clockwise] * rotations

                if movement_range < 0:
                    plan += [avaliable_actions.move_left] * abs(movement_range)
                elif movement_range > 0:
                    plan += [avaliable_actions.move_right] * movement_range

                plan.append(avaliable_actions.hard_drop)
                plans.append(plan)

    # shuffle the plans when a rollout asks for a sample
    if sample_size is not None:
        random.shuffle(plans)

    seen = set()
    placements = []

    for plan in plans:
        # stop adding placements once the sample size is reached
        if sample_size is not None and len(placements) >= sample_size:
            break

        game_simulation = deepcopy(game)

        # apply the plan to the game simulation
        for action in plan:
            observation, reward, terminated, truncated, info = game_simulation.step(action)

        
        lines_cleared = info["lines_cleared"]
        swapped = (plan[0] == avaliable_actions.swap)

        # we want to keep track of whether the exact result has been seen before
        # if so, we skip adding this placement to the list of distinct results
        result = (swapped, game_simulation.board.tobytes(), lines_cleared)

        # if the result has not been seen, add it to the list of distinct results
        if result not in seen:
            seen.add(result)
            placements.append((plan, game_simulation, lines_cleared))

    return placements


def rollout_score(game, cleared):
    for piece_number in range(ROLLOUT_DEPTH):
        # try a few random placements and continue from the best one.
        best_game = None
        best_lines = 0
        best_score = float("-inf")

        choices = simulate_placements(game, sample_size = SAMPLE_SIZE)
        
        for plan, game_simulation, lines_cleared in choices:
            if game_simulation.game_over:
                continue

            board = game_simulation.crop_padding(game_simulation.board)
            score = evaluate(board, {"lines_cleared": lines_cleared})
            
            if score > best_score:
                best_game = game_simulation
                best_lines = lines_cleared
                best_score = score

        if best_game is None:
            return GAME_OVER_SCORE

        game = best_game
        cleared += best_lines

    board = game.crop_padding(game.board)
    return evaluate(board, {"lines_cleared": cleared})


def choose_best_plan(env):
    game = env.unwrapped

    best_plan = [game.actions.hard_drop]
    best_score = float("-inf")

    for plan, game_simulation, lines_cleared in simulate_placements(game):
        if game_simulation.game_over:
            continue

        scores = [rollout_score(game_simulation, lines_cleared) for i in range(ROLLOUTS)]
        average_score = sum(scores) / ROLLOUTS
       
        if average_score > best_score:
            best_score = average_score
            best_plan = plan

    return best_plan


if __name__ == "__main__":
    # turn off gravity so the agent can rotate and move before dropping
    env = gym.make("tetris_gymnasium/Tetris", render_mode="human", gravity=False)
    env.reset(seed=42)
    random.seed(42)

    # keep track of total lines cleared for analysis purposes
    total_lines_cleared = 0

    truncated = False
    terminated = False
    endTime = time.monotonic() + 600  # create a 10 minute timer for data gathering

    while not terminated and not truncated and time.monotonic() < endTime:
        # choose the best plan using monte carlo rollouts
        plan = choose_best_plan(env)

        for action in plan:
            observation, reward, terminated, truncated, info = env.step(action)

            env.render()
            cv2.waitKey(100)

            if terminated or truncated:
                break

        total_lines_cleared += info.get("lines_cleared", 0)

    print("Game Over!")
    print("Total Lines Cleared:", total_lines_cleared)

    env.render()
    cv2.waitKey(0)

    env.close()
