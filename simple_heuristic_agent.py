import cv2
import time
import gymnasium as gym

from copy import deepcopy

from tetris_gymnasium.envs.tetris import Tetris
from features import total_height, max_height, holes, bumpiness, lines_cleared

# simple evaluation method for simple heuristics
def evaluate(board, info, mode = "combined"):
    # combined evaluation using multiple features
    if mode == "combined":
        return (
            1 * lines_cleared(info)
            - 0.5 * total_height(board)
            - 0.5 * holes(board)
            - 0.25 * bumpiness(board)
        )
    
    elif mode == "total_height":
        return -total_height(board)

    elif mode == "max_height":
        return -max_height(board)
    
    elif mode == "holes":
        return -holes(board)
    
    elif mode == "bumpiness":
        return -bumpiness(board)
    
    elif mode == "lines_cleared":
        return lines_cleared(info)
    
    else:
        raise ValueError(f"Unknown mode: {mode}")

def choose_best_plan(env, mode="combined"):
    # unwrap the environment to access the underlying game instance
    game = env.unwrapped

    best_score = float("-inf")
    best_plan = None

    for swap in [False, True]:

        # the game only allows one swap per piece 
        # if, for some reason we're considering a swap but the game has already swapped, skip this iteration
        if swap and game.has_swapped:
            continue

        # four total rotations
        for rotations in range(4):
            # we want to try all the possible horizontal movements of the piece (all the way left <--> all the way right)
            for movement_range in range(-10, 11):
                game_simulation = deepcopy(game)
                avaliable_actions = game_simulation.actions

                # a plan (sequence of actions)
                plan = []

                # if we're in the 'swap' loop
                if swap:
                    plan.append(avaliable_actions.swap)

                # rotate the piece by the rotation-loop count
                plan += [avaliable_actions.rotate_clockwise] * rotations

                # move the piece horizontally by the movement_range loop count
                if movement_range < 0:
                    plan += [avaliable_actions.move_left] * abs(movement_range)
                elif movement_range > 0:
                    plan += [avaliable_actions.move_right] * movement_range

                # when i first made this, i started with the assumption that we would end with a hard drop, so there
                # wouldn't be movements as the piece drops...
                # this is obviously not realistic, but it simplifies the implementation for me
                plan.append(avaliable_actions.hard_drop)

                # after the plan is made, test it on the simulation
                for action in plan:
                    observation, reward, terminated, truncated, info = game_simulation.step(action)

                    if terminated or truncated:
                        break

                # score the resulting placement
                if terminated or truncated:
                    # you can never 'win' the game, so if you're terminating, it means you LOST!
                    score = float("-inf")
                else:
                    board = game_simulation.crop_padding(game_simulation.board)
                    score = evaluate(board, info, mode = mode)

                # keep track of the best plan
                if best_plan is None or score > best_score:
                    best_score = score
                    best_plan = plan

    return best_plan

if __name__ == "__main__":
    # turn off gravity, so the model has more time to make decisions
    # we don't care about timing in this situation
    env = gym.make("tetris_gymnasium/Tetris", render_mode="human", gravity = False)
    env.reset(seed=42)

    # change the mode to choose a different heuristic 
    mode = "combined"

    # keep track of total lines cleared for analysis purposes
    total_lines_cleared = 0

    truncated = False
    terminated = False
    endTime = time.time() + 600 # create a 10 minute timer for data gathering

    while not terminated and not truncated:
        # choose the best plan
        plan = choose_best_plan(env, mode=mode)

        for action in plan:
            observation, reward, terminated, truncated, info = env.step(action)

            env.render()
            cv2.waitKey(100)

            if terminated or truncated:
                break
            elif time.time() >= endTime:
                terminated = True

        # evaluate after executing the action
        board = env.unwrapped.crop_padding(env.unwrapped.board)
        score = evaluate(board, info, mode=mode)

        total_lines_cleared += info.get("lines_cleared", 0)

    print("Game Over!")
    print("Total Lines Cleared:", total_lines_cleared)

    env.render()
    cv2.waitKey(0)

    env.close()

    
