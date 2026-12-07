# quick-start from github
# random action agent 

import cv2
import gymnasium as gym

from tetris_gymnasium.envs.tetris import Tetris

if __name__ == "__main__":
    # creates a tetris game and stores it in env (short for environment)
    # the environment is responsible for managing the game state, rendering, and handling actions
    env = gym.make("tetris_gymnasium/Tetris", render_mode = "human")
    
    # random seed
    env.reset(seed=42)

    terminated = False
    
    while not terminated:
        # render the current state of the game
        env.render()

        # take a random action from the action space
        action = env.action_space.sample()

        # perform the action in the environment and get the new observation, reward, and status
        observation, reward, terminated, truncated, info = env.step(action)

        # the observation is the new state of the game, the reward is the reward received,
        # terminated indicates if the game has ended, truncated indicates if the game was cut short,
        # and info contains additional information about the step
        key = cv2.waitKey(100) # timeout to see the movement

    print("Game Over!")



