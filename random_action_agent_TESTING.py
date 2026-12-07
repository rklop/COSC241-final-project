import cv2
import gymnasium as gym

from tetris_gymnasium.envs.tetris import Tetris

if __name__ == "__main__":
    env = gym.make("tetris_gymnasium/Tetris", render_mode="human")

    # get the initial observation and info from the environment
    observation, info = env.reset()

    print("Inital observation:", observation)

    # observation contains a bunch of information about the game state
    # board: 24x18, playable area of tetris is 20x10 [print(board[:20, 4:14])]
    # 0 = empty space, 1 = space outside the game board, 2-8 = different types of tetrominoes

    # 2 = straight line 
    # 3 = square
    # 4 = T-shaped
    # 5 = S-shaped
    # 6 = Z-shaped
    # 7 = J-shaped
    # 8 = L-shaped

    # active_tetromino_mask: the mask of the currently active tetromino on the board
    # holder: the saved piece
    # queue: the upcoming four pieces 

    print("Inital info:", info)

    # info: how many lines cleared

    print(vars(env.unwrapped.actions))
    # avaliable actions (index at 0)
    # move left, move right, move down, rotate_clockwise, rotate_counterclockwise, hard_drop, swap, no_op

    terminated = False
    while not terminated:
        env.render()
        action = env.unwrapped.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        key = cv2.waitKey(100) # timeout to see the movement
    print("Game Over!")
