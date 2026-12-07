def column_heights(board):
    # feature for the height of each column in the board
    rows, columns = board.shape
    heights = []

    for column in range(columns):
        height = 0

        # start from the top of the column
        # if a block is found, the height is the number of rows from the top to that block
        for row in range(rows):
            if board[row, column] != 0:
                height = rows - row
                break

        heights.append(height)

    return heights

def total_height(board):
    # feature for the total height of all columns in the board
    heights = column_heights(board)
    return sum(heights)

def max_height(board):
    # feature for the maximum height of any column in the board
    return max(column_heights(board))

def holes(board):
    # feature for the number of holes in each column of the board
    rows, columns = board.shape
    holes = 0

    for column in range(columns):
        hole_count = 0

        # is there a block above the current cell (doesn't need to be immediately above to be a hole)
        block_above = False

        for row in range(rows):
            if board[row, column] != 0:
                block_above = True

            # if the current square isn't taken, then check if the flag is set (block above)
            elif block_above:
                hole_count += 1

        holes += hole_count

    return holes

def bumpiness(board):
    # feature for the bumpiness of the board
    heights = column_heights(board)
    bumpiness = 0

    for col_height in range(len(heights) - 1):
        bumpiness += abs(heights[col_height] - heights[col_height + 1])

    return bumpiness

def lines_cleared(info):
    # simple helper to get lines cleared
    return info['lines_cleared']


