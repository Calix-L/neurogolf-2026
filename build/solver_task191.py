"""Python reference for task191: find 5x5 block of 1s (with 4s inside),
then at every position where the input's 4-pattern matches a rotation/reflection
of the block's 4-pattern (and the block's 1-positions have no 4s in input),
stamp the 1s from that rotation/reflection.
"""
import json
import numpy as np


def solve(grid):
    H = len(grid)
    W = len(grid[0])
    out = [row[:] for row in grid]

    # Find 1s bounding box (block of 1s with 4s inside)
    ones = [(r, c) for r in range(H) for c in range(W) if grid[r][c] == 1]
    if not ones:
        return out

    rs = [r for r, c in ones]
    cs = [c for r, c in ones]
    min_r, max_r = min(rs), max(rs)
    min_c, max_c = min(cs), max(cs)
    bh = max_r - min_r + 1
    bw = max_c - min_c + 1

    # Block must fit in 5x5
    if bh > 5 or bw > 5:
        return out

    # Extract 5x5 window containing the block (top-left aligned)
    # The window is rows min_r to min_r+4, cols min_c to min_c+4
    # Cells outside the actual block but in the 5x5 window are 0 (background)
    # But they might also be 4s (markers)!
    # Actually the existing solver uses a 5x5 window starting at (min_r, min_c).
    # Let me extract the 5x5 window.
    win_h = 5
    win_w = 5

    # Build the 5x5 "solid" (1-pattern) and "holes" (4-pattern)
    # Only cells within the actual block (i < bh, j < bw) are considered.
    # 4s outside the actual block bbox are NOT part of the pattern.
    solid = np.zeros((win_h, win_w), dtype=np.int8)
    holes = np.zeros((win_h, win_w), dtype=np.int8)
    for i in range(win_h):
        for j in range(win_w):
            if i < bh and j < bw:  # within actual block
                r = min_r + i
                c = min_c + j
                if r < H and c < W:
                    v = grid[r][c]
                    if v == 1:
                        solid[i, j] = 1
                    elif v == 4:
                        holes[i, j] = 1

    # match = holes - solid (where holes are 1, solid is 0; so match is +1 for 4s, -1 for 1s, 0 elsewhere)
    match = holes - solid  # int8, 5x5

    # Number of 4s in original block (within the 5x5 window)
    hole_count = int(holes.sum())

    # Generate 8 rotations of match and solid
    def rotations(m):
        # Returns list of 8 (rot, reflect) versions
        rots = []
        cur = m
        for _ in range(4):
            rots.append(cur)
            rots.append(np.fliplr(cur))
            cur = np.rot90(cur)  # CCW
        return rots

    match_rots = rotations(match)
    solid_rots = rotations(solid)

    # For each position in the grid, check if any rotation matches.
    # Match condition: sum(input_4 * match_rot) >= hole_count
    # = (4s in input at rotation's 4-positions) - (4s in input at rotation's 1-positions) >= hole_count
    # = all rotation's 4s are 4 in input AND no 4 in input at rotation's 1-positions.

    # Build 4-channel of input
    ch4 = np.zeros((H, W), dtype=np.int8)
    for r in range(H):
        for c in range(W):
            if grid[r][c] == 4:
                ch4[r, c] = 1

    # For each rotation, compute score at each valid position
    stamp = np.zeros((H, W), dtype=np.int8)
    for k in range(8):
        m = match_rots[k]  # 5x5
        s = solid_rots[k]  # 5x5
        # For each position (r, c) where 5x5 window fits in grid
        for r in range(H - win_h + 1):
            for c in range(W - win_w + 1):
                # Score = sum of ch4[r+i, c+j] * m[i, j]
                window_4 = ch4[r:r+win_h, c:c+win_w]
                score = int((window_4 * m).sum())
                if score >= hole_count:
                    # Stamp 1s from solid_rots[k]
                    stamp[r:r+win_h, c:c+win_w] |= s

    # Apply stamp to output: where stamp is 1 and output is 0, set to 1
    for r in range(H):
        for c in range(W):
            if stamp[r, c] == 1 and out[r][c] == 0:
                out[r][c] = 1

    return out


def main():
    d = json.load(open('input/task191.json'))
    all_match = True
    for i, ex in enumerate(d['train']):
        inp = ex['input']
        expected = ex['output']
        result = solve(inp)
        match = result == expected
        print(f'Train {i}: match={match}')
        if not match:
            all_match = False
            # Show diffs
            diff_count = sum(1 for r in range(len(inp)) for c in range(len(inp[0])) if result[r][c] != expected[r][c])
            print(f'  diffs: {diff_count}')

    # Test
    ex = d['test'][0]
    inp = ex['input']
    result = solve(inp)
    print(f'Test: solved (output has {sum(row.count(1) for row in result)} ones)')

    if all_match:
        print('ALL TRAIN MATCH')


if __name__ == '__main__':
    main()
