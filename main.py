import os


UNKNOWN_BITS = b'0' * 63 + b'1' + b'0' * 192


def classify(clues, shared, target, free):
    # Bit k of a state's value means that k mines can precede this step.
    layers = []
    # Each clue has a four-bit lane. After propagation its remaining
    # mine and safe counts both fit in three bits. A subtraction that
    # underflows any lane sets a guard bit in the first such lane.
    need = capacity = left = 0
    steps = [0] * (shared.bit_length() + 1)
    pending = []
    unit = 1
    for mask, count in clues:
        common = mask & shared
        if not common:
            target -= count
            continue
        need |= count * unit
        capacity |= mask.bit_count() * unit
        left |= common.bit_count() * unit
        pending.append((common, (mask ^ common).bit_count()))
        while common:
            pos = common.bit_length()
            steps[pos] |= unit
            common ^= 1 << (pos - 1)
        unit <<= 4
    # Repeating hexadecimal 8, one guard per packed clue.
    remaining = (unit - 1) // 15
    guard = remaining << 3

    # A partly visited clue always outranks an untouched one. Thus each
    # connected component finishes before another starts, and its states
    # merge into a single set of mine totals at the boundary.
    order = []
    active = 0
    while remaining:
        # An active clue has at most seven shared cells left. Select the
        # minimum across its three count bits, most significant first.
        choices = active
        if choices:
            choices = choices & ~(left >> 2) or choices
            choices = choices & ~(left >> 1) or choices
            choices = choices & ~left or choices
        else:
            choices = remaining
        unit = choices & -choices
        clue, private = pending[unit.bit_length() // 4]
        mask = clue & shared
        shared ^= mask
        while mask:
            bit = mask & -mask
            step = steps[bit.bit_length()]
            order.append(step)
            active |= step
            left -= step
            mask ^= bit
        remaining ^= unit
        active &= remaining
        if private:
            order.append((unit, private))

    # A node holds reachable prefix counts and the subset with a completion.
    states = {need: [1, 0]}
    for step in order:
        following = {}
        node = following.setdefault
        edges = []
        if type(step) is tuple:
            # Remaining demand fixes the private block's mine count.
            unit, size = step
            shift = unit.bit_length() - 1
            capacity -= size * unit
            for remaining, src in states.items():
                k = (remaining >> shift) & 7
                reduced = remaining - (k << shift)
                dst = node(reduced, [0, 0])
                dst[0] |= src[0] << k
                edges.append((src, dst, k))
        else:
            size = 1
            capacity -= step
            for remaining, src in states.items():
                if not (capacity - remaining) & guard:
                    dst = node(remaining, [0, 0])
                    dst[0] |= src[0]
                    edges.append((src, dst, 0))
                reduced = remaining - step
                if not reduced & guard:
                    dst = node(reduced, [0, 0])
                    dst[0] |= src[0] << 1
                    edges.append((src, dst, 1))
        layers.append((size, edges))
        states = following
    totals = states[0][0]

    # The free cells absorb any leftover count up to their capacity.
    valid = totals & ((1 << (target + 1)) - 1)
    valid &= -1 << max(0, target - free)
    mines = free if valid << free == 1 << target else 0
    safe = free if valid == 1 << target else 0

    # Keep only prefix counts with a completion, tracing one cell at a time.
    states[0][1] = valid
    for size, edges in reversed(layers):
        can_mine = can_safe = 0
        for src, dst, k in edges:
            a = src[0] & (dst[1] >> k)
            if a:
                src[1] |= a
                can_safe |= size - k
                can_mine |= k
        if not can_safe:
            mines += size
        if not can_mine:
            safe += size
    return mines, safe


def propagate(clues, unknown, mines):
    while True:
        pending = []
        before = unknown
        for mask, count in clues:
            count -= (mines & mask).bit_count()
            mask &= unknown
            if count:
                if count != mask.bit_count():
                    pending.append((mask, count))
                    continue
                mines |= mask
            unknown ^= mask
        clues = pending
        if before == unknown:
            return clues, unknown, mines
        # Revisit the nearest constraints first when deductions propagate
        # against the direction of the previous sweep.
        clues.reverse()


def solve(rows, cols, total):
    stride = cols + 2
    neighborhood = 7 * (1 + (1 << stride) + (1 << (2 * stride)))
    # Two zero bits separate rows so shifts never wrap around a side.
    board = b'::'.join(rows)
    unknown = int(board.translate(UNKNOWN_BITS)[::-1], 2) << (stride + 1)
    size = unknown.bit_count()
    if total == 0 or total == size:
        return total, size - total
    clues = []
    empty = 0
    for pos, ch in enumerate(board):
        if ch == 48:
            empty |= neighborhood << pos
        elif ch < 58:
            clues.append((neighborhood << pos, ch - 48))
    clues, unknown, mines = propagate(clues, unknown & ~empty, 0)

    # A strict subset has a smaller integer mask. Subtract previously
    # processed equations to split nested clues into disjoint parts.
    reduced = []
    changed = False
    for mask, count in sorted(clues):
        for other, n in reversed(reduced):
            both = mask & other
            if not both:
                continue
            if both == other:
                mask ^= other
                count -= n
                if not mask:
                    break
                changed |= not count or count == mask.bit_count()
            elif count != n:
                # Only the larger demand can fill its exclusive cells.
                high = mask if count > n else other
                if abs(count - n) == (high ^ both).bit_count():
                    mines |= high ^ both
                    unknown &= ~(mask ^ other)
                    changed = True
        if mask:
            reduced.append((mask, count))
    clues = reduced
    if changed:
        clues, unknown, mines = propagate(clues, unknown, mines)

    fixed = mines.bit_count()
    remaining = unknown.bit_count()
    clear = size - remaining - fixed
    target = total - fixed
    if not target:
        return fixed, size - fixed
    if target == remaining:
        return total, clear

    seen = shared = 0
    for mask, count in clues:
        shared |= seen & mask
        seen |= mask
    free = (unknown ^ seen).bit_count()
    extra, empty = classify(clues, shared, target, free)
    return fixed + extra, clear + empty


def main(source="/input", destination="/output"):
    name, = os.listdir(source)
    with open(source + "/" + name, "rb") as batch:
        lines = batch.read().splitlines()
    answers = []
    i = 1
    for _ in range(int(lines[0])):
        r, c, m = map(int, lines[i].split())
        i += 1
        mines, safe = solve(lines[i:i + r], c, m)
        i += r
        answers.append(f"{mines} {safe}\n")
    with open(destination + "/" + name[:-3] + ".out", "w") as output:
        output.write("".join(answers))


if __name__ == "__main__":
    main()
