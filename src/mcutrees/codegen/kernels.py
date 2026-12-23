"""The ways to write a forest as C. Each turns a Forest into tables, helper functions and the scoring body.

  compact: a preorder node array walked in a loop. Any depth.
  packed : compact with the class scores of the leaves packed (--compress).
  shared : complete trees with 4-byte questions, walked without branches at every position of a window (--share).

compact compares float thresholds as integers: the bit pattern of a float32 is turned into a key whose signed order is the
float order, so no floating-point compare is needed and the result is the same on every compiler setting. If a model has
no negative threshold the bit pattern itself will do, which saves instructions at every question.
"""

import struct
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..errors import Unsupported
from ..ir import Forest, Tree
from ..shared import LIMIT, NO_PAIR, NO_PAIR_WIDE, SharedForest

SIZES = {"int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4, "uint_least8_t": 1}

KEY_FUNCTION = """
static int32_t {p}_key(const float *v)   /* the bits of a float as an integer; inputs are not NaN */
{{
  union {{ float f; uint32_t u; int32_t i; }} c;
  c.f = *v;
{order}  return c.i;
}}
"""
NEGATIVE_ORDER = "  c.u ^= (0u - (c.u >> 31)) >> 1;   /* puts negative values in the right order */\n"


@dataclass(frozen=True)
class KernelCode:
    declarations: str      # tables and static functions, placed before the public functions
    body: str              # statements of <p>_scores after the base values are set
    table_bytes: int       # exact size of the const tables in flash (the code itself is not counted)
    header: str = ""       # more public declarations, for the header
    functions: str = ""    # more public functions, placed last


def float_key(value: float) -> int:
    """For non-NaN x and t != -0.0:  x <= t  <=>  key(x) <= key(t). For t >= 0 the plain bits of x do as key(x)."""
    bits = struct.unpack("<i", struct.pack("<f", value))[0]
    return bits ^ 0x7FFFFFFF if bits < 0 else bits


def array(ctype: str, name: str, items: list[str], per_line: int = 8) -> str:
    rows = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    body = ",\n  ".join(rows or ["0"])
    return f"static const {ctype} {name}[{max(1, len(items))}] = {{\n  {body}\n}};\n"


def leaf_type(forest: Forest) -> str:
    if forest.kind == "rf":
        return "uint_least8_t"                       # class probabilities 0..255
    small = all(t.value.min() >= -32768 and t.value.max() <= 32767 for t in forest.trees)
    return "int16_t" if small else "int32_t"


ROLLED = """
/* TI's compiler would unroll the loops marked with this, which costs up to 2 KB of flash */
#if defined(__clang__)
#define {P}_ROLLED _Pragma("clang loop unroll(disable) vectorize(disable)")
#else
#define {P}_ROLLED
#endif
"""


MAX_FEATURES = 0x3FFF
LEFT_LEAF = 1            # the two lowest bits of a node's f; the feature number is above them, so that masking
RIGHT_LEAF = 2           # them off leaves the byte offset of the feature (4 bytes per float)


def _preorder_internal(tree: Tree) -> list[int]:
    order, stack = [], [0]
    while stack:
        node = stack.pop()
        if tree.feature[node] >= 0:
            order.append(node)
            stack += [int(tree.right[node]), int(tree.left[node])]
    return order


def _low_zeros(leaves: np.ndarray) -> int:
    """How many low bits are 0 in every one of these scores."""
    v = int(np.bitwise_or.reduce(np.abs(leaves), axis=None))
    return (v & -v).bit_length() - 1 if v else 0


def _nibbles(values: list[int]) -> list[str]:
    """Two 4-bit numbers per byte, the first one in the low half."""
    padded = values + [0] * (len(values) % 2)
    return [str(low | high << 4) for low, high in zip(padded[::2], padded[1::2])]


def _packed_leaves(p: str, leaves: np.ndarray, tree_of: np.ndarray) -> tuple[str, int, list[str]]:
    """The smaller of two exact ways to store int leaf rows [leaves, classes]: (tables, their size, C lines that add leaf `leaf`
    of tree `i` to s). Either 4-bit scores with one power of two per tree, or a row number into a table of the distinct rows."""
    n_trees, n_out, options = int(tree_of.max()) + 1, leaves.shape[1], []

    shifts = np.array([_low_zeros(leaves[tree_of == t]) for t in range(n_trees)])
    small = leaves >> shifts[tree_of][:, None]
    if np.abs(small).max() <= 7:
        cells = _nibbles((small + 8).ravel().tolist())
        options.append((len(cells) + n_trees,
                        array("uint_least8_t", f"{p}_leaves", cells, 20) + array("uint_least8_t", f"{p}_shift", [str(v) for v in shifts], 20),
                        [f"    {{ uint32_t c, k = leaf * {n_out}u;   /* 4-bit scores, stored + 8 */",
                         f"      for (c = 0; c < {n_out}u; c++, k++) {{",
                         f"        int32_t v = (int32_t)(((uint32_t){p}_leaves[k >> 1] >> (4u * (k & 1u))) & 15u) - 8;",
                         f"        s[c] += v * ((int32_t)1 << {p}_shift[i]); }} }}"]))

    rows, number = np.unique(leaves, axis=0, return_inverse=True)
    number = number.reshape(-1).tolist()
    if len(rows) <= 256 and np.abs(rows).max() <= 127:
        half = len(rows) <= 16
        cells = _nibbles(number) if half else [str(v) for v in number]
        find = f"(((uint32_t){p}_leaves[leaf >> 1] >> (4u * (leaf & 1u))) & 15u)" if half else f"(uint32_t){p}_leaves[leaf]"
        options.append((len(cells) + rows.size,
                        array("uint_least8_t", f"{p}_leaves", cells, 20) + array("int_least8_t", f"{p}_patterns", [str(v) for v in rows.ravel()], n_out),
                        [f"    {{ const int_least8_t *v = {p}_patterns + {find} * {n_out}u; uint32_t c;",
                         f"      for (c = 0; c < {n_out}u; c++) s[c] += v[c]; }}"]))
    if not options:
        raise Unsupported("packed holds leaf scores of 4 bits (times a power of two), or at most 256 different int8 score rows")
    size, declarations, body = min(options, key=lambda o: o[0])
    return declarations, size, body


def compact(forest: Forest, p: str, pack: bool = False) -> KernelCode:
    """pack: the leaves are packed, for the models of train/compressed_boosting.py."""
    scalar = forest.trees[0].out >= 0
    n_out = 1 if scalar else forest.n_scores
    if pack and scalar:
        raise Unsupported("packed needs trees with a score for every class in each leaf")
    if forest.n_features > MAX_FEATURES:
        raise Unsupported(f"compact holds at most {MAX_FEATURES} features")
    nodes, keys, leaves, outs = [], [], [], []
    raw_roots: list[tuple[str, int]] = []
    for tree in forest.trees:
        outs.append(max(tree.out, 0))
        if tree.feature[0] < 0:
            raw_roots.append(("leaf", len(leaves) // n_out))
            leaves += [str(int(v)) for v in tree.value[0]]
            continue
        raw_roots.append(("node", len(nodes)))
        order = _preorder_internal(tree)
        position = {node: len(nodes) + i for i, node in enumerate(order)}
        for node in order:
            L, R = int(tree.left[node]), int(tree.right[node])
            l_leaf, r_leaf = tree.feature[L] < 0, tree.feature[R] < 0
            flags = (LEFT_LEAF if l_leaf else 0) | (RIGHT_LEAF if r_leaf else 0)
            if l_leaf or r_leaf:
                d = len(leaves) // n_out
                if d > 0xFFFF:
                    raise Unsupported("compact holds at most 65536 leaves; reduce the model")
                if l_leaf:
                    leaves += [str(int(v)) for v in tree.value[L]]
                if r_leaf:
                    leaves += [str(int(v)) for v in tree.value[R]]
            else:
                d = position[R] - position[node]
                if d > 0xFFFF:
                    raise Unsupported("a subtree is too large for compact's 16-bit offset")
            keys.append(float_key(tree.threshold[node].item()))
            nodes.append(f"{{{keys[-1]}, {int(tree.feature[node]) << 2 | flags}u, {d}u}}")

    has_stumps = any(kind == "leaf" for kind, _ in raw_roots)          # trees without a question: their root is a leaf number
    if has_stumps:
        if len(nodes) < 0x8000 and len(leaves) // n_out < 0x8000:
            root_type, tag, mask = "uint16_t", 0x8000, 0x7FFF
        else:
            root_type, tag, mask = "uint32_t", 0x80000000, 0x7FFFFFFF
        roots = [f"{(v | tag) if kind == 'leaf' else v}u" for kind, v in raw_roots]
    else:
        root_type = "uint16_t" if len(nodes) <= 0xFFFF else "uint32_t"
        tag = mask = 0
        roots = [f"{v}u" for _, v in raw_roots]

    declarations, leaves_of = "", leaf_type(forest)
    if pack:
        tree_of = np.repeat(np.arange(len(forest.trees)), [int((t.feature < 0).sum()) for t in forest.trees])
        leaf_tables, leaf_size, add_leaf = _packed_leaves(p, np.array(leaves, dtype=np.int64).reshape(-1, n_out), tree_of)
    else:
        leaf_tables, leaf_size = array(leaves_of, f"{p}_leaves", leaves, 16), SIZES[leaves_of] * len(leaves)
    size = SIZES[root_type] * len(roots) + leaf_size
    if nodes:
        declarations += f"\ntypedef struct {{ int32_t t; uint16_t f; uint16_t d; }} {p}_node_t;\n"
        declarations += KEY_FUNCTION.format(p=p, order=NEGATIVE_ORDER if min(keys) < 0 else "")
        declarations += array(f"{p}_node_t", f"{p}_nodes", nodes, 4)
        size += 8 * len(nodes)
    declarations += leaf_tables
    declarations += array(root_type, f"{p}_roots", roots, 10)
    multi = scalar and forest.n_scores > 1
    if multi:
        declarations += array("uint_least8_t", f"{p}_tree_out", [str(o) for o in outs], 20)
        size += len(outs)

    body = ["  uint32_t i;"]
    if not nodes:
        body.append("  (void)x;")
    body.append(f"  for (i = 0; i < {len(forest.trees)}u; i++) {{")
    if not nodes:
        body.append(f"    uint32_t leaf = (uint32_t){p}_roots[i] & 0x{mask:x}u;")
    else:
        body.append("    uint32_t leaf;")
        pad, root = "    ", f"{p}_roots[i]"
        if has_stumps:
            body += [f"    uint32_t r = {root};", f"    if (r & 0x{tag:x}u) {{", f"      leaf = r & 0x{mask:x}u;", "    } else {"]
            pad, root = "      ", "r"
        body += [
            f"{pad}const {p}_node_t *n = {p}_nodes + {root};",
            f"{pad}for (;;) {{",
            f"{pad}  uint32_t f = n->f;",
            f"{pad}  if ({p}_key(x + (f >> 2)) > n->t) {{",
            f"{pad}    if (f & {RIGHT_LEAF}u) {{ leaf = (uint32_t)n->d + (f & {LEFT_LEAF}u); break; }}",
            f"{pad}    n += (f & {LEFT_LEAF}u) ? 1u : n->d;",
            f"{pad}  }} else {{",
            f"{pad}    if (f & {LEFT_LEAF}u) {{ leaf = n->d; break; }}",
            f"{pad}    n += 1u;",
            f"{pad}  }}",
            f"{pad}}}",
        ]
        if has_stumps:
            body.append("    }")
    if pack:
        body += add_leaf
    elif scalar:
        body.append(f"    s[{f'{p}_tree_out[i]' if multi else '0'}] += {p}_leaves[leaf];")
    else:
        body.append(f"    {{ const {leaves_of} *v = {p}_leaves + leaf * {n_out}u; uint32_t c;")
        body.append(f"      for (c = 0; c < {n_out}u; c++) s[c] += v[c]; }}")
    body.append("  }")
    return KernelCode(declarations, "\n".join(body) + "\n", size)


def _complete(tree: Tree, depth: int) -> tuple[list, np.ndarray]:
    """Mirrored complete tree (the child at 2k is the right one): internal nodes level by level, then leaf rows."""
    levels: list[list] = [[None] * 2**level for level in range(depth)]
    leaves = np.zeros((2**depth, tree.value.shape[1]), np.int64)

    def fill(node: int, level: int, position: int) -> None:   # position in the un-mirrored level
        if tree.feature[node] < 0:
            span = 2 ** (depth - level)
            leaves[position * span:(position + 1) * span] = tree.value[node]
            return
        levels[level][position] = (int(tree.feature[node]), tree.threshold[node].item())
        fill(int(tree.left[node]), level + 1, 2 * position)
        fill(int(tree.right[node]), level + 1, 2 * position + 1)

    fill(0, 0, 0)
    return [n for level in levels for n in reversed(level)], leaves[::-1]


LIVE_HEADER = """
/* Live use: the same answers as predict(), but only the newest of the {positions} positions is worked out, the scores of the older
 * ones are kept. Call it every time x has moved on by exactly {P}_HOP time steps (oldest dropped, newest added at the end).
 * The first call works out everything. Clear the struct to 0 before the first call and after a gap in the signal.
 * Build the model with -D{P}_LIVE to have this function; it is off by default because it costs some flash. */
#define {P}_HOP          {stride}u
typedef struct {{ int32_t s[{positions}][{scores}]; uint32_t next, filled; }} {p}_live_t;
int32_t {p}_live({p}_live_t *live, const {p}_feature_t *x);
"""
LIVE_FUNCTION = """
#ifdef {P}_LIVE
int32_t {p}_live({p}_live_t *live, const {p}_feature_t *x)
{{
  int32_t s[{scores}] = {{ {base} }};
  uint32_t at = live->filled ? {last}u : 0u, k;
  int32_t c, best = 0;
  {P}_ROLLED
  for (; at < {positions}u; at++) {{
    int32_t *row = live->s[live->next];
    {P}_ROLLED
    for (c = 0; c < {scores}; c++) row[c] = 0;
    {p}_position(x, at, row);
    live->next = live->next == {last}u ? 0u : live->next + 1u;
  }}
  live->filled = 1u;
  {P}_ROLLED
  for (k = 0; k < {positions}u; k++) {{
    {P}_ROLLED
    for (c = 0; c < {scores}; c++) s[c] += live->s[k][c];
  }}
{answer}
}}
#endif
"""


def shared(forest: SharedForest, p: str) -> KernelCode:
    """The window numbers are worked out once per position; then every tree is walked without branches, the right child first."""
    w, depth = forest.window, max(1, forest.max_depth)
    (channels, steps, values), inner, count = w.grid, 2**depth - 1, len(forest.trees)
    index, single, node_bytes = ("uint16_t", NO_PAIR_WIDE, 6) if w.wide else ("uint_least8_t", NO_PAIR, 4)
    nodes, rows = [], []
    for tree in forest.trees:
        questions, leaves = _complete(tree, depth)
        for question in questions:
            if question is None:
                nodes.append(f"{{32767, 0u, {single}u}}")          # never goes right
                continue
            number, threshold = question
            a, b = (number, single) if number < w.size else forest.pairs[number - w.size]
            nodes.append(f"{{{int(threshold)}, {a}u, {b}u}}")
        rows.append(leaves)

    rolled = f"{p.upper()}_ROLLED"
    tables = (ROLLED.format(P=p.upper()) + f"\n/* number a - number b > t (b = {single}: number a > t) */\n"
              f"typedef struct {{ int16_t t; {index} a, b; }} {p}_node_t;\n" + array(f"{p}_node_t", f"{p}_nodes", nodes, 8))
    size = node_bytes * len(nodes)
    per_value = len(forest.scale.ravel()) > channels
    if len(np.unique(forest.scale)) == 1 and len(np.unique(forest.centre)) == 1:
        scale, centre = f"{forest.scale.flat[0]:.9e}f", str(int(forest.centre.flat[0]))
    else:
        tables += array("float", f"{p}_scale", [f"{v:.9e}f" for v in forest.scale.ravel()], 6)
        tables += array("int32_t", f"{p}_centre", [str(int(v)) for v in forest.centre.ravel()], 10)
        size += 8 * forest.scale.size
        cell = f"c * {values}u + v" if per_value else "c"
        scale, centre = f"{p}_scale[{cell}]", f"{p}_centre[{cell}]"

    if forest.trees[0].out < 0:
        leaf_tables, leaf_size, add_leaf = _packed_leaves(p, np.concatenate(rows), np.repeat(np.arange(count), inner + 1))
    else:
        shifts = [_low_zeros(r) for r in rows]
        small = np.concatenate([r[:, 0] >> s for r, s in zip(rows, shifts)])
        if np.abs(small).max() > 127:
            raise Unsupported("shared holds leaf scores of 8 bits (times a power of two)")
        leaf_tables = array("int_least8_t", f"{p}_leaves", [str(int(v)) for v in small], 20)
        leaf_tables += array("uint_least8_t", f"{p}_shift", [str(v) for v in shifts], 20)
        leaf_size, out = len(small) + count, "0"
        if forest.n_scores > 1:
            leaf_tables += array("uint_least8_t", f"{p}_tree_out", [str(t.out) for t in forest.trees], 20)
            leaf_size, out = leaf_size + count, f"{p}_tree_out[i]"
        add_leaf = [f"    s[{out}] += (int32_t){p}_leaves[leaf] * ((int32_t)1 << {p}_shift[i]);"]

    body = ["", "/* adds the scores of all trees at one position */",
            f"#if defined({p.upper()}_LIVE) && (defined(__GNUC__) || defined(__clang__))", "__attribute__((noinline))", "#endif",
            f"static void {p}_position(const float *x, uint32_t at, int32_t *s)", "{",
            f"  int16_t q[{w.size}];                 /* what the trees see: whole numbers */",
            f"  const {p}_node_t *n = {p}_nodes;",
            "  uint32_t i;",
            "  { int16_t *to = q; uint32_t c, t, v;",
            f"    {rolled}",
            f"    for (c = 0; c < {channels}u; c++) {{",
            f"      {rolled}",
            f"      for (t = 0; t < {w.times}u; t++) {{",
            f"      const float *from = x + (c * {steps}u + at * {w.stride}u + t * {w.spacing}u) * {values}u;",
            f"      {rolled}",
            f"      for (v = 0; v < {values}u; v++) {{",
            f"        const int32_t centre = {centre};",
            f"        const float low = (float)(centre - {LIMIT}), high = (float)(centre + {LIMIT});",
            f"        float y = from[v] * {scale};",
            "        y = y < low ? low : y > high ? high : y;",
            "        *to++ = (int16_t)((int32_t)y - centre); } } } }",
            f"  {rolled}",
            f"  for (i = 0; i < {count}u; i++, n += {inner}) {{",
            "    uint32_t leaf = 0, level;",
            f"    for (level = 0; level < {depth}u; level++) {{",
            "      int32_t d = q[n[leaf].a];",
            f"      if (n[leaf].b != {single}u) d -= q[n[leaf].b];",
            "      leaf = 2u * leaf + 1u + (uint32_t)(d <= n[leaf].t);",
            "    }",
            f"    leaf += i * {inner + 1}u - {inner}u;",
            *add_leaf, "  }", "}"]
    walk = f"  uint32_t at;\n  {rolled}\n  for (at = 0; at < {w.positions}u; at++) {p}_position(x, at, s);\n"
    live = dict(p=p, P=p.upper(), positions=w.positions, last=w.positions - 1, stride=w.stride, scores=forest.n_scores,
                base=", ".join(str(int(v)) for v in forest.base),
                answer="  (void)best;\n  return s[0] > 0 ? 1 : 0;" if forest.n_scores == 1 else
                       f"  for (c = 1; c < {forest.n_scores}; c++) if (s[c] > s[best]) best = c;\n  return best;")
    return KernelCode(tables + leaf_tables + "\n".join(body) + "\n", walk, size + leaf_size,
                      LIVE_HEADER.format(**live), LIVE_FUNCTION.format(**live))


KERNELS = {"compact": compact, "packed": partial(compact, pack=True), "shared": shared}
