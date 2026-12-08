"""实跑核验 strain.Session：真实造帧、分片喂入、独立解码交叉核对。

退出码非零即核验失败。覆盖：
  * Random(9173)/Random(9174) 各 128 格，randbytes 逐区造帧；
  * 分片 <= 64 KiB；首帧双视图读取、原件先退 127 格、样值仍可读再退；
  * 第二帧反序核对、前缀清退全程边界检查；
  * 空件/坏魔数/错长/超格/截断/CRC 错六类拒收，拒收后原件照领、样值报错；
  * 未知帧、越界、读已退、倒退、读退坏件样值等 ValueError；
  * tracemalloc 峰值增量（备种后到读退完）<= 13 MiB；全程仅用进程堆。
"""

import random
import sys
import tracemalloc
import zlib

import strain

_NATIVE_LE = sys.byteorder == "little"

CELL_LEN = strain.CELL_LEN
N = 128
MEM_LIMIT = 13 * 1024 * 1024


# ---------- 造帧 / 独立参考实现 ----------

def iter_cell_regions(seed, n):
    """与库完全独立的逐区生成器：魔数固定，其余三区各用一次 randbytes。"""
    rng = random.Random(seed)
    for _ in range(n):
        bitmap = rng.randbytes(strain.BITMAP_LEN)
        words = rng.randbytes(strain.WORDS_LEN)
        repair = rng.randbytes(strain.REPAIR_LEN)
        yield bitmap, words, repair


def expected_cell(bitmap, words, repair):
    return strain.MAGIC + bitmap + words + repair


def feed_frame(session, rng, n, chunk_limit=64 * 1024):
    """逐区喂入一帧；每个分片不超过 64 KiB，仅返回 4 字节 CRC 尾片。

    原件只保留在会话内部（零外部副本），核验侧需要期望值时用同种子的
    独立 RNG 流逐格重生成。
    """
    crc = 0
    for _ in range(n):
        bitmap = rng.randbytes(strain.BITMAP_LEN)
        words = rng.randbytes(strain.WORDS_LEN)
        repair = rng.randbytes(strain.REPAIR_LEN)
        cell = expected_cell(bitmap, words, repair)
        assert len(cell) == CELL_LEN
        crc = zlib.crc32(cell, crc)
        for part in (strain.MAGIC, bitmap, words, repair):
            assert len(part) <= chunk_limit, "分片超过 64 KiB"
            session.feed(part)
    tail = (crc & 0xFFFFFFFF).to_bytes(strain.CRC_LEN, "little")
    session.feed(tail)
    return tail


def feed_in_chunks(session, data, chunk):
    for i in range(0, len(data), chunk):
        assert chunk <= 64 * 1024
        session.feed(data[i:i + chunk])


def make_frame(seed, n):
    """非测量段使用：完整造一帧，返回 (格件列表, CRC 尾片)。"""
    rng = random.Random(seed)
    cells = []
    crc = 0
    for _ in range(n):
        bitmap = rng.randbytes(strain.BITMAP_LEN)
        words = rng.randbytes(strain.WORDS_LEN)
        repair = rng.randbytes(strain.REPAIR_LEN)
        cell = expected_cell(bitmap, words, repair)
        cells.append(cell)
        crc = zlib.crc32(cell, crc)
    return cells, (crc & 0xFFFFFFFF).to_bytes(strain.CRC_LEN, "little")


def expected_p2p(seed, n):
    """独立按题意解码：低位先位图、delta 链跨格连续、按 i16 取峰峰值。"""
    to_signed = strain._TO_SIGNED
    prev = 0
    mn = 32767
    mx = -32768
    for bitmap, words, _repair in iter_cell_regions(seed, n):
        w = memoryview(words).cast("H") if _NATIVE_LE else None
        bit_index = 0
        for i in range(strain.WORD_COUNT):
            if _NATIVE_LE:
                raw_u16 = w[i]
            else:
                off = i * 2
                raw_u16 = words[off] | (words[off + 1] << 8)
            if bitmap[bit_index >> 3] & (1 << (bit_index & 7)):
                value = prev + raw_u16
                if value >= 65536:
                    value -= 65536
            else:
                value = raw_u16
            prev = value
            signed = to_signed[value]
            if signed < mn:
                mn = signed
            if signed > mx:
                mx = signed
            bit_index += 1
    return mx - mn


def expect_value_error(label, fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("应报 ValueError 但没有：%s" % label)


# ---------- 拒收与异常路径（内存测量前完成） ----------

def check_rejections():
    s = strain.Session()

    # 空件
    no, ok, p2p = s.end()
    assert (no, ok, p2p) == (1, False, None)
    expect_value_error("空件 raw 越界", lambda: s.raw(1, 0))
    expect_value_error("空件 samples", lambda: s.samples(1, 0))
    expect_value_error("空件 samples 清退", lambda: s.drop(1, "samples", 1))
    s.drop(1, "raw", 0)

    # 坏魔数：原件仍可领
    cells, tail = make_frame(101, 1)
    bad_cell = b"ST00" + cells[0][4:]
    s.feed(bad_cell)
    s.feed(tail)
    no, ok, p2p = s.end()
    assert (no, ok, p2p) == (2, False, None)
    assert bytes(s.raw(2, 0)) == bad_cell
    assert bytes(s.raw(2, 1)) == tail
    expect_value_error("坏魔数帧读样值", lambda: s.samples(2, 0))
    expect_value_error("坏魔数帧退样值", lambda: s.drop(2, "samples", 1))
    s.drop(2, "raw", 2)  # 机修查完，原件清退
    expect_value_error("读已退坏件原件", lambda: s.raw(2, 0))
    expect_value_error("读退坏件样值", lambda: s.samples(2, 0))

    # 错长：尾片非 4 字节
    s.feed(cells[0] + b"\x00\x00")
    no, ok, p2p = s.end()
    assert (no, ok, p2p) == (3, False, None)

    # 截断：半格、无 CRC
    s.feed(cells[0][:CELL_LEN // 2])
    no, ok, p2p = s.end()
    assert (no, ok, p2p) == (4, False, None)
    assert len(bytes(s.raw(4, 0))) == CELL_LEN // 2  # 末片可短，原件照领
    expect_value_error("截断帧越界", lambda: s.raw(4, 1))

    # 只有整格没有 CRC 尾
    s.feed(cells[0])
    assert s.end() == (5, False, None)

    # CRC 错：翻转尾片一个字节，原件切片仍完整可读
    bad_tail = bytes([tail[0] ^ 0xFF]) + tail[1:]
    s.feed(cells[0])
    s.feed(bad_tail)
    assert s.end() == (6, False, None)
    assert bytes(s.raw(6, 0)) == cells[0]
    assert bytes(s.raw(6, 1)) == bad_tail

    # 超格：129 格（逐区喂入，不保留外部副本）
    big = strain.Session()
    rng = random.Random(202)
    feed_frame(big, rng, strain.MAX_CELLS + 1)
    assert big.end() == (1, False, None)

    # 未知帧 / 越界 / 坏视图名 / 清退越界
    good = strain.Session()
    g_cells, g_tail = make_frame(303, 2)
    feed_in_chunks(good, b"".join(g_cells) + g_tail, 4096)
    assert good.end() == (1, True, expected_p2p(303, 2))
    expect_value_error("帧号 0", lambda: good.raw(0, 0))
    expect_value_error("帧号 2", lambda: good.raw(2, 0))
    expect_value_error("负帧号", lambda: good.samples(-1, 0))
    expect_value_error("格号 -1", lambda: good.raw(1, -1))
    expect_value_error("格号越界 raw", lambda: good.raw(1, 3))
    expect_value_error("格号越界 samples", lambda: good.samples(1, 2))
    expect_value_error("坏视图名", lambda: good.drop(1, "bitmap", 1))
    expect_value_error("raw 清退越界", lambda: good.drop(1, "raw", 4))
    expect_value_error("samples 清退越界", lambda: good.drop(1, "samples", 3))
    expect_value_error("负 k", lambda: good.drop(1, "raw", -1))

    # 读已退 / 倒退：好帧双视图独立，原件退了样值仍可读
    wo, we = strain._WORDS_OFF, strain._WORDS_END
    good.drop(1, "raw", 1)
    expect_value_error("读已退 raw", lambda: good.raw(1, 0))
    expect_value_error("raw 倒退", lambda: good.drop(1, "raw", 0))
    assert bytes(good.samples(1, 0)) == g_cells[0][wo:we]
    assert bytes(good.samples(1, 1)) == g_cells[1][wo:we]
    good.drop(1, "samples", 1)
    expect_value_error("读已退 samples", lambda: good.samples(1, 0))
    expect_value_error("samples 倒退", lambda: good.drop(1, "samples", 0))
    # 另一视图不受影响
    assert bytes(good.raw(1, 1)) == g_cells[1]
    assert bytes(good.raw(1, 2)) == g_tail
    good.drop(1, "raw", 3)
    good.drop(1, "samples", 2)

    # 极小分片、非区对齐也能重组
    tiny = strain.Session()
    t_cells, t_tail = make_frame(404, 1)
    frame = t_cells[0] + t_tail
    feed_in_chunks(tiny, frame, 777)
    assert tiny.end() == (1, True, expected_p2p(404, 1))

    # 拒收后下一好帧照收，帧号连续
    seq = strain.Session()
    seq.feed(b"")  # 空分片无副作用
    seq.feed(b"garbage-not-a-frame")
    assert seq.end() == (1, False, None)
    rng = random.Random(505)
    feed_frame(seq, rng, 1)
    assert seq.end() == (2, True, expected_p2p(505, 1))


# ---------- 主流程：两帧 128 格 + 内存峰值 ----------

def check_main_flow():
    rng1 = random.Random(9173)
    rng2 = random.Random(9174)

    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    wo, we = strain._WORDS_OFF, strain._WORDS_END
    try:
        s = strain.Session()

        # 第一帧：逐区喂入，分片 <= 64 KiB；原件只存在会话里
        tail1 = feed_frame(s, rng1, N)
        no, ok, p2p = s.end()
        assert (no, ok) == (1, True)
        assert p2p == expected_p2p(9173, N), "峰峰值与独立解码不符"

        # 双视图逐格核对：独立 RNG 流逐格重生成期望，不保留整帧副本
        crc = 0
        for c, (bitmap, words, repair) in enumerate(iter_cell_regions(9173, N)):
            expect = expected_cell(bitmap, words, repair)
            assert bytes(s.raw(1, c)) == expect
            assert bytes(s.samples(1, c)) == words
            crc = zlib.crc32(expect, crc)
        assert bytes(s.raw(1, N)) == tail1 and len(tail1) == 4
        assert int.from_bytes(tail1, "little") == crc & 0xFFFFFFFF

        # 先退原件前 127 格
        s.drop(1, "raw", N - 1)
        for c in range(N - 1):
            expect_value_error("首帧已退 raw %d" % c, lambda c=c: s.raw(1, c))
        # 末格原件与尾片仍在（RNG 流线性走到末格，只留末格临时量）
        last = None
        for region in iter_cell_regions(9173, N):
            last = region
        last = expected_cell(*last)
        assert bytes(s.raw(1, N - 1)) == last
        assert bytes(s.raw(1, N)) == tail1
        # 样值视图不受影响，逐格核对后再退样值前 127 格
        for c, (_b, words, _r) in enumerate(iter_cell_regions(9173, N)):
            assert bytes(s.samples(1, c)) == words
        s.drop(1, "samples", N - 1)
        for c in range(N - 1):
            expect_value_error("首帧已退 samples %d" % c,
                               lambda c=c: s.samples(1, c))
        assert bytes(s.samples(1, N - 1)) == last[wo:we]

        # 第二帧：首帧留余格期间照收
        tail2 = feed_frame(s, rng2, N)
        no, ok, p2p = s.end()
        assert (no, ok) == (2, True)
        assert p2p == expected_p2p(9174, N)

        # 正向逐格核对第二帧原件与样值（独立 RNG 流，仅单格临时量）
        crc2 = 0
        for c, (bitmap, words, repair) in enumerate(iter_cell_regions(9174, N)):
            expect = expected_cell(bitmap, words, repair)
            assert bytes(s.raw(2, c)) == expect
            assert bytes(s.samples(2, c)) == words
            crc2 = zlib.crc32(expect, crc2)
        assert int.from_bytes(tail2, "little") == crc2 & 0xFFFFFFFF

        # 严格反序读取第二帧双视图（格号 N-1 -> 0）。
        # 期望值按读取格号直接定位（独立 RNG 流跳到该格），保证逐格内容
        # 严格对齐；测量段内任何时刻只留单格临时量，无整帧缓冲。
        for c in range(N - 1, -1, -1):
            region = None
            for j, item in enumerate(iter_cell_regions(9174, N)):
                if j == c:
                    region = item
                    break
            expect = expected_cell(*region)
            assert bytes(s.raw(2, c)) == expect
            assert bytes(s.samples(2, c)) == expect[wo:we]
        assert bytes(s.raw(2, N)) == tail2

        # 清退：前缀游标只能单调前移，逐档核对边界后全部退完。
        # 再开一条线性 RNG 流，按格号 0,1,2,... 顺序吐期望。
        # 每档把游标从 cell_no 推进到 cell_no+1：推进前 cell_no 是未退首格，
        # 推进后该格应已不可读、新的未退首格是生成器吐出的下一格。
        gen = iter_cell_regions(9174, N)
        cell_no = 0
        for k in range(1, N + 1):
            expect = expected_cell(*next(gen))  # 格号 cell_no
            # 推进前，未退首格内容必须与期望一致
            assert bytes(s.samples(2, cell_no)) == expect[wo:we]
            assert bytes(s.raw(2, cell_no)) == expect
            s.drop(2, "samples", k)
            s.drop(2, "raw", k)
            # 推进后，刚退的格不可读
            expect_value_error("二帧 samples 已退 %d" % cell_no,
                               lambda c=cell_no: s.samples(2, c))
            expect_value_error("二帧 raw 已退 %d" % cell_no,
                               lambda c=cell_no: s.raw(2, c))
            cell_no += 1
        # raw 视图还剩 CRC 尾片，退掉
        assert bytes(s.raw(2, N)) == tail2
        s.drop(2, "raw", N + 1)
        expect_value_error("二帧尾片已退", lambda: s.raw(2, N))
        expect_value_error("二帧 raw 倒退", lambda: s.drop(2, "raw", N))
        expect_value_error("二帧 samples 倒退", lambda: s.drop(2, "samples", N - 1))

        # 首帧余格最后清退
        s.drop(1, "samples", N)
        s.drop(1, "raw", N + 1)
        expect_value_error("首帧余格 raw 已退", lambda: s.raw(1, N - 1))
        expect_value_error("首帧余格 samples 已退", lambda: s.samples(1, N - 1))

        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    delta = peak - base
    print("tracemalloc 峰值增量: %.2f MiB（上限 13 MiB）"
          % (delta / 1024 / 1024))
    assert delta <= MEM_LIMIT, "峰值增量超过 13 MiB"


def main():
    check_rejections()
    print("拒收与异常路径核验通过")
    check_main_flow()
    print("全部核验通过")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("核验失败: %s" % exc, file=sys.stderr)
        sys.exit(1)
