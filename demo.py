"""业务演示：应变录波坏尾后的质检拒收与机修查件流程。

场景：
  1. 正常帧分片喂入，质检通过并给出 i16 峰峰值；
  2. 人为损坏帧尾 CRC：质检拒收（峰峰值 None），但机修仍可经 raw 领回原件；
  3. 拒收不影响后续，下一好帧照收，帧号连续。
"""

import random

import strain
from verify import expected_p2p, feed_frame, feed_in_chunks, make_frame


def main():
    s = strain.Session()

    # 1) 正常帧：逐区分片（每片 <= 64 KiB）喂入
    rng = random.Random(9173)
    tail = feed_frame(s, rng, 4)
    no, ok, p2p = s.end()
    print("帧 %d: 质检=%s 峰峰值=%d（独立复核=%d）"
          % (no, "通过" if ok else "拒收", p2p, expected_p2p(9173, 4)))
    print("  原件 raw(0) 长度=%d，样值 samples(0) 长度=%d"
          % (len(s.raw(no, 0)), len(s.samples(no, 0))))
    print("  CRC 尾片 raw(4)=%r" % bytes(s.raw(no, 4)))

    # 2) 坏尾帧：翻转 CRC 尾片首字节
    cells, good_tail = make_frame(77, 3)
    bad_tail = bytes([good_tail[0] ^ 0xFF]) + good_tail[1:]
    feed_in_chunks(s, b"".join(cells) + bad_tail, 64 * 1024)
    no, ok, p2p = s.end()
    print("帧 %d: 质检=%s 峰峰值=%r（CRC 尾片已损坏）" % (no, ok, p2p))

    # 机修照领原件：各格与 CRC 尾片都可经 raw 读回
    for c in range(3):
        view = s.raw(no, c)
        assert bytes(view) == cells[c]
        print("  机修领回原件 raw(%d,%d): %d 字节，魔数=%r"
              % (no, c, len(view), bytes(view[:4])))
    assert bytes(s.raw(no, 3)) == bad_tail
    print("  机修领回坏尾片 raw(%d,3): %r" % (no, bytes(s.raw(no, 3))))

    # 坏件样值不得读取
    try:
        s.samples(no, 0)
    except ValueError as exc:
        print("  坏件样值读取被拒: ValueError(%s)" % exc)

    # 3) 拒收不影响后续：下一好帧照收
    rng = random.Random(9174)
    feed_frame(s, rng, 2)
    no, ok, p2p = s.end()
    print("帧 %d: 质检=%s 峰峰值=%d（独立复核=%d）"
          % (no, "通过" if ok else "拒收", p2p, expected_p2p(9174, 2)))

    # 双视图独立清退演示：退 raw 不影响 samples
    s.drop(no, "raw", 1)
    print("帧 %d 退原件 [0,1) 后，samples(0) 仍可读数 %d 字节"
          % (no, len(s.samples(no, 0))))
    try:
        s.raw(no, 0)
    except ValueError as exc:
        print("  raw(0) 已退: ValueError(%s)" % exc)


if __name__ == "__main__":
    main()
