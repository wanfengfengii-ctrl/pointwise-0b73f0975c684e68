"""应变录波分片流的质检/机修双视图会话。

帧布局（小端 u32 CRC32 覆盖前面各格原件）::

    cell(86020) ... cell(86020) | crc32(4)

每格 86020 字节::

    b"ST01"            4      魔数
    bitmap             4096   逐字节低位先，0=绝对值，1=前值+本字 mod 65536
    words              32768  个小端 u16（按 i16 解读时即本格 samples）
    repair             16384  机修区

Session.feed 接收任意字节分片（不依赖文件、不落盘），Session.end 判定当前
一帧并返回 ``(帧号, 是否通过, 峰峰值)``；拒收帧峰峰值为 None，但原件仍可
经 ``raw`` 视图领回。
"""

import sys
import zlib

_NATIVE_LE = sys.byteorder == "little"

MAGIC = b"ST01"
MAGIC_LEN = 4
BITMAP_LEN = 4096
WORD_COUNT = 32768
WORDS_LEN = WORD_COUNT * 2          # 65536
REPAIR_LEN = 16384
CELL_LEN = MAGIC_LEN + BITMAP_LEN + WORDS_LEN + REPAIR_LEN  # 86020
CRC_LEN = 4
MAX_CELLS = 128
_BITMAP_OFF = MAGIC_LEN
_WORDS_OFF = MAGIC_LEN + BITMAP_LEN
_WORDS_END = _WORDS_OFF + WORDS_LEN


class _Frame:
    __slots__ = ("no", "pieces", "n_cells", "bad", "raw_pos", "smp_pos")

    def __init__(self, no, pieces, n_cells, bad):
        self.no = no
        # 原件按格位切片：每片至多 CELL_LEN，末片（CRC 尾片）可短
        self.pieces = pieces
        self.n_cells = n_cells      # 完整格数（坏帧可能为 0）
        self.bad = bad
        self.raw_pos = 0            # raw 已退 [0, raw_pos)
        self.smp_pos = 0            # samples 已退 [0, smp_pos)

    def gc(self):
        """两个视图都越过的格位才释放原件；坏帧没有 samples 视图。"""
        pieces = self.pieces
        if not pieces:
            return
        limit = self.raw_pos
        if not self.bad and self.smp_pos < limit:
            limit = self.smp_pos
        idx = 0
        plen = len(pieces)
        while idx < limit and idx < plen:
            pieces[idx] = None
            idx += 1


def _build_decode_tables():
    """u16 -> i16 表，供 420 万次解码热路径复用。"""
    return tuple(v - 65536 if v >= 32768 else v for v in range(65536))


_TO_SIGNED = _build_decode_tables()


def _peak_to_peak(pieces, n_cells):
    """按位图 delta 链解码全部 u16，按 i16 取最大-最小；跨格前值连续。"""
    to_signed = _TO_SIGNED
    count = WORD_COUNT
    prev = 0
    mn = 32767
    mx = -32768
    for cell in pieces[:n_cells]:
        bitmap = cell[_BITMAP_OFF:_WORDS_OFF]
        if _NATIVE_LE:
            words = memoryview(cell)[_WORDS_OFF:_WORDS_END].cast("H")
            bit_index = 0
            for i in range(count):
                if bitmap[bit_index >> 3] & (1 << (bit_index & 7)):
                    value = prev + words[i]
                    if value >= 65536:
                        value -= 65536
                else:
                    value = words[i]
                prev = value
                signed = to_signed[value]
                if signed < mn:
                    mn = signed
                if signed > mx:
                    mx = signed
                bit_index += 1
        else:  # 大端平台：显式按小端拼字
            words = cell[_WORDS_OFF:_WORDS_END]
            bit_index = 0
            for i in range(count):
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


class Session:
    """分片喂入、逐帧判定，并提供 raw/samples 两个可分别清退的视图。"""

    def __init__(self):
        self._buf = bytearray()
        self._pending_pieces = []
        self._frames = []
        self._next_no = 1

    # ---------- 喂入与判定 ----------

    def feed(self, data):
        """追加一个字节分片（bytes/bytearray/memoryview 均可）。"""
        if data:
            self._buf.extend(data)
            buf = self._buf
            # 攒满整格即零拷贝切出，避免长期持有一整个大缓冲
            while len(buf) >= CELL_LEN:
                self._pending_pieces.append(bytes(buf[:CELL_LEN]))
                del buf[:CELL_LEN]

    def end(self):
        """判定当前缓冲中的一帧，并返回 ``(帧号, 通过, 峰峰值)``。"""
        pieces = self._pending_pieces
        tail = bytes(self._buf)
        self._buf.clear()
        self._pending_pieces = []
        if tail:
            pieces.append(tail)
        no = self._next_no
        self._next_no += 1

        n_cells = len(pieces) - 1 if pieces and len(pieces[-1]) < CELL_LEN else len(pieces)
        bad, _reason, n_cells = self._judge(pieces, n_cells)

        frame = _Frame(no, pieces, n_cells, bad)
        self._frames.append(frame)

        if bad:
            return no, False, None

        p2p = _peak_to_peak(pieces, n_cells)
        return no, True, p2p

    @staticmethod
    def _judge(pieces, n_cells):
        # 空件
        if not pieces:
            return True, "empty", 0
        last = pieces[-1]
        last_short = len(last) < CELL_LEN

        # 超格（超过 128 格，无论是否带尾片）
        if n_cells > MAX_CELLS:
            return True, "too-many-cells", n_cells

        # 末片必须恰好是 4 字节 CRC：更短即截断，非 4 的其他长度即错长
        if not last_short:
            return True, "missing-crc", n_cells
        if len(last) != CRC_LEN:
            return True, "truncated", n_cells
        if n_cells < 1:
            return True, "wrong-length", 0

        # 各格魔数
        for c in range(n_cells):
            if pieces[c][:MAGIC_LEN] != MAGIC:
                return True, "bad-magic", n_cells

        # CRC32 覆盖前面各格原件
        crc = 0
        for c in range(n_cells):
            crc = zlib.crc32(pieces[c], crc)
        if crc & 0xFFFFFFFF != int.from_bytes(last, "little"):
            return True, "crc", n_cells

        return False, "ok", n_cells

    # ---------- 双视图读取 ----------

    def _frame(self, frame_no):
        if not isinstance(frame_no, int) or not (1 <= frame_no <= len(self._frames)):
            raise ValueError("unknown frame: %r" % (frame_no,))
        return self._frames[frame_no - 1]

    def raw(self, frame_no, cell_no):
        """取原件 86020 字节切片（含 CRC 尾片，末片可短）的只读视图。"""
        frame = self._frame(frame_no)
        if not isinstance(cell_no, int) or cell_no < 0 or cell_no >= len(frame.pieces):
            raise ValueError("cell index out of range: %r" % (cell_no,))
        if cell_no < frame.raw_pos:
            raise ValueError("raw slice already dropped: frame %d cell %d"
                             % (frame_no, cell_no))
        piece = frame.pieces[cell_no]
        if piece is None:
            raise ValueError("raw slice already dropped: frame %d cell %d"
                             % (frame_no, cell_no))
        return memoryview(piece)

    def samples(self, frame_no, cell_no):
        """取本格小端 i16 样值字节（32768 字，65536 字节）只读视图。"""
        frame = self._frame(frame_no)
        if frame.bad:
            raise ValueError("rejected frame has no accepted samples: frame %d"
                             % frame_no)
        if not isinstance(cell_no, int) or cell_no < 0 or cell_no >= frame.n_cells:
            raise ValueError("cell index out of range: %r" % (cell_no,))
        if cell_no < frame.smp_pos:
            raise ValueError("samples already dropped: frame %d cell %d"
                             % (frame_no, cell_no))
        cell = frame.pieces[cell_no]
        if cell is None:
            # raw 已退而 samples 未退的坏件样值
            raise ValueError("samples of dropped raw cell cannot be read: "
                             "frame %d cell %d" % (frame_no, cell_no))
        return memoryview(cell)[_WORDS_OFF:_WORDS_END]

    def drop(self, frame_no, view, k):
        """仅退 ``view``（"raw" 或 "samples"）的 ``[0, k)``，另一视图不变。"""
        frame = self._frame(frame_no)
        if view == "raw":
            upper = len(frame.pieces)
            pos_attr = "raw_pos"
        elif view == "samples":
            upper = 0 if frame.bad else frame.n_cells
            pos_attr = "smp_pos"
        else:
            raise ValueError("view must be 'raw' or 'samples': %r" % (view,))
        if not isinstance(k, int) or k < 0 or k > upper:
            raise ValueError("drop count out of range: %r" % (k,))
        current = getattr(frame, pos_attr)
        if k < current:
            raise ValueError("drop cursor cannot move backwards: %d < %d"
                             % (k, current))
        setattr(frame, pos_attr, k)
        frame.gc()
