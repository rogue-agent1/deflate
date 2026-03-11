#!/usr/bin/env python3
"""DEFLATE-like compression — Huffman coding + LZ77 back-references.

Simplified DEFLATE: LZ77 tokenization then Huffman-encode the token stream.
Foundation of gzip, zlib, PNG, ZIP.

Usage: python deflate.py [--test]
"""

import sys, heapq
from collections import Counter

# --- Huffman coding ---

class HuffmanNode:
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(freq_map):
    if not freq_map:
        return None
    heap = [HuffmanNode(sym, f) for sym, f in freq_map.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, HuffmanNode(freq=a.freq + b.freq, left=a, right=b))
    return heap[0]

def build_codes(node, prefix="", codes=None):
    if codes is None:
        codes = {}
    if node is None:
        return codes
    if node.symbol is not None:
        codes[node.symbol] = prefix or "0"
        return codes
    build_codes(node.left, prefix + "0", codes)
    build_codes(node.right, prefix + "1", codes)
    return codes

# --- LZ77 tokenization ---

def lz77_tokenize(data, window=4096, lookahead=258, min_match=3):
    """Tokenize data into literals and (distance, length) pairs."""
    tokens = []
    pos = 0
    while pos < len(data):
        best_dist = 0
        best_len = 0
        start = max(0, pos - window)
        max_len = min(lookahead, len(data) - pos)
        for i in range(start, pos):
            length = 0
            while length < max_len and data[i + length] == data[pos + length]:
                length += 1
                if i + length == pos:
                    break
            if length > best_len:
                best_len = length
                best_dist = pos - i
        if best_len >= min_match:
            tokens.append(("match", best_dist, best_len))
            pos += best_len
        else:
            tokens.append(("literal", data[pos]))
            pos += 1
    return tokens

# --- Encode/Decode ---

LITERAL_MARKER = 0
MATCH_MARKER = 1

def compress(data):
    """Compress bytes using LZ77 + Huffman."""
    if isinstance(data, str):
        data = data.encode()
    if not data:
        return b'\x00'

    tokens = lz77_tokenize(data)

    # Build a symbol stream: for literals, emit (0, byte); for matches, emit (1, dist, len)
    # Flatten to a sequence of integers for Huffman coding
    symbols = []
    for tok in tokens:
        if tok[0] == "literal":
            symbols.append(LITERAL_MARKER)
            symbols.append(tok[1])
        else:
            symbols.append(MATCH_MARKER)
            symbols.append(tok[1])  # distance
            symbols.append(tok[2])  # length

    # Huffman encode the symbol stream
    freq = Counter(symbols)
    tree = build_huffman_tree(freq)
    codes = build_codes(tree)

    # Serialize: header (freq table) + bitstream
    # Header: num_symbols (2 bytes) + [(symbol: 2 bytes, freq: 4 bytes), ...]
    header = len(freq).to_bytes(2, 'big')
    for sym, f in freq.items():
        header += sym.to_bytes(2, 'big', signed=True) + f.to_bytes(4, 'big')

    # Bitstream
    bits = ''.join(codes[s] for s in symbols)
    # Pad to byte boundary
    pad = (8 - len(bits) % 8) % 8
    bits += '0' * pad

    bitstream = bytearray()
    for i in range(0, len(bits), 8):
        bitstream.append(int(bits[i:i+8], 2))

    # Total length of symbols for decoding
    result = b'\x01'  # version
    result += len(symbols).to_bytes(4, 'big')
    result += pad.to_bytes(1, 'big')
    result += header
    result += bytes(bitstream)
    return result

def decompress(data):
    """Decompress DEFLATE-compressed bytes."""
    if data == b'\x00':
        return b''

    pos = 0
    version = data[pos]; pos += 1
    num_symbols = int.from_bytes(data[pos:pos+4], 'big'); pos += 4
    pad = data[pos]; pos += 1

    num_entries = int.from_bytes(data[pos:pos+2], 'big'); pos += 2
    freq = {}
    for _ in range(num_entries):
        sym = int.from_bytes(data[pos:pos+2], 'big', signed=True); pos += 2
        f = int.from_bytes(data[pos:pos+4], 'big'); pos += 4
        freq[sym] = f

    tree = build_huffman_tree(freq)
    codes = build_codes(tree)
    # Reverse lookup
    decode_map = {v: k for k, v in codes.items()}

    # Read bitstream
    bitstream = data[pos:]
    bits = ''.join(f'{b:08b}' for b in bitstream)
    if pad:
        bits = bits[:-pad]

    # Decode symbols
    symbols = []
    current = ""
    for bit in bits:
        current += bit
        if current in decode_map:
            symbols.append(decode_map[current])
            current = ""
            if len(symbols) == num_symbols:
                break

    # Reconstruct data from token stream
    output = bytearray()
    i = 0
    while i < len(symbols):
        marker = symbols[i]; i += 1
        if marker == LITERAL_MARKER:
            output.append(symbols[i]); i += 1
        elif marker == MATCH_MARKER:
            dist = symbols[i]; i += 1
            length = symbols[i]; i += 1
            start = len(output) - dist
            for j in range(length):
                output.append(output[start + j])

    return bytes(output)

# --- Tests ---

def test_huffman():
    freq = {'a': 5, 'b': 9, 'c': 12, 'd': 13, 'e': 16, 'f': 45}
    tree = build_huffman_tree(freq)
    codes = build_codes(tree)
    assert len(codes) == 6
    # Most frequent should have shortest code
    assert len(codes['f']) <= len(codes['a'])

def test_roundtrip_simple():
    data = b"ABCABCABCABCABC"
    c = compress(data)
    d = decompress(c)
    assert d == data, f"{d} != {data}"

def test_roundtrip_repeated():
    data = b"A" * 500
    c = compress(data)
    d = decompress(c)
    assert d == data
    assert len(c) < len(data)

def test_roundtrip_text():
    data = (b"The quick brown fox jumps over the lazy dog. " * 10)
    c = compress(data)
    d = decompress(c)
    assert d == data
    assert len(c) < len(data)

def test_empty():
    assert decompress(compress(b"")) == b""

def test_single():
    assert decompress(compress(b"X")) == b"X"

def test_all_bytes():
    data = bytes(range(256))
    assert decompress(compress(data)) == data

if __name__ == "__main__":
    if "--test" in sys.argv or len(sys.argv) == 1:
        test_huffman()
        test_roundtrip_simple()
        test_roundtrip_repeated()
        test_roundtrip_text()
        test_empty()
        test_single()
        test_all_bytes()
        print("All tests passed!")
