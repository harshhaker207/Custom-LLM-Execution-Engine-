"""
Contiguous `.epack` Expert Packer & Reader (open-source equivalent of single-seek expert packing).

Problem:
  In a standard GGUF file, a single MoE expert's 3 tensors (`gate`, `up`, `down`) are stored in
  3 separate contiguous tensor arrays separated by ~87-138 MB per layer. Reading 1 Cold expert
  from SSD requires 3 random seeks.

Solution:
  Pack every `(layer_idx, expert_idx)` triple into a single 4096-byte-aligned contiguous record:
    [gate_bytes | up_bytes | down_bytes] (+ optional alignment padding)
  sorted by `(layer_idx, expert_idx)`. Reading 1 Cold expert becomes **1 sequential SSD read**.

Binary Format (`EPACK1`):
  Offset 0..7   : Magic b"EPACK1\\x00\\x00" (8 bytes)
  Offset 8..11  : Version uint32 LE (1)
  Offset 12..15 : Alignment uint32 LE (4096)
  Offset 16..23 : JSON metadata length uint64 LE
  Offset 24..   : UTF-8 JSON metadata header
  data_offset   : Aligned to `alignment`, followed by packed expert records.

CLI Usage:
  python -m engine.expert_pack --gguf models_gguf/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf
"""

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EPACK_MAGIC = b"EPACK1\x00\x00"
EPACK_VERSION = 1
EPACK_DEFAULT_ALIGN = 4096


def default_epack_path(gguf_path: Path) -> Path:
    return Path(gguf_path).with_suffix(".epack")


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


class ExpertPackReader:
    """Reads header metadata and computes single-seek byte offsets for an `.epack` file."""

    def __init__(self, epack_path: Path, expected_gguf_size: Optional[int] = None):
        self.path = Path(epack_path)
        self.path_str = str(self.path)
        if not self.path.exists():
            raise FileNotFoundError(f"EPACK file not found: {self.path}")

        with open(self.path, "rb") as f:
            header = f.read(24)
            if len(header) < 24:
                raise ValueError(f"Invalid EPACK file (truncated header): {self.path}")
            magic, version, align, meta_len = struct.unpack("<8sIIQ", header)
            if magic != EPACK_MAGIC:
                raise ValueError(f"Invalid EPACK magic: {magic!r}")
            if version != EPACK_VERSION:
                raise ValueError(f"Unsupported EPACK version: {version}")
            meta_bytes = f.read(meta_len)
            if len(meta_bytes) != meta_len:
                raise ValueError("Truncated EPACK metadata JSON")

        self.align = int(align)
        self.meta: dict = json.loads(meta_bytes.decode("utf-8"))
        self.num_layers = int(self.meta["num_layers"])
        self.num_experts = int(self.meta["num_experts"])
        self.data_offset = int(self.meta["data_offset"])

        if expected_gguf_size is not None:
            packed_size = self.meta.get("source_gguf_size")
            if packed_size is not None and int(packed_size) != int(expected_gguf_size):
                raise ValueError(
                    f"EPACK source GGUF size mismatch ({packed_size} != {expected_gguf_size}); rebuild .epack"
                )

        # Per-layer tuple: (layer_base_offset, stride, g_bytes, u_bytes, d_bytes)
        self.layer_layout: List[Tuple[int, int, int, int, int]] = []
        for entry in self.meta["layers"]:
            self.layer_layout.append((
                int(entry["base_offset"]),
                int(entry["stride"]),
                int(entry["gate_bytes"]),
                int(entry["up_bytes"]),
                int(entry["down_bytes"]),
            ))
        if len(self.layer_layout) != self.num_layers:
            raise ValueError("EPACK layer count mismatch")

    def expert_span(self, layer_idx: int, expert_idx: int) -> Tuple[int, int, int, int, int]:
        """Returns (file_offset, total_read_bytes, g_bytes, u_bytes, d_bytes) for 1 contiguous read."""
        base_off, stride, g_b, u_b, d_b = self.layer_layout[layer_idx]
        return base_off + expert_idx * stride, g_b + u_b + d_b, g_b, u_b, d_b

    def read_expert_bytes(self, layer_idx: int, expert_idx: int) -> Tuple[bytes, bytes, bytes]:
        off, total, g_b, u_b, d_b = self.expert_span(layer_idx, expert_idx)
        with open(self.path, "rb") as f:
            f.seek(off)
            blob = f.read(total)
        if len(blob) != total:
            raise IOError(f"Short read from EPACK at layer={layer_idx} expert={expert_idx}")
        return blob[:g_b], blob[g_b : g_b + u_b], blob[g_b + u_b : g_b + u_b + d_b]


def try_open_epack(gguf_path: Path, num_layers: int, num_experts: int) -> Optional[ExpertPackReader]:
    """Automatically opens `<model>.epack` if present and valid for `gguf_path`."""
    epack_path = default_epack_path(gguf_path)
    if not epack_path.exists():
        return None
    try:
        gguf_size = Path(gguf_path).stat().st_size
        reader = ExpertPackReader(epack_path, expected_gguf_size=gguf_size)
        if reader.num_layers != num_layers or reader.num_experts != num_experts:
            print(f"[EPACK] Ignoring {epack_path.name}: shape mismatch ({reader.num_layers}x{reader.num_experts})")
            return None
        return reader
    except Exception as exc:
        print(f"[EPACK] Ignoring {epack_path.name}: {exc}")
        return None


def pack_gguf_experts(
    gguf_path: Path,
    out_path: Optional[Path] = None,
    align: int = EPACK_DEFAULT_ALIGN,
    progress: bool = True,
) -> Path:
    """Packs all `(gate, up, down)` expert triples of a MoE GGUF into one contiguous `.epack` file."""
    from engine.gguf_loader import GGUFMmapFile

    gguf_path = Path(gguf_path)
    out_path = Path(out_path) if out_path else default_epack_path(gguf_path)
    t0 = time.perf_counter()

    gf = GGUFMmapFile(gguf_path)
    try:
        # Discover layers that contain ffn_gate_exps / ffn_up_exps / ffn_down_exps
        layer_ids: List[int] = []
        lid = 0
        while f"blk.{lid}.ffn_gate_exps.weight" in gf.tensors:
            layer_ids.append(lid)
            lid += 1
        if not layer_ids:
            raise ValueError(f"No MoE expert tensors found in {gguf_path}")

        num_layers = len(layer_ids)
        first_gate = gf.tensors[f"blk.{layer_ids[0]}.ffn_gate_exps.weight"]
        num_experts = int(first_gate.torch_shape[0])

        # Compute aligned layout per layer
        layers_meta: List[Dict[str, int]] = []
        cur_off = 0
        total_bytes_unpadded = 0
        for l in layer_ids:
            g_info = gf.tensors[f"blk.{l}.ffn_gate_exps.weight"]
            u_info = gf.tensors[f"blk.{l}.ffn_up_exps.weight"]
            d_info = gf.tensors[f"blk.{l}.ffn_down_exps.weight"]
            g_b = g_info.nbytes // num_experts
            u_b = u_info.nbytes // num_experts
            d_b = d_info.nbytes // num_experts
            raw_sum = g_b + u_b + d_b
            stride = _align_up(raw_sum, align)
            layers_meta.append({
                "layer": l,
                "rel_offset": cur_off,
                "stride": stride,
                "gate_bytes": g_b,
                "up_bytes": u_b,
                "down_bytes": d_b,
                "gate_type": int(g_info.ttype),
                "up_type": int(u_info.ttype),
                "down_type": int(d_info.ttype),
            })
            cur_off += stride * num_experts
            total_bytes_unpadded += raw_sum * num_experts

        # Build JSON header with finalized absolute base_offset values
        def _build_header(data_offset: int) -> bytes:
            layers_abs = []
            for entry in layers_meta:
                e = dict(entry)
                e["base_offset"] = data_offset + e.pop("rel_offset")
                layers_abs.append(e)
            meta = {
                "format": "EPACK1",
                "source_gguf": gguf_path.name,
                "source_gguf_size": gguf_path.stat().st_size,
                "num_layers": num_layers,
                "num_experts": num_experts,
                "align": align,
                "data_offset": data_offset,
                "total_expert_bytes": total_bytes_unpadded,
                "layers": layers_abs,
            }
            return json.dumps(meta, separators=(",", ":")).encode("utf-8")

        # Two-pass size stabilization so data_offset is aligned cleanly after the header
        probe = _build_header(0)
        data_offset = _align_up(24 + len(probe), align)
        meta_bytes = _build_header(data_offset)
        while 24 + len(meta_bytes) > data_offset:
            data_offset = _align_up(data_offset + align, align)
            meta_bytes = _build_header(data_offset)

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pad_buf = b"\x00" * align

        with open(gguf_path, "rb") as fin, open(tmp_path, "wb") as fout:
            header = struct.pack("<8sIIQ", EPACK_MAGIC, EPACK_VERSION, align, len(meta_bytes))
            fout.write(header)
            fout.write(meta_bytes)
            rem = data_offset - (24 + len(meta_bytes))
            while rem > 0:
                chunk = min(rem, len(pad_buf))
                fout.write(pad_buf[:chunk])
                rem -= chunk

            for l, entry in zip(layer_ids, layers_meta):
                g_info = gf.tensors[f"blk.{l}.ffn_gate_exps.weight"]
                u_info = gf.tensors[f"blk.{l}.ffn_up_exps.weight"]
                d_info = gf.tensors[f"blk.{l}.ffn_down_exps.weight"]
                g_b = entry["gate_bytes"]
                u_b = entry["up_bytes"]
                d_b = entry["down_bytes"]
                pad_len = entry["stride"] - (g_b + u_b + d_b)
                pad = (b"\x00" * pad_len) if pad_len > 0 else b""

                g_base = gf.data_start + g_info.offset
                u_base = gf.data_start + u_info.offset
                d_base = gf.data_start + d_info.offset

                for e in range(num_experts):
                    fin.seek(g_base + e * g_b)
                    g_data = fin.read(g_b)
                    fin.seek(u_base + e * u_b)
                    u_data = fin.read(u_b)
                    fin.seek(d_base + e * d_b)
                    d_data = fin.read(d_b)
                    fout.write(g_data)
                    fout.write(u_data)
                    fout.write(d_data)
                    if pad:
                        fout.write(pad)

                if progress and ((l + 1) % 8 == 0 or l == num_layers - 1):
                    elapsed = time.perf_counter() - t0
                    pct = 100.0 * (l + 1) / num_layers
                    print(f"[EPACK] Layer {l + 1}/{num_layers} ({pct:.0f}%) - {elapsed:.1f}s")

        if out_path.exists():
            os.remove(out_path)
        os.replace(tmp_path, out_path)
        elapsed = time.perf_counter() - t0
        if progress:
            sz_gb = out_path.stat().st_size / (1024 ** 3)
            print(f"[EPACK] Done: {out_path} ({sz_gb:.2f} GiB) in {elapsed:.1f}s")
        return out_path
    finally:
        gf.close()


def main():
    parser = argparse.ArgumentParser(description="Pack MoE GGUF experts into contiguous .epack records.")
    parser.add_argument("--gguf", type=Path, required=True, help="Path to source MoE .gguf file")
    parser.add_argument("--out", type=Path, default=None, help="Output .epack path (default: <gguf>.epack)")
    parser.add_argument("--align", type=int, default=EPACK_DEFAULT_ALIGN, help="Record byte alignment (default: 4096)")
    args = parser.parse_args()
    pack_gguf_experts(args.gguf, out_path=args.out, align=args.align, progress=True)


if __name__ == "__main__":
    main()
