import argparse
import os
from pathlib import Path
from typing import Tuple, List
from PIL import Image
import numpy as np

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def find_image_files(folder: Path) -> List[Path]:
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS])

def pad_to_grid(arr: np.ndarray, size: int, stride: int, mode: str) -> Tuple[np.ndarray, Tuple[int,int,int,int]]:
    H, W = arr.shape[:2]
    # 需要的输出网格尺寸
    def need_len(L):
        if (L - size) % stride == 0:
            return L
        # 下一个能落到网格的长度
        steps = max(0, (L - size) // stride + 1)
        cover = steps * stride + size
        if cover >= L:
            return cover
        return cover + stride  # 再多走一步，避免遗漏末尾
    Hn, Wn = need_len(H), need_len(W)
    pad_h, pad_w = Hn - H, Wn - W
    if pad_h == 0 and pad_w == 0:
        return arr, (0,0,0,0)

    if mode not in {"reflect","edge","constant"}:
        mode = "reflect"

    if arr.ndim == 2:
        arr = arr[..., None]

    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    if mode == "constant":
        pad_val = 0
        padded = np.pad(arr, ((top,bottom),(left,right),(0,0)), mode="constant", constant_values=pad_val)
    else:
        padded = np.pad(arr, ((top,bottom),(left,right),(0,0)), mode=mode)
    if padded.shape[2] == 1:
        padded = padded[:,:,0]
    return padded, (top,bottom,left,right)

def tile_image(img: Image.Image, size: int, stride: int, pad_mode: str) -> Tuple[List[np.ndarray], Tuple[int,int,int,int]]:
    arr = np.array(img)
    padded, pads = pad_to_grid(arr, size, stride, pad_mode)
    tiles = []
    H, W = padded.shape[:2]
    for y in range(0, H - size + 1, stride):
        for x in range(0, W - size + 1, stride):
            tile = padded[y:y+size, x:x+size]
            tiles.append(tile)
    return tiles, pads

def save_tiles(tiles: List[np.ndarray], base_out: Path, stem: str, ext: str):
    base_out.mkdir(parents=True, exist_ok=True)
    # 行列号
    # 假设总块数 = n_rows * n_cols
    # n_cols 通过第一行推断
    # 为简便，直接用顺序编号 + 行列双标
    # 先粗略猜列数（尽量让阅读友好）
    # 这里不强求列数计算准确，只要行列标一致即可
    # 更稳妥：从文件名里携带 rXX_cYY，由调用者提供 n_cols
    # 我们重新实现：在 save_tiles 前计算 n_cols
    pass

def compute_grid(shape_hw: Tuple[int,int], size: int, stride: int) -> Tuple[int,int]:
    H, W = shape_hw
    n_rows = (H - size) // stride + 1
    n_cols = (W - size) // stride + 1
    return n_rows, n_cols

def process_group(paths: List[Path], root: Path, out_root: Path, size: int, stride: int, pad_mode: str):
    """
    paths: 同名配对的一组图片（不同子文件夹），例如 A/foo.png, B/foo.png, label/foo.png
    要求这几张的尺寸一致（CD 数据集通常如此）
    """
    # 读第一张确定网格
    first = Image.open(paths[0]).convert("RGB")
    tiles0, pads = tile_image(first, size, stride, pad_mode)
    # 计算网格行列
    padded0, _ = pad_to_grid(np.array(first), size, stride, pad_mode)
    n_rows, n_cols = compute_grid(padded0.shape[:2], size, stride)

    def save_with_grid(tiles: List[np.ndarray], out_dir: Path, stem: str, ext: str):
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, tile in enumerate(tiles):
            r = idx // n_cols
            c = idx %  n_cols
            out_path = out_dir / f"{stem}_r{r:03d}_c{c:03d}{ext}"
            Image.fromarray(tile).save(out_path)

    # 针对每个子文件夹里的对应图片，按相同的 padding 和切块网格保存
    for p in paths:
        rel = p.relative_to(root)              # e.g. train/A/foo.png
        split = rel.parts[0]                   # train / val / test
        subdir = Path(*rel.parts[1:-1])        # A / label / images 等（可能多级）
        stem, ext = os.path.splitext(rel.name)

        img = Image.open(p)
        # 保持灰度标签不被转成 RGB（若是 1 通道），但也允许 RGB 标签
        if img.mode not in ("L", "RGB"):
            # 非常见模式统一转成 RGB，避免 PIL 保存报错
            img = img.convert("RGB")

        arr = np.array(img)
        # 用与第一张相同的 padding 方式和尺寸。为确保对齐，我们直接基于 pads 手动 pad：
        top,bottom,left,right = pads
        if arr.ndim == 2:
            arr = arr[..., None]
        if top or bottom or left or right:
            if pad_mode == "constant":
                arr = np.pad(arr, ((top,bottom),(left,right),(0,0)), mode="constant", constant_values=0)
            else:
                arr = np.pad(arr, ((top,bottom),(left,right),(0,0)), mode=pad_mode)
        if arr.shape[2] == 1:
            arr = arr[:,:,0]

        # 切块（严格按网格）
        tiles = []
        H, W = arr.shape[:2]
        for y in range(0, H - size + 1, stride):
            for x in range(0, W - size + 1, stride):
                tiles.append(arr[y:y+size, x:x+size])

        dst_dir = out_root / split / subdir
        save_with_grid(tiles, dst_dir, stem, ext)

def group_by_stem(files: List[Path], within_split: Path) -> List[List[Path]]:
    """
    将同名（不含路径）文件分组，如 A/foo.png、B/foo.png、label/foo.png 归为一组。
    这样可确保配对切块严格对齐。
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for p in files:
        try:
            rel = p.relative_to(within_split)
        except ValueError:
            # 不在该 split 下，跳过
            continue
        groups[rel.name].append(p)
    return [sorted(v) for v in groups.values()]

def main():
    ap = argparse.ArgumentParser(description="Tile change-detection dataset into patches")
    ap.add_argument("--root", default='/home/fangc/datasets/CLCD', type=Path, help="原始数据集根目录（包含 train/val/test）")
    ap.add_argument("--out",  default='/home/fangc/datasets/CLCD256', type=Path, help="输出根目录")
    ap.add_argument("--size", type=int, default=256, help="块尺寸")
    ap.add_argument("--stride", type=int, default=None, help="步幅（默认等于尺寸）")
    ap.add_argument("--pad", type=str, default="reflect", choices=["reflect","edge","constant"],
                    help="补边方式")
    args = ap.parse_args()

    size = args.size
    stride = args.stride if args.stride is not None else size
    root: Path = args.root
    out_root: Path = args.out

    splits = ["train","val","test"]
    for sp in splits:
        split_dir = root / sp
        if not split_dir.exists():
            print(f"[!] 跳过 {sp}（目录不存在）")
            continue

        print(f"[+] 处理 {sp} …")
        files = find_image_files(split_dir)
        if not files:
            print(f"    该 split 下未找到图片")
            continue

        groups = group_by_stem(files, split_dir)
        print(f"    共 {len(groups)} 组同名文件（例如 A/B/label 对应）")

        for i, grp in enumerate(groups, 1):
            try:
                process_group(grp, root, out_root, size, stride, args.pad)
            except Exception as e:
                print(f"    组 {i} 失败：{grp}\n    原因：{e}")

    print("[✓] 完成")

if __name__ == "__main__":
    main()


