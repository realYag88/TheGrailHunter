"""img/ の画像が基準に合っているかを調べる。使い方: python3 tools/check_images.py
必要なもの: pip install pillow numpy scipy

1. 散った点: ほかとつながっていない6ドット以下のかたまりがない
2. 白いフチ: ほぼ白い色が、外周にだけ集まっていない(骨や白い服は目で見て決める)
3. 半透明: 透明か不透明のどちらかにそろっている(光やぼかしの絵は除く)
"""
import glob, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd

SOFT = {'bg_forest.png', 'mural_wall.png', 'title_grail.png', 'tower_veins.png'}  # わざと半透明にしている絵
S = np.ones((3, 3))
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'img')
bad = 0
for f in sorted(glob.glob(os.path.join(root, '*.png'))):
    name = os.path.basename(f)
    a = np.array(Image.open(f).convert('RGBA'))
    op = a[..., 3] > 0
    if op.all():
        continue
    msg = []
    lb, c = nd.label(op, S)
    iso = int((nd.sum(op, lb, range(1, c + 1)) <= 6).sum())
    if iso:
        msg.append(f'散った点 {iso}個')
    if name not in SOFT and ((a[..., 3] > 0) & (a[..., 3] < 255)).any():
        msg.append('半透明のドットがある')
    edge = op & nd.binary_dilation(~op, S)
    white = op & (a[..., :3].min(-1) > 225)
    if white.sum() >= 25 and (white & edge).sum() / white.sum() > 0.7:
        msg.append(f'白いフチの疑い {int((white & edge).sum())}ドット')
    if msg:
        bad += 1
        print(name + ': ' + '、'.join(msg))
print(f'不合格 {bad}枚')
sys.exit(1 if bad else 0)
