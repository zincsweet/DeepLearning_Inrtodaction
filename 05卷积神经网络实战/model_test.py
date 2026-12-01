import json
import numpy as np
import cv2
from pathlib import Path
from keras.models import load_model

ROOT = Path(__file__).resolve().parent
CLASS_FILE = ROOT / "artifacts" / "class_names.json"

# 1. 加载类别映射与模型
if CLASS_FILE.exists():
    CLASS_NAMES = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
else:
    CLASS_NAMES = ["Cr", "In", "Pa", "PS", "Rs", "Sc"]

model = load_model(ROOT / "models" / "model.h5", compile=False)

# 2. 获取单张待检测图片
image_path = ROOT / "data" / "val" / "Cr" / "Cr_48.bmp"
if not image_path.is_file():
    raise FileNotFoundError(f"无法读取图片：{image_path}")

# 3. 严格对齐训练预处理：cv2读图 -> BGR转RGB -> 缩放最近邻 -> 归一化
img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_NEAREST)
src = img.astype(np.float32) / 255.0

# 4. 添加批次维度：(32, 32, 3) -> (1, 32, 32, 3)
test_img = np.expand_dims(src, axis=0)

# 5. 前向推理并输出结果
preds = model.predict(test_img, verbose=0)
score = preds[0]
pred_index = int(np.argmax(score))
pred_name = CLASS_NAMES[pred_index]
pred_prob = float(score[pred_index])

print(f"图片: {image_path.name}")
print(f"预测类别: {pred_name} (概率: {pred_prob*100:.2f}%)")
print("所有类别概率:", {name: f"{prob*100:.2f}%" for name, prob in zip(CLASS_NAMES, score)})