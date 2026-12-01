import json
import keras
import matplotlib.pyplot as plt
from pathlib import Path
from keras.layers import Dense, Flatten, Conv2D, MaxPool2D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载文件路径
ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / 'data' / 'train'
VAL_DIR = ROOT / 'data' / 'val'

# 2. 配置类型、大小
CLASS_NAMES = ["Cr", "In", "Pa", "PS", "Rs", "Sc"]
BATCH_SIZE = 64
IMG_HEIGHT = 32
IMG_WIDTH = 32

# 3. 归一化
image_generator = keras.preprocessing.image.ImageDataGenerator(rescale=1.0/255)

# 4. 构造生成器
train_data_gen = image_generator.flow_from_directory(
    directory=str(TRAIN_DIR),
    batch_size=BATCH_SIZE,
    shuffle=True,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="rgb",
    classes=CLASS_NAMES,
    class_mode='categorical',
    interpolation='nearest'
)
val_data_gen = image_generator.flow_from_directory(
    directory=str(VAL_DIR),
    batch_size=BATCH_SIZE,
    shuffle=False,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    color_mode="rgb",
    classes=CLASS_NAMES,
    class_mode="categorical",
    interpolation="nearest"
)

# 5. 利用keras搭建卷积神经网络
model = keras.Sequential()
model.add(Conv2D(filters=6, kernel_size=(5, 5), strides=(1, 1), padding="valid", input_shape=(32, 32, 3), activation="relu"))
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2), padding="valid"))
model.add(Conv2D(filters=16, kernel_size=(5, 5), strides=(1, 1), padding="valid", activation="relu"))
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2), padding="valid"))
model.add(Conv2D(filters=120, kernel_size=(5, 5), strides=(1, 1), padding="valid", activation="relu"))
model.add(Flatten())
model.add(Dense(units=84, activation="relu"))
model.add(Dense(units=6, activation="softmax"))
model.summary() # 打印“模型体检报告”

# 6. 编译模型
model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# 7. 训练模型
history = model.fit(
    train_data_gen,
    validation_data=val_data_gen,
    epochs=50
)

# 8. 保存模型并保存分类的类别顺序
model.save("models/model.h5")
# 整理补充：保存训练时的类别顺序，测试时读取同一个映射。
(ROOT / "artifacts" / "class_names.json").write_text(
    json.dumps(CLASS_NAMES, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# 9. 绘制图片
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()

plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.show()
