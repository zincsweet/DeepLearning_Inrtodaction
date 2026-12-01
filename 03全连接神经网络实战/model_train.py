import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import keras
from keras.layers import Dense
from keras.utils import to_categorical

# 解决中文适配问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据集
dataframe = pd.read_csv('data/breast_cancer_data.csv')

# 提取特征、标签
X = dataframe.iloc[:, :-1]
Y = dataframe.iloc[:, -1]

# 数据集划分
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)

# 将标签Y转化成one-hot编码
y_train_onehot = to_categorical(y_train, num_classes = 2)
y_test_onehot = to_categorical(y_test, num_classes = 2)

# 将特征X归一化
scaler = StandardScaler()
scaler.fit(x_train) # 确认基准（最大最小值）
x_train_scaled = scaler.transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 保存训练时用的“尺子”(缩放器)和“考卷”(测试集)
joblib.dump(
    {"scaler": scaler, "feature_columns": X.columns.tolist()},
    'artifacts/preprocess.joblib',
)
np.savez(
    "artifacts/holdout.npz",
    x_raw=x_test.to_numpy(),
    y=y_test.to_numpy(),
)

# 利用keras搭建深度学习网络模型
model = keras.Sequential([
    keras.Input(shape=(x_train.shape[1],)), # 输入特征数
    Dense(10, activation = 'relu',),
    Dense(10, activation = 'relu'),
    Dense(2, activation = 'softmax')
])

# 编译模型（装引擎）
model.compile(loss = 'categorical_crossentropy', optimizer = 'sgd', metrics = ['accuracy'])

# 将训练过程保存到 history 变量里，方便一会儿画图
# fit训练模型
history = model.fit(
    x_train_scaled, y_train_onehot,
    epochs=100,
    batch_size=16,
    verbose=2,                              # 日志显示模式
    validation_data=(x_test_scaled, y_test_onehot) # 把测试集作为“模拟考”，每一轮都看看考得怎么样
)

# 保存模型
model.save("models/model.h5")

# 绘制两条线
for key, title in [
    ("loss", "全连接神经网络损失"),
    ("accuracy", "全连接神经网络准确率"),
]:
    plt.figure()
    plt.plot(history.history[key], label="train")
    plt.plot(history.history["val_" + key], label="val")
    plt.xlabel("epoch")
    plt.title(title)
    plt.legend()
    plt.show()