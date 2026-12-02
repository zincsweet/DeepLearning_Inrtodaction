import joblib
import numpy as np
import pandas as pd
import keras
import matplotlib.pyplot as plt
from keras.layers import Dense, LSTM
from sklearn.preprocessing import MinMaxScaler


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

STEPS = 5

# 1. 导入数据
dataframe = pd.read_csv("data/LBMA-GOLD.csv", index_col='Date')
# index_col="Date" 把日期列放在索引位置，数据区只剩下 USD (PM) 这一列

# 2. 设置训练范围
set_train_len = int(len(dataframe) * 0.8)   # 1012

# 3. 获取训练集
train_raw = dataframe.iloc[:set_train_len, [0]]
test_raw = dataframe.iloc[set_train_len:, [0]]

# 4. 预处理归一化
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_raw)
test_scaled = scaler.transform(test_raw)

# 5. 设置训练集、测试集的特征和标签
x_train = []
y_train = []
for i in range(STEPS, len(train_scaled)):
    x_train.append(train_scaled[i-STEPS:i, 0])
    y_train.append(train_scaled[i, 0])
x_train, y_train = np.array(x_train), np.array(y_train)
# 改为LSTM的输入格式(全部训练样本数, 每个样本的时间步数, 每个时间步的特征数)
x_train = np.reshape(x_train, (x_train.shape[0], STEPS, 1)) # (1007, 5, 1)

x_test = []
y_test = []
for i in range(STEPS, len(test_scaled)):
    x_test.append(test_scaled[i-STEPS:i, 0])
    y_test.append(test_scaled[i, 0])
x_test, y_test = np.array(x_test), np.array(y_test)
x_test = np.reshape(x_test, (x_test.shape[0], STEPS, 1))

# 6. 保存预处理器和原始测试数据
joblib.dump(scaler, 'artifacts/scaler.joblib')
np.savez(
    'artifacts/holdout.npz',
    test_raw = test_raw.to_numpy(),
    x_test = x_test,
    y_test = y_test
)

# 7. 搭建循环神经网络
model = keras.Sequential()
model.add(LSTM(80, return_sequences=True, input_shape=(STEPS, 1), activation='tanh'))
model.add(LSTM(100, return_sequences=False, activation='tanh'))
model.add(Dense(10, activation='relu'))
model.add(Dense(1))

# 8. 编译模型
model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.002))

# 9. 训练模型
history = model.fit(
    x_train, y_train,
    batch_size=32,
    epochs=100,
    validation_data=(x_test, y_test),
)

# 10. 保存模型
model.save("models/model.h5")

# 11. 绘制图片
plt.figure()
plt.plot(history.history['loss'], label="train")
plt.plot(history.history['val_loss'], label="val")
plt.title('LSTM 黄金价格预测 - 损失曲线')
plt.ylabel('MSE (归一化尺度)')
plt.xlabel('Epoch')
plt.legend()
plt.show()