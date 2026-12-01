import numpy as np
import pandas as pd
import keras
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.layers import Dense
from sklearn.preprocessing import StandardScaler, MinMaxScaler

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载数据集
data_path = 'data/data.csv'
columns = ["PM2.5", "PM10", "So2", "No2", "Co", "O3", "AQI"]
dataframe = pd.read_csv(data_path).loc[:, columns]

# 2. 划分原始数据集为训练和测试两部分
train_raw, test_raw = train_test_split(dataframe, test_size=0.2, random_state=42)

# 3. 构建两个数据预处理缩放器
scaler_Y = MinMaxScaler(feature_range=(0, 1))
scaler_X = StandardScaler()

# 4. 提取缩放好的特征X与标签Y
x_train_scaled = scaler_X.fit_transform(train_raw.iloc[:, :-1])
x_test_scaled = scaler_X.transform(test_raw.iloc[:, :-1])
y_train_scaled = scaler_Y.fit_transform(train_raw.iloc[:, -1].values.reshape(-1, 1))
y_test_scaled = scaler_Y.transform(test_raw.iloc[:, -1].values.reshape(-1, 1))

# 5. 保存预处理器与原始测试集
joblib.dump(
    {'scaler_X': scaler_X, 'scaler_Y': scaler_Y},
    'artifacts/preprocess.joblib'
)
np.savez(
    'artifacts/holdout.npz',
    test_raw = test_raw.to_numpy()
)

# 6. 搭建回归神经网络
model = keras.Sequential([
    keras.Input(shape=(x_train_scaled.shape[1],)),
    Dense(10, activation='relu'),
    Dense(10, activation='relu'),
    Dense(1)
])

# 7. 编译、训练模型
model.compile(loss='mse', optimizer='adam')
history = model.fit(
    x_train_scaled, y_train_scaled,
    epochs=100,
    batch_size=32,
    validation_data=(x_test_scaled, y_test_scaled),
)

# 8. 保存模型
model.save('models/model.h5')

# 9. 绘制可视化图片
plt.figure()
plt.plot(history.history['loss'],label='train_loss')
plt.plot(history.history['val_loss'],label='val_loss')
plt.title('全连接神经网络损失曲线')
plt.ylabel('MSE on scaled AQI')
plt.xlabel('epoch')
plt.legend()
plt.show()