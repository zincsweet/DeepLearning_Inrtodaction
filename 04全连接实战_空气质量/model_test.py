import joblib
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False\

# 1. 加载预处理放缩器
preprocess = joblib.load('artifacts/preprocess.joblib')
scaler_Y = preprocess['scaler_Y']
scaler_X = preprocess['scaler_X']

# 2. 加载原始特征和标签
test_raw = np.load('artifacts/holdout.npz')['test_raw']
x_test_raw = test_raw[:,:-1]
y_test_raw = test_raw[:,-1]

# 3. 缩放特征
x_test_scaled = scaler_X.transform(x_test_raw)

# 4. 加载模型并预测
model = load_model('models/model.h5')
y_predict_scaled = model.predict(x_test_scaled)

# 5. 标签反归一化
y_predict_raw = scaler_Y.inverse_transform(y_predict_scaled)

# 6. 计算误差指标

RMSE = np.sqrt(mean_squared_error(y_test_raw, y_predict_raw))   # 均方根误差
# 平均绝对百分比误差
nonzero = y_test_raw != 0
if nonzero.any():
    MAPE = 100 * np.mean(np.abs((y_test_raw[nonzero] - y_predict_raw[nonzero]) / y_test_raw[nonzero]))
else:
    MAPE = np.nan

print(f"\n=== 最终测试报告 ===")
print(f"RMSE (均方根误差): {RMSE:.2f}")
print(f"MAPE (非零真值，%): {MAPE:.2f}%")

# 6. 绘制预测对比图
plt.figure(figsize=(10, 5))
show_n = min(150, len(y_test_raw)) # 截取前 150 个点显示，避免线太密集
plt.plot(y_predict_raw[:show_n], label="预测值", color='tab:blue', alpha=0.8)
plt.plot(y_test_raw[:show_n], label="真实值", color='tab:orange', alpha=0.8)
plt.xlabel("留出样本顺序")
plt.ylabel("AQI 真实数值")
plt.title("全连接神经网络空气质量预测对比图")
plt.legend()
plt.show()