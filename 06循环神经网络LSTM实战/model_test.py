import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from math import sqrt
from keras.models import load_model


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Source Han Sans SC', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 1. 加载预处理器和数据
scaler = joblib.load('artifacts/scaler.joblib')
holdout = np.load('artifacts/holdout.npz')
x_test = holdout["x_test"]
y_test_scaled = holdout["y_test"]
test_raw = holdout["test_raw"]  # 原始的总表。主要用来画图时带上原始日期，或者用来和反归一化后的 y_test 互相验证

# 2. 加载模型并预测
model = load_model('models/model.h5')
y_pred_scaled = model.predict(x_test)

# 3. 标签反归一化
y_test_raw = scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
y_pred_raw = scaler.inverse_transform(y_pred_scaled).flatten()


# 4. 计算误差指标
RMSE = sqrt(mean_squared_error(y_test_raw, y_pred_raw)) # 均方根误差
# 平均绝对百分比误差
nonzero = y_test_raw != 0
if nonzero.any():
    MAPE = 100 * np.mean(np.abs((y_test_raw[nonzero] - y_pred_raw[nonzero]) / y_test_raw[nonzero]))
else:
    MAPE = np.nan

print(f"\n=== 最终测试报告 ===")
print(f"RMSE (均方根误差): {RMSE:.2f} 美元/盎司")
print(f"MAPE (平均绝对百分比误差): {MAPE:.2f}%")

# 5. 画图
plt.figure()
plt.plot(y_test_raw, label="真实价格", color='tab:orange')
plt.plot(y_pred_raw, label="预测价格", color='tab:blue', linestyle='--', alpha=0.8)
plt.title("LSTM 黄金价格预测对比图")
plt.xlabel("测试集样本顺序")
plt.ylabel("黄金价格 (USD)")
plt.legend()
plt.show()