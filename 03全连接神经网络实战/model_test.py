import numpy as np
import joblib
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

# 加载训练用的缩放器和测试集
preprocess = joblib.load('artifacts/preprocess.joblib')
holdout = np.load('artifacts/holdout.npz')

# 提取数据
x_test_scaled = preprocess['scaler'].transform(holdout['x_raw'])
y_test = holdout['y']

# 加载模型并开始预测
model = load_model('models/model.h5')
probability = model.predict(x_test_scaled)

# 将不同类结果的概率转换成0/1
y_pred = np.argmax(probability, axis=1)

# 打印结果
print(classification_report(
    y_test, y_pred,
    labels=[0, 1],
    target_names=['良性', '恶性'],
    zero_division=0,
))