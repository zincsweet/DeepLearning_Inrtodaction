import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 读取数据
dataframe = pd.read_csv('breast_cancer_data.csv')

# 提取X
X = dataframe.iloc[:,:-1]
# 提取Y
Y = dataframe.iloc[:,-1]

# 划分训练集
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)

# 数据归一化
scaler = MinMaxScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 搭建逻辑模型
model = LogisticRegression(max_iter=500)
model.fit(x_train_scaled, y_train)  # 模型训练

# 参数打印
# print(model.coef_)
# print(model.intercept_)

# 利用训练好的模型进行推理测试
y_pred = model.predict(x_test_scaled)

# 打印测试集的结果概率
y_pred_proba = model.predict_proba(x_test_scaled)
# print(y_pred_proba)

# 调整阈值
y_pred_proba_N = y_pred_proba[:,1]
threshold = 0.3
# 根据阈值生成新的预测结果（利用 numpy 的布尔转换，大于等于阈值变成 1，否则变成 0）
y_pred_custom = (y_pred_proba_N >= threshold).astype(int)
# 在 NumPy 中，当你拿一个数组去和一个单独的数值比较时，它会自动触发“广播机制”。它会在底层偷偷地把这个数值复制 N 份，然后跟数组里的每一个元素一对一地比。
# 它的底层逻辑相当于：
# [0.05 >= 0.3,  0.88 >= 0.3,  0.40 >= 0.3]
# 比完之后，直接返回一个新的布尔值（True/False）数组：
# [False, True, True]


# 打印报告
print(classification_report(y_test, y_pred_custom, labels=[0,1], target_names=['良性肿瘤','恶性肿瘤']))
