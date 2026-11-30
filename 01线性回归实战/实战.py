# 定义数据集

# 定义数据特征
x_data = [1, 2, 3]

# 定义数据标签
y_data = [2, 4, 6]

# 初始化参数w、学习率a
w = 4
a = 0.01

# 定义线性回归的模型
def forword(x):
    return x * w

# 定义损失函数
def cost(xs, ys):
    costvalue = 0
    for x, y in zip(xs, ys):
        y_pred = forword(x)
        costvalue += (y_pred - y) ** 2
    return costvalue / len(xs)

# 定义计算梯度的函数
def gradient(xs, ys):
    grad = 0
    for x, y in zip(xs, ys):
        grad += 2 * x * (x * w - y)
    return grad / len(xs)

# 梯度下降
for epoch in range(1, 101):
    cost_value = cost(x_data, y_data)   # 计算损失
    grad = gradient(x_data, y_data)     # 计算梯度
    w = w - a * grad                    # 训练轮
    # print("训练轮次:", epoch, ';',  "w = ", w, ';', "loss:", cost_value)

print("训练100轮后，预期学习4小时后，得分：", forword(4))