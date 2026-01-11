import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
import pandas as pd

# ===================== 1. 基础配置（与LSTM一致，保证公平性） =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 使用设备：{DEVICE}")

# 数据路径（复用已生成的LSTM样本）
TRAIN_DATA_PATH = "lstm_train_data.pt"
TEST_DATA_PATH = "lstm_test_data.pt"

# 统一超参数（所有模型共用）
INPUT_SIZE = 7          # 7个动量特征
HIDDEN_SIZE = 32        # 隐藏层维度（与之前LSTM一致）
NUM_LAYERS = 2          # 层数（与之前LSTM一致）
OUTPUT_SIZE = 1         # 二分类输出
DROPOUT_RATE = 0.2      # Dropout率
LEARNING_RATE = 0.001   # 学习率
EPOCHS = 20             # 训练轮数
BATCH_SIZE = 64         # 批次大小
SEQ_LEN = 3             # 序列窗口长度（与之前WINDOW_SIZE=3一致）

# 可视化配置（中文显示）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 2. 数据加载（复用+标签校验） =====================
def load_data(train_path, test_path):
    """加载数据，确保所有模型使用同一批数据"""
    train_data = torch.load(train_path, map_location=DEVICE)
    test_data = torch.load(test_path, map_location=DEVICE)
    X_train, y_train = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]
    
    # 标签校验（确保0/1）
    y_train = torch.clamp(y_train, 0, 1)
    y_test = torch.clamp(y_test, 0, 1)
    train_mask = torch.isfinite(y_train).squeeze()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    test_mask = torch.isfinite(y_test).squeeze()
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]
    
    # 构建DataLoader
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"\n📊 数据加载完成：")
    print(f"训练集：{len(X_train)}条 | 测试集：{len(X_test)}条")
    return train_loader, test_loader, X_test, y_test

# ===================== 3. 定义4种模型（RNN/GRU/LSTM/Transformer） =====================
# 3.1 基础RNN模型
class TennisRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate):
        super(TennisRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        rnn_out, _ = self.rnn(x, h0)
        out = rnn_out[:, -1, :]  # 取最后一个时间步
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

# 3.2 GRU模型
class TennisGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate):
        super(TennisGRU, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        gru_out, _ = self.gru(x, h0)
        out = gru_out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

# 3.3 LSTM模型（复用之前的，保证一致性）
class TennisLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate):
        super(TennisLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        lstm_out, _ = self.lstm(x, (h0, c0))
        out = lstm_out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

# 3.4 Transformer模型（适配时序数据）
class PositionalEncoding(nn.Module):
    """位置编码（Transformer必备，弥补时序信息）"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TennisTransformer(nn.Module):
    def __init__(self, input_size, hidden_size, seq_len, output_size, dropout_rate):
        super(TennisTransformer, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.seq_len = seq_len
        
        # 输入投影（将7维特征映射到hidden_size维）
        self.input_proj = nn.Linear(input_size, hidden_size)
        # 位置编码
        self.pos_encoder = PositionalEncoding(hidden_size)
        # Transformer编码器
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=8,  # 注意力头数（需能被hidden_size整除，32/8=4）
            dropout=dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=NUM_LAYERS)
        # 输出层
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 输入投影：(batch, seq_len, 7) → (batch, seq_len, 32)
        x = self.input_proj(x)
        # 位置编码
        x = self.pos_encoder(x)
        # Transformer编码
        transformer_out = self.transformer_encoder(x)
        # 取最后一个时间步输出
        out = transformer_out[:, -1, :]
        # 输出层
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

# ===================== 4. 统一训练函数（所有模型共用） =====================
def train_model(model, model_name, train_loader, test_loader):
    """统一的训练流程，返回评估指标和训练曲线"""
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 记录训练过程
    train_loss = []
    test_loss = []
    train_acc = []
    test_acc = []
    
    print(f"\n🚀 开始训练{model_name}模型...")
    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        epoch_train_loss = 0.0
        epoch_train_correct = 0
        epoch_train_total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item() * inputs.size(0)
            predicted = (outputs > 0.5).float()
            epoch_train_correct += (predicted == labels).sum().item()
            epoch_train_total += labels.size(0)
        
        # 测试阶段
        model.eval()
        epoch_test_loss = 0.0
        epoch_test_correct = 0
        epoch_test_total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                epoch_test_loss += loss.item() * inputs.size(0)
                predicted = (outputs > 0.5).float()
                epoch_test_correct += (predicted == labels).sum().item()
                epoch_test_total += labels.size(0)
        
        # 计算指标
        avg_train_loss = epoch_train_loss / epoch_train_total
        avg_test_loss = epoch_test_loss / epoch_test_total
        avg_train_acc = epoch_train_correct / epoch_train_total
        avg_test_acc = epoch_test_correct / epoch_test_total
        
        # 记录
        train_loss.append(avg_train_loss)
        test_loss.append(avg_test_loss)
        train_acc.append(avg_train_acc)
        test_acc.append(avg_test_acc)
        
        # 打印进度
        if (epoch+1) % 5 == 0:  # 每5轮打印一次，减少输出
            print(f"{model_name} - Epoch [{epoch+1}/{EPOCHS}] | 训练损失：{avg_train_loss:.4f} | 测试准确率：{avg_test_acc:.4f}")
    
    # 最终评估（精确率、召回率、F1）
    model.eval()
    with torch.no_grad():
        X_test = next(iter(test_loader))[0].to(DEVICE)  # 取测试集数据
        outputs = model(X_test)
        predicted = (outputs > 0.5).cpu().numpy()
        y_test = next(iter(test_loader))[1].cpu().numpy()
    
    # 完整评估（用全量测试集）
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            preds = (outputs > 0.5).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # 计算分类报告
    report = classification_report(
        all_labels, all_preds,
        target_names=["非server1得分", "server1得分"],
        output_dict=True
    )
    
    # 整理指标
    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision_0": report["非server1得分"]["precision"],  # 非server1得分精确率
        "recall_0": report["非server1得分"]["recall"],        # 非server1得分召回率
        "f1_0": report["非server1得分"]["f1-score"],          # 非server1得分F1
        "precision_1": report["server1得分"]["precision"],    # server1得分精确率
        "recall_1": report["server1得分"]["recall"],          # server1得分召回率
        "f1_1": report["server1得分"]["f1-score"],            # server1得分F1
        "train_loss": train_loss,
        "test_loss": test_loss,
        "train_acc": train_acc,
        "test_acc": test_acc
    }
    
    # 保存模型
    torch.save(model.state_dict(), f"{model_name.lower()}_model.pth")
    print(f"\n✅ {model_name}模型训练完成！已保存至：{model_name.lower()}_model.pth")
    return metrics

# ===================== 5. 多模型对比可视化 =====================
def plot_model_comparison(metrics_list):
    """生成多模型对比可视化图"""
    # 1. 准确率对比柱状图
    model_names = [m["model_name"] for m in metrics_list]
    accuracies = [m["accuracy"] for m in metrics_list]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=model_names, y=accuracies, palette="Set2")
    plt.title("不同模型测试集准确率对比")
    plt.xlabel("模型类型")
    plt.ylabel("准确率")
    plt.ylim(0.55, 0.65)  # 聚焦差异区间
    # 标注数值
    for i, acc in enumerate(accuracies):
        plt.text(i, acc+0.002, f"{acc:.4f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig("model_accuracy_comparison.png")
    print("\n✅ 准确率对比图已保存：model_accuracy_comparison.png")
    
    # 2. F1分数对比（两类样本）
    f1_0 = [m["f1_0"] for m in metrics_list]  # 非server1得分F1
    f1_1 = [m["f1_1"] for m in metrics_list]  # server1得分F1
    
    x = np.arange(len(model_names))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, f1_0, width, label="非server1发球方得分", color="#66b3ff")
    plt.bar(x + width/2, f1_1, width, label="server1发球方得分", color="#ff9999")
    
    plt.title("不同模型F1分数对比")
    plt.xlabel("模型类型")
    plt.ylabel("F1分数")
    plt.xticks(x, model_names)
    plt.legend()
    # 标注数值
    for i, (f0, f1) in enumerate(zip(f1_0, f1_1)):
        plt.text(i - width/2, f0+0.002, f"{f0:.4f}", ha="center", fontsize=9)
        plt.text(i + width/2, f1+0.002, f"{f1:.4f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("model_f1_comparison.png")
    print("✅ F1分数对比图已保存：model_f1_comparison.png")
    
    # 3. 训练损失曲线对比
    plt.figure(figsize=(12, 6))
    for metrics in metrics_list:
        plt.plot(range(1, EPOCHS+1), metrics["test_loss"], label=metrics["model_name"], marker="o", markersize=3)
    plt.title("不同模型测试损失曲线对比")
    plt.xlabel("训练轮数")
    plt.ylabel("损失值")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("model_loss_comparison.png")
    print("✅ 损失曲线对比图已保存：model_loss_comparison.png")

# ===================== 6. 生成对比表格（作业报告可用） =====================
def generate_comparison_table(metrics_list):
    """生成模型对比表格，保存为CSV"""
    table_data = []
    for m in metrics_list:
        table_data.append({
            "模型": m["model_name"],
            "准确率": f"{m['accuracy']:.4f}",
            "非server1得分-精确率": f"{m['precision_0']:.4f}",
            "非server1得分-召回率": f"{m['recall_0']:.4f}",
            "非server1得分-F1": f"{m['f1_0']:.4f}",
            "server1得分-精确率": f"{m['precision_1']:.4f}",
            "server1得分-召回率": f"{m['recall_1']:.4f}",
            "server1得分-F1": f"{m['f1_1']:.4f}"
        })
    
    df = pd.DataFrame(table_data)
    df.to_csv("model_comparison_table.csv", index=False, encoding="utf-8-sig")
    print("\n📋 模型对比表格已保存：model_comparison_table.csv")
    # 打印表格
    print("\n========== 多模型性能对比表 ==========")
    print(df.to_string(index=False))

# ===================== 7. 主函数：一键运行所有模型 =====================
if __name__ == "__main__":
    try:
        print("="*60)
        print("🎯 网球比赛动量预测 - 多模型对比实验")
        print("="*60)
        
        # 步骤1：加载数据
        train_loader, test_loader, X_test, y_test = load_data(TRAIN_DATA_PATH, TEST_DATA_PATH)
        
        # 步骤2：初始化所有模型
        models = [
            ("RNN", TennisRNN(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE, DROPOUT_RATE).to(DEVICE)),
            ("GRU", TennisGRU(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE, DROPOUT_RATE).to(DEVICE)),
            ("LSTM", TennisLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE, DROPOUT_RATE).to(DEVICE)),
            ("Transformer", TennisTransformer(INPUT_SIZE, HIDDEN_SIZE, SEQ_LEN, OUTPUT_SIZE, DROPOUT_RATE).to(DEVICE))
        ]
        
        # 步骤3：训练所有模型，记录指标
        metrics_list = []
        for model_name, model in models:
            metrics = train_model(model, model_name, train_loader, test_loader)
            metrics_list.append(metrics)
        
        # 步骤4：生成对比可视化和表格
        plot_model_comparison(metrics_list)
        generate_comparison_table(metrics_list)
        
        # 步骤5：最终总结
        print("\n" + "="*60)
        print("🎉 多模型对比实验完成！")
        print("📁 生成文件：")
        print("  - model_accuracy_comparison.png（准确率对比）")
        print("  - model_f1_comparison.png（F1分数对比）")
        print("  - model_loss_comparison.png（损失曲线对比）")
        print("  - model_comparison_table.csv（对比表格）")
        print("  - rnn_model.pth/ gru_model.pth/ lstm_model.pth/ transformer_model.pth（模型权重）")
        print("="*60)
    
    except Exception as e:
        print(f"\n❌ 运行异常：{str(e)}")
        print("💡 快速排查：")
        print("1. 确认Transformer的nhead=8能被hidden_size=32整除（32/8=4，已适配）")
        print("2. 若内存不足，将BATCH_SIZE改为32")
        print("3. 若Transformer训练慢，可将EPOCHS改为15")