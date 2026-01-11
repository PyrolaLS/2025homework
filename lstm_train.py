import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns

# ===================== 1. 基础配置 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 使用设备：{DEVICE}")

TRAIN_DATA_PATH = "lstm_train_data.pt"
TEST_DATA_PATH = "lstm_test_data.pt"

INPUT_SIZE = 7          
HIDDEN_SIZE = 32        
NUM_LAYERS = 2          
OUTPUT_SIZE = 1         
DROPOUT_RATE = 0.2      
LEARNING_RATE = 0.001   
EPOCHS = 20             
BATCH_SIZE = 64         

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== 2. 加载数据（含标签校验） =====================
def load_lstm_data(train_path, test_path):
    train_data = torch.load(train_path, map_location=DEVICE)
    test_data = torch.load(test_path, map_location=DEVICE)
    X_train, y_train = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]
    
    # 核心修复：标签校验与清洗
    y_train = torch.clamp(y_train, 0, 1)
    y_test = torch.clamp(y_test, 0, 1)
    train_mask = torch.isfinite(y_train).squeeze()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    test_mask = torch.isfinite(y_test).squeeze()
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]
    
    print(f"\n📊 数据加载完成：")
    print(f"训练集：{len(X_train)}条 | 标签值：{torch.unique(y_train)}")
    print(f"测试集：{len(X_test)}条 | 标签值：{torch.unique(y_test)}")
    
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X_test, y_test)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, test_loader, X_test, y_test

# ===================== 3. 定义模型 =====================
class TennisMomentumLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate):
        super(TennisMomentumLSTM, self).__init__()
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

# ===================== 4. 训练模型 =====================
def train_model(model, train_loader, test_loader, criterion, optimizer):
    train_loss_list = []
    test_loss_list = []
    train_acc_list = []
    test_acc_list = []
    
    print("\n🚀 开始训练LSTM模型...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            predicted = (outputs > 0.5).float()
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
        
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item() * inputs.size(0)
                predicted = (outputs > 0.5).float()
                test_correct += (predicted == labels).sum().item()
                test_total += labels.size(0)
        
        avg_train_loss = train_loss / train_total
        avg_test_loss = test_loss / test_total
        train_acc = train_correct / train_total
        test_acc = test_correct / test_total
        
        train_loss_list.append(avg_train_loss)
        test_loss_list.append(avg_test_loss)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | "
              f"训练损失：{avg_train_loss:.4f} | 训练准确率：{train_acc:.4f} | "
              f"测试损失：{avg_test_loss:.4f} | 测试准确率：{test_acc:.4f}")
    
    print("\n🎉 模型训练完成！")
    return model, train_loss_list, test_loss_list, train_acc_list, test_acc_list

# ===================== 5. 评估与可视化 =====================
def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        X_test = X_test.to(DEVICE)
        outputs = model(X_test)
        predicted = (outputs > 0.5).cpu().numpy()
        y_test_np = y_test.cpu().numpy()
    
    accuracy = accuracy_score(y_test_np, predicted)
    print(f"\n📈 模型最终评估结果：")
    print(f"测试集准确率：{accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\n📋 分类报告：")
    print(classification_report(
        y_test_np, predicted,
        target_names=["非server1发球方得分", "server1发球方得分"]
    ))
    
    cm = confusion_matrix(y_test_np, predicted)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["非server1发球方得分", "server1发球方得分"],
                yticklabels=["非server1发球方得分", "server1发球方得分"])
    plt.title("LSTM模型混淆矩阵")
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("✅ 混淆矩阵已保存至：confusion_matrix.png")
    
    return accuracy

def plot_training_curve(train_loss, test_loss, train_acc, test_acc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(range(1, EPOCHS+1), train_loss, label="训练损失", marker="o")
    ax1.plot(range(1, EPOCHS+1), test_loss, label="测试损失", marker="s")
    ax1.set_title("训练/测试损失曲线")
    ax1.set_xlabel("训练轮数")
    ax1.set_ylabel("损失值")
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(range(1, EPOCHS+1), train_acc, label="训练准确率", marker="o")
    ax2.plot(range(1, EPOCHS+1), test_acc, label="测试准确率", marker="s")
    ax2.set_title("训练/测试准确率曲线")
    ax2.set_xlabel("训练轮数")
    ax2.set_ylabel("准确率")
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig("training_curve.png")
    print("✅ 训练曲线已保存至：training_curve.png")

# ===================== 6. 主函数 =====================
if __name__ == "__main__":
    try:
        print("="*60)
        print("🎯 网球比赛动量分析 - LSTM模型训练（修复版）")
        print("="*60)
        
        # 步骤1：加载数据（含标签清洗）
        train_loader, test_loader, X_test, y_test = load_lstm_data(TRAIN_DATA_PATH, TEST_DATA_PATH)
        
        # 步骤2：初始化模型
        model = TennisMomentumLSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            output_size=OUTPUT_SIZE,
            dropout_rate=DROPOUT_RATE
        ).to(DEVICE)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        
        print(f"\n🔧 LSTM模型结构：")
        print(model)
        
        # 步骤3：训练模型
        model, train_loss, test_loss, train_acc, test_acc = train_model(
            model, train_loader, test_loader, criterion, optimizer
        )
        
        # 步骤4：评估模型
        accuracy = evaluate_model(model, X_test, y_test)
        
        # 步骤5：可视化
        plot_training_curve(train_loss, test_loss, train_acc, test_acc)
        
        # 步骤6：保存模型
        torch.save(model.state_dict(), "tennis_momentum_lstm.pth")
        print(f"\n✅ 模型已保存至：tennis_momentum_lstm.pth")
        
        print("\n" + "="*60)
        print(f"🎉 训练完成！测试准确率：{accuracy*100:.2f}%")
        print("="*60)
    
    except Exception as e:
        print(f"\n❌ 运行异常：{str(e)}")
        print("💡 快速排查：")
        print("1. 确认标签清洗脚本已运行")
        print("2. 若内存不足，将BATCH_SIZE改为32")
        print("3. 若仍报错，检查标签值是否仅含0/1")