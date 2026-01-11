import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

# ===================== 基础配置（指向你已有的筛选文件） =====================
# 关键：直接读取已生成的筛选文件，跳过第一步
FILTERED_DATA_PATH = "filtered_match_data.csv"  # 你的筛选文件路径
POINT_LEVEL_DATA_PATH = "point_level_data.csv"  # 即将生成的逐分数据
TRAIN_DATA_PATH = "lstm_train_data.pt"
TEST_DATA_PATH = "lstm_test_data.pt"
WINDOW_SIZE = 3
scaler = MinMaxScaler(feature_range=(0, 1))

# ===================== 第二步：从pbp提取逐分数据（基于筛选文件） =====================
def extract_point_sequence(df):
    point_data = []
    total_matches = len(df)
    for idx, match in df.iterrows():
        # 打印进度（避免误以为卡住）
        if idx % 100 == 0 or idx == total_matches - 1:
            print(f"🔄 正在提取第{idx+1}/{total_matches}场比赛的逐分数据")
        
        match_id = match["match_unique_id"]
        pbp_str = str(match["pbp"])
        server1 = match["server1"]
        server2 = match["server2"]
        total_minutes = match["wh_minutes"]
        
        # 拆分pbp为盘→局→分
        sets = pbp_str.split(".") if "." in pbp_str else [pbp_str]
        sets = [s.strip() for s in sets if s.strip()]
        current_server = "server1"  # 初始发球方
        
        for set_idx, set_str in enumerate(sets, 1):
            games = set_str.split(";")
            games = [g.strip() for g in games if g.strip()]
            set_p1_games = 0
            set_p2_games = 0
            game_p1_points = 0
            game_p2_points = 0
            
            for game_str in games:
                for point_result in game_str:
                    # 标记得分方和发球方
                    if current_server == "server1":
                        is_server1_serve = 1
                        winner = "server1" if point_result == "S" else "server2"
                        game_p1_points += 1 if point_result == "S" else 0
                        game_p2_points += 1 if point_result == "R" else 0
                    else:
                        is_server1_serve = 0
                        winner = "server2" if point_result == "S" else "server1"
                        game_p2_points += 1 if point_result == "S" else 0
                        game_p1_points += 1 if point_result == "R" else 0
                    
                    # 组装逐分数据
                    point_row = {
                        "match_unique_id": match_id,
                        "set_num": set_idx,
                        "is_server1_serve": is_server1_serve,
                        "point_result": point_result,
                        "point_winner": winner,
                        "game_score_diff": game_p1_points - game_p2_points,
                        "set_score_diff": set_p1_games - set_p2_games
                    }
                    point_data.append(point_row)
                
                # 本局结束，更新局/盘数
                if (game_p1_points >= 4 or game_p2_points >= 4) and abs(game_p1_points - game_p2_points) >= 2:
                    set_p1_games += 1 if game_p1_points > game_p2_points else 0
                    set_p2_games += 1 if game_p2_points > game_p1_points else 0
                    game_p1_points = 0
                    game_p2_points = 0
            
            # 本盘结束，切换发球方
            current_server = "server2" if current_server == "server1" else "server1"
    
    # 生成标签（预测下一分是否为server1发球方得分）
    point_df = pd.DataFrame(point_data)
    point_df["label"] = point_df.apply(
        lambda x: 1 if (x["is_server1_serve"] == 1 and x["point_result"] == "S") or 
                      (x["is_server1_serve"] == 0 and x["point_result"] == "R") else 0,
        axis=1
    )
    point_df["label"] = point_df["label"].shift(-1).dropna()
    point_df.to_csv(POINT_LEVEL_DATA_PATH, index=False)
    print(f"\n✅ 逐分数据提取完成！生成{len(point_df)}个逐分样本，保存至{POINT_LEVEL_DATA_PATH}")
    return point_df

# ===================== 第三步：计算动量特征（核心目标） =====================
def extract_momentum_features(point_df):
    momentum_df = []
    total_matches = point_df["match_unique_id"].nunique()
    current_match = 0
    
    for match_id, match_points in point_df.groupby("match_unique_id"):
        current_match += 1
        if current_match % 50 == 0 or current_match == total_matches:
            print(f"🔄 正在计算第{current_match}/{total_matches}场比赛的动量特征")
        
        match_points = match_points.reset_index(drop=True)
        n_points = len(match_points)
        
        # 1. 累计得分比
        match_points["p1_total"] = (match_points["point_winner"] == "server1").cumsum()
        match_points["total_points"] = range(1, n_points+1)
        match_points["score_ratio"] = match_points["p1_total"] / match_points["total_points"]
        
        # 2. 近3分连续得分
        match_points["consecutive_score"] = 0
        win_binary = (match_points["point_winner"] == "server1").astype(int)
        for i in range(3, n_points):
            last_3 = win_binary.iloc[i-3:i].values
            current = win_binary.iloc[i]
            count = sum(1 for val in reversed(last_3) if val == current)
            match_points.loc[i, "consecutive_score"] = count if current == 1 else -count
        
        # 3. 近5分净胜分
        rolling_5 = win_binary.rolling(window=5, min_periods=1).sum()
        rolling_total = win_binary.rolling(window=5, min_periods=1).count()
        match_points["last5_net_score"] = rolling_5 - (rolling_total - rolling_5)
        
        # 4. 关键分得分率
        match_points["is_key_point"] = (abs(match_points["game_score_diff"]) <= 2).astype(int)
        match_points["key_p1_win"] = ((match_points["is_key_point"] == 1) & (match_points["point_winner"] == "server1")).cumsum()
        match_points["key_total"] = match_points["is_key_point"].cumsum()
        mask = match_points["key_total"] > 0
        match_points.loc[mask, "key_point_win_rate"] = match_points.loc[mask, "key_p1_win"] / match_points.loc[mask, "key_total"]
        match_points["key_point_win_rate"] = match_points["key_point_win_rate"].ffill().fillna(0)
        
        # 删除临时列
        match_points = match_points.drop(columns=["p1_total", "total_points", "is_key_point", "key_p1_win", "key_total"])
        momentum_df.append(match_points)
    
    final_df = pd.concat(momentum_df, ignore_index=True)
    # 特征归一化（为LSTM做准备）
    feature_cols = ["is_server1_serve", "game_score_diff", "set_score_diff", "score_ratio", "consecutive_score", "last5_net_score", "key_point_win_rate"]
    final_df[feature_cols] = scaler.fit_transform(final_df[feature_cols])
    
    print(f"\n🎉 动量特征计算完成！共{len(final_df)}个带特征的逐分样本")
    return final_df, feature_cols

# ===================== 第四步：生成LSTM样本（可选，完成整个流程） =====================
def generate_lstm_samples(final_df, feature_cols):
    X_list = []
    y_list = []
    for match_id, match_points in final_df.groupby("match_unique_id"):
        n = len(match_points)
        if n < WINDOW_SIZE + 1:
            continue
        feats = match_points[feature_cols].values
        labels = match_points["label"].values
        for i in range(WINDOW_SIZE, n):
            X_list.append(feats[i-WINDOW_SIZE:i, :])
            y_list.append(labels[i])
    
    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.float32).unsqueeze(1)
    X_train, X_test = X[:int(0.8*len(X))], X[int(0.8*len(X)):]
    y_train, y_test = y[:int(0.8*len(y))], y[int(0.8*len(y)):]
    
    torch.save({"X": X_train, "y": y_train}, TRAIN_DATA_PATH)
    torch.save({"X": X_test, "y": y_test}, TEST_DATA_PATH)
    print(f"\n✅ LSTM样本生成完成！训练集{len(X_train)}条，测试集{len(X_test)}条")
    return X_train, y_train, X_test, y_test

# ===================== 主函数：直接运行后续步骤 =====================
if __name__ == "__main__":
    try:
        print("="*60)
        print("🚀 基于筛选文件，继续执行逐分提取+动量特征计算")
        print("="*60)
        
        # 1. 读取已有的筛选文件
        print("\n1/4 读取筛选后的比赛数据...")
        filtered_df = pd.read_csv(FILTERED_DATA_PATH)
        print(f"✅ 成功读取{len(filtered_df)}场比赛数据")
        
        # 2. 提取逐分数据（第二步）
        print("\n2/4 提取逐分序列...")
        point_df = extract_point_sequence(filtered_df)
        
        # 3. 计算动量特征（第三步，你的核心目标）
        print("\n3/4 计算动量特征（连续得分、净胜分、得分率）...")
        final_df, feature_cols = extract_momentum_features(point_df)
        
        # 4. 生成LSTM样本（可选）
        print("\n4/4 生成LSTM训练样本...")
        X_train, y_train, X_test, y_test = generate_lstm_samples(final_df, feature_cols)
        
        print("\n" + "="*60)
        print("✅ 全流程完成！已生成动量特征和LSTM样本")
        print("="*60)
    except Exception as e:
        print(f"\n❌ 错误：{str(e)}")
        print("💡 若逐分提取慢，耐心等待；若卡壳，检查pbp列是否为S/R序列")