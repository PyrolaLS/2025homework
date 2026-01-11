import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

# ===================== 1. 基础配置（匹配你的数据路径） =====================
DATA_PATH = "C:/Users/28162/Desktop/大数据原理与系统-期末作业/pbp_matches_atp_main_archive.csv"
FILTERED_DATA_PATH = "filtered_match_data.csv"
POINT_LEVEL_DATA_PATH = "point_level_data.csv"
TRAIN_DATA_PATH = "lstm_train_data.pt"
TEST_DATA_PATH = "lstm_test_data.pt"
WINDOW_SIZE = 5  # 适配逐分序列的窗口长度
scaler = MinMaxScaler(feature_range=(0, 1))

# ===================== 2. 核心微调：date列按空格分隔解析（真实格式） =====================
def load_and_clean_data(data_path):
    df = pd.read_csv(data_path)
    print(f"✅ 原始数据加载完成：共{len(df)}场比赛，{df['tny_name'].nunique()}个赛事")
    
    # 🌟 核心修改：date列按"DD Mmm YY"空格分隔解析（匹配记事本中的真实格式）
    df["date_parsed"] = pd.to_datetime(df["date"], format="%d %b %y")
    df["tourney_year"] = df["date_parsed"].dt.year
    
    # 筛选2018-2023年比赛（无数据则保留全部）
    df_filtered = df[(df["tourney_year"] >= 2018) & (df["tourney_year"] <= 2023)]
    if len(df_filtered) == 0:
        df_filtered = df.copy()
        print(f"⚠️  2018-2023年无数据，保留所有{len(df_filtered)}场比赛")
    else:
        print(f"✅ 2018-2023年筛选后：{len(df_filtered)}场比赛")
    
    # 处理比赛时长异常值
    valid_minutes = df_filtered[df_filtered["wh_minutes"] <= 300]["wh_minutes"]
    if len(valid_minutes) > 0:
        median_minutes = valid_minutes.median()
        df_filtered.loc[df_filtered["wh_minutes"] > 300, "wh_minutes"] = median_minutes
    print(f"✅ 比赛时长异常值处理完成，平均时长：{df_filtered['wh_minutes'].mean():.1f}分钟")
    
    # 构建唯一比赛ID
    df_filtered["match_unique_id"] = (
        df_filtered["pbp_id"].astype(str) + "_" +
        df_filtered["tny_name"].str.replace("-", "").str.replace(" ", "")
    )
    
    df_filtered.to_csv(FILTERED_DATA_PATH, index=False)
    print(f"✅ 筛选后比赛数据已保存至：{FILTERED_DATA_PATH}")
    return df_filtered

# ===================== 3. 其他逻辑完全不变（已适配真实格式） =====================
def extract_point_sequence(df):
    point_data = []
    for _, match in df.iterrows():
        match_id = match["match_unique_id"]
        pbp_str = str(match["pbp"])
        server1 = match["server1"]
        server2 = match["server2"]
        total_minutes = match["wh_minutes"]
        
        # 拆分pbp为盘→局→分（适配你的S/R序列格式）
        sets = pbp_str.split(".") if "." in pbp_str else [pbp_str]
        sets = [s.strip() for s in sets if s.strip()]
        
        current_set = 1
        current_game = 1
        current_server = "server1"  # 初始发球方为server1（网球规则）
        
        for set_idx, set_str in enumerate(sets, 1):
            games = set_str.split(";")
            games = [g.strip() for g in games if g.strip()]
            
            set_p1_games = 0
            set_p2_games = 0
            game_p1_points = 0
            game_p2_points = 0
            
            for game_str in games:
                for point_idx, point_result in enumerate(game_str):
                    # 标记得分方（S=当前发球方得分，R=接发方得分）
                    if current_server == "server1":
                        is_server1_serve = 1
                        if point_result == "S":
                            point_winner = "server1"
                            game_p1_points += 1
                        else:
                            point_winner = "server2"
                            game_p2_points += 1
                    else:
                        is_server1_serve = 0
                        if point_result == "S":
                            point_winner = "server2"
                            game_p2_points += 1
                        else:
                            point_winner = "server1"
                            game_p1_points += 1
                    
                    # 组装逐分数据
                    point_row = {
                        "match_unique_id": match_id,
                        "point_global_idx": len(point_data),
                        "set_num": set_idx,
                        "game_num": current_game,
                        "is_server1_serve": is_server1_serve,
                        "point_result": point_result,
                        "point_winner": point_winner,
                        "game_p1_points": game_p1_points,
                        "game_p2_points": game_p2_points,
                        "game_score_diff": game_p1_points - game_p2_points,
                        "set_p1_games": set_p1_games,
                        "set_p2_games": set_p2_games,
                        "set_score_diff": set_p1_games - set_p2_games,
                        "match_total_minutes": total_minutes
                    }
                    point_data.append(point_row)
                
                # 本局结束，更新局/盘数
                if (game_p1_points >= 4 or game_p2_points >= 4) and abs(game_p1_points - game_p2_points) >= 2:
                    set_p1_games += 1 if game_p1_points > game_p2_points else 0
                    set_p2_games += 1 if game_p2_points > game_p1_points else 0
                    game_p1_points = 0
                    game_p2_points = 0
                    current_game += 1
            
            # 本盘结束，切换发球方
            current_server = "server2" if current_server == "server1" else "server1"
            current_game = 1
    
    # 生成预测标签（下一分是否为server1发球方得分）
    point_df = pd.DataFrame(point_data)
    point_df["label"] = point_df.apply(
        lambda x: 1 if (x["is_server1_serve"] == 1 and x["point_result"] == "S") or 
                      (x["is_server1_serve"] == 0 and x["point_result"] == "R") else 0,
        axis=1
    )
    point_df["label"] = point_df["label"].shift(-1)
    point_df = point_df.dropna(subset=["label"]).reset_index(drop=True)
    
    point_df.to_csv(POINT_LEVEL_DATA_PATH, index=False)
    print(f"\n✅ 逐分数据提取完成：共{len(point_df)}个有效分，覆盖{point_df['match_unique_id'].nunique()}场比赛")
    return point_df

# ===================== 4. 动量特征提取与LSTM样本生成（完全不变） =====================
def extract_momentum_features(point_df):
    momentum_df = []
    # 增加：统计总比赛数，用于打印进度
    total_matches = point_df["match_unique_id"].nunique()
    current_match = 0
    
    for match_id, match_points in point_df.groupby("match_unique_id"):
        current_match += 1
        # 增加：每处理10场比赛打印1次进度（让你看到在推进）
        if current_match % 10 == 0 or current_match == total_matches:
            print(f"🔄 正在处理第{current_match}/{total_matches}场比赛，当前比赛ID：{match_id}")
        
        match_points = match_points.reset_index(drop=True)  # 重置索引（关键）
        n_points = len(match_points)
        
        # 1. 初始化特征列（用向量化赋值，替代逐行赋值）
        match_points["consecutive_score"] = 0
        match_points["last5_net_score"] = 0
        match_points["key_point_win_rate"] = 0.0
        
        # 2. 累计得分比（向量化计算，无循环）
        match_points["p1_total"] = (match_points["point_winner"] == "server1").cumsum()
        match_points["total_points"] = range(1, n_points+1)
        match_points["score_ratio"] = match_points["p1_total"] / match_points["total_points"]
        
        # 3. 近3分连续得分（用滑动窗口+向量化，替代循环）
        if n_points >= 3:
            # 先将得分方转为0/1（0=server2，1=server1）
            win_binary = (match_points["point_winner"] == "server1").astype(int)
            # 滑动窗口找连续相同值的长度
            for i in range(3, n_points):
                last_3 = win_binary.iloc[i-3:i].values
                current_val = win_binary.iloc[i]
                # 统计连续次数（从后往前找）
                count = 0
                for val in reversed(last_3):
                    if val == current_val:
                        count += 1
                    else:
                        break
                match_points.loc[i, "consecutive_score"] = count if current_val == 1 else -count
        
        # 4. 近5分净胜分（向量化滑动窗口，效率极高）
        win_binary = (match_points["point_winner"] == "server1").astype(int)
        # 滑动窗口求和（前5分的server1得分）
        rolling_5_p1 = win_binary.rolling(window=5, min_periods=1).sum()
        # 前5分的总得分 = 窗口长度（1~5）
        rolling_5_total = win_binary.rolling(window=5, min_periods=1).count()
        # 净胜分 = server1得分 - server2得分（server2得分=总得分-server1得分）
        match_points["last5_net_score"] = rolling_5_p1 - (rolling_5_total - rolling_5_p1)
        
        # 5. 关键分得分率（向量化累计统计，替代嵌套循环）
        # 先标记关键分（1=关键分，0=非关键分）
        match_points["is_key_point"] = (abs(match_points["game_score_diff"]) <= 2).astype(int)
        # 累计关键分总数（到当前分的总关键分）
        match_points["key_point_total"] = match_points["is_key_point"].cumsum()
        # 累计server1赢的关键分总数
        match_points["key_point_p1_win"] = (
            (match_points["is_key_point"] == 1) & (match_points["point_winner"] == "server1")
        ).cumsum()
        # 计算得分率（避免除0）
        mask = match_points["key_point_total"] > 0
        match_points.loc[mask, "key_point_win_rate"] = (
            match_points.loc[mask, "key_point_p1_win"] / match_points.loc[mask, "key_point_total"]
        )
        # 非关键分阶段，继承上一分的得分率
        match_points["key_point_win_rate"] = match_points["key_point_win_rate"].ffill().fillna(0)
        
        # 6. 删除临时列，减少内存占用
        match_points = match_points.drop(columns=["p1_total", "total_points", "is_key_point", "key_point_total", "key_point_p1_win"])
        
        momentum_df.append(match_points)
    
    # 后续特征归一化（不变）
    final_df = pd.concat(momentum_df, ignore_index=True)
    feature_cols = [
        "is_server1_serve", "game_score_diff", "set_score_diff",
        "consecutive_score", "last5_net_score", "key_point_win_rate", "score_ratio"
    ]
    final_df[feature_cols] = scaler.fit_transform(final_df[feature_cols])
    
    print(f"\n✅ 动量特征提取完成！共处理{total_matches}场比赛，生成{len(final_df)}个逐分样本")
    return final_df, feature_cols

def generate_lstm_samples(final_df, feature_cols):
    X_list = []
    y_list = []
    for match_id, match_points in final_df.groupby("match_unique_id"):
        n_points = len(match_points)
        if n_points < WINDOW_SIZE + 1:
            continue
        
        match_features = match_points[feature_cols].values
        match_labels = match_points["label"].values
        
        for i in range(WINDOW_SIZE, n_points):
            X = match_features[i - WINDOW_SIZE:i, :]
            y = match_labels[i]
            X_list.append(X)
            y_list.append(y)
    
    if len(X_list) < 100:
        raise ValueError(f"样本量不足（仅{len(X_list)}条），请将WINDOW_SIZE从{WINDOW_SIZE}改为2或3")
    
    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.float32).unsqueeze(1)
    
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    torch.save({"X": X_train, "y": y_train}, TRAIN_DATA_PATH)
    torch.save({"X": X_test, "y": y_test}, TEST_DATA_PATH)
    
    print(f"\n✅ LSTM样本生成完成！")
    print(f"📊 训练集：{len(X_train)}条 | 形状：{X_train.shape}")
    print(f"📊 测试集：{len(X_test)}条 | 形状：{X_test.shape}")
    return X_train, y_train, X_test, y_test

# ===================== 主函数：一键运行 =====================
if __name__ == "__main__":
    try:
        print("="*60)
        print("🎯 网球比赛数据预处理（适配真实CSV格式）")
        print("📌 核心：date列按空格分隔解析（DD Mmm YY）")
        print("="*60)
        
        print("\n1/5 🔍 数据读取与清洗...")
        match_df = load_and_clean_data(DATA_PATH)
        
        print("\n2/5 📝 提取逐分序列...")
        point_df = extract_point_sequence(match_df)
        
        print("\n3/5 ⚡ 计算动量特征...")
        final_df, feature_cols = extract_momentum_features(point_df)
        
        print("\n4/5 🚀 生成LSTM样本...")
        X_train, y_train, X_test, y_test = generate_lstm_samples(final_df, feature_cols)
        
        print("\n" + "="*60)
        print("🎉 预处理全流程100%成功！")
        print("="*60)
    except Exception as e:
        print(f"\n❌ 运行异常：{str(e)}")
        print("💡 快速解决：若样本量不足，将WINDOW_SIZE改为2或3")