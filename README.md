# Kaggle Playground Series: Rainfall Prediction

Playground 系列の降雨量予測コンペ（カテゴリ分類）を再現したリポジトリです。  
Gradient Boosting とディープラーニングを両輪に、特徴量工夫とアンサンブルでスコア改善を目指しました。

- タスク: `RainTomorrow`（0/1）分類、主指標 `Accuracy / ROC-AUC`
- 主要成果: XGBoost ベースの GBDT と Tabular MLP を独立に構築し、Blend で安定化

## ディレクトリ構成

```
kaggle-rain-prediction/
├─ README.md
└─ project/
   ├─ data/                # train/test/sample_submission（手動配置）
   ├─ gbdt_model.ipynb     # XGBoost/LightGBM ベースライン
   ├─ deep_model.ipynb     # PyTorch Tabular MLP
   ├─ ensemble.ipynb       # 推論結果の平均 & しきい値調整
   ├─ deep_model/          # 学習済み重み (.pth) / OOF ログ
   ├─ gbdt_model/          # pickled モデル
   ├─ result/              # 可視化（混同行列・ROC 等）
   └─ submit/              # 提出履歴
```

## セットアップ

1. Kaggle から `train.csv`, `test.csv`, `sample_submission.csv` を `project/data/` に配置
2. `jupyter lab` を起動し、`gbdt_model.ipynb` → `deep_model.ipynb` → `ensemble.ipynb` の順に実行
3. 提出 CSV は `project/submit/` と `project/deep_submit/` に出力されます

## ベースライン

| モデル | 特徴 | メモ |
| --- | --- | --- |
| GBDT (XGBoost) | 欠損補完 + Target Encoding | 主要な気象量（気温/湿度/気圧）を中心に high gain を確認 |
| LightGBM | 勾配・葉展開を高速化 | カテゴリ列 `Location`, `WindGustDir` をカテゴリ指定 |
| Deep Model | Tabular MLP + BatchNorm + Dropout | `.pth` と `.pkl` に加え、`test_probs.npy` で確率を保存 |
| Ensemble | XGB + LGBM + MLP 平均 / 重み最適化 | `ensemble.ipynb` で ROC-AUC 最大化のしきい値探索 |

## データ準備・前処理

- ほぼ全列に欠損が存在するため `median` / `mode` 補完 + `isna` フラグを併用
- 数値列は `StandardScaler`、風向きなどカテゴリ列は Label Encoding
- 日付列から `month`, `season`, `is_weekend` 等の派生特徴を追加
- 極端な降雨量 (`Rainfall > 100`) は `clip(upper=100)` でロバスト化

## 今後の課題

- CatBoost / NGBoost など別系統モデルを追加しブレンド多様性を確保
- MLP で学習率スケジューラや Cosine Annealing を試す
- Optuna による自動ハイパラ探索で CV を底上げ


# kaggle-rainfall-prediction
