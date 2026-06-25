import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_squared_error
import math
import warnings
warnings.filterwarnings("ignore")

# 读取主资金数据集
df_raw = pd.read_csv("user_balance_table.csv")
df_raw["report_date"] = pd.to_datetime(df_raw["report_date"], format="%Y%m%d")

# 按日期聚合每日总申赎，修复agg元组语法
daily = df_raw.groupby("report_date").agg(
    purchase=("total_purchase_amt", "sum"),
    redeem=("total_redeem_amt", "sum")
).reset_index()

# 划分训练集
train = daily[daily["report_date"] < "2014-09-01"].copy()
df_p = train.rename(columns={"report_date":"ds","purchase":"y"})
df_r = train.rename(columns={"report_date":"ds","redeem":"y"})

# 平滑型Prophet模型，抑制极端预测值
model_p = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=False,
    changepoint_prior_scale=0.01,
    seasonality_prior_scale=10
)
model_p.fit(df_p)
model_r = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=False,
    changepoint_prior_scale=0.01,
    seasonality_prior_scale=10
)
model_r.fit(df_r)

# 生成9月30天预测窗口
future = model_p.make_future_dataframe(periods=30, freq="D")
pred_30 = future.tail(30).reset_index(drop=True)
forecast_p = model_p.predict(pred_30)
forecast_r = model_r.predict(pred_30)

# 基础预测结果格式化
pred_dates = pred_30["ds"].dt.strftime("%Y%m%d")
pred_purchase = np.maximum(forecast_p["yhat"].round(0).astype(np.int64), 0)
pred_redeem = np.maximum(forecast_r["yhat"].round(0).astype(np.int64), 0)

# 8月同星期均值加权校正
aug_data = daily[(daily["report_date"] >= "2014-08-01") & (daily["report_date"] < "2014-09-01")]
aug_data["weekday"] = aug_data["report_date"].dt.weekday
week_avg = aug_data.groupby("weekday")[["purchase", "redeem"]].mean()
pred_30["weekday"] = pred_30["ds"].dt.weekday

for idx, w in enumerate(pred_30["weekday"]):
    pred_purchase[idx] = int(0.7 * pred_purchase[idx] + 0.3 * week_avg.loc[w, "purchase"])
    pred_redeem[idx] = int(0.7 * pred_redeem[idx] + 0.3 * week_avg.loc[w, "redeem"])

# 兜底防止金额负数
pred_purchase = np.clip(pred_purchase, 0, None)
pred_redeem = np.clip(pred_redeem, 0, None)

# ========== 修复字典语法错误，完整键值对 ==========
submit_df = pd.DataFrame({
    "report_date": pred_dates,
    "purchase": pred_purchase,
    "redeem": pred_redeem
})

# 输出赛题标准无表头CSV文件
submit_df.to_csv("tc_comp_predict_table.csv", index=False, header=False, encoding="utf-8", lineterminator="\n")

# 离线验证集RMSE计算打印
val_ds = aug_data[["report_date"]].rename(columns={"report_date":"ds"})
val_p_pred = model_p.predict(val_ds)["yhat"].round()
val_r_pred = model_r.predict(val_ds)["yhat"]
rmse_p = math.sqrt(mean_squared_error(aug_data["purchase"], val_p_pred))
rmse_r = math.sqrt(mean_squared_error(aug_data["redeem"], val_r_pred))
print(f"本地验证集 申购RMSE:{rmse_p:.0f}，赎回RMSE:{rmse_r:.0f}")
print("tc_comp_predict_table.csv 生成完成")
