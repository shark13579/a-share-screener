"""A股底部蓄势筛选器 V2.3
实时行情：新浪财经；历史日K线：腾讯财经。
仅用于量价研究与候选股初筛，不构成投资建议或主力资金识别结论。
"""

from datetime import datetime, timedelta
import time

import akshare as ak
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="A股底部蓄势筛选器 V2.3", page_icon="📈", layout="wide")

st.title("📈 A股底部蓄势筛选器 · V2.3")
st.caption("沪深A股｜底部区间、均线收敛、量能变化与趋势过滤｜适合1—3个月研究周期")
st.warning("本工具只根据公开行情数据生成研究线索，不能确认真实主力建仓，也不预测收益。请勿仅凭评分买卖。")

with st.sidebar:
    st.header("筛选参数")
    min_amount = st.number_input("最低成交额（亿元）", min_value=0.1, max_value=100.0, value=1.0, step=0.5)
    max_candidates = st.slider("最多分析股票数", min_value=20, max_value=150, value=60, step=10)
    max_price = st.number_input("最高股价（元，0=不限）", min_value=0.0, value=0.0, step=1.0)
    min_score = st.slider("最低综合评分", min_value=30, max_value=90, value=60, step=5)
    exclude_st = st.checkbox("排除ST及名称异常股票", value=True)
    run = st.button("开始扫描沪深A股", type="primary", use_container_width=True)
    st.divider()
    st.caption("实时行情：新浪财经；历史日K线：腾讯财经。公开接口可能限流、变更或暂时不可用。")

st.info("研究资金参考：5万—10万元。程序不自动下单；仓位、止损和交易决策由使用者独立判断。")


def to_num(series):
    return pd.to_numeric(series, errors="coerce")


@st.cache_data(ttl=300, show_spinner=False)
def get_spot():
    """新浪财经批量实时行情（stock_zh_a_spot_sina）；缓存5分钟，避免短时间重复请求。"""
    df = ak.stock_zh_a_spot_sina()
    if df is None or df.empty:
        raise RuntimeError("新浪实时行情返回空数据，请稍后再试。")

    required = ["代码", "名称", "最新价", "成交额"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(f"新浪实时行情缺少必要字段：{', '.join(missing)}")

    df = df.copy()
    # 新浪代码带 sh/sz 前缀，统一为六位数字代码。
    df["代码"] = (
        df["代码"].astype(str).str.strip()
        .str.replace(r"^(sh|sz|bj)", "", regex=True, case=False)
        .str.replace(r"\.0$", "", regex=True).str.zfill(6)
    )
    df["名称"] = df["名称"].astype(str)
    for col in ["最新价", "涨跌幅", "成交额", "换手率"]:
        if col in df.columns:
            df[col] = to_num(df[col])
    # 仅保留沪深A股常见代码段，不把北交所混入本工具范围。
    df = df[df["代码"].str.startswith(("600", "601", "603", "605", "688", "000", "001", "002", "003", "300", "301"))]
    return df


@st.cache_data(ttl=21600, show_spinner=False)
def get_history(code, start_date, end_date):
    """腾讯财经前复权日K线；统一转换为评分模块使用的中文字段。"""
    if code.startswith(("600", "601", "603", "605", "688")):
        tx_symbol = "sh" + code
    elif code.startswith(("000", "001", "002", "003", "300", "301")):
        tx_symbol = "sz" + code
    else:
        raise RuntimeError(f"暂不支持的沪深股票代码：{code}")

    h = ak.stock_zh_a_hist_tx(
        symbol=tx_symbol,
        start_date=start_date,
        end_date=end_date,
        adjust="qfq",
    )
    if h is None or h.empty:
        return pd.DataFrame()

    rename = {
        "date": "日期", "open": "开盘", "close": "收盘",
        "high": "最高", "low": "最低", "volume": "成交量",
        "amount": "历史成交额", "turnover": "历史换手率",
    }
    h = h.rename(columns=rename).copy()
    required = ["日期", "收盘", "最高", "最低", "成交量"]
    missing = [col for col in required if col not in h.columns]
    if missing:
        raise RuntimeError(f"腾讯历史行情 {code} 缺少必要字段：{', '.join(missing)}")
    for col in ["开盘", "收盘", "最高", "最低", "成交量", "历史成交额", "历史换手率"]:
        if col in h.columns:
            h[col] = to_num(h[col])
    h["日期"] = pd.to_datetime(h["日期"], errors="coerce")
    h = h.dropna(subset=["日期", "收盘", "成交量"]).sort_values("日期").reset_index(drop=True)
    return h


def score_one(hist):
    # 需要至少60根有效日K线；不足时不参与评分。
    if hist is None or len(hist) < 60:
        return None

    close = hist["收盘"].astype(float)
    volume = hist["成交量"].astype(float)
    high = hist["最高"].astype(float)
    low = hist["最低"].astype(float)
    ma5, ma10, ma20 = (close.rolling(n, min_periods=n).mean() for n in (5, 10, 20))

    last = float(close.iloc[-1])
    ma5_last, ma10_last, ma20_last = float(ma5.iloc[-1]), float(ma10.iloc[-1]), float(ma20.iloc[-1])
    if not all(np.isfinite(x) and x > 0 for x in (last, ma5_last, ma10_last, ma20_last)):
        return None

    low60, high60 = float(low.tail(60).min()), float(high.tail(60).max())
    low20, high20 = float(low.tail(20).min()), float(high.tail(20).max())
    vol20 = float(volume.tail(20).mean())
    vol5 = float(volume.tail(5).mean())
    vol_ratio = vol5 / vol20 if vol20 > 0 else np.nan
    ret20 = (last / float(close.iloc[-21]) - 1) * 100 if len(close) >= 21 and close.iloc[-21] > 0 else np.nan
    ret60 = (last / float(close.iloc[-60]) - 1) * 100 if close.iloc[-60] > 0 else np.nan
    near_low = (last / low60 - 1) * 100 if low60 > 0 else np.nan
    range_pos = (last - low60) / (high60 - low60) if high60 > low60 else 0.5
    ma_spread = (max(ma5_last, ma10_last, ma20_last) / min(ma5_last, ma10_last, ma20_last) - 1) * 100
    ma20_prev = float(ma20.iloc[-6]) if pd.notna(ma20.iloc[-6]) else np.nan
    ma20_slope = (ma20_last / ma20_prev - 1) * 100 if np.isfinite(ma20_prev) and ma20_prev > 0 else np.nan

    score, reasons, risks = 0, [], []
    if range_pos <= 0.45:
        score += 20; reasons.append("处于60日区间偏低位置")
    elif range_pos <= 0.60:
        score += 12; reasons.append("处于60日区间中低位置")
    else:
        risks.append("股价处于60日区间偏高位置")

    if ma_spread <= 3:
        score += 15; reasons.append("5/10/20日均线收敛")
    elif ma_spread <= 5:
        score += 9; reasons.append("短中期均线距离较近")

    if np.isfinite(vol_ratio):
        if 1.15 <= vol_ratio <= 2.5:
            score += 15; reasons.append("近5日均量温和放大")
        elif 0.85 <= vol_ratio < 1.15:
            score += 8; reasons.append("成交量相对平稳")
        elif vol_ratio > 3:
            risks.append("近期成交量明显放大，需核查是否短线过热")

    if last > ma20_last:
        score += 12; reasons.append("收盘价站上20日均线")
    else:
        risks.append("收盘价仍在20日均线下方")

    if np.isfinite(ma20_slope) and ma20_slope > 0:
        score += 10; reasons.append("20日均线向上")
    elif np.isfinite(ma20_slope):
        risks.append("20日均线尚未向上")

    if np.isfinite(ret20):
        if -3 <= ret20 <= 12:
            score += 10; reasons.append("近20日涨幅未明显过热")
        elif ret20 > 20:
            score -= 10; risks.append("近20日涨幅较大，注意追高风险")

    if np.isfinite(ret60) and ret60 > -15:
        score += 8; reasons.append("近60日跌幅相对可控")
    elif np.isfinite(ret60):
        risks.append("近60日跌幅较大，需确认下跌趋势是否结束")

    if np.isfinite(near_low) and near_low <= 15:
        score += 10; reasons.append("距离60日低点不远")

    if np.isfinite(vol_ratio) and np.isfinite(ret20) and vol_ratio > 3 and ret20 > 12:
        score -= 10
        risks.append("放量上涨较急，短线过热风险增加")

    score = int(max(0, min(100, score)))
    return {
        "评分": score,
        "信号等级": "重点观察" if score >= 75 else ("观察" if score >= 60 else "暂不优先"),
        "最新收盘": round(last, 2),
        "距60日低点%": round(near_low, 1) if np.isfinite(near_low) else None,
        "60日区间位置%": round(range_pos * 100, 1),
        "近20日涨幅%": round(ret20, 1) if np.isfinite(ret20) else None,
        "近60日涨幅%": round(ret60, 1) if np.isfinite(ret60) else None,
        "5日/20日均量比": round(vol_ratio, 2) if np.isfinite(vol_ratio) else None,
        "均线收敛度%": round(ma_spread, 2),
        "20日线斜率%": round(ma20_slope, 2) if np.isfinite(ma20_slope) else None,
        "参考观察区间": f"{low20:.2f}—{high20:.2f}",
        "筛选理由": "；".join(reasons) if reasons else "符合特征较少",
        "风险提示": "；".join(risks) if risks else "未触发本模型主要风险提示",
    }


if run:
    progress = st.progress(0, text="正在通过新浪财经获取沪深A股实时行情…")
    status = st.empty()
    try:
        spot = get_spot()
        spot = spot[(spot["成交额"] >= min_amount * 1e8) & (spot["最新价"] > 0)].copy()
        if exclude_st:
            spot = spot[~spot["名称"].str.contains(r"ST|退|\*", case=False, na=False)]
        if max_price > 0:
            spot = spot[spot["最新价"] <= max_price]
        spot = spot.sort_values("成交额", ascending=False).head(max_candidates)
        total = len(spot)

        if total == 0:
            progress.empty()
            st.warning("当前参数下没有符合条件的候选股。请适当降低最低成交额、提高最高股价限制或调整其他筛选条件。")
        else:
            start_date = (datetime.now() - timedelta(days=180)).strftime("%Y%m%d")
            end_date = datetime.now().strftime("%Y%m%d")
            results, errors, skipped = [], [], 0
            for i, (_, stock) in enumerate(spot.iterrows(), start=1):
                code, name = stock["代码"], stock["名称"]
                status.write(f"正在通过腾讯财经获取日K线：{code} {name}（{i}/{total}）")
                try:
                    hist = get_history(code, start_date, end_date)
                    metrics = score_one(hist)
                    if metrics is None:
                        skipped += 1
                    else:
                        item = {
                            "代码": code,
                            "名称": name,
                            "行情最新价": round(float(stock["最新价"]), 2),
                            "当日涨跌幅%": round(float(stock["涨跌幅"]), 2) if pd.notna(stock.get("涨跌幅")) else None,
                            "成交额(亿元)": round(float(stock["成交额"]) / 1e8, 2),
                        }
                        if pd.notna(stock.get("换手率")):
                            item["当日换手率%"] = round(float(stock["换手率"]), 2)
                        item.update(metrics)
                        results.append(item)
                except Exception as exc:
                    message = str(exc)
                    errors.append(f"{code} {name}: {message[:180]}")
                    # 网络断开、限流或服务端拒绝时立即停止，避免继续请求加重限流。
                    lower_message = message.lower()
                    stop_markers = (
                        "remote end closed", "connection reset", "connection aborted",
                        "too many requests", "429", "限流", "访问频率", "服务器断开",
                    )
                    if any(marker in lower_message for marker in stop_markers):
                        raise RuntimeError(
                            f"腾讯历史行情接口疑似限流或连接中断，已停止后续请求，避免加重限流。详情：{message[:220]}"
                        ) from exc
                progress.progress(i / total, text=f"已完成 {i}/{total}")
                # 腾讯日K线请求间隔设为1.2秒，尽量降低触发频率限制的概率。
                if i < total:
                    time.sleep(1.2)

            if not results:
                st.error("没有获得可用分析结果。请检查新浪实时行情和腾讯历史日K线接口是否可访问。")
            else:
                output = pd.DataFrame(results).sort_values(["评分", "成交额(亿元)"], ascending=[False, False])
                priority = output[output["评分"] >= min_score]
                st.success(f"扫描结束：候选 {total} 只；成功分析 {len(output)} 只；历史数据不足跳过 {skipped} 只；接口异常 {len(errors)} 只；达到评分门槛 {len(priority)} 只。")
                st.subheader("优先观察名单")
                if priority.empty:
                    st.info("本次没有股票达到最低评分门槛。可以查看全部结果，但不建议为了凑数量而降低标准。")
                else:
                    st.dataframe(priority, use_container_width=True, hide_index=True)
                with st.expander("查看全部分析结果"):
                    st.dataframe(output, use_container_width=True, hide_index=True)
                st.download_button(
                    "下载完整CSV结果",
                    output.to_csv(index=False, encoding="utf-8-sig"),
                    file_name=f"A股底部蓄势筛选_V2_{datetime.now():%Y%m%d_%H%M}.csv",
                    mime="text/csv",
                )
                if errors:
                    with st.expander(f"查看接口异常详情（{len(errors)}条）"):
                        st.text("\n".join(errors[:50]))
                st.caption("观察区间是近20个交易日高低点，不是买入价或止损价。请进一步核验公司公告、财务状况、行业景气、停复牌及流动性。")
    except Exception as exc:
        progress.empty()
        st.error(f"新浪实时行情或腾讯历史日K线获取失败：{exc}")
        st.info("本版本不再调用东方财富行情接口。请稍后重试；若持续失败，请检查AkShare版本及新浪/腾讯接口状态。")
else:
    st.subheader("V2.3筛选逻辑")
    st.markdown(
        """
        - **低位区间（20分）**：观察股价在近60个交易日高低区间的位置。
        - **均线收敛（15分）**：观察5/10/20日均线是否靠拢。
        - **温和放量（15分）**：比较近5日与近20日平均成交量。
        - **站上20日线（12分）**：观察短期趋势是否改善。
        - **20日线方向（10分）**：观察均线是否转为向上。
        - **近20日涨幅（10分）**：避免明显过热的标的。
        - **近60日趋势（8分）**：降低持续大幅下跌标的的优先级。
        - **距离60日低点（10分）**：寻找仍处于相对低位的股票。

        **扫描范围说明：** 先按成交额筛选，再分析成交额靠前的指定数量股票，以减少逐只请求造成的超时；不是一次性对全部沪深A股逐只计算历史指标。
        """
    )
    st.caption("版本说明：V2.3使用新浪批量实时行情和腾讯历史日K线；实时行情缓存5分钟、历史数据缓存6小时、默认分析60只，并在疑似连接中断时停止后续请求。")
