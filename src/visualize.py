"""Visualize sliding M1 OHLC Wasserstein distances using existing libraries."""
import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
from bokeh.io import save, show
from bokeh.layouts import column
from bokeh.models import BoxAnnotation, Div, Range1d
from bokeh.resources import INLINE

from datetime import datetime
from dateutil import tz

from libs.candle_chart import CandleChart, TimeChart
from libs.data_loader import DataLoader,  str2datetime_jst
from libs.wasserstein_state import WassersteinState

ROOT = Path(__file__).resolve().parents[1]

JST = tz.gettz('Asia/Tokyo')


def get_data():
    dir = "./MarketData/axiory/XAUUSD/TICK/"
    file = "XAUUSD_TICK_2026-11-12.csv"
    path = dir + file
    loader = DataLoader('XAUUSD')
    df0 = loader.read_tick_csv(path)
    t1 = datetime(2026,11,12,18,0).astimezone(JST)
    t2 = datetime(2026, 11, 12, 18, 15).astimezone(JST)
    df = df0[(df0['jst'] >= t1) & (df0['jst'] <= t2)]

    t = df['jst']
    jst = [str2datetime_jst(str(s)) for s in df['jst']]
    bid = df['bid'].to_numpy()
    return bid, jst




def main(argv=None):
    bid, jst = get_data()
    chart = TimeChart('XAUUSD', 800, 400, jst)
    chart.scatter(bid)
    save(chart.fig, './chart.html')

if __name__ == "__main__":
    main()
