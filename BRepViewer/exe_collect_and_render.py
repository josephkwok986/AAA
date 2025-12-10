#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
python  exe_collect_and_render.py
'''

import os
import subprocess

'''
# 这里放你的 CSV 文件名数组（仅文件名或带相对路径，视情况而定）
names = [
    #"tabicl-sample-0153ea63b4f8913ab75e.csv",
    "tabicl-sample-1093646595b95f2ce077.csv", #需要
    #"tabicl-sample-189f7efdebbe83dc7b06.csv",
    #"tabicl-sample-1d8ff040a0595e29e38e.csv",
    #"tabicl-sample-219db2c0855f36f9818b.csv",
    #"tabicl-sample-4ae0ecaae251719f8571.csv",
    #"tabicl-sample-4c4fd97bc858d01174eb.csv",
    ##"tabicl-sample-5b5fda8d0138ff6ff019.csv",
    "tabicl-sample-5f215bf5dc6dfe1faa70.csv", #需要
    #"tabicl-sample-7aaaa1feeedd61cfd215.csv",
    #"tabicl-sample-7ef52f624ea78018c875.csv",
    #"tabicl-sample-907f7b8c477bda7b8f90.csv",
    "tabicl-sample-e14a8557bf21fec56312.csv",
    "tabicl-sample-e99483d8977c4205bbc5.csv",
    "tabicl-sample-e9f61f21cad1a6284ab6.csv",
    "tabicl-sample-ead1c9f280c66cf41a8d.csv"
]
'''

# 这里放你的 CSV 文件名数组（仅文件名或带相对路径，视情况而定）
names = [
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/107668_cf76b132_2.csv",
    ##"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/114349_2774708d_1.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/118625_5df34839_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/121696_880ffafc_1.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/122579_2663ded3_7.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/123091_2ebff124_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/127285_5b74c007_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/127460_0dbc2c47_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/130897_ea58b48e_5.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/132997_16f95918_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/136331_a6aa2754_10.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/136331_a6aa2754_7.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/136331_a6aa2754_8.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/138756_a39897f4_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/139436_d56e6ccc_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/141956_16ac8fc2_17.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/146135_0ca63e9c_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/21601_360ce1c7_6.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/22537_c6fcdc16_5.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/22537_c6fcdc16_13.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/23364_73dd9d4d_22.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/23900_065c2c79_2.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/28908_ecdb7553_1.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/30903_9ea40f60_1.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/39850_b2aa4f1e_14.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/39792_60786b6c_6.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/41032_ed481084_9.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/41685_df8ac866_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/43628_a95b7e66_21.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/43628_a95b7e66_19.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/47683_3a8d2dba_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/54273_21c2b38f_21.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/54177_2b99e039_14.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/54858_18363a13_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/67364_6096e91a_4.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/69139_450e1e08_0.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/85195_c6ef0067_2.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/89816_cef36e57_16.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/90917_371878b8_3.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/95527_86ef6e61_9.csv",
    #"/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted/95528_33aa06e6_2.csv"
]
#BASE_INPUT_DIR = "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict"
BASE_INPUT_DIR = "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/tabicl_predict_converted"
CSV_ROOT = "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/processed/embeddings_brepnet_csv_step_1"
STEP_ROOT = "/workspace/Gjj Local/data/fusion-360-gallery-dataset-s2.0.0/breps/step"
TARGET_DIR = "/workspace/Gjj Local/data/1"
RENDER_SCRIPT = "/workspace/Gjj Doc/Code/BRepPFNs/BRepViewer/render_step_multi_views.py"
RENDER_OUT_DIR = "./multi_views"
BACKEND = "pyrender"

def resolve_input_csv(name: str) -> str:
    # 如果是绝对路径，直接返回
    if os.path.isabs(name):
        return name
    # 否则仍然按原逻辑，相对 BASE_INPUT_DIR
    return os.path.join(BASE_INPUT_DIR, name)


def main():
    for name in names:
        input_csv = resolve_input_csv(name)

        cmd = [
            "python", "collect_and_render.py",
            "--input-csv", input_csv,
            "--csv-root", CSV_ROOT,
            "--step-root", STEP_ROOT,
            "--target-dir", TARGET_DIR,
            "--render-script", RENDER_SCRIPT,
            "--render-out-dir", RENDER_OUT_DIR,
            "--backend", BACKEND,
        ]

        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
