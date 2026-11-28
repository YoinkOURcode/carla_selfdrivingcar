# Final retrain on the corrected labels from the 1280 fine tuned checkpoint
import sys
from ultralytics import YOLO
S = sys.argv[1]
YOLO(S + '/ft1280.pt').train(data=S + '/fix/r2_val.yaml', epochs=20, time=100 / 60, project=S, name='fixrun', exist_ok=False, imgsz=1280, batch=4, device='mps', workers=2, cache=False, seed=3001, deterministic=True, optimizer='AdamW', lr0=0.0005, warmup_epochs=1.0, patience=5, amp=True, plots=False, save=True, save_period=1, val=True, rect=False, cos_lr=True, close_mosaic=0, hsv_h=0, hsv_s=0, hsv_v=0.1, bgr=0, degrees=0, translate=0.02, scale=0.1, shear=0, perspective=0, flipud=0, fliplr=0, mosaic=0, mixup=0, cutmix=0, copy_paste=0)
