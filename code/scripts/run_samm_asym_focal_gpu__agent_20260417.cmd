@echo off
setlocal

set "PYTHON_EXE=C:\Users\win11\miniconda3\envs\minima\python.exe"
set "BRIDGE_SCRIPT=D:\path2\scripts\run_d_path1_training_gpu_bridge__agent_20260417.py"
set "TARGET_SCRIPT=D:\path1\src\train_samm_event_guided_htnet_asym_focal_noise_v1.py"
set "PREPARED_DIR=C:\Users\win11\Desktop\evet_camera\code\HTNet\path1\prepared\samm_133_three_norm_u_v_os"
set "WHOLE_FLOW_DIR=C:\Users\win11\Desktop\evet_camera\code\HTNet\datasets\STSNet_whole_norm_u_v_os"
set "COMBINED_IMAGES_DIR=C:\Users\win11\Desktop\evet_camera\code\HTNet\datasets\combined_datasets_whole"
set "COMBINED_CSV=C:\Users\win11\Desktop\evet_camera\code\HTNet\combined_3_class2_for_optical_flow.csv"
set "OUTPUT_ROOT=D:\path2\outputs\samm_event_guided_shared_box_surprise_v2_asym_focal_noise_v1_train_gpu"
set "WEIGHTS_ROOT=D:\path2\weights\samm_event_guided_shared_box_surprise_v2_asym_focal_noise_v1_gpu"

"%PYTHON_EXE%" "%BRIDGE_SCRIPT%" "%TARGET_SCRIPT%" -- ^
  --device cuda ^
  --prepared-dir "%PREPARED_DIR%" ^
  --whole-flow-dir "%WHOLE_FLOW_DIR%" ^
  --combined-images-dir "%COMBINED_IMAGES_DIR%" ^
  --combined-csv "%COMBINED_CSV%" ^
  --output-root "%OUTPUT_ROOT%" ^
  --weights-root "%WEIGHTS_ROOT%" ^
  %*

endlocal
