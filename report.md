This report is just a sketch where I logged what I did.

Create a new python venv:

```ps
python -m venv sam2long_env
.\sam2long_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install packages, make sure to install CUDA-enabled pytorch (hence the extra flag):

```ps
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[notebooks]"
pip install -r sav_dataset\requirements.txt
```

Verify CUDA Pytorch:

````ps
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

The script for downloading the checkpoints is missing from the original SAM2Long repo. This could be acquired from the original SAM2 repo, or the checkpoints can be downloaded manually.

To download the checkpoints, run:

```ps
mkdir checkpoints -Force
curl -L https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o checkpoints/sam2.1_hiera_tiny.pt
curl -L https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -o checkpoints/sam2.1_hiera_small.pt
curl -L https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt -o checkpoints/sam2.1_hiera_base_plus.pt
curl -L https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -o checkpoints/sam2.1_hiera_large.pt
````

Download evaluation dataset from https://ai.meta.com/datasets/segment-anything-video-downloads/. Look for sav_val.tar and sav_test.tar

```ps
mkdir D:\sav_data -Force
curl -L "https://scontent.xx.fbcdn.net/m1/v/t6/AQP5u-t5xNneHgOgRrghaCO5hChZk2qQgCV49H7eoZjMEglEmbrUGchMTvnuGGbL2PmEmXW91rd8BN2HpMOwNdhEvS5ynMgXDAM.tar?_nc_gid&ccb=10-5&oh=00_AQXiT91951N9fU7BThzcdkt_7MzLD8OTWcqRutP1LpkAyQ&oe=6B3B1972&_nc_sid=7b5a27" -o D:\sav_data\sav_val.tar
curl -L "https://scontent.xx.fbcdn.net/m1/v/t6/AQP4RNec78L1CP8wGR929Nqn1nfQUPT6bYFpIIWNkmGkEqLChUT4m7e8udyO3qkTwF_D2Z4cejBK9Djby4UmTGDMSQ5P23AuUrJI.tar?_nc_gid&ccb=10-5&oh=00_AQXyfeCX9QexyTtajysCZv9jtkTOLfqkjZLzoZtyW4RvQw&oe=6B3B1A36&_nc_sid=7b5a27" -o D:\sav_data\sav_test.tar

tar -xf D:\sav_data\sav_val.tar -C D:\sav_data
tar -xf D:\sav_data\sav_test.tar -C D:\sav_data
```

Run SA-V validation:

```ps
python .\tools\vos_inference.py `
  --sam2_cfg configs/sam2.1/sam2.1_hiera_t.yaml `
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_tiny.pt `
  --base_video_dir D:\sav_data\sav_val\JPEGImages_24fps `
  --input_mask_dir D:\sav_data\sav_val\Annotations_6fps `
  --video_list_file D:\sav_data\sav_val\sav_val.txt `
  --per_obj_png_file `
  --output_mask_dir D:\sav_outputs\sav_val_tiny_sam2long `
  --num_pathway 3 `
  --iou_thre 0.1 `
  --uncertainty 2
```

I noticed that the "propagate in video" stage took multiple seconds in a raw. Checked nvidia-smi and realized that the VRAM was full while GPU-utilization was low.
This was because the raw video frames were loaded into my 8GB VRAM not leaving enough space for the LLM, so it had to page it from cpu. Therefore, I intreduced a flag to keep the frames offloaded to cpu.
To cite the original code: "turning on this option saves the GPU memory with only a very small overhead".
An evaluation with this flag proceeded much quicker for a couple of videos. However, after some time, VRAM filled up again. Therefore, I employed yet another flag to keep the memory state also offloaded to cpu. This might have been the intention of the author since there was a line hardcoding inference_state["offload_state_to_cpu"] to be True (which on its own is not enough).

```ps
python .\tools\vos_inference.py `
  --sam2_cfg configs/sam2.1/sam2.1_hiera_t.yaml `
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_tiny.pt `
  --base_video_dir D:\sav_data\sav_val\JPEGImages_24fps `
  --input_mask_dir D:\sav_data\sav_val\Annotations_6fps `
  --video_list_file D:\sav_data\sav_val\sav_val.txt `
  --per_obj_png_file `
  --output_mask_dir D:\sav_outputs\sav_val_tiny_sam2long_p3_iou03 `
  --num_pathway 3 `
  --iou_thre 0.3 `
  --uncertainty 2 `
  --offload_video_to_cpu `
  --offload_state_to_cpu
```

This resulted in a much higher GPU utilization and lower VRAM usage.

Once it finished, evaluated the results on the full SA-V validation set:

```ps
python .\sav_dataset\sav_evaluator.py `
  --gt_root D:\sav_data\sav_val\Annotations_6fps `
  --pred_root D:\sav_outputs\sav_val_tiny_sam2long `
  --strict
```

This reported the following

```ps
Summary:
Global score: J&F: 78.2 J: 74.5 F: 81.9
Time taken: 765.21s
```

Next I changed the baseline SAM2 so that it also offloads the video and state to the cpu, and ran it:

```ps
cd ..\SAM2-stock

..\SAM2Long\sam2long_env\Scripts\python.exe -m tools.vos_inference `
  --sam2_cfg configs/sam2.1/sam2.1_hiera_t.yaml `
  --sam2_checkpoint ..\SAM2Long\checkpoints\sam2.1_hiera_tiny.pt `
  --base_video_dir D:\sav_data\sav_val\JPEGImages_24fps `
  --input_mask_dir D:\sav_data\sav_val\Annotations_6fps `
  --video_list_file D:\sav_data\sav_val\sav_val.txt `
  --per_obj_png_file `
  --output_mask_dir D:\sav_outputs\sav_val_tiny_stock_sam2
```

After, I evaluated:

```ps
.\sam2long_env\Scripts\python.exe .\sav_dataset\sav_evaluator.py `
  --gt_root D:\sav_data\sav_val\Annotations_6fps `
  --pred_root D:\sav_outputs\sav_val_tiny_stock_sam2 `
  --strict
```

```ps
Summary:
Global score: J&F: 75.1 J: 71.6 F: 78.6
Time taken: 279.96s
```

To inspect the diffs between sam2 and sam2long, I used:

```ps
git config --global diff.tool vscode
git config --global difftool.vscode.cmd 'code --wait --diff "$LOCAL" "$REMOTE"'
git difftool -y upstream/main -- sam2/sam2_video_predictor.py
git difftool -y upstream/main -- sam2/modeling/sam2_base.py
git difftool -y upstream/main -- sam2/modeling/memory_attention.py
```

Bug:

sam2_base.py:571: prev_idx only adds one index. This is insufficent if we allow more than one anchor frames (in that case, t_pos_and_prevs has more than one values by default). Line 582 and 622 have the same single-anchor assumption bug.

Proposed fix:

```py
prev_idxs = list(selected_cond_outputs.keys())

# ...

anchor_score = torch.ones(num_object, device=device, dtype=torch.bfloat16) * 10
object_frame_score = [anchor_score for _ in selected_cond_outputs]

# ...

object_ptr_score = [anchor_score for _ in ptr_cond_outputs]

```

Bug: Line 624 is off-by-one. Should use `<` instead of `<=` so the oldest element is not skipped.

Lines 577-578 and 626-627 contain redundant fallback: valid_indices only stores indexes to uncond frames. (Was only needed in the original SAM2 code)

Proposed improvements:

1. Instead of measuring predicted IoU values when comparing the 9 outputs of the Pathways to find the top three, calculate IoU of their predicted binary mask values

2. When calculating score j do not add score i unconditionally. Use a contant neutral such as log(0.5) or skip it if object score is 0 (or maybe is <= -uncertainty ?)

Implemented 2 improvements and ran 4 runs on a smaller dataset for ablation:

```ps
python -m tools.vos_inference `
  --sam2_cfg configs/sam2.1/sam2.1_hiera_t.yaml `
  --sam2_checkpoint .\checkpoints\sam2.1_hiera_tiny.pt `
  --base_video_dir D:\sav_data\sav_val\JPEGImages_24fps `
  --input_mask_dir D:\sav_data\sav_val\Annotations_6fps `
  --video_list_file D:\sav_outputs\ablation_videos.txt `
  --per_obj_png_file --num_pathway 3 --iou_thre 0.3 --uncertainty 2 `
  --offload_video_to_cpu --offload_state_to_cpu `
  --output_mask_dir D:\sav_outputs\ablation_control
```

for baseline. Then, ran 3 different configurations:

```ps
--output_mask_dir D:\sav_outputs\ablation_diversity --mask_diversity_iou 0.8
--output_mask_dir D:\sav_outputs\ablation_absence --skip_confident_absence_score
--output_mask_dir D:\sav_outputs\ablation_combined --mask_diversity_iou 0.8 --skip_confident_absence_score
```

Then scored each run:

```ps
python .\sav_dataset\sav_evaluator.py `
  --gt_root D:\sav_data\sav_val\Annotations_6fps `
  --pred_root D:\sav_outputs\ablation_control
```
