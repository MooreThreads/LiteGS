# Tailored training

With `--tailor`, LiteGS uses the training views to decide how many Gaussians to keep.
Run the examples from the repository root. Set `SCENE` to the undistorted COLMAP
scene and `IMAGES` to its image folder (e.g. `images_2` for Bonsai). Tailored
training and evaluation accept registered images with `PINHOLE`, `SIMPLE_PINHOLE`,
`SIMPLE_RADIAL` or `RADIAL` camera records. Training also needs point tracks
(`points3D.bin` or `points3D.txt`) in `sparse/0`.

## Train and evaluate

```bash
python example_train.py -s "$SCENE" -i "$IMAGES" -m runs/model --eval --tailor
python example_metrics.py -s "$SCENE" -i "$IMAGES" -m runs/model --eval --tailor
```

`--eval` reserves test views. The `Coverage finish` line gives the final Gaussian
count and the model is saved to `runs/model/point_cloud/finish/point_cloud.ply`.

If an older install reports a missing scoring operation, rebuild it with
`pip install ./litegs/submodules/gaussian_raster`.

## Try a different model size

To try several sizes, start with the checkpoint example. It saves the Gaussians
and their scores in `teacher.pth` before pruning. Reuse it with `--lambda-scale 4`
for a compact model, or `1` for the default. Only pruning and refinement run again.

```bash
python example_tailored_train.py -s "$SCENE" -i "$IMAGES" -m runs/original --eval --checkpoint_epochs teacher
python example_tailored_train.py --start_checkpoint runs/original/teacher.pth -m runs/compact --lambda-scale 4
```

<details>
<summary>Settings used in the paper</summary>

Train each scene with `--seed 4114`, `--seed 4115` and `--seed 4116` at the
default lambda scale. Give each run its own output directory.

| Dataset | Image folder (`-i`) | `--iterations` | Test views |
| --- | --- | ---: | --- |
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) (all nine scenes) | `images_2` indoors, `images_4` outdoors | 30000 | Every eighth |
| [Tanks & Temples and Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) (Train, Truck, Dr. Johnson, Playroom) | `images` | 30000 | Every eighth |
| Mill 19 (Building, Rubble) and UrbanScene3D (Residence, Sci-Art) | `images_4cg`, quarter resolution | 60000 | Official validation split |
| [Zip-NeRF](https://smerf-3d.github.io/#data) (Alameda, Berlin, London, NYC) | `images_2`, half resolution capped at 1600 px wide | 60000 | Every eighth |

With `--eval`, LiteGS holds out frames 0, 8, 16, … in filename order. For an
official split, put the registered filenames in `train` and `test` lists in
`SCENE/train_test_split.json`. For the aerial scenes, keep the training points
and add the validation poses with empty tracks. Undistort Residence and Sci-Art
before downsampling. Rubble’s public reconstruction differs from the unavailable
original. [Aerial images and COLMAP reconstructions](https://github.com/Linketic/CityGaussian/blob/3c1e93b38712334877ff3cfdf724e4ec7ee3e65b/doc/data_preparation.md#prepare-mill19--urbanscene3d-datasets)

LiteGS trains for whole epochs and scales position learning-rate decay to the
requested iterations. The reference runs used a GH200, Python 3.11, PyTorch
2.5.1, CUDA 12.4 and TorchMetrics 1.9.0. Use the `Testset` scores from
`example_metrics.py`. It measures PSNR, SSIM and VGG LPIPS on float RGB in
[0, 1] with LPIPS normalization off. Average views within each run, then seeds
per scene, then scenes equally within each group (13 standard or 8 large).

LiteGS’s rasterizer includes tile binning from [Speedy-Splat](https://github.com/j-alex-hanson/speedy-splat).

</details>
