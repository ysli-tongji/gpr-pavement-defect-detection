# Third-party source

| Component | Version | License |
| --- | --- | --- |
| Ultralytics (YOLOv8s) | [v8.3.40](https://github.com/ultralytics/ultralytics/tree/dbdb451512ad4b3c636e6d61ad7af31e07301ece) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/dbdb451512ad4b3c636e6d61ad7af31e07301ece/LICENSE) |
| Torchvision (Faster R-CNN) | [v0.22.1](https://github.com/pytorch/vision/tree/59a3e1f9f78cfe44cb989877cc6f4ea77c8a75ca) | [BSD-3-Clause](https://github.com/pytorch/vision/blob/59a3e1f9f78cfe44cb989877cc6f4ea77c8a75ca/LICENSE) |

The submodules pin the upstream source and retain its license and copyright notices. To retrieve the sources, run `git submodule update --init`. The training and prediction commands import the version-pinned packages in `requirements-models.txt`. The submodules do not supply checkpoints.
