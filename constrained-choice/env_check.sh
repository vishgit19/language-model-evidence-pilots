#!/usr/bin/env bash
PY=~/anaconda3/envs/deference/bin/python
$PY -c 'import torch,transformers,pandas,numpy;print(torch.__version__,torch.cuda.is_available(),transformers.__version__,pandas.__version__)'
for u in https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip; do
  echo "$u"; curl -sI "$u" | grep -iE '^HTTP|content-length|last-modified'
done
