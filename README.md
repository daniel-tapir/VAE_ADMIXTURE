Never used GitHub before so no clue if I did this correctly... If not let me know and I can share the code another way!


Model can be called by calling the train file using:

python train.py --model <model> --bed <plink_prefix_path> --out <out_path>
  
where model is ae, dirichlet or logitnormal.


The following packages are required:

numpy

torch

cython

setuptools

tensorboard
