import os
import shutil

NIR_SRC = '/ssd4Tb/chenyf/ChangeCLIP/data/cd_data_nir'
OUT = '/ssd4Tb/chenyf/MambaCD/data_nir'

# (mambacd_split, changeclip_split)
SPLITS = [('train', 'train'), ('test', 'val')]


def copy_split(mamba_split, cc_split):
    src_dir = os.path.join(NIR_SRC, cc_split)
    dst_dir = os.path.join(OUT, mamba_split)
    os.makedirs(os.path.join(dst_dir, 'T1'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'T2'), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, 'GT'), exist_ok=True)

    for fn in os.listdir(os.path.join(src_dir, 'A')):
        shutil.copy(os.path.join(src_dir, 'A', fn), os.path.join(dst_dir, 'T1', fn))
        shutil.copy(os.path.join(src_dir, 'B', fn), os.path.join(dst_dir, 'T2', fn))
        stem = os.path.splitext(fn)[0]
        label_fn = f'{stem}_change_mask.png'
        shutil.copy(os.path.join(src_dir, 'label', label_fn), os.path.join(dst_dir, 'GT', fn))

    n = len(os.listdir(os.path.join(dst_dir, 'T1')))
    print(f'{mamba_split}: T1={n} T2={len(os.listdir(os.path.join(dst_dir, "T2")))} GT={len(os.listdir(os.path.join(dst_dir, "GT")))}')


for mamba_split, cc_split in SPLITS:
    copy_split(mamba_split, cc_split)

print('DONE')
