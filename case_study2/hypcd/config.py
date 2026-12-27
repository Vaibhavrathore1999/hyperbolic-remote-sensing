import os
# -----------------
# DATASET ROOTS
# -----------------
DATA_PATH = os.environ.get('DATA_PATH', 'datasets')
cub_root = f'{DATA_PATH}/cub'
car_root = f'{DATA_PATH}/cars'
aircraft_root = f'{DATA_PATH}/fgvc-aircraft-2013b'
cifar_10_root = f'{DATA_PATH}/CIFAR-10' #changed path (07.04.'26)
cifar_100_root = f'{DATA_PATH}/cifar100'
imagenet_root = f'{DATA_PATH}/imagenet'
herbarium_dataroot = f'{DATA_PATH}/herbarium_19'
pets_root = f'{DATA_PATH}/oxford_pets'
aid_root = os.environ.get('AID_ROOT', f'{DATA_PATH}/AID')
nwpu_root = f'{DATA_PATH}/NWPU-RESISC45'
rssdivcs_root = f'{DATA_PATH}/RSSDIVCS'

# OSR Split dir
osr_split_dir = 'data/ssb_splits'

# -----------------
# OTHER PATHS
# -----------------
dino_pretrain_path = f'{DATA_PATH}/PRETRAINED_PATH/dino_vitbase16_pretrain.pth'
dinov2_pretrain_path = f'{DATA_PATH}/PRETRAINED_PATH/dinov2_vitb14_reg4_pretrain.pth'
feature_extract_dir = 'osr_novel_categories/extracted_features_public_impl'

# -----------------
# OTHER PATHS
# -----------------
exp_root = os.environ['EXP_ROOT']  # All logs and checkpoints will be saved here
