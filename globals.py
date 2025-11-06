GPU_INDEX = 1 # GPU
BATCH_SIZE = 512  # batch_size
MODEL_PART = 2  # 1:modelTCN， 2：Transformer
CENTER_LOCAL_LOSS = True  # LOSS
IS_MASKING = False  # TimeURL masking
IS_h_loss = True  #
IS_ADF_LINEAR = True  #
SINGLE_METHOD = "AdpAug"  # AdpAug
MASK_RATIO = 0.1
EPOCHS = 10  # pochs
BEGIN_USER = 0  #
END_USER = 51  #  88， WISDM_pth  51
NUM_IMPOSTERS = 10  #
times = 1
ADP_THETA = 1.0
DATA_PATH2 = r"./WISDM_pth/"  # seconds = 40
DATA_PATH= DATA_PATH2 # r'/home/wqj/A_G_M' #
DATA_DIM = 6 #
seconds =  40# 200
augmentor = False
augmentor_model = 'time_vqprior' # time_vqprior  time_dp
# augment_vae
prefix_name = f"comments_WISDM_train2_bt_{BATCH_SIZE}_{NUM_IMPOSTERS}_{SINGLE_METHOD}_{times}" #
LOG_FILE_NAME = f'logs/{prefix_name}.log'  #
EXCEL_FILE_NAME = f"excel/{prefix_name}.xlsx"
EXCEL_LOG_NAME = f"excel_log/{prefix_name}.xlsx"




