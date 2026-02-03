import torch

class Config:
    DATA_PATH = "data/walmart.csv"
    MODEL_SAVE_PATH = "saved_models/best_model.pth"
    
    SEQ_LEN = 30          
    PRED_LEN = 8           
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    INPUT_DIM = 7       
    LATENT_DIM = 64
    TRANSFORMER_HEADS = 4
    TRANSFORMER_LAYERS = 2
    TRANSFORMER_HIDDEN = 128
    DROPOUT = 0.1
    ILT_RECONSTRUCTION_TERMS = 33 
    MAX_FREQ_S = 10.0        
    
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-3
    EPOCHS = 100            
    GAMMA = 0.95           
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_SPECTRAL_NORM = True