import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# from optimizer import optimiserse
# from model_architecture import UNetModel
from train import train_model_2


# print("MODEL:", model)
# print("MODEL TYPE:", type(model))
# model = optimiserse(UNetModel(), opt= "Adam")
train_model_2(Dataset_path=r"C:\Users\TITAN\Desktop\jwellery\dataset\datas",
              Save_Model= r"C:\Users\TITAN\Desktop\jwellery\project\UNet1.keras")