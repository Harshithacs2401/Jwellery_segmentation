import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# from optimizer import optimiserse
# from model_architecture import UNetModel
from train1 import train_model,test_dataset


# print("MODEL:", model)
# print("MODEL TYPE:", type(model))
# model = optimiserse(UNetModel(), opt= "Adam")
# train_model(Dataset_path=r"C:\Users\TITAN\Desktop\jwellery\dataset\datas",
#               Save_Model= r"C:\Users\TITAN\Desktop\jwellery\project\UNet1")

train_model(Dataset_path=r"C:\Users\TITAN\Desktop\jwellery\dataset\datas")
# test_dataset(Dataset_path=r"C:\Users\TITAN\Desktop\jwellery\dataset\datas")