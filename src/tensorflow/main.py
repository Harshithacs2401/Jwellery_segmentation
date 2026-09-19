import tensorflow as tf
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# from optimizer import optimiserse
# from model_architecture import UNetModel
from train import train_model_2


# print("MODEL:", model)
# print("MODEL TYPE:", type(model))
# model = optimiserse(UNetModel(), opt= "Adam")
train_model_2(path=r"C:\Users\TITAN\Desktop\jwellery\dataset\datas")