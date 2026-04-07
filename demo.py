# -*- coding:UTF-8 -*-
from __future__ import division
import os
from keras_MBNet import config
from keras_MBNet.model.MBNetModel import MBNetModel

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# pass the settings in the config object
C = config.Config()
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
C.random_crop = (512, 640)
C.network = 'resnet50'

# load model weight

# weight_path = './data/models/resnet_e7_l224.hdf5'
weight_path = './kustdronefail_mbnet/valmodels/resnet50/2step/1e-05/resnet_e21_l956.hdf5'
# out_path = './data/kaist_demo/'
# val_data = ['set08_V000_I02159']

out_path = './data/mbnet_kustdronefail/night'
if not os.path.exists(out_path):
    os.makedirs(out_path)

# cvc
# val_data = './data/CVC-14/Day/Visible/NewTest/FramesPos'
# list_data = os.listdir(val_data)
# val_data = ['set08_V000_I02159']

#

val_data = './data/kustdronefail/test/Night/images/VISIBLE'
list_data = os.listdir(val_data)
# initialize model
model = MBNetModel()
model.creat_MBNet_model(C, val_data, phase='inference')

# test model
model.demo_MBNet(C, val_data, weight_path, list_data, out_path)

# initialize model
# model = MBNetModel()
# model.creat_MBNet_model(C, val_data, phase='inference')

# test model
# model.demo_MBNet(C, val_data, weight_path,out_path)
