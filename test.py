# -*- coding:UTF-8 -*-
from __future__ import division
import os
from keras_MBNet import config
from keras_MBNet.model.MBNetModel import MBNetModel
import tensorflow as tf
import keras.backend.tensorflow_backend as KTF

# pass the settings in the config object
C = config.Config()
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
C.random_crop = (512, 640)
C.network = 'resnet50'
C.onegpu = 1

con = tf.ConfigProto()
con.gpu_options.allow_growth = True  # 不全部占满显存, 按需分配
con.gpu_options.per_process_gpu_memory_fraction = 0.9  # 限制GPU内存占用率
sess = tf.Session(config=con)
KTF.set_session(sess)  # 设置session

# load model weight

# weight_path = './data/models/resnet_e7_l224.hdf5'  mbnet_GAT_Drone_8_20_dual_1_1_mat_3GAT_256c_6head
weight_path = './kustdronefail_mbnet/valmodels/resnet50/2step/1e-05/resnet_e21_l956.hdf5'
# weight_path = './mbnet_cvc_14_1497/valmodels/resnet50/2step/0.0001/resnet_e40_l187.hdf5'

# cvc-14
# data_path = './data/CVC-14/Night/Visible/NewTest/FramesPos'
# data_path = './data/CVC-14_test/Day/Visible'

# kaist
# data_path = './data/kaist/kaist_test/visible'
# val_data = os.listdir(data_path)

data_path = './data/kustdronefail/test/Night/images/VISIBLE'
val_data = os.listdir(data_path)

# initialize model
model = MBNetModel()
model.initialize(C)
model.creat_MBNet_model(C, val_data, phase='inference')
set_name_save = 'de_night'
# test model
model.test_MBNet_Drone(C, data_path, val_data, weight_path, set_name_save)
