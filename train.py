from __future__ import division
import os
import random

import numpy as np
import tensorflow as tf
import keras.backend.tensorflow_backend as KTF

from keras_MBNet import config
from keras_MBNet.model.MBNetModel import MBNetModel

C = config.Config()
os.environ["CUDA_VISIBLE_DEVICES"] = C.gpu_ids

con = tf.ConfigProto()
con.gpu_options.allow_growth = True  # 不全部占满显存, 按需分配
con.gpu_options.per_process_gpu_memory_fraction = 0.94  # 限制GPU内存占用率
sess = tf.Session(config=con)
KTF.set_session(sess)  # 设置session

# pass the settings in the config object

C.init_lr = 0.0001
C.alpha = 0.999  # 0.999 update rate of weight moving average

# define the path for loading the initialized weight files
if C.network == 'resnet50':
    weight_path = './data/models/double_resnet.hdf5'  # resnet_e7_l224.hdf5
    # weight_path = './new_plan_1607/single/mbnet_Drone_w/valmodels/valmodels/resnet50/2step/0.0001/resnet_e24_l200.hdf5'
else:
    raise NotImplementedError('Not support network: {}'.format(C.network))

# define output path for weight files
out_path = 'kustdronefail_mbnet/valmodels/%s/%dstep/%s' % (C.network, C.steps, C.init_lr)
# out_path = 'mbnet_kaist_fuxian/valmodels/%s/%dstep/%s' % (C.network, C.steps, C.init_lr)
if not os.path.exists(out_path):
    os.makedirs(out_path)

# get the training data
kaist_numpy = np.load('./data/cache/kaist_train_data.npy', encoding="latin1", allow_pickle=True)
C.dataset = "KAIST"

train_data = kaist_numpy.tolist()
# train_data = train_data1[:1000]
num_imgs_train = len(train_data)
random.shuffle(train_data)
print('num of training samples: ', num_imgs_train)

# start training
C.neg_overlap_step2 = 0.5
C.pos_overlap_step2 = 0.7

model = MBNetModel()
model.initialize(C)
model.creat_MBNet_model(C, train_data, phase='train')
sess.run(model.train_MBNet(C, weight_path, out_path))
KTF.set_session(sess)  # 设置session
